#!/usr/bin/env python3
"""cobasq worker: pulls jobs from the coordinator, runs them politely, sends results back
(`src/multitrace/sched/cobasq_worker.py`). Standard library only; one file to copy to a host.

Life cycle: hello -> fetch bundle (if stale) -> canary (bit-exact reproduction of a frozen run) -> loop
{reap finished jobs, heartbeat, memory guard, claim into free slots}. Stops claiming when
`<work_dir>/STOP` exists or the coordinator drains; exits once its jobs are finished.

It is meant to live on machines whose main job is something else (a Colab GPU session): it leaves
`reserve_cores` and `reserve_mem_gb` alone, runs everything at nice 19, stops claiming when the host is
loaded, and gives a job back (without burning an attempt) when memory gets tight.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

CORES_PER_RUN = 2
UPLOAD_FILES = ("DONE", "manifest.json", "discrete_metrics.json", "invariant_summary.json", "job_spec.json",
                "prior_log.csv", "moves.csv", "cobas_ext_config.json", "analysis.csv", "analysis_fail.out")
DEFAULTS = {
    "kind": "unknown", "stable": False, "work_dir": "~/cobasq_work", "reserve_cores": 2, "reserve_mem_gb": 8.0,
    "mem_per_job_gb": 3.0, "mem_guard_gb": 2.0, "max_slots": 64, "python_sim": sys.executable, "gomemlimit": "2500MiB",
    "poll_s": 60.0, "heartbeat_s": 60.0, "load_factor": 1.2, "idle_exit_s": 0.0,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return float("inf")


def mem_total_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return 0.0


def slot_limit(n_cpu: int, cfg: dict[str, Any]) -> int:
    """Upper bound of concurrent jobs on this host: two logical cores per job, after the reserve."""
    return max(0, min(int(cfg["max_slots"]), (n_cpu - int(cfg["reserve_cores"])) // CORES_PER_RUN))


def startable_now(running: int, n_cpu: int, mem_avail_gb: float, load1: float, cfg: dict[str, Any]) -> int:
    """How many new jobs may start right now, given what the host is doing for its owner."""
    free = slot_limit(n_cpu, cfg) - running
    if free <= 0:
        return 0
    if load1 > n_cpu * float(cfg["load_factor"]):  # host is oversubscribed, whoever caused it: do not add to it
        return 0
    by_mem = int((mem_avail_gb - float(cfg["reserve_mem_gb"])) // float(cfg["mem_per_job_gb"]))
    return max(0, min(free, by_mem))


def curve_sha256(discrete: dict[str, Any]) -> str:
    payload = {"allo_bins": discrete.get("allo_bins", {}), "frag_bins": discrete.get("frag_bins", {})}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def pack_result(run_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in UPLOAD_FILES:
            p = run_dir / name
            if p.is_file():
                tf.add(p, arcname=f"{run_dir.name}/{name}")
    return buf.getvalue()


class Transport:
    """Talks to `cobasq.py`. Remote: ssh with a key pinned to the rpc entry. Local: direct call."""

    def __init__(self, t: dict[str, Any]) -> None:
        if t["type"] == "local":
            self.base = [t.get("python", sys.executable), t["cobasq"], "--home", t["home"], "local"]
        elif t["type"] == "ssh":
            self.base = ["ssh", "-i", os.path.expanduser(t["key"]), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                         "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={os.path.expanduser(t['known_hosts'])}",
                         "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-p", str(t.get("port", 22)), f"{t['user']}@{t['host']}"]
        else:
            raise ValueError(f"unknown transport {t['type']}")

    def call(self, verb: str, args: list[str] | None = None, payload: bytes = b"", timeout: float = 300.0) -> dict[str, Any]:
        r = subprocess.run(self.base + [verb] + [str(a) for a in (args or [])], input=payload, capture_output=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"rpc {verb} failed rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        return json.loads(r.stdout.decode("utf-8"))

    def fetch(self, verb: str, dest: Path, timeout: float = 1800.0) -> None:
        with open(dest, "wb") as f:
            r = subprocess.run(self.base + [verb], stdout=f, stderr=subprocess.PIPE, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"rpc {verb} failed rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')[-300:]}")


class Worker:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = {**DEFAULTS, **cfg}
        self.work = Path(os.path.expanduser(self.cfg["work_dir"])).resolve()
        (self.work / "logs").mkdir(parents=True, exist_ok=True)
        self.results = self.work / "results"
        self.rpc = Transport(self.cfg["transport"])
        self.wid = self.cfg["worker_id"]
        self.n_cpu = os.cpu_count() or 1
        self.jobs: dict[str, dict[str, Any]] = {}  # lease_id -> {proc, job, log, started}
        self.draining = False
        self.sim_dir: Path | None = None
        self.code_dir = self.work / "code"
        self.last_hb = 0.0
        self.next_claim = 0.0
        self.last_work = time.time()

    # ---------------------------------------------------------------- setup
    def info(self) -> dict[str, Any]:
        return {"worker_id": self.wid, "kind": self.cfg["kind"], "stable": bool(self.cfg["stable"]), "host": platform.node(),
                "cores": self.n_cpu, "mem_gb": round(mem_total_gb(), 1), "slots": slot_limit(self.n_cpu, self.cfg),
                "reserve_cores": self.cfg["reserve_cores"], "reserve_mem_gb": self.cfg["reserve_mem_gb"], "python": platform.python_version()}

    def ensure_bundle(self, hello: dict[str, Any]) -> None:
        want = hello.get("bundle_sha256", "")
        if not want:
            raise SystemExit("coordinator has no bundle")
        marker = self.work / "bundle.sha256"
        if not (marker.exists() and marker.read_text().strip() == want and self.code_dir.is_dir()):
            tar_path = self.work / "bundle.tar.gz"
            log(f"fetching bundle ({hello.get('bundle_bytes', 0) / 1e6:.1f} MB)")
            self.rpc.fetch("bundle", tar_path)
            got = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            if got != want:
                raise SystemExit(f"bundle hash mismatch: got {got[:16]}, want {want[:16]}")
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(self.work, filter="data")
            tar_path.unlink()
            marker.write_text(want + "\n")
        sims = [d for d in self.work.iterdir() if d.is_dir() and (d / "bin" / "simon").is_file()]
        if len(sims) != 1:
            raise SystemExit(f"expected exactly one simulator directory in {self.work}, found {len(sims)}")
        self.sim_dir = sims[0]
        (self.sim_dir / "bin" / "simon").chmod(0o755)
        got_bin = hashlib.sha256((self.sim_dir / "bin" / "simon").read_bytes()).hexdigest()
        if got_bin != hello["frozen_binary_sha256"]:
            raise SystemExit("bundled binary is not the frozen one")
        py = self.cfg["python_sim"]
        if subprocess.run([py, "-c", "import pandas, yaml, numpy"], capture_output=True).returncode != 0:
            log("installing pandas / pyyaml / numpy for the simulator scripts")
            subprocess.run([py, "-m", "pip", "install", "--quiet", "pandas", "pyyaml", "numpy"], check=True)
        r = subprocess.run(self._runner_cmd() + ["--prepare-inputs"], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"input preparation failed: {(r.stdout + r.stderr)[-500:]}")

    def _runner_cmd(self) -> list[str]:
        assert self.sim_dir is not None
        return [self.cfg["python_sim"], str(self.code_dir / "run_e4x.py"), "--sim-dir", str(self.sim_dir), "--results-root", str(self.results),
                "--py310", self.cfg["python_sim"], "--gomemlimit", str(self.cfg["gomemlimit"]), "--skip-gate-check"]

    def _spawn(self, job: dict[str, Any], tag: str) -> dict[str, Any]:
        log_path = self.work / "logs" / f"{tag}.log"
        f = open(log_path, "w")
        proc = subprocess.Popen(self._runner_cmd() + ["--one-job", json.dumps(job)], stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=lambda: os.nice(19))
        return {"proc": proc, "job": job, "log": log_path, "fh": f, "started": time.time()}

    @staticmethod
    def _job_done_payload(log_path: Path) -> dict[str, Any] | None:
        for line in reversed(log_path.read_text(errors="replace").splitlines()):
            if line.startswith("JOB_DONE "):
                return json.loads(line[len("JOB_DONE "):])
        return None

    def run_canary(self, hello: dict[str, Any]) -> bool:
        cj = dict(hello["canary_job"])
        cj["split"] = self.wid
        log(f"canary: reproducing {cj['arm']} on {cj['workload']} seed {cj['seed']}")
        h = self._spawn(cj, "canary")
        rc = h["proc"].wait()
        h["fh"].close()
        done = self._job_done_payload(h["log"]) if rc == 0 else None
        if done is None:
            log(f"canary run failed rc={rc}: {h['log'].read_text(errors='replace')[-400:]}")
            res = {"curve_sha256": "", "binary_sha256": "", "error": f"rc={rc}"}
        else:
            disc = json.loads((Path(done["run_dir"]) / "discrete_metrics.json").read_text())
            spec = json.loads((Path(done["run_dir"]) / "job_spec.json").read_text())
            res = {"curve_sha256": curve_sha256(disc), "binary_sha256": spec.get("binary_sha256", ""), "wall_s": done.get("wall_s"),
                   "m1_alloc_pct": disc.get("m1_alloc_pct")}
        out = self.rpc.call("canary", [self.wid], json.dumps(res).encode("utf-8"))
        log(f"canary verdict: {out.get('canary_state')}")
        return out.get("canary_state") == "pass"

    # ---------------------------------------------------------------- main loop
    def _finish(self, lease_id: str, h: dict[str, Any], rc: int) -> None:
        h["fh"].close()
        done = self._job_done_payload(h["log"]) if rc == 0 else None
        try:
            if done is None:
                tail = h["log"].read_text(errors="replace")[-1200:]
                out = self.rpc.call("fail", [self.wid, lease_id], json.dumps({"reason": f"rc={rc}: {tail}"}).encode("utf-8"))
                log(f"job failed rc={rc} -> {out.get('status')}: {h['job'].get('job_key')}")
            else:
                run_dir = Path(done["run_dir"])
                out = self.rpc.call("complete", [self.wid, lease_id], pack_result(run_dir), timeout=600.0)
                log(f"job {out.get('status')} wall_s={done.get('wall_s')}: {h['job'].get('job_key')}")
                if out.get("status") in ("done", "audit_pending", "mismatch", "unknown_lease"):
                    subprocess.run(["rm", "-rf", str(run_dir)], check=False)
        except Exception as exc:  # coordinator unreachable: the lease will expire and the job be re-queued
            log(f"could not report {h['job'].get('job_key')}: {exc}")
        self.last_work = time.time()

    def _kill(self, lease_id: str, reason: str, free_retry: bool) -> None:
        h = self.jobs.pop(lease_id)
        try:
            os.killpg(h["proc"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        h["proc"].wait()
        h["fh"].close()
        try:
            self.rpc.call("fail", [self.wid, lease_id], json.dumps({"reason": reason, "free_retry": free_retry}).encode("utf-8"))
        except Exception as exc:
            log(f"could not return job: {exc}")
        log(f"gave back {h['job'].get('job_key')}: {reason}")

    def step(self) -> None:
        now = time.time()
        for lease_id in [k for k, h in self.jobs.items() if h["proc"].poll() is not None]:
            h = self.jobs.pop(lease_id)
            self._finish(lease_id, h, h["proc"].returncode)

        if (self.work / "STOP").exists():
            self.draining = True
        if now - self.last_hb >= float(self.cfg["heartbeat_s"]):
            self.last_hb = now
            try:
                hb = self.rpc.call("heartbeat", [self.wid, *self.jobs.keys()], timeout=120.0)
                for lid in hb.get("revoked", []):
                    if lid in self.jobs:
                        h = self.jobs.pop(lid)
                        try:
                            os.killpg(h["proc"].pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        h["fh"].close()
                        log(f"lease revoked, stopped {h['job'].get('job_key')}")
                if hb.get("drain"):
                    self.draining = True
            except Exception as exc:
                log(f"heartbeat failed: {exc}")

        avail = mem_available_gb()
        if self.jobs and avail < float(self.cfg["mem_guard_gb"]):
            newest = max(self.jobs, key=lambda k: self.jobs[k]["started"])
            self._kill(newest, f"memory guard: {avail:.1f} GB available", free_retry=True)
            return

        if self.draining:
            return
        n = startable_now(len(self.jobs), self.n_cpu, avail, os.getloadavg()[0], self.cfg)
        if n <= 0 or now < self.next_claim:
            return
        try:
            got = self.rpc.call("claim", [self.wid, n], timeout=120.0)
        except Exception as exc:
            log(f"claim failed: {exc}")
            self.next_claim = now + float(self.cfg["poll_s"])
            return
        if got.get("error"):
            raise SystemExit(f"coordinator refused: {got['error']}")
        if got.get("drain"):
            self.draining = True
        # nothing to do (empty queue or budget spent): ask again after poll_s, otherwise keep filling slots
        self.next_claim = now + (5.0 if got.get("jobs") else float(self.cfg["poll_s"]))
        for item in got.get("jobs", []):
            self.jobs[item["lease_id"]] = self._spawn(item["job"], item["lease_id"])
            log(f"started {item['job'].get('job_key')} (est {item['job'].get('est_wall_s', 0):.0f}s)")
            self.last_work = now

    def run(self) -> int:
        hello = self.rpc.call("hello", payload=json.dumps(self.info()).encode("utf-8"))
        if hello.get("error"):
            raise SystemExit(hello["error"])
        log(f"hello ok: slots={slot_limit(self.n_cpu, self.cfg)} of {self.n_cpu} cpus, canary={hello['canary_state']}")
        if slot_limit(self.n_cpu, self.cfg) <= 0:
            log("no free slots on this host after the reserve; nothing to do")
            return 0
        self.ensure_bundle(hello)
        if hello["canary_state"] != "pass" and not self.run_canary(hello):
            log("this host did not reproduce the frozen run; it will not take jobs")
            return 3

        def on_term(*_: Any) -> None:
            self.draining = True
            for lid in list(self.jobs):
                self._kill(lid, "worker terminated", free_retry=True)
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        while True:
            self.step()
            if self.draining and not self.jobs:
                log("drained; exiting")
                return 0
            idle_exit = float(self.cfg["idle_exit_s"])
            if idle_exit > 0 and not self.jobs and time.time() - self.last_work > idle_exit:
                log("idle; exiting")
                return 0
            time.sleep(5.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="JSON: worker_id, kind, stable, transport{...}, work_dir, reserve_cores, ...")
    args = ap.parse_args()
    return Worker(json.loads(args.config.read_text())).run()


if __name__ == "__main__":
    raise SystemExit(main())
