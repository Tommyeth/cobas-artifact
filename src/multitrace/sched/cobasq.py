#!/usr/bin/env python3
"""cobasq coordinator: job queue, leases, result collection and accounting for the E4x suite
(`src/multitrace/sched/cobasq.py`). Runs on the coordinator host (host-a). Standard library only.

Workers (cobasq_worker.py) PULL work. Remote workers reach this file through an SSH key that is pinned to
`cobasq.py rpc` by a forced command in authorized_keys, so that key can do nothing but the verbs below.

  rpc verbs (worker side):  ping | hello | canary | claim | heartbeat | complete | fail | bundle
  admin (coordinator side): init | bundle-build | enqueue | status | workers | reap | drain | set-budget |
                            requeue-failed | finalize-audits | authorized-key-line

Design rules
  * A job is leased, not handed over: no heartbeat -> the lease expires -> the job returns to the queue.
  * The simulator is deterministic, so re-running a job is harmless; a second copy of a result must be
    bit-identical (curve hash) or the job is flagged `mismatch`.
  * About 2% of jobs are audit jobs: they must be completed by two different workers with identical curves.
  * A worker gets real jobs only after it reproduced the frozen canary run bit-for-bit.
  * Long jobs go to stable workers first; short ones to preemptible workers.
  * Core-hours are accounted as wall time x 2 cores per run and capped by a budget.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Iterable

FROZEN_BINARY_SHA256 = "52b2a6bfb832e70343da30162c09e68f3ef408dd13ef770222e0b6ced2bedc69"
CORES_PER_RUN = 2
LONG_JOB_S = 2400.0          # jobs expected to run longer than this go to stable workers first
STABLE_SEEN_S = 900.0        # a stable worker counts as present if seen within this window
LEASE_MIN_S = 1800.0
LEASE_FACTOR = 3.0
HEARTBEAT_EXTEND_S = 900.0
MAX_ATTEMPTS = 3
AUDIT_MODULUS = 50           # 1 job in 50 is run twice on different workers
MAX_RESULT_BYTES = 64 * 1024 * 1024
REQUIRED_FILES = ("DONE", "manifest.json", "discrete_metrics.json", "invariant_summary.json", "job_spec.json")
RPC_VERBS = ("ping", "hello", "canary", "claim", "heartbeat", "complete", "fail", "bundle")
TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:@+=-]{1,160}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  job_key TEXT PRIMARY KEY, exp_id TEXT NOT NULL, experiment TEXT NOT NULL, split TEXT NOT NULL,
  workload TEXT NOT NULL, arm TEXT NOT NULL, seed INTEGER NOT NULL, priority INTEGER NOT NULL,
  est_wall_s REAL NOT NULL, spec_json TEXT NOT NULL, arm_config_sha256 TEXT,
  state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
  lease_id TEXT, worker_id TEXT, lease_expires REAL, leased_utc REAL, done_utc REAL,
  wall_s REAL, run_id TEXT, curve_sha256 TEXT, m1_alloc_pct REAL,
  audit INTEGER NOT NULL DEFAULT 0, first_worker TEXT, first_curve_sha256 TEXT, last_error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, priority);
CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(lease_id);
CREATE TABLE IF NOT EXISTS workers (
  worker_id TEXT PRIMARY KEY, kind TEXT, host TEXT, cores INTEGER, mem_gb REAL, slots INTEGER, stable INTEGER DEFAULT 0,
  canary_state TEXT DEFAULT 'required', canary_utc REAL, first_seen REAL, last_seen REAL,
  jobs_done INTEGER DEFAULT 0, jobs_failed INTEGER DEFAULT 0, core_s REAL DEFAULT 0, info_json TEXT
);
CREATE TABLE IF NOT EXISTS events (ts REAL, worker_id TEXT, job_key TEXT, event TEXT, detail TEXT);
"""


def curve_sha256(discrete: dict[str, Any]) -> str:
    payload = {"allo_bins": discrete.get("allo_bins", {}), "frag_bins": discrete.get("frag_bins", {})}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def is_audit_job(job_key: str) -> bool:
    return int(hashlib.sha256(job_key.encode("utf-8")).hexdigest()[:8], 16) % AUDIT_MODULUS == 0


class Queue:
    def __init__(self, home: Path, results_root: Path | None = None) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.home / "queue.sqlite", timeout=60.0, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.executescript(SCHEMA)
        rr = results_root or self.meta("results_root")
        self.results_root = Path(rr) if rr else Path.home() / "research/results/multitrace"

    # ------------------------------------------------------------------ helpers
    def meta(self, k: str, default: str | None = None) -> str | None:
        r = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return r["v"] if r else default

    def set_meta(self, k: str, v: Any) -> None:
        self.db.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))

    def event(self, worker_id: str | None, job_key: str | None, event: str, detail: str = "", now: float | None = None) -> None:
        self.db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (now or time.time(), worker_id, job_key, event, detail[:2000]))

    def _tx(self) -> None:
        self.db.execute("BEGIN IMMEDIATE")

    # ------------------------------------------------------------------ admin
    def enqueue(self, jobs: Iterable[dict[str, Any]], prereg_name: str, prereg_sha256: str) -> dict[str, int]:
        from_key = lambda j: f"{j['experiment']}/{j['split']}/{j['arm']}/{j['workload']}/{j['seed']}"  # noqa: E731
        added = skipped = audits = 0
        self._tx()
        for j in jobs:
            key = from_key(j)
            if self.db.execute("SELECT 1 FROM jobs WHERE job_key=?", (key,)).fetchone():
                skipped += 1
                continue
            audit = 1 if is_audit_job(key) else 0
            spec = {**j, "job_key": key, "prereg": prereg_name, "prereg_sha256": prereg_sha256}
            self.db.execute(
                "INSERT INTO jobs(job_key,exp_id,experiment,split,workload,arm,seed,priority,est_wall_s,spec_json,arm_config_sha256,audit)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (key, j.get("exp_id", ""), j["experiment"], j["split"], j["workload"], j["arm"], int(j["seed"]),
                 int(j.get("priority", 5)), float(j.get("est_wall_s", 900.0)), json.dumps(spec, sort_keys=True),
                 j.get("arm_config_sha256"), audit))
            added += 1
            audits += audit
        self.event(None, None, "enqueue", f"added={added} skipped={skipped} audits={audits} prereg={prereg_name}:{prereg_sha256[:12]}")
        self.db.execute("COMMIT")
        return {"added": added, "skipped_existing": skipped, "audit_jobs": audits}

    def consumed_core_s(self) -> float:
        r = self.db.execute("SELECT COALESCE(SUM(core_s),0) AS c FROM workers").fetchone()
        return float(r["c"])

    def leased_est_core_s(self) -> float:
        r = self.db.execute("SELECT COALESCE(SUM(est_wall_s),0) AS s FROM jobs WHERE state='leased'").fetchone()
        return float(r["s"]) * CORES_PER_RUN

    def budget_left_core_s(self) -> float:
        b = float(self.meta("budget_core_h", "0") or 0)
        if b <= 0:
            return math.inf
        return b * 3600.0 - self.consumed_core_s() - self.leased_est_core_s()

    def reap(self, now: float | None = None) -> int:
        """Return expired leases to the queue (or mark the job failed after too many attempts)."""
        now = now or time.time()
        self._tx()
        rows = self.db.execute("SELECT job_key, worker_id, attempts, first_worker FROM jobs WHERE state='leased' AND lease_expires < ?", (now,)).fetchall()
        for r in rows:
            back = "audit_pending" if r["first_worker"] else "pending"
            new_state = "failed" if r["attempts"] >= MAX_ATTEMPTS and not r["first_worker"] else back
            self.db.execute("UPDATE jobs SET state=?, lease_id=NULL, lease_expires=NULL, last_error='lease expired' WHERE job_key=?", (new_state, r["job_key"]))
            self.event(r["worker_id"], r["job_key"], "lease_expired", new_state, now)
        self.db.execute("COMMIT")
        return len(rows)

    # ------------------------------------------------------------------ worker RPC
    def hello(self, info: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        wid = str(info["worker_id"])
        if not TOKEN_RE.match(wid):
            return {"error": "bad worker_id"}
        self._tx()
        if self.db.execute("SELECT 1 FROM workers WHERE worker_id=?", (wid,)).fetchone():
            self.db.execute("UPDATE workers SET last_seen=?, cores=?, mem_gb=?, slots=?, info_json=? WHERE worker_id=?",
                            (now, int(info.get("cores", 0)), float(info.get("mem_gb", 0)), int(info.get("slots", 0)), json.dumps(info), wid))
        else:
            self.db.execute(
                "INSERT INTO workers(worker_id,kind,host,cores,mem_gb,slots,stable,first_seen,last_seen,info_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (wid, str(info.get("kind", "unknown")), str(info.get("host", "")), int(info.get("cores", 0)), float(info.get("mem_gb", 0)),
                 int(info.get("slots", 0)), 1 if info.get("stable") else 0, now, now, json.dumps(info)))
            self.event(wid, None, "worker_registered", json.dumps(info)[:500], now)
        self.db.execute("COMMIT")
        w = self.db.execute("SELECT canary_state FROM workers WHERE worker_id=?", (wid,)).fetchone()
        return {
            "worker_id": wid, "canary_state": w["canary_state"], "canary_job": json.loads(self.meta("canary_job", "{}") or "{}"),
            "bundle_sha256": self.meta("bundle_sha256", ""), "bundle_bytes": int(self.meta("bundle_bytes", "0") or 0),
            "frozen_binary_sha256": FROZEN_BINARY_SHA256, "drain": self.meta("drain", "0") == "1", "server_time": now,
        }

    def canary(self, worker_id: str, result: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        expected = self.meta("canary_curve_sha256", "")
        got = str(result.get("curve_sha256", ""))
        ok = bool(expected) and got == expected and str(result.get("binary_sha256", "")) == FROZEN_BINARY_SHA256
        self._tx()
        self.db.execute("UPDATE workers SET canary_state=?, canary_utc=?, last_seen=? WHERE worker_id=?", ("pass" if ok else "fail", now, now, worker_id))
        self.event(worker_id, None, "canary_pass" if ok else "canary_FAIL", f"got={got[:16]} expected={expected[:16]} wall_s={result.get('wall_s')}", now)
        self.db.execute("COMMIT")
        return {"canary_state": "pass" if ok else "fail", "expected_curve_sha256": expected, "got_curve_sha256": got}

    def claim(self, worker_id: str, n: int, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        self.reap(now)
        w = self.db.execute("SELECT * FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
        if w is None:
            return {"error": "unknown worker; say hello first", "jobs": []}
        if w["canary_state"] != "pass":
            return {"error": "canary_required", "jobs": []}
        self.db.execute("UPDATE workers SET last_seen=? WHERE worker_id=?", (now, worker_id))
        if self.meta("drain", "0") == "1":
            return {"jobs": [], "drain": True}
        n = max(0, min(int(n), 64))
        if n == 0:
            return {"jobs": []}
        if self.budget_left_core_s() <= 0:
            return {"jobs": [], "budget_exhausted": True}
        stable = bool(w["stable"])
        self._tx()
        elig = "(state='pending' OR (state='audit_pending' AND first_worker<>?))"
        order = "priority ASC, est_wall_s DESC, job_key ASC" if stable else "priority ASC, est_wall_s ASC, job_key ASC"
        extra = ""
        if not stable:
            stable_seen = self.db.execute("SELECT COUNT(*) AS c FROM workers WHERE stable=1 AND canary_state='pass' AND last_seen>?", (now - STABLE_SEEN_S,)).fetchone()["c"]
            short_left = self.db.execute(f"SELECT COUNT(*) AS c FROM jobs WHERE {elig} AND est_wall_s<=?", (worker_id, LONG_JOB_S)).fetchone()["c"]
            if stable_seen > 0 and short_left > 0:
                extra = f" AND est_wall_s<={LONG_JOB_S}"
        rows = self.db.execute(f"SELECT * FROM jobs WHERE {elig}{extra} ORDER BY {order} LIMIT ?", (worker_id, n)).fetchall()
        out = []
        budget_left = self.budget_left_core_s()
        for r in rows:
            cost = float(r["est_wall_s"]) * CORES_PER_RUN
            if budget_left - cost < 0 and out:
                break
            budget_left -= cost
            lease_id = uuid.uuid4().hex
            expires = now + max(LEASE_MIN_S, LEASE_FACTOR * float(r["est_wall_s"]))
            self.db.execute("UPDATE jobs SET state='leased', lease_id=?, worker_id=?, lease_expires=?, leased_utc=?, attempts=attempts+1 WHERE job_key=?",
                            (lease_id, worker_id, expires, now, r["job_key"]))
            self.event(worker_id, r["job_key"], "leased", lease_id, now)
            out.append({"lease_id": lease_id, "lease_expires": expires, "job": json.loads(r["spec_json"])})
        self.db.execute("COMMIT")
        return {"jobs": out}

    def heartbeat(self, worker_id: str, lease_ids: list[str], now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        self._tx()
        self.db.execute("UPDATE workers SET last_seen=? WHERE worker_id=?", (now, worker_id))
        keep, revoked = [], []
        for lid in lease_ids:
            r = self.db.execute("SELECT job_key, lease_expires FROM jobs WHERE lease_id=? AND worker_id=? AND state='leased'", (lid, worker_id)).fetchone()
            if r is None:
                revoked.append(lid)
            else:
                self.db.execute("UPDATE jobs SET lease_expires=? WHERE lease_id=?", (max(float(r["lease_expires"]), now + HEARTBEAT_EXTEND_S), lid))
                keep.append(lid)
        self.db.execute("COMMIT")
        return {"keep": keep, "revoked": revoked, "drain": self.meta("drain", "0") == "1"}

    def fail(self, worker_id: str, lease_id: str, reason: str, free_retry: bool = False, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        self._tx()
        r = self.db.execute("SELECT job_key, attempts, first_worker FROM jobs WHERE lease_id=? AND worker_id=? AND state='leased'", (lease_id, worker_id)).fetchone()
        if r is None:
            self.db.execute("COMMIT")
            return {"status": "unknown_lease"}
        attempts = r["attempts"] - (1 if free_retry else 0)
        back = "audit_pending" if r["first_worker"] else "pending"
        new_state = "failed" if attempts >= MAX_ATTEMPTS and not r["first_worker"] else back
        self.db.execute("UPDATE jobs SET state=?, attempts=?, lease_id=NULL, lease_expires=NULL, last_error=? WHERE job_key=?", (new_state, attempts, reason[:1500], r["job_key"]))
        if not free_retry:
            self.db.execute("UPDATE workers SET jobs_failed=jobs_failed+1 WHERE worker_id=?", (worker_id,))
        self.event(worker_id, r["job_key"], "job_failed" if not free_retry else "job_returned", reason[:500], now)
        self.db.execute("COMMIT")
        return {"status": new_state}

    # ------------------------------------------------------------------ result collection
    @staticmethod
    def _safe_extract(blob: bytes, dest: Path) -> None:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            members = tf.getmembers()
            if len(members) > 64:
                raise ValueError("too many files in result archive")
            for m in members:
                p = Path(m.name)
                if m.issym() or m.islnk() or not (m.isfile() or m.isdir()) or p.is_absolute() or ".." in p.parts or len(p.parts) > 2:
                    raise ValueError(f"unsafe member {m.name!r}")
            tf.extractall(dest, filter="data")

    def _validate(self, run_dir: Path, spec: dict[str, Any], expected_arm_sha: str | None) -> dict[str, Any]:
        for f in REQUIRED_FILES:
            if not (run_dir / f).is_file():
                raise ValueError(f"missing {f}")
        man_bytes = (run_dir / "manifest.json").read_bytes()
        man = json.loads(man_bytes)
        done = json.loads((run_dir / "DONE").read_text())
        disc = json.loads((run_dir / "discrete_metrics.json").read_text())
        inv = json.loads((run_dir / "invariant_summary.json").read_text())
        js = json.loads((run_dir / "job_spec.json").read_text())
        if done.get("manifest_sha256") != hashlib.sha256(man_bytes).hexdigest():
            raise ValueError("DONE does not match manifest.json")
        for k in ("experiment", "split", "arm", "workload"):
            if str(man.get(k)) != str(spec[k]):
                raise ValueError(f"manifest {k}={man.get(k)!r} differs from job {spec[k]!r}")
        if int(man.get("seed", -1)) != int(spec["seed"]) or int(man.get("exit_code", 1)) != 0:
            raise ValueError("manifest seed/exit_code mismatch")
        if man.get("binary_sha256") != FROZEN_BINARY_SHA256:
            raise ValueError("result was not produced by the frozen binary")
        if man.get("run_id") != run_dir.name or done.get("run_id") != run_dir.name:
            raise ValueError("run_id does not match directory name")
        if disc.get("workload") != f"openb_pod_list_{spec['workload']}" or int(disc.get("seed", -1)) != int(spec["seed"]) or disc.get("arm") != spec["arm"]:
            raise ValueError("discrete_metrics key mismatch")
        m1 = float(disc.get("m1_alloc_pct", "nan"))
        if not math.isfinite(m1) or len(disc.get("allo_bins", {})) != 131:
            raise ValueError("incomplete allocation curve")
        if inv.get("prior_mode") == "P-online" and int(inv.get("prior_max_idx_violations", 0)) != 0:
            raise ValueError("online-prior leak counter is not zero")
        ic = inv.get("invariant_counts", {})
        if int(ic.get("gpu_on_cpu_node", 0)) or int(ic.get("budget_exceeded", 0)):
            raise ValueError("fatal simulator invariant violated")
        if bool(js.get("shuffle_requested", True)) != bool(spec.get("shuffle", True)):
            raise ValueError("shuffle option differs from the job")
        if expected_arm_sha and js.get("arm_config_sha256") != expected_arm_sha:
            raise ValueError("arm configuration hash differs from the enqueued one")
        return {"run_id": run_dir.name, "wall_s": float(man.get("wall_s", 0.0)), "m1": m1, "curve": curve_sha256(disc)}

    def complete(self, worker_id: str, lease_id: str, blob: bytes, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        r = self.db.execute("SELECT * FROM jobs WHERE lease_id=? AND worker_id=? AND state='leased'", (lease_id, worker_id)).fetchone()
        if r is None:
            return {"status": "unknown_lease"}
        if len(blob) > MAX_RESULT_BYTES:
            return self.fail(worker_id, lease_id, "result archive too large", now=now)
        spec = json.loads(r["spec_json"])
        inc = self.home / "incoming" / lease_id
        shutil.rmtree(inc, ignore_errors=True)
        inc.mkdir(parents=True)
        try:
            self._safe_extract(blob, inc)
            dirs = [d for d in inc.iterdir() if d.is_dir()]
            if len(dirs) != 1:
                raise ValueError("archive must contain exactly one run directory")
            v = self._validate(dirs[0], spec, r["arm_config_sha256"])
        except Exception as exc:  # a bad upload counts as a failed attempt
            shutil.rmtree(inc, ignore_errors=True)
            out = self.fail(worker_id, lease_id, f"rejected upload: {exc}", now=now)
            return {"status": "rejected", "reason": str(exc), "job_state": out.get("status")}

        target = self.results_root / "fgd23" / spec["experiment"] / spec["split"] / spec["arm"] / v["run_id"]
        if (target / "DONE").exists():
            prev = curve_sha256(json.loads((target / "discrete_metrics.json").read_text()))
            stored_dup = prev == v["curve"]
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(target, ignore_errors=True)
            os.replace(dirs[0], target)
            prev, stored_dup = None, True
        shutil.rmtree(inc, ignore_errors=True)

        self._tx()
        core_s = v["wall_s"] * CORES_PER_RUN
        self.db.execute("UPDATE workers SET jobs_done=jobs_done+1, core_s=core_s+?, last_seen=? WHERE worker_id=?", (core_s, now, worker_id))
        if not stored_dup:
            state = "mismatch"
            self.event(worker_id, r["job_key"], "RESULT_MISMATCH", f"existing={prev[:16]} new={v['curve'][:16]}", now)
        elif r["audit"] and not r["first_worker"]:
            state = "audit_pending"
        elif r["audit"] and r["first_worker"]:
            state = "done" if r["first_curve_sha256"] == v["curve"] else "mismatch"
            self.event(worker_id, r["job_key"], "audit_ok" if state == "done" else "AUDIT_MISMATCH",
                       f"first={r['first_worker']}:{(r['first_curve_sha256'] or '')[:16]} second={v['curve'][:16]}", now)
        else:
            state = "done"
        first_worker = r["first_worker"] or (worker_id if state == "audit_pending" else None)
        first_curve = r["first_curve_sha256"] or (v["curve"] if state == "audit_pending" else None)
        self.db.execute(
            "UPDATE jobs SET state=?, lease_id=NULL, lease_expires=NULL, done_utc=?, wall_s=?, run_id=?, curve_sha256=?, m1_alloc_pct=?,"
            " first_worker=?, first_curve_sha256=?, last_error=NULL WHERE job_key=?",
            (state, now, v["wall_s"], v["run_id"], v["curve"], v["m1"], first_worker, first_curve, r["job_key"]))
        self.event(worker_id, r["job_key"], "completed", f"{state} wall_s={v['wall_s']:.0f}", now)
        self.db.execute("COMMIT")
        return {"status": state, "run_id": v["run_id"]}

    # ------------------------------------------------------------------ reporting
    def status(self, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        by_exp: dict[str, dict[str, int]] = {}
        for r in self.db.execute("SELECT exp_id, state, COUNT(*) AS c FROM jobs GROUP BY exp_id, state"):
            by_exp.setdefault(r["exp_id"], {})[r["state"]] = r["c"]
        totals: dict[str, int] = {}
        for d in by_exp.values():
            for k, c in d.items():
                totals[k] = totals.get(k, 0) + c
        workers = [dict(r) for r in self.db.execute(
            "SELECT worker_id, kind, host, cores, slots, stable, canary_state, jobs_done, jobs_failed, ROUND(core_s/3600.0,1) AS core_h,"
            " ROUND(?-last_seen) AS idle_s FROM workers ORDER BY last_seen DESC", (now,))]
        rem = self.db.execute("SELECT COALESCE(SUM(est_wall_s),0) AS s FROM jobs WHERE state IN ('pending','audit_pending','leased')").fetchone()["s"]
        alerts = [dict(r) for r in self.db.execute("SELECT ts, worker_id, job_key, event, detail FROM events WHERE event IN ('RESULT_MISMATCH','AUDIT_MISMATCH','canary_FAIL') ORDER BY ts DESC LIMIT 20")]
        return {
            "totals": totals, "by_experiment": by_exp, "workers": workers,
            "consumed_core_h": round(self.consumed_core_s() / 3600.0, 1), "remaining_est_core_h": round(float(rem) * CORES_PER_RUN / 3600.0, 1),
            "budget_core_h": float(self.meta("budget_core_h", "0") or 0), "drain": self.meta("drain", "0") == "1", "alerts": alerts,
        }


# ---------------------------------------------------------------------------------------------- bundle
def build_bundle(home: Path, sim_dir: Path, code_dir: Path) -> dict[str, Any]:
    """One tar.gz with what a worker needs: the frozen binary, simulator scripts, all workload YAMLs and the runner code.
    gzip (not zstd) so that a worker can unpack it with the Python standard library alone."""
    out = home / "bundle" / "cobasq_bundle.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = home / "bundle" / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "code").mkdir(parents=True)
    for f in ("run_e4_suite.py", "run_e4x.py", "e4x_registry.py"):
        shutil.copy2(code_dir / f, stage / "code" / f)
    rel = ["bin/simon", "bin/simon.sha256", "scripts", "experiments/analysis/expected_results", "data/node_yaml", "data/csv/openb_node_list_all_node.csv"]
    rel += sorted(str(p.relative_to(sim_dir)) for p in (sim_dir / "data").glob("openb_pod_list_*") if p.is_dir())
    missing = [r for r in rel if not (sim_dir / r).exists()]
    if missing:
        raise SystemExit(f"bundle inputs missing under {sim_dir}: {missing}")
    if hashlib.sha256((sim_dir / "bin/simon").read_bytes()).hexdigest() != FROZEN_BINARY_SHA256:
        raise SystemExit("refusing to bundle a binary that is not the frozen one")
    tmp = out.with_suffix(".tmp")
    cmd = ["tar", "--use-compress-program=gzip -n", "--dereference", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner", "-cf", str(tmp),
           "-C", str(stage), "code", "-C", str(sim_dir.parent), *[f"{sim_dir.name}/{r}" for r in rel]]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    shutil.rmtree(stage, ignore_errors=True)
    return {"path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "sim_dir_name": sim_dir.name,
            "n_workloads": len(rel) - 6}


# ---------------------------------------------------------------------------------------------- CLI
def _read_stdin_json() -> dict[str, Any]:
    raw = sys.stdin.buffer.read(1_000_000)
    return json.loads(raw.decode("utf-8")) if raw.strip() else {}


def rpc_dispatch(q: Queue, argv: list[str], stdin: BinaryIO, stdout: BinaryIO) -> int:
    """Entry point of the forced command. `argv` comes from SSH_ORIGINAL_COMMAND; nothing else is reachable."""
    if not argv or argv[0] not in RPC_VERBS or any(not TOKEN_RE.match(a) for a in argv):
        stdout.write(b'{"error": "forbidden"}\n')
        return 2
    verb, args = argv[0], argv[1:]

    def reply(obj: dict[str, Any]) -> int:
        stdout.write((json.dumps(obj) + "\n").encode("utf-8"))
        return 0

    if verb == "ping":
        return reply({"pong": True, "server_time": time.time()})
    if verb == "bundle":
        path = Path(q.meta("bundle_path", "") or "")
        if not path.is_file():
            return reply({"error": "no bundle built"})
        with open(path, "rb") as f:
            shutil.copyfileobj(f, stdout)
        return 0
    if verb == "hello":
        return reply(q.hello(json.loads(stdin.read(1_000_000) or b"{}")))
    if len(args) < 1:
        return reply({"error": "worker_id required"})
    wid = args[0]
    if verb == "canary":
        return reply(q.canary(wid, json.loads(stdin.read(1_000_000) or b"{}")))
    if verb == "claim":
        return reply(q.claim(wid, int(args[1]) if len(args) > 1 else 1))
    if verb == "heartbeat":
        return reply(q.heartbeat(wid, args[1:]))
    if verb == "fail":
        payload = json.loads(stdin.read(1_000_000) or b"{}")
        return reply(q.fail(wid, args[1], str(payload.get("reason", "")), bool(payload.get("free_retry", False))))
    if verb == "complete":
        return reply(q.complete(wid, args[1], stdin.read(MAX_RESULT_BYTES + 1)))
    return reply({"error": "forbidden"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path, default=Path(os.environ.get("COBASQ_HOME", str(Path.home() / "research/cobasq"))))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rpc", help="forced-command entry; reads SSH_ORIGINAL_COMMAND")
    p = sub.add_parser("local", help="same verbs for a worker on the coordinator host itself")
    p.add_argument("rpc_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("init")
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--canary-metrics", type=Path, required=True, help="discrete_metrics.json of the frozen canary run")
    p.add_argument("--budget-core-h", type=float, default=0.0)
    p = sub.add_parser("bundle-build")
    p.add_argument("--sim-dir", type=Path, required=True)
    p.add_argument("--code-dir", type=Path, required=True)
    p = sub.add_parser("enqueue")
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--prereg", type=Path, required=True)
    p.add_argument("--prereg-sha256", type=str, required=True, help="hash of the COMMITTED pre-registration; must equal the file given")
    p = sub.add_parser("status")
    p.add_argument("--json", action="store_true")
    sub.add_parser("workers")
    sub.add_parser("reap")
    p = sub.add_parser("drain")
    p.add_argument("state", choices=["on", "off"])
    p = sub.add_parser("set-budget")
    p.add_argument("core_h", type=float)
    sub.add_parser("requeue-failed")
    p = sub.add_parser("finalize-audits")
    p.add_argument("--allow-single-host", action="store_true")
    p = sub.add_parser("authorized-key-line")
    p.add_argument("--pubkey", type=Path, required=True)
    args = ap.parse_args(argv)
    q = Queue(args.home)

    if args.cmd == "rpc":
        return rpc_dispatch(q, shlex.split(os.environ.get("SSH_ORIGINAL_COMMAND", "")), sys.stdin.buffer, sys.stdout.buffer)
    if args.cmd == "local":
        return rpc_dispatch(q, list(args.rpc_args), sys.stdin.buffer, sys.stdout.buffer)
    if args.cmd == "init":
        disc = json.loads(args.canary_metrics.read_text())
        key = str(disc["workload"]).replace("openb_pod_list_", "")
        q.set_meta("results_root", args.results_root.resolve())
        q.set_meta("canary_curve_sha256", curve_sha256(disc))
        q.set_meta("canary_job", json.dumps({"experiment": "E4x_canary", "workload": key, "arm": disc["arm"], "seed": int(disc["seed"]), "shuffle": True}))
        q.set_meta("budget_core_h", args.budget_core_h)
        print(json.dumps({"canary": q.meta("canary_job"), "canary_curve_sha256": q.meta("canary_curve_sha256"), "results_root": q.meta("results_root")}))
        return 0
    if args.cmd == "bundle-build":
        b = build_bundle(args.home, args.sim_dir.resolve(), args.code_dir.resolve())
        q.set_meta("bundle_path", b["path"]), q.set_meta("bundle_sha256", b["sha256"]), q.set_meta("bundle_bytes", b["bytes"])
        q.set_meta("bundle_sim_dir_name", b["sim_dir_name"])
        print(json.dumps(b))
        return 0
    if args.cmd == "enqueue":
        got = hashlib.sha256(args.prereg.read_bytes()).hexdigest()
        if got != args.prereg_sha256:
            raise SystemExit(f"pre-registration on this host ({got[:16]}...) is not the committed one ({args.prereg_sha256[:16]}...)")
        jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
        print(json.dumps(q.enqueue(jobs, args.prereg.name, got)))
        return 0
    if args.cmd in ("status", "workers"):
        s = q.status()
        if args.cmd == "workers":
            s = {"workers": s["workers"]}
        if getattr(args, "json", False) or args.cmd == "workers":
            print(json.dumps(s, indent=2))
        else:
            print(f"jobs: {s['totals']} | consumed {s['consumed_core_h']} core-h, remaining est {s['remaining_est_core_h']} core-h, budget {s['budget_core_h'] or 'none'} | drain={s['drain']}")
            for e, d in sorted(s["by_experiment"].items()):
                print(f"  {e:18s} {d}")
            for w in s["workers"]:
                print(f"  worker {w['worker_id']:34s} {w['kind']:6s} slots={w['slots']} stable={w['stable']} canary={w['canary_state']} done={w['jobs_done']} failed={w['jobs_failed']} core_h={w['core_h']} idle_s={w['idle_s']}")
            for a in s["alerts"]:
                print(f"  ALERT {a['event']} {a['worker_id']} {a['job_key']} {a['detail']}")
        return 0
    if args.cmd == "reap":
        print(json.dumps({"reaped": q.reap()}))
        return 0
    if args.cmd == "drain":
        q.set_meta("drain", "1" if args.state == "on" else "0")
        return 0
    if args.cmd == "set-budget":
        q.set_meta("budget_core_h", args.core_h)
        return 0
    if args.cmd == "requeue-failed":
        n = q.db.execute("UPDATE jobs SET state='pending', attempts=0, last_error=NULL WHERE state='failed'").rowcount
        print(json.dumps({"requeued": n}))
        return 0
    if args.cmd == "finalize-audits":
        if not args.allow_single_host:
            raise SystemExit("audit jobs wait for a second host; pass --allow-single-host to accept single-host results")
        n = q.db.execute("UPDATE jobs SET state='done', last_error='audit skipped: single host' WHERE state='audit_pending'").rowcount
        q.event(None, None, "audits_skipped_single_host", str(n))
        print(json.dumps({"finalized_without_second_host": n}))
        return 0
    if args.cmd == "authorized-key-line":
        pub = args.pubkey.read_text().strip()
        me = Path(__file__).resolve()
        print(f'restrict,command="COBASQ_HOME={args.home} /usr/bin/python3 {me} rpc" {pub}')
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
