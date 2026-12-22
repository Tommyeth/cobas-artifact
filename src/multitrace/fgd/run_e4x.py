"""E4x runner: executes jobs of the post-freeze sensitivity suite through the frozen `run_e4_suite.run_one_fgd_job`
(`src/multitrace/fgd/run_e4x.py`). Pre-registration: PREREG_E4X.md.

The unit of work is ONE job in ONE process (`--one-job`), which is what the host-a scheduler hands to workers.
New arms are injected into the frozen runner's ARMS table in that process only; the frozen file is not modified.

  --list                       experiments, run counts and estimated core-hours (works on any host)
  --emit-jobs FILE             write the job list as JSON lines for the scheduler (works on any host)
  --smoke                      one run per new arm on `default`, seed 42, split `smoke`
  --experiments a,b --workers N   run locally with a process pool
  --one-job '<json>'           run exactly one job and exit
  --prepare-inputs             build shared input folders once (call before running jobs in parallel)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e4x_registry as reg  # noqa: E402

FROZEN_BINARY_SHA256 = "52b2a6bfb832e70343da30162c09e68f3ef408dd13ef770222e0b6ced2bedc69"
FROZEN_SUITE_SHA256_PREFIX = "74f25a7194d949d8"
EXIT_POLICY, EXIT_FROZEN, EXIT_GATE, EXIT_JOB = 2, 3, 4, 5


def _load_base() -> Any:
    import run_e4_suite as base  # frozen runner (needs numpy / pandas / yaml)

    sha = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    if not sha.startswith(FROZEN_SUITE_SHA256_PREFIX):
        raise SystemExit(f"run_e4_suite.py differs from the frozen runner (sha256 {sha[:16]}...)")
    return base


def check_binary(sim_dir: Path) -> str:
    recorded = (sim_dir / "bin/simon.sha256").read_text().strip()
    actual = hashlib.sha256((sim_dir / "bin/simon").read_bytes()).hexdigest()
    if recorded != FROZEN_BINARY_SHA256 or actual != FROZEN_BINARY_SHA256:
        raise SystemExit(f"simulator binary is not the frozen one ({actual[:16]}...)")
    return actual


def prepare_all_node_inputs(base: Any, sim_dir: Path, workloads: list[str]) -> None:
    """1,523-node input folders for workloads outside the frozen DEV/CONFIRM lists (same layout as the frozen runner)."""
    base.prepare_all_node_1523_variants(sim_dir)
    node_yaml = sim_dir / "data/node_yaml/openb_node_list_all_node.yaml"
    for w in workloads:
        src_pod = sim_dir / f"data/openb_pod_list_{w}/openb_pod_list_{w}.yaml"
        dst_dir = sim_dir / "data_all1523" / f"openb_pod_list_{w}"
        dst_pod = dst_dir / f"openb_pod_list_{w}.yaml"
        if src_pod.exists() and not dst_pod.exists():
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(node_yaml, dst_dir / "openb_node_list_all_node.yaml")
            os.symlink(src_pod.resolve(), dst_pod)


def _install_unshuffled(base: Any) -> None:
    """Process-wide: make the frozen runner pass --shuffle-pod=false. Safe because one process runs one job."""
    real_run = subprocess.run

    def run(cmd: Any, *a: Any, **k: Any) -> Any:
        if isinstance(cmd, list) and "--shuffle-pod=true" in cmd:
            cmd = ["--shuffle-pod=false" if c == "--shuffle-pod=true" else c for c in cmd]
        return real_run(cmd, *a, **k)

    base.subprocess = types.SimpleNamespace(run=run)


def _recorded_shuffle_flag(run_dir: Path) -> str | None:
    for p in sorted(run_dir.glob("*.yaml")) + sorted(run_dir.glob("*/*.yaml")):
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "shufflePod" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            continue
    return None


def run_job(job: dict[str, Any], sim_dir: Path, results_root: Path, py310: str, gomemlimit: str) -> dict[str, Any]:
    base = _load_base()
    bin_sha = check_binary(sim_dir)
    arm_id, workload, seed = job["arm"], job["workload"], int(job["seed"])
    spec = reg.resolve_arm(arm_id, base.ARMS)
    base.ARMS[arm_id] = spec
    if not (sim_dir / f"data/openb_pod_list_{workload}/openb_pod_list_{workload}.yaml").exists():
        raise SystemExit(f"simulator inputs missing for workload {workload}")
    if spec["cluster"] != "gpu_1213":
        prepare_all_node_inputs(base, sim_dir, [workload])
    shuffle = bool(job.get("shuffle", True))
    if not shuffle:
        _install_unshuffled(base)

    disc = base.run_one_fgd_job(sim_dir, results_root, py310, bin_sha, job["experiment"], job["split"],
                                workload, arm_id, seed, True, gomemlimit)
    run_dir = results_root / "fgd23" / job["experiment"] / job["split"] / arm_id / disc["run_id"]
    recorded = _recorded_shuffle_flag(run_dir) if run_dir.exists() else None
    if not shuffle and recorded is not None and recorded.lower() != "false":
        raise SystemExit(f"job asked for unshuffled pods but the generated config says shufflePod={recorded}")
    if run_dir.exists():
        (run_dir / "job_spec.json").write_text(json.dumps({
            "job": job, "job_key": reg.job_key(job), "arm_config_sha256": reg.arm_config_sha256(spec),
            "arm_is_frozen": arm_id in reg.FROZEN_ARM_IDS, "shuffle_requested": shuffle, "shuffle_recorded": recorded,
            "binary_sha256": bin_sha, "host": platform.node(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"run_id": disc["run_id"], "run_dir": str(run_dir), "m1_alloc_pct": disc["m1_alloc_pct"], "wall_s": disc.get("wall_s")}


def _spawn(job: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], int, str]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--one-job", json.dumps(job), "--sim-dir", str(args.sim_dir),
           "--results-root", str(args.results_root), "--py310", args.py310, "--gomemlimit", args.gomemlimit]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return job, r.returncode, (r.stdout + r.stderr)[-1500:]


def run_pool(jobs: list[dict[str, Any]], args: argparse.Namespace) -> int:
    print(f"=== E4x: {len(jobs)} jobs, workers={args.workers} ===", flush=True)
    n_ok = n_fail = 0
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for job, rc, tail in ex.map(lambda j: _spawn(j, args), jobs):
            if rc == 0:
                n_ok += 1
                print(f"[OK]   {reg.job_key(job)}", flush=True)
            else:
                n_fail += 1
                print(f"[FAIL] {reg.job_key(job)} rc={rc}\n{tail}", flush=True)
    print(f"=== E4X_POOL_DONE ok={n_ok} failed={n_fail} elapsed_s={time.monotonic() - t0:.0f} ===", flush=True)
    return 0 if n_fail == 0 else EXIT_JOB


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--emit-jobs", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prepare-inputs", action="store_true",
                    help="build the 1,523-node input folders for every workload once, before jobs run in parallel")
    ap.add_argument("--experiments", type=str, default="")
    ap.add_argument("--one-job", type=str, default="")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--sim-dir", type=Path, default=Path.home() / "research/fgd-cobas-build/sim")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--py310", type=str, default=str(Path.home() / "research/envs/fgd-sim/.venv/bin/python"))
    ap.add_argument("--gomemlimit", type=str, default="2500MiB")
    ap.add_argument("--gate-file", type=Path, default=None, help="default: <results-root>/fgd23/_gates/e4b_r0_gate.json")
    ap.add_argument("--skip-gate-check", action="store_true", help="for scheduler workers that passed their own canary")
    args = ap.parse_args()
    exp_ids = [e.strip() for e in args.experiments.split(",") if e.strip()]
    for e in exp_ids:
        if e not in reg.EXPERIMENTS:
            raise SystemExit(f"unknown experiment {e}; known: {sorted(reg.EXPERIMENTS)}")

    if args.list:
        rows = reg.summarise(exp_ids or None)
        for r in rows:
            print(f"{r['exp_id']:18s} prio={r['priority']} runs={r['runs']:5d} est_core_h={r['est_core_h']:8.1f} "
                  f"(inferred part {r['est_core_h_inferred_part']:7.1f})  {r['title']}")
        print(f"{'TOTAL':18s}        runs={sum(r['runs'] for r in rows):5d} est_core_h={sum(r['est_core_h'] for r in rows):8.1f} "
              f"(inferred part {sum(r['est_core_h_inferred_part'] for r in rows):7.1f})")
        return 0
    if args.emit_jobs is not None:
        jobs = [j for e in (exp_ids or sorted(reg.EXPERIMENTS)) for j in reg.build_jobs(e)]
        args.emit_jobs.parent.mkdir(parents=True, exist_ok=True)
        args.emit_jobs.write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs), encoding="utf-8")
        print(f"wrote {len(jobs)} jobs to {args.emit_jobs}")
        return 0

    if platform.system() == "Darwin":
        print("ERROR: compute execution on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        return EXIT_POLICY
    args.sim_dir = args.sim_dir.resolve()

    if args.prepare_inputs:
        base = _load_base()
        check_binary(args.sim_dir)
        wls = sorted(p.name.replace("openb_pod_list_", "") for p in (args.sim_dir / "data").glob("openb_pod_list_*") if p.is_dir())
        prepare_all_node_inputs(base, args.sim_dir, wls)
        print(f"PREPARED all-node inputs for {len(wls)} workloads", flush=True)
        return 0
    if args.one_job:
        res = run_job(json.loads(args.one_job), args.sim_dir, args.results_root, args.py310, args.gomemlimit)
        print("JOB_DONE " + json.dumps(res), flush=True)
        return 0

    gate = args.gate_file or (args.results_root / "fgd23/_gates/e4b_r0_gate.json")
    if not args.skip_gate_check and not (gate.exists() and json.loads(gate.read_text(encoding="utf-8")).get("pass")):
        print(f"ERROR: regression gate not passed on this host ({gate})", file=sys.stderr)
        return EXIT_GATE
    if args.smoke:
        return run_pool(reg.build_smoke_jobs(), args)
    if not exp_ids:
        raise SystemExit("nothing to do: give --experiments, --smoke, --one-job, --list or --emit-jobs")
    jobs = [j for e in sorted(exp_ids, key=lambda k: reg.EXPERIMENTS[k]["priority"]) for j in reg.build_jobs(e)]
    return run_pool(jobs, args)


if __name__ == "__main__":
    raise SystemExit(main())
