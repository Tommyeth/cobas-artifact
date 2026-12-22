"""E4b: prospective replication of the E4 primary contrasts on FGD23 workloads never run in this project
(`src/multitrace/fgd/run_e4b_replication.py`). Pre-registration: PREREG_E4B.md.

Thin wrapper around the frozen `run_e4_suite.py`: it reuses `ARMS` and `run_one_fgd_job` unchanged (same binary,
same arm configuration, same flags, same seeds 52..61) and only supplies a different workload list, a separate
experiment tag (`E4b`) and split (`confirm_b`), so nothing under `fgd23/E4/` is touched.

Modes
  --mode gate      R0: re-run two frozen DEV keys under tag `E4b_gate` and compare M1 / x130 with the frozen runs.
  --mode confirm-b the 180 pre-registered runs (6 workloads x 3 arms x 10 seeds); requires a passed gate.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXPERIMENT = "E4b"
SPLIT = "confirm_b"
GATE_EXPERIMENT = "E4b_gate"
# Published FGD23 variants with simulator inputs that no arm of this project has been run on.
WORKLOADS_B = ["cpu037", "cpu072", "cpu235", "cpu300", "gpushare20", "gpuspec05"]
ARMS_B = ["S06p-FGD-online", "S07-CoBAS-k16-online", "R09-CoBAS-R"]
SEEDS_B = list(range(52, 62))
FROZEN_BINARY_SHA256 = "52b2a6bfb832e70343da30162c09e68f3ef408dd13ef770222e0b6ced2bedc69"
FROZEN_SUITE_SHA256_PREFIX = "74f25a7194d949d8"
GATE_KEYS = [("default", "S06p-FGD-online", 42), ("default", "S07-CoBAS-k16-online", 42)]
GATE_TOL_PP = 0.05


def build_jobs() -> list[tuple[str, str, int]]:
    """(workload, arm, seed) in launch order: the two arms of the primary contrast first, CoBAS-R (slowest) last.
    Within a block the order is seed-major so that every workload gains seeds evenly."""
    jobs: list[tuple[str, str, int]] = []
    for block in (["S06p-FGD-online", "S07-CoBAS-k16-online"], ["R09-CoBAS-R"]):
        for seed in SEEDS_B:
            for w in WORKLOADS_B:
                for arm in block:
                    jobs.append((w, arm, seed))
    return jobs


def arm_config_digest(arms: dict[str, Any], arm_ids: list[str]) -> dict[str, str]:
    return {a: hashlib.sha256(json.dumps(arms[a], sort_keys=True).encode("utf-8")).hexdigest() for a in arm_ids}


def find_frozen_metrics(results_root: Path, workload: str, arm: str, seed: int) -> dict[str, Any] | None:
    """Latest frozen E4 run for the key, searched in the dev and confirm splits."""
    best: tuple[str, dict[str, Any]] | None = None
    for split in ("dev", "confirm"):
        for dm in (results_root / "fgd23" / "E4" / split / arm).glob("*/discrete_metrics.json"):
            if not (dm.parent / "DONE").exists():
                continue
            d = json.loads(dm.read_text(encoding="utf-8"))
            if d.get("workload") != f"openb_pod_list_{workload}" or int(d.get("seed", -1)) != seed:
                continue
            end_utc = ""
            mf = dm.parent / "manifest.json"
            if mf.exists():
                end_utc = str(json.loads(mf.read_text(encoding="utf-8")).get("end_utc", ""))
            if best is None or end_utc >= best[0]:
                best = (end_utc, d)
    return None if best is None else best[1]


def gate_verdict(fresh: dict[str, Any], frozen: dict[str, Any] | None, tol_pp: float = GATE_TOL_PP) -> dict[str, Any]:
    if frozen is None:
        return {"pass": False, "reason": "no frozen run found for this key"}
    d_m1 = float(fresh["m1_alloc_pct"]) - float(frozen["m1_alloc_pct"])
    d_x = float(fresh["alloc_x130_pct"]) - float(frozen["alloc_x130_pct"])
    return {
        "pass": bool(abs(d_m1) <= tol_pp and abs(d_x) <= tol_pp),
        "bit_exact_curve": bool(fresh.get("allo_bins") == frozen.get("allo_bins")),
        "m1_fresh": float(fresh["m1_alloc_pct"]), "m1_frozen": float(frozen["m1_alloc_pct"]), "d_m1_pp": round(d_m1, 4),
        "x130_fresh": float(fresh["alloc_x130_pct"]), "x130_frozen": float(frozen["alloc_x130_pct"]), "d_x130_pp": round(d_x, 4),
        "tol_pp": tol_pp,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["gate", "confirm-b"], required=True)
    ap.add_argument("--sim-dir", type=Path, default=Path.home() / "research/fgd-cobas-build/sim")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--py310", type=str, default=str(Path.home() / "research/envs/fgd-sim/.venv/bin/python"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--gomemlimit", type=str, default="2500MiB")
    args = ap.parse_args()

    if platform.system() == "Darwin":
        print("ERROR: compute execution on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        return 2

    import run_e4_suite as base  # frozen runner; imported lazily so the pure helpers above stay importable anywhere

    sim_dir = args.sim_dir.resolve()
    suite_sha = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    if not suite_sha.startswith(FROZEN_SUITE_SHA256_PREFIX):
        print(f"ERROR: run_e4_suite.py differs from the frozen runner (sha256 {suite_sha[:16]}...)", file=sys.stderr)
        return 3
    bin_sha = (sim_dir / "bin/simon.sha256").read_text().strip()
    actual_bin_sha = hashlib.sha256((sim_dir / "bin/simon").read_bytes()).hexdigest()
    if bin_sha != FROZEN_BINARY_SHA256 or actual_bin_sha != FROZEN_BINARY_SHA256:
        print(f"ERROR: simulator binary is not the frozen one ({actual_bin_sha[:16]}...)", file=sys.stderr)
        return 3
    missing = [w for w in WORKLOADS_B if not (sim_dir / f"data/openb_pod_list_{w}/openb_pod_list_{w}.yaml").exists()]
    if missing:
        print(f"ERROR: simulator inputs missing for {missing}", file=sys.stderr)
        return 3

    gate_path = args.results_root / "fgd23" / "_gates" / "e4b_r0_gate.json"
    t0 = time.monotonic()

    if args.mode == "gate":
        checks = []
        with cf.ThreadPoolExecutor(max_workers=min(args.workers, len(GATE_KEYS))) as ex:
            futs = {
                ex.submit(base.run_one_fgd_job, sim_dir, args.results_root, args.py310, bin_sha, GATE_EXPERIMENT, "gate",
                          w, arm, seed, True, args.gomemlimit): (w, arm, seed)
                for (w, arm, seed) in GATE_KEYS
            }
            for f in cf.as_completed(futs):
                w, arm, seed = futs[f]
                v = gate_verdict(f.result(), find_frozen_metrics(args.results_root, w, arm, seed))
                checks.append({"workload": w, "arm": arm, "seed": seed, **v})
        gate = {"gate_id": "e4b_r0", "pass": bool(all(c["pass"] for c in checks)), "checks": sorted(checks, key=lambda c: c["arm"]),
                "binary_sha256": bin_sha, "suite_sha256": suite_sha, "elapsed_s": round(time.monotonic() - t0, 1)}
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        print("E4B R0 GATE:", json.dumps(gate, indent=2), flush=True)
        return 0 if gate["pass"] else 4

    if not gate_path.exists() or not json.loads(gate_path.read_text(encoding="utf-8")).get("pass"):
        print(f"ERROR: R0 gate not passed ({gate_path}); run --mode gate first", file=sys.stderr)
        return 4

    jobs = build_jobs()
    launch = {
        "experiment": EXPERIMENT, "split": SPLIT, "workloads": WORKLOADS_B, "arms": ARMS_B, "seeds": SEEDS_B,
        "n_jobs": len(jobs), "binary_sha256": bin_sha, "suite_sha256": suite_sha,
        "arm_config_sha256": arm_config_digest(base.ARMS, ARMS_B), "workers": args.workers,
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
    }
    out_root = args.results_root / "fgd23" / EXPERIMENT
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "launch_manifest.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
    print(f"=== E4b: launching {len(jobs)} runs with workers={args.workers} ===", flush=True)

    n_ok = n_fail = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(base.run_one_fgd_job, sim_dir, args.results_root, args.py310, bin_sha, EXPERIMENT, SPLIT,
                          w, arm, seed, True, args.gomemlimit) for (w, arm, seed) in jobs]
        for f in cf.as_completed(futs):
            try:
                f.result()
                n_ok += 1
            except Exception as exc:  # reported, never silently retried with another seed
                n_fail += 1
                print(f"[ERROR] permanent job failure: {exc}", flush=True)
    print(f"=== E4B_ALL_DONE ok={n_ok} failed={n_fail} elapsed_s={time.monotonic() - t0:.0f} ===", flush=True)
    return 0 if n_fail == 0 else 5


if __name__ == "__main__":
    raise SystemExit(main())
