#!/usr/bin/env python3
"""Write the E4x job lists for the cobasq queue, with the arm-configuration hash the coordinator checks on upload
(`src/multitrace/sched/cobasq_make_joblists.py`). Run on the coordinator with an interpreter that can import the
frozen runner (numpy / pandas / yaml).

  $COBASQ_HOME/jobs_smoke.jsonl   one run per new arm (PREREG_E4X.md section 4)
  $COBASQ_HOME/jobs_e4x.jsonl     the ten experiments in priority order
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fgd"))

import e4x_registry as reg  # noqa: E402
import run_e4_suite as base  # noqa: E402


def with_sha(jobs: list[dict]) -> list[dict]:
    for j in jobs:
        j["arm_config_sha256"] = reg.arm_config_sha256(reg.resolve_arm(j["arm"], base.ARMS))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", type=Path, default=Path(os.environ.get("COBASQ_HOME", str(Path.home() / "research/cobasq"))))
    ap.add_argument("--sim-dir", type=Path, default=Path.home() / "research/fgd-cobas-build/sim")
    args = ap.parse_args()

    smoke = with_sha(reg.build_smoke_jobs())
    order = sorted(reg.EXPERIMENTS, key=lambda k: (reg.EXPERIMENTS[k]["priority"], k))
    jobs = with_sha([j for e in order for j in reg.build_jobs(e)])
    (args.home / "jobs_smoke.jsonl").write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in smoke))
    (args.home / "jobs_e4x.jsonl").write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))

    data = args.sim_dir / "data"
    missing = sorted({j["workload"] for j in jobs if not (data / f"openb_pod_list_{j['workload']}" / f"openb_pod_list_{j['workload']}.yaml").exists()})
    man = data / "crossfactor_manifest.json"
    if man.exists():
        for name, w in json.loads(man.read_text())["workloads"].items():
            print(f"{name:10s} pods={w['n_pods']:6d} gpu_pods={w['n_gpu_pods']:5d} multi_gpu={w['n_multi_gpu_pods']:4d} "
                  f"gpu_demand={w['gpu_demand']:8.1f} cpu_only_cores={w['cpu_only_cpu_cores']:6d}")
    print(f"smoke jobs {len(smoke)} | e4x jobs {len(jobs)} | est core-h {sum(j['est_core_s'] for j in jobs) / 3600:.0f} | workloads without inputs: {missing}")
    return 0 if not missing else 3


if __name__ == "__main__":
    raise SystemExit(main())
