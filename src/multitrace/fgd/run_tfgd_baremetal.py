"""Standalone Bare-Metal Single-Core (`taskset -c 0`) T-fgd Timing Benchmark
(`src/multitrace/fgd/run_tfgd_baremetal.py`).

Executes 5 cyclic Latin-square rounds across 7 core scheduling policies on an idle/pinned
physical core, writing canonical `manifest.json`, `results.json`, and `DONE` under
`{results_root}/fgd23/E10/dev/T-fgd-latin-square-timing/{run_id}/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e4_suite as e4  # noqa: E402

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", type=Path, required=True)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--py310", type=str, required=True)
    ap.add_argument("--core-id", type=str, default="0")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--host-label", type=str, default="cloudlab-baremetal-taskset")
    args = ap.parse_args()

    sim_dir = args.sim_dir.resolve()
    bin_sha = (sim_dir / "bin/simon.sha256").read_text().strip()
    key_obj = {"dataset": "fgd23", "experiment": "E10", "split": "dev", "arm": "T-fgd-latin-square-timing"}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = args.results_root / "fgd23/E10/dev/T-fgd-latin-square-timing" / run_id
    if (out_dir / "DONE").exists():
        print(f"T-fgd already DONE at {out_dir}", flush=True)
        return

    t0 = time.monotonic()
    timing_arms = [
        "S05-BestFit",
        "S16-SynergyProp",
        "S17-TetrisMem",
        "S06p-FGD-online",
        "S08-CoBAS-noJoint-online",
        "S07-CoBAS-k16-online",
        "R09-CoBAS-R",
    ]
    k_arms = len(timing_arms)
    t_work = args.results_root / "fgd23/E10/_tmp_tfgd"
    ckpt_dir = args.results_root / "fgd23/E10/_ckpt_tfgd"
    t_work.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    round_rows: list[dict[str, Any]] = []

    for r_idx in range(args.rounds):
        ckpt_file = ckpt_dir / f"round_{r_idx}_{bin_sha[:12]}.json"
        if ckpt_file.exists():
            saved_rows = json.loads(ckpt_file.read_text(encoding="utf-8"))
            round_rows.extend(saved_rows)
            print(f"[T-fgd Round {r_idx}] Loaded from checkpoint {ckpt_file.name}", flush=True)
            continue
        seed = 42 + r_idx
        order = [timing_arms[(r_idx + j) % k_arms] for j in range(k_arms)]
        r_times: dict[str, float] = {}
        for arm_id in order:
            arm_spec = e4.ARMS[arm_id]
            tmp_d = t_work / f"r{r_idx}_{arm_id}"
            shutil.rmtree(tmp_d, ignore_errors=True)
            tmp_d.mkdir(parents=True, exist_ok=True)

            ext_cfg = json.loads(json.dumps(arm_spec["ext_cfg"]))
            ext_cfg["seed"] = seed
            ext_cfg.setdefault("instrumentation", {})["fastReport"] = True
            ext_path = tmp_d / "ext.json"
            ext_path.write_text(json.dumps(ext_cfg), encoding="utf-8")

            p_flag, p_wt = arm_spec["policy_flag"]
            cmd = [
                "taskset", "-c", str(args.core_id),
                args.py310, "scripts/generate_config_and_run.py",
                "-d", str(tmp_d), "-e", "-b",
                "-f", "data/openb_pod_list_default",
                p_flag, p_wt, *arm_spec["extra_flags"],
                "-tune", "1.3", "-tuneseed", str(seed),
                "--shuffle-pod=true",
                "--cobas-ext-config", str(ext_path),
                "--fastreport",
            ]
            env = os.environ.copy()
            env.update({
                "GOMAXPROCS": "1",
                "GOGC": "100",
                "GOMEMLIMIT": "4500MiB",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "0",
            })
            ts0 = time.perf_counter()
            subprocess.run(cmd, cwd=sim_dir, env=env, check=True, capture_output=True)
            wall = time.perf_counter() - ts0
            r_times[arm_id] = wall
            shutil.rmtree(tmp_d, ignore_errors=True)

        fgd_t = r_times["S06p-FGD-online"]
        cur_rows = []
        for arm_id, wt in r_times.items():
            cur_rows.append({
                "round": r_idx,
                "seed": seed,
                "arm": arm_id,
                "wall_s_10866_pods": round(wt, 4),
                "ms_per_pod_total": round(1000.0 * wt / 10866.0, 4),
                "ratio_vs_fgd_online": round(wt / fgd_t, 5),
                "log_ratio_vs_fgd": round(math.log(wt / fgd_t), 6),
            })
        ckpt_file.write_text(json.dumps(cur_rows, indent=2) + "\n", encoding="utf-8")
        round_rows.extend(cur_rows)
        print(
            f"[T-fgd Round {r_idx}] FGD={fgd_t:.2f}s | CoBAS-k16={r_times['S07-CoBAS-k16-online']:.2f}s "
            f"(ratio={r_times['S07-CoBAS-k16-online']/fgd_t:.3f}x) | CoBAS-R={r_times['R09-CoBAS-R']:.2f}s",
            flush=True,
        )

    shutil.rmtree(t_work, ignore_errors=True)
    df_t = pd.DataFrame(round_rows)
    summary_by_arm = []
    for arm_id, grp in df_t.groupby("arm"):
        lrs = grp["log_ratio_vs_fgd"].to_numpy()
        gmean_ratio = float(np.exp(np.mean(lrs)))
        se = float(np.std(lrs, ddof=1) / math.sqrt(len(lrs))) if len(lrs) > 1 else 0.0
        summary_by_arm.append({
            "arm": arm_id,
            "n_rounds": len(grp),
            "geomean_ratio_vs_fgd_online": round(gmean_ratio, 4),
            "ci95_ratio_lo": round(float(np.exp(np.mean(lrs) - 1.96 * se)), 4),
            "ci95_ratio_hi": round(float(np.exp(np.mean(lrs) + 1.96 * se)), 4),
            "median_ms_per_pod": round(float(grp["ms_per_pod_total"].median()), 4),
        })

    payload = {
        "binary_sha256": bin_sha,
        "host_class": args.host_label,
        "hostname": platform.node(),
        "summary_by_arm": summary_by_arm,
        "per_round_rows": round_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man = {
        "schema_version": 1,
        "run_id": run_id,
        "dataset": "fgd23",
        "experiment": "E10",
        "split": "dev",
        "arm": "T-fgd-latin-square-timing",
        "end_utc": end_utc,
        "exit_code": 0,
        "metrics": [
            {
                "name": "cobas_k16_vs_fgd_ratio",
                "value": next(x["geomean_ratio_vs_fgd_online"] for x in summary_by_arm if x["arm"] == "S07-CoBAS-k16-online"),
                "unit": "1",
                "provenance": "simulated(policy=S07-CoBAS-k16-online)",
            }
        ],
    }
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": end_utc}) + "\n",
        encoding="utf-8",
    )
    print(f"=== T-fgd COMPLETE -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
