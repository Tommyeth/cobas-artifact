#!/usr/bin/env python3
"""Export every job that the queue ran twice (audit jobs and duplicate uploads) with both M1 values
(`src/multitrace/sched/cobasq_export_repeats.py`). Read-only on the queue; standard library only.

The first result is the one kept on disk; for a differing second run the queue stores only its M1 and curve hash.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import statistics
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", type=Path, default=Path(os.environ.get("COBASQ_HOME", str(Path.home() / "research/cobasq"))))
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = sqlite3.connect(f"file:{args.home / 'queue.sqlite'}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    pairs = []
    rows = c.execute("select job_key, experiment, split, arm, workload, seed, state, run_id, m1_alloc_pct from jobs "
                     "where state='mismatch' or (audit=1 and state='done' and first_worker is not null) order by job_key")
    for r in rows:
        hosts = [e[0] for e in c.execute("select worker_id from events where job_key=? and event='completed' order by ts", (r["job_key"],))]
        if r["state"] == "done":
            first = second = float(r["m1_alloc_pct"])
        else:
            hit = glob.glob(str(args.results_root / "fgd23" / r["experiment"] / r["split"] / r["arm"] / r["run_id"] / "discrete_metrics.json"))
            first = float(json.load(open(hit[0]))["m1_alloc_pct"]) if hit else None
            second = float(r["m1_alloc_pct"])
        pairs.append({"job_key": r["job_key"], "arm": r["arm"], "workload": r["workload"], "seed": r["seed"], "hosts": hosts,
                      "identical_curve": r["state"] == "done", "m1_first": first, "m1_second": second,
                      "diff_pp": None if first is None else round(second - first, 4)})
    diffs = [abs(p["diff_pp"]) for p in pairs if not p["identical_curve"] and p["diff_pp"] is not None]
    by_arm: dict[str, dict[str, int]] = {}
    for p in pairs:
        d = by_arm.setdefault(p["arm"], {"identical": 0, "different": 0})
        d["identical" if p["identical_curve"] else "different"] += 1
    out = {"n_pairs": len(pairs), "n_identical": sum(p["identical_curve"] for p in pairs), "n_different": sum(not p["identical_curve"] for p in pairs),
           "abs_diff_pp_max": max(diffs) if diffs else 0.0, "abs_diff_pp_median_among_different": statistics.median(diffs) if diffs else 0.0,
           "arms_with_a_difference": sorted(a for a, d in by_arm.items() if d["different"]), "by_arm": by_arm, "pairs": pairs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("n_pairs", "n_identical", "n_different", "abs_diff_pp_max", "abs_diff_pp_median_among_different")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
