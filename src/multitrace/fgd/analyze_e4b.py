"""E4b analysis: paired contrasts on the six replication workloads, alone and pooled with the frozen 12
(`src/multitrace/fgd/analyze_e4b.py`). Pre-registration: PREREG_E4B.md. Written before any E4b run.

Estimators are the frozen ones (`report/build_all_stats_and_tables.exact_wilcoxon_hl`): per workload, the mean over
seeds of the paired M1 difference; across workloads, mean, Hodges-Lehmann estimate with exact CI, win/loss split and
the exact two-sided sign-flip Wilcoxon p. The frozen 12 workloads enter through
`results_summary/fgd23_e4_workload_arm_summary.csv` (seed-averaged M1 per workload and arm), which is not recomputed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))

from build_all_stats_and_tables import exact_wilcoxon_hl, workload_family  # noqa: E402
from run_e4b_replication import ARMS_B, EXPERIMENT, SEEDS_B, SPLIT, WORKLOADS_B  # noqa: E402

FGD, K16, R = "S06p-FGD-online", "S07-CoBAS-k16-online", "R09-CoBAS-R"
CONTRASTS = [
    ("E4B-P", K16, FGD, "primary: direct CoBAS-k16 vs FGD-online"),
    ("E4B-K1", R, FGD, "key secondary: CoBAS-R vs FGD-online"),
    ("E4B-K3", R, K16, "secondary: CoBAS-R vs CoBAS-k16"),
]
# PREREG_E4B.md section 5: prospective test of the family claim made after the frozen 12 were unsealed.
PREDICTED_POSITIVE = ["cpu235", "cpu300", "gpushare20", "gpuspec05"]
NO_PREDICTION = ["cpu037", "cpu072"]
ALPHA = 0.05


def load_e4b_runs(results_root: Path) -> pd.DataFrame:
    rows = []
    for arm in ARMS_B:
        seen: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
        for dm in (results_root / "fgd23" / EXPERIMENT / SPLIT / arm).glob("*/discrete_metrics.json"):
            if not (dm.parent / "DONE").exists():
                continue
            d = json.loads(dm.read_text(encoding="utf-8"))
            mf = dm.parent / "manifest.json"
            end_utc = str(json.loads(mf.read_text(encoding="utf-8")).get("end_utc", "")) if mf.exists() else ""
            k = (str(d["workload"]).replace("openb_pod_list_", ""), int(d["seed"]))
            if k not in seen or end_utc >= seen[k][0]:
                seen[k] = (end_utc, d)
        for (wl, seed), (_, d) in sorted(seen.items()):
            inv = d.get("invariants", {})
            ic = inv.get("invariant_counts", {})
            rows.append({
                "workload": wl, "family": workload_family(wl), "arm": arm, "seed": seed,
                "m1_alloc_pct": float(d["m1_alloc_pct"]), "alloc_x130_pct": float(d["alloc_x130_pct"]),
                "frag_x130_pct": float(d["frag_x130_pct"]), "wall_s": float(d.get("wall_s", 0.0)),
                "moves_committed": int(inv.get("moves_committed", 0)), "rollback_events": int(inv.get("rollback_events", 0)),
                "prior_max_idx_violations": int(inv.get("prior_max_idx_violations", 0)),
                "fatal_invariants": int(ic.get("gpu_on_cpu_node", 0)) + int(ic.get("budget_exceeded", 0)),
            })
    return pd.DataFrame(rows)


def completeness(df: pd.DataFrame) -> dict[str, Any]:
    expected = {(w, a, s) for w in WORKLOADS_B for a in ARMS_B for s in SEEDS_B}
    got = set(zip(df["workload"], df["arm"], df["seed"])) if len(df) else set()
    return {
        "n_expected": len(expected), "n_done": len(got & expected),
        "missing": sorted(expected - got)[:50], "unexpected": sorted(got - expected)[:50],
        "prior_leak_violations": int(df["prior_max_idx_violations"].sum()) if len(df) else 0,
        "fatal_invariant_violations": int(df["fatal_invariants"].sum()) if len(df) else 0,
    }


def per_workload_diffs(df: pd.DataFrame, treat: str, ctrl: str) -> pd.Series:
    """Mean over seeds of the paired (same workload, same seed) M1 difference, one value per workload."""
    piv = df.pivot_table(index=["workload", "seed"], columns="arm", values="m1_alloc_pct")
    paired = piv[[treat, ctrl]].dropna()
    return (paired[treat] - paired[ctrl]).groupby(level="workload").mean()


def frozen_diffs(summary_csv: Path, treat: str, ctrl: str) -> pd.Series:
    s = pd.read_csv(summary_csv)
    s = s[s["split"] == "confirm"]
    piv = s.pivot_table(index="workload", columns="arm", values="m1_mean")
    return (piv[treat] - piv[ctrl]).dropna()


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def analyse(df: pd.DataFrame, summary_csv: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"contrasts": {}}
    for cid, treat, ctrl, desc in CONTRASTS:
        new = per_workload_diffs(df, treat, ctrl).reindex(WORKLOADS_B)
        old = frozen_diffs(summary_csv, treat, ctrl)
        pooled = pd.concat([old, new.dropna()])
        out["contrasts"][cid] = {
            "description": desc, "arm_treat": treat, "arm_ctrl": ctrl,
            "per_workload_new": {w: (None if pd.isna(v) else round(float(v), 4)) for w, v in new.items()},
            "new6": exact_wilcoxon_hl(new.dropna().to_numpy()),
            "frozen12": exact_wilcoxon_hl(old.to_numpy()),
            "pooled18": exact_wilcoxon_hl(pooled.to_numpy()),
            "by_family_new": {f: round(float(v), 4) for f, v in new.dropna().groupby(workload_family).mean().items()},
            "predicted_positive_hits": int(sum(float(new[w]) > 0 for w in PREDICTED_POSITIVE if not pd.isna(new[w]))),
            "predicted_positive_n": int(sum(not pd.isna(new[w]) for w in PREDICTED_POSITIVE)),
            "no_prediction_values": {w: (None if pd.isna(new[w]) else round(float(new[w]), 4)) for w in NO_PREDICTION},
        }
    # R2: Holm over the two pooled tests that may change the manuscript's wording
    ids = ["E4B-P", "E4B-K1"]
    padj = holm([float(out["contrasts"][i]["pooled18"]["p_exact_twosided"]) for i in ids])
    for i, p in zip(ids, padj):
        c = out["contrasts"][i]
        c["pooled18_p_holm"] = round(p, 8)
        same_sign = (c["new6"]["mean"] is not None) and (np.sign(c["new6"]["mean"]) == np.sign(c["frozen12"]["mean"]))
        c["R1_direction_replicated"] = bool(same_sign)
        c["R2_pooled_significant"] = bool(p < ALPHA)
        c["verdict"] = (
            "supported on 18 held-out workloads" if (p < ALPHA and c["pooled18"]["mean"] > 0)
            else "no significant difference from FGD-online on 18 held-out workloads" if p >= ALPHA
            else "significantly worse than FGD-online on 18 held-out workloads"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--frozen-summary-csv", type=Path, required=True, help="results_summary/fgd23_e4_workload_arm_summary.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-incomplete", action="store_true", help="interim look for monitoring only; output is flagged")
    args = ap.parse_args()

    df = load_e4b_runs(args.results_root)
    comp = completeness(df)
    complete = comp["n_done"] == comp["n_expected"] and comp["fatal_invariant_violations"] == 0 and comp["prior_leak_violations"] == 0
    if not complete and not args.allow_incomplete:
        print("E4b incomplete or invariant violations; no contrasts computed:", json.dumps(comp, indent=2))
        return 3
    res = {"experiment": EXPERIMENT, "prereg": "PREREG_E4B.md", "complete": bool(complete), "completeness": comp,
           "runs_per_arm": df.groupby("arm").size().to_dict() if len(df) else {},
           "wall_s_median_by_arm": df.groupby("arm")["wall_s"].median().round(1).to_dict() if len(df) else {}}
    if complete:
        res.update(analyse(df, args.frozen_summary_csv))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    df.to_csv(args.out.with_suffix(".runs.csv"), index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "contrasts"}, indent=2, default=str))
    for cid, c in res.get("contrasts", {}).items():
        print(cid, "new6", {k: c["new6"][k] for k in ("mean", "hl_median", "n_pos", "n_neg", "p_exact_twosided")},
              "pooled18", {k: c["pooled18"][k] for k in ("mean", "hl_median", "n_pos", "n_neg", "p_exact_twosided")},
              c.get("verdict", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
