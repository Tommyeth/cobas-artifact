"""E4x analysis: the ten sensitivity experiments of PREREG_E4X.md, read exactly as its section 5 says
(`src/multitrace/fgd/analyze_e4x.py`).

Estimators are the frozen ones: per workload the mean over seeds, across workloads the mean, Hodges-Lehmann estimate
with exact CI, win/loss split and the exact two-sided sign-flip Wilcoxon p (`exact_wilcoxon_hl`).

Inputs
  * frozen confirmation runs, one row per run:  <stats-dir>/fgd23_e4_all2010_runs.csv   (12 held-out workloads)
  * E4b tree fgd23/E4b/confirm_b                (6 further workloads; x2 adds the remaining ten arms there)
  * E4x trees fgd23/E4x/<split>
When the queue ran a job twice the first result is the one on disk; nothing is replaced here.
An experiment whose runs are not all present is reported as incomplete and gets no contrasts.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))

import e4x_registry as reg  # noqa: E402
from build_all_stats_and_tables import bh_adjust, exact_wilcoxon_hl  # noqa: E402

FGD, K16, R = reg.FGD, reg.K16, reg.COBAS_R
R03, K1 = "R03-FGD-fragMultiPod", "S10-CoBAS-k1-online"
NATIVE = [R03, "R01-FGD-cosSim", "R02-FGD-fragOnePod", "R04-FGD-randomVictim"]
DEPTH = [(1, K1), (4, "S07k4-CoBAS-k4-online"), (16, K16), (64, "S07k64-CoBAS-k64-online"), (float("inf"), "S07kinf-CoBAS-kinf-online")]
ALPHA = 0.05
KEEP = ("n", "mean", "sd", "hl_median", "ci95_lo", "ci95_hi", "p_exact_twosided")
METRIC_COLUMN = {"M1_alloc_pct": "m1", "alloc_x130_pct": "x130", "frag_x130_pct": "frag"}


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------
def load_tree(results_root: Path, experiment: str, split: str) -> pd.DataFrame:
    rows = []
    base = results_root / "fgd23" / experiment / split
    for dm in base.glob("*/*/discrete_metrics.json"):
        if not (dm.parent / "DONE").exists() or dm.parent.name.endswith(".tmp"):
            continue
        d = json.loads(dm.read_text(encoding="utf-8"))
        inv = d.get("invariants", {})
        ic = inv.get("invariant_counts", {})
        rows.append({
            "source": f"{experiment}/{split}", "arm": dm.parent.parent.name, "workload": str(d["workload"]).replace("openb_pod_list_", ""),
            "seed": int(d["seed"]), "m1": float(d["m1_alloc_pct"]), "x130": float(d["alloc_x130_pct"]), "frag": float(d["frag_x130_pct"]), "wall_s": float(d.get("wall_s", 0.0)),
            "moves": int(inv.get("moves_committed", 0)), "rollbacks": int(inv.get("rollback_events", 0)),
            "leak": int(inv.get("prior_max_idx_violations", 0)),
            "fatal": int(ic.get("gpu_on_cpu_node", 0)) + int(ic.get("budget_exceeded", 0)),
        })
    df = pd.DataFrame(rows, columns=["source", "arm", "workload", "seed", "m1", "x130", "frag", "wall_s", "moves", "rollbacks", "leak", "fatal"])
    return df.drop_duplicates(["arm", "workload", "seed"], keep="first")


def load_frozen(csv: Path) -> pd.DataFrame:
    f = pd.read_csv(csv)
    f = f[f["split"] == "confirm"]
    return pd.DataFrame({"source": "E4/confirm", "arm": f["arm"], "workload": f["workload"], "seed": f["seed"].astype(int), "m1": f["m1_alloc_pct"].astype(float),
                         "x130": f["alloc_x130_pct"].astype(float), "frag": f["frag_x130_pct"].astype(float),
                         "wall_s": f["wall_s"].astype(float), "moves": f["moves_committed"].astype(int), "rollbacks": f["rollback_events"].astype(int),
                         "leak": 0, "fatal": 0})


# ---------------------------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------------------------
def wl_mean(df: pd.DataFrame, arm: str, workloads: list[str], seeds: list[int], col: str = "m1") -> pd.Series:
    d = df[(df["arm"] == arm) & df["workload"].isin(workloads) & df["seed"].isin(seeds)]
    return d.groupby("workload")[col].mean().reindex(workloads)


def paired(df: pd.DataFrame, treat: str, ctrl: str, workloads: list[str], seeds: list[int], col: str = "m1") -> pd.Series:
    """Per workload: mean over seeds of the same-workload, same-seed difference in `col` (M1 by default)."""
    d = df[df["arm"].isin([treat, ctrl]) & df["workload"].isin(workloads) & df["seed"].isin(seeds)]
    piv = d.pivot_table(index=["workload", "seed"], columns="arm", values=col)
    if treat not in piv or ctrl not in piv:
        return pd.Series(np.nan, index=workloads)
    both = piv[[treat, ctrl]].dropna()
    return (both[treat] - both[ctrl]).groupby(level="workload").mean().reindex(workloads)


def stats(diffs: pd.Series) -> dict[str, Any]:
    x = diffs.dropna().to_numpy(dtype=float)
    st = exact_wilcoxon_hl(x)
    out = {k: st.get(k) for k in KEEP}
    out.update({"wins": int((x > 1e-12).sum()), "losses": int((x < -1e-12).sum()),
                "per_workload": {w: (None if pd.isna(v) else round(float(v), 4)) for w, v in diffs.items()}})
    return out


def sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    n, k = n_pos + n_neg, max(n_pos, n_neg)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k, n + 1)) / 2.0 ** n)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def completeness(df: pd.DataFrame, exp_id: str) -> dict[str, Any]:
    e = reg.EXPERIMENTS[exp_id]
    arms = [a for a in e["arms"] if a != "S07r16-CoBAS-k16-rollout16"]            # dropped by the smoke cost gate
    expected = {(a, w, s) for a in arms for w in e["workloads"] for s in e["seeds"]}
    d = df[df["source"] == f"{e['experiment']}/{e['split']}"]
    got = set(zip(d["arm"], d["workload"], d["seed"])) & expected
    sub = d[[k in expected for k in zip(d["arm"], d["workload"], d["seed"])]] if len(d) else d
    return {"n_expected": len(expected), "n_done": len(got), "complete": len(got) == len(expected),
            "fatal_invariants": int(sub["fatal"].sum()) if len(sub) else 0, "prior_leak_violations": int(sub["leak"].sum()) if len(sub) else 0,
            "wall_s_median_by_arm": {a: round(float(v), 1) for a, v in sub.groupby("arm")["wall_s"].median().items()} if len(sub) else {}}


# ---------------------------------------------------------------------------------------------
# the experiments
# ---------------------------------------------------------------------------------------------
def x1_native(df: pd.DataFrame) -> dict[str, Any]:
    W, S = reg.H18, reg.SEEDS_HELD_OUT
    means = pd.DataFrame({a: wl_mean(df, a, W, S) for a in NATIVE + [R, FGD]})
    envelope = means[NATIVE].max(axis=1)                         # per workload: the best of the four native policies
    st = stats(means[R] - envelope)
    st["envelope_winner_by_workload"] = means[NATIVE].idxmax(axis=1).to_dict()
    ok = st["p_exact_twosided"] is not None and st["p_exact_twosided"] < ALPHA and st["mean"] > 0
    st["verdict"] = "better than the simulator's native rearrangement policies at the same budget" if ok else "not better than the best native policy"
    per_policy = {a: stats(paired(df, R, a, W, S)) for a in NATIVE}
    counts = {}
    for a in NATIVE + [R]:
        rb, mv = float(wl_mean(df, a, W, S, "rollbacks").mean()), float(wl_mean(df, a, W, S, "moves").mean())
        counts[a] = {"rollback_events_mean": round(rb, 2), "moves_committed_mean": round(mv, 2)}
    for a in NATIVE:
        base = counts[a]["rollback_events_mean"]
        counts[a]["cobas_r_rollback_reduction_pct"] = round(100.0 * (1 - counts[R]["rollback_events_mean"] / base), 2) if base > 0 else None
    return {"cobas_r_vs_native_envelope": st, "cobas_r_vs_each_native": per_policy, "counts": counts,
            "native_vs_fgd_online": {a: stats(paired(df, a, FGD, W, S)) for a in NATIVE}}


def x2_fullarms(df: pd.DataFrame, contrasts_csv: Path) -> dict[str, Any]:
    c = pd.read_csv(contrasts_csv)
    c = c[c["scope"] == "confirm12"]
    out, ids, ps = {}, [], []
    for _, row in c.iterrows():
        t, k = row["arm_treat"], row["arm_ctrl"]
        col = METRIC_COLUMN[row["metric"]]                      # each frozen contrast is recomputed on its own metric
        new = stats(paired(df, t, k, reg.H6, reg.SEEDS_HELD_OUT, col))
        pooled = stats(paired(df, t, k, reg.H18, reg.SEEDS_HELD_OUT, col))
        out[row["contrast_id"]] = {"arm_treat": t, "arm_ctrl": k, "metric": row["metric"], "frozen12_mean": float(row["mean"]), "frozen12_p": float(row["p_exact_twosided"]),
                                   "new6": {k2: new[k2] for k2 in ("n", "mean", "wins", "losses", "p_exact_twosided")}, "pooled18": pooled,
                                   "in_bh_family": bool(pd.notna(row.get("q_bh_confirm")))}
        if pd.notna(row.get("q_bh_confirm")) and pooled["p_exact_twosided"] is not None:
            ids.append(row["contrast_id"])
            ps.append(float(pooled["p_exact_twosided"]))
    for cid, q in zip(ids, bh_adjust(ps)):
        out[cid]["pooled18_q_bh"] = float(q)
    return out


def x3_depth(df: pd.DataFrame) -> dict[str, Any]:
    W, S = reg.H18, reg.SEEDS_HELD_OUT
    means = pd.DataFrame({arm: wl_mean(df, arm, W, S) for _, arm in DEPTH})
    ranks = np.arange(1, len(DEPTH) + 1, dtype=float)
    rho = {w: spearman(ranks, means.loc[w].to_numpy(dtype=float)) for w in W if not means.loc[w].isna().any()}
    n_pos, n_neg = sum(v > 1e-12 for v in rho.values()), sum(v < -1e-12 for v in rho.values())
    p = sign_test_two_sided(n_pos, n_neg)
    curve = {("inf" if k == float("inf") else str(int(k))): round(float(means[arm].mean()), 4) for k, arm in DEPTH}
    best_k = max(curve, key=curve.get)
    verdict = "deeper is better" if (p < ALPHA and n_pos > n_neg) else ("shallower is better" if (p < ALPHA and n_neg > n_pos) else f"no monotone trend; mean M1 peaks at k={best_k}")
    return {"mean_m1_by_k": curve, "spearman_by_workload": {w: round(v, 4) for w, v in rho.items()}, "n_positive": n_pos, "n_negative": n_neg,
            "sign_test_p": p, "verdict": verdict,
            "vs_k16": {("inf" if k == float("inf") else str(int(k))): stats(paired(df, arm, K16, W, S)) for k, arm in DEPTH if arm != K16}}


def x4a_oracle(df: pd.DataFrame) -> dict[str, Any]:
    W, S = reg.H18, reg.SEEDS_HELD_OUT
    return {"fgd_online_minus_oracle": stats(paired(df, FGD, "S06-FGD-oracle", W, S)),
            "cobas_k16_online_minus_oracle": stats(paired(df, K16, "S07o-CoBAS-k16-oracle", W, S)),
            "cobas_k16_oracle_minus_fgd_oracle": stats(paired(df, "S07o-CoBAS-k16-oracle", "S06-FGD-oracle", W, S))}


def three_contrasts(df: pd.DataFrame, workloads: list[str], seeds: list[int]) -> dict[str, Any]:
    return {"k16_vs_fgd": stats(paired(df, K16, FGD, workloads, seeds)), "r_vs_fgd": stats(paired(df, R, FGD, workloads, seeds)),
            "r_vs_k16": stats(paired(df, R, K16, workloads, seeds))}


def x4b_ordered(shuffled: pd.DataFrame, ordered: pd.DataFrame) -> dict[str, Any]:
    o = three_contrasts(ordered, reg.H18, reg.SEEDS_HELD_OUT[:5])
    s = three_contrasts(shuffled, reg.H18, reg.SEEDS_HELD_OUT)
    out = {}
    for k in o:
        out[k] = {"ordered": o[k], "shuffled_mean": s[k]["mean"], "same_sign": bool(np.sign(o[k]["mean"]) == np.sign(s[k]["mean"]))}
    out["seed_sd_of_m1_ordered"] = round(float(ordered.groupby(["arm", "workload"])["m1"].std().mean()), 5) if len(ordered) else None
    return out


def x5_crossfactor(df: pd.DataFrame) -> dict[str, Any]:
    S = reg.SEEDS_HELD_OUT
    out: dict[str, Any] = {}
    for name, treat in (("k16_vs_fgd", K16), ("r_vs_fgd", R), ("nojoint_vs_fgd", "S08-CoBAS-noJoint-online")):
        d = paired(df, treat, FGD, reg.XF12, S)
        grid = {g: {c: (None if pd.isna(d[reg.xf_name(g, c)]) else round(float(d[reg.xf_name(g, c)]), 4)) for c in reg.XF_CPU_SIDE} for g in reg.XF_GPU_SIDE}
        rows_ok = sum(all(grid[g][reg.XF_CPU_SIDE[i]] <= grid[g][reg.XF_CPU_SIDE[i + 1]] + 1e-12 for i in range(len(reg.XF_CPU_SIDE) - 1)) for g in reg.XF_GPU_SIDE)
        low = [grid[g][reg.XF_CPU_SIDE[0]] for g in reg.XF_GPU_SIDE]
        out[name] = {"grid_pp": grid, "rows_non_decreasing_in_cpu_load": int(rows_ok), "n_rows": len(reg.XF_GPU_SIDE),
                     "lowest_cpu_column_negative": int(sum(v < 0 for v in low)), "lowest_cpu_column_abs_below_0p1": int(sum(abs(v) < 0.1 for v in low)),
                     "overall": stats(d)}
    return out


def x6_seeds(df: pd.DataFrame) -> dict[str, Any]:
    s10, s20 = reg.SEEDS_HELD_OUT, reg.SEEDS_HELD_OUT + reg.SEEDS_EXTRA
    a, b = three_contrasts(df, reg.H18, s10), three_contrasts(df, reg.H18, s20)
    return {k: {"seeds10": {q: a[k][q] for q in ("mean", "wins", "losses", "p_exact_twosided")}, "seeds20": b[k],
                "consistent_sign": bool(np.sign(a[k]["mean"]) == np.sign(b[k]["mean"]))} for k in a}


def x9_memcap(df: pd.DataFrame) -> dict[str, Any]:
    return {"mem_in_cap_vs_k16": stats(paired(df, "S07m-CoBAS-k16-memInCap", K16, reg.H18, reg.SEEDS_HELD_OUT))}


def collect_pvalues(node: Any, path: str = "") -> list[tuple[str, float]]:
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("p_exact_twosided", "sign_test_p") and isinstance(v, (int, float)):
                out.append((path, float(v)))
            else:
                out += collect_pvalues(v, f"{path}/{k}" if path else str(k))
    return out


def analyse(base: pd.DataFrame, trees: dict[str, pd.DataFrame], contrasts_csv: Path) -> dict[str, Any]:
    """`base`: frozen confirmation runs + the E4b tree (shuffled arrivals). `trees`: one frame per E4x split."""
    shuffled = pd.concat([base] + [t for k, t in trees.items() if k != "x4b_ordered"], ignore_index=True).drop_duplicates(["arm", "workload", "seed"], keep="first")
    allruns = pd.concat([base] + list(trees.values()), ignore_index=True)
    out: dict[str, Any] = {"experiment": "fgd23-E4x", "prereg": "PREREG_E4X.md", "completeness": {}, "results": {}}
    fns = {"x1_native_rearr": lambda: x1_native(shuffled), "x2_e4b_fullarms": lambda: x2_fullarms(shuffled, contrasts_csv),
           "x3_depth": lambda: x3_depth(shuffled), "x4a_prior_oracle": lambda: x4a_oracle(shuffled),
           "x4b_ordered": lambda: x4b_ordered(shuffled, trees.get("x4b_ordered", shuffled.iloc[0:0])),
           "x5_crossfactor": lambda: x5_crossfactor(shuffled), "x6_seeds": lambda: x6_seeds(shuffled), "x9_memcap": lambda: x9_memcap(shuffled)}
    for exp_id, fn in fns.items():
        comp = completeness(allruns, exp_id)
        out["completeness"][exp_id] = comp
        if comp["complete"] and comp["fatal_invariants"] == 0 and comp["prior_leak_violations"] == 0:
            out["results"][exp_id] = fn()
    pv = collect_pvalues(out["results"])
    if pv:
        out["bh_all_pvalues_descriptive"] = {p: round(float(q), 6) for (p, _), q in zip(pv, bh_adjust([v for _, v in pv]))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--stats-dir", type=Path, default=Path.home() / "research/results/multitrace/_agg/final_paper_stats")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base = pd.concat([load_frozen(args.stats_dir / "fgd23_e4_all2010_runs.csv"), load_tree(args.results_root, "E4b", "confirm_b")], ignore_index=True)
    trees = {k: load_tree(args.results_root, "E4x", e["split"]) for k, e in reg.EXPERIMENTS.items() if e["experiment"] == "E4x"}
    res = analyse(base, trees, args.stats_dir / "fgd23_e4_paired_contrasts.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    for k, c in res["completeness"].items():
        print(f"{k:18s} {c['n_done']:4d}/{c['n_expected']:4d} complete={c['complete']} fatal={c['fatal_invariants']} leak={c['prior_leak_violations']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
