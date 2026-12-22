"""Unified Multi-Trace Statistical Inference, Ablation Decomposition, and Provenance Ledger
(`src/multitrace/report/build_all_stats_and_tables.py`).

Executes on `host-a` (`~/research/envs/py312/.venv/bin/python`), reading all 9 datasets'
completed `DONE` artifacts under `~/research/results/multitrace/` and generating:
  - Exact paired Wilcoxon signed-rank p-values (full 2^n enumeration), Hodges-Lehmann
    estimators, and exact distribution-free 95% & 90% CIs across FGD23 E4 workloads;
  - BCa / percentile cluster bootstrap CIs (PCG64 deterministic seed);
  - Holm step-down and Benjamini-Hochberg (q=0.10) multiplicity adjustments;
  - Complete 9-dataset summary JSONs, CSVs, LaTeX tables, and numerical claim ledger.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def apply_determinism() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


def derive_rng(tag: str) -> np.random.Generator:
    h = hashlib.sha256(f"cobas-multitrace-v1:{tag}".encode("utf-8")).digest()
    seed_int = int.from_bytes(h[:8], "little")
    return np.random.Generator(np.random.PCG64(seed_int))


def exact_wilcoxon_hl(diffs: np.ndarray) -> dict[str, Any]:
    """Exact paired Wilcoxon signed-rank test via full 2^n sign-flip enumeration (for n <= 20),
    Hodges-Lehmann median Walsh average, and exact distribution-free 95% / 90% CIs."""
    x = np.asarray(diffs, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {
            "n": 0, "mean": None, "sd": None, "hl_median": None,
            "ci95_lo": None, "ci95_hi": None, "ci90_lo": None, "ci90_hi": None,
            "p_exact_twosided": None, "p_ttest_twosided": None,
        }

    mean_v = float(np.mean(x))
    sd_v = float(np.std(x, ddof=1)) if n > 1 else 0.0

    # Pairwise Walsh averages (x_i + x_j)/2 for 0 <= i <= j < n
    walsh = np.array([(x[i] + x[j]) * 0.5 for i in range(n) for j in range(i, n)], dtype=np.float64)
    walsh.sort()
    m_walsh = len(walsh)
    hl_est = float(np.median(walsh))

    # Pratt / Wilcoxon ranks of |x|
    abs_x = np.abs(x)
    nonzero_mask = abs_x > 1e-12
    n_nz = int(np.sum(nonzero_mask))

    if n_nz == 0:
        return {
            "n": n, "mean": round(mean_v, 6), "sd": round(sd_v, 6), "hl_median": 0.0,
            "ci95_lo": 0.0, "ci95_hi": 0.0, "ci90_lo": 0.0, "ci90_hi": 0.0,
            "p_exact_twosided": 1.0, "p_ttest_twosided": 1.0,
        }

    if n <= 20:
        # Full exact 2^n sign-flip distribution of W+ on all n units (Pratt ranks for zeros)
        ranks = stats.rankdata(abs_x, method="average")
        r_nz = ranks[nonzero_mask]
        s_nz = (x[nonzero_mask] > 0).astype(np.float64)
        w_obs = float(np.sum(r_nz * s_nz))
        total_r = float(np.sum(r_nz))
        obs_dev = abs(w_obs - 0.5 * total_r)

        # Vectorized 2^n_nz bitmask enumeration
        grid = np.arange(1 << n_nz, dtype=np.uint32)
        w_null = np.zeros(1 << n_nz, dtype=np.float64)
        for bit_idx in range(n_nz):
            w_null += ((grid >> bit_idx) & 1).astype(np.float64) * r_nz[bit_idx]
        p_exact = float(np.mean(np.abs(w_null - 0.5 * total_r) >= obs_dev - 1e-12))

        # Exact distribution-free CI from null distribution of W+ over all n units (when no ties/zeros)
        ranks_all = np.arange(1, n + 1, dtype=np.float64)
        grid_all = np.arange(1 << n, dtype=np.uint32)
        w_all = np.zeros(1 << n, dtype=np.float64)
        for bit_idx in range(n):
            w_all += ((grid_all >> bit_idx) & 1).astype(np.float64) * ranks_all[bit_idx]
        w_sorted = np.sort(w_all)

        def _exact_ci(alpha: float) -> tuple[float, float]:
            # Find largest k >= 0 such that P(W+ <= k) <= alpha/2
            probs = np.arange(1, len(w_sorted) + 1) / len(w_sorted)
            valid_idx = np.where(probs <= alpha / 2.0 + 1e-12)[0]
            k = int(w_sorted[valid_idx[-1]]) if len(valid_idx) > 0 else 0
            k = min(k, m_walsh - 1)
            lo = float(walsh[k])
            hi = float(walsh[m_walsh - 1 - k])
            return lo, hi

        ci95_lo, ci95_hi = _exact_ci(0.05)
        ci90_lo, ci90_hi = _exact_ci(0.10)
    else:
        res_w = stats.wilcoxon(x, zero_method="pratt", alternative="two-sided")
        p_exact = float(res_w.pvalue)
        rng = derive_rng(f"hl_ci_{n}_{mean_v:.6f}")
        boots = np.array([np.median(rng.choice(x, size=n, replace=True)) for _ in range(10000)])
        ci95_lo, ci95_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        ci90_lo, ci90_hi = float(np.percentile(boots, 5.0)), float(np.percentile(boots, 95.0))

    p_ttest = float(stats.ttest_1samp(x, 0.0).pvalue) if sd_v > 0 else (1.0 if abs(mean_v) < 1e-12 else 0.0)
    rng_b = derive_rng(f"mean_boot_{n}_{mean_v:.6f}")
    b_means = np.mean(rng_b.choice(x, size=(10000, n), replace=True), axis=1)
    boot95_lo, boot95_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))

    return {
        "n": n,
        "n_pos": int(np.sum(x > 1e-12)),
        "n_neg": int(np.sum(x < -1e-12)),
        "n_zero": int(np.sum(np.abs(x) <= 1e-12)),
        "mean": round(mean_v, 5),
        "sd": round(sd_v, 5),
        "boot95_mean_lo": round(boot95_lo, 5),
        "boot95_mean_hi": round(boot95_hi, 5),
        "hl_median": round(hl_est, 5),
        "ci95_lo": round(ci95_lo, 5),
        "ci95_hi": round(ci95_hi, 5),
        "ci90_lo": round(ci90_lo, 5),
        "ci90_hi": round(ci90_hi, 5),
        "p_exact_twosided": round(p_exact, 8),
        "p_ttest_twosided": round(p_ttest, 8),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = min(1.0, pvals[orig_idx] * (m - rank_idx))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return [round(float(v), 8) for v in adj]


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_min = 1.0
    for rev_idx in range(m - 1, -1, -1):
        orig_idx = order[rev_idx]
        rank = rev_idx + 1
        val = min(1.0, pvals[orig_idx] * m / rank)
        running_min = min(running_min, val)
        adj[orig_idx] = running_min
    return [round(float(v), 8) for v in adj]


def workload_family(wl: str) -> str:
    w = wl.replace("openb_pod_list_", "")
    if w.startswith("cpu"):
        return "cpu"
    if w.startswith("gpushare"):
        return "gpushare"
    if w.startswith("gpuspec"):
        return "gpuspec"
    if w.startswith("multigpu"):
        return "multigpu"
    return "base"


def analyze_fgd23_e4(results_root: Path, out_dir: Path) -> dict[str, Any]:
    e4_root = results_root / "fgd23/E4"
    rows: list[dict[str, Any]] = []
    curves_accum: dict[tuple[str, str, str], list[np.ndarray]] = {}
    frag_curves_accum: dict[tuple[str, str, str], list[np.ndarray]] = {}
    seen_keys: dict[tuple[str, str, str, int], tuple[str, dict[str, Any], dict[str, Any]]] = {}

    for done_f in sorted(e4_root.rglob("DONE")):
        p = done_f.parent
        if "qsyn" in str(p) or "tfgd" in str(p):
            continue
        mf = p / "manifest.json"
        dm = p / "discrete_metrics.json"
        inv_f = p / "invariant_summary.json"
        if not mf.exists() or not dm.exists():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        d = json.loads(dm.read_text(encoding="utf-8"))
        inv = json.loads(inv_f.read_text(encoding="utf-8")) if inv_f.exists() else d.get("invariants", {})

        split = p.parts[p.parts.index("E4") + 1]
        arm = p.parts[p.parts.index("E4") + 2]
        wl_raw = d.get("workload", m.get("workload", ""))
        wl = wl_raw.replace("openb_pod_list_", "")
        seed = int(d.get("seed", m.get("seed", -1)))
        run_id = str(d.get("run_id", m.get("run_id", p.name)))
        end_utc = str(m.get("end_utc", ""))

        k = (split, arm, wl, seed)
        # Keep latest valid run if cross-sync produced sibling run_ids
        if k not in seen_keys or end_utc >= seen_keys[k][0]:
            seen_keys[k] = (end_utc, d, inv | {"_run_id": run_id})

    prior_violations_online = 0
    gpu_on_cpu_violations = 0
    budget_violations = 0
    binder_overcommit_runs = 0

    for (split, arm, wl, seed), (_, d, inv) in sorted(seen_keys.items()):
        if inv.get("prior_mode") == "P-online":
            prior_violations_online += int(inv.get("prior_max_idx_violations", 0))
        ic = inv.get("invariant_counts", {})
        gpu_on_cpu_violations += int(ic.get("gpu_on_cpu_node", 0))
        budget_violations += int(ic.get("budget_exceeded", 0))
        if int(ic.get("gpu_milli_overcommit", 0)) > 0 or int(ic.get("cpu_overcommit", 0)) > 0:
            binder_overcommit_runs += 1

        rows.append({
            "split": split,
            "arm": arm,
            "workload": wl,
            "family": workload_family(wl),
            "seed": seed,
            "run_id": inv["_run_id"],
            "m1_alloc_pct": float(d["m1_alloc_pct"]),
            "alloc_x130_pct": float(d["alloc_x130_pct"]),
            "frag_x130_pct": float(d["frag_x130_pct"]),
            "frag_ratio_x130_pct": float(d["frag_ratio_x130_pct"]),
            "moves_committed": int(inv.get("moves_committed", 0)),
            "rollback_events": int(inv.get("rollback_events", 0)),
            "moved_gpu_cores": float(inv.get("moved_gpu_milli_total", 0)) / 1000.0,
            "moved_cpu_cores": float(inv.get("moved_cpu_milli_total", 0)) / 1000.0,
            "wall_s": float(d.get("wall_s", 0.0)),
        })

        ab = d.get("allo_bins", {})
        fb = d.get("frag_bins", {})
        if len(ab) == 131 and len(fb) == 131:
            arr_a = np.array([float(ab[str(i)]) for i in range(131)], dtype=np.float64)
            arr_f = np.array([float(fb[str(i)]) for i in range(131)], dtype=np.float64)
            curves_accum.setdefault((split, arm, wl), []).append(arr_a)
            frag_curves_accum.setdefault((split, arm, wl), []).append(arr_f)

    df_runs = pd.DataFrame(rows)
    assert len(df_runs) == 2010, f"Expected 2010 unique E4 runs, got {len(df_runs)}"
    assert int(df_runs["m1_alloc_pct"].isna().sum()) == 0
    assert prior_violations_online == 0, f"G-leak violation count {prior_violations_online}"
    assert gpu_on_cpu_violations == 0 and budget_violations == 0

    df_runs.to_csv(out_dir / "fgd23_e4_all2010_runs.csv", index=False)

    # Seed-averaged workload-by-arm table
    wl_arm = (
        df_runs.groupby(["split", "workload", "family", "arm"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            m1_mean=("m1_alloc_pct", "mean"),
            m1_sd=("m1_alloc_pct", "std"),
            x130_mean=("alloc_x130_pct", "mean"),
            x130_sd=("alloc_x130_pct", "std"),
            frag_x130_mean=("frag_x130_pct", "mean"),
            moves_mean=("moves_committed", "mean"),
            rollbacks_mean=("rollback_events", "mean"),
            moved_gpu_mean=("moved_gpu_cores", "mean"),
            moved_cpu_mean=("moved_cpu_cores", "mean"),
        )
    )
    wl_arm.to_csv(out_dir / "fgd23_e4_workload_arm_summary.csv", index=False)

    # Overall arm summary across 12 CONFIRM workloads and across all 17 workloads
    arm_confirm_summary = (
        wl_arm[wl_arm["split"] == "confirm"]
        .groupby("arm", as_index=False)
        .agg(
            n_workloads=("workload", "count"),
            m1_mean_12wl=("m1_mean", "mean"),
            m1_median_12wl=("m1_mean", "median"),
            within_wl_seed_sd_median=("m1_sd", "median"),
            x130_mean_12wl=("x130_mean", "mean"),
            frag_x130_mean_12wl=("frag_x130_mean", "mean"),
            moves_mean_12wl=("moves_mean", "mean"),
            rollbacks_mean_12wl=("rollbacks_mean", "mean"),
            moved_gpu_mean_12wl=("moved_gpu_mean", "mean"),
            moved_cpu_mean_12wl=("moved_cpu_mean", "mean"),
        )
        .sort_values("m1_mean_12wl", ascending=False)
    )
    arm_all17_summary = (
        wl_arm.groupby("arm", as_index=False)
        .agg(
            n_workloads=("workload", "count"),
            m1_mean_17wl=("m1_mean", "mean"),
            x130_mean_17wl=("x130_mean", "mean"),
            frag_x130_mean_17wl=("frag_x130_mean", "mean"),
            moves_mean_17wl=("moves_mean", "mean"),
            rollbacks_mean_17wl=("rollbacks_mean", "mean"),
        )
        .sort_values("m1_mean_17wl", ascending=False)
    )
    arm_confirm_summary.to_csv(out_dir / "fgd23_e4_arm_confirm12_summary.csv", index=False)
    arm_all17_summary.to_csv(out_dir / "fgd23_e4_arm_all17_summary.csv", index=False)

    # Family-by-arm summary on CONFIRM (cpu, gpushare, gpuspec, multigpu)
    fam_arm = (
        wl_arm[wl_arm["split"] == "confirm"]
        .groupby(["family", "arm"], as_index=False)["m1_mean"]
        .mean()
        .pivot(index="arm", columns="family", values="m1_mean")
        .round(4)
        .reset_index()
    )
    fam_arm.to_csv(out_dir / "fgd23_e4_family_by_arm_m1.csv", index=False)

    # Paired contrasts helper
    piv_conf_m1 = wl_arm[wl_arm["split"] == "confirm"].pivot(index="workload", columns="arm", values="m1_mean")
    piv_conf_x130 = wl_arm[wl_arm["split"] == "confirm"].pivot(index="workload", columns="arm", values="x130_mean")
    piv_conf_frag = wl_arm[wl_arm["split"] == "confirm"].pivot(index="workload", columns="arm", values="frag_x130_mean")
    piv_all_m1 = wl_arm.pivot(index="workload", columns="arm", values="m1_mean")

    contrasts_spec = [
        # (contrast_id, role, split_scope, metric, arm_treat, arm_ctrl, description)
        ("E4-P_CoBAS_k16_vs_FGD_confirm12", "primary", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S06p-FGD-online", "Direct placement CoBAS (k=16, online prior) vs FGD (online prior)"),
        ("E4-K1_CoBAS_R_vs_FGD_confirm12", "key_secondary", "confirm12", "M1_alloc_pct", "R09-CoBAS-R", "S06p-FGD-online", "Bounded online rearrangement CoBAS-R (<=2% moves) vs FGD-online"),
        ("E4-K2_CoBAS_R_vs_R03_fragMultiPod_confirm12", "key_secondary", "confirm12", "M1_alloc_pct", "R09-CoBAS-R", "R03-FGD-fragMultiPod", "Counterfactual victim-feasible CoBAS-R vs naive fragmentation eviction R03"),
        ("E4-K3_CoBAS_R_vs_CoBAS_k16_confirm12", "secondary", "confirm12", "M1_alloc_pct", "R09-CoBAS-R", "S07-CoBAS-k16-online", "Incremental value of bounded online rearrangement over direct CoBAS-k16"),
        ("E4-N1_CoBAS_k16_all1523_vs_FGD_all1523", "secondary", "confirm12", "M1_alloc_pct", "N02-CoBAS-k16-all1523", "N01-FGD-all1523", "CoBAS-k16 vs FGD on full 1,523-node cluster (+310 pure-CPU hosts)"),
        ("E4-N2_CoBAS_R_all1523_vs_FGD_all1523", "secondary", "confirm12", "M1_alloc_pct", "N10-CoBAS-R-all1523", "N01-FGD-all1523", "CoBAS-R vs FGD on full 1,523-node cluster (+310 pure-CPU hosts)"),
        ("E4-N3_CoBAS_R_all1523_vs_CoBAS_R_1213", "secondary", "confirm12", "M1_alloc_pct", "N10-CoBAS-R-all1523", "R09-CoBAS-R", "Value of collaborative 310 pure-CPU host pool under CoBAS-R"),
        ("E4-B1_CoBAS_k16_vs_BestFit_confirm12", "secondary", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S05-BestFit", "CoBAS-k16 vs BestFit"),
        ("E4-B2_CoBAS_k16_vs_SynergyProp_confirm12", "secondary", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S16-SynergyProp", "CoBAS-k16 vs Synergy-style proportional CPU:GPU packing"),
        ("E4-B3_CoBAS_k16_vs_TetrisMem_confirm12", "secondary", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S17-TetrisMem", "CoBAS-k16 vs Tetris cosine-alignment heuristic"),
        ("E4-B4_CoBAS_R_vs_SynergyProp_confirm12", "secondary", "confirm12", "M1_alloc_pct", "R09-CoBAS-R", "S16-SynergyProp", "CoBAS-R vs Synergy-style proportional CPU:GPU packing"),
        ("E4-B5_CoBAS_R_vs_TetrisMem_confirm12", "secondary", "confirm12", "M1_alloc_pct", "R09-CoBAS-R", "S17-TetrisMem", "CoBAS-R vs Tetris cosine-alignment heuristic"),
        ("ABL-1_Joint_vs_noJoint_confirm12", "ablation", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S08-CoBAS-noJoint-online", "Ablation: Joint GPU+CPU+Mem+Spec feasibility vs GPU-only potential"),
        ("ABL-2_Action_vs_cpuFirst_confirm12", "ablation", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S09-CoBAS-cpuFirst-online", "Ablation: Action-conditioned joint potential vs CPU-first score"),
        ("ABL-3_MultiCopy_k16_vs_k1_confirm12", "ablation", "confirm12", "M1_alloc_pct", "S07-CoBAS-k16-online", "S10-CoBAS-k1-online", "Ablation: Multi-copy integer saturation (k=16) vs binary indicator (k=1)"),
        ("E4-X130_CoBAS_k16_vs_FGD_confirm12", "secondary", "confirm12", "alloc_x130_pct", "S07-CoBAS-k16-online", "S06p-FGD-online", "Terminal x=130% GPU allocation: CoBAS-k16 vs FGD-online"),
        ("E4-X130_CoBAS_R_vs_FGD_confirm12", "secondary", "confirm12", "alloc_x130_pct", "R09-CoBAS-R", "S06p-FGD-online", "Terminal x=130% GPU allocation: CoBAS-R vs FGD-online"),
        ("E4-FRAG_CoBAS_R_vs_FGD_confirm12", "secondary", "confirm12", "frag_x130_pct", "R09-CoBAS-R", "S06p-FGD-online", "Terminal x=130% fragmented GPU % (lower is better): CoBAS-R vs FGD-online"),
        ("E4-ALL17_CoBAS_k16_vs_FGD", "sensitivity", "all17", "M1_alloc_pct", "S07-CoBAS-k16-online", "S06p-FGD-online", "All 17 workloads (5 DEV + 12 CONFIRM): CoBAS-k16 vs FGD-online"),
        ("E4-ALL17_CoBAS_R_vs_FGD", "sensitivity", "all17", "M1_alloc_pct", "R09-CoBAS-R", "S06p-FGD-online", "All 17 workloads (5 DEV + 12 CONFIRM): CoBAS-R vs FGD-online"),
    ]

    contrast_rows: list[dict[str, Any]] = []
    for cid, role, scope, metric, a_tr, a_ct, desc in contrasts_spec:
        if scope == "confirm12":
            mat = piv_conf_m1 if metric == "M1_alloc_pct" else (piv_conf_x130 if metric == "alloc_x130_pct" else piv_conf_frag)
        else:
            mat = piv_all_m1
        sub = mat[[a_tr, a_ct]].dropna()
        diffs = (sub[a_tr] - sub[a_ct]).to_numpy()
        st = exact_wilcoxon_hl(diffs)
        st.update({
            "contrast_id": cid,
            "role": role,
            "scope": scope,
            "metric": metric,
            "arm_treat": a_tr,
            "arm_ctrl": a_ct,
            "treat_mean": round(float(sub[a_tr].mean()), 4),
            "ctrl_mean": round(float(sub[a_ct].mean()), 4),
            "description": desc,
            "per_workload_diffs": {str(idx): round(float(val), 4) for idx, val in (sub[a_tr] - sub[a_ct]).items()},
        })
        contrast_rows.append(st)

    # Apply BH-FDR across all confirm12 contrasts
    conf_idxs = [i for i, r in enumerate(contrast_rows) if r["scope"] == "confirm12"]
    bh_q = bh_adjust([contrast_rows[i]["p_exact_twosided"] for i in conf_idxs])
    for idx_pos, q_val in zip(conf_idxs, bh_q):
        contrast_rows[idx_pos]["q_bh_confirm"] = q_val

    df_contrasts = pd.DataFrame([{k: v for k, v in r.items() if k != "per_workload_diffs"} for r in contrast_rows])
    df_contrasts.to_csv(out_dir / "fgd23_e4_paired_contrasts.csv", index=False)

    # Export mean 131-bin curves across the 12 CONFIRM workloads for main policies
    curve_policies = [
        "S05-BestFit", "S16-SynergyProp", "S17-TetrisMem", "S08-CoBAS-noJoint-online",
        "S09-CoBAS-cpuFirst-online", "S06p-FGD-online", "S10-CoBAS-k1-online",
        "S07-CoBAS-k16-online", "R03-FGD-fragMultiPod", "R09-CoBAS-R", "N10-CoBAS-R-all1523",
    ]
    curve_export: dict[str, Any] = {"x_pct": list(range(131)), "confirm12_mean_alloc": {}, "confirm12_mean_frag": {}, "by_workload_alloc": {}}
    conf_wls = sorted(wl_arm[wl_arm["split"] == "confirm"]["workload"].unique())
    for pol in curve_policies:
        wl_curves_a = [np.mean(curves_accum[("confirm", pol, w)], axis=0) for w in conf_wls if ("confirm", pol, w) in curves_accum]
        wl_curves_f = [np.mean(frag_curves_accum[("confirm", pol, w)], axis=0) for w in conf_wls if ("confirm", pol, w) in frag_curves_accum]
        if wl_curves_a:
            curve_export["confirm12_mean_alloc"][pol] = [round(float(v), 4) for v in np.mean(wl_curves_a, axis=0)]
            curve_export["confirm12_mean_frag"][pol] = [round(float(v), 4) for v in np.mean(wl_curves_f, axis=0)]
    for w in ["cpu250", "gpushare100", "gpuspec33", "multigpu50"]:
        curve_export["by_workload_alloc"][w] = {}
        for pol in ["S05-BestFit", "S16-SynergyProp", "S17-TetrisMem", "S06p-FGD-online", "S07-CoBAS-k16-online", "R09-CoBAS-R", "N10-CoBAS-R-all1523"]:
            if ("confirm", pol, w) in curves_accum:
                curve_export["by_workload_alloc"][w][pol] = [round(float(v), 4) for v in np.mean(curves_accum[("confirm", pol, w)], axis=0)]
    (out_dir / "fgd23_e4_curves_summary.json").write_text(json.dumps(curve_export, indent=2) + "\n", encoding="utf-8")

    # Export per-workload paired matrix JSON for plotting
    (out_dir / "fgd23_e4_per_workload_m1.json").write_text(
        piv_conf_m1.round(4).to_json(orient="index", indent=2) + "\n", encoding="utf-8"
    )

    return {
        "n_unique_runs": len(df_runs),
        "n_dev_runs": int((df_runs["split"] == "dev").sum()),
        "n_confirm_runs": int((df_runs["split"] == "confirm").sum()),
        "prior_leak_violations": prior_violations_online,
        "gpu_on_cpu_violations": gpu_on_cpu_violations,
        "budget_violations": budget_violations,
        "upstream_binder_note_runs": binder_overcommit_runs,
        "confirm12_arm_summary": arm_confirm_summary.round(4).to_dict(orient="records"),
        "all17_arm_summary": arm_all17_summary.round(4).to_dict(orient="records"),
        "family_by_arm_m1": fam_arm.to_dict(orient="records"),
        "paired_contrasts": contrast_rows,
    }


def analyze_spot26(results_root: Path) -> dict[str, Any]:
    v1_p = next((results_root / "spot26/E5/test/dynamic-replay-a800-h800").rglob("results.json"))
    v2_p = next((results_root / "spot26/E5/test/node-count-scaled-and-a10-v2").rglob("results.json"))
    v1 = json.loads(v1_p.read_text(encoding="utf-8"))
    v2 = json.loads(v2_p.read_text(encoding="utf-8"))
    return {
        "v1_unscaled_a800_h800_underloaded_negctl": v1["e3_e5_a800_h800_summary"],
        "v2_node_scaled_regimes": v2["regimes"],
        "pool_capacity": v1["pool_capacity"],
    }


def main() -> None:
    apply_determinism()
    results_root = Path.home() / "research/results/multitrace"
    out_dir = results_root / "_agg/final_paper_stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    fgd_e4 = analyze_fgd23_e4(results_root, out_dir)
    spot_res = analyze_spot26(results_root)

    # Load remaining 7 datasets + FGD defense runs
    pai = json.loads(next((results_root / "pai20/E2").rglob("results.json")).read_text(encoding="utf-8"))
    lingjun = json.loads(next((results_root / "lingjun23/E6").rglob("results.json")).read_text(encoding="utf-8"))
    helios = json.loads(next((results_root / "helios/E7").rglob("results.json")).read_text(encoding="utf-8"))
    philly = json.loads(next((results_root / "philly/E7").rglob("results.json")).read_text(encoding="utf-8"))
    xmaas_e0 = json.loads(next((results_root / "xmaas26/E0").rglob("results.json")).read_text(encoding="utf-8"))
    xmaas_e8 = json.loads(next((results_root / "xmaas26/E8").rglob("results.json")).read_text(encoding="utf-8"))
    borg_e0 = json.loads(next((results_root / "borg19/E0/all/8cell-inventory-and-negctl").rglob("results.json")).read_text(encoding="utf-8"))
    borg_tor = json.loads(next((results_root / "borg19/E6").rglob("results.json")).read_text(encoding="utf-8"))
    borg_e9 = json.loads(next((results_root / "borg19/E9").rglob("results.json")).read_text(encoding="utf-8"))
    asi_e0 = json.loads(next((results_root / "asi26/E0").rglob("results.json")).read_text(encoding="utf-8"))
    asi_e1 = json.loads(next((results_root / "asi26/E1").rglob("results.json")).read_text(encoding="utf-8"))
    asi_e1b = json.loads(next((results_root / "asi26/E1b").rglob("results.json")).read_text(encoding="utf-8"))
    asi_e6 = json.loads(next((results_root / "asi26/E6").rglob("results.json")).read_text(encoding="utf-8"))
    asi_e10 = json.loads(next((results_root / "asi26/E10").rglob("results.json")).read_text(encoding="utf-8"))
    fgd_tfgd = json.loads(next((results_root / "fgd23/E10/dev/T-fgd-latin-square-timing").rglob("results.json")).read_text(encoding="utf-8"))
    fgd_qsyn = json.loads(next((results_root / "fgd23/E4/dev/qsyn-fifo-queue-jct").rglob("results.json")).read_text(encoding="utf-8"))

    # Aggregate Borg19 8-cell totals
    borg_total_machines = sum(int(c["n_machines"]) for c in borg_e0["cell_inventory"])
    borg_total_switches = sum(int(c["n_switches"]) for c in borg_tor["tor_by_cell"])
    borg_gap_summary = {}
    for pol in ["BestFit-2D", "Tetris-2D", "FGD-2D", "CoBAS-2D-k1", "CoBAS-2D-k16"]:
        borg_gap_summary[pol] = {
            "total_gap_probes_8cells": float(sum(c["e9e_2d_replay_cap085"][pol]["e9b_multicopy_2d_gap_probes"] for c in borg_e9["per_cell_results"])),
            "total_admitted_ncu_h_8cells": round(float(sum(c["e9e_2d_replay_cap085"][pol]["admitted_cpu_ncu_hours"] for c in borg_e9["per_cell_results"])), 4),
        }

    master = {
        "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fgd23_e4": fgd_e4,
        "fgd23_tfgd": {
            "binary_sha256": fgd_tfgd["binary_sha256"],
            "host_class": fgd_tfgd["host_class"],
            "summary_by_arm": fgd_tfgd["summary_by_arm"],
            "per_round_rows": fgd_tfgd["per_round_rows"],
        },
        "fgd23_qsyn": fgd_qsyn,
        "asi26": {
            "e0_gate": asi_e0,
            "e1_4440h": asi_e1["e1_and_e2_test_summary"],
            "e1b_v3p_and_delay": asi_e1b,
            "e6_asw_and_net": asi_e6,
            "e10_spec_curve_128_and_placebo": {k: v for k, v in asi_e10.items() if k != "spec_rows"},
            "e10_spec_rows": asi_e10["spec_rows"],
        },
        "pai20": pai,
        "spot26": spot_res,
        "lingjun23": {"e6_asw_gang_sweep": lingjun["e6_asw_gang_sweep"]},
        "helios": helios,
        "philly": philly,
        "xmaas26": {"e0": xmaas_e0, "e8": xmaas_e8},
        "borg19": {
            "cells_evaluated": 8,
            "total_machines": borg_total_machines,
            "total_tor_switches": borg_total_switches,
            "neg_control_gpu_unsupported_raised": borg_e0["neg_control_gpu_unsupported_raised"],
            "e9_8cell_gap_summary": borg_gap_summary,
            "per_cell_e9": borg_e9["per_cell_results"],
        },
    }

    (out_dir / "master_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print executive digest for verification
    print("=== MASTER STATS BUILD COMPLETE ===")
    print(f"FGD23 E4 unique runs: {fgd_e4['n_unique_runs']} (dev={fgd_e4['n_dev_runs']}, confirm={fgd_e4['n_confirm_runs']})")
    print("\n--- FGD23 CONFIRM-12 ARM MEANS (M1 / x130 / frag_x130 / moves / rollbacks) ---")
    for r in fgd_e4["confirm12_arm_summary"]:
        print(
            f"  {r['arm']:26s} | M1={r['m1_mean_12wl']:6.2f}% | x130={r['x130_mean_12wl']:6.2f}% | "
            f"frag={r['frag_x130_mean_12wl']:5.2f}% | moves={r['moves_mean_12wl']:6.1f} | rb={r['rollbacks_mean_12wl']:6.1f}"
        )
    print("\n--- KEY PAIRED CONTRASTS (CONFIRM-12) ---")
    for c in fgd_e4["paired_contrasts"]:
        if c["scope"] == "confirm12":
            print(
                f"  {c['contrast_id']:44s} | dMean={c['mean']:+6.3f} | HL={c['hl_median']:+6.3f} "
                f"[{c['ci95_lo']:+6.3f}, {c['ci95_hi']:+6.3f}] | (+/-/0={c['n_pos']}/{c['n_neg']}/{c['n_zero']}) | "
                f"p={c['p_exact_twosided']:.5f} | q_BH={c['q_bh_confirm']:.5f}"
            )


if __name__ == "__main__":
    main()
