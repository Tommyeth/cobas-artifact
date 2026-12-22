"""Compact summary of the post-freeze supplementary analyses and the E4b replication
(`src/multitrace/report/build_supplement_summary.py`).

Pure JSON extraction: it reads the `results.json` files written by
  run_coarsening_validation.py (pai20/E1c), run_shapley_attr.py (pai20/E11, asi26/E11),
  run_unlock_curves.py (pai20/E2c, asi26/E2c), run_e1b_stratified.py (asi26/E1bs)
and writes `results_summary/supplement_summary.json`. No trace data is touched.

The frozen `master_summary.json` is left unchanged on purpose: these analyses were
pre-registered after the 11-27 result freeze (PREREG_COARSEN / _SHAPLEY / _UNLOCK / _E1BS)
and are reported as descriptive supplements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SOURCES = {
    "pai20_e1c": ["pai20_E1c/**/results.json", "pai20/E1c/**/results.json"],
    "pai20_e11": ["pai20_E11/**/results.json", "pai20/E11/**/results.json"],
    "pai20_e2c": ["pai20_E2c/**/results.json", "pai20/E2c/**/results.json"],
    "asi26_e1bs": ["colab/results/multitrace/asi26/E1bs/**/results.json", "asi26/E1bs/**/results.json"],
    "asi26_e11": ["colab/results/multitrace/asi26/E11/**/results.json", "asi26/E11/**/results.json"],
    "asi26_e2c": ["colab/results/multitrace/asi26/E2c/**/results.json", "asi26/E2c/**/results.json"],
    "fgd23_e4b": ["fgd23_E4b/e4b_analysis.json", "fgd23/E4b/_agg/e4b_analysis.json"],
    "spot26_fixed": ["spot26_E5fixed/spot26_fixed.json", "spot26/E5fixed/spot26_fixed.json"],
    "borg19_e9v2": ["borg19_E9v2/e9v2_analysis.json", "borg19/E9v2/e9v2_analysis.json"],
    "fgd23_e4x": ["fgd23_E4x/e4x_analysis.json", "fgd23/E4x/_agg/e4x_analysis.json"],
    "fgd23_repeat_runs": ["fgd23_E4x/repeat_runs.json", "fgd23/E4x/_agg/repeat_runs.json"],
}
OPTIONAL = {"spot26_fixed", "borg19_e9v2", "fgd23_e4x", "fgd23_repeat_runs"}                     # added on 2026-11-28; absent in older result trees
PAI_PROBES = ["1G_6C", "1G_12C", "2G_24C", "4G_48C", "8G_96C"]
PAI_PRIMARY_LINE = "pai_A3_integral[unclipped,order=cores]"
PAI_INSTANCE_LINE = "pai_A3_integral[unclipped,order=instances]"


def _load(root: Path, key: str) -> tuple[dict[str, Any], str]:
    hits: list[Path] = []
    for pat in SOURCES[key]:
        hits = sorted(root.glob(pat))
        if hits:
            break
    if len(hits) != 1:
        raise FileNotFoundError(f"{key}: expected exactly one results.json under {root}, found {len(hits)}")
    raw = hits[0].read_bytes()
    return json.loads(raw), str(hits[0].relative_to(root))


def _mean(x: Any) -> float:
    return float(x["mean"]) if isinstance(x, dict) else float(x)


def _ci(x: dict[str, Any]) -> list[float]:
    return [float(x["ci95_lo"]), float(x["ci95_hi"])]


def summarise_e1c(d: dict[str, Any]) -> dict[str, Any]:
    ev = d["evaluation_all_gpu_hosts"]
    bases = ["T2", "V0", "V1", "V3p_lo", "V3p_c", "V3p_hi"]
    per_probe = {}
    for p in PAI_PROBES:
        r = ev["per_probe"][p]
        per_probe[p] = {
            "truth_T1_pct": 100.0 * r["T1_share"],
            **{f"{b}_pct": 100.0 * r["bases"][b]["share"] for b in bases},
            **{f"{b}_ratio_to_truth": r["bases"][b]["ratio_to_T1"] for b in bases},
        }
    checks = d["pi_external_validity_gate"]["checks"]
    return {
        "n_test_hours": ev["n_test_hours"],
        "n_test_blocks": ev["n_test_blocks"],
        "per_probe": per_probe,
        "n_probes_within_0p8_1p25": {b: d["r2"]["bases"][b]["n_ok"] for b in bases},
        "probe_ranking_preserved": {b: ev["ranking"][b]["probe_order_preserved"] for b in bases},
        "v0_cpu_occupancy_over_true_time_average": ev["v0_over_true_time_avg_cpu"],
        "v3p_central_ratio_min": min(per_probe[p]["V3p_c_ratio_to_truth"] for p in PAI_PROBES),
        "v3p_central_ratio_max": max(per_probe[p]["V3p_c_ratio_to_truth"] for p in PAI_PROBES),
        "v0_ratio_min": min(per_probe[p]["V0_ratio_to_truth"] for p in PAI_PROBES),
        "v0_ratio_max": max(per_probe[p]["V0_ratio_to_truth"] for p in PAI_PROBES),
        "pi_gate": {
            "passed": d["pi_external_validity_gate"]["passed"],
            "partial_gate_pai20_only": d["pi_external_validity_gate"]["partial_gate"],
            "max_abs_diff_cpu_only_vs_gpu": max(c["abs_diff"] for c in checks),
            "by_boundary_type": {c["boundary_type"]: {"pi_cpu_only": c["pi_cpu"], "pi_gpu": c["pi_gpu"]} for c in checks},
            "pai20_pi_hat_asi_style_train": d["pi"]["pi_hat_asi_style_train"],
        },
        "r0_regression_gate_passed": d["r0_regression_gate"]["passed"],
        "decision": d["decision"]["r2_outcome"],
    }


def _band(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "trapped_gpus": summary["trapped"],
        "shapley_pct": {k: 100.0 * v for k, v in summary["shapley_share"].items()},
        "band_lo_pct": {k: 100.0 * v for k, v in summary["band_lo_share"].items()},
        "band_hi_pct": {k: 100.0 * v for k, v in summary["band_hi_share"].items()},
    }


def summarise_e11_pai(d: dict[str, Any]) -> dict[str, Any]:
    out = {"players": d["players"], "weighting": d["weighting"], "n_test_snapshots": d["n_test_snapshots"],
           "gate_pass": d["gate_pass"], "by_probe": {}}
    for p, r in d["by_probe"].items():
        out["by_probe"][p] = {"verdict": r["verdict"], "frac_snapshots_same_top": r["criterion2_frac_units_same_top"],
                              **_band(r["primary_summary"])}
    return out


def summarise_e11_asi(d: dict[str, Any]) -> dict[str, Any]:
    out = {"players": d["players"], "weighting": d["weighting"], "n_test_days": d["n_test_days"],
           "n_replication_days": d["n_replication_days"], "primary_accounting": d["primary_accounting"],
           "gate_pass": d["gate_pass"], "by_mode_probe": {}}
    for key, r in d["judgements"].items():
        out["by_mode_probe"][key] = {
            "verdict": r["verdict"], "top": r["top"], "robust": r["robust"],
            "same_top_across_accounting_family": r["criterion1_same_top_across_family"],
            "frac_days_same_top": r["criterion2_frac_units_same_top"],
            "replication_top": r["replication_top"],
            **_band(r["primary_summary"]),
        }
    return out


def summarise_e2c_pai(d: dict[str, Any]) -> dict[str, Any]:
    m = d["mean_over_test_snapshots"]
    inst_budgets = d["budgets"]["instances"]
    by_probe = {}
    for p in PAI_PROBES:
        r = m[p]
        base = _mean(r["y_base_legacy"])
        end = r[f"{PAI_PRIMARY_LINE}|endpoint"]
        by_probe[p] = {
            "y_base_gpus": base,
            "dy_legacy_aggregate_gpus": _mean(r["dy_a3_legacy_aggregate"]),
            "dy_instance_level_gpus": _mean(end),
            "dy_instance_level_ci95": _ci(end),
            "dy_instance_level_pct_of_base": 100.0 * _mean(end) / base,
            "moved_instances": _mean(r[f"{PAI_PRIMARY_LINE}|moved_instances_total"]),
            "moved_cores": _mean(r[f"{PAI_PRIMARY_LINE}|moved_cores_total"]),
            "dy_by_instance_budget": dict(zip([str(b) for b in inst_budgets], r[f"{PAI_INSTANCE_LINE}|dy_instances"]["mean"])),
        }
    cs = d["cpsat_budget_sweep"]
    return {
        "n_test_snapshots": d["n_test_snapshots"], "provenance": d["provenance"], "gate_pass": d["gate"]["pass"],
        "by_probe": by_probe, "prereg_rule_outcomes": d["prereg_rule_outcomes"],
        "cpsat": {"n_solves": cs["n_solves"], "n_proven_optimal": cs["n_optimal"],
                  "greedy_regret_median": cs["regret_median_k_gt0"], "greedy_regret_p95": cs["regret_p95_k_gt0"],
                  "budgets_moves": d["budgets"]["cpsat_moves"], "legacy_point": cs["legacy_point_median_ts_k20_1G12C"],
                  "note": cs["note"]},
    }


def summarise_e2c_asi(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_test_days": len(d["days"]), "provenance": d["provenance"], "gate_pass": d["gate"]["pass"],
                           "prereg_rule_outcomes": d["prereg_rule_outcomes"], "by_probe": {}}
    fracs = d["budgets"]["fraction_of_line_total"]
    for p, r in d["mean_hourly"].items():
        lines = sorted({k.split("|")[0] for k in r if "|" in k and k.split("|")[1] == "endpoint"})
        out["by_probe"][p] = {
            "y_base_gpus_per_hour": _mean(r["y0"]),
            "lines": {
                ln: {"endpoint_gpus_per_hour": _mean(r[f"{ln}|endpoint"]), "endpoint_ci95": _ci(r[f"{ln}|endpoint"]),
                     "total_cost": _mean(r[f"{ln}|total_cost"]),
                     "dy_by_fraction_of_budget": dict(zip([str(f) for f in fracs], r[f"{ln}|dy_frac"]["mean"]))}
                for ln in lines
            },
            "preemption": d["ratios_and_decomposition"][p],
        }
    return out


def summarise_e1bs(d: dict[str, Any]) -> dict[str, Any]:
    ps = d["primary_stratified"]
    pc = d["positive_control_cluster_x_arrivals"]
    nc = d["negative_control_ready_delay"]
    return {
        "n_cluster_hours": d["unadjusted"]["n"],
        "rho_unadjusted": d["unadjusted"]["rho"],
        "rho_stratified": ps["rho"],
        "rho_stratified_fisher_ci95": ps["ci95_fisher"],
        "placebo_p95_abs_rho": ps["placebo"]["null_p95_abs_rho"],
        "placebo_p": ps["placebo"]["empirical_two_sided_p"],
        "block_bootstrap_ci95": ps["block_bootstrap"]["ci95"],
        "n_blocks": ps["block_bootstrap"]["n_blocks"],
        "n_strata_used": ps["n_strata_used"],
        "n_rows_used": ps["n_rows_used"],
        "positive_control_rho": pc["rho"],
        "positive_control_placebo_p95": pc["placebo"]["null_p95_abs_rho"],
        "negative_control_rho": nc["rho"],
        "negative_control_placebo_p95": nc["placebo"]["null_p95_abs_rho"],
        "mechanism_legs": d["mechanism_legs"],
        "sensitivity_rho": {k: v["rho"] for k, v in d["sensitivity"].items()},
        "decision": d["decision"]["label"],
        "reproduction_gate": d["inventory"]["reproduction_gate"],
    }


def summarise_e4b(d: dict[str, Any]) -> dict[str, Any]:
    keep = ("n", "n_pos", "n_neg", "mean", "hl_median", "ci95_lo", "ci95_hi", "p_exact_twosided")
    out: dict[str, Any] = {"complete": d["complete"], "completeness": d["completeness"], "runs_per_arm": d["runs_per_arm"],
                           "wall_s_median_by_arm": d["wall_s_median_by_arm"], "contrasts": {}}
    for cid, c in d["contrasts"].items():
        out["contrasts"][cid] = {
            "description": c["description"], "per_workload_new": c["per_workload_new"], "by_family_new": c["by_family_new"],
            **{grp: {k: c[grp][k] for k in keep} for grp in ("new6", "frozen12", "pooled18")},
            "predicted_positive_hits": c["predicted_positive_hits"], "predicted_positive_n": c["predicted_positive_n"],
            **{k: c[k] for k in ("pooled18_p_holm", "R1_direction_replicated", "R2_pooled_significant", "verdict") if k in c},
        }
    return out


def summarise_spot26_fixed(d: dict[str, Any]) -> dict[str, Any]:
    """DEVIATION_SPOT26.md: corrected (no double release) against the published, defective replay."""
    out: dict[str, Any] = {"gates": d["gates"], "gates_pass": d["gates_pass"], "regimes": {}}
    for reg in d["fixed_summary"]:
        fx = {r["policy"]: r for r in d["fixed_summary"][reg]}
        fz = {r["policy"]: r for r in d["frozen_summary"][reg]}
        base = fx["FGD-port"]["admitted_hp_gpu_hours"]
        cb = fx["CoBAS-full-preempt"]
        out["regimes"][reg] = {
            "hp_gpu_h_fixed": {p: fx[p]["admitted_hp_gpu_hours"] for p in fx},
            "hp_gpu_h_published_defective": {p: fz[p]["admitted_hp_gpu_hours"] for p in fz},
            "rejected_hp_jobs_fixed": {p: fx[p]["rejected_hp_jobs"] for p in fx},
            "preempt_gain_pct_vs_fgd_fixed": 100.0 * (cb["admitted_hp_gpu_hours"] - base) / base,
            "preempt_gain_pct_vs_fgd_published_defective": 100.0 * (fz["CoBAS-full-preempt"]["admitted_hp_gpu_hours"] - fz["FGD-port"]["admitted_hp_gpu_hours"])
                                                           / fz["FGD-port"]["admitted_hp_gpu_hours"],
            "preempted_spot_jobs_fixed": cb["preempted_spot_jobs"],
            "expost_preempt_lost_gpu_hours_fixed": cb["expost_preempt_lost_gpu_hours"],
            "admitted_spot_gpu_hours_fixed": {p: fx[p]["admitted_spot_gpu_hours"] for p in fx},
        }
    return out


def summarise_borg_e9v2(d: dict[str, Any]) -> dict[str, Any]:
    """PREREG_BORG_E9V2.md: contended 2D replay, the cell is the unit of analysis."""
    keep = ("n", "mean", "sd", "hl_median", "ci95_lo", "ci95_hi", "p_exact_twosided", "p_holm", "wins", "losses", "arm", "baseline", "per_cell_diff_pp")
    return {
        "n_cells": d["n_cells"], "gates": d["gates"], "design": d["design"], "cells": d["cells"],
        "by_policy": {f"load_{r['load']:g}": {q["policy"]: {k: q[k] for k in ("admitted_pct", "adm_cpu_pct", "adm_mem_pct", "reject_pct", "gap_share_mean")}
                                               for q in d["by_policy"] if q["load"] == r["load"]} for r in d["by_policy"]},
        "contrasts": {ld: {cid: {k: c[k] for k in keep if k in c} for cid, c in block.items()} for ld, block in d["contrasts"].items()},
        "verdicts_primary_load": d["verdicts_primary_load"], "ranking_primary_load": d["ranking_primary_load"],
    }


def summarise_e4x(d: dict[str, Any]) -> dict[str, Any]:
    """PREREG_E4X.md: the sensitivity suite; only complete experiments carry results."""
    done = {k: v for k, v in d["completeness"].items() if v["complete"]}
    return {"completeness": {k: {q: v[q] for q in ("n_expected", "n_done", "complete", "fatal_invariants", "prior_leak_violations")} for k, v in d["completeness"].items()},
            "n_runs_complete_experiments": int(sum(v["n_done"] for v in done.values())), "results": d["results"]}


def summarise_repeat_runs(d: dict[str, Any]) -> dict[str, Any]:
    """DEVIATION_E4X_REPRO.md: jobs the queue ran twice."""
    return {k: d[k] for k in ("n_pairs", "n_identical", "n_different", "abs_diff_pp_max", "abs_diff_pp_median_among_different", "arms_with_a_difference", "by_arm")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="directory holding the result trees (e.g. out/supp)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fns = {"pai20_e1c": summarise_e1c, "pai20_e11": summarise_e11_pai, "pai20_e2c": summarise_e2c_pai,
           "asi26_e1bs": summarise_e1bs, "asi26_e11": summarise_e11_asi, "asi26_e2c": summarise_e2c_asi, "fgd23_e4b": summarise_e4b,
           "spot26_fixed": summarise_spot26_fixed, "borg19_e9v2": summarise_borg_e9v2,
           "fgd23_e4x": summarise_e4x, "fgd23_repeat_runs": summarise_repeat_runs}
    out: dict[str, Any] = {
        "status": "post-freeze pre-registered descriptive supplements; not part of the confirmatory family",
        "prereg": ["PREREG_COARSEN.md", "PREREG_SHAPLEY.md", "PREREG_UNLOCK.md", "PREREG_E1BS.md", "PREREG_E4B.md", "DEVIATION_SPOT26.md", "PREREG_BORG_E9V2.md", "PREREG_E4X.md", "DEVIATION_E4X_REPRO.md"],
        "sources": {},
    }
    for key, fn in fns.items():
        if key in OPTIONAL and not any(list(args.root.glob(pat)) for pat in SOURCES[key]):
            print(f"{key}: not present under {args.root}, skipped")
            continue
        d, rel = _load(args.root, key)
        out[key] = fn(d)
        out["sources"][key] = {"results_json": rel}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} B)")


if __name__ == "__main__":
    main()
