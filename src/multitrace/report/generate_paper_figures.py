"""Publication-Grade Vector Figure Generator for CoBAS CSCWD 2027 Paper
(`src/multitrace/report/generate_paper_figures.py`).

Generates three double-column IEEE figures with Type 42 TrueType fonts embedded,
deterministic PDF metadata (`SOURCE_DATE_EPOCH=0`), Okabe-Ito colorblind-safe palette,
`constrained_layout=True` for zero label collisions, and strict per-axis provenance discipline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "cobas-multitrace-v1",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.35,
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size} B) & {png_p.name}")


def build_fig1(master: dict, out_dir: Path, supp: dict | None = None) -> None:
    """`supp` = results_summary/supplement_summary.json (post-freeze supplements). When given, panel (c)
    shows the instance-level PAI20 relocation gains (PREREG_UNLOCK.md rule A4) instead of the host-aggregate ones."""
    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.15), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.02, 1.04, 1.02]},
    )

    # Panel (a): ASI26 4,440h CPU-only idle GPU % across accounting definitions
    ax = axes[0]
    e1_map = {r["probe_id"]: r for r in master["asi26"]["e1_4440h"]}
    probes = ["gpu1_cpu12", "gpu4_cpu48", "gpu8_cpu64", "gpu8_cpu128"]
    p_labels = ["1G\n12C", "4G\n48C", "8G\n64C", "8G\n128C"]
    x = np.arange(len(probes))
    w = 0.25

    v0_vals = [e1_map[p]["v0_cpu_only_idle_gpu_pct"] for p in probes]
    ohp_vals = [e1_map[p]["ohp_cpu_only_idle_gpu_pct"] for p in probes]
    v1_vals = [e1_map[p]["v1_gpupods_only_cpu_short_pct"] for p in probes]

    ax.bar(x - w, v0_vals, width=w, color=C_RED, edgecolor="white", linewidth=0.4, label="V0 (All pods)")
    ax.bar(x, ohp_vals, width=w, color=C_ORANGE, edgecolor="white", linewidth=0.4, label="O_HP (HP pods)")
    ax.bar(x + w, v1_vals, width=w, color=C_BLUE, edgecolor="white", linewidth=0.4, label="V1 (GPU pods)")

    v3p = master["asi26"]["e1b_v3p_and_delay"]["v3p_accounting_band"]
    ax.errorbar(
        [1.0], [v3p["probe_4g48c_v3p_central_pct"]],
        yerr=[[v3p["probe_4g48c_v3p_central_pct"] - v3p["probe_4g48c_v3p_lo_pct"]],
              [v3p["probe_4g48c_v3p_hi_pct"] - v3p["probe_4g48c_v3p_central_pct"]]],
        fmt="D", color=C_DARK, markersize=3.8, capsize=2.6, elinewidth=1.0, label="V3p (185d raw)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels)
    ax.set_ylabel("CPU-Only Blocked Idle GPUs (%)")
    n_test_days = int(e1_map["gpu4_cpu48"]["test_days"])
    ax.set_title(f"(a) ASI26 Basis ({n_test_days} Test Days)", fontweight="bold")
    ax.set_ylim(0, 33)
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, borderpad=0.22, handletextpad=0.3)

    # Panel (b): ASI26 128-specification multiverse curve
    ax = axes[1]
    spec_rows = sorted(master["asi26"]["e10_spec_rows"], key=lambda r: r["cpu_only_short_idle_gpu_pct"])
    cb_colors = {"V0": C_RED, "V3p_mid": C_GREEN, "O_HP": C_ORANGE, "V1_gpupods": C_BLUE}
    cb_names = {"V0": "V0", "V3p_mid": "V3p", "O_HP": "O_HP", "V1_gpupods": "V1"}
    plotted_cb = set()
    for idx, r in enumerate(spec_rows):
        cb = r["cpu_basis"]
        lbl = cb_names[cb] if cb not in plotted_cb else None
        plotted_cb.add(cb)
        ax.scatter(idx + 1, r["cpu_only_short_idle_gpu_pct"], s=9, color=cb_colors[cb], label=lbl, alpha=0.88, edgecolors="none")

    med_128 = master["asi26"]["e10_spec_curve_128_and_placebo"]["median_across_128_specs_pct"]
    iqr_lo, iqr_hi = master["asi26"]["e10_spec_curve_128_and_placebo"]["iqr_across_128_specs_pct"]
    ax.axhspan(iqr_lo, iqr_hi, color=C_GRAY, alpha=0.13)
    ax.axhline(med_128, color=C_DARK, linestyle="--", linewidth=0.9)
    ax.text(3, med_128 + 1.3, f"Median = {med_128:.1f}% (128/128 > 0.5%)", fontsize=6.1, color=C_DARK)
    ax.set_xlabel("Sorted Specification Rank (1..128)")
    ax.set_ylabel("Blocked Idle GPUs (%)")
    ax.set_title("(b) ASI26 128-Spec Curve", fontweight="bold")
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 36)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, borderpad=0.22, columnspacing=0.5)

    # Panel (c): PAI20 A3 Real Pure-CPU Pool Relocation vs A1 Augmentation
    ax = axes[2]
    pai_e2 = {r["probe"]: r for r in master["pai20"]["e2_test_summary_by_probe"]}
    p_keys = ["1G_12C", "2G_24C", "4G_48C", "8G_96C"]
    p_disp = ["1G\n12C", "2G\n24C", "4G\n48C", "8G\n96C"]
    xp = np.arange(len(p_keys))
    wp = 0.34

    if supp is not None:
        e2c = supp["pai20_e2c"]
        a3_gains = [e2c["by_probe"][k]["dy_instance_level_gpus"] for k in p_keys]
        a3_label = "A3: Reloc to 83 CPU hosts (hyp. action)"
        cpsat_text = (
            "CP-SAT MISC (280 hosts):\n"
            f"greedy = optimum ({e2c['cpsat']['n_proven_optimal']}/{e2c['cpsat']['n_solves']} proven)"
        )
    else:
        a3_gains = [pai_e2[k]["dy_a3_real_cpu_pool_reloc_gpus"] for k in p_keys]
        a3_label = "A3: Reloc 83 CPU hosts (host-aggregate)"
        cpsat_text = "CP-SAT MISC (280 hosts):\nProven OPTIMAL = 475 GPUs"
    a1_gains = [pai_e2[k]["dy_a1_cpu16_gpus"] for k in p_keys]

    b1 = ax.bar(xp - wp / 2, a3_gains, width=wp, color=C_GREEN, edgecolor="white", linewidth=0.4, label=a3_label)
    ax.bar(xp + wp / 2, a1_gains, width=wp, color=C_SKY, edgecolor="white", linewidth=0.4, label="A1: +16C/host aug. (hyp.)")
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 6, f"+{h:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_DARK, fontweight="bold")

    ax.text(
        0.04, 0.66 if supp is not None else 0.61, cpsat_text,
        transform=ax.transAxes, fontsize=5.9,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F4F6F8", "edgecolor": "#CCCCCC", "linewidth": 0.5},
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(p_disp)
    ax.set_ylabel("Recovered Admissible GPUs")
    ax.set_title("(c) PAI20 Action Gain", fontweight="bold")
    ax.set_ylim(0, 460 if supp is not None else 395)  # head-room so the note box clears the +231 label
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, borderpad=0.22)

    _save_fig(fig, out_dir, "fig1_diagnosis_pai")


def build_fig2(stats_dir: Path, master: dict, out_dir: Path) -> None:
    curves = json.loads((stats_dir / "fgd23_e4_curves_summary.json").read_text(encoding="utf-8"))
    per_wl = json.loads((stats_dir / "fgd23_e4_per_workload_m1.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.28), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 0.98, 1.18]},
    )

    # Panel (a): Arrival trajectory on cpu250 (x = 70..130%)
    ax = axes[0]
    xs = np.array(curves["x_pct"][70:], dtype=float)
    c_wl = curves["by_workload_alloc"]["cpu250"]
    series_spec = [
        ("N10-CoBAS-R-all1523", "CoBAS-R (1523n)", C_GREEN, "-"),
        ("R09-CoBAS-R", "CoBAS-R (1213n)", C_BLUE, "-"),
        ("S07-CoBAS-k16-online", "CoBAS-k16", C_SKY, "--"),
        ("S06p-FGD-online", "FGD-online", C_ORANGE, "-."),
        ("S16-SynergyProp", "SynergyProp", C_PURPLE, ":"),
        ("S05-BestFit", "BestFit", C_GRAY, ":"),
        ("S17-TetrisMem", "TetrisMem", C_RED, "--"),
    ]
    for key, lbl, col, ls in series_spec:
        ys = np.array(c_wl[key][70:], dtype=float)
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=1.3)
    # M1 is the mean over arrival bins 100..130 (run_e4_suite.discretize_single_run), not 95..130
    ax.axvspan(100, 130, color="#EEF4FA", alpha=0.6)
    ax.text(115.0, 96.4, "M1 [100, 130]%", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax.set_xlabel("Submitted GPU Demand (% Cluster)")
    ax.set_ylabel("Allocated Cluster GPUs (%)")
    ax.set_title("(a) Arrival Curve (cpu250)", fontweight="bold")
    ax.set_xlim(70, 130)
    ax.set_ylim(70, 98.4)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, borderpad=0.2, labelspacing=0.18)

    # Panel (b): Family-stratified paired M1 difference vs FGD-online across 12 CONFIRM workloads
    ax = axes[1]
    fams = ["cpu", "gpuspec", "gpushare", "multigpu"]
    fam_labels = ["CPU\n(n=2)", "Spec\n(n=4)", "Share\n(n=3)", "MultiG\n(n=3)"]
    fam_wls = {
        "cpu": ["cpu100", "cpu250"],
        "gpuspec": ["gpuspec10", "gpuspec20", "gpuspec25", "gpuspec33"],
        "gpushare": ["gpushare40", "gpushare80", "gpushare100"],
        "multigpu": ["multigpu30", "multigpu40", "multigpu50"],
    }
    xf = np.arange(len(fams))
    wf = 0.34
    k16_means = [np.mean([per_wl[w]["S07-CoBAS-k16-online"] - per_wl[w]["S06p-FGD-online"] for w in fam_wls[f]]) for f in fams]
    r09_means = [np.mean([per_wl[w]["R09-CoBAS-R"] - per_wl[w]["S06p-FGD-online"] for w in fam_wls[f]]) for f in fams]

    ax.axhline(0.0, color=C_DARK, linewidth=0.8)
    ax.bar(xf - wf / 2, k16_means, width=wf, color=C_SKY, edgecolor="white", linewidth=0.4, label="CoBAS-k16 - FGD")
    ax.bar(xf + wf / 2, r09_means, width=wf, color=C_BLUE, edgecolor="white", linewidth=0.4, label="CoBAS-R - FGD")

    for i, f in enumerate(fams):
        pts_k = [per_wl[w]["S07-CoBAS-k16-online"] - per_wl[w]["S06p-FGD-online"] for w in fam_wls[f]]
        pts_r = [per_wl[w]["R09-CoBAS-R"] - per_wl[w]["S06p-FGD-online"] for w in fam_wls[f]]
        ax.scatter(np.full(len(pts_k), xf[i] - wf / 2), pts_k, s=10, color=C_DARK, zorder=4, alpha=0.75)
        ax.scatter(np.full(len(pts_r), xf[i] + wf / 2), pts_r, s=10, color=C_DARK, zorder=4, alpha=0.75)

    ax.text(0.03, 0.95, "Joint/Hetero families:\n9/9 workloads > 0", transform=ax.transAxes,
            fontsize=6.0, color=C_BLUE, fontweight="bold", va="top")
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_labels)
    ax.set_ylabel("Paired M1 Gain vs. FGD (pp)")
    ax.set_title("(b) Regime by Variant Family", fontweight="bold")
    ax.set_ylim(-0.82, 1.88)
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, borderpad=0.2)

    # Panel (c): Mechanism Decomposition Ladder (12 CONFIRM workloads mean M1)
    ax = axes[2]
    arm_map = {r["arm"]: r for r in master["fgd23_e4"]["confirm12_arm_summary"]}
    ladder = [
        ("S17-TetrisMem", "TetrisMem", C_GRAY),
        ("S05-BestFit", "BestFit", C_GRAY),
        ("S16-SynergyProp", "SynergyProp", C_PURPLE),
        ("S08-CoBAS-noJoint-online", "noJoint", C_RED),
        ("S09-CoBAS-cpuFirst-online", "cpuFirst", C_ORANGE),
        ("S10-CoBAS-k1-online", "CoBAS (k=1)", C_SKY),
        ("S06p-FGD-online", "FGD-online", "#888888"),
        ("S07-CoBAS-k16-online", "CoBAS-k16", C_BLUE),
        ("R09-CoBAS-R", "CoBAS-R", C_GREEN),
        ("N10-CoBAS-R-all1523", "CoBAS-R (1523n)", "#006D5B"),
    ]
    yl = np.arange(len(ladder))
    vals = [arm_map[k]["m1_mean_12wl"] for k, _, _ in ladder]
    cols = [c for _, _, c in ladder]
    lbls = [lb for _, lb, _ in ladder]

    ax.barh(yl, vals, height=0.66, color=cols, edgecolor="white", linewidth=0.4)
    for yi, v in enumerate(vals):
        ax.text(v + 0.08, yi, f"{v:.2f}%", va="center", ha="left", fontsize=6.0, color=C_DARK)

    ax.text(
        92.75, 0.38, "Rollbacks/run:\nR03: 220.5 vs\nCoBAS-R: 1.0 (-99.5%)",
        fontsize=5.5,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFF8EB", "edgecolor": "#E0C080", "linewidth": 0.5},
    )
    ax.set_yticks(yl)
    ax.set_yticklabels(lbls)
    ax.set_xlim(88.0, 96.65)
    ax.set_xlabel("Mean High-Load Allocation M1 (%)")
    ax.set_title("(c) Mechanism Ladder (Confirm-12)", fontweight="bold")
    ax.grid(axis="x", linestyle="--")

    _save_fig(fig, out_dir, "fig2_fgd_main_ablation")


def build_fig3(master: dict, out_dir: Path, supp: dict | None = None) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.12), constrained_layout=True,
        gridspec_kw={"width_ratios": [0.98, 1.04, 1.12]},
    )

    # Panel (a): Spot26 Contended HP/Spot Replay (nodeScale=0.70 and 0.55)
    ax = axes[0]
    if supp is not None and "spot26_fixed" in supp:
        # DEVIATION_SPOT26.md: the frozen replay released preempted Spot jobs twice; plot the corrected replay.
        fx = supp["spot26_fixed"]["regimes"]
        r70 = {p: v / 1000.0 for p, v in fx["8GPU_pools_nodeScale070"]["hp_gpu_h_fixed"].items()}
        r55 = {p: v / 1000.0 for p, v in fx["8GPU_pools_nodeScale055"]["hp_gpu_h_fixed"].items()}
    else:
        regs = master["spot26"]["v2_node_scaled_regimes"]
        r70 = {r["policy"]: r["admitted_hp_gpu_hours"] / 1000.0 for r in regs["8GPU_pools_nodeScale070"]}
        r55 = {r["policy"]: r["admitted_hp_gpu_hours"] / 1000.0 for r in regs["8GPU_pools_nodeScale055"]}

    pols = ["FGD-port", "CoBAS-noJoint", "CoBAS-full-preempt", "BestFit"]
    p_lbls = ["FGD\nport", "CoBAS\nnoJoint", "CoBAS\npreempt", "BestFit\ngreedy"]
    xs = np.arange(len(pols))
    ws = 0.35
    ax.bar(xs - ws / 2, [r70[p] for p in pols], width=ws, color=C_SKY, edgecolor="white", linewidth=0.4, label="70% Nodes")
    ax.bar(xs + ws / 2, [r55[p] for p in pols], width=ws, color=C_BLUE, edgecolor="white", linewidth=0.4, label="55% Nodes")
    ax.set_xticks(xs)
    ax.set_xticklabels(p_lbls)
    ax.set_ylabel("Admitted HP Work (k GPU-h)")
    ax.set_title("(a) Spot26 HP Admission", fontweight="bold")
    ax.set_ylim(380, 578)
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, borderpad=0.22)

    # Panel (b): ASI26 4,440h ASW Topological 128-GPU Gang Admissibility
    ax = axes[1]
    asw_rows = {r["gpu_spec_public"]: r for r in master["asi26"]["e6_asw_and_net"]["e6_test_asw_gang_slots_by_spec"]}
    specs = ["XPU-E", "XPU-A", "A100", "H20"]
    xa = np.arange(len(specs))
    wa = 0.26

    ac_gpu = [asw_rows[s]["mean_across_asw_gpuonly_128"] for s in specs]
    ac_jnt = [asw_rows[s]["mean_across_asw_joint96_128"] for s in specs]
    wi_jnt = [asw_rows[s]["mean_within_asw_joint96_128"] for s in specs]

    ax.bar(xa - wa, ac_gpu, width=wa, color=C_SKY, edgecolor="white", linewidth=0.4, label="Across-ASW (GPU-only)")
    ax.bar(xa, ac_jnt, width=wa, color=C_BLUE, edgecolor="white", linewidth=0.4, label="Across-ASW (Joint 96C)")
    ax.bar(xa + wa, wi_jnt, width=wa, color=C_RED, edgecolor="white", linewidth=0.4, label="Within-ASW (Joint 96C)")
    ax.annotate(
        "ASW too small\nfor 128 GPUs", xy=(2 + wa, 0.02), xytext=(1.78, 0.62),
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": C_RED}, fontsize=5.9, color=C_RED,
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(specs)
    ax.set_ylabel("Admissible 128-GPU Gangs")
    ax.set_title("(b) ASI26 ASW Gang Slots", fontweight="bold")
    ax.set_ylim(0, 1.50)
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, borderpad=0.2)

    # Panel (c): T-fgd 5-Round Latin-Square Single-Core Latency Ratio
    ax = axes[2]
    tfgd_sum = {r["arm"]: r for r in master["fgd23_tfgd"]["summary_by_arm"]}
    t_order = [
        ("S05-BestFit", "BestFit", C_GRAY),
        ("S06p-FGD-online", "FGD-online", C_ORANGE),
        ("S16-SynergyProp", "SynergyProp", C_PURPLE),
        ("S17-TetrisMem", "TetrisMem", C_SKY),
        ("S07-CoBAS-k16-online", "CoBAS-k16", C_BLUE),
        ("S08-CoBAS-noJoint-online", "noJoint", C_RED),
        ("R09-CoBAS-R", "CoBAS-R", C_GREEN),
    ]
    yt = np.arange(len(t_order))
    ratios = [tfgd_sum[k]["geomean_ratio_vs_fgd_online"] for k, _, _ in t_order]
    lo_err = [tfgd_sum[k]["geomean_ratio_vs_fgd_online"] - tfgd_sum[k]["ci95_ratio_lo"] for k, _, _ in t_order]
    hi_err = [tfgd_sum[k]["ci95_ratio_hi"] - tfgd_sum[k]["geomean_ratio_vs_fgd_online"] for k, _, _ in t_order]

    ax.barh(
        yt, ratios, xerr=[lo_err, hi_err], height=0.62, color=[c for _, _, c in t_order],
        edgecolor="white", linewidth=0.4, capsize=2.0, error_kw={"lw": 0.8},
    )
    ax.axvline(1.0, color=C_GRAY, linestyle=":", linewidth=0.8)
    ax.axvline(5.0, color=C_RED, linestyle="--", linewidth=1.0)
    ax.text(4.86, 1.35, "pre-set 5x\nbudget", ha="right", va="center", fontsize=5.9, color=C_RED, fontweight="bold")

    for yi, r_val in enumerate(ratios):
        pos = r_val + 0.12 if r_val < 4.0 else r_val - 0.96
        col_txt = C_DARK if r_val < 4.0 else "white"
        ax.text(pos, yi, f"{r_val:.2f}x", va="center", ha="left", fontsize=6.1, color=col_txt, fontweight="bold")

    ax.set_yticks(yt)
    ax.set_yticklabels([lb for _, lb, _ in t_order])
    ax.set_xlim(0, 5.45)
    ax.set_xlabel("Wall-Time Ratio vs. FGD-online (5 Rounds)")
    ax.set_title("(c) Single-Core Latency (T-fgd)", fontweight="bold")
    ax.grid(axis="x", linestyle="--")

    _save_fig(fig, out_dir, "fig3_dynamic_topo_latency")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-dir", type=Path, default=Path.home() / "research/results/multitrace/_agg/final_paper_stats")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "research/results/multitrace/_agg/paper_figures")
    ap.add_argument("--supplement-json", type=Path, default=None,
                    help="results_summary/supplement_summary.json; default: <stats-dir>/supplement_summary.json if present")
    ap.add_argument("--only", choices=["fig1", "fig2", "fig3"], default=None)
    args = ap.parse_args()

    stats_dir, out_dir = args.stats_dir, args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    master = json.loads((stats_dir / "master_summary.json").read_text(encoding="utf-8"))
    supp_path = args.supplement_json or (stats_dir / "supplement_summary.json")
    supp = json.loads(supp_path.read_text(encoding="utf-8")) if supp_path.exists() else None
    print(f"supplement summary: {supp_path if supp is not None else 'not found (panel 1c uses the host-aggregate estimate)'}")

    if args.only in (None, "fig1"):
        build_fig1(master, out_dir, supp)
    if args.only in (None, "fig2"):
        build_fig2(stats_dir, master, out_dir)
    if args.only in (None, "fig3"):
        build_fig3(master, out_dir, supp)


if __name__ == "__main__":
    main()
