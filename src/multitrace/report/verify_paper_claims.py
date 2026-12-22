"""Automated Claim-to-JSON, Font-Type, and Page-Budget Verifier for CoBAS CSCWD 2027 Paper
(`src/multitrace/report/verify_paper_claims.py`).

Checks:
  1. Compiled PDF page count is strictly <= 6 pages.
  2. Zero Type 3 bitmap fonts across all PDF pages (all embedded fonts Type 1 / TrueType / CIDFontType2).
  3. Zero em-dashes (`---` or Unicode U+2014) in manuscript prose.
  4. Key numerical claims in `cobas_cscwd2027.tex` match `master_summary.json` within rounding tolerance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pypdf import PdfReader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-json", type=Path, required=True)
    ap.add_argument("--tex-path", type=Path, required=True)
    ap.add_argument("--pdf-path", type=Path, required=True)
    ap.add_argument("--supplement-json", type=Path, default=None,
                    help="results_summary/supplement_summary.json (post-freeze supplements); enables Check 5")
    args = ap.parse_args()

    master = json.loads(args.master_json.read_text(encoding="utf-8"))
    tex = args.tex_path.read_text(encoding="utf-8")

    # 1. Page budget check
    reader = PdfReader(str(args.pdf_path))
    n_pages = len(reader.pages)
    print(f"[Check 1] PDF page count: {n_pages} (limit <= 6)")
    if n_pages > 6:
        raise RuntimeError(f"Page budget exceeded: {n_pages} pages > 6!")

    # 2. Font check (ensure no Type 3 bitmap fonts)
    type3_fonts = []
    for p_idx, page in enumerate(reader.pages):
        res = page.get("/Resources") or {}
        fonts = res.get("/Font") or {}
        for f_name, f_ref in fonts.items():
            f_obj = f_ref.get_object()
            subtype = str(f_obj.get("/Subtype", ""))
            if subtype == "/Type3":
                type3_fonts.append((p_idx + 1, str(f_name)))
    print(f"[Check 2] Type 3 bitmap fonts found: {len(type3_fonts)}")
    if type3_fonts:
        raise RuntimeError(f"Forbidden Type 3 fonts found: {type3_fonts}")

    # 3. Prose punctuation check (no em-dash U+2014; allow `---` only if absent or inside tabular)
    if "\u2014" in tex:
        raise RuntimeError("Found Unicode em-dash U+2014 in TeX source!")
    non_table_lines = []
    in_table = False
    for line in tex.splitlines():
        if "\\begin{tabular}" in line:
            in_table = True
        elif "\\end{tabular}" in line:
            in_table = False
        elif not in_table and "---" in line:
            non_table_lines.append(line)
    print(f"[Check 3] Prose em-dashes outside tables: {len(non_table_lines)}")
    if non_table_lines:
        raise RuntimeError(f"Found em-dash `---` in prose: {non_table_lines}")

    # 4. Exact numerical anchor verification against master_summary.json
    arm_map = {r["arm"]: r for r in master["fgd23_e4"]["confirm12_arm_summary"]}
    con_map = {r["contrast_id"]: r for r in master["fgd23_e4"]["paired_contrasts"]}
    tfgd_map = {r["arm"]: r for r in master["fgd23_tfgd"]["summary_by_arm"]}
    v3p = master["asi26"]["e1b_v3p_and_delay"]["v3p_accounting_band"]

    expected_strings = [
        f"{v3p['probe_4g48c_v3p_central_pct']:.2f}\\%",             # 20.35%
        f"{arm_map['S07-CoBAS-k16-online']['m1_mean_12wl']:.2f}\\%", # 94.03%
        f"{arm_map['R09-CoBAS-R']['m1_mean_12wl']:.2f}\\%",          # 94.23%
        f"{arm_map['N10-CoBAS-R-all1523']['m1_mean_12wl']:.2f}\\%",  # 94.30%
        f"{arm_map['S06p-FGD-online']['m1_mean_12wl']:.2f}\\%",      # 93.84%
        f"{arm_map['R03-FGD-fragMultiPod']['rollbacks_mean_12wl']:.1f}",  # 220.5
        f"{con_map['E4-B1_CoBAS_k16_vs_BestFit_confirm12']['mean']:.2f}", # 3.38
        f"{con_map['E4-B2_CoBAS_k16_vs_SynergyProp_confirm12']['mean']:.2f}", # 2.69
        f"{con_map['E4-B3_CoBAS_k16_vs_TetrisMem_confirm12']['mean']:.2f}", # 5.02
        f"{tfgd_map['S07-CoBAS-k16-online']['geomean_ratio_vs_fgd_online']:.2f}", # 1.46
        f"{tfgd_map['R09-CoBAS-R']['geomean_ratio_vs_fgd_online']:.2f}", # 4.54
        "2,010",
        "22,941",
        "96,580",
    ]
    for s in expected_strings:
        if s not in tex:
            raise RuntimeError(f"Expected numerical anchor `{s}` from master_summary.json not found in {args.tex_path.name}!")
    print(f"[Check 4] All {len(expected_strings)} key numerical anchors verified against master_summary.json!")

    # 5. Post-freeze supplements (PREREG_COARSEN / _SHAPLEY / _UNLOCK / _E1BS): anchors and retired claims
    if args.supplement_json is not None:
        supp = json.loads(args.supplement_json.read_text(encoding="utf-8"))
        e1c, e1bs = supp["pai20_e1c"], supp["asi26_e1bs"]
        u8 = supp["pai20_e2c"]["by_probe"]["8G_96C"]
        u1 = supp["pai20_e2c"]["by_probe"]["1G_12C"]
        cps = supp["pai20_e2c"]["cpsat"]
        asi448 = supp["asi26_e11"]["by_mode_probe"]["other_evictable|4G_48C"]
        asi_u = supp["asi26_e2c"]["by_probe"]["gpu1_cpu12"]
        n_test_days = int(master["asi26"]["e1_4440h"][0]["test_days"])
        supp_strings = [
            f"{n_test_days} held-out",                                                    # 82 held-out
            f"{v3p['probe_4g48c_v0_pct']:.2f}\\%",                                         # 26.02% (same-basis V0)
            f"${e1c['v3p_central_ratio_min']:.2f}$--${e1c['v3p_central_ratio_max']:.2f}\\times$",  # 0.91--1.20x
            f"{e1c['v0_cpu_occupancy_over_true_time_average']:.2f}\\times",               # 1.48x
            f"{e1c['pi_gate']['max_abs_diff_cpu_only_vs_gpu']:.3f}",                       # 0.016
            f"+{u8['dy_instance_level_gpus']:.1f}",                                        # +231.1
            f"+{u8['dy_instance_level_pct_of_base']:.1f}\\%",                              # +27.4%
            f"+{u1['dy_instance_level_gpus']:.1f}",                                        # +75.0
            f"{u8['dy_instance_level_ci95'][0]:.1f}--{u8['dy_instance_level_ci95'][1]:.1f}",  # 188.1--281.7
            f"+{u8['dy_legacy_aggregate_gpus']:.1f}",                                      # +150.6 (aggregate, kept for comparison)
            f"{cps['n_proven_optimal']} of {cps['n_solves']}",                             # 557 of 560
            f"{asi448['band_lo_pct']['C']:.1f}\\%--{asi448['band_hi_pct']['C']:.1f}\\%",  # 4.3%--19.2%
            f"{asi_u['preemption']['A4_preempt_nonHP_reqbasis']['gross_ratio_all_hosts']:.2f}",  # 0.86
            f"{e1bs['rho_stratified']:+.3f}",                                              # +0.062
            f"[{e1bs['block_bootstrap_ci95'][0]:+.3f}, {e1bs['block_bootstrap_ci95'][1]:+.3f}]",  # [-0.012, +0.141]
            f"{e1bs['negative_control_rho']:+.3f}",                                        # -0.049
        ]
        if "fgd23_e4b" in supp:  # PREREG_E4B.md: the pooled 18-workload contrasts decide the wording
            e4b = supp["fgd23_e4b"]["contrasts"]
            pp, kk = e4b["E4B-P"], e4b["E4B-K1"]
            if not (supp["fgd23_e4b"]["complete"] and pp["R2_pooled_significant"] and kk["R2_pooled_significant"]):
                raise RuntimeError("E4b is incomplete or not significant; the manuscript must not claim an advantage over online FGD")
            supp_strings += [
                f"{pp['pooled18']['mean']:+.2f}", f"{pp['pooled18']['p_exact_twosided']:.3f}",      # +0.33, 0.027
                f"{kk['pooled18']['mean']:+.2f}", f"{kk['pooled18']['p_exact_twosided']:.3f}",      # +0.51, 0.012
                f"{pp['pooled18']['n_pos']}/{pp['pooled18']['n_neg']}",                               # 15/3
                f"{pp['new6']['mean']:+.2f}", f"{kk['new6']['mean']:+.2f}",                          # +0.61, +0.74
                f"{kk['pooled18_p_holm']:.3f}",                                                       # 0.024
                f"{pp['frozen12']['p_exact_twosided']:.3f}",                                          # 0.233 (frozen 12 alone, still reported)
                "pre-registered replication",
            ]
        if "borg19_e9v2" in supp:  # PREREG_BORG_E9V2.md: verdicts at load 1.0 decide the wording
            bg = supp["borg19_e9v2"]
            if not bg["gates"]["all_pass"]:
                raise RuntimeError("Borg19 E9v2 gates did not pass; the manuscript must not report its contrasts")
            a1, c1 = bg["by_policy"]["load_1"], bg["contrasts"]["load_1"]
            for cid in ("B-P", "B-K1", "B-K2"):
                if bg["verdicts_primary_load"][cid] != "better":
                    raise RuntimeError(f"Borg19 E9v2 {cid} verdict is '{bg['verdicts_primary_load'][cid]}'; the Borg sentence must say so")
            supp_strings += [
                f"{a1['CoBAS-2D-k16']['admitted_pct']:.2f}\\%", f"{a1['FGD-2D']['admitted_pct']:.2f}\\%",        # 95.73%, 93.44%
                f"{a1['Tetris-2D']['admitted_pct']:.2f}\\%", f"{a1['BestFit-2D']['admitted_pct']:.2f}\\%",       # 95.18%, 89.18%
                f"{c1['B-P']['mean']:+.2f}", f"{c1['B-K2']['mean']:+.2f}",                                          # +2.28, +0.54
                f"{c1['B-P']['wins']}/{c1['B-P']['n']} cells", f"{c1['B-K2']['wins']}/{c1['B-K2']['n']})",          # 8/8 cells, 7/8)
                f"Holm $p={c1['B-P']['p_holm']:.3f}$",                                                               # 0.023
                f"{a1['Tetris-2D']['reject_pct']:.1f}\\% vs.\\ {a1['CoBAS-2D-k16']['reject_pct']:.1f}\\%",      # 2.3% vs. 3.0%
            ]
            lo, hi = bg["contrasts"]["load_0.8"], bg["contrasts"]["load_1.2"]
            if any(lo[c]["p_holm"] < 0.05 for c in ("B-P", "B-K1", "B-K2")) and "no baseline differs significantly at load 0.8" in tex:
                raise RuntimeError("Borg19 E9v2: a baseline differs at load 0.8 but the manuscript says none does")
            if hi["B-K2"]["p_holm"] < 0.05 and "ties it at load 1.2" in tex:
                raise RuntimeError("Borg19 E9v2: CoBAS-2D-k16 and Tetris-2D differ at load 1.2 but the manuscript says they tie")
        if "spot26_fixed" in supp:  # DEVIATION_SPOT26.md: corrected replay (no double release of preempted Spot jobs)
            sp = supp["spot26_fixed"]
            if not sp["gates_pass"]:
                raise RuntimeError("Spot26 corrected replay did not pass its gates; the manuscript must not report it")
            for reg in ("8GPU_pools_nodeScale070", "8GPU_pools_nodeScale055"):
                r = sp["regimes"][reg]
                hp = r["hp_gpu_h_fixed"]
                supp_strings += [
                    f"{r['preempt_gain_pct_vs_fgd_fixed']:+.1f}\\%",                                   # +3.3%, +0.1%
                    f"{hp['CoBAS-full-preempt'] / 1000:.1f}k", f"{hp['FGD-port'] / 1000:.1f}k",        # 496.5k / 480.8k, 425.6k / 425.3k
                    f"{hp['BestFit'] / 1000:.1f}k",                                                    # 541.1k, 518.1k
                    f"{(hp['CoBAS-full-preempt'] - hp['FGD-port']) / 1000:+.2f}k",                     # +15.74k, +0.35k (figure caption)
                    f"{r['preempted_spot_jobs_fixed']:.0f} Spot jobs/block",                           # 107
                ]
                if hp["BestFit"] > hp["CoBAS-full-preempt"] and "\\texttt{BestFit} admits more in both regimes" not in tex:
                    raise RuntimeError("Spot26: BestFit admits more HP work than the preempting policy; the manuscript must say so")
        if "fgd23_e4x" in supp:  # PREREG_E4X.md: half-sentences on the sensitivity suite
            ex = supp["fgd23_e4x"]
            r = ex["results"]
            supp_strings.append(f"{ex['n_runs_complete_experiments']:,} runs")                                  # 2,310 runs
            if "x2_e4b_fullarms" in r:
                x2 = r["x2_e4b_fullarms"]
                b = [x2[f"E4-B{i}_CoBAS_k16_vs_{n}_confirm12"]["pooled18"] for i, n in ((3, "TetrisMem"), (1, "BestFit"), (2, "SynergyProp"))]
                supp_strings.append("$" + "$, $".join(f"{q['mean']:+.2f}" for q in b[:2]) + f"$, and ${b[2]['mean']:+.2f}$ pp")   # +4.40, +3.06, and +2.41
                if any(q["wins"] != 18 for q in b):
                    raise RuntimeError("E4x x2: a baseline contrast is not 18/18; the manuscript says it is")
                abl = [x2[k] for k in ("ABL-1_Joint_vs_noJoint_confirm12", "ABL-2_Action_vs_cpuFirst_confirm12", "ABL-3_MultiCopy_k16_vs_k1_confirm12", "E4-K3_CoBAS_R_vs_CoBAS_k16_confirm12")]
                supp_strings.append("$" + "$, $".join(f"{a['pooled18']['mean']:+.2f}" for a in abl) + "$ pp")       # +2.66, +1.29, +0.18, +0.18
                if max(a["pooled18_q_bh"] for a in abl) > 0.016 or "$q_{\\text{BH}}\\le 0.016$" not in tex:
                    raise RuntimeError("E4x x2: an ablation's pooled BH q exceeds the 0.016 the manuscript states")
            if "x3_depth" in r:
                x3 = r["x3_depth"]
                m = x3["mean_m1_by_k"]
                supp_strings += [f"{m['1']:.2f}\\%, {m['16']:.2f}\\%, and {m['64']:.2f}\\%", f"$p={x3['sign_test_p']:.2f}$"]   # 93.93%, 94.11%, and 94.01%; p=0.30
                if x3["verdict"].startswith("deeper") or max(m, key=m.get) != "16":
                    raise RuntimeError("E4x x3: the depth verdict no longer matches the manuscript's wording")
            if "x4a_prior_oracle" in r:
                gap = max(abs(r["x4a_prior_oracle"][k]["mean"]) for k in ("fgd_online_minus_oracle", "cobas_k16_online_minus_oracle"))
                if gap > 0.07 + 5e-4:
                    raise RuntimeError(f"E4x x4a: the online-vs-oracle gap is {gap:.3f} pp, above the 0.07 pp in the manuscript")
            if "x1_native_rearr" in r:
                e = r["x1_native_rearr"]["cobas_r_vs_native_envelope"]
                supp_strings += [f"${e['mean']:+.2f}$ pp (${e['wins']}/{e['losses']}$, $p={e['p_exact_twosided']:.3f}$)"]             # +0.40 pp (15/3, p=0.016)
                if not e["verdict"].startswith("better"):
                    raise RuntimeError("E4x x1: CoBAS-R is not better than the native envelope; the manuscript says it is")
            if "x6_seeds" in r:
                a, b = r["x6_seeds"]["k16_vs_fgd"]["seeds20"], r["x6_seeds"]["r_vs_fgd"]["seeds20"]
                supp_strings.append(f"(${a['mean']:+.2f}$ and ${b['mean']:+.2f}$ pp; $p={a['p_exact_twosided']:.3f}$ and ${b['p_exact_twosided']:.3f}$)")   # +0.34, +0.51; 0.024, 0.010
            if "x5_crossfactor" in r:
                o5 = r["x5_crossfactor"]["k16_vs_fgd"]
                supp_strings.append(f"(${o5['overall']['mean']:+.2f}$ pp, ${o5['overall']['wins']}/{o5['overall']['losses']}$, $p={o5['overall']['p_exact_twosided']:.2f}$)")  # +0.12 pp, 5/7, p=0.91
                if o5["overall"]["p_exact_twosided"] < 0.05 or any(v >= 0 for v in o5["grid_pp"]["multigpu50"].values()):
                    raise RuntimeError("E4x x5: the cross-factor result no longer matches the manuscript's wording")
            if "x9_memcap" in r and abs(r["x9_memcap"]["mem_in_cap_vs_k16"]["mean"]) >= 0.01:
                raise RuntimeError("E4x x9: the memory-in-cap effect is not under 0.01 pp as the manuscript says")
            if "x4b_ordered" in r:
                o = r["x4b_ordered"]
                supp_strings += [f"${o['k16_vs_fgd']['ordered']['mean']:+.2f}$ pp, $p={o['k16_vs_fgd']['ordered']['p_exact_twosided']:.3f}$",   # +0.51 pp, p=0.060
                                 f"${o['r_vs_fgd']['ordered']['mean']:+.2f}$ pp, ${o['r_vs_fgd']['ordered']['wins']}/{o['r_vs_fgd']['ordered']['losses']}$"]  # +4.09 pp, 16/2
                if not all(o[k]["same_sign"] for k in ("k16_vs_fgd", "r_vs_fgd", "r_vs_k16")):
                    raise RuntimeError("E4x x4b: a contrast changes sign under trace-order arrivals; the manuscript says none does")
        if "fgd23_repeat_runs" in supp:  # DEVIATION_E4X_REPRO.md
            rp = supp["fgd23_repeat_runs"]
            supp_strings.append(f"of {rp['n_pairs']} runs repeated on a second host, {rp['n_different']} differed")
            stated = f"{rp['abs_diff_pp_max']:.2f} pp"                                    # the largest repeat difference, e.g. 0.24 pp
            if tex.count(stated) < 3:
                raise RuntimeError(f"repeat runs differ by up to {stated}; the manuscript must state this in Section V, the contributions and the conclusion")
            supp_strings.append(f"(median {rp['abs_diff_pp_median_among_different']:.2f})")
            if "deterministic hash tie-breaking" in tex or "bit-exactly" not in tex:
                raise RuntimeError("the manuscript must state that runs are not bit-reproducible")
        for s in supp_strings:
            if s not in tex:
                raise RuntimeError(f"Expected supplement anchor `{s}` from {args.supplement_json.name} not found in {args.tex_path.name}!")
        if e1bs["decision"] == "B4" and "undetermined" not in tex:
            raise RuntimeError("E1bs verdict is B4 but the manuscript does not report the association as undetermined!")
        retired = [
            "80 held-out",                       # the day split yields 82 test days
            "estimated strictly on training",    # the six pi calibration days fall in the TEST split
            "off-peak",                          # backfill explanation not supported (E1bs verdict B4)
            "within 1.5\\%",                     # no greedy-vs-CP-SAT gap of that size was ever computed
            "$A_3$, simulated",                  # actions are hypothetical, not simulated
            "integral relocation ($A_3$)",       # the +150.6 estimate was a host-aggregate fluid quantity
        ]
        if "spot26_fixed" in supp:   # numbers of the defective replay, and wording that presents preemption as a recovery
            retired += ["522.1k", "487.5k", "+8.6\\%", "+14.6\\%", "+41.3k", "+62.2k", "preemption restores", "recovers +"]
        if "borg19_e9v2" in supp:
            retired += ["probe gaps to 0", "161 for"]   # frozen E9e sentence that the result files never supported
        stale = [s for s in retired if s in tex]
        if stale:
            raise RuntimeError(f"Retired claims still present in {args.tex_path.name}: {stale}")
        print(f"[Check 5] {len(supp_strings)} supplement anchors verified; {len(retired)} retired claims absent.")


if __name__ == "__main__":
    main()
