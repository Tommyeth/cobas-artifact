"""Check E4 and E4b statistics, rebuild the supplementary summary and draw Figures 1–3."""
from pathlib import Path
import os
import sys
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
REPORT = ROOT / "src/multitrace/report"
FGD = ROOT / "src/multitrace/fgd"
STATS = ROOT / "results_summary"
RESULTS = ROOT / "results"
sys.path[:0] = [str(REPORT), str(FGD)]
os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl"))
import pandas as pd
import numpy as np
from build_all_stats_and_tables import exact_wilcoxon_hl, bh_adjust
import analyze_e4b


def check(value, expected, key):
    if isinstance(expected, dict) and isinstance(value, dict) and value.keys() == expected.keys():
        for field in expected:
            check(value[field], expected[field], f"{key}/{field}")
    elif isinstance(expected, (int, float)) and isinstance(value, (int, float)):
        if not np.isclose(value, expected, atol=1e-8, rtol=0):
            raise ValueError(f"{key}: {value} != {expected}")
    elif value != expected:
        raise ValueError(f"{key} differs from the archived value")


def main():
    OUT.mkdir(exist_ok=True)
    master = json.loads((STATS / "master_summary.json").read_text())["fgd23_e4"]
    source = STATS / "fgd23_e4_workload_arm_summary.csv"
    table = pd.read_csv(source)
    check(int(table.n_seeds.sum()), 2010, "run count")
    held = table[table.split == "confirm"]
    check(int(held.n_seeds.sum()), 1560, "confirm count")
    means = held.groupby("arm").m1_mean.mean().sort_values(ascending=False)
    check(means.round(4).to_dict(), {r["arm"]: r["m1_mean_12wl"] for r in master["confirm12_arm_summary"]}, "M1")
    means.to_csv(OUT / "confirmation_means.csv")
    cols = {"M1_alloc_pct": "m1_mean", "alloc_x130_pct": "x130_mean", "frag_x130_pct": "frag_x130_mean"}
    stats, confirm = [], []
    for ref in master["paired_contrasts"]:
        data = held if ref["scope"] == "confirm12" else table
        matrix = data.pivot(index="workload", columns="arm", values=cols[ref["metric"]])
        paired = matrix[[ref["arm_treat"], ref["arm_ctrl"]]].dropna()
        differences = paired.iloc[:, 0] - paired.iloc[:, 1]
        computed = exact_wilcoxon_hl(differences.to_numpy())
        for k, v in computed.items():
            check(v, ref[k], f"{ref['contrast_id']}/{k}")
        stats.append(dict(contrast_id=ref["contrast_id"], **computed))
        if ref["scope"] == "confirm12":
            confirm.append((stats[-1], ref))
    check(len(stats), 20, "paired contrast count")
    for (row, ref), q in zip(confirm, bh_adjust([s["p_exact_twosided"] for s, _ in confirm])):
        check(q, ref["q_bh_confirm"], ref["contrast_id"] + "/q")
        row["q_bh_confirm"] = q
    pd.DataFrame(stats).to_csv(OUT / "paired_contrasts.csv", index=False)
    print("E4: verified 13 confirmation means and 20 paired comparisons from 2,010 runs.")
    extra = RESULTS / "fgd23_E4b"
    runs = pd.read_csv(extra / "e4b_analysis.runs.csv")
    saved = json.loads((extra / "e4b_analysis.json").read_text())
    check(analyze_e4b.completeness(runs), saved["completeness"], "E4b/completeness")
    replication = analyze_e4b.analyse(runs, source)
    check(replication["contrasts"], saved["contrasts"], "E4b")
    (OUT / "replication.json").write_text(json.dumps(replication, indent=2) + "\n")
    print("E4b: verified replication and pooled estimates from 180 additional runs.")
    supplement = OUT / "supplement_summary.json"
    subprocess.run([sys.executable, REPORT / "build_supplement_summary.py", "--root", RESULTS,
                    "--out", supplement], check=True)
    check(json.loads(supplement.read_text()), json.loads((STATS / supplement.name).read_text()), "supplements")
    print("Supplementary results match.")
    subprocess.run([sys.executable, REPORT / "generate_paper_figures.py", "--stats-dir", STATS,
                    "--supplement-json", supplement, "--out-dir", OUT / "figures"], check=True)
    print("Reproduction checks passed. See build/ for the tables and figures.")


if __name__ == "__main__":
    main()
