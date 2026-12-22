"""Re-analysis of ASI (OSDI'26) Fig. 13 'insufficient CPU' under pre-registered variants.

V0 mirrors cluster-trace-gpu-v2026/scripts/build_aggregates.py lines 343-393 and 604-633.
See PREREGISTRATION.md for the variants and decision rules.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

JOB_CONFIGS = [
    (1, 8, "gpu1_cpu8"), (1, 12, "gpu1_cpu12"), (4, 32, "gpu4_cpu32"), (4, 48, "gpu4_cpu48"),
    (4, 64, "gpu4_cpu64"), (8, 64, "gpu8_cpu64"), (8, 96, "gpu8_cpu96"), (8, 128, "gpu8_cpu128"),
]
VARIANTS = ["V0", "V1", "V2", "V3", "V4", "V5", "VC", "VCp"]
ACTIVE_STATES = {"Running", "Standby"}


POD_COLS = ["server_id", "state_public", "priority_class", "gpu_request", "cpu_request_cores",
            "used_gpu_hours", "avg_cpu_request_util"]
SERVER_COLS = ["server_id", "gpu_count", "cpu_capacity_cores"]


def load(path: Path, columns=None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def to_num(df, cols, fill=True):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if fill:
            df[c] = df[c].fillna(0.0)


def per_server(pod: pd.DataFrame) -> pd.DataFrame:
    to_num(pod, ["gpu_request", "cpu_request_cores", "used_gpu_hours"])
    to_num(pod, ["avg_cpu_request_util"], fill=False)
    gpu = pod["gpu_request"] > 0
    hp = pod["priority_class"].eq("HP")
    lp = pod["priority_class"].eq("LP")
    standby = pod["state_public"].eq("Standby")  # NaN -> False, as in the paper code
    active_state = pod["state_public"].isin(ACTIVE_STATES)
    used = pod["used_gpu_hours"]
    cpu = pod["cpu_request_cores"]
    presence = np.where(gpu, np.minimum(used / pod["gpu_request"].where(gpu, 1.0), 1.0), 1.0)
    util = pod["avg_cpu_request_util"].fillna(1.0)  # conservative: missing -> fully used
    cols = {
        "hp_active": np.where(gpu & hp & ~standby, used, 0.0),
        "hp_standby": np.where(gpu & hp & standby, used, 0.0),
        "lp_alloc": np.where(gpu & lp, used, 0.0),
        "hp_lp_active": np.where(gpu & (hp | lp) & ~standby, used, 0.0),
        "cpu_V0": np.where(hp, cpu, 0.0),
        "cpu_V1": np.where(hp & gpu, cpu, 0.0),
        "cpu_V2": np.where(hp & active_state, cpu, 0.0),
        "cpu_V3": np.where(hp, cpu * presence, 0.0),
        "cpu_V5": np.where(hp | lp, cpu, 0.0),
        "cpu_VC": np.where(hp & gpu & active_state, cpu * presence, 0.0),
        "cpu_VCp": np.where(hp & gpu, cpu * presence, 0.0),  # post-hoc: V1+V3 (+V4 split below)
        "cpu_phys": cpu * util,
        "cpu_cpuonly_hp": np.where(hp & ~gpu, cpu, 0.0),
    }
    df = pd.DataFrame(cols)
    df["server_id"] = pod["server_id"].values
    return df.groupby("server_id").sum()


def classify(ig, ic, gpu_req, cpu_req, split_both):
    """Vectorised version of build_aggregates.py lines 610-628; returns 4 sums."""
    fl = np.floor(ig)
    fp = ig - fl
    cpu_ok = ic >= cpu_req
    fractional = np.where(cpu_ok & (ig >= gpu_req) & (fp > 0) & (fl >= gpu_req), fp, 0.0)
    whole = np.where(cpu_ok & (fl > 0) & (fl < gpu_req), fl, 0.0)
    a = (~cpu_ok) & (ig >= gpu_req)
    b = (~cpu_ok) & (ig > 0) & (ig < gpu_req)
    cpu_short = np.where(a, float(gpu_req), 0.0) + (0.0 if split_both else np.where(b, ig, 0.0))
    both = np.where(b, ig, 0.0) if split_both else np.zeros_like(ig)
    return np.array([fractional.sum(), whole.sum(), cpu_short.sum(), both.sum()])


def run_window(data: Path, days: range) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows = []
    comp = defaultdict(float)
    phys_rows = []
    for day in days:
        for hour in range(0, 24, 2):
            pf = data / "pod" / f"day={day}" / f"hour={hour:02d}.parquet"
            sf = data / "server" / f"day={day}" / f"hour={hour:02d}.parquet"
            if not (pf.exists() and sf.exists()):
                raise FileNotFoundError(f"missing partition day={day} hour={hour}")
            pod = load(pf, POD_COLS)
            srv = load(sf, SERVER_COLS)
            to_num(srv, ["gpu_count", "cpu_capacity_cores"])
            # composition of CPU-only pods on GPU servers
            p = pod.copy()
            to_num(p, ["gpu_request", "cpu_request_cores"])
            cpu_only = p[p["gpu_request"] <= 0]
            for pc, g in cpu_only.groupby(p["priority_class"].fillna("NA")):
                comp[f"cpuonly_rows_{pc}"] += len(g)
                comp[f"cpuonly_cores_{pc}"] += float(g["cpu_request_cores"].sum())
            comp["hp_cores_total"] += float(p.loc[p["priority_class"].eq("HP"), "cpu_request_cores"].sum())
            comp["hp_cores_cpuonly"] += float(p.loc[p["priority_class"].eq("HP") & (p["gpu_request"] <= 0), "cpu_request_cores"].sum())
            for st, g in p[p["priority_class"].eq("HP")].groupby(p["state_public"].fillna("NA")):
                comp[f"hp_cores_state_{st}"] += float(g["cpu_request_cores"].sum())

            agg = per_server(pod)
            s = srv[srv["gpu_count"] > 0].set_index("server_id")
            s = s[s["gpu_count"] != 16]
            a = agg.reindex(s.index).fillna(0.0)
            gc = s["gpu_count"].to_numpy(float)
            cap = s["cpu_capacity_cores"].to_numpy(float)
            residual = np.maximum(a["hp_standby"] - a["lp_alloc"], 0.0).to_numpy()
            idle_g = {
                "hp": np.maximum(gc - (a["hp_active"].to_numpy() + residual), 0.0),
                "hplp": np.maximum(gc - (np.minimum(a["hp_lp_active"].to_numpy(), gc) + residual), 0.0),
            }
            phys_util = a["cpu_phys"].to_numpy() / np.where(cap > 0, cap, np.nan)
            for v in VARIANTS:
                cpu_col = {"V4": "cpu_V0"}.get(v, f"cpu_{v}")
                idle_c = np.maximum(cap - a[cpu_col].to_numpy(), 0.0)
                ig = idle_g["hplp"] if v == "V5" else idle_g["hp"]
                split = v in ("V4", "VC", "VCp")
                for gr, cr, name in JOB_CONFIGS:
                    tot = classify(ig, idle_c, gr, cr, split)
                    rows.append({"day": day, "hour": hour, "variant": v, "config": name,
                                 "fractional": tot[0], "whole": tot[1], "cpu": tot[2], "both": tot[3],
                                 "idle": float(ig.sum())})
                    if v == "V0":
                        mask = (idle_c < cr) & (ig > 0)
                        phys_rows.append({"day": day, "hour": hour, "config": name,
                                          "n_cpu_short": int(mask.sum()),
                                          "n_cpu_short_phys_lt50": int((mask & (phys_util < 0.5)).sum()),
                                          "n_cpu_short_phys_lt30": int((mask & (phys_util < 0.3)).sum()),
                                          "gpu_short_weighted": float(np.where(mask, np.minimum(ig, gr), 0).sum()),
                                          "gpu_short_weighted_lt50": float(np.where(mask & (phys_util < 0.5), np.minimum(ig, gr), 0).sum())})
            print(f"day={day} hour={hour:02d} servers={len(gc)} pods={len(pod)}", flush=True)
    return pd.DataFrame(rows), dict(comp), pd.DataFrame(phys_rows)


def summarize(df: pd.DataFrame, days: list[int], rng=None) -> pd.DataFrame:
    d = df if rng is None else pd.concat([df[df["day"] == x].assign(day=i) for i, x in enumerate(days)])
    g = d.groupby(["variant", "config"])[["fractional", "whole", "cpu", "both", "idle"]].sum()
    out = g.copy()
    for c in ["fractional", "whole", "cpu", "both"]:
        out[c + "_pct"] = 100 * g[c] / g["idle"]
    return out


def bootstrap(df, phys, days, B=2000, seed=2026):
    rs = np.random.default_rng(seed)
    base = df.groupby(["day", "variant", "config"])[["cpu", "both", "idle"]].sum()
    ph = phys.groupby(["day", "config"])[["n_cpu_short", "n_cpu_short_phys_lt50", "gpu_short_weighted", "gpu_short_weighted_lt50"]].sum()
    stats = defaultdict(list)
    for _ in range(B):
        pick = rs.choice(days, size=len(days), replace=True)
        b = pd.concat([base.xs(x, level="day") for x in pick]).groupby(level=[0, 1]).sum()
        p = pd.concat([ph.xs(x, level="day") for x in pick]).groupby(level=0).sum()
        for _, _, name in JOB_CONFIGS:
            v0 = b.loc[("V0", name), "cpu"]
            for v in VARIANTS:
                stats[(v, name, "cpu_pct")].append(100 * b.loc[(v, name), "cpu"] / b.loc[(v, name), "idle"])
                if v != "V0":
                    stats[(v, name, "drop_vs_V0")].append(1 - b.loc[(v, name), "cpu"] / v0 if v0 > 0 else np.nan)
            stats[("V0", name, "phys_lt50_share")].append(p.loc[name, "n_cpu_short_phys_lt50"] / max(p.loc[name, "n_cpu_short"], 1))
    return {"|".join(k): [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in stats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--days", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lo, hi = map(int, args.days.split("-"))
    days = list(range(lo, hi + 1))
    df, comp, phys = run_window(Path(args.data), range(lo, hi + 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "hourly.csv", index=False)
    phys.to_csv(out / "phys.csv", index=False)
    summ = summarize(df, days)
    summ.to_csv(out / "summary.csv")
    v0cpu = summ.xs("V0", level="variant")["cpu"]
    drops = {f"{v}|{c}": float(1 - summ.loc[(v, c), "cpu"] / v0cpu[c]) if v0cpu[c] > 0 else None
             for v in VARIANTS if v != "V0" for _, _, c in JOB_CONFIGS}
    ph = phys.groupby("config").sum(numeric_only=True)
    phys_share = {c: {"node_hours": float(ph.loc[c, "n_cpu_short"]),
                      "share_phys_lt50": float(ph.loc[c, "n_cpu_short_phys_lt50"] / max(ph.loc[c, "n_cpu_short"], 1)),
                      "share_phys_lt30": float(ph.loc[c, "n_cpu_short_phys_lt30"] / max(ph.loc[c, "n_cpu_short"], 1)),
                      "gpu_weighted_share_lt50": float(ph.loc[c, "gpu_short_weighted_lt50"] / max(ph.loc[c, "gpu_short_weighted"], 1e-9))}
                  for _, _, c in JOB_CONFIGS}
    ci = bootstrap(df, phys, days)
    json.dump({"days": [lo, hi], "drops_vs_V0": drops, "phys": phys_share, "composition": comp, "bootstrap_ci95": ci},
              open(out / "results.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(summ[["cpu_pct", "both_pct", "whole_pct", "fractional_pct", "idle"]].round(2).to_string())
    print(json.dumps({"drops": {k: v for k, v in drops.items() if "cpu8" in k or "cpu128" in k}, "phys": phys_share}, indent=1))


if __name__ == "__main__":
    main()
