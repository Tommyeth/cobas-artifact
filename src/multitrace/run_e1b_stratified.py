"""E1bs: stratified re-test of the ASI26 E1b association (CPU-only shortage vs scheduling delay).

Post-freeze exploratory supplement, pre-registered in `PREREG_E1BS.md`. It asks whether the
negative unadjusted Spearman correlation reported by E1b (rho = -0.0689 over 22,941 TEST
cluster-hours) survives adjustment for the cluster's own load state.

Inputs (all already persisted by earlier stages; no raw pod pass is needed):
  raw/server_hourly/day=*/hour=*/part-000.parquet   host capacity, cluster_id
  derived/server_hour_v2/day=NNN.parquet            V3p CPU accounting (Stage 4 rawpass)
  derived/server_hour/day=NNN.parquet               per-priority host-hour sums (ingest)
  derived/delay_cluster_hour/day=NNN.parquet        new-GPU-pod delay quantiles (Stage 4 rawpass)

The statistics are pure functions over DataFrames / arrays and are unit-tested on synthetic data
(`tests/test_e1b_stratified.py`). Real-data execution is refused on macOS [CV-GEN-01].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")

# --- Pre-registered constants (PREREG_E1BS.md) --------------------------------------------
GATE_N = 22941
GATE_RHO = -0.0689
GATE_RHO_TOL = 5.1e-5          # published value is rounded to 4 decimals
GATE_RHO_APPROX = -0.0676      # E10e placebo exposure; reported, not blocking
HALF_THRESHOLD = 0.0345        # |rho| must at least halve to count as "attenuated"
MIN_VALID_DELAYS = 5
MIN_STRATUM_N = 10
MIN_TRAIN_ROWS_FOR_CUTS = 30
Q_IDLE, Q_ARR, Q_LP, Q_MISS = 5, 3, 3, 3
N_PERM = 1000
N_BOOT = 2000
BLOCK_DAYS = 7
PROBE_G, PROBE_C = 4.0, 48.0
PI_APPROX = 0.52
DEFAULT_SEED = 20261127

# --- Column names of the persisted cluster-hour table --------------------------------------
X_MAIN = "x_v3p"
X_V1 = "x_v1"
X_OHP = "x_ohp"
X_APPROX = "x_approx"
X_LAG = "x_v3p_lag1"
X_POS = "gpu_short_server_share"
Y_MAIN = "sched_delay_p95_s"
Y_NEG = "ready_delay_p95_s"
IDLE = "gpu_idle_rate"
ARR = "n_new_gpu_pods"
LP = "lp_occ_rate"
MISS = "delay_missing_rate"

ASI_BUFFER_DAYS = {108, 116, 149, 157}
ASI_REPL_DAYS = set(range(109, 116)) | set(range(150, 157))


def asi_day_split(day: int) -> str:
    """Verbatim copy of `run_asi_xmaas.asi_day_split` (kept local so this module imports light)."""
    if day in ASI_BUFFER_DAYS:
        return "buffer"
    if day in ASI_REPL_DAYS:
        return "replication"
    blk = day // 7
    return "train" if (blk % 2 == 0) else "test"


def apply_determinism() -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


# ============================================================================================
# 1. Cluster-hour table (DuckDB over persisted host-hour tables)
# ============================================================================================
_DAY_RE = re.compile(r"day=(\d+)")


def _files_by_day(paths: Iterable[Path]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for p in paths:
        m = _DAY_RE.search(str(p))
        if m:
            out.setdefault(int(m.group(1)), []).append(str(p))
    return {d: sorted(v) for d, v in sorted(out.items())}


def _day_sql(srv_files: list[str], v2_files: list[str], v1_files: list[str], day: int) -> str:
    """One day's host-hour join aggregated to (hour, cluster).

    `in_v2 = 1` reproduces the inner join of the original E1b (`run_asi_xmaas.py:1301-1305`):
    hosts without any pod row in that hour are outside the "active" universe. The all-host
    universe (left join, pod-less hosts kept) reproduces the E10e placebo exposure
    (`run_colab_fgd_and_defense.py:603-626`).
    """
    pg, pc = PROBE_G, PROBE_C
    v2_src = f"read_parquet({v2_files}, union_by_name=true)" if v2_files else None
    v1_src = f"read_parquet({v1_files}, union_by_name=true)" if v1_files else None
    v2_join = (
        f"""LEFT JOIN {v2_src} v
              ON CAST(s.server_id AS VARCHAR) = CAST(v.server_id AS VARCHAR)
             AND CAST(v.day AS INTEGER) = {day}
             AND CAST(regexp_extract(s.filename, 'hour=(\\d+)', 1) AS INTEGER) = CAST(v.hour AS INTEGER)"""
        if v2_src
        else "LEFT JOIN (SELECT NULL::VARCHAR AS server_id, NULL::DOUBLE AS used_gpu_active, NULL::DOUBLE AS standby_gpu, "
        "NULL::DOUBLE AS cpu_v0, NULL::DOUBLE AS cpu_v3p_central) v ON FALSE"
    )
    v1_cols = [
        f"{p}_{c}"
        for p in ("HP", "LP", "Other")
        for c in ("used_gpu_hours", "standby_gpu_hours", "cpu_req_gpu_pods", "cpu_req_cpuonly")
    ]
    v1_join = (
        f"""LEFT JOIN {v1_src} d
              ON CAST(s.server_id AS VARCHAR) = CAST(d.server_id AS VARCHAR)
             AND CAST(d.day AS INTEGER) = {day}
             AND CAST(regexp_extract(s.filename, 'hour=(\\d+)', 1) AS INTEGER) = CAST(d.hour AS INTEGER)"""
        if v1_src
        else "LEFT JOIN (SELECT NULL::VARCHAR AS server_id, "
        + ", ".join(f"NULL::DOUBLE AS {c}" for c in v1_cols)
        + ") d ON FALSE"
    )
    return f"""
    WITH h AS (
        SELECT
            CAST(regexp_extract(s.filename, 'hour=(\\d+)', 1) AS INTEGER) AS hour,
            CAST(s.cluster_id AS VARCHAR) AS cluster_id,
            CAST(s.gpu_count AS DOUBLE) AS cap_gpu,
            CAST(s.cpu_capacity_cores AS DOUBLE) AS cap_cpu,
            CASE WHEN v.server_id IS NULL THEN 0 ELSE 1 END AS in_v2,
            CASE WHEN d.server_id IS NULL THEN 0 ELSE 1 END AS in_v1,
            COALESCE(CAST(v.used_gpu_active + v.standby_gpu AS DOUBLE), 0.0) AS used_gpu_v2,
            COALESCE(CAST(v.cpu_v0 AS DOUBLE), 0.0) AS cpu_v0_v2,
            COALESCE(CAST(v.cpu_v3p_central AS DOUBLE), 0.0) AS cpu_v3p_central,
            COALESCE(d.HP_used_gpu_hours + d.LP_used_gpu_hours + d.Other_used_gpu_hours
                   + d.HP_standby_gpu_hours + d.LP_standby_gpu_hours + d.Other_standby_gpu_hours, 0.0) AS used_gpu_v1,
            COALESCE(d.LP_used_gpu_hours + d.LP_standby_gpu_hours, 0.0) AS lp_used_gpu,
            COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods, 0.0) AS cpu_v1,
            COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly, 0.0) AS cpu_ohp,
            COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods
                   + {PI_APPROX} * (d.HP_cpu_req_cpuonly + d.LP_cpu_req_cpuonly + d.Other_cpu_req_cpuonly), 0.0) AS cpu_v3p_approx
        FROM read_parquet({srv_files}, union_by_name=true, hive_partitioning=false, filename=true) s
        {v2_join}
        {v1_join}
    ),
    g AS (
        SELECT *,
               GREATEST(0.0, cap_gpu - used_gpu_v2) AS idle_v2,
               GREATEST(0.0, cap_gpu - used_gpu_v1) AS idle_v1
        FROM h
    )
    SELECT
        {day} AS day, hour, cluster_id,
        COUNT(*) AS n_servers_all,
        SUM(in_v2) AS n_servers_active,
        SUM(in_v1) AS n_servers_in_v1,
        SUM(COALESCE(cap_gpu, 0.0)) AS cap_gpu_all,
        SUM(CASE WHEN in_v2 = 1 THEN idle_v2 ELSE 0.0 END) AS idle_gpu_active,
        SUM(CASE WHEN in_v2 = 1 AND FLOOR(idle_v2) >= {pg} AND (cap_cpu - cpu_v3p_central) < {pc} THEN idle_v2 ELSE 0.0 END) AS cshort_v3p,
        SUM(CASE WHEN in_v2 = 1 AND FLOOR(idle_v2) >= {pg} AND (cap_cpu - cpu_v0_v2) < {pc} THEN idle_v2 ELSE 0.0 END) AS cshort_v0,
        SUM(CASE WHEN in_v2 = 1 AND FLOOR(idle_v2) >= {pg} AND (cap_cpu - cpu_v1) < {pc} THEN idle_v2 ELSE 0.0 END) AS cshort_v1,
        SUM(CASE WHEN in_v2 = 1 AND FLOOR(idle_v2) >= {pg} AND (cap_cpu - cpu_ohp) < {pc} THEN idle_v2 ELSE 0.0 END) AS cshort_ohp,
        SUM(CASE WHEN in_v2 = 1 AND FLOOR(idle_v2) < {pg} THEN 1.0 ELSE 0.0 END) AS n_gpu_short_active,
        SUM(idle_v1) AS idle_gpu_all,
        SUM(CASE WHEN FLOOR(idle_v1) >= {pg} AND (cap_cpu - cpu_v3p_approx) < {pc} THEN idle_v1 ELSE 0.0 END) AS cshort_approx,
        SUM(lp_used_gpu) AS lp_used_gpu
    FROM g
    GROUP BY hour, cluster_id
    """


def finalize_cluster_hour_table(agg: pd.DataFrame, delay: pd.DataFrame) -> pd.DataFrame:
    """Derive exposures, stratifier inputs, split labels and the one-hour lag. Pure."""
    t = agg.copy()
    for c in ("day", "hour"):
        t[c] = t[c].astype(int)
    t["cluster_id"] = t["cluster_id"].astype(str)
    idle_act = np.maximum(t["idle_gpu_active"].to_numpy(float), 1.0)
    t[X_MAIN] = t["cshort_v3p"] / idle_act
    t["x_v0"] = t["cshort_v0"] / idle_act
    t[X_V1] = t["cshort_v1"] / idle_act
    t[X_OHP] = t["cshort_ohp"] / idle_act
    t[X_APPROX] = t["cshort_approx"] / np.maximum(t["idle_gpu_all"].to_numpy(float), 1.0)
    n_act = t["n_servers_active"].to_numpy(float)
    t[X_POS] = np.where(n_act > 0, t["n_gpu_short_active"] / np.maximum(n_act, 1.0), np.nan)
    cap = np.maximum(t["cap_gpu_all"].to_numpy(float), 1.0)
    t[IDLE] = t["idle_gpu_all"] / cap
    t[LP] = t["lp_used_gpu"] / cap
    t["hour_of_day"] = t["hour"]
    t["split"] = t["day"].map(asi_day_split)
    t["block7"] = t["day"] // BLOCK_DAYS

    # Exposure in the previous hour of the same cluster (hour 0 looks back to hour 23 of day-1).
    t["_t"] = t["day"] * 24 + t["hour"]
    prev = t.loc[t["n_servers_active"] > 0, ["cluster_id", "_t", X_MAIN]].copy()
    prev["_t"] = prev["_t"] + 1
    prev = prev.rename(columns={X_MAIN: X_LAG})
    t = t.merge(prev, on=["cluster_id", "_t"], how="left").drop(columns=["_t"])

    d = delay.copy()
    for c in ("day", "hour"):
        d[c] = d[c].astype(int)
    d["cluster_id"] = d["cluster_id"].astype(str)
    if d.duplicated(["day", "hour", "cluster_id"]).any():
        raise ValueError("delay_cluster_hour has duplicate (day, hour, cluster_id) keys")
    t = t.merge(d, on=["day", "hour", "cluster_id"], how="left")
    nn = t[ARR].to_numpy(float)
    nv = t["n_valid_sched_delay"].to_numpy(float)
    t[MISS] = np.where(nn > 0, 1.0 - nv / np.maximum(nn, 1.0), np.nan)
    return t.sort_values(["day", "hour", "cluster_id"], kind="stable").reset_index(drop=True)


def build_cluster_hour_table(
    raw_server_root: Path,
    v2_dir: Path,
    v1_dir: Path,
    delay_dir: Path,
    out_path: Path | None = None,
    *,
    enforce_gate: bool = True,
    duckdb_tmp: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild the (day, hour, cluster) table behind E1b from four persisted tables and save it."""
    import duckdb

    srv = _files_by_day(Path(raw_server_root).glob("day=*/hour=*/part-000.parquet"))
    v2 = _files_by_day(Path(v2_dir).glob("day=*.parquet"))
    v1 = _files_by_day(Path(v1_dir).glob("day=*.parquet"))
    dl = sorted(str(p) for p in Path(delay_dir).glob("day=*.parquet"))
    if not srv:
        raise FileNotFoundError(f"no raw server_hourly parquet under {raw_server_root}")
    if not v2 or not v1 or not dl:
        raise FileNotFoundError(
            f"missing derived inputs: server_hour_v2={len(v2)} days, server_hour={len(v1)} days, delay files={len(dl)}"
        )

    con = duckdb.connect()
    con.execute("SET threads=2; SET preserve_insertion_order=true; SET memory_limit='4GB';")
    if duckdb_tmp:
        Path(duckdb_tmp).mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{duckdb_tmp}';")
    parts = []
    for day, files in srv.items():
        parts.append(con.execute(_day_sql(files, v2.get(day, []), v1.get(day, []), day)).df())
    agg = pd.concat(parts, ignore_index=True)
    delay = con.execute(f"SELECT * FROM read_parquet({dl}, union_by_name=true)").df()
    con.close()

    table = finalize_cluster_hour_table(agg, delay)
    inventory = {
        "n_days_raw_server": len(srv),
        "n_days_server_hour_v2": len(v2),
        "n_days_server_hour_v1": len(v1),
        "n_delay_files": len(dl),
        "days_raw_without_v2": sorted(set(srv) - set(v2)),
        "days_raw_without_v1": sorted(set(srv) - set(v1)),
        "n_cluster_hours": int(len(table)),
        "n_clusters": int(table["cluster_id"].nunique()),
    }
    gate = check_reproduction_gate(table)
    inventory["reproduction_gate"] = gate
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_path, index=False, compression="zstd")
    if enforce_gate and not gate["pass"]:
        raise RuntimeError(f"E1b reproduction gate FAILED, stopping before any new statistic: {json.dumps(gate)}")
    return table, inventory


def analysis_sample(table: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """E1b's inclusion rule: split days, >=5 valid schedule delays, at least one active host."""
    m = (
        (table["split"] == split)
        & (table["n_valid_sched_delay"] >= MIN_VALID_DELAYS)
        & (table["n_servers_active"] > 0)
        & table[Y_MAIN].notna()
        & table[X_MAIN].notna()
    )
    return table.loc[m].reset_index(drop=True)


def check_reproduction_gate(
    table: pd.DataFrame, expected_n: int = GATE_N, expected_rho: float = GATE_RHO, tol: float = GATE_RHO_TOL
) -> dict[str, Any]:
    s = analysis_sample(table, "test")
    rho = float(stats.spearmanr(s[X_MAIN], s[Y_MAIN])[0]) if len(s) >= 3 else float("nan")
    rho_approx = float("nan")
    sa = table[(table["split"] == "test") & (table["n_valid_sched_delay"] >= MIN_VALID_DELAYS) & table[Y_MAIN].notna()]
    if len(sa) >= 3:
        rho_approx = float(stats.spearmanr(sa[X_APPROX], sa[Y_MAIN])[0])
    ok = (len(s) == expected_n) and np.isfinite(rho) and abs(rho - expected_rho) <= tol
    return {
        "pass": bool(ok),
        "n": int(len(s)),
        "expected_n": int(expected_n),
        "rho": rho,
        "expected_rho": float(expected_rho),
        "tol": float(tol),
        "approx_exposure_n": int(len(sa)),
        "approx_exposure_rho": rho_approx,
        "approx_exposure_expected_rho": GATE_RHO_APPROX,
        "approx_exposure_matches": bool(np.isfinite(rho_approx) and abs(rho_approx - GATE_RHO_APPROX) <= GATE_RHO_TOL),
    }


# ============================================================================================
# 2. Strata: TRAIN-only, within-cluster cut points; deterministic sparse-cell merging
# ============================================================================================
def compute_cutpoints(
    train: pd.DataFrame,
    value_col: str,
    q: int,
    cluster_col: str = "cluster_id",
    min_train_rows: int = MIN_TRAIN_ROWS_FOR_CUTS,
) -> dict[str, Any]:
    """Quantile cut points per cluster from TRAIN rows only; small clusters fall back to pooled."""
    probs = np.arange(1, q) / q
    vals = train[[cluster_col, value_col]].dropna()
    if len(vals) == 0:
        raise ValueError(f"no TRAIN rows to compute cut points for {value_col}")
    pooled = np.quantile(vals[value_col].to_numpy(float), probs)
    by_cluster: dict[str, np.ndarray] = {}
    for c, g in vals.groupby(cluster_col, sort=True):
        if len(g) >= min_train_rows:
            by_cluster[str(c)] = np.quantile(g[value_col].to_numpy(float), probs)
    return {"q": q, "pooled": pooled, "by_cluster": by_cluster}


def apply_cutpoints(df: pd.DataFrame, value_col: str, cuts: dict[str, Any], cluster_col: str = "cluster_id") -> np.ndarray:
    """Bin index in 0..q-1; values equal to a cut point go to the upper bin. NaN -> -1."""
    out = np.full(len(df), -1, dtype=int)
    v = df[value_col].to_numpy(float)
    cl = df[cluster_col].astype(str).to_numpy()
    for c in pd.unique(cl):
        m = cl == c
        cp = cuts["by_cluster"].get(c, cuts["pooled"])
        out[m] = np.searchsorted(cp, v[m], side="right")
    out[~np.isfinite(v)] = -1
    return out


def _merge_adjacent(counts: list[int], min_n: int) -> list[list[int]]:
    """Merge ordered cells until every group has >= min_n rows (or one group is left).

    Deterministic: repeatedly take the lowest-index group below `min_n` and merge it into its
    smaller neighbour (ties -> the lower-index neighbour). Returns groups of original positions.
    """
    groups = [[i] for i in range(len(counts))]
    sizes = list(counts)
    while len(groups) > 1:
        small = next((i for i, s in enumerate(sizes) if s < min_n), None)
        if small is None:
            break
        if small == 0:
            nb = 1
        elif small == len(groups) - 1:
            nb = small - 1
        else:
            nb = small - 1 if sizes[small - 1] <= sizes[small + 1] else small + 1
        lo, hi = min(small, nb), max(small, nb)
        groups[lo] = groups[lo] + groups[hi]
        sizes[lo] = sizes[lo] + sizes[hi]
        del groups[hi], sizes[hi]
    return groups


def merge_sparse_strata(
    df: pd.DataFrame,
    cluster_col: str,
    bin_cols: tuple[str, ...],
    n_bins: tuple[int, ...],
    min_n: int = MIN_STRATUM_N,
) -> pd.Series:
    """Stratum label per row; cells below `min_n` are merged with adjacent quantile bins.

    Bins are merged dimension by dimension in the order given (first `bin_cols[0]` within the
    cluster, then `bin_cols[1]` within each merged group of the first, ...), so every final
    stratum has >= min_n rows whenever its cluster has. Clusters with fewer than `min_n` rows in
    total are never merged across clusters: their rows get a missing label and are dropped.
    """
    labels = pd.Series([None] * len(df), index=df.index, dtype=object)

    def _recurse(idx: np.ndarray, level: int, prefix: str) -> None:
        if level == len(bin_cols):
            labels.loc[idx] = prefix
            return
        b = df.loc[idx, bin_cols[level]].to_numpy(int)
        counts = [int((b == k).sum()) for k in range(n_bins[level])]
        for grp in _merge_adjacent(counts, min_n):
            sub = idx[np.isin(b, grp)]
            if len(sub) == 0:
                continue
            _recurse(sub, level + 1, f"{prefix}|{bin_cols[level]}={min(grp)}-{max(grp)}")

    for c, g in df.groupby(cluster_col, sort=True):
        g = g[(g[list(bin_cols)] >= 0).all(axis=1)] if bin_cols else g
        if len(g) < min_n:
            continue
        _recurse(g.index.to_numpy(), 0, f"{cluster_col}={c}")
    return labels


def assign_strata(
    table: pd.DataFrame,
    *,
    min_n: int = MIN_STRATUM_N,
    idle_col: str = IDLE,
    arr_col: str = ARR,
    lp_col: str = LP,
    miss_col: str = MISS,
    cluster_col: str = "cluster_id",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the TEST analysis sample with bins and strata, plus the cut points used.

    Cut points come only from TRAIN-day cluster-hours that pass the same inclusion rule as the
    analysis sample (>=5 valid delays), computed inside each cluster. Sparse-cell merging is
    decided on the TEST analysis rows themselves (counts only, never outcomes).
    """
    train = analysis_sample(table, "train")
    test = analysis_sample(table, "test")
    spec = {"idle_bin": (idle_col, Q_IDLE), "arr_bin": (arr_col, Q_ARR), "lp_bin": (lp_col, Q_LP), "miss_bin": (miss_col, Q_MISS)}
    cuts: dict[str, Any] = {}
    for name, (col, q) in spec.items():
        cuts[name] = compute_cutpoints(train, col, q, cluster_col)
        test[name] = apply_cutpoints(test, col, cuts[name], cluster_col)
    test["stratum"] = merge_sparse_strata(test, cluster_col, ("idle_bin", "arr_bin"), (Q_IDLE, Q_ARR), min_n)
    # Positive-control strata leave out the idle quintile: the positive-control exposure (share of
    # GPU-short hosts) is itself a transform of GPU idleness, so conditioning on it would remove
    # the very variation the control needs (PREREG_E1BS.md section 6).
    test["stratum_pc"] = merge_sparse_strata(test, cluster_col, ("arr_bin",), (Q_ARR,), min_n)
    test["stratum_cluster"] = merge_sparse_strata(test, cluster_col, (), (), min_n)
    info = {
        "n_train_rows_for_cuts": int(len(train)),
        "n_test_rows": int(len(test)),
        "clusters_using_pooled_cuts": sorted(set(test[cluster_col].astype(str)) - set(cuts["idle_bin"]["by_cluster"])),
        "n_rows_without_stratum": int(test["stratum"].isna().sum()),
        "n_strata": int(test["stratum"].nunique(dropna=True)),
        "min_stratum_rows": int(test["stratum"].value_counts().min()) if test["stratum"].notna().any() else 0,
        "cutpoints": cuts,
    }
    return test, info


# ============================================================================================
# 3. Estimators (pure; arrays in, numbers out)
# ============================================================================================
_EST_FLOOR = 4  # Fisher-z weight n-3 must be positive; strata are already >= MIN_STRATUM_N by construction


def _codes(labels: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = pd.Series(labels).reset_index(drop=True)
    keep = lab.notna().to_numpy()
    codes = np.full(len(lab), -1, dtype=np.int64)
    codes[keep] = pd.factorize(lab[keep], sort=True)[0]
    return codes, keep


def _segments(codes: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    order = np.argsort(codes, kind="stable")
    cs = codes[order]
    cut = np.flatnonzero(np.diff(cs)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(cs)]])
    return order, [(int(a), int(b)) for a, b in zip(starts, ends) if cs[a] >= 0]


def _norm_rank(v: np.ndarray) -> np.ndarray | None:
    r = stats.rankdata(v)
    r = r - r.mean()
    ss = float(np.sqrt((r * r).sum()))
    return None if ss == 0.0 else r / ss


def _pool(rs: np.ndarray, ns: np.ndarray) -> tuple[float, float, float]:
    if len(rs) == 0:
        return float("nan"), float("nan"), float("nan")
    w = ns - 3.0
    z = np.arctanh(np.clip(rs, -1 + 1e-12, 1 - 1e-12))
    zbar = float((w * z).sum() / w.sum())
    return float(np.tanh(zbar)), zbar, float(1.0 / np.sqrt(w.sum()))


def _strat_rho_arrays(x: np.ndarray, y: np.ndarray, codes: np.ndarray) -> dict[str, Any]:
    order, segs = _segments(codes)
    xs, ys = x[order], y[order]
    rs, ns = [], []
    n_small = n_degen = 0
    for a, b in segs:
        n = b - a
        if n < _EST_FLOOR:
            n_small += 1
            continue
        rx, ry = _norm_rank(xs[a:b]), _norm_rank(ys[a:b])
        if rx is None or ry is None:
            n_degen += 1
            continue
        rs.append(float((rx * ry).sum()))
        ns.append(n)
    rho, zbar, se = _pool(np.asarray(rs), np.asarray(ns, dtype=float))
    return {
        "rho": rho,
        "z": zbar,
        "se_z": se,
        "n_strata_used": len(rs),
        "n_rows_used": int(sum(ns)),
        "n_strata_degenerate": n_degen,
        "n_strata_too_small": n_small,
    }


def _clean(df: pd.DataFrame, x: str, y: str, stratum: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xv, yv = df[x].to_numpy(float), df[y].to_numpy(float)
    codes, keep = _codes(df[stratum])
    ok = keep & np.isfinite(xv) & np.isfinite(yv)
    return xv[ok], yv[ok], codes[ok], np.flatnonzero(ok)


def stratified_spearman(df: pd.DataFrame, x: str, y: str, stratum: str = "stratum") -> dict[str, Any]:
    """Within-stratum Spearman, pooled by Fisher z with weights (n_s - 3).

    Strata where the exposure or the outcome is constant carry no rank information and are
    skipped; their count is returned so the loss is visible.
    """
    xv, yv, codes, _ = _clean(df, x, y, stratum)
    out = _strat_rho_arrays(xv, yv, codes)
    if np.isfinite(out["rho"]):
        out["ci95_fisher"] = [float(np.tanh(out["z"] - 1.96 * out["se_z"])), float(np.tanh(out["z"] + 1.96 * out["se_z"]))]
        out["p_fisher_two_sided"] = float(2 * stats.norm.sf(abs(out["z"]) / out["se_z"]))
    else:
        out["ci95_fisher"] = [float("nan"), float("nan")]
        out["p_fisher_two_sided"] = float("nan")
    out["n_rows_input"] = int(len(df))
    return out


def within_stratum_placebo(
    df: pd.DataFrame, x: str, y: str, stratum: str = "stratum", n_perm: int = N_PERM, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Null distribution of the pooled estimate when exposure is permuted inside each stratum."""
    xv, yv, codes, _ = _clean(df, x, y, stratum)
    order, segs = _segments(codes)
    xs, ys = xv[order], yv[order]
    prep = []
    for a, b in segs:
        if b - a < _EST_FLOOR:
            continue
        rx, ry = _norm_rank(xs[a:b]), _norm_rank(ys[a:b])
        if rx is None or ry is None:
            continue
        prep.append((rx, ry, float(b - a)))
    if not prep:
        return {"observed_rho": float("nan"), "null_mean_rho": float("nan"), "null_p95_abs_rho": float("nan"),
                "empirical_two_sided_p": float("nan"), "n_perm": int(n_perm), "seed": int(seed)}
    ns = np.asarray([p[2] for p in prep])
    obs = _pool(np.asarray([float((rx * ry).sum()) for rx, ry, _ in prep]), ns)[0]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b_i in range(n_perm):
        null[b_i] = _pool(np.asarray([float((rng.permutation(rx) * ry).sum()) for rx, ry, _ in prep]), ns)[0]
    return {
        "observed_rho": float(obs),
        "null_mean_rho": float(null.mean()),
        "null_p95_abs_rho": float(np.percentile(np.abs(null), 95)),
        "empirical_two_sided_p": float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1.0)),
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def block_bootstrap_ci(
    df: pd.DataFrame,
    x: str,
    y: str,
    stratum: str = "stratum",
    block_col: str = "block7",
    n_boot: int = N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Percentile CI of the pooled estimate, resampling whole 7-day blocks with replacement."""
    xv, yv, codes, idx = _clean(df, x, y, stratum)
    blocks = df[block_col].to_numpy()[idx]
    uniq = np.unique(blocks)
    rows_by_block = [np.flatnonzero(blocks == b) for b in uniq]
    out = {"ci95": [float("nan"), float("nan")], "n_blocks": int(len(uniq)), "n_boot": int(n_boot), "seed": int(seed),
           "n_boot_finite": 0, "boot_mean_rho": float("nan")}
    if len(uniq) < 2:
        return out
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b_i in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        rows = np.concatenate([rows_by_block[k] for k in pick])
        reps[b_i] = _strat_rho_arrays(xv[rows], yv[rows], codes[rows])["rho"]
    fin = reps[np.isfinite(reps)]
    out["n_boot_finite"] = int(len(fin))
    if len(fin) >= 20:
        out["ci95"] = [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))]
        out["boot_mean_rho"] = float(fin.mean())
    return out


def partial_rank_spearman(df: pd.DataFrame, x: str, y: str, cat_cols: list[str]) -> dict[str, Any]:
    """Correlation of rank residuals after regressing both ranks on dummies of `cat_cols`."""
    d = df[[x, y] + cat_cols].dropna()
    for c in cat_cols:
        d = d[d[c].astype(str) != "-1"]
    n = len(d)
    if n < 10:
        return {"rho": float("nan"), "n": int(n), "k_params": 0, "p_two_sided": float("nan")}
    rx, ry = stats.rankdata(d[x].to_numpy(float)), stats.rankdata(d[y].to_numpy(float))
    dm = pd.get_dummies(d[cat_cols].astype(str), drop_first=True).to_numpy(float)
    design = np.column_stack([np.ones(n), dm])
    k = int(np.linalg.matrix_rank(design))
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    den = float(np.sqrt((ex * ex).sum() * (ey * ey).sum()))
    rho = float((ex * ey).sum() / den) if den > 0 else float("nan")
    dof = n - k - 1
    p = float("nan")
    if np.isfinite(rho) and dof > 0 and abs(rho) < 1:
        p = float(2 * stats.t.sf(abs(rho) * np.sqrt(dof / (1 - rho * rho)), dof))
    return {"rho": rho, "n": int(n), "k_params": k, "p_two_sided": p}


def mechanism_legs(
    df: pd.DataFrame, x: str = X_MAIN, idle: str = IDLE, y: str = Y_MAIN, stratum: str = "stratum_cluster"
) -> dict[str, Any]:
    """Two legs the backfill explanation needs, both within cluster.

    Leg 1: exposure rises with the cluster's GPU idle rate (expected > 0).
    Leg 2: scheduling delay falls with the cluster's GPU idle rate (expected < 0).
    """
    leg1 = stratified_spearman(df, x, idle, stratum)
    leg2 = stratified_spearman(df, idle, y, stratum)
    return {
        "leg1_exposure_vs_idle_rho": leg1["rho"],
        "leg1_ci95_fisher": leg1["ci95_fisher"],
        "leg2_idle_vs_delay_rho": leg2["rho"],
        "leg2_ci95_fisher": leg2["ci95_fisher"],
        "n_clusters_used": leg1["n_strata_used"],
        "both_in_expected_direction": bool(leg1["rho"] > 0 and leg2["rho"] < 0),
    }


def decide(
    *,
    rho_strat: float,
    placebo_p95: float,
    boot_ci: tuple[float, float] | list[float],
    pos_ctrl_rho: float,
    pos_ctrl_placebo_p95: float,
    leg1_rho: float,
    leg2_rho: float,
    half_threshold: float = HALF_THRESHOLD,
) -> dict[str, Any]:
    """Pre-registered verdict B1-B4 (PREREG_E1BS.md section 7). Pure function of the estimates.

    B3 is checked first: without a working positive control the outcome has no demonstrated
    sensitivity inside strata, so neither B1 nor B2 may be claimed.
    """
    vals = [rho_strat, placebo_p95, pos_ctrl_rho, pos_ctrl_placebo_p95, leg1_rho, leg2_rho, boot_ci[0], boot_ci[1]]
    if not all(np.isfinite(v) for v in vals):
        return {"label": "B4", "reasons": ["non-finite estimate; reported as inconclusive"], "checks": {}}
    checks = {
        "pos_ctrl_positive_beyond_band": bool(pos_ctrl_rho > pos_ctrl_placebo_p95),
        "within_placebo_band": bool(abs(rho_strat) <= placebo_p95),
        "at_least_halved": bool(abs(rho_strat) <= half_threshold),
        "leg1_positive": bool(leg1_rho > 0),
        "leg2_negative": bool(leg2_rho < 0),
        "below_negative_band": bool(rho_strat < -placebo_p95),
        "boot_ci_excludes_zero_negative": bool(boot_ci[1] < 0),
    }
    if not checks["pos_ctrl_positive_beyond_band"]:
        return {"label": "B3", "reasons": ["positive control is not positive after stratification"], "checks": checks}
    if checks["within_placebo_band"] and checks["at_least_halved"] and checks["leg1_positive"] and checks["leg2_negative"]:
        return {"label": "B1", "reasons": ["consistent with confounding by the cluster's load state"], "checks": checks}
    if checks["below_negative_band"] and checks["boot_ci_excludes_zero_negative"]:
        return {"label": "B2", "reasons": ["negative association survives load adjustment"], "checks": checks}
    return {"label": "B4", "reasons": ["conditions for B1 and B2 both unmet; reported as undetermined"], "checks": checks}


# ============================================================================================
# 4. Full analysis (pure given a table)
# ============================================================================================
def _one(df: pd.DataFrame, x: str, y: str, stratum: str, n_perm: int, seed: int, n_boot: int = 0) -> dict[str, Any]:
    res = stratified_spearman(df, x, y, stratum)
    res["placebo"] = within_stratum_placebo(df, x, y, stratum, n_perm=n_perm, seed=seed)
    if n_boot > 0:
        res["block_bootstrap"] = block_bootstrap_ci(df, x, y, stratum, n_boot=n_boot, seed=seed + 1)
    return res


def run_analysis(
    table: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    n_perm: int = N_PERM,
    n_boot: int = N_BOOT,
    min_n: int = MIN_STRATUM_N,
) -> dict[str, Any]:
    samp, info = assign_strata(table, min_n=min_n)
    cuts = info.pop("cutpoints")
    info["cutpoints_pooled"] = {k: [float(v) for v in c["pooled"]] for k, c in cuts.items()}

    rho_u, p_u = stats.spearmanr(samp[X_MAIN], samp[Y_MAIN])
    unadjusted = {"rho": float(rho_u), "p_raw": float(p_u), "n": int(len(samp))}

    primary = _one(samp, X_MAIN, Y_MAIN, "stratum", n_perm, seed, n_boot)
    pos = _one(samp, X_POS, Y_MAIN, "stratum_pc", n_perm, seed + 10, n_boot)
    pos_full = _one(samp, X_POS, Y_MAIN, "stratum", n_perm, seed + 20)
    neg = _one(samp, X_MAIN, Y_NEG, "stratum", n_perm, seed + 30)
    legs = mechanism_legs(samp)

    sens: dict[str, Any] = {
        "partial_rank_cluster_hour_idle_arr_lp": partial_rank_spearman(
            samp, X_MAIN, Y_MAIN, ["cluster_id", "hour_of_day", "idle_bin", "arr_bin", "lp_bin"]
        ),
        "partial_rank_plus_missing_rate": partial_rank_spearman(
            samp, X_MAIN, Y_MAIN, ["cluster_id", "hour_of_day", "idle_bin", "arr_bin", "lp_bin", "miss_bin"]
        ),
        "lagged_exposure_1h": _one(samp, X_LAG, Y_MAIN, "stratum", n_perm, seed + 40),
        "hp_view_exposure": _one(samp, X_OHP, Y_MAIN, "stratum", n_perm, seed + 50),
        "v1_gpu_pods_only_exposure": _one(samp, X_V1, Y_MAIN, "stratum", n_perm, seed + 60),
        "approx_exposure_e10e": _one(samp, X_APPROX, Y_MAIN, "stratum", n_perm, seed + 70),
    }
    for k, col in (("lagged_exposure_1h", X_LAG), ("hp_view_exposure", X_OHP), ("v1_gpu_pods_only_exposure", X_V1), ("approx_exposure_e10e", X_APPROX)):
        ok = samp[[col, Y_MAIN]].dropna()
        sens[k]["unadjusted_rho"] = float(stats.spearmanr(ok[col], ok[Y_MAIN])[0]) if len(ok) >= 3 else float("nan")

    verdict = decide(
        rho_strat=primary["rho"],
        placebo_p95=primary["placebo"]["null_p95_abs_rho"],
        boot_ci=primary.get("block_bootstrap", {"ci95": [float("nan"), float("nan")]})["ci95"],
        pos_ctrl_rho=pos["rho"],
        pos_ctrl_placebo_p95=pos["placebo"]["null_p95_abs_rho"],
        leg1_rho=legs["leg1_exposure_vs_idle_rho"],
        leg2_rho=legs["leg2_idle_vs_delay_rho"],
    )
    return {
        "provenance": "observed state; post-freeze exploratory supplement (PREREG_E1BS.md)",
        "strata_info": info,
        "unadjusted": unadjusted,
        "primary_stratified": primary,
        "positive_control_cluster_x_arrivals": pos,
        "positive_control_full_strata_descriptive": pos_full,
        "negative_control_ready_delay": neg,
        "mechanism_legs": legs,
        "sensitivity": sens,
        "decision": verdict,
        "params": {"seed": seed, "n_perm": n_perm, "n_boot": n_boot, "min_stratum_n": min_n,
                   "half_threshold": HALF_THRESHOLD, "probe": "4G_48C", "block_days": BLOCK_DAYS},
    }


# ============================================================================================
# 5. I/O and CLI
# ============================================================================================
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save_experiment_output(results_root: Path, dataset: str, experiment: str, split: str, arm: str,
                           payload: dict[str, Any], metrics: list[dict[str, Any]]) -> Path:
    """Same on-disk layout as the other multitrace runners (results.json, manifest.json, DONE)."""
    key_obj = {"dataset": dataset, "experiment": experiment, "split": split, "arm": arm}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = results_root / dataset / experiment / split / arm / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    man = {"schema_version": 1, "run_id": run_id, "dataset": dataset, "experiment": experiment, "split": split, "arm": arm,
           "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "exit_code": 0, "metrics": _jsonable(metrics)}
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": man["end_utc"]}) + "\n"
    )
    return out_dir


def _rclone_copy(src: str, dst: str, transfers: int = 8) -> None:
    subprocess.run(["rclone", "copy", src, dst, "--transfers", str(transfers), "--checkers", "16",
                    "--drive-chunk-size", "128M", "--retries", "8", "--low-level-retries", "15"], check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E1bs: stratified test of the E1b CPU-shortage vs delay association")
    ap.add_argument("--derived-root", type=Path, required=True,
                    help="directory holding server_hour_v2/, server_hour/ and delay_cluster_hour/ (asi26/derived)")
    ap.add_argument("--raw-root", type=Path, required=True, help="directory holding server_hourly/day=*/hour=*/ (asi26/raw)")
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--source", choices=["local", "rclone"], default="local")
    ap.add_argument("--remote", type=str, default="example-remote:cluster-traces")
    ap.add_argument("--remote-results", type=str, default=None, help="optional rclone target to push the E1bs result directory")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--table", type=Path, default=None, help="reuse an existing e1b_cluster_hour.parquet instead of rebuilding")
    ap.add_argument("--prereg", type=Path, default=Path(__file__).resolve().parents[2] / "PREREG_E1BS.md")
    args = ap.parse_args(argv)

    if platform.system() == "Darwin":
        print("ERROR: compute on macOS is prohibited by repository policy [CV-GEN-01]; run on Colab or host-a.", file=sys.stderr)
        return 2
    apply_determinism()
    t0 = time.monotonic()

    if args.table is not None:
        table = pd.read_parquet(args.table)
        gate = check_reproduction_gate(table)
        inventory: dict[str, Any] = {"reused_table": str(args.table), "reproduction_gate": gate}
        if not gate["pass"]:
            raise RuntimeError(f"E1b reproduction gate FAILED on reused table: {json.dumps(gate)}")
    else:
        if args.source == "rclone":
            for sub in ("server_hour_v2", "server_hour", "delay_cluster_hour"):
                _rclone_copy(f"{args.remote}/asi26/derived/{sub}", str(args.derived_root / sub), transfers=12)
            _rclone_copy(f"{args.remote}/asi26/raw/server_hourly", str(args.raw_root / "server_hourly"), transfers=12)
        table, inventory = build_cluster_hour_table(
            args.raw_root / "server_hourly",
            args.derived_root / "server_hour_v2",
            args.derived_root / "server_hour",
            args.derived_root / "delay_cluster_hour",
            out_path=args.derived_root / "e1b_cluster_hour.parquet",
            duckdb_tmp=str(args.derived_root / "_duckdb_tmp_e1bs"),
        )
        if args.source == "rclone":
            _rclone_copy(str(args.derived_root / "e1b_cluster_hour.parquet"), f"{args.remote}/asi26/derived/e1bs")
    print(f"[E1bs] table ready: {len(table)} cluster-hours; gate={json.dumps(inventory['reproduction_gate'])}", flush=True)

    res = run_analysis(table, seed=args.seed, n_perm=args.n_perm, n_boot=args.n_boot)
    res["inventory"] = inventory
    res["prereg_sha256"] = hashlib.sha256(args.prereg.read_bytes()).hexdigest() if args.prereg.exists() else None
    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    out_dir = save_experiment_output(
        args.results_root, "asi26", "E1bs", "test", "stratified-cpu-short-vs-sched-delay", res,
        [
            {"name": "rho_unadjusted", "value": res["unadjusted"]["rho"], "unit": "1", "provenance": "observed"},
            {"name": "rho_stratified", "value": res["primary_stratified"]["rho"], "unit": "1", "provenance": "observed"},
            {"name": "placebo_p95_abs_rho", "value": res["primary_stratified"]["placebo"]["null_p95_abs_rho"], "unit": "1", "provenance": "observed"},
        ],
    )
    if args.remote_results:
        _rclone_copy(str(out_dir), f"{args.remote_results}/{out_dir.relative_to(args.results_root)}")
    print(f"[E1bs] decision={res['decision']['label']} rho_unadj={res['unadjusted']['rho']:.4f} "
          f"rho_strat={res['primary_stratified']['rho']:.4f} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
