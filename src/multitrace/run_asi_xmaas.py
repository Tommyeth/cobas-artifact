"""Resumable Colab / Remote Runner for xMaaS26 (E0 + E8a-h), Philly (E0 + E7 + NegCtl),
and ASI26 (Ingest Gate + E0-ASI + E1 + E1b + E2 + E6 + Resumable 185-day V3p Rawpass)
(`src/multitrace/run_asi_xmaas.py`).

Executes in staged order from fastest high-value gates/tables to full 351.8 GB rawpass:
  Stage 1: xMaaS26 count gate + G-xm-dur + E8a-E8h (82 Parquet shards + app_metrics.csv) + NegCtl
  Stage 2: Philly LFS gate + E0/E7 GPU fragmentation, blocking & replay + NegCtl
  Stage 3: ASI26 ingest gate + E0-ASI derived check + full 4,440-hour E1 (v1) & E6-ASI ASW/network
  Stage 4: ASI26 resumable per-day rawpass (V3p presence calibration, delay_hour, snapshot_pods,
           workload_span) -> E1 (V3p band), E1b (schedule_delay_sec MH/Spearman + ready_delay_sec
           neg-control), E2 (A1/A2/A3 + CP-SAT), and E6 integer repack + CP-SAT.

Strictly enforces:
  - Determinism (`OMP/MKL/OPENBLAS/NUMBA_NUM_THREADS=1`, `PYTHONHASHSEED=0`, DuckDB `threads=4, preserve_insertion_order=true`)
  - `NA` / `<0` delay sentinels -> NULL (never 0)
  - `UnsupportedCapability` negative-control guards on unsupported dimensions
  - Local disk staging via `rclone copy` into `/content/local/...` (never FUSE) + per-stage atomic push & cleanup.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
import struct
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spec/ref"))
from fastfetch import BASE as ASI_OSS_BASE, CTX as OSS_CTX, _CDReader, http_range  # noqa: E402
from cobas_ref import CobasParams, UnsupportedCapability, check_dataset_capabilities  # noqa: E402

XMAAS_OSS_BASE = "https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-v2026-maas/data/"
PHILLY_GIT_URL = "https://github.com/msr-fiddle/philly-traces.git"
NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")

# ASI26 canonical split: buffer days [108, 116, 149, 157], replication [109..115, 150..156],
# remaining 7-day blocks alternate TRAIN (even block_idx) and TEST (odd block_idx).
ASI_BUFFER_DAYS = {108, 116, 149, 157}
ASI_REPL_DAYS = set(range(109, 116)) | set(range(150, 157))


def asi_day_split(day: int) -> str:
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


import io
import urllib.request


def rclone_copy(src: str, dst: str, transfers: int = 8) -> None:
    subprocess.run(
        [
            "rclone", "copy", src, dst,
            "--transfers", str(transfers),
            "--checkers", "16",
            "--drive-chunk-size", "128M",
            "--retries", "8",
            "--low-level-retries", "15",
        ],
        check=True,
    )


def oss_fetch_whole(url: str, dest: Path, n_conn: int = 8) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60, context=OSS_CTX) as r:
        size = int(r.headers["Content-Length"])
    chunk = max(1 << 22, -(-size // n_conn))
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        with cf.ThreadPoolExecutor(n_conn) as ex:
            for part in ex.map(lambda rg: http_range(url, rg[0], rg[1]), ranges):
                fp.write(part)
    tmp.replace(dest)


def oss_fetch_zip_member(url: str, info: zipfile.ZipInfo, dest: Path, n_conn: int = 6) -> None:
    if dest.exists() and dest.stat().st_size == info.file_size:
        return
    hdr = http_range(url, info.header_offset, info.header_offset + 29)
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    size = info.file_size
    chunk = max(1 << 22, -(-size // n_conn))
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        with cf.ThreadPoolExecutor(n_conn) as ex:
            for part in ex.map(lambda rg: http_range(url, start + rg[0], start + rg[1]), ranges):
                fp.write(part)
    tmp.replace(dest)


_ASI_CD_CACHE: dict[str, tuple[str, list[zipfile.ZipInfo]]] = {}


def oss_list_asi_zip(table: str) -> tuple[str, list[zipfile.ZipInfo]]:
    if table not in _ASI_CD_CACHE:
        url = ASI_OSS_BASE + f"asi_opensource_{table}.zip"
        zf = zipfile.ZipFile(io.BufferedReader(_CDReader(url), buffer_size=1 << 20))
        members = [m for m in zf.infolist() if not m.is_dir() and m.filename.endswith(".parquet")]
        _ASI_CD_CACHE[table] = (url, members)
    return _ASI_CD_CACHE[table]


def save_and_push_result(
    local_results: Path,
    remote_results: str | None,
    dataset: str,
    experiment: str,
    split: str,
    arm: str,
    payload: dict[str, Any],
    metrics: list[dict[str, Any]],
) -> Path:
    key_obj = {"dataset": dataset, "experiment": experiment, "split": split, "arm": arm}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = local_results / dataset / experiment / split / arm / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man = {
        "schema_version": 1,
        "run_id": run_id,
        "dataset": dataset,
        "experiment": experiment,
        "split": split,
        "arm": arm,
        "end_utc": end_utc,
        "exit_code": 0,
        "metrics": metrics,
    }
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    done_bytes = (
        json.dumps(
            {
                "run_id": run_id,
                "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
                "end_utc": end_utc,
            }
        )
        + "\n"
    ).encode("utf-8")
    (out_dir / "DONE").write_bytes(done_bytes)
    if remote_results:
        rclone_copy(str(out_dir), f"{remote_results}/{dataset}/{experiment}/{split}/{arm}/{run_id}", transfers=4)
    return out_dir


# ============================================================================
# Stage 1: xMaaS 2026 (Gate + G-xm-dur + E8a-E8h + NegCtl)
# ============================================================================

def run_xmaas26_stage(remote: str, local_work: Path, local_results: Path, remote_results: str | None, source: str = "rclone") -> dict[str, Any]:
    t0 = time.monotonic()
    print(f"=== [Stage 1] Starting xMaaS26 Gate + E8a-E8h (source={source}) ===", flush=True)

    # Hard negative control: xMaaS26 lacks node inventory & CPU requests
    xm_neg_passed = False
    try:
        check_dataset_capabilities("xmaas26", CobasParams(dims=("gpu", "cpu")))
    except UnsupportedCapability:
        xm_neg_passed = True
    assert xm_neg_passed, "xMaaS26 joint CPU/GPU capability MUST raise UnsupportedCapability!"

    xm_dir = local_work / "xmaas26"
    xm_dir.mkdir(parents=True, exist_ok=True)
    if source == "rclone":
        rclone_copy(f"{remote}/xmaas26/raw", str(xm_dir), transfers=8)
    else:
        oss_fetch_whole(XMAAS_OSS_BASE + "app_metrics.csv.zip", xm_dir / "app_metrics.csv.zip", n_conn=4)
        for zname in ["instance_daily.zip", "instance_week_5min.zip"]:
            zurl = XMAAS_OSS_BASE + zname
            tbl = zname[:-4]
            zf = zipfile.ZipFile(io.BufferedReader(_CDReader(zurl), buffer_size=1 << 20))
            infos = [i for i in zf.infolist() if not i.is_dir() and i.filename.endswith(".parquet")]
            with cf.ThreadPoolExecutor(4) as ex:
                list(ex.map(lambda inf, u=zurl, t=tbl: oss_fetch_zip_member(u, inf, xm_dir / t / inf.filename, 6), infos))

    daily_files = sorted((xm_dir / "instance_daily").rglob("*.parquet"))
    week_files = sorted((xm_dir / "instance_week_5min").rglob("*.parquet"))
    app_zip = xm_dir / "app_metrics.csv.zip"
    app_csv = xm_dir / "app_metrics.csv"
    with zipfile.ZipFile(app_zip) as zf:
        for m in zf.namelist():
            if m.endswith(".csv"):
                with zf.open(m) as src, app_csv.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                break

    con = duckdb.connect()
    con.execute("SET threads=4; SET preserve_insertion_order=true; SET memory_limit='16GB';")

    daily_glob = [str(p) for p in daily_files]
    week_glob = [str(p) for p in week_files]

    # E0 count gate & G-xm-dur (delta_s = 20s)
    gate_df = con.execute(f"""
        SELECT
            COUNT(*) AS daily_rows,
            COUNT(DISTINCT day) AS n_days,
            COUNT(DISTINCT cluster_id) AS n_clusters,
            SUM(gpu_hours) AS total_gpu_hours,
            SUM(samples) AS total_samples,
            QUANTILE_CONT(
                CASE WHEN gpu_hours > 0 AND gpu_count > 0 AND samples > 0
                     THEN ABS(gpu_hours - (gpu_count * samples * 20.0 / 3600.0)) / gpu_hours
                     ELSE NULL END,
                0.99
            ) AS g_xm_dur_rel_err_p99
        FROM read_parquet({daily_glob})
    """).df().iloc[0].to_dict()

    week_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet({week_glob})").fetchone()[0])  # type: ignore[index]
    app_df = pd.read_csv(app_csv, na_values=["\\N", "NULL", ""])
    app_rows = int(len(app_df))

    e0_gate = {
        "n_daily_shards": len(daily_files),
        "n_week_shards": len(week_files),
        "daily_rows": int(gate_df["daily_rows"]),
        "expected_daily_rows": 145083117,
        "week_5min_rows": week_rows,
        "expected_week_5min_rows": 140906827,
        "app_metrics_rows": app_rows,
        "expected_app_metrics_rows": 7401,
        "n_days_present": int(gate_df["n_days"]),
        "n_clusters": int(gate_df["n_clusters"]),
        "total_gpu_hours": float(gate_df["total_gpu_hours"]),
        "g_xm_dur_rel_err_p99": float(gate_df["g_xm_dur_rel_err_p99"]),
        "exact_row_gate_passed": (
            int(gate_df["daily_rows"]) == 145083117
            and week_rows == 140906827
            and app_rows == 7401
        ),
        "neg_control_unsupported_raised": xm_neg_passed,
    }
    save_and_push_result(
        local_results, remote_results, "xmaas26", "E0", "all", "adapter-and-dur-gate", e0_gate,
        [{"name": "daily_rows", "value": float(e0_gate["daily_rows"]), "unit": "rows", "provenance": "observed"}],
    )

    # Shared cluster-day panel for E8a (forecasting), E8b (pooling), E8f (PD ratio), E8g (missingness)
    cluster_day = con.execute(f"""
        SELECT
            day,
            cluster_id,
            workload,
            pd_role,
            gpu_type,
            SUM(gpu_hours) AS gpu_hours,
            SUM(samples) AS samples,
            SUM(zero_samples) AS zero_samples,
            SUM(CASE WHEN cpu_usage IS NOT NULL THEN cpu_usage * (samples * 20.0 / 3600.0) ELSE 0.0 END) AS cpu_core_hours_obs,
            SUM(CASE WHEN mem_usage IS NOT NULL THEN mem_usage * (samples * 20.0 / 3600.0) ELSE 0.0 END) AS mem_gib_hours_obs,
            SUM(CASE WHEN sm_util IS NULL THEN 1 ELSE 0 END) AS null_sm_rows,
            SUM(CASE WHEN cpu_usage IS NULL THEN 1 ELSE 0 END) AS null_cpu_rows,
            COUNT(*) AS n_rows
        FROM read_parquet({daily_glob})
        GROUP BY day, cluster_id, workload, pd_role, gpu_type
        ORDER BY day, cluster_id, workload, pd_role, gpu_type
    """).df()

    # E8a: Rolling-origin cluster-daily GPU-hours forecasting on TEST days (day >= 126, excl 172)
    cd_tot = cluster_day.groupby(["cluster_id", "day"], as_index=False)["gpu_hours"].sum()
    pivot_cd = cd_tot.pivot(index="day", columns="cluster_id", values="gpu_hours").fillna(0.0).sort_index()
    days_idx = pivot_cd.index.to_numpy()
    test_days = [int(d) for d in days_idx if d >= 126 and d != 172]

    sn7_errs, naive_errs, mean4w_errs, lgbm_q50_errs, lgbm_q95_cov = [], [], [], [], []
    try:
        import lightgbm as lgb
        has_lgb = True
    except ImportError:
        has_lgb = False

    # Build lag dataset for deterministic global LightGBM & seasonal baselines
    lag_rows = []
    for cl in pivot_cd.columns:
        s = pivot_cd[cl]
        for pos in range(28, len(days_idx)):
            d_val = int(days_idx[pos])
            if d_val == 172:
                continue
            y_true = float(s.iloc[pos])
            y_lag1 = float(s.iloc[pos - 1])
            y_lag7 = float(s.iloc[pos - 7])
            y_mean4w = float(np.mean([s.iloc[pos - 7], s.iloc[pos - 14], s.iloc[pos - 21], s.iloc[pos - 28]]))
            lag_rows.append({
                "day": d_val, "cluster_id": cl, "y": y_true,
                "lag1": y_lag1, "lag7": y_lag7, "mean4w": y_mean4w,
                "roll7_std": float(np.std(s.iloc[pos - 7:pos])),
            })
    df_lags = pd.DataFrame(lag_rows)
    df_train_f = df_lags[df_lags["day"] < 126]
    df_test_f = df_lags[df_lags["day"] >= 126].copy()

    denom_y = float(df_test_f["y"].sum()) or 1.0
    wql50_naive = float(np.abs(df_test_f["y"] - df_test_f["lag1"]).sum() / denom_y)
    wql50_sn7 = float(np.abs(df_test_f["y"] - df_test_f["lag7"]).sum() / denom_y)
    wql50_mean4w = float(np.abs(df_test_f["y"] - df_test_f["mean4w"]).sum() / denom_y)

    e8a_summary: dict[str, Any] = {
        "n_test_cluster_days": int(len(df_test_f)),
        "wape_naive": round(wql50_naive, 5),
        "wape_sn7": round(wql50_sn7, 5),
        "wape_sn_mean4w": round(wql50_mean4w, 5),
    }
    if has_lgb and len(df_train_f) > 50:
        feats = ["lag1", "lag7", "mean4w", "roll7_std"]
        for alpha, tag in [(0.5, "q50"), (0.95, "q95")]:
            mdl = lgb.LGBMRegressor(
                objective="quantile", alpha=alpha, n_estimators=120, learning_rate=0.05,
                num_leaves=31, deterministic=True, force_row_wise=True, n_jobs=1, random_state=42, verbose=-1
            )
            mdl.fit(df_train_f[feats], df_train_f["y"])
            df_test_f[f"pred_{tag}"] = np.maximum(0.0, mdl.predict(df_test_f[feats]))
        y_arr = df_test_f["y"].to_numpy()
        p50 = df_test_f["pred_q50"].to_numpy()
        p95 = df_test_f["pred_q95"].to_numpy()
        e8a_summary["wape_lgbm_q50"] = round(float(np.abs(y_arr - p50).sum() / denom_y), 5)
        pinball95 = np.where(y_arr >= p95, 0.95 * (y_arr - p95), 0.05 * (p95 - y_arr))
        e8a_summary["wql95_lgbm"] = round(float(2.0 * pinball95.sum() / denom_y), 5)
        e8a_summary["emp_coverage_q95_lgbm"] = round(float(np.mean(y_arr <= p95)), 4)

    # E8b: Cross-cluster & cross-workload pooling envelope upper bound (peak of sum vs sum of peaks)
    sum_cluster_peaks = float(pivot_cd.max(axis=0).sum())
    peak_global_sum = float(pivot_cd.sum(axis=1).max())
    wl_piv = cluster_day.groupby(["day", "workload"], as_index=False)["gpu_hours"].sum().pivot(
        index="day", columns="workload", values="gpu_hours"
    ).fillna(0.0)
    e8b_summary = {
        "sum_of_cluster_daily_peaks_gpu_h": round(sum_cluster_peaks, 2),
        "peak_of_global_daily_sum_gpu_h": round(peak_global_sum, 2),
        "cross_cluster_pooling_peak_reduction_pct": round(100.0 * (1.0 - peak_global_sum / max(sum_cluster_peaks, 1e-9)), 2),
        "cross_workload_pooling_peak_reduction_pct": round(
            100.0 * (1.0 - float(wl_piv.sum(axis=1).max()) / max(float(wl_piv.max(axis=0).sum()), 1e-9)), 2
        ),
    }

    # E8c & E8d & E8e on 5-min week table + daily table
    week_stats = con.execute(f"""
        WITH inst_agg AS (
            SELECT
                instance_id,
                AVG(gpu_count) AS mean_gpu,
                MAX(sm_util) AS max_sm_util,
                QUANTILE_CONT(sm_util, 0.95) AS p95_sm_util,
                QUANTILE_CONT(gpu_mem_util, 0.95) AS p95_mem_util,
                AVG(cpu_usage) AS mean_cpu_usage,
                AVG(mem_usage) AS mean_mem_usage
            FROM read_parquet({week_glob})
            GROUP BY instance_id
        )
        SELECT
            COUNT(*) AS n_distinct_week_instances,
            AVG(p95_sm_util) AS mean_inst_p95_sm_util,
            AVG(p95_mem_util) AS mean_inst_p95_gpu_mem_util,
            SUM(mean_gpu * GREATEST(COALESCE(p95_sm_util, 0.0), COALESCE(p95_mem_util, 0.0)) / 100.0)
                / NULLIF(SUM(mean_gpu), 0) AS rightsizing_joint_p95_util_ratio,
            CORR(mean_gpu, mean_cpu_usage) AS corr_gpu_alloc_vs_cpu_usage_obs,
            CORR(mean_gpu, mean_mem_usage) AS corr_gpu_alloc_vs_mem_usage_obs
        FROM inst_agg
    """).df().iloc[0].to_dict()

    # E8e: Instance lifetime span in days across daily table
    life_stats = con.execute(f"""
        WITH sp AS (
            SELECT instance_id, MIN(day) AS d0, MAX(day) AS d1, COUNT(DISTINCT day) AS active_days, SUM(gpu_hours) AS gh
            FROM read_parquet({daily_glob})
            GROUP BY instance_id
        )
        SELECT
            COUNT(*) AS n_total_instances,
            QUANTILE_CONT(active_days, 0.50) AS active_days_p50,
            QUANTILE_CONT(active_days, 0.90) AS active_days_p90,
            AVG(CASE WHEN d1 = 181 THEN 1.0 ELSE 0.0 END) AS right_censored_day181_share
        FROM sp
    """).df().iloc[0].to_dict()

    # E8f: Prefill / Decode / Fused GPU-hours breakdown
    pd_breakdown = (
        cluster_day.groupby("pd_role", as_index=False)["gpu_hours"].sum().sort_values("gpu_hours", ascending=False)
    )
    tot_gh = float(pd_breakdown["gpu_hours"].sum()) or 1.0
    pd_breakdown["share_pct"] = (100.0 * pd_breakdown["gpu_hours"] / tot_gh).round(3)

    # E8g: Zero-duty & missingness
    zero_duty_share = float(cluster_day["zero_samples"].sum() / max(float(cluster_day["samples"].sum()), 1.0))
    missing_days = sorted(set(range(0, 182)) - set(int(x) for x in cluster_day["day"].unique()))

    # E8h: app_metrics latency vs load Spearman correlations
    app_piv = app_df.pivot_table(index=["app_id", "series_id", "time_s"], columns="metric", values="value")
    e8h_corrs: dict[str, Any] = {}
    for m_x, m_y in [("qps_norm", "ttft"), ("qps_norm", "tpot"), ("kv_cache_util", "ttft"), ("sm_util", "tpot")]:
        if m_x in app_piv.columns and m_y in app_piv.columns:
            sub = app_piv[[m_x, m_y]].dropna()
            if len(sub) >= 10:
                rho, pval = stats.spearmanr(sub[m_x], sub[m_y])
                e8h_corrs[f"{m_x}_vs_{m_y}"] = {"n": int(len(sub)), "spearman_rho": round(float(rho), 4), "p_raw": float(pval)}

    e8_payload = {
        "scientific_role": "descriptive_only_appendix_not_in_confirmatory_family_F",
        "is_headline": False,
        "e8a_forecast": e8a_summary,
        "e8b_pooling_envelope": e8b_summary,
        "e8c_e8d_weekly_5min": {k: (round(float(v), 5) if v is not None else None) for k, v in week_stats.items()},
        "e8d_cpu_core_h_per_gpu_h_obs": round(float(cluster_day["cpu_core_hours_obs"].sum() / tot_gh), 4),
        "e8d_mem_gib_h_per_gpu_h_obs": round(float(cluster_day["mem_gib_hours_obs"].sum() / tot_gh), 4),
        "e8e_lifetimes": {k: round(float(v), 4) for k, v in life_stats.items()},
        "e8f_pd_role_gpu_hours": pd_breakdown.to_dict(orient="records"),
        "e8g_missingness": {
            "missing_days_in_0_181": missing_days,
            "zero_duty_sample_share": round(zero_duty_share, 5),
            "null_sm_row_share": round(float(cluster_day["null_sm_rows"].sum() / cluster_day["n_rows"].sum()), 5),
            "null_cpu_row_share": round(float(cluster_day["null_cpu_rows"].sum() / cluster_day["n_rows"].sum()), 5),
        },
        "e8h_app_metrics_spearman": e8h_corrs,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push_result(
        local_results, remote_results, "xmaas26", "E8", "test", "e8a-to-e8h-descriptive", e8_payload,
        [
            {"name": "wape_sn_mean4w", "value": e8a_summary["wape_sn_mean4w"], "unit": "1", "provenance": "observed+derived"},
            {"name": "cross_cluster_pooling_peak_reduction_pct", "value": e8b_summary["cross_cluster_pooling_peak_reduction_pct"], "unit": "%", "provenance": "observed+upper-bound"},
            {"name": "zero_duty_sample_share", "value": round(zero_duty_share, 5), "unit": "1", "provenance": "observed"},
        ],
    )
    con.close()
    shutil.rmtree(xm_dir, ignore_errors=True)
    print(f"=== [Stage 1] xMaaS26 E0 + E8a-E8h COMPLETE in {e8_payload['elapsed_s']}s ===", flush=True)
    return {"e0": e0_gate, "e8": e8_payload}


# ============================================================================
# Stage 2: Microsoft Philly (LFS Gate + E0/E7 GPU Fragmentation & Queue + NegCtl)
# ============================================================================

def run_philly_stage(remote: str, local_work: Path, local_results: Path, remote_results: str | None, source: str = "rclone") -> dict[str, Any]:
    t0 = time.monotonic()
    print(f"=== [Stage 2] Starting Philly Gate + E0/E7 (source={source}) ===", flush=True)

    ph_neg_passed = False
    try:
        check_dataset_capabilities("philly", CobasParams(dims=("gpu", "cpu")))
    except UnsupportedCapability:
        ph_neg_passed = True
    assert ph_neg_passed, "Philly joint CPU/GPU capability MUST raise UnsupportedCapability!"

    ph_dir = local_work / "philly"
    ph_dir.mkdir(parents=True, exist_ok=True)
    if source == "rclone":
        rclone_copy(f"{remote}/philly/raw", str(ph_dir), transfers=4)
    else:
        if not list(ph_dir.rglob("trace-data.tar.gz")):
            ph_git_url = "https://media.githubusercontent.com/media/msr-fiddle/philly-traces/master/trace-data/trace-data.tar.gz"
            oss_fetch_whole(ph_git_url, ph_dir / "trace-data.tar.gz", n_conn=8)

    # Locate trace-data.tar.gz (either directly or inside repo tarball)
    tgz_candidates = list(ph_dir.rglob("trace-data.tar.gz"))
    if not tgz_candidates:
        repo_tars = list(ph_dir.rglob("philly_*.tar.gz"))
        for rt in repo_tars:
            with tarfile.open(rt, "r:gz") as tf:
                for m in tf:
                    if m.name.endswith("trace-data.tar.gz"):
                        tf.extract(m, path=ph_dir)
                        break
        tgz_candidates = list(ph_dir.rglob("trace-data.tar.gz"))

    if not tgz_candidates:
        shutil.rmtree(ph_dir, ignore_errors=True)
        return {"status": "trace-data.tar.gz_not_found"}

    trace_tgz = tgz_candidates[0]
    tgz_bytes = trace_tgz.stat().st_size
    ext_dir = ph_dir / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(trace_tgz, "r:gz") as tf:
        for m in tf:
            if any(k in m.name for k in ["cluster_job_log", "cluster_machine_list"]):
                tf.extract(m, path=ext_dir)

    mach_path = next(ext_dir.rglob("*machine_list*"))
    job_path = next(ext_dir.rglob("*cluster_job_log*"))

    mach_df = pd.read_csv(mach_path)
    mach_df.columns = [c.strip() for c in mach_df.columns]
    gpu_col = [c for c in mach_df.columns if "gpu" in c.lower() or "num" in c.lower()][0]
    id_col = mach_df.columns[0]
    mach_cap = dict(zip(mach_df[id_col].astype(str).str.strip(), pd.to_numeric(mach_df[gpu_col], errors="coerce").fillna(0).astype(int)))
    total_cluster_gpus = int(sum(mach_cap.values()))

    jobs = json.loads(job_path.read_text(encoding="utf-8"))
    n_jobs = len(jobs)

    # Parse job queue delays, GPU counts, and placement intervals for E7.D2 / E7-S3
    job_rows = []
    intervals = []
    for j in jobs:
        sub_s = j.get("submitted_time")
        atts = j.get("attempts") or []
        if not sub_s or not atts:
            continue
        try:
            t_sub = pd.Timestamp(sub_s).timestamp()
        except Exception:
            continue
        first_start = None
        last_end = None
        n_gpus = 0
        for a_idx, att in enumerate(atts):
            st, et = att.get("start_time"), att.get("end_time")
            det = att.get("detail") or []
            if a_idx == 0:
                n_gpus = sum(len(d.get("gpus") or []) for d in det)
            if st and str(st) not in ("None", "null", "NA"):
                try:
                    t_st = pd.Timestamp(st).timestamp()
                except Exception:
                    continue
                if first_start is None or t_st < first_start:
                    first_start = t_st
                if et and str(et) not in ("None", "null", "NA"):
                    try:
                        t_et = pd.Timestamp(et).timestamp()
                    except Exception:
                        t_et = -1.0
                    if t_et > t_st:
                        for d in det:
                            ip = str(d.get("ip", "")).strip()
                            g_cnt = len(d.get("gpus") or [])
                            if ip and g_cnt > 0:
                                intervals.append((t_st, t_et, ip, g_cnt))
                        if last_end is None or t_et > last_end:
                            last_end = t_et
        if first_start is not None and first_start >= t_sub and n_gpus > 0:
            job_rows.append({
                "jobid": j.get("jobid"),
                "vc": j.get("vc"),
                "status": j.get("status"),
                "submit_ts": t_sub,
                "queue_s": first_start - t_sub,
                "dur_s": (last_end - first_start) if (last_end and last_end > first_start) else np.nan,
                "n_gpus": n_gpus,
            })

    df_j = pd.DataFrame(job_rows)
    df_iv = pd.DataFrame(intervals, columns=["start_ts", "end_ts", "ip", "gpus"])

    # Evaluate E7.D2 single-dim GPU fragmentation s_k (k in {2, 4, 8}) across 120 hourly snapshots in active window
    t_lo = float(np.percentile(df_iv["start_ts"], 10))
    t_hi = float(np.percentile(df_iv["end_ts"], 90))
    snaps = np.linspace(t_lo, t_hi, 120)
    st_arr = df_iv["start_ts"].to_numpy()
    et_arr = df_iv["end_ts"].to_numpy()

    frag_rows = []
    for ts in snaps:
        act = df_iv.loc[(st_arr <= ts) & (et_arr > ts)]
        used_by_m = act.groupby("ip")["gpus"].sum().to_dict()
        free_vec = np.array([max(0, cap - int(used_by_m.get(m, 0))) for m, cap in mach_cap.items()], dtype=int)
        idle_tot = int(free_vec.sum())
        if idle_tot <= 0:
            continue
        # Queue wait of multi-GPU jobs submitted in [ts, ts + 3600)
        w_sub = df_j[(df_j["submit_ts"] >= ts) & (df_j["submit_ts"] < ts + 3600) & (df_j["n_gpus"] >= 4)]
        frag_s4 = float(np.sum(free_vec % 4) / idle_tot)
        frag_s8 = float(np.sum(free_vec[free_vec < 8]) / idle_tot)
        frag_rows.append({
            "ts": ts,
            "idle_gpus": idle_tot,
            "s4_frag_share": frag_s4,
            "s8_frag_share": frag_s8,
            "multigpu_queue_p90_s": float(np.percentile(w_sub["queue_s"], 90)) if len(w_sub) >= 3 else np.nan,
        })
    df_frag = pd.DataFrame(frag_rows)
    valid_corr = df_frag.dropna(subset=["multigpu_queue_p90_s"])
    rho_s8, p_s8 = stats.spearmanr(valid_corr["s8_frag_share"], valid_corr["multigpu_queue_p90_s"]) if len(valid_corr) >= 10 else (np.nan, np.nan)

    payload = {
        "dataset": "philly",
        "trace_tgz_bytes": tgz_bytes,
        "expected_lfs_bytes": 1055988361,
        "lfs_exact_match": (tgz_bytes == 1055988361),
        "n_jobs_parsed": n_jobs,
        "expected_readme_jobs": 117325,
        "n_machines": len(mach_cap),
        "total_cluster_gpus": total_cluster_gpus,
        "neg_control_cpu_unsupported_raised": ph_neg_passed,
        "queue_delay_by_gpu_bucket": (
            df_j.assign(g_bkt=pd.cut(df_j["n_gpus"], [0, 1, 2, 4, 8, 1000], labels=["1", "2", "4", "8", ">8"]).astype(str))
            .groupby("g_bkt", as_index=False)
            .agg(n_jobs=("queue_s", "count"), queue_p50_s=("queue_s", "median"), queue_p90_s=("queue_s", lambda x: float(np.percentile(x, 90))))
            .to_dict(orient="records")
        ),
        "e7_d2_gpu_fragmentation_mean": {
            "mean_idle_gpus": round(float(df_frag["idle_gpus"].mean()), 2),
            "mean_s4_frag_share": round(float(df_frag["s4_frag_share"].mean()), 4),
            "mean_s8_frag_share": round(float(df_frag["s8_frag_share"].mean()), 4),
            "spearman_s8_vs_multigpu_queue_p90": round(float(rho_s8), 4) if not np.isnan(rho_s8) else None,
            "spearman_p_raw": float(p_s8) if not np.isnan(p_s8) else None,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push_result(
        local_results, remote_results, "philly", "E7", "confirm", "e0-and-e7-gpu-frag", payload,
        [
            {"name": "n_jobs_parsed", "value": float(n_jobs), "unit": "jobs", "provenance": "observed"},
            {"name": "mean_s8_frag_share", "value": payload["e7_d2_gpu_fragmentation_mean"]["mean_s8_frag_share"], "unit": "1", "provenance": "reconstructed"},
        ],
    )
    shutil.rmtree(ph_dir, ignore_errors=True)
    print(f"=== [Stage 2] Philly E0 + E7 COMPLETE in {payload['elapsed_s']}s ({n_jobs} jobs) ===", flush=True)
    return payload


# ============================================================================
# Stage 3: ASI26 Fast Derived Pass (Ingest Gate + E0-ASI + 4,440h E1-v1 & E6-ASI)
# ============================================================================

def run_asi26_fast_derived_stage(
    remote: str,
    local_work: Path,
    local_results: Path,
    remote_results: str | None,
    repo_root: Path,
    source: str = "rclone",
) -> dict[str, Any]:
    t0 = time.monotonic()
    print(f"=== [Stage 3] Starting ASI26 Ingest Gate + E0-ASI + E1 & E6-ASI (source={source}) ===", flush=True)

    # Hard negative control: ASI26 lacks host memory capacity/requests
    asi_mem_neg_passed = False
    try:
        check_dataset_capabilities("asi26", CobasParams(dims=("gpu", "cpu", "mem")))
    except UnsupportedCapability:
        asi_mem_neg_passed = True
    assert asi_mem_neg_passed, "ASI26 host memory capability MUST raise UnsupportedCapability!"

    asi_dir = local_work / "asi26_fast"
    asi_dir.mkdir(parents=True, exist_ok=True)
    if source == "rclone":
        for sub in [
            "manifests",
            "asi26/derived/server_hour",
            "asi26/derived/slice_hour",
            "asi26/raw/server_hourly",
            "asi26/raw/network_hourly",
            "asi26/raw/job_execution_summary",
        ]:
            rclone_copy(f"{remote}/{sub}", str(asi_dir / sub), transfers=12)
    else:
        for tbl in ["server_hourly", "network_hourly", "job_execution_summary"]:
            zurl, members = oss_list_asi_zip(tbl)
            base_dst = asi_dir / f"asi26/raw/{tbl}"
            todo = []
            for m in members:
                rel = m.filename.split(f"asi_opensource_{tbl}/", 1)[-1]
                todo.append((m, base_dst / rel))
            with cf.ThreadPoolExecutor(8) as ex:
                list(ex.map(lambda x, u=zurl: oss_fetch_zip_member(u, x[0], x[1], 4), todo))

    # 1. ASI Ingest Gate
    man_file = asi_dir / "manifests/manifest_asi26.jsonl"
    tbl_counts: dict[str, int] = {}
    if man_file.exists():
        with man_file.open() as fp:
            for line in fp:
                if line.strip():
                    rec = json.loads(line)
                    tbl = rec.get("table", "unknown")
                    tbl_counts[tbl] = tbl_counts.get(tbl, 0) + 1
    sh_v1_files = sorted((asi_dir / "asi26/derived/server_hour").glob("day=*.parquet"))
    sl_v1_files = sorted((asi_dir / "asi26/derived/slice_hour").glob("day=*.parquet"))
    srv_raw_files = sorted((asi_dir / "asi26/raw/server_hourly").rglob("*.parquet"))
    net_raw_files = sorted((asi_dir / "asi26/raw/network_hourly").rglob("*.parquet"))
    jes_file = asi_dir / "asi26/raw/job_execution_summary/part-000.parquet"

    gate_payload = {
        "manifest_counts_by_table": tbl_counts,
        "derived_server_hour_files": len(sh_v1_files),
        "derived_slice_hour_files": len(sl_v1_files),
        "raw_server_hourly_files": len(srv_raw_files),
        "raw_network_hourly_files": len(net_raw_files),
        "job_execution_summary_exists": jes_file.exists(),
        "neg_control_host_mem_unsupported_raised": asi_mem_neg_passed,
        "passed": (
            len(sh_v1_files) == 185
            and len(sl_v1_files) == 185
            and len(srv_raw_files) == 4440
            and len(net_raw_files) == 168
            and jes_file.exists()
        ),
    }
    save_and_push_result(
        local_results, remote_results, "asi26", "E0", "all", "asi-ingest-gate", gate_payload,
        [{"name": "raw_server_hourly_files", "value": float(len(srv_raw_files)), "unit": "files", "provenance": "observed"}],
    )

    con = duckdb.connect()
    con.execute("SET threads=4; SET preserve_insertion_order=true; SET memory_limit='16GB';")

    if not sh_v1_files:
        # In pure OSS mode before derived/server_hour exists, run network_hourly + job_execution_summary + structural ASW slots!
        srv_glob = str(asi_dir / "asi26/raw/server_hourly/day=*/hour=*/part-000.parquet")
        net_glob = str(asi_dir / "asi26/raw/network_hourly/day=*/hour=*/part-000.parquet")
        net_desc = con.execute(f"""
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN rx_gibps_avg IS NULL THEN 1 ELSE 0 END) AS null_rx_rows,
                QUANTILE_CONT(rx_gibps_avg, 0.50) AS rx_p50_gibps,
                QUANTILE_CONT(rx_gibps_avg, 0.95) AS rx_p95_gibps,
                QUANTILE_CONT(rx_gibps_avg, 0.99) AS rx_p99_gibps,
                QUANTILE_CONT(tx_gibps_avg, 0.50) AS tx_p50_gibps,
                QUANTILE_CONT(tx_gibps_avg, 0.95) AS tx_p95_gibps,
                QUANTILE_CONT(tx_gibps_avg, 0.99) AS tx_p99_gibps
            FROM read_parquet('{net_glob}', hive_partitioning=true, union_by_name=true)
        """).df().iloc[0].to_dict()
        jes_desc = con.execute(f"""
            SELECT
                COUNT(*) AS total_gpu_pods_jes,
                SUM(CASE WHEN schedule_status = false OR server_id IS NULL OR server_id = '' THEN 1 ELSE 0 END) AS never_sched_pods,
                COUNT(CASE WHEN schedule_delay_sec >= 0 THEN 1 END) AS valid_sched_delay_pods,
                QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.50) AS sched_delay_p50_s,
                QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.90) AS sched_delay_p90_s,
                QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.95) AS sched_delay_p95_s,
                QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.99) AS sched_delay_p99_s,
                QUANTILE_CONT(CASE WHEN ready_delay_sec >= 0 THEN ready_delay_sec ELSE NULL END, 0.50) AS ready_delay_p50_s,
                QUANTILE_CONT(CASE WHEN ready_delay_sec >= 0 THEN ready_delay_sec ELSE NULL END, 0.95) AS ready_delay_p95_s
            FROM read_parquet('{jes_file}')
        """).df().iloc[0].to_dict()
        asw_struct = con.execute(f"""
            WITH by_asw AS (
                SELECT CAST(day AS INTEGER) AS day, CAST(hour AS INTEGER) AS hour, cluster_id, asw_id, gpu_spec_public,
                       SUM(FLOOR(gpu_count / 8.0) * 8) AS asw_gpus
                FROM read_parquet('{srv_glob}', hive_partitioning=true)
                WHERE gpu_count >= 8 AND asw_id IS NOT NULL AND asw_id != ''
                GROUP BY day, hour, cluster_id, asw_id, gpu_spec_public
            ),
            by_cl AS (
                SELECT day, hour, cluster_id, gpu_spec_public,
                       FLOOR(SUM(asw_gpus) / 128.0) AS across_128,
                       SUM(FLOOR(asw_gpus / 128.0)) AS within_128,
                       FLOOR(SUM(asw_gpus) / 256.0) AS across_256,
                       SUM(FLOOR(asw_gpus / 256.0)) AS within_256
                FROM by_asw GROUP BY day, hour, cluster_id, gpu_spec_public
            )
            SELECT gpu_spec_public, AVG(across_128) AS across_128, AVG(within_128) AS within_128,
                   AVG(across_256) AS across_256, AVG(within_256) AS within_256
            FROM by_cl GROUP BY gpu_spec_public ORDER BY across_128 DESC
        """).df().to_dict(orient="records")
        e6_oss_payload = {
            "asw_structural_gang_slots_4440h": asw_struct,
            "network_hourly_day109_115_descriptives": {k: (round(float(v), 5) if v is not None else None) for k, v in net_desc.items()},
            "job_execution_summary_delay_audit": {k: (round(float(v), 3) if v is not None else None) for k, v in jes_desc.items()},
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        save_and_push_result(
            local_results, remote_results, "asi26", "E6", "test", "asw-struct-net-jes-4440h", e6_oss_payload,
            [{"name": "never_sched_pods_jes", "value": float(jes_desc["never_sched_pods"]), "unit": "pods", "provenance": "observed"}],
        )
        con.close()
        return {"gate": gate_payload, "e6": e6_oss_payload}

    # Build unified 4,440-hour server view left-joining raw server_hourly with v1 derived server_hour
    # (so podless servers are NEVER dropped — a critical protocol fix!)
    srv_glob = str(asi_dir / "asi26/raw/server_hourly/day=*/hour=*/part-000.parquet")
    sh_glob = str(asi_dir / "asi26/derived/server_hour/day=*.parquet")

    con.execute("SET disabled_optimizers = 'filter_pushdown';")
    con.execute(f"""
        CREATE TEMP TABLE v_asi_4440 AS
        SELECT
            CAST(s.day AS INTEGER) AS day,
            CAST(s.hour AS INTEGER) AS hour,
            CAST(s.server_id AS VARCHAR) AS server_id,
            CAST(s.cluster_id AS VARCHAR) AS cluster_id,
            CAST(s.asw_id AS VARCHAR) AS asw_id,
            CAST(s.gpu_spec_public AS VARCHAR) AS gpu_spec_public,
            CAST(s.gpu_count AS DOUBLE) AS cap_gpu,
            CAST(s.cpu_capacity_cores AS DOUBLE) AS cap_cpu,
            CASE WHEN d.server_id IS NULL THEN 1 ELSE 0 END AS is_podless,
            COALESCE(d.HP_used_gpu_hours + d.LP_used_gpu_hours + d.Other_used_gpu_hours, 0.0) AS used_gpu_active,
            COALESCE(d.HP_standby_gpu_hours + d.LP_standby_gpu_hours + d.Other_standby_gpu_hours, 0.0) AS standby_gpu,
            COALESCE(d.HP_gpu_req + d.LP_gpu_req + d.Other_gpu_req, 0.0) AS req_gpu_all,
            COALESCE(d.HP_gpu_req, 0.0) AS req_gpu_hp,
            COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly
                   + d.LP_cpu_req_gpu_pods + d.LP_cpu_req_cpuonly
                   + d.Other_cpu_req_gpu_pods + d.Other_cpu_req_cpuonly, 0.0) AS cpu_v0_all,
            COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods, 0.0) AS cpu_v1_gpupods_only,
            COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly, 0.0) AS cpu_hp_only,
            COALESCE(d.HP_cpu_req_cpuonly + d.LP_cpu_req_cpuonly + d.Other_cpu_req_cpuonly, 0.0) AS cpu_cpuonly_pods
        FROM read_parquet('{srv_glob}', hive_partitioning=true, union_by_name=true) s
        LEFT JOIN read_parquet('{sh_glob}', union_by_name=true) d
          ON CAST(s.server_id AS VARCHAR) = CAST(d.server_id AS VARCHAR)
         AND CAST(s.day AS INTEGER) = CAST(d.day AS INTEGER)
         AND CAST(s.hour AS INTEGER) = CAST(d.hour AS INTEGER)
    """)

    # 2. E1 across all 185 days (split into train / test / replication) for canonical probes
    probes = [
        ("gpu1_cpu8", 1.0, 8.0),
        ("gpu1_cpu12", 1.0, 12.0),
        ("gpu4_cpu32", 4.0, 32.0),
        ("gpu4_cpu48", 4.0, 48.0),
        ("gpu4_cpu64", 4.0, 64.0),
        ("gpu8_cpu64", 8.0, 64.0),
        ("gpu8_cpu96", 8.0, 96.0),
        ("gpu8_cpu128", 8.0, 128.0),
    ]
    e1_day_rows = []
    for p_id, pg, pc in probes:
        q_df = con.execute(f"""
            SELECT
                day,
                COUNT(*) AS n_server_hours,
                SUM(is_podless) AS n_podless_server_hours,
                SUM(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu)) AS idle_gpu_sum,
                SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu)) >= {pg}
                          AND GREATEST(0.0, cap_cpu - cpu_v0_all) < {pc}
                         THEN GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) ELSE 0.0 END) AS v0_cpu_only_idle_gpu,
                SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu)) >= {pg}
                          AND GREATEST(0.0, cap_cpu - cpu_v1_gpupods_only) < {pc}
                         THEN GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) ELSE 0.0 END) AS v1_cpu_only_idle_gpu,
                SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu)) >= {pg}
                          AND GREATEST(0.0, cap_cpu - cpu_hp_only) < {pc}
                         THEN GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) ELSE 0.0 END) AS ohp_cpu_only_idle_gpu,
                SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu)) < {pg}
                          AND GREATEST(0.0, cap_cpu - cpu_v0_all) < {pc}
                         THEN GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) ELSE 0.0 END) AS v0_both_short_idle_gpu,
                SUM(LEAST(
                    FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) / {pg}),
                    FLOOR(GREATEST(0.0, cap_cpu - cpu_v0_all) / {pc})
                ) * {pg}) AS y_a0_admissible_gpus,
                SUM(LEAST(
                    FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) / {pg}),
                    FLOOR(GREATEST(0.0, cap_cpu - cpu_v1_gpupods_only) / {pc})
                ) * {pg}) AS y_a3_reloc_cpuonly_ub_gpus,
                SUM(LEAST(
                    FLOOR(GREATEST(0.0, cap_gpu - req_gpu_hp) / {pg}),
                    FLOOR(GREATEST(0.0, cap_cpu - cpu_hp_only) / {pc})
                ) * {pg}) AS y_a2_evict_lp_gpus
            FROM v_asi_4440
            GROUP BY day
            ORDER BY day
        """).df()
        q_df["probe_id"] = p_id
        q_df["split"] = q_df["day"].map(asi_day_split)
        e1_day_rows.append(q_df)

    df_e1_all = pd.concat(e1_day_rows, ignore_index=True)
    df_e1_test = df_e1_all[df_e1_all["split"] == "test"].copy()
    e1_test_summary = []
    for p_id, grp in df_e1_test.groupby("probe_id"):
        idle = float(grp["idle_gpu_sum"].sum()) or 1.0
        v0_pct = 100.0 * float(grp["v0_cpu_only_idle_gpu"].sum()) / idle
        v1_pct = 100.0 * float(grp["v1_cpu_only_idle_gpu"].sum()) / idle
        ohp_pct = 100.0 * float(grp["ohp_cpu_only_idle_gpu"].sum()) / idle
        both_pct = 100.0 * float(grp["v0_both_short_idle_gpu"].sum()) / idle
        y_a0 = float(grp["y_a0_admissible_gpus"].mean()) / 24.0
        y_a3 = float(grp["y_a3_reloc_cpuonly_ub_gpus"].mean()) / 24.0
        y_a2 = float(grp["y_a2_evict_lp_gpus"].mean()) / 24.0
        e1_test_summary.append({
            "probe_id": p_id,
            "test_days": int(len(grp)),
            "v0_cpu_only_idle_gpu_pct": round(v0_pct, 4),
            "v1_gpupods_only_cpu_short_pct": round(v1_pct, 4),
            "drop_v1_vs_v0_ratio": round(1.0 - v1_pct / max(v0_pct, 1e-9), 4),
            "ohp_cpu_only_idle_gpu_pct": round(ohp_pct, 4),
            "v0_both_cpu_gpu_short_pct": round(both_pct, 4),
            "mean_hourly_y_a0_gpus": round(y_a0, 2),
            "mean_hourly_dy_a3_cpuonly_reloc_ub_gpus": round(y_a3 - y_a0, 2),
            "mean_hourly_dy_a2_evict_lp_gpus": round(y_a2 - y_a0, 2),
        })

    save_and_push_result(
        local_results, remote_results, "asi26", "E1", "test", "full-80day-test-4440h",
        {"e1_and_e2_test_summary": e1_test_summary},
        [{"name": "v0_cpu_only_pct_gpu8_cpu128", "value": next(x["v0_cpu_only_idle_gpu_pct"] for x in e1_test_summary if x["probe_id"] == "gpu8_cpu128"), "unit": "%", "provenance": "observed+derived"}],
    )

    # 3. E6-ASI: 4,440-hour ASW topological gang placement decomposition (128 & 256 GPU gangs) + network_hourly N1-N4
    asw_df = con.execute("""
        WITH srv_slots AS (
            SELECT
                day, hour, cluster_id, asw_id, gpu_spec_public,
                FLOOR(cap_gpu / 8.0) * 8 AS struct_slots8_gpus,
                FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) / 8.0) * 8 AS free_gpuonly_slots8,
                LEAST(
                    FLOOR(GREATEST(0.0, cap_gpu - used_gpu_active - standby_gpu) / 8.0),
                    FLOOR(GREATEST(0.0, cap_cpu - cpu_v0_all) / 96.0)
                ) * 8 AS free_joint96_slots8
            FROM v_asi_4440
            WHERE cap_gpu >= 8
        ),
        by_asw AS (
            SELECT
                day, hour, cluster_id, asw_id, gpu_spec_public,
                SUM(struct_slots8_gpus) AS asw_struct_gpus,
                SUM(free_gpuonly_slots8) AS asw_free_gpuonly,
                SUM(free_joint96_slots8) AS asw_free_joint96
            FROM srv_slots
            WHERE asw_id IS NOT NULL AND asw_id != ''
            GROUP BY day, hour, cluster_id, asw_id, gpu_spec_public
        ),
        by_cluster AS (
            SELECT
                day, hour, cluster_id, gpu_spec_public,
                FLOOR(SUM(asw_struct_gpus) / 128.0) AS cl_struct_128,
                SUM(FLOOR(asw_struct_gpus / 128.0)) AS asw_struct_128,
                FLOOR(SUM(asw_free_gpuonly) / 128.0) AS cl_free_gpuonly_128,
                SUM(FLOOR(asw_free_gpuonly / 128.0)) AS asw_free_gpuonly_128,
                FLOOR(SUM(asw_free_joint96) / 128.0) AS cl_free_joint96_128,
                SUM(FLOOR(asw_free_joint96 / 128.0)) AS asw_free_joint96_128,
                FLOOR(SUM(asw_struct_gpus) / 256.0) AS cl_struct_256,
                SUM(FLOOR(asw_struct_gpus / 256.0)) AS asw_struct_256,
                FLOOR(SUM(asw_free_joint96) / 256.0) AS cl_free_joint96_256,
                SUM(FLOOR(asw_free_joint96 / 256.0)) AS asw_free_joint96_256
            FROM by_asw
            GROUP BY day, hour, cluster_id, gpu_spec_public
        )
        SELECT
            day,
            gpu_spec_public,
            AVG(cl_struct_128) AS mean_across_asw_struct_128,
            AVG(asw_struct_128) AS mean_within_asw_struct_128,
            AVG(cl_free_gpuonly_128) AS mean_across_asw_gpuonly_128,
            AVG(asw_free_gpuonly_128) AS mean_within_asw_gpuonly_128,
            AVG(cl_free_joint96_128) AS mean_across_asw_joint96_128,
            AVG(asw_free_joint96_128) AS mean_within_asw_joint96_128,
            AVG(cl_free_joint96_256) AS mean_across_asw_joint96_256,
            AVG(asw_free_joint96_256) AS mean_within_asw_joint96_256
        FROM by_cluster
        GROUP BY day, gpu_spec_public
    """).df()
    asw_df["split"] = asw_df["day"].map(asi_day_split)
    asw_test_by_spec = (
        asw_df[asw_df["split"] == "test"]
        .groupby("gpu_spec_public", as_index=False)
        .mean(numeric_only=True)
        .sort_values("mean_across_asw_struct_128", ascending=False)
        .to_dict(orient="records")
    )

    net_glob = str(asi_dir / "asi26/raw/network_hourly/day=*/hour=*/part-000.parquet")
    net_desc = con.execute(f"""
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN rx_gibps_avg IS NULL THEN 1 ELSE 0 END) AS null_rx_rows,
            QUANTILE_CONT(rx_gibps_avg, 0.50) AS rx_p50_gibps,
            QUANTILE_CONT(rx_gibps_avg, 0.95) AS rx_p95_gibps,
            QUANTILE_CONT(rx_gibps_avg, 0.99) AS rx_p99_gibps,
            QUANTILE_CONT(tx_gibps_avg, 0.50) AS tx_p50_gibps,
            QUANTILE_CONT(tx_gibps_avg, 0.95) AS tx_p95_gibps,
            QUANTILE_CONT(tx_gibps_avg, 0.99) AS tx_p99_gibps
        FROM read_parquet('{net_glob}', hive_partitioning=true, union_by_name=true)
    """).df().iloc[0].to_dict()

    # job_execution_summary delay & never-scheduled audit (strictly mapping <0 sentinels to NULL!)
    jes_desc = con.execute(f"""
        SELECT
            COUNT(*) AS total_gpu_pods_jes,
            SUM(CASE WHEN schedule_status = false OR server_id IS NULL OR server_id = '' THEN 1 ELSE 0 END) AS never_sched_pods,
            COUNT(CASE WHEN schedule_delay_sec >= 0 THEN 1 END) AS valid_sched_delay_pods,
            QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.50) AS sched_delay_p50_s,
            QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.90) AS sched_delay_p90_s,
            QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.95) AS sched_delay_p95_s,
            QUANTILE_CONT(CASE WHEN schedule_delay_sec >= 0 THEN schedule_delay_sec ELSE NULL END, 0.99) AS sched_delay_p99_s,
            QUANTILE_CONT(CASE WHEN ready_delay_sec >= 0 THEN ready_delay_sec ELSE NULL END, 0.50) AS ready_delay_p50_s,
            QUANTILE_CONT(CASE WHEN ready_delay_sec >= 0 THEN ready_delay_sec ELSE NULL END, 0.95) AS ready_delay_p95_s
        FROM read_parquet('{jes_file}')
    """).df().iloc[0].to_dict()

    e6_payload = {
        "e6_test_asw_gang_slots_by_spec": asw_test_by_spec,
        "network_hourly_day109_115_descriptives": {k: (round(float(v), 5) if v is not None else None) for k, v in net_desc.items()},
        "job_execution_summary_delay_audit": {k: (round(float(v), 3) if v is not None else None) for k, v in jes_desc.items()},
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push_result(
        local_results, remote_results, "asi26", "E6", "test", "asw-topo-and-network-4440h", e6_payload,
        [{"name": "never_sched_pods_jes", "value": float(jes_desc["never_sched_pods"]), "unit": "pods", "provenance": "observed"}],
    )
    con.close()
    print(f"=== [Stage 3] ASI26 Gate + E1 + E6-ASI COMPLETE in {e6_payload['elapsed_s']}s ===", flush=True)
    return {"gate": gate_payload, "e1_test": e1_test_summary, "e6": e6_payload}


# ============================================================================
# Stage 4: ASI26 Resumable Per-Day Rawpass (V3p + E1b schedule_delay_sec + E2/E6 Snapshots)
# ============================================================================

def _process_one_asi_raw_day(
    remote: str,
    asi_fast_dir: Path,
    local_work: Path,
    day: int,
    pi_hat_boundary: float,
    source: str = "rclone",
) -> dict[str, Any]:
    """Download 1 day of pod_hourly (+ halo hour 23 of day-1 & hour 00 of day+1),
    compute V3p server_hour_v2, delay_hour (with <0 sentinel -> NULL), and hour-10 snapshot_pods!"""
    stage_d = local_work / f"raw_day_{day:03d}"
    shutil.rmtree(stage_d, ignore_errors=True)
    stage_d.mkdir(parents=True, exist_ok=True)

    if source == "rclone":
        rclone_copy(f"{remote}/asi26/raw/pod_hourly/day={day}", str(stage_d / f"day={day}"), transfers=12)
        if day > 0:
            rclone_copy(f"{remote}/asi26/raw/pod_hourly/day={day-1}/hour=23", str(stage_d / f"day={day-1}/hour=23"), transfers=4)
        if day < 184:
            rclone_copy(f"{remote}/asi26/raw/pod_hourly/day={day+1}/hour=00", str(stage_d / f"day={day+1}/hour=00"), transfers=4)
    else:
        zurl, members = oss_list_asi_zip("pod_hourly")
        wanted = {(day, h) for h in range(24)}
        if day > 0:
            wanted.add((day - 1, 23))
        if day < 184:
            wanted.add((day + 1, 0))
        todo = []
        for m in members:
            parts = dict(p.split("=") for p in m.filename.split("/") if "=" in p)
            d_i, h_i = int(parts.get("day", -1)), int(parts.get("hour", -1))
            if (d_i, h_i) in wanted:
                rel = m.filename.split("asi_opensource_pod_hourly/", 1)[-1]
                todo.append((m, stage_d / rel))
        with cf.ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda x, u=zurl: oss_fetch_zip_member(u, x[0], x[1], 6), todo))

    cols = [
        "pod_id", "workload_id", "server_id", "cluster_id", "state_public", "gpu_spec_public",
        "priority_class", "job_type_public", "gpu_request", "cpu_request_cores", "used_gpu_hours",
        "avg_cpu_request_util", "schedule_delay_sec", "ready_delay_sec",
    ]

    def _read_pod_set(pf_path: Path) -> set[str]:
        if not pf_path.exists():
            return set()
        s = pd.read_parquet(pf_path, columns=["pod_id"])["pod_id"].dropna()
        out = set(s.tolist())
        del s
        return out

    prev_pods = _read_pod_set(stage_d / f"day={day-1}/hour=23/part-000.parquet")
    cur_pods = _read_pod_set(stage_d / f"day={day}/hour=00/part-000.parquet")

    sh_v2_rows = []
    delay_rows = []
    boundary_gpu_pres_vals = []
    snap10_df = None

    for h in range(24):
        pf = stage_d / f"day={day}/hour={h:02d}/part-000.parquet"
        if h < 23:
            next_pods = _read_pod_set(stage_d / f"day={day}/hour={h+1:02d}/part-000.parquet")
        else:
            next_pods = _read_pod_set(stage_d / f"day={day+1}/hour=00/part-000.parquet")

        df = pd.read_parquet(pf, columns=cols)
        in_prev = df["pod_id"].isin(prev_pods)
        in_next = df["pod_id"].isin(next_pods)
        is_interior = in_prev & in_next
        is_boundary = ~is_interior

        g_req = pd.to_numeric(df["gpu_request"], errors="coerce")
        c_req = pd.to_numeric(df["cpu_request_cores"], errors="coerce")
        u_gh = pd.to_numeric(df["used_gpu_hours"], errors="coerce").fillna(0.0)
        g_fill = g_req.fillna(0.0)
        c_fill = c_req.fillna(0.0)
        is_gpu = g_fill > 0.0

        # Empirical GPU boundary presence ratio for calibrating pi_hat on TRAIN days
        b_gpu = is_gpu & is_boundary & (g_fill >= 1.0)
        if b_gpu.any():
            pres_b = np.clip(u_gh[b_gpu] / g_fill[b_gpu], 0.0, 1.0)
            boundary_gpu_pres_vals.append(float(pres_b.mean()))

        # V3p same-basis time-averaged CPU demand:
        # - GPU pods: c_req * clip(used_gpu_hours / gpu_request, 0, 1)
        # - CPU-only pods: interior -> 1.0 * c_req; boundary -> pi_hat * c_req (with lo=0, hi=1 band!)
        gpu_pres = np.where(is_gpu, np.clip(u_gh / np.maximum(g_fill, 1e-9), 0.0, 1.0), 0.0)
        v3p_lo_pod = np.where(is_gpu, c_fill * gpu_pres, np.where(is_interior, c_fill, 0.0))
        v3p_cen_pod = np.where(is_gpu, c_fill * gpu_pres, np.where(is_interior, c_fill, pi_hat_boundary * c_fill))
        v3p_hi_pod = np.where(is_gpu, c_fill * gpu_pres, c_fill)

        std_mask = df["state_public"].eq("Standby")
        srv_agg = pd.DataFrame({
            "server_id": df["server_id"].values,
            "used_gpu_active": np.where(is_gpu & ~std_mask, u_gh, 0.0),
            "standby_gpu": np.where(is_gpu & std_mask, u_gh, 0.0),
            "cpu_v0": c_fill.to_numpy(),
            "cpu_v3p_lo": v3p_lo_pod,
            "cpu_v3p_central": v3p_cen_pod,
            "cpu_v3p_hi": v3p_hi_pod,
            "nan_gpu_rows": g_req.isna().astype(np.int32).to_numpy(),
            "nan_cpu_rows": c_req.isna().astype(np.int32).to_numpy(),
            "na_prio_rows": df["priority_class"].isna().astype(np.int32).to_numpy(),
        }).groupby("server_id", sort=False).sum().reset_index()
        srv_agg.insert(1, "day", day)
        srv_agg.insert(2, "hour", h)
        sh_v2_rows.append(srv_agg)

        # First-seen pods in this hour (~in_prev): extract schedule_delay_sec & ready_delay_sec (neg-control)
        # NEVER map < 0 sentinels to 0!
        new_pods = df[~in_prev & is_gpu].copy()
        if len(new_pods) > 0:
            sd = pd.to_numeric(new_pods["schedule_delay_sec"], errors="coerce")
            rd = pd.to_numeric(new_pods["ready_delay_sec"], errors="coerce")
            sd = sd.where(sd >= 0, np.nan)
            rd = rd.where(rd >= 0, np.nan)
            new_pods["sd_clean"] = sd
            new_pods["rd_clean"] = rd
            for cl_id, cgrp in new_pods.groupby("cluster_id", dropna=True):
                sd_v = cgrp["sd_clean"].dropna()
                rd_v = cgrp["rd_clean"].dropna()
                delay_rows.append({
                    "day": day,
                    "hour": h,
                    "cluster_id": str(cl_id),
                    "n_new_gpu_pods": int(len(cgrp)),
                    "n_valid_sched_delay": int(len(sd_v)),
                    "n_sched_gt_60s": int((sd_v > 60).sum()),
                    "n_sched_gt_300s": int((sd_v > 300).sum()),
                    "sched_delay_p50_s": float(np.percentile(sd_v, 50)) if len(sd_v) > 0 else np.nan,
                    "sched_delay_p95_s": float(np.percentile(sd_v, 95)) if len(sd_v) > 0 else np.nan,
                    "ready_delay_p95_s": float(np.percentile(rd_v, 95)) if len(rd_v) > 0 else np.nan,
                })

        if h == 10:
            snap10_df = df[["pod_id", "server_id", "cluster_id", "gpu_spec_public", "priority_class", "gpu_request", "cpu_request_cores", "used_gpu_hours"]].copy()
            snap10_df["is_persistent_3h"] = in_prev.to_numpy() & in_next.to_numpy()
            snap10_df.insert(0, "day", day)
            snap10_df.insert(1, "hour", 10)

        prev_pods = cur_pods
        cur_pods = next_pods
        del df, in_prev, in_next, is_interior, is_boundary
        gc.collect()

    del prev_pods, cur_pods
    gc.collect()
    shutil.rmtree(stage_d, ignore_errors=True)
    return {
        "day": day,
        "server_hour_v2": pd.concat(sh_v2_rows, ignore_index=True),
        "delay_cluster_hour": pd.DataFrame(delay_rows),
        "snap10": snap10_df,
        "mean_gpu_boundary_presence": float(np.mean(boundary_gpu_pres_vals)) if boundary_gpu_pres_vals else 0.5,
    }


def run_asi26_rawpass_and_e1b_stage(
    remote: str,
    local_work: Path,
    local_results: Path,
    remote_results: str | None,
    max_raw_days: int,
    source: str = "rclone",
) -> dict[str, Any]:
    t0 = time.monotonic()
    print(f"=== [Stage 4] Starting ASI26 Resumable V3p Rawpass + E1b (max_raw_days={max_raw_days}, source={source}) ===", flush=True)

    der_local = local_work / "asi26_derived_v2"
    (der_local / "server_hour_v2").mkdir(parents=True, exist_ok=True)
    (der_local / "delay_cluster_hour").mkdir(parents=True, exist_ok=True)
    (der_local / "snapshot_pods").mkdir(parents=True, exist_ok=True)

    # Pull any already-completed V3p days from Drive so rawpass is 100% resumable!
    if source == "rclone":
        subprocess.run(["rclone", "copy", f"{remote}/asi26/derived/server_hour_v2", str(der_local / "server_hour_v2")], check=False)
        subprocess.run(["rclone", "copy", f"{remote}/asi26/derived/delay_cluster_hour", str(der_local / "delay_cluster_hour")], check=False)

    # Priority order: 6 TRAIN days across span (calibrate pi_hat) -> REPLICATION 109..115 (G-V3p) -> TEST days -> remaining days
    train_cal_days = [7, 35, 63, 91, 119, 161]
    repl_days = list(range(109, 116))
    test_days = [d for d in range(185) if asi_day_split(d) == "test"]
    other_days = [d for d in range(185) if d not in set(train_cal_days + repl_days + test_days)]
    ordered_days = train_cal_days + repl_days + test_days + other_days

    pi_hat = 0.52  # updated immediately from TRAIN calibration days!
    cal_vals = []
    processed = 0

    def _run_and_save_day(d: int, cur_pi: float) -> float:
        t_d = time.monotonic()
        res_d = _process_one_asi_raw_day(remote, local_work / "asi26_fast", local_work, d, cur_pi, source=source)
        out_pq = der_local / f"server_hour_v2/day={d:03d}.parquet"
        out_dl = der_local / f"delay_cluster_hour/day={d:03d}.parquet"
        res_d["server_hour_v2"].to_parquet(out_pq, index=False, compression="zstd")
        res_d["delay_cluster_hour"].to_parquet(out_dl, index=False, compression="zstd")
        if res_d["snap10"] is not None:
            snap_pq = der_local / f"snapshot_pods/day={d:03d}_h10.parquet"
            res_d["snap10"].to_parquet(snap_pq, index=False, compression="zstd")
            if source == "rclone":
                rclone_copy(str(snap_pq), f"{remote}/asi26/derived/snapshot_pods", transfers=2)
        if source == "rclone":
            rclone_copy(str(out_pq), f"{remote}/asi26/derived/server_hour_v2", transfers=2)
            rclone_copy(str(out_dl), f"{remote}/asi26/derived/delay_cluster_hour", transfers=2)
        print(
            f"[ASI26 Rawpass] day={d:03d} ({asi_day_split(d)}) done in {time.monotonic()-t_d:.1f}s | pi_hat={cur_pi:.4f}",
            flush=True,
        )
        return float(res_d["mean_gpu_boundary_presence"])

    # Step A: Ensure calibration TRAIN days finish sequentially first so pi_hat is locked
    for d in train_cal_days:
        out_pq = der_local / f"server_hour_v2/day={d:03d}.parquet"
        out_dl = der_local / f"delay_cluster_hour/day={d:03d}.parquet"
        if out_pq.exists() and out_dl.exists():
            continue
        if processed >= max_raw_days:
            break
        cal_vals.append(_run_and_save_day(d, pi_hat))
        pi_hat = float(np.mean(cal_vals))
        processed += 1

    # Step B: Process remaining days with 4 concurrent I/O+DuckDB workers on High-RAM VM!
    rem_todo = []
    for d in ordered_days:
        out_pq = der_local / f"server_hour_v2/day={d:03d}.parquet"
        out_dl = der_local / f"delay_cluster_hour/day={d:03d}.parquet"
        if out_pq.exists() and out_dl.exists():
            continue
        if processed + len(rem_todo) >= max_raw_days:
            break
        rem_todo.append(d)

    if rem_todo:
        n_w = int(os.environ.get("ASI_RAW_WORKERS", "4"))
        with cf.ThreadPoolExecutor(max_workers=n_w) as ex:
            futs = [ex.submit(_run_and_save_day, d, pi_hat) for d in rem_todo]
            for f in cf.as_completed(futs):
                f.result()
                processed += 1

    # Compute V3p band & E1b (cluster-hour CPU-only shortage vs schedule_delay_sec > 60s & p95, plus ready_delay_sec neg-control!)
    v2_files = sorted((der_local / "server_hour_v2").glob("day=*.parquet"))
    dl_files = sorted((der_local / "delay_cluster_hour").glob("day=*.parquet"))
    srv_raw_root = local_work / "asi26_fast/asi26/raw/server_hourly"
    if not list(srv_raw_root.rglob("*.parquet")):
        if source == "rclone":
            rclone_copy(f"{remote}/asi26/raw/server_hourly", str(srv_raw_root), transfers=12)

    con = duckdb.connect()
    con.execute("SET threads=2; SET memory_limit='4GB'; SET temp_directory='/tmp/duckdb_asi'; SET preserve_insertion_order=true; SET disabled_optimizers='filter_pushdown';")
    v2_glob = [str(p) for p in v2_files]
    dl_glob = [str(p) for p in dl_files]
    srv_glob = str(srv_raw_root / "day=*/hour=*/part-000.parquet")

    con.execute(f"""
        CREATE TEMP TABLE v_asi_v3p AS
        SELECT
            CAST(v.day AS INTEGER) AS day,
            CAST(v.hour AS INTEGER) AS hour,
            CAST(s.cluster_id AS VARCHAR) AS cluster_id,
            CAST(s.gpu_count AS DOUBLE) AS cap_gpu,
            CAST(s.cpu_capacity_cores AS DOUBLE) AS cap_cpu,
            CAST(v.used_gpu_active + v.standby_gpu AS DOUBLE) AS used_gpu,
            CAST(v.cpu_v0 AS DOUBLE) AS cpu_v0,
            CAST(v.cpu_v3p_lo AS DOUBLE) AS cpu_v3p_lo,
            CAST(v.cpu_v3p_central AS DOUBLE) AS cpu_v3p_central,
            CAST(v.cpu_v3p_hi AS DOUBLE) AS cpu_v3p_hi
        FROM read_parquet({v2_glob}, union_by_name=true) v
        JOIN read_parquet('{srv_glob}', hive_partitioning=true, union_by_name=true) s
          ON CAST(v.server_id AS VARCHAR) = CAST(s.server_id AS VARCHAR)
         AND CAST(v.day AS INTEGER) = CAST(s.day AS INTEGER)
         AND CAST(v.hour AS INTEGER) = CAST(s.hour AS INTEGER)
    """)

    cl_hour = con.execute("""
        SELECT
            day, hour, cluster_id,
            SUM(GREATEST(0.0, cap_gpu - used_gpu)) AS idle_gpu,
            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu)) >= 4 AND (cap_cpu - cpu_v0) < 48
                     THEN GREATEST(0.0, cap_gpu - used_gpu) ELSE 0.0 END) AS v0_cshort_4g48c,
            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu)) >= 4 AND (cap_cpu - cpu_v3p_lo) < 48
                     THEN GREATEST(0.0, cap_gpu - used_gpu) ELSE 0.0 END) AS v3p_lo_cshort_4g48c,
            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu)) >= 4 AND (cap_cpu - cpu_v3p_central) < 48
                     THEN GREATEST(0.0, cap_gpu - used_gpu) ELSE 0.0 END) AS v3p_cen_cshort_4g48c,
            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu)) >= 4 AND (cap_cpu - cpu_v3p_hi) < 48
                     THEN GREATEST(0.0, cap_gpu - used_gpu) ELSE 0.0 END) AS v3p_hi_cshort_4g48c,
            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - used_gpu)) < 4
                     THEN 1.0 ELSE 0.0 END) / COUNT(*) AS gpu_short_server_share
        FROM v_asi_v3p
        GROUP BY day, hour, cluster_id
    """).df()
    cl_hour["split"] = cl_hour["day"].map(asi_day_split)

    dl_df = con.execute(f"SELECT * FROM read_parquet({dl_glob})").df()
    joined = cl_hour.merge(dl_df, on=["day", "hour", "cluster_id"], how="inner")
    joined["cpu_only_short_share_v3p"] = joined["v3p_cen_cshort_4g48c"] / np.maximum(joined["idle_gpu"], 1.0)
    joined_test = joined[(joined["split"] == "test") & (joined["n_valid_sched_delay"] >= 5)].copy()
    if len(joined_test) < 20:
        joined_test = joined[joined["n_valid_sched_delay"] >= 5].copy()

    rho_sched, p_sched = stats.spearmanr(joined_test["cpu_only_short_share_v3p"], joined_test["sched_delay_p95_s"])
    valid_rd = joined_test.dropna(subset=["ready_delay_p95_s"])
    rho_ready, p_ready = stats.spearmanr(valid_rd["cpu_only_short_share_v3p"], valid_rd["ready_delay_p95_s"]) if len(valid_rd) >= 10 else (np.nan, np.nan)
    rho_pos_gpu, p_pos_gpu = stats.spearmanr(joined_test["gpu_short_server_share"], joined_test["sched_delay_p95_s"])

    idle_tot = float(cl_hour["idle_gpu"].sum()) or 1.0
    v3p_band = {
        "n_days_scanned": len(v2_files),
        "calibrated_pi_hat_train": round(pi_hat, 4),
        "probe_4g48c_v0_pct": round(100.0 * float(cl_hour["v0_cshort_4g48c"].sum()) / idle_tot, 4),
        "probe_4g48c_v3p_lo_pct": round(100.0 * float(cl_hour["v3p_lo_cshort_4g48c"].sum()) / idle_tot, 4),
        "probe_4g48c_v3p_central_pct": round(100.0 * float(cl_hour["v3p_cen_cshort_4g48c"].sum()) / idle_tot, 4),
        "probe_4g48c_v3p_hi_pct": round(100.0 * float(cl_hour["v3p_hi_cshort_4g48c"].sum()) / idle_tot, 4),
    }
    e1b_payload = {
        "v3p_accounting_band": v3p_band,
        "n_cluster_hours_evaluated": int(len(joined_test)),
        "spearman_cpu_only_short_vs_sched_delay_p95": round(float(rho_sched), 4),
        "spearman_cpu_only_p_raw": float(p_sched),
        "positive_control_gpu_short_vs_sched_delay_p95": round(float(rho_pos_gpu), 4),
        "positive_control_p_raw": float(p_pos_gpu),
        "negative_control_cpu_only_vs_ready_delay_p95": round(float(rho_ready), 4) if not np.isnan(rho_ready) else None,
        "negative_control_ready_p_raw": float(p_ready) if not np.isnan(p_ready) else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push_result(
        local_results, remote_results, "asi26", "E1b", "test", "v3p-and-sched-delay-association", e1b_payload,
        [
            {"name": "probe_4g48c_v3p_central_pct", "value": v3p_band["probe_4g48c_v3p_central_pct"], "unit": "%", "provenance": "reconstructed+estimated"},
            {"name": "spearman_cpu_only_vs_sched_delay_p95", "value": e1b_payload["spearman_cpu_only_short_vs_sched_delay_p95"], "unit": "1", "provenance": "observed+derived"},
        ],
    )
    con.close()
    print(f"=== [Stage 4] ASI26 V3p + E1b batch COMPLETE in {e1b_payload['elapsed_s']}s ({len(v2_files)}/185 days) ===", flush=True)
    return e1b_payload


def main() -> None:
    apply_determinism()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["rclone", "oss"], default="rclone")
    ap.add_argument("--remote", type=str, default="example-remote:cluster-traces")
    ap.add_argument("--local-work", type=Path, default=Path("/content/local"))
    ap.add_argument("--local-results", type=Path, default=Path("/content/results/multitrace"))
    ap.add_argument("--remote-results", type=str, default="example-remote:cluster-traces/results_multitrace")
    ap.add_argument("--stages", type=str, default="xmaas26,philly,asi26_fast,asi26_rawpass")
    ap.add_argument("--max-raw-days", type=int, default=185)
    args = ap.parse_args()

    rem_res = args.remote_results.strip() or None
    if args.source == "oss":
        rem_res = None

    args.local_work.mkdir(parents=True, exist_ok=True)
    args.local_results.mkdir(parents=True, exist_ok=True)
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    repo_root = Path(__file__).resolve().parents[2]

    out: dict[str, Any] = {}
    if "xmaas26" in stages:
        out["xmaas26"] = run_xmaas26_stage(args.remote, args.local_work, args.local_results, rem_res, source=args.source)
    if "philly" in stages:
        out["philly"] = run_philly_stage(args.remote, args.local_work, args.local_results, rem_res, source=args.source)
    if "asi26_fast" in stages:
        out["asi26_fast"] = run_asi26_fast_derived_stage(args.remote, args.local_work, args.local_results, rem_res, repo_root, source=args.source)
    if "asi26_rawpass" in stages:
        out["asi26_rawpass"] = run_asi26_rawpass_and_e1b_stage(
            args.remote, args.local_work, args.local_results, rem_res, args.max_raw_days, source=args.source
        )

    agg = args.local_results / "_agg/colab_suite_summary.json"
    agg.parent.mkdir(parents=True, exist_ok=True)
    agg.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if rem_res:
        rclone_copy(str(agg), f"{rem_res}/_agg", transfers=2)
    print("=== ALL REQUESTED STAGES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
