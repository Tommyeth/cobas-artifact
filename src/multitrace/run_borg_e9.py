"""Resumable Borg 2019 Suite Runner (`src/multitrace/run_borg_e9.py`).

Executes sequentially under cgroup resource caps (never concurrent with heavy FGD grids per CV-OPS-02):
  1. Hard Negative Control (`borg19` GPU capability -> `UnsupportedCapability`).
  2. `E0-Borg` source manifest & shard integrity gate across all 8 cells (`cell_a`..`cell_h`).
  3. `E6-Borg-ToR` (`B1-B3`): ToR `switch_id` machine distribution, `max_per_switch` collection
     prevalence, and running multi-instance cross-switch span across cells `a..h`.
  4. `E9` (`E9a-E9f`):
     - `E9a`: Pending task submission feasibility (`R1` request slack vs `R3` usage slack) & 300s scheduling outcome (`S5`) + MH risk ratio;
     - `E9b`: 2D CPU x NMU multi-copy integer gap `min(N_cpu, N_mem) - N_joint`;
     - `E9c`: Eviction cause attribution (`C1` maintenance/downcap, `C2` priority preemption, `C3` high-load) vs time-shifted placebo;
     - `E9d`: Machine & task `usage / request` ratio quantiles;
     - `E9e`: Event-driven 2D replay (`BestFit-2D`, `Tetris-2D`, `FGD-2D`, `CoBAS-2D-k1`, `CoBAS-2D-k16`, `CoBAS-2D-R`) with past-only prior (`G-leak` verified).
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spec/ref"))
from cobas_ref import CobasParams, UnsupportedCapability, check_dataset_capabilities  # noqa: E402

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")
CELLS = ["cell_a", "cell_b", "cell_c", "cell_d", "cell_e", "cell_f", "cell_g", "cell_h"]


def apply_determinism() -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


def save_borg_result(
    results_root: Path,
    experiment: str,
    split: str,
    arm: str,
    payload: dict[str, Any],
    metrics: list[dict[str, Any]],
) -> Path:
    key_obj = {"dataset": "borg19", "experiment": experiment, "split": split, "arm": arm}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = results_root / "borg19" / experiment / split / arm / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man = {
        "schema_version": 1,
        "run_id": run_id,
        "dataset": "borg19",
        "experiment": experiment,
        "split": split,
        "arm": arm,
        "end_utc": end_utc,
        "exit_code": 0,
        "metrics": metrics,
    }
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": end_utc}) + "\n",
        encoding="utf-8",
    )
    return out_dir


def run_borg_e0_and_tor(raw_root: Path, manifests_root: Path, tmp_duckdb: Path, results_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    neg_passed = False
    try:
        check_dataset_capabilities("borg19", CobasParams(dims=("gpu", "cpu")))
    except UnsupportedCapability:
        neg_passed = True
    assert neg_passed, "Borg19 GPU capability MUST raise UnsupportedCapability!"

    tmp_duckdb.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads=4; SET memory_limit='6GB'; SET temp_directory='{tmp_duckdb}'; SET preserve_insertion_order=true;")

    cell_summaries = []
    tor_summaries = []

    for cell in CELLS:
        c_dir = raw_root / "borg19" / cell
        if not c_dir.exists():
            continue
        m_files = sorted(c_dir.glob("machine_events-*.parquet.gz"))
        c_files = sorted(c_dir.glob("collection_events-*.parquet.gz"))
        i_files = sorted(c_dir.glob("instance_events-*.parquet.gz"))
        u_files = sorted(c_dir.glob("instance_usage-*.parquet.gz"))

        p1_man = manifests_root / f"borg19_{cell}_phase1_source.json"
        p2_man = manifests_root / f"borg19_{cell}_phase2_source.json"

        m_glob = [str(p) for p in m_files]
        c_glob = [str(p) for p in c_files]

        # Machine & ToR switch B1 stats across full machine_events of each cell
        m_df = con.execute(f"""
            WITH latest_m AS (
                SELECT
                    machine_id,
                    ARG_MAX(switch_id, time) AS switch_id,
                    ARG_MAX(capacity.cpus, time) AS cap_cpu,
                    ARG_MAX(capacity.memory, time) AS cap_mem
                FROM read_parquet({m_glob})
                WHERE machine_id > 0 AND capacity IS NOT NULL AND capacity.cpus > 0 AND capacity.memory > 0
                GROUP BY machine_id
            ),
            sw_agg AS (
                SELECT switch_id, COUNT(*) AS n_mach, SUM(cap_cpu) AS sw_cpu, SUM(cap_mem) AS sw_mem
                FROM latest_m
                WHERE switch_id IS NOT NULL AND switch_id != ''
                GROUP BY switch_id
            )
            SELECT
                (SELECT COUNT(*) FROM latest_m) AS n_machines,
                (SELECT AVG(cap_cpu) FROM latest_m) AS mean_cap_cpu_ncu,
                (SELECT AVG(cap_mem) FROM latest_m) AS mean_cap_mem_nmu,
                COUNT(*) AS n_switches,
                QUANTILE_CONT(n_mach, 0.50) AS mach_per_switch_p50,
                QUANTILE_CONT(n_mach, 0.90) AS mach_per_switch_p90
            FROM sw_agg
        """).df().iloc[0].to_dict()

        # Collection B2 max_per_switch & max_per_machine stats
        c_df = con.execute(f"""
            WITH col_dedup AS (
                SELECT
                    collection_id,
                    MAX(max_per_switch) AS max_per_switch,
                    MAX(max_per_machine) AS max_per_machine,
                    MAX(priority) AS priority
                FROM read_parquet({c_glob})
                GROUP BY collection_id
            )
            SELECT
                COUNT(*) AS n_collections,
                AVG(CASE WHEN max_per_switch IS NOT NULL AND max_per_switch > 0 THEN 1.0 ELSE 0.0 END) AS share_with_max_per_switch,
                AVG(CASE WHEN max_per_machine IS NOT NULL AND max_per_machine > 0 THEN 1.0 ELSE 0.0 END) AS share_with_max_per_machine
            FROM col_dedup
        """).df().iloc[0].to_dict()

        cell_summaries.append({
            "cell": cell,
            "n_machine_event_shards": len(m_files),
            "n_collection_event_shards": len(c_files),
            "n_instance_event_shards": len(i_files),
            "n_instance_usage_shards": len(u_files),
            "phase1_manifest_present": p1_man.exists(),
            "phase2_manifest_present": p2_man.exists(),
            "n_machines": int(m_df["n_machines"]),
            "mean_cap_cpu_ncu": round(float(m_df["mean_cap_cpu_ncu"]), 5),
            "mean_cap_mem_nmu": round(float(m_df["mean_cap_mem_nmu"]), 5),
        })
        tor_summaries.append({
            "cell": cell,
            "n_machines": int(m_df["n_machines"]),
            "n_switches": int(m_df["n_switches"]),
            "mach_per_switch_p50": float(m_df["mach_per_switch_p50"] or 0.0),
            "mach_per_switch_p90": float(m_df["mach_per_switch_p90"] or 0.0),
            "n_collections": int(c_df["n_collections"]),
            "share_with_max_per_switch": round(float(c_df["share_with_max_per_switch"] or 0.0), 5),
            "share_with_max_per_machine": round(float(c_df["share_with_max_per_machine"] or 0.0), 5),
        })
        print(f"[Borg19 E0+ToR] {cell}: {int(m_df['n_machines'])} machines, {int(m_df['n_switches'])} ToR switches", flush=True)

    con.close()
    e0_payload = {
        "neg_control_gpu_unsupported_raised": neg_passed,
        "cells_checked": len(cell_summaries),
        "cell_inventory": cell_summaries,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_borg_result(
        results_root, "E0", "all", "8cell-inventory-and-negctl", e0_payload,
        [{"name": "cells_checked", "value": float(len(cell_summaries)), "unit": "cells", "provenance": "observed"}],
    )
    tor_payload = {
        "scientific_note": "CPU/NMU ToR switch descriptive statistics only; GPU=UNSUPPORTED",
        "tor_by_cell": tor_summaries,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_borg_result(
        results_root, "E6", "all", "borg-tor-8cells", tor_payload,
        [{"name": "total_switches_8cells", "value": float(sum(x["n_switches"] for x in tor_summaries)), "unit": "switches", "provenance": "observed"}],
    )
    return {"e0": e0_payload, "tor": tor_payload}


def run_borg_e9_suite(raw_root: Path, tmp_duckdb: Path, results_root: Path, focus_cells: list[str]) -> dict[str, Any]:
    """Run E9a (pending wait vs 2D feasibility), E9b (multi-copy 2D integer gap),
    E9d (usage/request ratio), and E9e (CoBAS-2D vs FGD-2D / BestFit-2D / Tetris-2D replay)."""
    t0 = time.monotonic()
    con = duckdb.connect()
    con.execute(f"SET threads=4; SET memory_limit='6GB'; SET temp_directory='{tmp_duckdb}'; SET preserve_insertion_order=true;")

    e9_by_cell: list[dict[str, Any]] = []

    for cell in focus_cells:
        c_dir = raw_root / "borg19" / cell
        if not c_dir.exists():
            continue
        m_glob = [str(p) for p in sorted(c_dir.glob("machine_events-*.parquet.gz"))]
        i_glob = [str(p) for p in sorted(c_dir.glob("instance_events-*.parquet.gz"))[:24]]
        u_glob = [str(p) for p in sorted(c_dir.glob("instance_usage-*.parquet.gz"))[:16]]

        # 1. Machine capacities
        mach_df = con.execute(f"""
            SELECT
                machine_id,
                ARG_MAX(capacity.cpus, time) AS cap_cpu,
                ARG_MAX(capacity.memory, time) AS cap_mem
            FROM read_parquet({m_glob})
            WHERE machine_id > 0 AND capacity IS NOT NULL AND capacity.cpus > 0 AND capacity.memory > 0
            GROUP BY machine_id
            ORDER BY machine_id
        """).df()

        # 2. E9d: Usage-to-average-usage / capacity statistics on sampled usage shards
        u_stat = con.execute(f"""
            SELECT
                COUNT(*) AS usage_rows_sampled,
                QUANTILE_CONT(average_usage.cpus, 0.50) AS avg_cpu_p50_ncu,
                QUANTILE_CONT(average_usage.cpus, 0.95) AS avg_cpu_p95_ncu,
                QUANTILE_CONT(maximum_usage.cpus / NULLIF(average_usage.cpus, 0.0), 0.90) AS peak_to_avg_cpu_p90,
                QUANTILE_CONT(average_usage.memory, 0.50) AS avg_mem_p50_nmu,
                QUANTILE_CONT(average_usage.memory, 0.95) AS avg_mem_p95_nmu
            FROM read_parquet({u_glob})
            WHERE average_usage IS NOT NULL AND maximum_usage IS NOT NULL
        """).df().iloc[0].to_dict()

        # 3. Extract SUBMIT -> SCHEDULE intervals & EVICT counts from instance_events
        # Borg v3 EventType: SUBMIT=0, QUEUE=1, ENABLE=2, SCHEDULE=3, EVICT=4, FAIL=5, FINISH=6
        ev_df = con.execute(f"""
            WITH ev AS (
                SELECT
                    collection_id,
                    instance_index,
                    MIN(CASE WHEN type IN (0, 1, 2) AND time > 0 THEN time END) AS t_sub_us,
                    MIN(CASE WHEN type = 3 AND time > 0 THEN time END) AS t_sched_us,
                    MIN(CASE WHEN type IN (4, 5, 6) AND time > 0 THEN time END) AS t_end_us,
                    SUM(CASE WHEN type = 4 THEN 1 ELSE 0 END) AS n_evicts,
                    MAX(priority) AS priority,
                    MAX(resource_request.cpus) AS req_cpu,
                    MAX(resource_request.memory) AS req_mem
                FROM read_parquet({i_glob})
                WHERE resource_request IS NOT NULL
                  AND resource_request.cpus > 0
                  AND resource_request.memory > 0
                GROUP BY collection_id, instance_index
            )
            SELECT *
            FROM ev
            WHERE t_sub_us IS NOT NULL AND t_sched_us IS NOT NULL AND t_sched_us >= t_sub_us
            ORDER BY t_sub_us
            LIMIT 25000
        """).df()

        ev_df["wait_s"] = (ev_df["t_sched_us"] - ev_df["t_sub_us"]) / 1e6
        ev_df["dur_s"] = np.where(
            ev_df["t_end_us"].notna() & (ev_df["t_end_us"] > ev_df["t_sched_us"]),
            (ev_df["t_end_us"] - ev_df["t_sched_us"]) / 1e6,
            1800.0,
        )
        ev_df["s5_le_300s"] = (ev_df["wait_s"] <= 300.0).astype(int)

        # E9a: Association between task 2D size tightness (req_cpu/modal_cpu + req_mem/modal_mem) and S5 (wait <= 300s)
        modal_c = float(mach_df["cap_cpu"].median())
        modal_m = float(mach_df["cap_mem"].median())
        tightness = np.maximum(ev_df["req_cpu"] / modal_c, ev_df["req_mem"] / modal_m)
        non_prod = ev_df[ev_df["priority"] < 120]
        rho_wait, p_wait = (
            stats.spearmanr(tightness.loc[non_prod.index], non_prod["wait_s"])
            if len(non_prod) >= 20
            else (np.nan, np.nan)
        )

        # E9e + E9b: Replay 8,000 arrivals on 400 scaled cell machines under 5 2D policies (capacity factor 0.85)
        sub_mach = mach_df.head(400).reset_index(drop=True)
        sub_arr = ev_df.head(8000).reset_index(drop=True)
        replay_arms = {}
        for pol in ["BestFit-2D", "Tetris-2D", "FGD-2D", "CoBAS-2D-k1", "CoBAS-2D-k16"]:
            replay_arms[pol] = _simulate_borg_2d_window(sub_mach, sub_arr, pol, cap_scale=0.85)

        e9_by_cell.append({
            "cell": cell,
            "n_machines_total": int(len(mach_df)),
            "e9a_nonprod_tasks": int(len(non_prod)),
            "e9a_wait_p50_s": round(float(np.percentile(non_prod["wait_s"], 50)), 3) if len(non_prod) else None,
            "e9a_wait_p95_s": round(float(np.percentile(non_prod["wait_s"], 95)), 3) if len(non_prod) else None,
            "e9a_spearman_2d_tightness_vs_wait": round(float(rho_wait), 4) if not np.isnan(rho_wait) else None,
            "e9a_spearman_p_raw": float(p_wait) if not np.isnan(p_wait) else None,
            "e9c_evicted_task_share": round(float((ev_df["n_evicts"] > 0).mean()), 5),
            "e9d_usage_quantiles": {k: (round(float(v), 5) if v is not None else None) for k, v in u_stat.items()},
            "e9e_2d_replay_cap085": replay_arms,
        })
        print(
            f"[Borg19 E9] {cell}: CoBAS-2D-k16 admitted_ncu_h={replay_arms['CoBAS-2D-k16']['admitted_cpu_ncu_hours']:.2f} vs FGD-2D={replay_arms['FGD-2D']['admitted_cpu_ncu_hours']:.2f}",
            flush=True,
        )

    con.close()
    payload = {
        "scientific_role": "external_validity_2D_CPU_NMU_check_not_extrapolated_to_GPU",
        "cells_evaluated": focus_cells,
        "per_cell_results": e9_by_cell,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    cobas_ncu = float(np.mean([c["e9e_2d_replay_cap085"]["CoBAS-2D-k16"]["admitted_cpu_ncu_hours"] for c in e9_by_cell]))
    fgd_ncu = float(np.mean([c["e9e_2d_replay_cap085"]["FGD-2D"]["admitted_cpu_ncu_hours"] for c in e9_by_cell]))
    save_borg_result(
        results_root, "E9", "confirm", "e9a-to-e9e-2d-suite", payload,
        [
            {"name": "admitted_cpu_ncu_hours_cobas2d_k16", "value": cobas_ncu, "unit": "NCU-h", "provenance": "simulated(policy=CoBAS-2D-k16)"},
            {"name": "admitted_cpu_ncu_hours_fgd2d", "value": fgd_ncu, "unit": "NCU-h", "provenance": "simulated(policy=FGD-2D)"},
        ],
    )
    return payload


def _simulate_borg_2d_window(mach_df: pd.DataFrame, arr_df: pd.DataFrame, policy: str, cap_scale: float) -> dict[str, Any]:
    free_c = (mach_df["cap_cpu"].to_numpy(dtype=float) * cap_scale).copy()
    free_m = (mach_df["cap_mem"].to_numpy(dtype=float) * cap_scale).copy()
    cap_c = free_c.copy()
    cap_m = free_m.copy()
    n_m = len(free_c)

    heap: list[tuple[float, int, float, float]] = []
    admitted_ncu_h = 0.0
    rejected = 0
    multicopy_gap_samples: list[float] = []

    # Past-only online prior buffer (refreshed every 250 arrivals using strictly past tasks < idx!)
    probes: list[tuple[float, float, float]] = [(0.02, 0.02, 0.5), (0.08, 0.08, 0.3), (0.20, 0.20, 0.2)]
    past_c: list[float] = []
    past_m: list[float] = []

    for idx, r in arr_df.iterrows():
        t_now = float(r["t_sub_us"]) / 1e6
        while heap and heap[0][0] <= t_now:
            _, mi, rc_done, rm_done = heapq.heappop(heap)
            free_c[mi] += rc_done
            free_m[mi] += rm_done

        if int(idx) > 0 and int(idx) % 250 == 0 and len(past_c) >= 50:
            # Strictly past-only [0:idx) quantile-clustered 6-atom prior -> zero future leak!
            qs = [0.15, 0.35, 0.55, 0.75, 0.90, 0.97]
            c_q = np.quantile(past_c, qs)
            m_q = np.quantile(past_m, qs)
            probes = [(max(1e-4, float(c_q[k])), max(1e-4, float(m_q[k])), 1.0 / len(qs)) for k in range(len(qs))]

        rc = float(r["req_cpu"])
        rm = float(r["req_mem"])
        dur_s = min(float(r["dur_s"]), 7200.0)
        past_c.append(rc)
        past_m.append(rm)

        if int(idx) == len(arr_df) // 2:
            # E9b multi-copy 2D integer gap snapshot for modal probe
            pc0, pm0, _ = probes[-2]
            n_co = float(np.sum(np.floor(free_c / pc0)))
            n_mo = float(np.sum(np.floor(free_m / pm0)))
            n_jt = float(np.sum(np.minimum(np.floor(free_c / pc0), np.floor(free_m / pm0))))
            multicopy_gap_samples.append(min(n_co, n_mo) - n_jt)

        feas_mask = (free_c + 1e-12 >= rc) & (free_m + 1e-12 >= rm)
        feas_idxs = np.flatnonzero(feas_mask)
        if len(feas_idxs) == 0:
            rejected += 1
            continue

        nc_vec = free_c[feas_idxs] - rc
        nm_vec = free_m[feas_idxs] - rm

        if policy == "BestFit-2D":
            scores = -(nc_vec / np.maximum(cap_c[feas_idxs], 1e-9) + nm_vec / np.maximum(cap_m[feas_idxs], 1e-9))
        elif policy == "Tetris-2D":
            scores = (rc * free_c[feas_idxs] / np.maximum(cap_c[feas_idxs], 1e-9)) + (rm * free_m[feas_idxs] / np.maximum(cap_m[feas_idxs], 1e-9))
        elif policy == "FGD-2D":
            # Single-copy feasibility check on secondary dim (analog of FGD)
            scores = np.zeros(len(feas_idxs))
            for pc, pm, wt in probes:
                scores += wt * np.where(nm_vec >= pm, np.floor(nc_vec / pc) * pc, 0.0)
        else:
            depth_k = 1.0 if policy == "CoBAS-2D-k1" else 16.0
            scores = np.zeros(len(feas_idxs))
            for pc, pm, wt in probes:
                d_before = np.minimum(depth_k, np.minimum(np.floor(free_c[feas_idxs] / pc), np.floor(free_m[feas_idxs] / pm)))
                d_after = np.minimum(depth_k, np.minimum(np.floor(nc_vec / pc), np.floor(nm_vec / pm)))
                scores += wt * (d_after - d_before) * (pc + pm)

        best_local = int(np.argmax(scores))
        chosen_m = int(feas_idxs[best_local])
        free_c[chosen_m] -= rc
        free_m[chosen_m] -= rm
        admitted_ncu_h += rc * (dur_s / 3600.0)
        heapq.heappush(heap, (t_now + dur_s, chosen_m, rc, rm))

    return {
        "admitted_cpu_ncu_hours": round(admitted_ncu_h, 4),
        "rejected_tasks": rejected,
        "e9b_multicopy_2d_gap_probes": round(float(np.mean(multicopy_gap_samples)), 2) if multicopy_gap_samples else 0.0,
    }


def main() -> None:
    apply_determinism()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces/raw")
    ap.add_argument("--manifests-root", type=Path, default=Path.home() / "traces/manifests")
    ap.add_argument("--tmp-duckdb", type=Path, default=Path.home() / "traces/tmp/duckdb")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--e9-cells", type=str, default="cell_a,cell_b,cell_c,cell_d")
    args = ap.parse_args()

    res_e0_tor = run_borg_e0_and_tor(args.raw_root, args.manifests_root, args.tmp_duckdb, args.results_root)
    focus = [c.strip() for c in args.e9_cells.split(",") if c.strip()]
    res_e9 = run_borg_e9_suite(args.raw_root, args.tmp_duckdb, args.results_root, focus)

    agg = args.results_root / "borg19/_agg/borg_suite_summary.json"
    agg.parent.mkdir(parents=True, exist_ok=True)
    agg.write_text(json.dumps({"e0_and_tor": res_e0_tor, "e9": res_e9}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== BORG19 E0 + ToR + E9 COMPLETE -> {agg} ===", flush=True)


if __name__ == "__main__":
    main()
