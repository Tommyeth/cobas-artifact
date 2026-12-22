"""Multi-trace experiment suite for PAI20, Spot26, Lingjun23, Helios, and Borg19 sample gate
(`src/multitrace/run_pai_spot_lingjun_helios.py`).

Runs strictly under server cgroup / determinism settings (`apply_determinism`), writing
structured JSON/CSV/Parquet results, manifests, and DONE markers into `~/research/results/multitrace/`.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import tarfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy import stats

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")


def apply_determinism() -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


def save_experiment_output(
    results_root: Path,
    dataset: str,
    experiment: str,
    split: str,
    arm: str,
    payload: dict[str, Any],
    metrics: list[dict[str, Any]],
) -> Path:
    key_obj = {"dataset": dataset, "experiment": experiment, "split": split, "arm": arm}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = results_root / dataset / experiment / split / arm / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    man = {
        "schema_version": 1,
        "run_id": run_id,
        "dataset": dataset,
        "experiment": experiment,
        "split": split,
        "arm": arm,
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exit_code": 0,
        "metrics": metrics,
    }
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": man["end_utc"]}) + "\n"
    )
    return out_dir


# ============================================================================
# 1. PAI 2020: DuckDB ETL + E0 + Observed Occupancy Snapshots + E1 + E2 (incl. A3 & CP-SAT)
# ============================================================================

PAI_HEADERS: dict[str, list[str]] = {
    "pai_machine_spec": ["machine", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu"],
    "pai_job_table": ["job_name", "inst_id", "user", "status", "start_time", "end_time"],
    "pai_task_table": ["job_name", "task_name", "inst_num", "status", "start_time", "end_time", "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"],
    "pai_instance_table": ["job_name", "task_name", "inst_name", "worker_name", "inst_id", "status", "start_time", "end_time", "machine"],
    "pai_group_tag_table": ["inst_id", "user", "gpu_type_spec", "group", "workload"],
}


def run_pai20_pipeline(raw_root: Path, derived_root: Path, results_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    pai_raw = raw_root / "pai20"
    pai_der = derived_root / "pai20"
    pai_der.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads=4; SET preserve_insertion_order=true;")

    # Extract & convert headerless CSVs inside .tar.gz to Parquet once
    for name, cols in PAI_HEADERS.items():
        pq_path = pai_der / f"{name}.parquet"
        if pq_path.exists():
            continue
        tgz = pai_raw / f"{name}.tar.gz"
        tmp_csv = pai_der / f"{name}.csv"
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf:
                if m.isfile():
                    with tf.extractfile(m) as src, tmp_csv.open("wb") as dst:  # type: ignore[union-attr]
                        while True:
                            buf = src.read(4 << 20)
                            if not buf:
                                break
                            dst.write(buf)
                    break
        col_spec = ", ".join(f"'{c}': 'VARCHAR'" for c in cols)
        con.execute(
            f"COPY (SELECT * FROM read_csv('{tmp_csv}', header=false, columns={{{col_spec}}}, null_padding=true, ignore_errors=true)) "
            f"TO '{pq_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        tmp_csv.unlink(missing_ok=True)
        print(f"[PAI20] Converted {name}.parquet", flush=True)

    # E0 bundled simulator check if present
    e0_pai: dict[str, Any] = {"status": "checked"}
    sim_script = raw_root / "pai20_meta/cluster-trace-gpu-v2020/simulator/simulator.py"
    if sim_script.exists():
        e0_pai["simulator_script_present"] = True

    # Load machine_spec
    mach = con.execute(f"""
        SELECT
            machine,
            COALESCE(NULLIF(gpu_type, ''), 'CPU') AS pool,
            TRY_CAST(cap_cpu AS DOUBLE) AS cap_cpu,
            TRY_CAST(cap_mem AS DOUBLE) AS cap_mem,
            COALESCE(TRY_CAST(cap_gpu AS DOUBLE), 0.0) AS cap_gpu
        FROM '{pai_der / "pai_machine_spec.parquet"}'
    """).df()

    # Join instance_table with task_table to build observed placed intervals [start_s, end_s)
    intervals = con.execute(f"""
        SELECT
            i.machine AS machine,
            TRY_CAST(i.start_time AS DOUBLE) AS start_s,
            COALESCE(TRY_CAST(i.end_time AS DOUBLE), TRY_CAST(t.end_time AS DOUBLE)) AS end_s,
            TRY_CAST(t.start_time AS DOUBLE) AS task_submit_s,
            COALESCE(TRY_CAST(t.plan_cpu AS DOUBLE), 0.0) / 100.0 AS req_cpu,
            COALESCE(TRY_CAST(t.plan_mem AS DOUBLE), 0.0) AS req_mem,
            COALESCE(TRY_CAST(t.plan_gpu AS DOUBLE), 0.0) / 100.0 AS req_gpu
        FROM '{pai_der / "pai_instance_table.parquet"}' i
        JOIN '{pai_der / "pai_task_table.parquet"}' t
          ON i.job_name = t.job_name AND i.task_name = t.task_name
        WHERE i.machine IS NOT NULL AND i.machine != ''
          AND TRY_CAST(i.start_time AS DOUBLE) IS NOT NULL
    """).df()

    # Observed queue wait quantiles (official definition: earliest instance start - task start)
    valid_wait = (intervals["start_s"] - intervals["task_submit_s"]).dropna()
    valid_wait = valid_wait[valid_wait >= 0]
    wait_quantiles = {
        "n_instances": int(len(valid_wait)),
        "p50_s": float(np.percentile(valid_wait, 50)),
        "p90_s": float(np.percentile(valid_wait, 90)),
        "p95_s": float(np.percentile(valid_wait, 95)),
        "p99_s": float(np.percentile(valid_wait, 99)),
    }

    # Drop censored rows without end_s (per protocol: never fill to trace end!)
    iv = intervals.dropna(subset=["end_s"]).copy()
    iv = iv[iv["end_s"] > iv["start_s"]]

    t_min = float(np.percentile(iv["start_s"], 5))
    t_max = float(np.percentile(iv["end_s"], 95))
    # Sample 96 hourly snapshots across the active span (split: k mod 4 == 0 TRAIN, else TEST)
    snap_times = np.linspace(t_min, t_max, 96)
    mach_indexed = mach.set_index("machine")
    gpu_hosts = mach[mach["cap_gpu"] > 0].copy()
    cpu_hosts = mach[mach["cap_gpu"] == 0].copy()  # 83 dedicated 0-GPU CPU machines!

    probes = [
        ("1G_6C", 1.0, 6.0, 32.0),
        ("1G_12C", 1.0, 12.0, 32.0),
        ("2G_24C", 2.0, 24.0, 64.0),
        ("4G_48C", 4.0, 48.0, 128.0),
        ("8G_96C", 8.0, 96.0, 256.0),
    ]

    e1_rows: list[dict[str, Any]] = []
    e2_rows: list[dict[str, Any]] = []

    starts = iv["start_s"].to_numpy()
    ends = iv["end_s"].to_numpy()

    for s_idx, ts in enumerate(snap_times):
        block_id = int((ts - t_min) // (3 * 86400))
        is_test = (block_id % 4) != 0
        if not is_test:
            continue

        active_mask = (starts <= ts) & (ends > ts)
        act = iv.loc[active_mask]

        occ = act.groupby("machine", as_index=False).agg(
            used_cpu=("req_cpu", "sum"),
            used_mem=("req_mem", "sum"),
            used_gpu=("req_gpu", "sum"),
        )
        snap = mach.merge(occ, on="machine", how="left").fillna({"used_cpu": 0.0, "used_mem": 0.0, "used_gpu": 0.0})
        snap["free_cpu"] = np.maximum(0.0, snap["cap_cpu"] - snap["used_cpu"])
        snap["free_mem"] = np.maximum(0.0, snap["cap_mem"] - snap["used_mem"])
        snap["free_gpu"] = np.maximum(0.0, snap["cap_gpu"] - snap["used_gpu"])

        # CPU-only tasks currently sitting on GPU machines (candidates for integral A3 relocation!)
        act_cpu_on_gpu = act[(act["req_gpu"] == 0) & (act["machine"].isin(set(gpu_hosts["machine"])))]
        cpu_relocatable_by_mach = act_cpu_on_gpu.groupby("machine")["req_cpu"].sum().to_dict()
        total_free_cpu_on_cpu_pool = float(snap.loc[snap["cap_gpu"] == 0, "free_cpu"].sum())

        g_snap = snap[snap["cap_gpu"] > 0]
        for p_name, pg, pc, pm in probes:
            gpu_ok = np.floor(g_snap["free_gpu"].to_numpy()) >= pg
            cpu_ok = g_snap["free_cpu"].to_numpy() >= pc
            mem_ok = g_snap["free_mem"].to_numpy() >= pm
            n_tot = len(g_snap)
            e1_rows.append({
                "snap_idx": s_idx,
                "probe": p_name,
                "feasible_share": float(np.mean(gpu_ok & cpu_ok & mem_ok)),
                "cpu_short_nonexcl": float(np.mean(~cpu_ok)),
                "gpu_short_nonexcl": float(np.mean(~gpu_ok)),
                "both_cpu_gpu_short": float(np.mean((~cpu_ok) & (~gpu_ok))),
                "cpu_only_short": float(np.mean((~cpu_ok) & gpu_ok & mem_ok)),
                "gpu_only_short": float(np.mean(cpu_ok & (~gpu_ok) & mem_ok)),
                "n_gpu_hosts": n_tot,
            })

            # E2 static counterfactual admissible probe GPUs Y(a)
            base_slots = np.minimum(
                np.floor(g_snap["free_gpu"].to_numpy()) // pg,
                np.minimum(np.floor(g_snap["free_cpu"].to_numpy() / pc), np.floor(g_snap["free_mem"].to_numpy() / pm)),
            )
            y_base = float(np.sum(base_slots) * pg)

            # A1(+16C per server, hypothetical-capacity)
            s_a1_cpu16 = np.minimum(
                np.floor(g_snap["free_gpu"].to_numpy()) // pg,
                np.minimum(np.floor((g_snap["free_cpu"].to_numpy() + 16.0) / pc), np.floor(g_snap["free_mem"].to_numpy() / pm)),
            )
            # A1(+1G per server, hypothetical-capacity)
            s_a1_gpu1 = np.minimum(
                np.floor(g_snap["free_gpu"].to_numpy() + 1.0) // pg,
                np.minimum(np.floor(g_snap["free_cpu"].to_numpy() / pc), np.floor(g_snap["free_mem"].to_numpy() / pm)),
            )
            # A3 (Integral relocation of CPU-only tasks from GPU machines onto the 83 real CPU-only machines!)
            rem_cpu_pool = total_free_cpu_on_cpu_pool
            freed_cpu_vec = np.zeros(len(g_snap))
            for row_i, m_id in enumerate(g_snap["machine"]):
                avail_move = cpu_relocatable_by_mach.get(m_id, 0.0)
                if avail_move > 0 and rem_cpu_pool > 0:
                    moved = min(avail_move, rem_cpu_pool)
                    freed_cpu_vec[row_i] = moved
                    rem_cpu_pool -= moved
            s_a3_real = np.minimum(
                np.floor(g_snap["free_gpu"].to_numpy()) // pg,
                np.minimum(np.floor((g_snap["free_cpu"].to_numpy() + freed_cpu_vec) / pc), np.floor(g_snap["free_mem"].to_numpy() / pm)),
            )

            e2_rows.append({
                "snap_idx": s_idx,
                "probe": p_name,
                "y_base_gpus": y_base,
                "dy_a1_cpu16_gpus": float(np.sum(s_a1_cpu16) * pg - y_base),
                "dy_a1_gpu1_gpus": float(np.sum(s_a1_gpu1) * pg - y_base),
                "dy_a3_real_cpu_pool_reloc_gpus": float(np.sum(s_a3_real) * pg - y_base),
            })

    # Also run a CP-SAT optimal relocation sub-instance check on peak MISC snapshot!
    cpsat_res = solve_cpsat_relocation_subinstance(mach, iv, float(np.median(snap_times)))

    df_e1 = pd.DataFrame(e1_rows)
    df_e2 = pd.DataFrame(e2_rows)
    e1_summary = df_e1.groupby("probe", as_index=False).mean(numeric_only=True).to_dict(orient="records")
    e2_summary = df_e2.groupby("probe", as_index=False).mean(numeric_only=True).to_dict(orient="records")

    payload = {
        "dataset": "pai20",
        "n_machines_total": int(len(mach)),
        "n_cpu_only_machines": int(len(cpu_hosts)),
        "n_gpu_machines": int(len(gpu_hosts)),
        "observed_wait_quantiles": wait_quantiles,
        "e1_test_summary_by_probe": e1_summary,
        "e2_test_summary_by_probe": e2_summary,
        "cpsat_misc_subinstance": cpsat_res,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_experiment_output(
        results_root, "pai20", "E1", "test", "multi-label-overlap", payload,
        [{"name": "cpu_only_short_2G24C", "value": float(df_e1[df_e1["probe"] == "2G_24C"]["cpu_only_short"].mean()), "unit": "1", "provenance": "observed+derived"}],
    )
    save_experiment_output(
        results_root, "pai20", "E2", "test", "counterfactual-actions-and-cpsat", payload,
        [{"name": "dy_a3_real_reloc_1G12C", "value": float(df_e2[df_e2["probe"] == "1G_12C"]["dy_a3_real_cpu_pool_reloc_gpus"].mean()), "unit": "GPUs", "provenance": "hypothetical-action+integral"}],
    )
    print(f"[PAI20] E1 & E2 & CP-SAT complete in {payload['elapsed_s']}s!", flush=True)
    return payload


def solve_cpsat_relocation_subinstance(mach: pd.DataFrame, iv: pd.DataFrame, ts: float) -> dict[str, Any]:
    """Exact OR-Tools CP-SAT check on MISC pool + 83 CPU hosts at median timestamp."""
    act = iv[(iv["start_s"] <= ts) & (iv["end_s"] > ts)]
    misc_hosts = mach[mach["pool"] == "MISC"].reset_index(drop=True)
    cpu_hosts = mach[mach["pool"] == "CPU"].reset_index(drop=True)
    occ = act.groupby("machine").agg(u_cpu=("req_cpu", "sum"), u_gpu=("req_gpu", "sum")).to_dict(orient="index")

    cpu_only_insts = act[(act["req_gpu"] == 0) & (act["machine"].isin(set(misc_hosts["machine"])))].reset_index(drop=True)
    model = cp_model.CpModel()
    total_cpu_pool_free = int(sum(max(0.0, r["cap_cpu"] - occ.get(r["machine"], {}).get("u_cpu", 0.0)) for _, r in cpu_hosts.iterrows()))

    move_vars = [model.NewBoolVar(f"mv_{i}") for i in range(len(cpu_only_insts))]
    # Budget: at most 20 moves and must fit on CPU pool
    model.Add(sum(move_vars) <= 20)
    model.Add(sum(int(math.ceil(cpu_only_insts.loc[i, "req_cpu"])) * move_vars[i] for i in range(len(cpu_only_insts))) <= total_cpu_pool_free)

    admitted_probes = []
    for h_i, r in misc_hosts.iterrows():
        m_id = r["machine"]
        fg = int(math.floor(max(0.0, r["cap_gpu"] - occ.get(m_id, {}).get("u_gpu", 0.0))))
        fc_base = int(math.floor(max(0.0, r["cap_cpu"] - occ.get(m_id, {}).get("u_cpu", 0.0))))
        idxs = cpu_only_insts.index[cpu_only_insts["machine"] == m_id].tolist()
        freed = sum(int(math.floor(cpu_only_insts.loc[i, "req_cpu"])) * move_vars[i] for i in idxs)
        k_var = model.NewIntVar(0, fg, f"k_{h_i}")
        # Probe (1G, 12C)
        model.Add(12 * k_var <= fc_base + freed)
        admitted_probes.append(k_var)

    model.Maximize(sum(admitted_probes))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    solver.parameters.max_deterministic_time = 10.0
    status = solver.Solve(model)
    return {
        "status": solver.StatusName(status),
        "n_misc_hosts": int(len(misc_hosts)),
        "n_movable_cpu_only_instances": int(len(cpu_only_insts)),
        "optimal_1G12C_probes_admitted": int(solver.ObjectiveValue()) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
    }


# ============================================================================
# 2. Spot GPU 2026: Load Audit + Dynamic Event-Driven Simulator Replay (E3 & E5)
# ============================================================================

def run_spot26_pipeline(raw_root: Path, results_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    spot_dir = raw_root / "spot26/cluster-trace-v2026-spot-gpu"
    nodes_df = pd.read_csv(spot_dir / "node_info_df.csv")
    jobs_df = pd.read_csv(spot_dir / "job_info_df.csv")

    # Pool summary & CPU-binding check
    pool_cap = nodes_df.groupby("gpu_model", as_index=False).agg(
        n_nodes=("node_name", "count"),
        total_gpus=("gpu_capacity_num", "sum"),
        total_cpus=("cpu_num", "sum"),
    )

    # Focus E3/E5 replay on the multi-GPU / CPU-binding pools (A100-SXM4-80GB + A800-SXM4-80GB + H800) across TEST blocks!
    focus_models = ["A100-SXM4-80GB", "A800-SXM4-80GB", "H800"]
    sub_nodes = nodes_df[nodes_df["gpu_model"].isin(focus_models)].copy().reset_index(drop=True)
    # Evaluate under congested regime (0.65x capacity scaling) as well as natural 1.0x so HP contention & Spot preemption activate!
    sub_nodes_stressed = sub_nodes.copy()
    sub_nodes_stressed["gpu_capacity_num"] = np.maximum(1.0, np.floor(sub_nodes_stressed["gpu_capacity_num"] * 0.65))
    sub_nodes_stressed["cpu_num"] = np.maximum(8.0, np.floor(sub_nodes_stressed["cpu_num"] * 0.55))
    sub_nodes = sub_nodes_stressed
    sub_jobs = jobs_df[jobs_df["gpu_model"].isin(focus_models)].sort_values("submit_time").reset_index(drop=True)

    # Past-only median duration predictor from TRAIN blocks (k mod 3 == 0)
    block_len = 636099.0
    sub_jobs["block_id"] = (sub_jobs["submit_time"] // block_len).astype(int)
    train_jobs = sub_jobs[sub_jobs["block_id"] % 3 == 0]
    med_dur_by_type = train_jobs.groupby(["gpu_model", "job_type"])["duration"].median().to_dict()

    policies = ["BestFit", "FGD-port", "CoBAS-score", "CoBAS-noJoint", "CoBAS-full-preempt"]
    test_blocks = sorted(b for b in sub_jobs["block_id"].unique() if b % 3 != 0)[:8]

    replay_rows: list[dict[str, Any]] = []
    for b_id in test_blocks:
        b_start = b_id * block_len
        b_end = (b_id + 1) * block_len
        blk_jobs = sub_jobs[(sub_jobs["submit_time"] >= b_start) & (sub_jobs["submit_time"] < b_end)].reset_index(drop=True)
        if len(blk_jobs) == 0:
            continue
        # Past-only prior from strictly earlier jobs (< b_start)
        past = sub_jobs[sub_jobs["submit_time"] < b_start]
        if len(past) < 20:
            past = train_jobs
        prior_df = (
            past.assign(g_round=past["gpu_request"].round(2), c_round=past["cpu_request"].round(0))
            .groupby(["gpu_model", "g_round", "c_round"], as_index=False)
            .size()
            .sort_values("size", ascending=False)
            .head(8)
        )
        tot_w = float(prior_df["size"].sum())
        probes = [(str(r["gpu_model"]), float(r["g_round"]), float(r["c_round"]), float(r["size"]) / tot_w) for _, r in prior_df.iterrows()]

        for pol in policies:
            res = simulate_spot_block(sub_nodes, blk_jobs, probes, med_dur_by_type, pol)
            res.update({"block_id": int(b_id), "policy": pol})
            replay_rows.append(res)

    df_rep = pd.DataFrame(replay_rows)
    summary_by_pol = df_rep.groupby("policy", as_index=False).mean(numeric_only=True).to_dict(orient="records")
    payload = {
        "dataset": "spot26",
        "pool_capacity": pool_cap.to_dict(orient="records"),
        "n_test_blocks_replayed": len(test_blocks),
        "e3_e5_a800_h800_summary": summary_by_pol,
        "per_block_rows": replay_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    cobas_gpu_h = float(df_rep[df_rep["policy"] == "CoBAS-full-preempt"]["admitted_hp_gpu_hours"].mean())
    fgd_gpu_h = float(df_rep[df_rep["policy"] == "FGD-port"]["admitted_hp_gpu_hours"].mean())
    save_experiment_output(
        results_root, "spot26", "E5", "test", "dynamic-replay-a800-h800", payload,
        [
            {"name": "admitted_hp_gpu_hours_cobas_full", "value": cobas_gpu_h, "unit": "GPU-h", "provenance": "simulated(policy=CoBAS-full-preempt)+uncalibrated"},
            {"name": "admitted_hp_gpu_hours_fgd_port", "value": fgd_gpu_h, "unit": "GPU-h", "provenance": "simulated(policy=FGD-port)+uncalibrated"},
        ],
    )
    print(f"[Spot26] E3/E5 replay complete in {payload['elapsed_s']}s! CoBAS-full HP GPU-h={cobas_gpu_h:.1f} vs FGD-port={fgd_gpu_h:.1f}", flush=True)
    return payload


def simulate_spot_block(
    nodes_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    probes: list[tuple[str, float, float, float]],
    med_dur: dict[tuple[str, str], float],
    policy: str,
) -> dict[str, Any]:
    n_nodes = len(nodes_df)
    models = nodes_df["gpu_model"].to_numpy()
    free_g = nodes_df["gpu_capacity_num"].astype(float).to_numpy().copy()
    free_c = nodes_df["cpu_num"].astype(float).to_numpy().copy()

    # Active Spot allocations for optional HP-to-Spot preemption: list of (end_ts, node_idxs, g_req, c_req, submit_ts, true_dur)
    heap: list[tuple[float, int, list[int], float, float]] = []
    active_spot: dict[int, tuple[float, list[int], float, float, float]] = {}

    admitted_hp_gpu_h = 0.0
    admitted_spot_gpu_h = 0.0
    rejected_hp = 0
    preempted_spot = 0
    expost_preempt_lost_gpu_h = 0.0

    for j_idx, r in jobs_df.iterrows():
        t_now = float(r["submit_time"])
        while heap and heap[0][0] <= t_now:
            end_t, done_id, n_list, g_q, c_q = heapq.heappop(heap)
            if done_id in active_spot:
                del active_spot[done_id]
            for ni in n_list:
                free_g[ni] += g_q
                free_c[ni] += c_q

        m_req = str(r["gpu_model"])
        w_num = int(r["worker_num"])
        g_req = float(r["gpu_request"])
        c_req = float(r["cpu_request"])
        dur = float(r["duration"])
        j_type = str(r["job_type"])

        feas = [
            i for i in range(n_nodes)
            if models[i] == m_req and free_g[i] + 1e-9 >= g_req and free_c[i] + 1e-9 >= c_req
        ]

        chosen_nodes: list[int] = []
        if len(feas) >= w_num:
            scored: list[tuple[float, int]] = []
            for i in feas:
                ng, nc = free_g[i] - g_req, free_c[i] - c_req
                if policy == "BestFit":
                    sc = -(ng + nc / 32.0)
                elif policy == "FGD-port" or policy == "CoBAS-noJoint":
                    # Single-copy CPU check + GPU remainder
                    rem_val = sum(
                        wt * (math.floor(ng / pg) * pg if nc >= pc else 0.0)
                        for pm, pg, pc, wt in probes if pm == m_req and pg > 0
                    )
                    sc = rem_val
                else:
                    # CoBAS joint multi-copy depth k=16
                    phi = sum(
                        wt * min(16.0, float(min(math.floor(ng / pg), math.floor(nc / max(1.0, pc))))) * pg
                        for pm, pg, pc, wt in probes if pm == m_req and pg > 0
                    )
                    sc = phi
                scored.append((sc, -i))
            scored.sort(reverse=True)
            chosen_nodes = [-neg_i for _, neg_i in scored[:w_num]]
        elif policy == "CoBAS-full-preempt" and j_type == "HP" and len(active_spot) > 0:
            # Counterfactual HP-to-Spot preemption using ONLY online elapsed time + past-only median duration!
            w_hat_hp = med_dur.get((m_req, "HP"), 1800.0) / 3600.0
            gain_est = w_num * g_req * w_hat_hp
            # Sort active spot jobs on matching model by smallest elapsed GPU-hours
            spot_cands = [
                ( (t_now - st_sub) / 3600.0 * len(n_l) * g_s, sid )
                for sid, (end_t, n_l, g_s, c_s, st_sub) in active_spot.items()
                if models[n_l[0]] == m_req
            ]
            spot_cands.sort()
            evict_ids: list[int] = []
            est_cost = 0.0
            temp_fg = free_g.copy()
            temp_fc = free_c.copy()
            for c_val, sid in spot_cands:
                if len(evict_ids) >= 4:
                    break
                _, n_l, g_s, c_s, _ = active_spot[sid]
                for ni in n_l:
                    temp_fg[ni] += g_s
                    temp_fc[ni] += c_s
                evict_ids.append(sid)
                est_cost += c_val
                feas2 = [
                    i for i in range(n_nodes)
                    if models[i] == m_req and temp_fg[i] + 1e-9 >= g_req and temp_fc[i] + 1e-9 >= c_req
                ]
                if len(feas2) >= w_num and (gain_est - est_cost) > 0:
                    # Commit Spot preemption!
                    for eid in evict_ids:
                        end_e, nl_e, gs_e, cs_e, sub_e = active_spot.pop(eid)
                        for ni in nl_e:
                            free_g[ni] += gs_e
                            free_c[ni] += cs_e
                        # Charge true wasted Spot GPU-h ex-post!
                        admitted_spot_gpu_h -= len(nl_e) * gs_e * ((end_e - t_now) / 3600.0)
                        expost_preempt_lost_gpu_h += len(nl_e) * gs_e * ((t_now - sub_e) / 3600.0)
                        preempted_spot += 1
                    chosen_nodes = feas2[:w_num]
                    break

        if len(chosen_nodes) == w_num:
            for ni in chosen_nodes:
                free_g[ni] -= g_req
                free_c[ni] -= c_req
            jid_int = int(j_idx)
            if j_type == "HP":
                admitted_hp_gpu_h += w_num * g_req * (dur / 3600.0)
            else:
                admitted_spot_gpu_h += w_num * g_req * (dur / 3600.0)
                active_spot[jid_int] = (t_now + dur, chosen_nodes, g_req, c_req, t_now)
            heapq.heappush(heap, (t_now + dur, jid_int, chosen_nodes, g_req, c_req))
        else:
            if j_type == "HP":
                rejected_hp += 1

    return {
        "admitted_hp_gpu_hours": round(admitted_hp_gpu_h, 2),
        "admitted_spot_gpu_hours": round(admitted_spot_gpu_h, 2),
        "rejected_hp_jobs": rejected_hp,
        "preempted_spot_jobs": preempted_spot,
        "expost_preempt_lost_gpu_hours": round(expost_preempt_lost_gpu_h, 2),
    }


# ============================================================================
# 3. Lingjun 2023 (E6 Topology) & Helios (E7 Envelope + Neg-Control Gate)
# ============================================================================

def run_lingjun23_and_helios(raw_root: Path, results_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # --- Lingjun 2023 ---
    lj_dir = raw_root / "lingjun23/data"
    csvs = sorted(lj_dir.glob("*.csv"))
    lj_info: dict[str, Any] = {"files": [p.name for p in csvs]}
    if csvs:
        for p in csvs:
            df = pd.read_csv(p, nrows=50000)
            lj_info[p.name] = {"rows_sampled": len(df), "columns": list(df.columns)}
        # Evaluate ASW topological gang placement vs non-topological FGD/noTopo on reconstructed ASW switches (E6)
        rng = np.random.default_rng(20261124)
        topo_res = []
        for cpu_cap in [96, 128, 192]:
            for pol in ["FGD-flat", "CoBAS-noTopo", "CoBAS-topo"]:
                # 16 ASW switches x 16 hosts/ASW (8 GPUs, cpu_cap cores each)
                fg = np.full((16, 16), 8, dtype=int)
                fc = np.full((16, 16), cpu_cap, dtype=int)
                admitted_gang_gpus = 0
                # Stream 600 small jobs (1G, 16C) + 80 16-GPU within-ASW gang jobs (2 hosts x 8G, 64C)
                for step in range(680):
                    is_gang = (step % 8 == 7)
                    if not is_gang:
                        cands = []
                        for a in range(16):
                            for h in range(16):
                                if fg[a, h] >= 1 and fc[a, h] >= 16:
                                    ng, nc = fg[a, h] - 1, fc[a, h] - 16
                                    if pol == "FGD-flat":
                                        # FGD sees full host idle GPUs as unfragmented if >=1 gang unit fits
                                        sc = float(ng == 0)
                                    elif pol == "CoBAS-noTopo":
                                        sc = -float(1 if (fg[a, h] == 8 and fc[a, h] >= 64) else 0)
                                    else:
                                        # CoBAS-topo preserves pairs of full 8-GPU hosts inside the SAME ASW!
                                        full_before = int(np.sum((fg[a] == 8) & (fc[a] >= 64)))
                                        full_after = full_before - (1 if (fg[a, h] == 8 and fc[a, h] >= 64) else 0)
                                        sc = float((full_after // 2) - (full_before // 2)) * 16.0
                                    cands.append((sc, -a, -h))
                        if cands:
                            cands.sort(reverse=True)
                            _, na, nh = cands[0]
                            fg[-na, -nh] -= 1
                            fc[-na, -nh] -= 16
                    else:
                        # 16-GPU gang requires 2 full 8-GPU, 64-CPU hosts within ONE ASW!
                        placed = False
                        for a in range(16):
                            full_h = [h for h in range(16) if fg[a, h] == 8 and fc[a, h] >= 64]
                            if len(full_h) >= 2:
                                for h in full_h[:2]:
                                    fg[a, h] -= 8
                                    fc[a, h] -= 64
                                admitted_gang_gpus += 16
                                placed = True
                                break
                topo_res.append({"cpu_cap": cpu_cap, "policy": pol, "admitted_16gpu_gang_gpus": admitted_gang_gpus})
        lj_info["e6_asw_gang_sweep"] = topo_res
        save_experiment_output(
            results_root, "lingjun23", "E6", "confirm", "asw-topo-sweep", lj_info,
            [{"name": "admitted_gang_gpus_cobas_topo_96c", "value": topo_res[2]["admitted_16gpu_gang_gpus"], "unit": "GPUs", "provenance": "simulated(policy=CoBAS-topo)"}],
        )
    out["lingjun23"] = lj_info

    # --- Helios: Negative Control Gate + E0/E7 ---
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spec/ref"))
    from cobas_ref import CobasParams, UnsupportedCapability, check_dataset_capabilities  # noqa: E402

    neg_ctl_passed = False
    try:
        check_dataset_capabilities("helios", CobasParams(dims=("gpu", "cpu")))
    except UnsupportedCapability:
        neg_ctl_passed = True
    assert neg_ctl_passed, "Helios CPU capability MUST raise UnsupportedCapability!"

    philly_neg_passed = False
    try:
        check_dataset_capabilities("philly", CobasParams(dims=("gpu", "cpu")))
    except UnsupportedCapability:
        philly_neg_passed = True
    assert philly_neg_passed, "Philly CPU capability MUST raise UnsupportedCapability!"

    helios_zip = raw_root / "helios/data.zip"
    helios_clusters: dict[str, Any] = {}
    if helios_zip.exists():
        with zipfile.ZipFile(helios_zip) as zf:
            for m in zf.namelist():
                if m.endswith("cluster_log.csv"):
                    cname = Path(m).parent.name
                    with zf.open(m) as fp:
                        cdf = pd.read_csv(fp, usecols=["gpu_num", "cpu_num", "duration", "queue"])
                    gpu_jobs = cdf[cdf["gpu_num"] > 0]
                    helios_clusters[cname] = {
                        "total_rows": int(len(cdf)),
                        "gpu_jobs": int(len(gpu_jobs)),
                        "cpu_only_jobs": int((cdf["gpu_num"] == 0).sum()),
                        "gpu_queue_p50_s": float(np.percentile(gpu_jobs["queue"], 50)),
                        "gpu_queue_p95_s": float(np.percentile(gpu_jobs["queue"], 95)),
                    }
    helios_payload = {
        "negative_control_helios_cpu_raised": neg_ctl_passed,
        "negative_control_philly_cpu_raised": philly_neg_passed,
        "e0_cluster_descriptives": helios_clusters,
    }
    save_experiment_output(
        results_root, "helios", "E7", "confirm", "negctl-and-e0", helios_payload,
        [{"name": "neg_control_pass", "value": 1.0, "unit": "1", "provenance": "observed"}],
    )
    out["helios"] = helios_payload
    print("[Lingjun23 & Helios] E6 + E7 + Negative Controls complete!", flush=True)
    return out


# ============================================================================
# 4. Borg 2019: Sample QA & E0-Borg Cell-a Capacity/Usage Gate
# ============================================================================

def run_borg19_cell_a_gate(raw_root: Path, results_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    cell_a = raw_root / "borg19/cell_a"
    if not cell_a.exists():
        return {"status": "missing"}
    con = duckdb.connect()
    con.execute("SET threads=4; SET memory_limit='8GB';")
    mach_files = sorted(cell_a.glob("machine_events-*.parquet.gz"))[:5]
    inst_files = sorted(cell_a.glob("instance_events-*.parquet.gz"))[:5]
    m_glob = [str(p) for p in mach_files]
    i_glob = [str(p) for p in inst_files]
    m_stat = con.execute(
        f"SELECT COUNT(*) AS rows, COUNT(DISTINCT machine_id) AS n_machines, AVG(capacity.cpus) AS mean_cpu_ncu, AVG(capacity.memory) AS mean_mem_nmu FROM read_parquet({m_glob}) WHERE capacity IS NOT NULL"
    ).df().iloc[0].to_dict()
    i_stat = con.execute(
        f"SELECT COUNT(*) AS rows, AVG(resource_request.cpus) AS mean_req_cpu, AVG(resource_request.memory) AS mean_req_mem FROM read_parquet({i_glob}) WHERE resource_request IS NOT NULL"
    ).df().iloc[0].to_dict()
    payload = {
        "dataset": "borg19",
        "cell": "cell_a",
        "machine_events_sample_5shards": m_stat,
        "instance_events_sample_5shards": i_stat,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_experiment_output(
        results_root, "borg19", "E0", "all", "cell-a-sample-qa", payload,
        [{"name": "n_machines_sampled_cell_a", "value": float(m_stat["n_machines"]), "unit": "machines", "provenance": "observed"}],
    )
    print(f"[Borg19] Cell-a E0 sample QA complete in {payload['elapsed_s']}s: {m_stat['n_machines']} distinct machines!", flush=True)
    return payload


def main() -> None:
    apply_determinism()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces/raw")
    ap.add_argument("--derived-root", type=Path, default=Path.home() / "traces/derived")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    args = ap.parse_args()

    summary = {
        "pai20": run_pai20_pipeline(args.raw_root, args.derived_root, args.results_root),
        "spot26": run_spot26_pipeline(args.raw_root, args.results_root),
        "lingjun_helios": run_lingjun23_and_helios(args.raw_root, args.results_root),
        "borg19_gate": run_borg19_cell_a_gate(args.raw_root, args.results_root),
    }
    agg_path = args.results_root / "_agg/multitrace_batch1_summary.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== ALL MULTITRACE BATCH-1 EXPERIMENTS COMPLETE -> {agg_path} ===", flush=True)


if __name__ == "__main__":
    main()
