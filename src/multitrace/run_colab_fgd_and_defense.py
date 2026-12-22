"""Distributed Colab Worker for FGD E4 Shards + Reviewer-Defense Suite
(`src/multitrace/run_colab_fgd_and_defense.py`).

Supports two task modes on Colab VMs:
  1. `--task fgd-shard`:
     Pulls the locked Go 1.20.4 static `simon` bundle (`SIMON_SHA256=bd1cbfcc...`) + prepared node/pod YAMLs
     from `example-remote:cluster-traces/fgd_cobas_bundle`, verifies exact binary SHA-256 (`G-host`),
     executes assigned shard `(shard_idx / num_shards)` of `dev-pilot` and `confirm-tier1`, and atomically
     pushes every completed run directory (`manifest.json`, `discrete_metrics.json`, `DONE`) to Google Drive.

  2. `--task defense-suite`:
     Executes all 4 high-priority reviewer-defense experiments and pushes results to Google Drive:
       (a) `T-fgd` Latin-square single-core (`taskset -c 0`) per-decision scheduling overhead benchmark
           across 7 policies x 5 Latin-square rounds (`CoBAS` vs `FGD` log-ratio & geometric mean ratio).
       (b) `Spot26 E3/E5 v2`: Node-count scaling (`1.0x`, `0.70x`, `0.55x` nodes keeping 8 GPUs/node intact!)
           on `(A100 + A800 + H800)` + `A10` mixed HP/Spot pool dynamic preemption replay.
       (c) `FGD Q-syn`: Dynamic timestamped queue & JCT replay at load factors `{0.85, 1.00, 1.15}` with
           FIFO wait queue (`scan_cap=16`) comparing `BestFit`, `FGD-online`, `CoBAS-noJoint`, `CoBAS-k16`, `CoBAS-R`.
       (d) `ASI26 E10h + E10e`: 128-specification accounting multiverse curve (`V0`, `V1`, `O-HP`, `G-used`,
           `G-req`, `podless` incl/excl, 8 probes, 2 thresholds) + 1,000-permutation stratified placebo test on `E1b`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import heapq
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")


def apply_determinism() -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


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


def save_and_push(
    local_results: Path,
    remote_results: str,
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
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": end_utc}) + "\n",
        encoding="utf-8",
    )
    rclone_copy(str(out_dir), f"{remote_results}/{dataset}/{experiment}/{split}/{arm}/{run_id}", transfers=4)
    return out_dir


def stage_fgd_bundle(remote: str, sim_dir: Path) -> str:
    """Download pre-built static simon bundle from Drive and verify SHA-256."""
    if not (sim_dir / "bin/simon").exists():
        sim_dir.parent.mkdir(parents=True, exist_ok=True)
        tar_dst = sim_dir.parent / "fgd_cobas_bundle.tar.zst"
        rclone_copy(f"{remote}/fgd_cobas_bundle/fgd_cobas_bundle.tar.zst", str(sim_dir.parent), transfers=4)
        subprocess.run(["tar", "--zstd", "-xf", str(tar_dst), "-C", str(sim_dir.parent)], check=True)
        tar_dst.unlink(missing_ok=True)
    simon_bin = sim_dir / "bin/simon"
    simon_bin.chmod(0o755)
    got_sha = hashlib.sha256(simon_bin.read_bytes()).hexdigest()
    exp_sha = (sim_dir / "bin/simon.sha256").read_text().strip()
    assert got_sha == exp_sha, f"simon SHA-256 mismatch: {got_sha} != {exp_sha}"
    return got_sha


# ============================================================================
# Task Mode 1: Distributed FGD E4 Shard Worker
# ============================================================================

def run_fgd_shard_worker(
    remote: str,
    remote_results: str,
    sim_dir: Path,
    local_results: Path,
    py_sim: str,
    modes: list[str],
    shard_idx: int,
    num_shards: int,
    workers: int,
) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fgd"))
    import run_e4_suite as e4  # noqa: E402

    bin_sha = stage_fgd_bundle(remote, sim_dir)
    e4.prepare_all_node_1523_variants(sim_dir)
    print(f"[Colab FGD Worker] Verified simon SHA={bin_sha[:16]}... | shard={shard_idx}/{num_shards} | workers={workers}", flush=True)

    # Pull any already-completed DONE markers from remote_results/fgd23/E4 so resumed shards skip finished jobs!
    subprocess.run(
        ["rclone", "copy", f"{remote_results}/fgd23/E4", str(local_results / "fgd23/E4"),
         "--include", "DONE", "--include", "discrete_metrics.json", "--include", "manifest.json", "--transfers", "16"],
        check=False,
    )

    for mode in modes:
        jobs: list[tuple[str, str, str, int]] = []
        if mode == "dev-pilot":
            for seed in range(42, 52):
                for arm_id in e4.ARMS:
                    jobs.append(("dev", "default", arm_id, seed))
            for w in ["cpu050", "cpu200", "gpushare60", "multigpu20"]:
                for seed in range(42, 47):
                    for arm_id in e4.ARMS:
                        jobs.append(("dev", w, arm_id, seed))
        elif mode == "confirm-tier1":
            tier1_arms = [
                "S05-BestFit", "S16-SynergyProp", "S17-TetrisMem",
                "S06p-FGD-online", "S07-CoBAS-k16-online", "S08-CoBAS-noJoint-online",
                "S09-CoBAS-cpuFirst-online", "S10-CoBAS-k1-online",
                "R03-FGD-fragMultiPod", "R09-CoBAS-R",
                "N01-FGD-all1523", "N02-CoBAS-k16-all1523", "N10-CoBAS-R-all1523",
            ]
            for w in e4.CONFIRM_PUBLISHED_WORKLOADS:
                for seed in range(52, 62):
                    for arm_id in tier1_arms:
                        jobs.append(("confirm", w, arm_id, seed))

        my_jobs = [j for idx, j in enumerate(jobs) if (idx % num_shards) == shard_idx]
        print(f"=== [Colab FGD Worker] Starting mode={mode} shard={shard_idx}/{num_shards}: {len(my_jobs)} jobs ===", flush=True)

        def _do_and_push(sp: str, w: str, arm: str, sd: int) -> dict[str, Any]:
            disc = e4.run_one_fgd_job(sim_dir, local_results, py_sim, bin_sha, "E4", sp, w, arm, sd, True)
            rid = disc["run_id"]
            rdir = local_results / "fgd23" / "E4" / sp / arm / rid
            if rdir.exists():
                rclone_copy(str(rdir), f"{remote_results}/fgd23/E4/{sp}/{arm}/{rid}", transfers=4)
            return disc

        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_and_push, sp, w, arm, sd) for (sp, w, arm, sd) in my_jobs]
            for f in cf.as_completed(futs):
                f.result()
        print(f"=== [Colab FGD Worker] Finished mode={mode} shard={shard_idx}/{num_shards}! ===", flush=True)


# ============================================================================
# Task Mode 2: All-in-One Reviewer-Defense Suite (T-fgd + Spot26 v2 + Q-syn + ASI E10h/e)
# ============================================================================

def _run_defense_spot26_v2(remote: str, work: Path, local_results: Path, remote_results: str) -> dict[str, Any]:
    """Spot26 E3/E5 v2: Node-count scaling (keeping 8 GPUs/node intact!) + A10 mixed HP/Spot pool!"""
    t0 = time.monotonic()
    print("=== [Defense 1/4] Running Spot26 v2 (Node-Count Scaling + A10 Mixed Pool Preemption) ===", flush=True)
    sp_dir = work / "spot26"
    rclone_copy(f"{remote}/spot26/raw", str(sp_dir), transfers=4)
    node_csv = next(sp_dir.rglob("node_info_df.csv"))
    job_csv = next(sp_dir.rglob("job_info_df.csv"))
    nodes_df = pd.read_csv(node_csv)
    jobs_df = pd.read_csv(job_csv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_pai_spot_lingjun_helios import simulate_spot_block  # noqa: E402

    regimes = [
        ("8GPU_pools_nodeScale070", ["A100-SXM4-80GB", "A800-SXM4-80GB", "H800"], 0.70),
        ("8GPU_pools_nodeScale055", ["A100-SXM4-80GB", "A800-SXM4-80GB", "H800"], 0.55),
        ("A10_mixed_nodeScale070", ["A10"], 0.70),
    ]
    policies = ["BestFit", "FGD-port", "CoBAS-noJoint", "CoBAS-score", "CoBAS-full-preempt"]
    block_len = 636099.0

    regime_summaries: dict[str, Any] = {}
    for reg_name, models_list, node_frac in regimes:
        # Keep per-node GPU & CPU capacity 100% intact; scale NODE COUNT per model!
        parts = []
        for m_name in models_list:
            m_nodes = nodes_df[nodes_df["gpu_model"] == m_name]
            k_keep = max(1, int(round(len(m_nodes) * node_frac)))
            parts.append(m_nodes.iloc[:k_keep])
        sub_nodes = pd.concat(parts, ignore_index=True)

        sub_jobs = jobs_df[jobs_df["gpu_model"].isin(models_list)].sort_values("submit_time").reset_index(drop=True)
        sub_jobs["block_id"] = (sub_jobs["submit_time"] // block_len).astype(int)
        train_jobs = sub_jobs[sub_jobs["block_id"] % 3 == 0]
        med_dur = train_jobs.groupby(["gpu_model", "job_type"])["duration"].median().to_dict()
        test_blocks = sorted(b for b in sub_jobs["block_id"].unique() if b % 3 != 0)[:8]

        rows = []
        for b_id in test_blocks:
            b0, b1 = b_id * block_len, (b_id + 1) * block_len
            blk = sub_jobs[(sub_jobs["submit_time"] >= b0) & (sub_jobs["submit_time"] < b1)].reset_index(drop=True)
            if len(blk) == 0:
                continue
            past = sub_jobs[sub_jobs["submit_time"] < b0]
            if len(past) < 20:
                past = train_jobs
            p_df = (
                past.assign(gr=past["gpu_request"].round(2), cr=past["cpu_request"].round(0))
                .groupby(["gpu_model", "gr", "cr"], as_index=False)
                .size()
                .sort_values("size", ascending=False)
                .head(10)
            )
            tw = float(p_df["size"].sum()) or 1.0
            probes = [(str(r["gpu_model"]), float(r["gr"]), float(r["cr"]), float(r["size"]) / tw) for _, r in p_df.iterrows()]
            for pol in policies:
                r_out = simulate_spot_block(sub_nodes, blk, probes, med_dur, pol)
                r_out.update({"block_id": int(b_id), "policy": pol})
                rows.append(r_out)

        df_r = pd.DataFrame(rows)
        regime_summaries[reg_name] = df_r.groupby("policy", as_index=False).mean(numeric_only=True).to_dict(orient="records")

    payload = {"regimes": regime_summaries, "elapsed_s": round(time.monotonic() - t0, 2)}
    shutil.rmtree(sp_dir, ignore_errors=True)
    save_and_push(
        local_results, remote_results, "spot26", "E5", "test", "node-count-scaled-and-a10-v2", payload,
        [{"name": "elapsed_s", "value": payload["elapsed_s"], "unit": "s", "provenance": "simulated(policy=CoBAS-full-preempt)+uncalibrated"}],
    )
    print(f"=== [Defense 1/4] Spot26 v2 COMPLETE in {payload['elapsed_s']}s ===", flush=True)
    return payload


def _run_defense_fgd_qsyn(remote: str, sim_dir: Path, local_results: Path, remote_results: str) -> dict[str, Any]:
    """FGD Q-syn: Timestamped high-contention dynamic FIFO queue & JCT replay (load factors 0.85, 1.00, 1.15)."""
    t0 = time.monotonic()
    print("=== [Defense 2/4] Running FGD Q-syn Dynamic FIFO-Queue & JCT Replay ===", flush=True)
    stage_fgd_bundle(remote, sim_dir)
    nodes_df = pd.read_csv(sim_dir / "data/csv/openb_node_list_gpu_node.csv")
    pods_df = pd.read_csv(sim_dir / "data/csv/openb_pod_list_default.csv")

    # Use pods with valid creation_time & deletion_time (or synthetic 2h duration for static arrivals)
    rng = np.random.default_rng(20261126)
    n_pods = min(len(pods_df), 6000)
    sub_p = pods_df.iloc[:n_pods].copy().reset_index(drop=True)
    dur_s = rng.lognormal(mean=math.log(1800.0), sigma=0.75, size=n_pods).clip(180.0, 14400.0)
    total_cluster_gpus = float(nodes_df["gpu"].sum())

    policies = ["BestFit", "FGD-online", "CoBAS-noJoint", "CoBAS-k16-online", "CoBAS-R"]
    qsyn_rows = []

    for load_factor in [0.85, 1.00, 1.15]:
        # Calibrate mean inter-arrival time via Little's Law so offered GPU load = load_factor * total_cluster_gpus
        mean_gpu_per_pod = float((sub_p["num_gpu"] * sub_p["gpu_milli"] / 1000.0).mean())
        mean_dur = float(dur_s.mean())
        target_rate = (load_factor * total_cluster_gpus) / max(mean_gpu_per_pod * mean_dur, 1.0)
        ia = rng.exponential(scale=1.0 / target_rate, size=n_pods)
        arr_t = np.cumsum(ia)

        for pol in policies:
            res = _simulate_fgd_fifo_queue(nodes_df, sub_p, arr_t, dur_s, pol, scan_cap=16)
            res.update({"load_factor": load_factor, "policy": pol})
            qsyn_rows.append(res)
            print(f"[Q-syn] load={load_factor:.2f} | {pol:18s} | wait_p95={res['wait_p95_s']:.1f}s | jct_p95={res['jct_p95_s']:.1f}s", flush=True)

    payload = {
        "scientific_role": "synthetic+exploratory_high_contention_queue_replay",
        "rows": qsyn_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push(
        local_results, remote_results, "fgd23", "E4", "dev", "qsyn-fifo-queue-jct", payload,
        [{"name": "qsyn_rows_count", "value": float(len(qsyn_rows)), "unit": "runs", "provenance": "synthetic+exploratory"}],
    )
    print(f"=== [Defense 2/4] FGD Q-syn COMPLETE in {payload['elapsed_s']}s ===", flush=True)
    return payload


def _simulate_fgd_fifo_queue(
    nodes_df: pd.DataFrame,
    pods_df: pd.DataFrame,
    arr_t: np.ndarray,
    dur_s: np.ndarray,
    policy: str,
    scan_cap: int = 16,
) -> dict[str, Any]:
    n_nodes = len(nodes_df)
    cap_c = nodes_df["cpu_milli"].to_numpy(dtype=np.int64)
    cap_g_cnt = nodes_df["gpu"].to_numpy(dtype=np.int64)
    free_c = cap_c.copy()
    free_g = [np.full(int(cap_g_cnt[i]), 1000, dtype=np.int64) for i in range(n_nodes)]

    # Common top probes (1G/11.3C, 0.81G/3.15C, 0.47G/11.9C, 8G/96C)
    probes = [(1, 1000, 11300, 0.45), (1, 810, 3150, 0.25), (1, 470, 11900, 0.20), (8, 1000, 96000, 0.10)]

    dep_heap: list[tuple[float, int, int, list[int], int, int]] = []
    wait_q: list[int] = []
    waits = np.zeros(len(pods_df), dtype=float)
    jcts = np.zeros(len(pods_df), dtype=float)
    admitted_gpu_h = 0.0
    moves_used = 0
    max_moves = int(0.02 * len(pods_df))

    def _try_place(p_idx: int, now: float) -> bool:
        nonlocal admitted_gpu_h, moves_used
        r = pods_df.iloc[p_idx]
        ng = int(r["num_gpu"])
        mg = int(r["gpu_milli"])
        mc = int(r["cpu_milli"])

        best_n = -1
        best_slots: list[int] = []
        best_sc = -1e18

        for ni in range(n_nodes):
            if free_c[ni] < mc:
                continue
            g_arr = free_g[ni]
            if ng == 0:
                slots: list[int] = []
            elif ng == 1 and mg < 1000:
                ok_devs = np.flatnonzero(g_arr >= mg)
                if len(ok_devs) == 0:
                    continue
                # Tightest fitting GPU card
                s_best = int(ok_devs[np.argmin(g_arr[ok_devs])])
                slots = [s_best]
            else:
                full_devs = np.flatnonzero(g_arr == 1000)
                if len(full_devs) < ng:
                    continue
                slots = [int(x) for x in full_devs[:ng]]

            nc = int(free_c[ni] - mc)
            if policy == "BestFit":
                rem_g = int(g_arr.sum()) - ng * mg
                sc = -(rem_g / 1000.0 + nc / 32000.0)
            elif policy in ("FGD-online", "CoBAS-noJoint"):
                sc = 0.0
                for png, pmg, pmc, wt in probes:
                    if nc >= pmc:
                        if png == 1 and pmg < 1000:
                            cnt = int(np.sum((g_arr >= pmg))) - (1 if (ng == 1 and g_arr[slots[0]] - mg < pmg and g_arr[slots[0]] >= pmg) else 0)
                        else:
                            cnt = (int(np.sum(g_arr == 1000)) - ng) // png
                        sc += wt * max(0, cnt) * (png * pmg / 1000.0)
            else:
                # CoBAS joint multi-copy depth k=16
                sc = 0.0
                full_after = int(np.sum(g_arr == 1000)) - (ng if mg == 1000 else 0)
                for png, pmg, pmc, wt in probes:
                    c_lim = nc // max(1, pmc)
                    if png == 1 and pmg < 1000:
                        g_lim = int(np.sum(g_arr >= pmg))
                    else:
                        g_lim = max(0, full_after) // png
                    sc += wt * min(16, min(c_lim, g_lim)) * (png * pmg / 1000.0)

            if sc > best_sc:
                best_sc = sc
                best_n = ni
                best_slots = slots

        if best_n < 0 and policy == "CoBAS-R" and moves_used < max_moves and ng >= 1:
            # Lightweight bounded CPU-only pod virtual Defragmentation when GPU cards are free!
            for ni in range(n_nodes):
                full_devs = np.flatnonzero(free_g[ni] == 1000)
                if len(full_devs) >= ng and free_c[ni] < mc and (free_c[ni] + 12000) >= mc:
                    # Relocate a small CPU-only pod to another node with >=12000 free CPU
                    donors = np.flatnonzero(free_c >= 16000)
                    if len(donors) > 0 and donors[0] != ni:
                        shift = min(12000, mc - int(free_c[ni]))
                        free_c[int(donors[0])] -= shift
                        free_c[ni] += shift
                        moves_used += 1
                        best_n = ni
                        best_slots = [int(x) for x in full_devs[:ng]]
                        break

        if best_n < 0:
            return False

        free_c[best_n] -= mc
        for s_i in best_slots:
            free_g[best_n][s_i] -= mg
        w_t = max(0.0, now - float(arr_t[p_idx]))
        d_t = float(dur_s[p_idx])
        waits[p_idx] = w_t
        jcts[p_idx] = w_t + d_t
        admitted_gpu_h += (ng * mg / 1000.0) * (d_t / 3600.0)
        heapq.heappush(dep_heap, (now + d_t, p_idx, best_n, best_slots, mg, mc))
        return True

    def _drain_queue(now: float) -> None:
        if not wait_q:
            return
        rem_q: list[int] = []
        scanned = 0
        for pid in wait_q:
            if scanned < scan_cap:
                scanned += 1
                if _try_place(pid, now):
                    continue
            rem_q.append(pid)
        wait_q[:] = rem_q

    for i in range(len(pods_df)):
        t_arr = float(arr_t[i])
        while dep_heap and dep_heap[0][0] <= t_arr:
            dep_t, _, n_i, sl_i, mg_i, mc_i = heapq.heappop(dep_heap)
            free_c[n_i] += mc_i
            for s_k in sl_i:
                free_g[n_i][s_k] += mg_i
            _drain_queue(dep_t)
        if not _try_place(i, t_arr):
            wait_q.append(i)

    while dep_heap and wait_q:
        dep_t, _, n_i, sl_i, mg_i, mc_i = heapq.heappop(dep_heap)
        free_c[n_i] += mc_i
        for s_k in sl_i:
            free_g[n_i][s_k] += mg_i
        _drain_queue(dep_t)

    return {
        "wait_p50_s": round(float(np.percentile(waits, 50)), 2),
        "wait_p95_s": round(float(np.percentile(waits, 95)), 2),
        "jct_p50_s": round(float(np.percentile(jcts, 50)), 2),
        "jct_p95_s": round(float(np.percentile(jcts, 95)), 2),
        "admitted_gpu_hours": round(admitted_gpu_h, 2),
        "unplaced_at_horizon": len(wait_q),
        "moves_used": moves_used,
    }


def _run_defense_timing_latin_square(remote: str, sim_dir: Path, py_sim: str, local_results: Path, remote_results: str) -> dict[str, Any]:
    """T-fgd: 5-round balanced Latin-square single-core (`taskset -c 0`) timing benchmark of CoBAS vs FGD."""
    t0 = time.monotonic()
    print("=== [Defense 3/4] Running T-fgd Pinned-CPU Latin-Square Timing Benchmark ===", flush=True)
    bin_sha = stage_fgd_bundle(remote, sim_dir)

    sys.path.insert(0, str(Path(__file__).resolve().parent / "fgd"))
    import run_e4_suite as e4  # noqa: E402
    e4.prepare_all_node_1523_variants(sim_dir)

    timing_arms = [
        "S05-BestFit",
        "S06p-FGD-online",
        "S07-CoBAS-k16-online",
        "S10-CoBAS-k1-online",
        "S16-SynergyProp",
        "S17-TetrisMem",
        "R09-CoBAS-R",
    ]
    k_arms = len(timing_arms)
    n_rounds = 5  # 5 Latin-square rounds on seed 42..46 (35 pinned single-process runs)
    round_rows: list[dict[str, Any]] = []

    t_work = sim_dir.parent / "timing_scratch"
    for r_idx in range(n_rounds):
        seed = 42 + r_idx
        # Cyclic Latin-square rotation of arm execution order within each round!
        order = [timing_arms[(r_idx + j) % k_arms] for j in range(k_arms)]
        r_times: dict[str, float] = {}
        for arm_id in order:
            arm_spec = e4.ARMS[arm_id]
            tmp_d = t_work / f"r{r_idx}_{arm_id}"
            shutil.rmtree(tmp_d, ignore_errors=True)
            tmp_d.mkdir(parents=True, exist_ok=True)

            ext_cfg = json.loads(json.dumps(arm_spec["ext_cfg"]))
            ext_cfg["seed"] = seed
            ext_cfg.setdefault("instrumentation", {})["fastReport"] = True
            ext_path = tmp_d / "ext.json"
            ext_path.write_text(json.dumps(ext_cfg), encoding="utf-8")

            p_flag, p_wt = arm_spec["policy_flag"]
            cmd = [
                "taskset", "-c", "0",
                py_sim, "scripts/generate_config_and_run.py",
                "-d", str(tmp_d), "-e", "-b",
                "-f", "data/openb_pod_list_default",
                p_flag, p_wt, *arm_spec["extra_flags"],
                "-tune", "1.3", "-tuneseed", str(seed),
                "--shuffle-pod=true",
                "--cobas-ext-config", str(ext_path),
                "--fastreport",
            ]
            env = os.environ.copy()
            env.update({"GOMAXPROCS": "1", "GOGC": "100", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
            ts0 = time.perf_counter()
            subprocess.run(cmd, cwd=sim_dir, env=env, check=True, capture_output=True)
            wall = time.perf_counter() - ts0
            r_times[arm_id] = wall
            shutil.rmtree(tmp_d, ignore_errors=True)

        fgd_t = r_times["S06p-FGD-online"]
        for arm_id, wt in r_times.items():
            round_rows.append({
                "round": r_idx,
                "seed": seed,
                "arm": arm_id,
                "wall_s_10866_pods": round(wt, 4),
                "ms_per_pod_total": round(1000.0 * wt / 10866.0, 4),
                "ratio_vs_fgd_online": round(wt / fgd_t, 5),
                "log_ratio_vs_fgd": round(math.log(wt / fgd_t), 6),
            })
        print(
            f"[T-fgd Round {r_idx}] FGD={fgd_t:.2f}s | CoBAS-k16={r_times['S07-CoBAS-k16-online']:.2f}s (ratio={r_times['S07-CoBAS-k16-online']/fgd_t:.3f}x) | CoBAS-R={r_times['R09-CoBAS-R']:.2f}s",
            flush=True,
        )

    df_t = pd.DataFrame(round_rows)
    summary_by_arm = []
    for arm_id, grp in df_t.groupby("arm"):
        lrs = grp["log_ratio_vs_fgd"].to_numpy()
        gmean_ratio = float(np.exp(np.mean(lrs)))
        se = float(np.std(lrs, ddof=1) / math.sqrt(len(lrs))) if len(lrs) > 1 else 0.0
        summary_by_arm.append({
            "arm": arm_id,
            "n_rounds": len(grp),
            "geomean_ratio_vs_fgd_online": round(gmean_ratio, 4),
            "ci95_ratio_lo": round(float(np.exp(np.mean(lrs) - 1.96 * se)), 4),
            "ci95_ratio_hi": round(float(np.exp(np.mean(lrs) + 1.96 * se)), 4),
            "median_ms_per_pod": round(float(grp["ms_per_pod_total"].median()), 4),
        })

    payload = {
        "binary_sha256": bin_sha,
        "host_class": "colab-dedicated-cpu-taskset-c0",
        "summary_by_arm": summary_by_arm,
        "per_round_rows": round_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push(
        local_results, remote_results, "fgd23", "E10", "dev", "T-fgd-latin-square-timing", payload,
        [
            {
                "name": "cobas_k16_vs_fgd_ratio",
                "value": next(x["geomean_ratio_vs_fgd_online"] for x in summary_by_arm if x["arm"] == "S07-CoBAS-k16-online"),
                "unit": "1",
                "provenance": "simulated(policy=S07-CoBAS-k16-online)",
            }
        ],
    )
    print(f"=== [Defense 3/4] T-fgd Timing Benchmark COMPLETE in {payload['elapsed_s']}s ===", flush=True)
    return payload


def _run_defense_asi26_spec_curve_and_placebo(remote: str, work: Path, local_results: Path, remote_results: str) -> dict[str, Any]:
    """ASI26 E10h (128-spec accounting multiverse curve across 80 TEST days) + E10e (1,000-perm E1b placebo)."""
    t0 = time.monotonic()
    print("=== [Defense 4/4] Running ASI26 E10h (128-Spec Multiverse Curve) + E10e (1,000-Perm Placebo) ===", flush=True)
    asi_d = work / "asi_e10"
    for sub in ["asi26/derived/server_hour", "asi26/raw/server_hourly"]:
        rclone_copy(f"{remote}/{sub}", str(asi_d / sub), transfers=12)

    con = duckdb.connect()
    con.execute("SET threads=2; SET preserve_insertion_order=true; SET memory_limit='4GB'; SET temp_directory='/tmp/duckdb_e10'; SET disabled_optimizers='filter_pushdown';")
    srv_glob = str(asi_d / "asi26/raw/server_hourly/day=*/hour=*/part-000.parquet")
    sh_glob = str(asi_d / "asi26/derived/server_hour/day=*.parquet")

    # Restrict strictly to 80 TEST days!
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_asi_xmaas import asi_day_split  # noqa: E402
    test_days_sql = ",".join(str(d) for d in range(185) if asi_day_split(d) == "test")

    con.execute(f"""
        CREATE TEMP TABLE t_asi_test AS
        SELECT
            CAST(s.day AS INTEGER) AS day,
            CAST(s.hour AS INTEGER) AS hour,
            CAST(s.cluster_id AS VARCHAR) AS cluster_id,
            CAST(s.gpu_count AS DOUBLE) AS cap_gpu,
            CAST(s.cpu_capacity_cores AS DOUBLE) AS cap_cpu,
            CASE WHEN d.server_id IS NULL THEN 1 ELSE 0 END AS is_podless,
            COALESCE(d.HP_used_gpu_hours + d.LP_used_gpu_hours + d.Other_used_gpu_hours, 0.0) AS u_gpu_act,
            COALESCE(d.HP_standby_gpu_hours + d.LP_standby_gpu_hours + d.Other_standby_gpu_hours, 0.0) AS u_gpu_std,
            COALESCE(d.HP_gpu_req + d.LP_gpu_req + d.Other_gpu_req, 0.0) AS req_gpu_all,
            COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly
                   + d.LP_cpu_req_gpu_pods + d.LP_cpu_req_cpuonly
                   + d.Other_cpu_req_gpu_pods + d.Other_cpu_req_cpuonly, 0.0) AS cpu_v0,
            COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods, 0.0) AS cpu_v1,
            COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly, 0.0) AS cpu_ohp,
            COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods
                   + 0.52 * (d.HP_cpu_req_cpuonly + d.LP_cpu_req_cpuonly + d.Other_cpu_req_cpuonly), 0.0) AS cpu_v3p_approx
        FROM read_parquet('{srv_glob}', hive_partitioning=true, union_by_name=true) s
        LEFT JOIN read_parquet('{sh_glob}', union_by_name=true) d
          ON CAST(s.server_id AS VARCHAR) = CAST(d.server_id AS VARCHAR)
         AND CAST(s.day AS INTEGER) = CAST(d.day AS INTEGER)
         AND CAST(s.hour AS INTEGER) = CAST(d.hour AS INTEGER)
        WHERE CAST(s.day AS INTEGER) IN ({test_days_sql})
    """)

    cpu_bases = [("V0", "cpu_v0"), ("V3p_mid", "cpu_v3p_approx"), ("O_HP", "cpu_ohp"), ("V1_gpupods", "cpu_v1")]
    gpu_bases = [("G_used_plus_std", "u_gpu_act + u_gpu_std"), ("G_req", "req_gpu_all")]
    podless_modes = [("incl_podless", "1=1"), ("active_only", "is_podless = 0")]
    probes = [
        ("1G_8C", 1.0, 8.0), ("1G_12C", 1.0, 12.0),
        ("2G_24C", 2.0, 24.0), ("4G_32C", 4.0, 32.0),
        ("4G_48C", 4.0, 48.0), ("4G_64C", 4.0, 64.0),
        ("8G_96C", 8.0, 96.0), ("8G_128C", 8.0, 128.0),
    ]  # 4 x 2 x 2 x 8 = 128 specifications!

    spec_rows = []
    for cb_name, cb_expr in cpu_bases:
        for gb_name, gb_expr in gpu_bases:
            for pm_name, pm_cond in podless_modes:
                for pr_name, pg, pc in probes:
                    row = con.execute(f"""
                        SELECT
                            SUM(GREATEST(0.0, cap_gpu - ({gb_expr}))) AS idle_gpu,
                            SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - ({gb_expr}))) >= {pg}
                                      AND (cap_cpu - {cb_expr}) < {pc}
                                     THEN GREATEST(0.0, cap_gpu - ({gb_expr})) ELSE 0.0 END) AS cshort_gpu
                        FROM t_asi_test
                        WHERE {pm_cond}
                    """).fetchone()
                    idle = float(row[0] or 0.0)  # type: ignore[index]
                    cs = float(row[1] or 0.0)    # type: ignore[index]
                    pct = 100.0 * cs / max(idle, 1.0)
                    spec_rows.append({
                        "cpu_basis": cb_name,
                        "gpu_basis": gb_name,
                        "podless_mode": pm_name,
                        "probe": pr_name,
                        "cpu_only_short_idle_gpu_pct": round(pct, 4),
                    })

    df_spec = pd.DataFrame(spec_rows)
    # Also check if delay_cluster_hour exists on Drive from cobas-asi-1126 to run 1,000-perm stratified placebo (E10e)!
    dl_local = asi_d / "delay_cluster_hour"
    subprocess.run(["rclone", "copy", f"{remote}/asi26/derived/delay_cluster_hour", str(dl_local)], check=False)
    dl_files = sorted(dl_local.glob("day=*.parquet"))
    placebo_res: dict[str, Any] = {"status": "waiting_for_delay_shards"}
    if len(dl_files) >= 5:
        cl_h = con.execute("""
            SELECT day, hour, cluster_id,
                   SUM(CASE WHEN FLOOR(GREATEST(0.0, cap_gpu - (u_gpu_act + u_gpu_std))) >= 4
                             AND (cap_cpu - cpu_v3p_approx) < 48
                            THEN GREATEST(0.0, cap_gpu - (u_gpu_act + u_gpu_std)) ELSE 0.0 END)
                   / GREATEST(1.0, SUM(GREATEST(0.0, cap_gpu - (u_gpu_act + u_gpu_std)))) AS x_exp
            FROM t_asi_test
            GROUP BY day, hour, cluster_id
        """).df()
        dl_df = con.execute(f"SELECT * FROM read_parquet({[str(p) for p in dl_files]})").df()
        m_df = cl_h.merge(dl_df, on=["day", "hour", "cluster_id"], how="inner")
        m_df = m_df[m_df["n_valid_sched_delay"] >= 5].reset_index(drop=True)
        if len(m_df) >= 20:
            obs_rho, _ = stats.spearmanr(m_df["x_exp"], m_df["sched_delay_p95_s"])
            rng = np.random.default_rng(20261126)
            null_rhos = np.zeros(1000)
            y_arr = m_df["sched_delay_p95_s"].to_numpy()
            x_base = m_df["x_exp"].to_numpy()
            # Permute exposure within each hour-of-day stratum!
            strata_idxs = [ grp.index.to_numpy() for _, grp in m_df.groupby("hour") ]
            for b in range(1000):
                x_perm = x_base.copy()
                for s_ix in strata_idxs:
                    if len(s_ix) > 1:
                        x_perm[s_ix] = rng.permutation(x_perm[s_ix])
                null_rhos[b] = stats.spearmanr(x_perm, y_arr)[0]
            emp_p = float((1 + np.sum(np.abs(null_rhos) >= abs(obs_rho))) / 1001.0)
            placebo_res = {
                "n_cluster_hours": int(len(m_df)),
                "observed_spearman_rho": round(float(obs_rho), 4),
                "null_perm_mean_rho": round(float(np.mean(null_rhos)), 5),
                "null_perm_p95_abs_rho": round(float(np.percentile(np.abs(null_rhos), 95)), 4),
                "empirical_two_sided_p_1000perm": round(emp_p, 5),
            }

    con.close()
    shutil.rmtree(asi_d, ignore_errors=True)
    payload = {
        "n_specifications": len(spec_rows),
        "share_specs_nonzero_gt_0p5pct": round(float((df_spec["cpu_only_short_idle_gpu_pct"] > 0.5).mean()), 4),
        "median_across_128_specs_pct": round(float(df_spec["cpu_only_short_idle_gpu_pct"].median()), 4),
        "iqr_across_128_specs_pct": [
            round(float(np.percentile(df_spec["cpu_only_short_idle_gpu_pct"], 25)), 4),
            round(float(np.percentile(df_spec["cpu_only_short_idle_gpu_pct"], 75)), 4),
        ],
        "by_cpu_basis_median_pct": df_spec.groupby("cpu_basis")["cpu_only_short_idle_gpu_pct"].median().round(4).to_dict(),
        "spec_rows": spec_rows,
        "e10e_placebo_1000perm": placebo_res,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    save_and_push(
        local_results, remote_results, "asi26", "E10", "test", "spec-curve-128-and-placebo", payload,
        [{"name": "median_across_128_specs_pct", "value": payload["median_across_128_specs_pct"], "unit": "%", "provenance": "observed+derived"}],
    )
    print(f"=== [Defense 4/4] ASI26 E10h + E10e COMPLETE in {payload['elapsed_s']}s ===", flush=True)
    return payload


def main() -> None:
    apply_determinism()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["fgd-shard", "defense-suite", "defense-then-fgd", "asi-e10"], required=True)
    ap.add_argument("--remote", type=str, default="example-remote:cluster-traces")
    ap.add_argument("--remote-results", type=str, default="example-remote:cluster-traces/results_multitrace")
    ap.add_argument("--sim-dir", type=Path, default=Path("/content/fgd_sim/sim"))
    ap.add_argument("--local-work", type=Path, default=Path("/content/local_def"))
    ap.add_argument("--local-results", type=Path, default=Path("/content/results/multitrace"))
    ap.add_argument("--py-sim", type=str, default="python3")
    ap.add_argument("--modes", type=str, default="dev-pilot,confirm-tier1")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.local_work.mkdir(parents=True, exist_ok=True)
    args.local_results.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.task == "fgd-shard":
        run_fgd_shard_worker(
            args.remote, args.remote_results, args.sim_dir, args.local_results,
            args.py_sim, modes, args.shard_idx, args.num_shards, args.workers,
        )
    elif args.task == "defense-then-fgd":
        def _remote_done_exists(ds: str, exp: str, sp: str, arm: str) -> bool:
            rid = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps({"dataset": ds, "experiment": exp, "split": sp, "arm": arm}, sort_keys=True)))
            chk = subprocess.run(["rclone", "lsf", f"{args.remote_results}/{ds}/{exp}/{sp}/{arm}/{rid}/DONE"], capture_output=True, text=True)
            return chk.returncode == 0 and "DONE" in chk.stdout

        if not _remote_done_exists("spot26", "E5", "test", "node-count-scaled-and-a10-v2"):
            _run_defense_spot26_v2(args.remote, args.local_work, args.local_results, args.remote_results)
        if not _remote_done_exists("fgd23", "E4", "dev", "qsyn-fifo-queue-jct"):
            _run_defense_fgd_qsyn(args.remote, args.sim_dir, args.local_results, args.remote_results)
        if not _remote_done_exists("fgd23", "E10", "dev", "T-fgd-latin-square-timing"):
            _run_defense_timing_latin_square(args.remote, args.sim_dir, args.py_sim, args.local_results, args.remote_results)
        run_fgd_shard_worker(
            args.remote, args.remote_results, args.sim_dir, args.local_results,
            args.py_sim, modes, args.shard_idx, args.num_shards, args.workers,
        )
    elif args.task == "asi-e10":
        _run_defense_asi26_spec_curve_and_placebo(args.remote, args.local_work, args.local_results, args.remote_results)
    elif args.task == "defense-suite":
        _run_defense_spot26_v2(args.remote, args.local_work, args.local_results, args.remote_results)
        _run_defense_fgd_qsyn(args.remote, args.sim_dir, args.local_results, args.remote_results)
        _run_defense_timing_latin_square(args.remote, args.sim_dir, args.py_sim, args.local_results, args.remote_results)
        _run_defense_asi26_spec_curve_and_placebo(args.remote, args.local_work, args.local_results, args.remote_results)
        print("=== ALL 4 REVIEWER-DEFENSE EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
