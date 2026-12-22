"""Spot26 HP/Spot replay with the double-release defect fixed, run side by side with the frozen simulator
(`src/multitrace/spot26_replay_fixed.py`). Deviation note: DEVIATION_SPOT26.md.

Defect in the frozen `run_pai_spot_lingjun_helios.simulate_spot_block`: every admitted job pushes one completion
record on a heap. When a Spot job is preempted its resources are released on the spot, but its completion record
stays on the heap, so the same resources are released a second time at the job's original end time. Each
preemption therefore creates capacity that does not exist, and only the preempting policy benefits.

`simulate_spot_block_fixed` is the frozen function with exactly that changed (a preempted job's completion record
is skipped) plus a capacity invariant counter. Everything else, including the regimes, policies, blocks and the
past-only prior of the published "v2" run (`run_colab_fgd_and_defense._run_defense_spot26_v2`), is unchanged.

Gates before any corrected number is written:
  G1  the frozen simulator, re-run here, reproduces the published per-policy means in master_summary.json;
  G2  for every policy that never preempts, frozen and fixed results are identical in every block;
  G3  the fixed simulator never holds more free resources on a node than the node's capacity.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

REGIMES = [
    ("8GPU_pools_nodeScale070", ["A100-SXM4-80GB", "A800-SXM4-80GB", "H800"], 0.70),
    ("8GPU_pools_nodeScale055", ["A100-SXM4-80GB", "A800-SXM4-80GB", "H800"], 0.55),
    ("A10_mixed_nodeScale070", ["A10"], 0.70),
]
POLICIES = ["BestFit", "FGD-port", "CoBAS-noJoint", "CoBAS-score", "CoBAS-full-preempt"]
PREEMPTING = {"CoBAS-full-preempt"}
BLOCK_LEN = 636099.0
METRICS = ["admitted_hp_gpu_hours", "admitted_spot_gpu_hours", "rejected_hp_jobs", "preempted_spot_jobs", "expost_preempt_lost_gpu_hours"]


def simulate_spot_block_fixed(
    nodes_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    probes: list[tuple[str, float, float, float]],
    med_dur: dict[tuple[str, str], float],
    policy: str,
) -> dict[str, Any]:
    """Frozen `simulate_spot_block` with the double release removed. Lines marked FIX are the only behavioural change."""
    n_nodes = len(nodes_df)
    models = nodes_df["gpu_model"].to_numpy()
    cap_g = nodes_df["gpu_capacity_num"].astype(float).to_numpy()
    cap_c = nodes_df["cpu_num"].astype(float).to_numpy()
    free_g = cap_g.copy()
    free_c = cap_c.copy()

    heap: list[tuple[float, int, list[int], float, float]] = []
    active_spot: dict[int, tuple[float, list[int], float, float, float]] = {}
    preempted: set[int] = set()                                     # FIX
    over_capacity_events = 0

    admitted_hp_gpu_h = 0.0
    admitted_spot_gpu_h = 0.0
    rejected_hp = 0
    preempted_spot = 0
    expost_preempt_lost_gpu_h = 0.0

    for j_idx, r in jobs_df.iterrows():
        t_now = float(r["submit_time"])
        while heap and heap[0][0] <= t_now:
            end_t, done_id, n_list, g_q, c_q = heapq.heappop(heap)
            if done_id in preempted:                                # FIX: already released at preemption time
                preempted.discard(done_id)
                continue
            if done_id in active_spot:
                del active_spot[done_id]
            for ni in n_list:
                free_g[ni] += g_q
                free_c[ni] += c_q
                if free_g[ni] > cap_g[ni] + 1e-6 or free_c[ni] > cap_c[ni] + 1e-6:
                    over_capacity_events += 1

        m_req = str(r["gpu_model"])
        w_num = int(r["worker_num"])
        g_req = float(r["gpu_request"])
        c_req = float(r["cpu_request"])
        dur = float(r["duration"])
        j_type = str(r["job_type"])

        feas = [i for i in range(n_nodes) if models[i] == m_req and free_g[i] + 1e-9 >= g_req and free_c[i] + 1e-9 >= c_req]

        chosen_nodes: list[int] = []
        if len(feas) >= w_num:
            scored: list[tuple[float, int]] = []
            for i in feas:
                ng, nc = free_g[i] - g_req, free_c[i] - c_req
                if policy == "BestFit":
                    sc = -(ng + nc / 32.0)
                elif policy == "FGD-port" or policy == "CoBAS-noJoint":
                    sc = sum(wt * (math.floor(ng / pg) * pg if nc >= pc else 0.0) for pm, pg, pc, wt in probes if pm == m_req and pg > 0)
                else:
                    sc = sum(
                        wt * min(16.0, float(min(math.floor(ng / pg), math.floor(nc / max(1.0, pc))))) * pg
                        for pm, pg, pc, wt in probes if pm == m_req and pg > 0
                    )
                scored.append((sc, -i))
            scored.sort(reverse=True)
            chosen_nodes = [-neg_i for _, neg_i in scored[:w_num]]
        elif policy == "CoBAS-full-preempt" and j_type == "HP" and len(active_spot) > 0:
            w_hat_hp = med_dur.get((m_req, "HP"), 1800.0) / 3600.0
            gain_est = w_num * g_req * w_hat_hp
            spot_cands = [
                ((t_now - st_sub) / 3600.0 * len(n_l) * g_s, sid)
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
                feas2 = [i for i in range(n_nodes) if models[i] == m_req and temp_fg[i] + 1e-9 >= g_req and temp_fc[i] + 1e-9 >= c_req]
                if len(feas2) >= w_num and (gain_est - est_cost) > 0:
                    for eid in evict_ids:
                        end_e, nl_e, gs_e, cs_e, sub_e = active_spot.pop(eid)
                        preempted.add(eid)                          # FIX
                        for ni in nl_e:
                            free_g[ni] += gs_e
                            free_c[ni] += cs_e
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
        "over_capacity_events": over_capacity_events,
    }


def build_block_inputs(nodes_df: pd.DataFrame, jobs_df: pd.DataFrame, models_list: list[str], node_frac: float):
    """Inputs of one regime exactly as in `_run_defense_spot26_v2` (node-count scaling, past-only prior, 8 test blocks)."""
    parts = []
    for m_name in models_list:
        m_nodes = nodes_df[nodes_df["gpu_model"] == m_name]
        parts.append(m_nodes.iloc[: max(1, int(round(len(m_nodes) * node_frac)))])
    sub_nodes = pd.concat(parts, ignore_index=True)
    sub_jobs = jobs_df[jobs_df["gpu_model"].isin(models_list)].sort_values("submit_time").reset_index(drop=True)
    sub_jobs["block_id"] = (sub_jobs["submit_time"] // BLOCK_LEN).astype(int)
    train_jobs = sub_jobs[sub_jobs["block_id"] % 3 == 0]
    med_dur = train_jobs.groupby(["gpu_model", "job_type"])["duration"].median().to_dict()
    test_blocks = sorted(b for b in sub_jobs["block_id"].unique() if b % 3 != 0)[:8]
    blocks = []
    for b_id in test_blocks:
        b0, b1 = b_id * BLOCK_LEN, (b_id + 1) * BLOCK_LEN
        blk = sub_jobs[(sub_jobs["submit_time"] >= b0) & (sub_jobs["submit_time"] < b1)].reset_index(drop=True)
        if len(blk) == 0:
            continue
        past = sub_jobs[sub_jobs["submit_time"] < b0]
        if len(past) < 20:
            past = train_jobs
        p_df = (past.assign(gr=past["gpu_request"].round(2), cr=past["cpu_request"].round(0))
                .groupby(["gpu_model", "gr", "cr"], as_index=False).size().sort_values("size", ascending=False).head(10))
        tw = float(p_df["size"].sum()) or 1.0
        probes = [(str(r["gpu_model"]), float(r["gr"]), float(r["cr"]), float(r["size"]) / tw) for _, r in p_df.iterrows()]
        blocks.append((int(b_id), blk, probes))
    return sub_nodes, med_dur, blocks


def summarise(rows: list[dict[str, Any]], version: str) -> list[dict[str, Any]]:
    df = pd.DataFrame([r for r in rows if r["version"] == version])
    cols = [c for c in METRICS + ["over_capacity_events", "block_id"] if c in df.columns]
    return df.groupby("policy", as_index=False)[cols].mean(numeric_only=True).to_dict(orient="records")


def gate_published(frozen_summary: dict[str, list[dict[str, Any]]], master: dict[str, Any], tol: float = 1e-6) -> dict[str, Any]:
    pub = master["spot26"]["v2_node_scaled_regimes"]
    worst, n = 0.0, 0
    for reg, rows in frozen_summary.items():
        pmap = {r["policy"]: r for r in pub[reg]}
        for r in rows:
            for m in METRICS:
                a, b = float(r[m]), float(pmap[r["policy"]][m])
                worst = max(worst, abs(a - b) / max(1.0, abs(b)))
                n += 1
    return {"pass": bool(worst <= tol), "max_rel_diff": worst, "n_values": n, "tol": tol}


def gate_non_preempting_identical(rows: list[dict[str, Any]]) -> dict[str, Any]:
    key = lambda r: (r["regime"], r["block_id"], r["policy"])  # noqa: E731
    frozen = {key(r): r for r in rows if r["version"] == "frozen"}
    fixed = {key(r): r for r in rows if r["version"] == "fixed"}
    diffs = [k for k in frozen if k[2] not in PREEMPTING and any(frozen[k][m] != fixed[k][m] for m in METRICS)]
    return {"pass": not diffs, "n_compared": sum(1 for k in frozen if k[2] not in PREEMPTING), "different": diffs[:10]}


_INPUTS: dict[str, Any] = {}        # regime -> (nodes, med_dur, blocks); filled before worker processes fork


def _run_task(task: tuple[str, int, str, str]) -> dict[str, Any]:
    """One (regime, block, policy, version) replay. Deterministic, so the worker count cannot change any number."""
    reg_name, bi, pol, version = task
    sub_nodes, med_dur, blocks = _INPUTS[reg_name]
    b_id, blk, probes = blocks[bi]
    if version == "frozen":
        from run_pai_spot_lingjun_helios import simulate_spot_block as fn
    else:
        fn = simulate_spot_block_fixed
    r = fn(sub_nodes, blk, probes, med_dur, pol)
    r.update({"regime": reg_name, "block_id": b_id, "policy": pol, "version": version})
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces/raw")
    ap.add_argument("--master-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1, help="worker processes; results do not depend on it")
    args = ap.parse_args()
    if platform.system() == "Darwin":
        print("ERROR: compute execution on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        return 2
    from run_pai_spot_lingjun_helios import simulate_spot_block as simulate_frozen

    t0 = time.monotonic()
    spot_dir = args.raw_root / "spot26/cluster-trace-v2026-spot-gpu"
    nodes_df = pd.read_csv(spot_dir / "node_info_df.csv")
    jobs_df = pd.read_csv(spot_dir / "job_info_df.csv")
    rows: list[dict[str, Any]] = []
    if args.jobs > 1:
        import multiprocessing as mp

        tasks = []
        for reg_name, models_list, node_frac in REGIMES:
            _INPUTS[reg_name] = build_block_inputs(nodes_df, jobs_df, models_list, node_frac)
            tasks += [(reg_name, bi, pol, version) for bi in range(len(_INPUTS[reg_name][2])) for pol in POLICIES for version in ("frozen", "fixed")]
        with mp.get_context("fork").Pool(args.jobs) as pool:       # same task order as the sequential loop below
            for n_done, r in enumerate(pool.imap(_run_task, tasks, chunksize=1), 1):
                rows.append(r)
                if n_done % 20 == 0 or n_done == len(tasks):
                    print(f"[Spot26 fixed] {n_done}/{len(tasks)} replays done at {time.monotonic() - t0:.0f}s", flush=True)
    else:
        for reg_name, models_list, node_frac in REGIMES:
            sub_nodes, med_dur, blocks = build_block_inputs(nodes_df, jobs_df, models_list, node_frac)
            for b_id, blk, probes in blocks:
                for pol in POLICIES:
                    for version, fn in (("frozen", simulate_frozen), ("fixed", simulate_spot_block_fixed)):
                        r = fn(sub_nodes, blk, probes, med_dur, pol)
                        r.update({"regime": reg_name, "block_id": b_id, "policy": pol, "version": version})
                        rows.append(r)
            print(f"[Spot26 fixed] {reg_name}: {len(blocks)} blocks done at {time.monotonic() - t0:.0f}s", flush=True)

    by_reg = lambda v: {reg: summarise([r for r in rows if r["regime"] == reg], v) for reg, _, _ in REGIMES}  # noqa: E731
    frozen_sum, fixed_sum = by_reg("frozen"), by_reg("fixed")
    g1 = gate_published(frozen_sum, json.loads(args.master_json.read_text()))
    g2 = gate_non_preempting_identical(rows)
    over = int(sum(r.get("over_capacity_events", 0) for r in rows if r["version"] == "fixed"))
    g3 = {"pass": over == 0, "over_capacity_events_fixed": over}
    payload = {"experiment": "spot26-E5-fixed", "deviation_note": "DEVIATION_SPOT26.md",
               "gates": {"G1_frozen_reproduces_published": g1, "G2_non_preempting_identical": g2, "G3_capacity_invariant": g3},
               "gates_pass": bool(g1["pass"] and g2["pass"] and g3["pass"]),
               "frozen_summary": frozen_sum, "fixed_summary": fixed_sum, "per_block_rows": rows, "jobs": args.jobs, "elapsed_s": round(time.monotonic() - t0, 1)}
    if not payload["gates_pass"]:
        print("GATES FAILED; nothing written:", json.dumps(payload["gates"], indent=2, default=str))
        return 3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    for reg in fixed_sum:
        fz = {r["policy"]: r for r in frozen_sum[reg]}
        for r in fixed_sum[reg]:
            print(f"{reg:26s} {r['policy']:20s} HP GPU-h frozen={fz[r['policy']]['admitted_hp_gpu_hours']:12.1f} fixed={r['admitted_hp_gpu_hours']:12.1f} "
                  f"preempted={r['preempted_spot_jobs']:.1f}")
    print(f"SPOT26_FIXED_DONE elapsed_s={payload['elapsed_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
