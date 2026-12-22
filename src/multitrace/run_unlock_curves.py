"""Unlock curves: action budget b -> newly admissible probe GPUs dY(b)   (experiment id `E2c`).

Post-freeze DESCRIPTIVE supplement, pre-registered in `PREREG_UNLOCK.md` (repository root).
That file must be committed before this script touches real data.

Layout expected on the compute host (never macOS, repository policy CV-GEN-01):
    {raw_root}/asi26/server_hourly/day=*/hour=*/part-000.parquet     raw ASI server table
    {derived_root}/asi26/server_hour/day=NNN.parquet                 per-priority host-hour table
    {derived_root}/pai20/pai_{machine_spec,task_table,instance_table}.parquet

The algorithmic core (everything above the "I/O" banner) is pure numpy and has no file access;
`tests/test_unlock_curves.py` exercises it on synthetic data only.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

INF = float("inf")
BOOT_SEED = 20261127

# ---------------------------------------------------------------------------------------------
# Pre-registered constants (PREREG_UNLOCK.md)
# ---------------------------------------------------------------------------------------------
ASI_PROBES: list[tuple[str, float, float]] = [("gpu1_cpu12", 1.0, 12.0), ("gpu8_cpu96", 8.0, 96.0)]
ASI_CORE_BUDGETS: list[float] = [0.0] + [float(2**j) for j in range(4, 23)] + [INF]
ASI_GPU_BUDGETS: list[float] = [0.0] + [float(2**j) for j in range(0, 18)] + [INF]
FRAC_BUDGETS: list[float] = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00]

PAI_PROBES: list[tuple[str, float, float, float]] = [
    ("1G_6C", 1.0, 6.0, 32.0),
    ("1G_12C", 1.0, 12.0, 32.0),
    ("2G_24C", 2.0, 24.0, 64.0),
    ("4G_48C", 4.0, 48.0, 128.0),
    ("8G_96C", 8.0, 96.0, 256.0),
]
PAI_INST_BUDGETS: list[float] = [0.0] + [float(2**j) for j in range(0, 13)] + [INF]
PAI_CORE_BUDGETS: list[float] = [0.0] + [float(2**j) for j in range(4, 18)] + [INF]
CPSAT_BUDGETS: list[int] = [0, 1, 2, 4, 8, 16, 32, 64]

# A-gate targets, copied from results_summary/master_summary.json (seen before pre-registration).
ASI_GATE: dict[str, dict[str, float]] = {
    "gpu1_cpu12": {"y_a0": 4932.79, "dy_a3_ub": 1167.16, "dy_a4_nonhp_req_all": 24535.58},
    "gpu8_cpu96": {"y_a0": 3748.56, "dy_a3_ub": 487.38, "dy_a4_nonhp_req_all": 17883.93},
}
ASI_GATE_TEST_DAYS = 82
PAI_GATE: dict[str, dict[str, float]] = {
    "1G_6C": {"y_base": 3634.5857142857144, "dy_a3_legacy": 7.185714285714286},
    "1G_12C": {"y_base": 3456.0285714285715, "dy_a3_legacy": 52.785714285714285},
    "2G_24C": {"y_base": 2974.8, "dy_a3_legacy": 64.22857142857143},
    "4G_48C": {"y_base": 1421.3714285714286, "dy_a3_legacy": 93.82857142857142},
    "8G_96C": {"y_base": 843.5428571428571, "dy_a3_legacy": 150.62857142857143},
}
PAI_GATE_CPSAT = {"n_misc_hosts": 280, "n_movable_cpu_only_instances": 342, "optimal_1G12C_probes_admitted": 475}

PROVENANCE: dict[str, str] = {
    "A1_cpu_add": "hypothetical-capacity",
    "A1_gpu_add": "hypothetical-capacity",
    "A3_ub_delete_cpuonly": "hypothetical-action+upper-bound",
    "A3_ub_delete_cpuonly_LPonly": "hypothetical-action+upper-bound",
    "A3_cluster_dest": "hypothetical-action",
    "A4_preempt_nonHP_reqbasis": "hypothetical-action",
    "A4_preempt_nonHP_usedbasis": "hypothetical-action",
    "A4_preempt_LPonly_reqbasis": "hypothetical-action",
    "A4_preempt_LPonly_usedbasis": "hypothetical-action",
    "pai_A3_integral": "hypothetical-action(destination-capacity=observed)",
    "pai_A3_legacy_aggregate": "hypothetical-action+upper-bound",
    "pai_A1_cpu_add": "hypothetical-capacity",
}
ASI_CORE_LINES = ["A1_cpu_add", "A3_ub_delete_cpuonly", "A3_ub_delete_cpuonly_LPonly", "A3_cluster_dest"]
ASI_GPU_LINES = [
    "A1_gpu_add",
    "A4_preempt_nonHP_reqbasis",
    "A4_preempt_nonHP_usedbasis",
    "A4_preempt_LPonly_reqbasis",
    "A4_preempt_LPonly_usedbasis",
]


# =============================================================================================
# Pure core 1: greedy paths, budget evaluation, relaxation bounds
# =============================================================================================
def _budget_index(cum_cost: np.ndarray, budgets: Iterable[float]) -> np.ndarray:
    """Number of greedy steps whose cumulative cost fits inside each budget."""
    b = np.asarray(list(budgets), dtype=float)
    if cum_cost.size == 0:
        return np.zeros(b.shape, dtype=np.int64)
    tol = 1e-9 + 1e-12 * np.abs(np.where(np.isfinite(b), b, 0.0))
    return np.searchsorted(cum_cost, b + tol, side="right").astype(np.int64)


def curve_at_budgets(cum_cost: np.ndarray, cum_value: np.ndarray, budgets: Iterable[float]) -> np.ndarray:
    """Value of the longest greedy prefix whose cumulative cost does not exceed each budget."""
    idx = _budget_index(cum_cost, budgets)
    if cum_cost.size == 0:
        return np.zeros(idx.shape, dtype=float)
    return np.where(idx > 0, cum_value[np.maximum(idx - 1, 0)], 0.0).astype(float)


def greedy_path_separable(
    first_cost: np.ndarray,
    n_steps: np.ndarray,
    step_cost: float,
    gain: float,
    host_rank: np.ndarray | None = None,
    order: str = "ratio",
) -> dict[str, np.ndarray]:
    """Greedy unlock path for one probe when Y is additive over hosts.

    Host i owns `n_steps[i]` steps. Its first step costs `first_cost[i]` (top up the remainder),
    every later step costs `step_cost`; each step gains `gain`. A step is only eligible once its
    predecessor on the same host has been taken.

    Order = gain/cost descending; ties: cheaper first, then host rank, then step index.
    Because all gains are equal, that ratio-greedy with precedence is the lexicographic order of
    (key, host_rank, step) with key = first_cost for a first step and max(first_cost, step_cost)
    for later steps: a host whose first step is dearer than `step_cost` is entered late, and its
    cheap follow-up steps are then taken immediately.

    Exact at every budget whenever first_cost <= step_cost on all hosts (convex host curves).
    Otherwise (over-committed hosts) it is a heuristic; see `fractional_upper_bound_separable`.

    order="envelope" is a second feasible path for the over-committed case: a host whose first
    step is dearer than `step_cost` is ranked by the AVERAGE cost of its whole run,
    (first_cost + (n-1)*step_cost) / n, i.e. in the order of the fractional relaxation. Convex
    hosts are ranked exactly as before, so both orders coincide when no host is over-committed.
    """
    first_cost = np.asarray(first_cost, dtype=float)
    n_steps = np.asarray(n_steps, dtype=np.int64)
    n_hosts = int(n_steps.size)
    if host_rank is None:
        host_rank = np.arange(n_hosts, dtype=np.int64)
    host_rank = np.asarray(host_rank)
    total = int(n_steps.sum()) if n_hosts else 0
    empty_f = np.zeros(0, dtype=float)
    empty_i = np.zeros(0, dtype=np.int64)
    if total == 0:
        return {"cum_cost": empty_f, "cum_gain": empty_f, "cost": empty_f, "host": empty_i, "step": empty_i}
    if np.any(n_steps < 0):
        raise ValueError("n_steps must be non-negative")
    h = np.repeat(np.arange(n_hosts, dtype=np.int64), n_steps)
    offs = np.cumsum(n_steps) - n_steps
    j = np.arange(total, dtype=np.int64) - np.repeat(offs, n_steps)
    f = first_cost[h]
    if not np.all(np.isfinite(f)) or np.any(f < 0) or step_cost <= 0:
        raise ValueError("step costs must be finite and non-negative")
    cost = np.where(j == 0, f, float(step_cost))
    if order == "ratio":
        key = np.where(j == 0, f, np.maximum(f, float(step_cost)))
    elif order == "envelope":
        n_h = n_steps[h].astype(float)
        avg = (f + (n_h - 1.0) * float(step_cost)) / n_h
        key = np.where(f > float(step_cost), avg, cost)
    else:
        raise ValueError(order)
    perm = np.lexsort((j, host_rank[h], key))
    cost_o = cost[perm]
    return {
        "cum_cost": np.cumsum(cost_o),
        "cum_gain": float(gain) * np.arange(1, total + 1, dtype=float),
        "cost": cost_o,
        "host": h[perm],
        "step": j[perm],
    }


def fractional_knapsack_curve(costs: np.ndarray, gains: np.ndarray, budgets: Iterable[float]) -> np.ndarray:
    """LP (fractional) knapsack value at each budget: an upper bound for any 0/1 selection."""
    costs = np.asarray(costs, dtype=float)
    gains = np.asarray(gains, dtype=float)
    b = np.asarray(list(budgets), dtype=float)
    keep = gains > 0
    costs, gains = costs[keep], gains[keep]
    free = costs <= 0
    base = float(gains[free].sum())
    costs, gains = costs[~free], gains[~free]
    if costs.size == 0:
        return np.full(b.shape, base, dtype=float)
    order = np.argsort(-(gains / costs), kind="stable")
    cc = np.concatenate([[0.0], np.cumsum(costs[order])])
    cg = np.concatenate([[0.0], np.cumsum(gains[order])])
    b_fin = np.where(np.isfinite(b), b, cc[-1])
    return base + np.interp(b_fin, cc, cg)


def fractional_upper_bound_separable(
    first_cost: np.ndarray, n_steps: np.ndarray, step_cost: float, gain: float, budgets: Iterable[float]
) -> np.ndarray:
    """Upper bound on the optimum of the separable problem at each budget.

    Each host's cumulative (cost, gain) curve is replaced by its upper concave envelope: hosts with
    first_cost <= step_cost keep their individual steps, the others become one bundle with average
    cost (first_cost + (n-1)*step_cost) / n per step. The envelopes are then filled fractionally.
    """
    first_cost = np.asarray(first_cost, dtype=float)
    n_steps = np.asarray(n_steps, dtype=np.int64)
    act = n_steps > 0
    f, n = first_cost[act], n_steps[act]
    convex = f <= float(step_cost) + 1e-12
    seg_cost = [f[convex]]
    seg_gain = [np.full(int(convex.sum()), float(gain))]
    n_follow = int((n[convex] - 1).sum())
    seg_cost.append(np.full(n_follow, float(step_cost)))
    seg_gain.append(np.full(n_follow, float(gain)))
    seg_cost.append(f[~convex] + (n[~convex] - 1) * float(step_cost))
    seg_gain.append(n[~convex] * float(gain))
    return fractional_knapsack_curve(np.concatenate(seg_cost), np.concatenate(seg_gain), budgets)


def greedy_knapsack_01(cost: np.ndarray, gain: np.ndarray, host_rank: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Greedy path over independent 0/1 host actions, positive-gain items only.

    Order = gain/cost descending (zero-cost items first); ties: cheaper first, then host rank.
    """
    cost = np.asarray(cost, dtype=float)
    gain = np.asarray(gain, dtype=float)
    if host_rank is None:
        host_rank = np.arange(cost.size, dtype=np.int64)
    idx = np.flatnonzero(gain > 0)
    if idx.size == 0:
        z = np.zeros(0, dtype=float)
        return {"cum_cost": z, "cum_gain": z, "item": np.zeros(0, dtype=np.int64)}
    c = np.maximum(cost[idx], 0.0)
    g = gain[idx]
    ratio = np.where(c > 0, g / np.where(c > 0, c, 1.0), INF)
    order = np.lexsort((np.asarray(host_rank)[idx], c, -ratio))
    return {"cum_cost": np.cumsum(c[order]), "cum_gain": np.cumsum(g[order]), "item": idx[order]}


def block_bootstrap_mean_ci(
    values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = BOOT_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over units with a percentile 95% CI from resampling whole blocks with replacement."""
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        v = v[:, None]
    blocks = np.asarray(blocks)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.zeros((uniq.size, v.shape[1]))
    np.add.at(sums, inv, v)
    cnts = np.bincount(inv, minlength=uniq.size).astype(float)
    mean = v.mean(axis=0)
    if uniq.size < 2 or n_boot <= 0:
        return mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
    boot = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return mean, lo, hi


def check_gate(name: str, value: float, target: float, rel_tol: float = 1e-6, abs_tol: float = 0.0) -> dict[str, Any]:
    tol = abs_tol + rel_tol * abs(target)
    return {
        "name": name,
        "value": float(value),
        "target": float(target),
        "abs_diff": float(abs(value - target)),
        "tolerance": float(tol),
        "pass": bool(abs(value - target) <= tol),
    }


# =============================================================================================
# Pure core 2: ASI host-hour (fluid, host-level) curves
# =============================================================================================
ASI_STATE_COLS = [
    "cap_gpu", "cap_cpu",
    # exact expressions of the existing E1 view (run_asi_xmaas.py:818-830), kept for bit parity
    "used_gpu_active", "standby_gpu", "req_gpu_hp", "cpu_v0_all", "cpu_v1_gpupods_only", "cpu_hp_only",
    # per-priority extras
    "used_hp", "used_lp", "used_ot",          # used + standby GPU hours
    "req_lp", "req_ot",                       # summed GPU requests
    "cpu_lp", "cpu_ot",                       # all CPU requests of that priority
    "cc_lp",                                  # CPU requests of CPU-only LP pods
    "pods_lp", "pods_ot",
]


def _slots(free_gpu: np.ndarray, free_cpu: np.ndarray, g: float, c: float) -> np.ndarray:
    # np.fmax mirrors DuckDB GREATEST, which ignores NULL
    return np.minimum(np.floor(np.fmax(0.0, free_gpu) / g), np.floor(np.fmax(0.0, free_cpu) / c))


def _line_record(
    out: dict[str, Any], line: str, path: dict[str, np.ndarray], abs_budgets: list[float], ub_abs: np.ndarray | None,
    alt_path: dict[str, np.ndarray] | None = None,
) -> None:
    cc, cg = path["cum_cost"], path["cum_gain"]
    total_cost = float(cc[-1]) if cc.size else 0.0
    out[f"{line}|dy_abs"] = curve_at_budgets(cc, cg, abs_budgets)
    if alt_path is not None:
        # second feasible plan; the pointwise maximum of two feasible plans is still feasible
        alt = curve_at_budgets(alt_path["cum_cost"], alt_path["cum_gain"], abs_budgets)
        out[f"{line}|dy_abs_envelope"] = alt
        out[f"{line}|dy_abs_best"] = np.maximum(out[f"{line}|dy_abs"], alt)
    frac_cost = np.asarray(FRAC_BUDGETS) * total_cost
    out[f"{line}|dy_frac"] = curve_at_budgets(cc, cg, frac_cost)
    out[f"{line}|frac_budget_cost"] = frac_cost
    out[f"{line}|total_cost"] = total_cost
    out[f"{line}|endpoint"] = float(cg[-1]) if cg.size else 0.0
    if ub_abs is not None:
        out[f"{line}|ub_abs"] = np.asarray(ub_abs, dtype=float)


def asi_hour_curves(
    st: dict[str, np.ndarray],
    cluster: np.ndarray,
    g: float,
    c: float,
    core_budgets: list[float] | None = None,
    gpu_budgets: list[float] | None = None,
) -> dict[str, Any]:
    """All ASI lines for one fleet-hour and one probe (g GPUs, c cores).

    `st` holds one float array per name in ASI_STATE_COLS; rows must be sorted by server_id (row
    index = host rank for tie-breaking). `cluster` holds integer cluster codes. Returns a flat dict
    of floats / fixed-length arrays so that hours can simply be summed.
    """
    core_budgets = ASI_CORE_BUDGETS if core_budgets is None else core_budgets
    gpu_budgets = ASI_GPU_BUDGETS if gpu_budgets is None else gpu_budgets
    cap_gpu, cap_cpu = st["cap_gpu"], st["cap_cpu"]
    n = cap_gpu.size
    rank = np.arange(n, dtype=np.int64)
    valid = np.isfinite(cap_gpu) & np.isfinite(cap_cpu)

    s_gpu = cap_gpu - st["used_gpu_active"] - st["standby_gpu"]      # unclipped GPU slack
    s_cpu = cap_cpu - st["cpu_v0_all"]                               # unclipped CPU slack (V0)
    s_gpu0 = np.nan_to_num(s_gpu, nan=0.0)
    s_cpu0 = np.nan_to_num(s_cpu, nan=0.0)
    kg0 = np.floor(np.fmax(0.0, s_gpu) / g)
    kc0 = np.floor(np.fmax(0.0, s_cpu) / c)
    k0 = np.minimum(kg0, kc0)
    out: dict[str, Any] = {"y0": float(g * k0.sum()), "n_hosts": float(n), "n_invalid_cap": float((~valid).sum())}

    def as_steps(k_after: np.ndarray) -> np.ndarray:
        return np.where(valid, np.maximum(0.0, k_after - k0), 0.0).astype(np.int64)

    first_cpu = c * (kc0 + 1.0) - s_cpu0       # in (0, c] unless the host is over-committed (> c)
    first_gpu = g * (kg0 + 1.0) - s_gpu0

    # ---- core-denominated lines -------------------------------------------------------------
    n_a1 = as_steps(kg0)
    p = greedy_path_separable(first_cpu, n_a1, c, g, rank)
    _line_record(
        out, "A1_cpu_add", p, core_budgets, fractional_upper_bound_separable(first_cpu, n_a1, c, g, core_budgets),
        greedy_path_separable(first_cpu, n_a1, c, g, rank, order="envelope"),
    )
    out["A1_cpu_add|overcommit_steps"] = float(n_a1[(first_cpu > c + 1e-9)].sum())

    kc1 = np.floor(np.fmax(0.0, cap_cpu - st["cpu_v1_gpupods_only"]) / c)
    n_a3 = as_steps(np.minimum(kg0, kc1))
    p3 = greedy_path_separable(first_cpu, n_a3, c, g, rank)
    _line_record(
        out, "A3_ub_delete_cpuonly", p3, core_budgets, fractional_upper_bound_separable(first_cpu, n_a3, c, g, core_budgets),
        greedy_path_separable(first_cpu, n_a3, c, g, rank, order="envelope"),
    )
    out["A3_ub_delete_cpuonly|overcommit_steps"] = float(n_a3[(first_cpu > c + 1e-9)].sum())

    kc_lp = np.floor(np.fmax(0.0, cap_cpu - (st["cpu_v0_all"] - st["cc_lp"])) / c)
    n_a3lp = as_steps(np.minimum(kg0, kc_lp))
    plp = greedy_path_separable(first_cpu, n_a3lp, c, g, rank)
    _line_record(
        out, "A3_ub_delete_cpuonly_LPonly", plp, core_budgets, fractional_upper_bound_separable(first_cpu, n_a3lp, c, g, core_budgets),
        greedy_path_separable(first_cpu, n_a3lp, c, g, rank, order="envelope"),
    )

    # A3 with a per-cluster destination cap: spare cores on non-source hosts of the same cluster
    spare = np.where(n_a3 == 0, np.fmax(0.0, s_cpu) - c * k0, 0.0)
    spare = np.where(np.isfinite(spare), np.maximum(spare, 0.0), 0.0)
    n_cl = int(cluster.max()) + 1 if n else 0
    dest_cap = np.bincount(cluster, weights=spare, minlength=n_cl) if n else np.zeros(0)
    if p3["cost"].size:
        cl_step = cluster[p3["host"]]
        o2 = np.argsort(cl_step, kind="stable")                    # keeps greedy order inside a cluster
        cs = np.cumsum(p3["cost"][o2])
        cl_sorted = cl_step[o2]
        grp_start = np.flatnonzero(np.r_[True, cl_sorted[1:] != cl_sorted[:-1]])
        grp_id = np.cumsum(np.r_[True, cl_sorted[1:] != cl_sorted[:-1]]) - 1
        base = np.r_[0.0, cs[grp_start[1:] - 1]] if grp_start.size > 1 else np.zeros(1)
        within = cs - base[grp_id]
        keep_sorted = within <= dest_cap[cl_sorted] + 1e-9         # monotone inside a cluster => prefix rule
        keep = np.zeros(p3["cost"].size, dtype=bool)
        keep[o2] = keep_sorted
        cost_k = p3["cost"][keep]
        pc_ = {"cum_cost": np.cumsum(cost_k), "cum_gain": g * np.arange(1, cost_k.size + 1, dtype=float)}
    else:
        pc_ = {"cum_cost": np.zeros(0), "cum_gain": np.zeros(0)}
    _line_record(out, "A3_cluster_dest", pc_, core_budgets, None)
    out["A3_cluster_dest|dest_cap_total"] = float(dest_cap.sum())

    # ---- GPU-denominated lines --------------------------------------------------------------
    n_g1 = np.where(valid & (cap_gpu > 0), np.maximum(0.0, kc0 - kg0), 0.0).astype(np.int64)
    pg1 = greedy_path_separable(first_gpu, n_g1, g, g, rank)
    _line_record(out, "A1_gpu_add", pg1, gpu_budgets, None)

    used_hp, used_lp, used_ot = st["used_hp"], st["used_lp"], st["used_ot"]
    scopes = {
        "nonHP": {
            "keep_req": st["req_gpu_hp"], "keep_used": used_hp, "keep_cpu": st["cpu_hp_only"],
            "ev_used": used_lp + used_ot, "ev_req": st["req_lp"] + st["req_ot"],
            "ev_pods": st["pods_lp"] + st["pods_ot"], "ev_cores": st["cpu_lp"] + st["cpu_ot"],
        },
        "LPonly": {
            "keep_req": st["req_gpu_hp"] + st["req_ot"], "keep_used": used_hp + used_ot,
            "keep_cpu": st["cpu_hp_only"] + st["cpu_ot"],
            "ev_used": used_lp, "ev_req": st["req_lp"], "ev_pods": st["pods_lp"], "ev_cores": st["cpu_lp"],
        },
    }
    for scope, s in scopes.items():
        cfree = cap_cpu - s["keep_cpu"]
        ev_used = np.nan_to_num(s["ev_used"], nan=0.0)
        for basis in ("req", "used"):
            line = f"A4_preempt_{scope}_{basis}basis"
            gfree = cap_gpu - (s["keep_req"] if basis == "req" else s["keep_used"])
            k_gc = _slots(gfree, cfree, g, c)
            k_g = np.minimum(np.floor(np.fmax(0.0, gfree) / g), kc0)
            k_c = np.minimum(kg0, np.floor(np.fmax(0.0, cfree) / c))
            gain = g * (k_gc - k0)
            path = greedy_knapsack_01(ev_used, gain, rank)
            ub = fractional_knapsack_curve(ev_used, gain, gpu_budgets)
            _line_record(out, line, path, gpu_budgets, ub)
            pos = gain > 0
            out[f"{line}|sum_all_hosts"] = float(gain.sum())
            out[f"{line}|zero_cost_gain"] = float(gain[pos & (ev_used <= 0)].sum())
            out[f"{line}|max_single_host_gain"] = float(gain.max()) if n else 0.0
            out[f"{line}|evictable_gpu_total"] = float(ev_used.sum())
            out[f"{line}|evictable_gpu_req_total"] = float(np.nan_to_num(s["ev_req"]).sum())
            # secondary axes along the same greedy path (never merged into one cost)
            it = path["item"]
            for sec in ("ev_req", "ev_pods", "ev_cores"):
                cum = np.cumsum(np.nan_to_num(s[sec])[it]) if it.size else np.zeros(0)
                out[f"{line}|{sec}_abs"] = curve_at_budgets(path["cum_cost"], cum, gpu_budgets)
            # fractions of the hour's total evictable GPU (rule A2: first-1% segment)
            ev_frac = np.asarray(FRAC_BUDGETS) * float(ev_used.sum())
            out[f"{line}|dy_evfrac"] = curve_at_budgets(path["cum_cost"], path["cum_gain"], ev_frac)
            out[f"{line}|evfrac_budget"] = ev_frac
            # 2x2 decomposition over all hosts
            d_g = float(g * (k_g - k0).sum())
            d_c = float(g * (k_c - k0).sum())
            d_gc = float(gain.sum())
            out[f"decomp_{scope}_{basis}basis|dG"] = d_g
            out[f"decomp_{scope}_{basis}basis|dC"] = d_c
            out[f"decomp_{scope}_{basis}basis|dGC"] = d_gc
            out[f"decomp_{scope}_{basis}basis|interaction"] = d_gc - d_g - d_c
    return out


def accumulate(total: dict[str, Any], part: dict[str, Any]) -> None:
    for k, v in part.items():
        if k in total:
            total[k] = total[k] + v
        else:
            total[k] = np.array(v, dtype=float, copy=True) if isinstance(v, np.ndarray) else float(v)


# =============================================================================================
# Pure core 3: PAI20 instance-level relocation onto real CPU-only hosts
# =============================================================================================
def pai_slots(free_gpu: np.ndarray, free_cpu: np.ndarray, free_mem: np.ndarray, pg: float, pc: float, pm: float) -> np.ndarray:
    return np.minimum(
        np.floor(np.maximum(0.0, free_gpu)) // pg,
        np.minimum(np.floor(np.maximum(0.0, free_cpu) / pc), np.floor(np.maximum(0.0, free_mem) / pm)),
    )


def pai_legacy_a3_aggregate(
    free_gpu: np.ndarray, free_cpu: np.ndarray, free_mem: np.ndarray,
    reloc_cpu_by_host: np.ndarray, pool_free_cpu: float, pg: float, pc: float, pm: float,
) -> tuple[float, float]:
    """Literal re-implementation of run_pai_spot_lingjun_helios.py:231-259 (aggregate, continuous).

    Hosts are visited in machine-table order; each one sheds all of its CPU-only cores until the
    summed free cores of the CPU pool are used up. No per-destination packing, no memory check.
    Returns (y_base, dy_a3).
    """
    base_slots = np.minimum(np.floor(free_gpu) // pg, np.minimum(np.floor(free_cpu / pc), np.floor(free_mem / pm)))
    y_base = float(np.sum(base_slots) * pg)
    rem = float(pool_free_cpu)
    freed = np.zeros(len(free_gpu))
    for i in range(len(free_gpu)):
        avail = float(reloc_cpu_by_host[i])
        if avail > 0 and rem > 0:
            moved = min(avail, rem)
            freed[i] = moved
            rem -= moved
    s_a3 = np.minimum(np.floor(free_gpu) // pg, np.minimum(np.floor((free_cpu + freed) / pc), np.floor(free_mem / pm)))
    return y_base, float(np.sum(s_a3) * pg - y_base)


def greedy_relocation_integral(
    src_free_gpu: np.ndarray, src_slack_cpu: np.ndarray, src_slack_mem: np.ndarray,
    inst_host: np.ndarray, inst_cpu: np.ndarray, inst_mem: np.ndarray,
    dst_free_cpu: np.ndarray, dst_free_mem: np.ndarray,
    pg: float, pc: float, pm: float, cost_unit: str = "cores",
) -> dict[str, Any]:
    """Instance-level greedy relocation with first-fit packing on the destination hosts.

    Sources are visited as "blocks": the shortest run of a host's next instances (largest cores
    first, ties by input order) that raises that host's admissible probe count. Blocks are ranked
    by gain/cost descending, ties: cheaper first, then host index. A block is committed only if
    every instance fits, first-fit in destination order, on CPU and memory; otherwise that source
    host stops. Moving an instance releases its CPU and memory on the source.
    `src_slack_*` may be negative (over-committed host); slots clip at zero.
    """
    if cost_unit not in ("cores", "instances"):
        raise ValueError(cost_unit)
    n_src = len(src_free_gpu)
    inst_host = np.asarray(inst_host, dtype=np.int64)
    inst_cpu = np.asarray(inst_cpu, dtype=float)
    inst_mem = np.asarray(inst_mem, dtype=float)
    order = np.lexsort((np.arange(inst_host.size), -inst_cpu, inst_host))
    per_host: list[np.ndarray] = [np.zeros(0, dtype=np.int64)] * n_src
    if order.size:
        hs = inst_host[order]
        cuts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        ends = np.r_[cuts[1:], hs.size]
        for a, b in zip(cuts, ends):
            per_host[int(hs[a])] = order[a:b]

    kgpu = np.floor(np.maximum(0.0, np.asarray(src_free_gpu, dtype=float))) // pg
    s_cpu = np.asarray(src_slack_cpu, dtype=float).copy()
    s_mem = np.asarray(src_slack_mem, dtype=float).copy()

    def slots_of(h: int, cpu: float, mem: float) -> float:
        return min(kgpu[h], math.floor(max(0.0, cpu) / pc), math.floor(max(0.0, mem) / pm))

    cur = np.array([slots_of(h, s_cpu[h], s_mem[h]) for h in range(n_src)], dtype=float)
    y_base = float(cur.sum() * pg)
    ptr = np.zeros(n_src, dtype=np.int64)

    def next_block(h: int) -> tuple[float, float, int, int, int, float, float] | None:
        if cur[h] >= kgpu[h]:
            return None
        ids = per_host[h]
        cpu, mem, cores = s_cpu[h], s_mem[h], 0.0
        for q in range(int(ptr[h]), ids.size):
            cpu += inst_cpu[ids[q]]
            mem += inst_mem[ids[q]]
            cores += inst_cpu[ids[q]]
            new = slots_of(h, cpu, mem)
            if new > cur[h]:
                n_inst = q + 1 - int(ptr[h])
                gain = (new - cur[h]) * pg
                cost = cores if cost_unit == "cores" else float(n_inst)
                return (-gain / max(cost, 1e-12), cost, h, q + 1, n_inst, cores, gain)
        return None

    heap: list[tuple[float, float, int, int, int, float, float]] = []
    for h in range(n_src):
        if per_host[h].size:
            blk = next_block(h)
            if blk is not None:
                heapq.heappush(heap, blk)

    d_cpu = np.asarray(dst_free_cpu, dtype=float).copy()
    d_mem = np.asarray(dst_free_mem, dtype=float).copy()
    cum_inst: list[float] = []
    cum_cores: list[float] = []
    cum_dy: list[float] = []
    assign_inst: list[int] = []
    assign_dst: list[int] = []
    t_inst = t_cores = t_dy = 0.0
    n_blocked_hosts = 0
    while heap:
        _, _, h, end, n_inst, cores, gain = heapq.heappop(heap)
        ids = per_host[h][int(ptr[h]):end]
        t_cpu, t_mem = d_cpu.copy(), d_mem.copy()
        placed: list[int] = []
        ok = True
        for i in ids:
            fit = (t_cpu >= inst_cpu[i] - 1e-9) & (t_mem >= inst_mem[i] - 1e-9)
            if not fit.any():
                ok = False
                break
            d = int(np.argmax(fit))
            t_cpu[d] -= inst_cpu[i]
            t_mem[d] -= inst_mem[i]
            placed.append(d)
        if not ok:
            n_blocked_hosts += 1
            continue                                   # this source host stops here
        d_cpu, d_mem = t_cpu, t_mem
        s_cpu[h] += float(inst_cpu[ids].sum())
        s_mem[h] += float(inst_mem[ids].sum())
        cur[h] += gain / pg
        ptr[h] = end
        t_inst += n_inst
        t_cores += cores
        t_dy += gain
        cum_inst.append(t_inst)
        cum_cores.append(t_cores)
        cum_dy.append(t_dy)
        assign_inst.extend(int(i) for i in ids)
        assign_dst.extend(placed)
        blk = next_block(h)
        if blk is not None:
            heapq.heappush(heap, blk)
    return {
        "y_base": y_base,
        "cum_instances": np.asarray(cum_inst, dtype=float),
        "cum_cores": np.asarray(cum_cores, dtype=float),
        "cum_dy": np.asarray(cum_dy, dtype=float),
        "assign_inst": np.asarray(assign_inst, dtype=np.int64),
        "assign_dst": np.asarray(assign_dst, dtype=np.int64),
        "dst_free_cpu_after": d_cpu,
        "dst_free_mem_after": d_mem,
        "n_blocked_hosts": n_blocked_hosts,
    }


# =============================================================================================
# Pure core 4: budgeted CP-SAT check and the greedy inside the same relaxed model
# =============================================================================================
def baseline_probes_relaxed(sub: dict[str, Any], pg: int = 1, pc: int = 12) -> int:
    return int(sum(min(int(fg) // pg, int(fc) // pc) for fg, fc in zip(sub["fg"], sub["fc_base"])))


def solve_cpsat_relocation_budget(
    sub: dict[str, Any], k: int, pg: int = 1, pc: int = 12, max_deterministic_time: float = 10.0, seed: int = 42
) -> dict[str, Any]:
    """Exact check: at most `k` CPU-only instance moves out of the sub-instance hosts.

    Same model as `solve_cpsat_relocation_subinstance` (run_pai_spot_lingjun_helios.py:301-340)
    with the hard-coded budget 20 turned into `k` (k=0 gives the baseline) and the probe made a
    parameter (pg=1, pc=12 reproduces the original exactly).

    NOTE: the destination side is ONE aggregate constraint (sum of ceil(cores) of moved instances
    <= summed free cores of the CPU pool). There is no per-destination packing and no memory, so
    this model is a RELAXATION of the real relocation problem: its optimum is an upper bound.
    """
    from ortools.sat.python import cp_model

    n_inst = len(sub["inst_host"])
    model = cp_model.CpModel()
    mv = [model.NewBoolVar(f"mv_{i}") for i in range(n_inst)]
    if n_inst:
        model.Add(sum(mv) <= int(k))
        model.Add(sum(int(sub["inst_cost"][i]) * mv[i] for i in range(n_inst)) <= int(sub["pool_free"]))
    by_host: dict[int, list[int]] = {}
    for i in range(n_inst):
        by_host.setdefault(int(sub["inst_host"][i]), []).append(i)
    k_vars = []
    for h in range(len(sub["fg"])):
        kv = model.NewIntVar(0, int(sub["fg"][h]) // int(pg), f"k_{h}")
        freed = sum(int(sub["inst_freed"][i]) * mv[i] for i in by_host.get(h, []))
        model.Add(int(pc) * kv <= int(sub["fc_base"][h]) + freed)
        k_vars.append(kv)
    model.Maximize(sum(k_vars) if k_vars else 0)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = int(seed)
    solver.parameters.max_deterministic_time = float(max_deterministic_time)
    status = solver.Solve(model)
    ok = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    probes = int(round(solver.ObjectiveValue())) if ok else None
    return {
        "status": solver.StatusName(status),
        "budget_moves": int(k),
        "probes_admitted": probes,
        "gpus_admitted": (probes * int(pg)) if probes is not None else None,
        "moves_used": int(sum(solver.Value(v) for v in mv)) if ok else None,
    }


def greedy_relocation_relaxed(sub: dict[str, Any], k: int, pg: int = 1, pc: int = 12) -> dict[str, Any]:
    """Budget-aware block greedy inside the SAME relaxed model as the CP-SAT check.

    Per host, instances are taken largest freed cores first; a block is the shortest run that adds
    at least one probe. Blocks are ranked by probes gained per move (ties: fewer moves, then host).
    A block that does not fit the remaining move budget or the remaining pool cores ends its host.
    """
    n_h = len(sub["fg"])
    freed_all = np.asarray(sub["inst_freed"], dtype=np.int64)
    cost_all = np.asarray(sub["inst_cost"], dtype=np.int64)
    host_all = np.asarray(sub["inst_host"], dtype=np.int64)
    per_host: list[list[int]] = [[] for _ in range(n_h)]
    for i in np.lexsort((np.arange(host_all.size), -freed_all, host_all)):
        per_host[int(host_all[i])].append(int(i))
    cap = [int(sub["fg"][h]) // pg for h in range(n_h)]
    fc = [int(sub["fc_base"][h]) for h in range(n_h)]
    cur = [min(cap[h], fc[h] // pc) for h in range(n_h)]
    base = int(sum(cur))
    ptr = [0] * n_h

    def next_block(h: int) -> tuple[float, int, int, int, int, int] | None:
        if cur[h] >= cap[h]:
            return None
        freed = fc[h]
        pool_cost = 0
        for q in range(ptr[h], len(per_host[h])):
            i = per_host[h][q]
            freed += int(freed_all[i])
            pool_cost += int(cost_all[i])
            new = min(cap[h], freed // pc)
            if new > cur[h]:
                moves = q + 1 - ptr[h]
                return (-(new - cur[h]) / moves, moves, h, q + 1, pool_cost, new - cur[h])
        return None

    heap = [b for b in (next_block(h) for h in range(n_h)) if b is not None]
    heapq.heapify(heap)
    rem_moves, rem_pool = int(k), int(sub["pool_free"])
    gained = moves_used = 0
    while heap:
        _, moves, h, end, pool_cost, dgain = heapq.heappop(heap)
        if moves > rem_moves or pool_cost > rem_pool:
            continue
        rem_moves -= moves
        rem_pool -= pool_cost
        moves_used += moves
        gained += dgain
        fc[h] += int(sum(int(freed_all[i]) for i in per_host[h][ptr[h]:end]))
        cur[h] += dgain
        ptr[h] = end
        blk = next_block(h)
        if blk is not None:
            heapq.heappush(heap, blk)
    return {"probes_admitted": base + gained, "gpus_admitted": (base + gained) * pg, "moves_used": moves_used, "baseline_probes": base}


def regret(opt: int, greedy: int, base: int) -> float:
    d_opt = opt - base
    return 0.0 if d_opt <= 0 else float((d_opt - (greedy - base)) / d_opt)


# =============================================================================================
# I/O layer (compute hosts only)
# =============================================================================================
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _save(results_root: Path, dataset: str, split: str, arm: str, payload: dict[str, Any], metrics: list[dict[str, Any]], remote_results: str | None) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_pai_spot_lingjun_helios import save_experiment_output  # noqa: E402

    out_dir = save_experiment_output(results_root, dataset, "E2c", split, arm, _jsonable(payload), metrics)
    if remote_results:
        rel = out_dir.relative_to(results_root)
        subprocess.run(["rclone", "copy", str(out_dir), f"{remote_results}/{rel}", "--transfers", "4", "--retries", "8"], check=True)
    return out_dir


def _rclone_pull(src: str, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rclone", "copy", src, str(dst), "--transfers", "12", "--checkers", "16", "--drive-chunk-size", "128M", "--retries", "8", "--low-level-retries", "15"],
        check=True,
    )


def _index_days(root: Path, pattern: str) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(root.glob(pattern)):
        m = re.search(r"day=(\d+)", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def _summarise(per_unit: list[dict[str, Any]], blocks: np.ndarray, scale: float, n_boot: int) -> dict[str, Any]:
    """Mean over units (and block-bootstrap 95% CI) of every key, after dividing by `scale`."""
    out: dict[str, Any] = {}
    for key in per_unit[0].keys():
        mat = np.stack([np.atleast_1d(np.asarray(u[key], dtype=float)) for u in per_unit]) / scale
        mean, lo, hi = block_bootstrap_mean_ci(mat, blocks, n_boot=n_boot)
        scalar = mat.shape[1] == 1 and not isinstance(per_unit[0][key], np.ndarray)
        out[key] = {
            "mean": float(mean[0]) if scalar else mean,
            "ci95_lo": float(lo[0]) if scalar else lo,
            "ci95_hi": float(hi[0]) if scalar else hi,
        }
    return out


# ---------------------------------------------------------------------------------------------
# ASI26
# ---------------------------------------------------------------------------------------------
def asi_unlock_curve_fluid(
    raw_root: Path, derived_root: Path, results_root: Path, remote_results: str | None = None,
    smoke_days: int | None = None, n_boot: int = 2000,
) -> dict[str, Any]:
    import duckdb
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_asi_xmaas import asi_day_split  # noqa: E402  (single source of truth for the split)

    t0 = time.monotonic()
    srv_days = _index_days(raw_root / "asi26" / "server_hourly", "day=*")
    der_days = _index_days(derived_root / "asi26" / "server_hour", "day=*.parquet")
    test_days = [d for d in range(185) if asi_day_split(d) == "test"]
    run_days = test_days if smoke_days is None else test_days[: int(smoke_days)]
    missing = [d for d in run_days if d not in srv_days or d not in der_days]
    if missing:
        raise FileNotFoundError(f"ASI test days missing in server_hourly/server_hour: {missing[:20]} (n={len(missing)})")

    con = duckdb.connect()
    con.execute("SET threads=2; SET preserve_insertion_order=true; SET disabled_optimizers='filter_pushdown';")
    per_day: dict[str, list[dict[str, Any]]] = {p[0]: [] for p in ASI_PROBES}
    n_hours_by_day: list[int] = []
    for d in run_days:
        srv_glob = str(srv_days[d] / "hour=*" / "part-000.parquet")
        df = con.execute(f"""
            SELECT
                CAST(s.hour AS INTEGER) AS hour,
                CAST(s.server_id AS VARCHAR) AS server_id,
                CAST(s.cluster_id AS VARCHAR) AS cluster_id,
                CAST(s.gpu_count AS DOUBLE) AS cap_gpu,
                CAST(s.cpu_capacity_cores AS DOUBLE) AS cap_cpu,
                COALESCE(d.HP_used_gpu_hours + d.LP_used_gpu_hours + d.Other_used_gpu_hours, 0.0) AS used_gpu_active,
                COALESCE(d.HP_standby_gpu_hours + d.LP_standby_gpu_hours + d.Other_standby_gpu_hours, 0.0) AS standby_gpu,
                COALESCE(d.HP_gpu_req, 0.0) AS req_gpu_hp,
                COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly
                       + d.LP_cpu_req_gpu_pods + d.LP_cpu_req_cpuonly
                       + d.Other_cpu_req_gpu_pods + d.Other_cpu_req_cpuonly, 0.0) AS cpu_v0_all,
                COALESCE(d.HP_cpu_req_gpu_pods + d.LP_cpu_req_gpu_pods + d.Other_cpu_req_gpu_pods, 0.0) AS cpu_v1_gpupods_only,
                COALESCE(d.HP_cpu_req_gpu_pods + d.HP_cpu_req_cpuonly, 0.0) AS cpu_hp_only,
                COALESCE(d.HP_used_gpu_hours + d.HP_standby_gpu_hours, 0.0) AS used_hp,
                COALESCE(d.LP_used_gpu_hours + d.LP_standby_gpu_hours, 0.0) AS used_lp,
                COALESCE(d.Other_used_gpu_hours + d.Other_standby_gpu_hours, 0.0) AS used_ot,
                COALESCE(d.LP_gpu_req, 0.0) AS req_lp,
                COALESCE(d.Other_gpu_req, 0.0) AS req_ot,
                COALESCE(d.LP_cpu_req_gpu_pods + d.LP_cpu_req_cpuonly, 0.0) AS cpu_lp,
                COALESCE(d.Other_cpu_req_gpu_pods + d.Other_cpu_req_cpuonly, 0.0) AS cpu_ot,
                COALESCE(d.LP_cpu_req_cpuonly, 0.0) AS cc_lp,
                COALESCE(d.LP_gpu_pods + d.LP_cpuonly_pods, 0.0) AS pods_lp,
                COALESCE(d.Other_gpu_pods + d.Other_cpuonly_pods, 0.0) AS pods_ot
            FROM read_parquet('{srv_glob}', hive_partitioning=true, union_by_name=true) s
            LEFT JOIN read_parquet('{der_days[d]}', union_by_name=true) d
              ON CAST(s.server_id AS VARCHAR) = CAST(d.server_id AS VARCHAR)
             AND CAST(s.day AS INTEGER) = CAST(d.day AS INTEGER)
             AND CAST(s.hour AS INTEGER) = CAST(d.hour AS INTEGER)
            ORDER BY hour, server_id
        """).df()
        hours = df["hour"].to_numpy()
        cuts = np.flatnonzero(np.r_[True, hours[1:] != hours[:-1]])
        ends = np.r_[cuts[1:], hours.size]
        n_hours_by_day.append(int(cuts.size))
        cl_codes = pd.factorize(df["cluster_id"].fillna("NA"))[0].astype(np.int64)
        cols = {c: df[c].to_numpy(dtype=float) for c in ASI_STATE_COLS}
        day_tot: dict[str, dict[str, Any]] = {p[0]: {} for p in ASI_PROBES}
        for a, b in zip(cuts, ends):
            st = {c: v[a:b] for c, v in cols.items()}
            cl = pd.factorize(cl_codes[a:b])[0].astype(np.int64)
            for p_id, g, c in ASI_PROBES:
                accumulate(day_tot[p_id], asi_hour_curves(st, cl, g, c))
        for p_id in day_tot:
            per_day[p_id].append(day_tot[p_id])
        print(f"[E2c/ASI] day={d:03d} hours={cuts.size} rows={len(df)} elapsed={time.monotonic()-t0:.0f}s", flush=True)
    con.close()

    blocks = np.asarray([d // 7 for d in run_days])
    # same aggregation as run_asi_xmaas.py:898-900: daily sum over hours / 24, mean over test days
    summary = {p_id: _summarise(per_day[p_id], blocks, 24.0, n_boot) for p_id in per_day}

    gates: list[dict[str, Any]] = [check_gate("n_test_days", len(run_days), ASI_GATE_TEST_DAYS)]
    for p_id, tgt in ASI_GATE.items():
        s = summary[p_id]
        gates.append(check_gate(f"{p_id}:y_a0", s["y0"]["mean"], tgt["y_a0"], abs_tol=0.005))
        gates.append(check_gate(f"{p_id}:dy_a3_ub", s["A3_ub_delete_cpuonly|endpoint"]["mean"], tgt["dy_a3_ub"], abs_tol=0.005))
        gates.append(check_gate(f"{p_id}:dy_a4_nonhp_req_all", s["A4_preempt_nonHP_reqbasis|sum_all_hosts"]["mean"], tgt["dy_a4_nonhp_req_all"], abs_tol=0.005))
    gate_pass = all(x["pass"] for x in gates)

    def _tot(p_id: str, key: str) -> np.ndarray:
        return np.sum([np.atleast_1d(np.asarray(u[key], dtype=float)) for u in per_day[p_id]], axis=0)

    rules: dict[str, Any] = {}
    i1 = FRAC_BUDGETS.index(0.01)
    for p_id, _, _ in ASI_PROBES:
        r: dict[str, Any] = {}
        for scope in ("nonHP", "LPonly"):
            for basis in ("req", "used"):
                line = f"A4_preempt_{scope}_{basis}basis"
                ev = float(_tot(p_id, f"{line}|evictable_gpu_total")[0])
                b1 = float(_tot(p_id, f"{line}|evfrac_budget")[i1])
                dec = f"decomp_{scope}_{basis}basis"
                d_gc = float(_tot(p_id, f"{dec}|dGC")[0])
                r[line] = {
                    "gross_ratio_all_hosts": float(_tot(p_id, f"{line}|sum_all_hosts")[0]) / ev if ev > 0 else None,
                    "gross_ratio_positive_hosts": float(_tot(p_id, f"{line}|endpoint")[0]) / ev if ev > 0 else None,
                    "gross_ratio_first_1pct": float(_tot(p_id, f"{line}|dy_evfrac")[i1]) / b1 if b1 > 0 else None,
                    "interaction_share": float(_tot(p_id, f"{dec}|interaction")[0]) / d_gc if d_gc != 0 else None,
                }
        rules[p_id] = r
    head = rules["gpu1_cpu12"]["A4_preempt_nonHP_usedbasis"]
    rule_outcomes = {
        "A2_displacement": (head["gross_ratio_all_hosts"] is not None and head["gross_ratio_all_hosts"] <= 1.0),
        "A2_net_unlock_first_1pct": (head["gross_ratio_first_1pct"] is not None and head["gross_ratio_first_1pct"] > 1.0),
        "A3_interaction_ge_50pct": (head["interaction_share"] is not None and head["interaction_share"] >= 0.5),
        "A5_overcommit_steps_present": bool(float(_tot("gpu1_cpu12", "A3_ub_delete_cpuonly|overcommit_steps")[0]) > 0),
    }

    payload = {
        "experiment": "E2c",
        "prereg": "PREREG_UNLOCK.md",
        "status": "post-freeze descriptive supplement; state=observed(hourly aggregate), actions=hypothetical",
        "split": "test" if smoke_days is None else "smoke",
        "days": run_days,
        "n_hours_by_day": n_hours_by_day,
        "aggregation": "daily sum over hours / 24, mean over days; CI = 7-day block bootstrap",
        "budgets": {"cores": ASI_CORE_BUDGETS, "gpus": ASI_GPU_BUDGETS, "fraction_of_line_total": FRAC_BUDGETS},
        "line_units": {**{ln: "cores" for ln in ASI_CORE_LINES}, **{ln: "evicted_or_added_gpus" for ln in ASI_GPU_LINES}},
        "provenance": {k: v for k, v in PROVENANCE.items() if not k.startswith("pai_")},
        "gate": {"pass": gate_pass, "checks": gates},
        "ratios_and_decomposition": rules,
        "prereg_rule_outcomes": rule_outcomes,
        "mean_hourly": summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if smoke_days is None and not gate_pass:
        print(json.dumps(_jsonable({"A_gate": gates}), indent=2), file=sys.stderr)
        raise SystemExit("[E2c/ASI] A-gate FAILED: endpoints do not reproduce master_summary.json; no result written (exit 3)")
    out_dir = _save(
        results_root, "asi26", payload["split"], "unlock-curves-fluid-host-level", payload,
        [{"name": "dy_a3_ub_endpoint_gpu1_cpu12", "value": float(summary["gpu1_cpu12"]["A3_ub_delete_cpuonly|endpoint"]["mean"]), "unit": "GPUs", "provenance": "hypothetical-action+upper-bound"}],
        None,
    )
    rows = []
    for p_id, days_rows in per_day.items():
        for d, rec in zip(run_days, days_rows):
            for k, v in rec.items():
                for bi, val in enumerate(np.atleast_1d(np.asarray(v, dtype=float))):
                    rows.append((d, p_id, k, bi, float(val)))
    pd.DataFrame(rows, columns=["day", "probe", "key", "budget_idx", "daily_sum"]).to_parquet(out_dir / "by_day.parquet", index=False, compression="zstd")
    if remote_results:
        rel = out_dir.relative_to(results_root)
        subprocess.run(["rclone", "copy", str(out_dir), f"{remote_results}/{rel}", "--transfers", "4", "--retries", "8"], check=True)
    print(f"[E2c/ASI] done in {payload['elapsed_s']}s -> {out_dir}", flush=True)
    return payload


# ---------------------------------------------------------------------------------------------
# PAI20
# ---------------------------------------------------------------------------------------------
def load_pai20(pai_der: Path) -> tuple[Any, Any]:
    """Machine table and placed instance intervals; SQL copied from run_pai_spot_lingjun_helios.py:124-164."""
    import duckdb

    need = [pai_der / f"{n}.parquet" for n in ("pai_machine_spec", "pai_instance_table", "pai_task_table")]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise FileNotFoundError(f"PAI20 parquet missing (run run_pai_spot_lingjun_helios.py first to build them): {miss}")
    con = duckdb.connect()
    con.execute("SET threads=4; SET preserve_insertion_order=true;")
    mach = con.execute(f"""
        SELECT
            machine,
            COALESCE(NULLIF(gpu_type, ''), 'CPU') AS pool,
            TRY_CAST(cap_cpu AS DOUBLE) AS cap_cpu,
            TRY_CAST(cap_mem AS DOUBLE) AS cap_mem,
            COALESCE(TRY_CAST(cap_gpu AS DOUBLE), 0.0) AS cap_gpu
        FROM '{pai_der / "pai_machine_spec.parquet"}'
    """).df()
    intervals = con.execute(f"""
        SELECT
            i.machine AS machine,
            TRY_CAST(i.start_time AS DOUBLE) AS start_s,
            COALESCE(TRY_CAST(i.end_time AS DOUBLE), TRY_CAST(t.end_time AS DOUBLE)) AS end_s,
            TRY_CAST(t.start_time AS DOUBLE) AS task_submit_s,
            COALESCE(TRY_CAST(t.plan_cpu AS DOUBLE), 0.0) / 100.0 AS req_cpu,
            COALESCE(TRY_CAST(t.plan_mem AS DOUBLE), 0.0) AS req_mem,
            COALESCE(TRY_CAST(t.plan_gpu AS DOUBLE), 0.0) / 100.0 AS req_gpu,
            i.inst_name AS inst_name
        FROM '{pai_der / "pai_instance_table.parquet"}' i
        JOIN '{pai_der / "pai_task_table.parquet"}' t
          ON i.job_name = t.job_name AND i.task_name = t.task_name
        WHERE i.machine IS NOT NULL AND i.machine != ''
          AND TRY_CAST(i.start_time AS DOUBLE) IS NOT NULL
    """).df()
    con.close()
    iv = intervals.dropna(subset=["end_s"]).copy()
    iv = iv[iv["end_s"] > iv["start_s"]]
    return mach, iv


def pai_test_snapshots(iv: Any) -> tuple[np.ndarray, list[tuple[int, float, int]]]:
    """Same 96 snapshot times and 3-day TRAIN/TEST blocks as run_pai_spot_lingjun_helios.py:166-192."""
    t_min = float(np.percentile(iv["start_s"], 5))
    t_max = float(np.percentile(iv["end_s"], 95))
    snap_times = np.linspace(t_min, t_max, 96)
    test = []
    for s_idx, ts in enumerate(snap_times):
        block_id = int((ts - t_min) // (3 * 86400))
        if (block_id % 4) != 0:
            test.append((s_idx, float(ts), block_id))
    return snap_times, test


def build_misc_subinstance(mach: Any, iv: Any, ts: float, pool: str = "MISC") -> dict[str, Any]:
    """Integer sub-instance, built exactly like run_pai_spot_lingjun_helios.py:303-322."""
    act = iv[(iv["start_s"] <= ts) & (iv["end_s"] > ts)]
    misc_hosts = mach[mach["pool"] == pool].reset_index(drop=True)
    cpu_hosts = mach[mach["pool"] == "CPU"].reset_index(drop=True)
    occ = act.groupby("machine").agg(u_cpu=("req_cpu", "sum"), u_gpu=("req_gpu", "sum")).to_dict(orient="index")
    cpu_only = act[(act["req_gpu"] == 0) & (act["machine"].isin(set(misc_hosts["machine"])))].reset_index(drop=True)
    pool_free = int(sum(max(0.0, r["cap_cpu"] - occ.get(r["machine"], {}).get("u_cpu", 0.0)) for _, r in cpu_hosts.iterrows()))
    host_index = {m: h for h, m in enumerate(misc_hosts["machine"])}
    fg, fc = [], []
    for _, r in misc_hosts.iterrows():
        m_id = r["machine"]
        fg.append(int(math.floor(max(0.0, r["cap_gpu"] - occ.get(m_id, {}).get("u_gpu", 0.0)))))
        fc.append(int(math.floor(max(0.0, r["cap_cpu"] - occ.get(m_id, {}).get("u_cpu", 0.0)))))
    return {
        "fg": fg,
        "fc_base": fc,
        "inst_host": [host_index[m] for m in cpu_only["machine"]],
        "inst_freed": [int(math.floor(x)) for x in cpu_only["req_cpu"]],
        "inst_cost": [int(math.ceil(x)) for x in cpu_only["req_cpu"]],
        "pool_free": pool_free,
    }


def pai_unlock_curve_integral(
    derived_root: Path, results_root: Path, remote_results: str | None = None,
    smoke_snaps: int | None = None, n_boot: int = 2000, cpsat_probes: list[str] | None = None,
) -> dict[str, Any]:
    import pandas as pd

    t0 = time.monotonic()
    mach, iv = load_pai20(derived_root / "pai20")
    snap_times, test = pai_test_snapshots(iv)
    if smoke_snaps is not None:
        test = test[: int(smoke_snaps)]
    gpu_machines = set(mach.loc[mach["cap_gpu"] > 0, "machine"])
    starts, ends = iv["start_s"].to_numpy(), iv["end_s"].to_numpy()
    probe_by_name = {p[0]: p for p in PAI_PROBES}
    cpsat_probes = cpsat_probes or ["1G_12C"]

    per_snap: dict[str, list[dict[str, Any]]] = {p[0]: [] for p in PAI_PROBES}
    cpsat_rows: list[dict[str, Any]] = []
    for s_idx, ts, block_id in test:
        act = iv.loc[(starts <= ts) & (ends > ts)]
        occ = act.groupby("machine", as_index=False).agg(used_cpu=("req_cpu", "sum"), used_mem=("req_mem", "sum"), used_gpu=("req_gpu", "sum"))
        snap = mach.merge(occ, on="machine", how="left").fillna({"used_cpu": 0.0, "used_mem": 0.0, "used_gpu": 0.0})
        snap["free_cpu"] = np.maximum(0.0, snap["cap_cpu"] - snap["used_cpu"])
        snap["free_mem"] = np.maximum(0.0, snap["cap_mem"] - snap["used_mem"])
        snap["free_gpu"] = np.maximum(0.0, snap["cap_gpu"] - snap["used_gpu"])
        act_cpu_on_gpu = act[(act["req_gpu"] == 0) & (act["machine"].isin(gpu_machines))]
        reloc_by_mach = act_cpu_on_gpu.groupby("machine")["req_cpu"].sum().to_dict()
        pool_free = float(snap.loc[snap["cap_gpu"] == 0, "free_cpu"].sum())

        g_snap = snap[snap["cap_gpu"] > 0].reset_index(drop=True)
        c_snap = snap[snap["cap_gpu"] == 0].reset_index(drop=True)
        fg = g_snap["free_gpu"].to_numpy(dtype=float)
        fc = g_snap["free_cpu"].to_numpy(dtype=float)
        fm = g_snap["free_mem"].to_numpy(dtype=float)
        slack_cpu = (g_snap["cap_cpu"] - g_snap["used_cpu"]).to_numpy(dtype=float)
        slack_mem = (g_snap["cap_mem"] - g_snap["used_mem"]).to_numpy(dtype=float)
        reloc_vec = np.asarray([reloc_by_mach.get(m, 0.0) for m in g_snap["machine"]], dtype=float)
        host_idx = {m: i for i, m in enumerate(g_snap["machine"])}
        src = act_cpu_on_gpu[act_cpu_on_gpu["req_cpu"] > 0].sort_values(["machine", "req_cpu", "inst_name"], ascending=[True, False, True], kind="mergesort")
        i_host = np.asarray([host_idx[m] for m in src["machine"]], dtype=np.int64)
        i_cpu = src["req_cpu"].to_numpy(dtype=float)
        i_mem = src["req_mem"].to_numpy(dtype=float)
        d_cpu = c_snap["free_cpu"].to_numpy(dtype=float)
        d_mem = c_snap["free_mem"].to_numpy(dtype=float)

        for p_name, pg, pc, pm in PAI_PROBES:
            rec: dict[str, Any] = {"snap_idx": float(s_idx), "block_id": float(block_id)}
            y_base, dy_legacy = pai_legacy_a3_aggregate(fg, fc, fm, reloc_vec, pool_free, pg, pc, pm)
            rec["y_base_legacy"] = y_base
            rec["dy_a3_legacy_aggregate"] = dy_legacy
            rec["n_cpu_only_instances_on_gpu_hosts"] = float(len(src))
            rec["cores_cpu_only_on_gpu_hosts"] = float(i_cpu.sum())
            rec["cpu_pool_free_cores"] = pool_free
            # A1 (hypothetical capacity): add cores, GPU and memory unchanged
            kg = np.floor(fg) // pg
            km = np.floor(fm / pm)
            kc = np.floor(fc / pc)
            n1 = np.maximum(0.0, np.minimum(kg, km) - kc).astype(np.int64)
            p1 = greedy_path_separable(pc * (kc + 1.0) - fc, n1, pc, pg)
            rec["pai_A1_cpu_add|dy_cores"] = curve_at_budgets(p1["cum_cost"], p1["cum_gain"], PAI_CORE_BUDGETS)
            for slack_mode, (sc, sm) in {"unclipped": (slack_cpu, slack_mem), "clipped": (fc, fm)}.items():
                for unit in ("cores", "instances"):
                    r = greedy_relocation_integral(fg, sc, sm, i_host, i_cpu, i_mem, d_cpu, d_mem, pg, pc, pm, cost_unit=unit)
                    tag = f"pai_A3_integral[{slack_mode},order={unit}]"
                    rec[f"{tag}|y_base"] = r["y_base"]
                    rec[f"{tag}|dy_cores"] = curve_at_budgets(r["cum_cores"], r["cum_dy"], PAI_CORE_BUDGETS)
                    rec[f"{tag}|dy_instances"] = curve_at_budgets(r["cum_instances"], r["cum_dy"], PAI_INST_BUDGETS)
                    rec[f"{tag}|endpoint"] = float(r["cum_dy"][-1]) if r["cum_dy"].size else 0.0
                    rec[f"{tag}|moved_instances_total"] = float(r["cum_instances"][-1]) if r["cum_dy"].size else 0.0
                    rec[f"{tag}|moved_cores_total"] = float(r["cum_cores"][-1]) if r["cum_dy"].size else 0.0
                    rec[f"{tag}|blocked_source_hosts"] = float(r["n_blocked_hosts"])
            per_snap[p_name].append(rec)

        sub = build_misc_subinstance(mach, iv, ts)
        for p_name in cpsat_probes:
            _, pg, pc, _ = probe_by_name[p_name]
            base = baseline_probes_relaxed(sub, int(pg), int(pc))
            for k in CPSAT_BUDGETS:
                opt = solve_cpsat_relocation_budget(sub, k, int(pg), int(pc))
                grd = greedy_relocation_relaxed(sub, k, int(pg), int(pc))
                cpsat_rows.append({
                    "snap_idx": s_idx, "block_id": block_id, "probe": p_name, "budget_moves": k,
                    "status": opt["status"], "baseline_probes": base,
                    "opt_probes": opt["probes_admitted"], "greedy_probes": grd["probes_admitted"],
                    "regret": regret(opt["probes_admitted"], grd["probes_admitted"], base) if opt["status"] == "OPTIMAL" else None,
                    "n_hosts": len(sub["fg"]), "n_movable": len(sub["inst_host"]),
                })
        print(f"[E2c/PAI] snap={s_idx} n_src_inst={len(src)} elapsed={time.monotonic()-t0:.0f}s", flush=True)

    blocks = np.asarray([b for _, _, b in test])
    summary = {p: _summarise(per_snap[p], blocks, 1.0, n_boot) for p in per_snap}

    # legacy CP-SAT point (median timestamp, k=20, 1G/12C) for the gate
    sub_med = build_misc_subinstance(mach, iv, float(np.median(snap_times)))
    legacy_cp = solve_cpsat_relocation_budget(sub_med, 20, 1, 12)
    gates: list[dict[str, Any]] = []
    for p_name, tgt in PAI_GATE.items():
        gates.append(check_gate(f"{p_name}:y_base", summary[p_name]["y_base_legacy"]["mean"], tgt["y_base"]))
        gates.append(check_gate(f"{p_name}:dy_a3_legacy", summary[p_name]["dy_a3_legacy_aggregate"]["mean"], tgt["dy_a3_legacy"]))
    gates.append(check_gate("cpsat:n_misc_hosts", len(sub_med["fg"]), PAI_GATE_CPSAT["n_misc_hosts"]))
    gates.append(check_gate("cpsat:n_movable", len(sub_med["inst_host"]), PAI_GATE_CPSAT["n_movable_cpu_only_instances"]))
    gates.append(check_gate("cpsat:optimal_k20_1G12C", legacy_cp["probes_admitted"] or -1, PAI_GATE_CPSAT["optimal_1G12C_probes_admitted"]))
    gates.append({"name": "cpsat:status_k20", "value": legacy_cp["status"], "target": "OPTIMAL", "pass": legacy_cp["status"] == "OPTIMAL"})
    gate_pass = all(x["pass"] for x in gates)

    df_cp = pd.DataFrame(cpsat_rows)
    for col in ("opt_probes", "greedy_probes", "baseline_probes", "regret"):
        df_cp[col] = pd.to_numeric(df_cp[col], errors="coerce")
    reg = df_cp[(df_cp["status"] == "OPTIMAL") & (df_cp["budget_moves"] > 0)]["regret"].dropna()
    cpsat_summary = {
        "n_solves": int(len(df_cp)),
        "n_optimal": int((df_cp["status"] == "OPTIMAL").sum()),
        "regret_median_k_gt0": float(reg.median()) if len(reg) else None,
        "regret_p95_k_gt0": float(np.percentile(reg, 95)) if len(reg) else None,
        "by_budget": [
            {
                "probe": p, "budget_moves": int(k), "n": int(len(grp)), "n_optimal": int((grp["status"] == "OPTIMAL").sum()),
                "mean_opt_minus_base_probes": float((grp["opt_probes"] - grp["baseline_probes"]).mean()),
                "mean_greedy_minus_base_probes": float((grp["greedy_probes"] - grp["baseline_probes"]).mean()),
                "regret_median": float(grp["regret"].median()) if grp["regret"].notna().any() else None,
                "regret_p95": float(np.nanpercentile(grp["regret"], 95)) if grp["regret"].notna().any() else None,
            }
            for (p, k), grp in df_cp.groupby(["probe", "budget_moves"])
        ],
        "legacy_point_median_ts_k20_1G12C": legacy_cp,
        "note": "destination is a single aggregate core constraint (relaxation): optimum is an upper bound of the real problem",
    }
    head_tag = "pai_A3_integral[unclipped,order=cores]"
    ep = float(summary["8G_96C"][f"{head_tag}|endpoint"]["mean"])
    leg = float(summary["8G_96C"]["dy_a3_legacy_aggregate"]["mean"])
    rule_outcomes = {
        "A4_integral_endpoint_8G96C": ep,
        "A4_legacy_endpoint_8G96C": leg,
        "A4_rel_diff": (ep - leg) / leg if leg else None,
        "A4_headline_must_change": bool(leg and abs(ep - leg) / leg > 0.05),
        "A5_regret_exceeds_protocol": bool(
            cpsat_summary["regret_median_k_gt0"] is not None
            and (cpsat_summary["regret_median_k_gt0"] > 0.05 or cpsat_summary["regret_p95_k_gt0"] > 0.20)
        ),
    }
    payload = {
        "experiment": "E2c",
        "prereg": "PREREG_UNLOCK.md",
        "status": "post-freeze descriptive supplement; actions are hypothetical, destination capacity observed",
        "split": "test" if smoke_snaps is None else "smoke",
        "n_test_snapshots": len(test),
        "snapshots": [{"snap_idx": s, "ts": t, "block_id": b} for s, t, b in test],
        "primary": head_tag,
        "budgets": {"instances": PAI_INST_BUDGETS, "cores": PAI_CORE_BUDGETS, "cpsat_moves": CPSAT_BUDGETS},
        "provenance": {k: v for k, v in PROVENANCE.items() if k.startswith("pai_")},
        "gate": {"pass": gate_pass, "checks": gates},
        "prereg_rule_outcomes": rule_outcomes,
        "mean_over_test_snapshots": summary,
        "cpsat_budget_sweep": cpsat_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if smoke_snaps is None and not gate_pass:
        print(json.dumps(_jsonable({"A_gate": gates}), indent=2), file=sys.stderr)
        raise SystemExit("[E2c/PAI] A-gate FAILED: legacy numbers not reproduced; no result written (exit 3)")
    out_dir = _save(
        results_root, "pai20", payload["split"], "unlock-curves-integral-and-cpsat", payload,
        [{"name": "dy_a3_integral_endpoint_8G96C", "value": ep, "unit": "GPUs", "provenance": PROVENANCE["pai_A3_integral"]}],
        None,
    )
    df_cp.to_csv(out_dir / "cpsat_budget_sweep.csv", index=False)
    if remote_results:
        rel = out_dir.relative_to(results_root)
        subprocess.run(["rclone", "copy", str(out_dir), f"{remote_results}/{rel}", "--transfers", "4", "--retries", "8"], check=True)
    print(f"[E2c/PAI] done in {payload['elapsed_s']}s -> {out_dir}", flush=True)
    return payload


# ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="E2c unlock curves (PREREG_UNLOCK.md)")
    ap.add_argument("--dataset", choices=["pai20", "asi26", "all"], default="all")
    ap.add_argument("--derived-root", type=Path, default=Path.home() / "traces" / "derived")
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces" / "raw")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research" / "results" / "multitrace")
    ap.add_argument("--source", choices=["local", "rclone"], default="local")
    ap.add_argument("--remote", type=str, default="example-remote:cluster-traces")
    ap.add_argument("--remote-results", type=str, default=None, help="optional rclone target for the result directory")
    ap.add_argument("--bootstrap-b", type=int, default=2000)
    ap.add_argument("--cpsat-probes", type=str, default="1G_12C")
    ap.add_argument("--smoke", type=int, default=None, help="first N test days/snapshots only; split='smoke', gate not enforced, never for the paper")
    args = ap.parse_args()

    if platform.system() == "Darwin":
        print("ERROR: compute execution on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        raise SystemExit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_pai_spot_lingjun_helios import apply_determinism  # noqa: E402

    apply_determinism()
    args.results_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.dataset in ("pai20", "all"):
            if args.source == "rclone":
                _rclone_pull(f"{args.remote}/pai20/derived", args.derived_root / "pai20")
            pai_unlock_curve_integral(
                args.derived_root, args.results_root, args.remote_results, args.smoke, args.bootstrap_b,
                [p.strip() for p in args.cpsat_probes.split(",") if p.strip()],
            )
        if args.dataset in ("asi26", "all"):
            if args.source == "rclone":
                _rclone_pull(f"{args.remote}/asi26/raw/server_hourly", args.raw_root / "asi26" / "server_hourly")
                _rclone_pull(f"{args.remote}/asi26/derived/server_hour", args.derived_root / "asi26" / "server_hour")
            asi_unlock_curve_fluid(args.raw_root, args.derived_root, args.results_root, args.remote_results, args.smoke, args.bootstrap_b)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            raise SystemExit(3) from None
        raise


if __name__ == "__main__":
    main()
