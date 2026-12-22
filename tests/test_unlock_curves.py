"""Synthetic-data unit tests for src/multitrace/run_unlock_curves.py (PREREG_UNLOCK.md).

No trace data is read. Run with:
    .venv/bin/python -m pytest tests/test_unlock_curves.py -q
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "multitrace"))

import run_unlock_curves as uc  # noqa: E402

INF = float("inf")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def brute_separable(first_cost, n_steps, step_cost, gain, budgets):
    """Exact optimum by enumerating how many steps each host takes."""
    best = np.zeros(len(budgets))
    for ks in itertools.product(*[range(int(n) + 1) for n in n_steps]):
        cost = sum(first_cost[i] + (k - 1) * step_cost for i, k in enumerate(ks) if k > 0)
        val = gain * sum(ks)
        for bi, b in enumerate(budgets):
            if cost <= b + 1e-9 and val > best[bi]:
                best[bi] = val
    return best


def brute_knapsack(cost, gain, budgets):
    best = np.zeros(len(budgets))
    n = len(cost)
    for mask in range(1 << n):
        c = sum(cost[i] for i in range(n) if mask >> i & 1)
        v = sum(gain[i] for i in range(n) if mask >> i & 1)
        for bi, b in enumerate(budgets):
            if c <= b + 1e-9 and v > best[bi]:
                best[bi] = v
    return best


def synth_asi_state(rng, n=60, n_clusters=3, overcommit=True):
    cap_gpu = rng.choice([0.0, 1.0, 2.0, 4.0, 8.0], size=n, p=[0.1, 0.1, 0.2, 0.3, 0.3])
    cap_cpu = rng.choice([32.0, 64.0, 96.0, 128.0], size=n)
    share = rng.dirichlet([2.0, 1.0, 0.3, 2.0], size=n)          # hp, lp, other, idle
    used_hp, used_lp, used_ot = (cap_gpu * share[:, i] for i in range(3))
    tot = used_hp + used_lp + used_ot
    req_hp = np.ceil(used_hp - 1e-12)
    req_lp = np.ceil(used_lp - 1e-12)
    req_ot = np.ceil(used_ot - 1e-12)
    scale = 1.4 if overcommit else 0.9
    parts = rng.dirichlet(np.ones(7), size=n) * (cap_cpu * scale)[:, None]
    cg_hp, cc_hp, cg_lp, cc_lp, cg_ot, cc_ot = (np.round(parts[:, i], 2) for i in range(6))
    st = {
        "cap_gpu": cap_gpu,
        "cap_cpu": cap_cpu,
        "used_gpu_active": 0.9 * tot,
        "standby_gpu": 0.1 * tot,
        "req_gpu_hp": req_hp,
        "cpu_v0_all": cg_hp + cc_hp + cg_lp + cc_lp + cg_ot + cc_ot,
        "cpu_v1_gpupods_only": cg_hp + cg_lp + cg_ot,
        "cpu_hp_only": cg_hp + cc_hp,
        "used_hp": used_hp,
        "used_lp": used_lp,
        "used_ot": used_ot,
        "req_lp": req_lp,
        "req_ot": req_ot,
        "cpu_lp": cg_lp + cc_lp,
        "cpu_ot": cg_ot + cc_ot,
        "cc_lp": cc_lp,
        "pods_lp": rng.integers(0, 5, size=n).astype(float),
        "pods_ot": rng.integers(0, 3, size=n).astype(float),
    }
    assert set(st) == set(uc.ASI_STATE_COLS)
    cluster = rng.integers(0, n_clusters, size=n).astype(np.int64)
    cluster[:n_clusters] = np.arange(n_clusters)                   # every cluster code is present
    return st, cluster


def sql_like_y(free_gpu, free_cpu, g, c):
    return float(np.sum(np.minimum(np.floor(np.maximum(0.0, free_gpu) / g), np.floor(np.maximum(0.0, free_cpu) / c)) * g))


# ---------------------------------------------------------------------------------------------
# 1. separable greedy
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(25))
def test_greedy_separable_equals_bruteforce_when_convex(seed):
    rng = np.random.default_rng(seed)
    n_hosts = int(rng.integers(2, 5))
    c, g = 12.0, float(rng.choice([1.0, 4.0, 8.0]))
    n_steps = rng.integers(0, 4, size=n_hosts)
    first = np.round(rng.uniform(0.05, c, size=n_hosts), 2)        # first step never dearer than c
    path = uc.greedy_path_separable(first, n_steps, c, g)
    budgets = sorted(set([0.0, INF] + list(np.round(path["cum_cost"], 6)) + list(np.round(rng.uniform(0, 60, 12), 2))))
    got = uc.curve_at_budgets(path["cum_cost"], path["cum_gain"], budgets)
    want = brute_separable(first, n_steps, c, g, budgets)
    np.testing.assert_allclose(got, want)
    env = uc.greedy_path_separable(first, n_steps, c, g, order="envelope")
    np.testing.assert_allclose(env["cum_cost"], path["cum_cost"])  # both orders coincide when convex
    # relaxation bound is tight at the breakpoints of a convex instance and never below the optimum
    ub = uc.fractional_upper_bound_separable(first, n_steps, c, g, budgets)
    assert np.all(ub >= want - 1e-9)


@pytest.mark.parametrize("seed", range(25))
def test_greedy_separable_bounds_when_overcommitted(seed):
    rng = np.random.default_rng(1000 + seed)
    n_hosts = int(rng.integers(2, 5))
    c, g = 12.0, 1.0
    n_steps = rng.integers(0, 4, size=n_hosts)
    first = np.round(rng.uniform(0.5, 40.0, size=n_hosts), 2)      # may exceed c: over-committed host
    path = uc.greedy_path_separable(first, n_steps, c, g)
    budgets = sorted(set([0.0, INF] + list(np.round(rng.uniform(0, 120, 20), 2))))
    got = uc.curve_at_budgets(path["cum_cost"], path["cum_gain"], budgets)
    want = brute_separable(first, n_steps, c, g, budgets)
    ub = uc.fractional_upper_bound_separable(first, n_steps, c, g, budgets)
    assert np.all(got <= want + 1e-9)
    assert np.all(want <= ub + 1e-9)
    assert got[-1] == pytest.approx(g * n_steps.sum())             # everything is taken at b = inf
    env = uc.greedy_path_separable(first, n_steps, c, g, order="envelope")
    got_env = uc.curve_at_budgets(env["cum_cost"], env["cum_gain"], budgets)
    assert np.all(got_env <= want + 1e-9)                          # also a feasible plan
    assert got_env[-1] == pytest.approx(g * n_steps.sum())
    for h in range(n_hosts):                                       # precedence holds in both orders
        for pth in (path, env):
            assert np.all(np.diff(pth["step"][pth["host"] == h]) == 1)
    # the envelope order is optimal whenever the budget ends exactly on a complete host run
    done = np.flatnonzero(np.r_[env["host"][1:] != env["host"][:-1], True]) if env["host"].size else []
    for q in done:
        if first[env["host"][q]] > c:
            b = float(env["cum_cost"][q])
            assert uc.fractional_upper_bound_separable(first, n_steps, c, g, [b])[0] == pytest.approx(env["cum_gain"][q])


def test_greedy_separable_respects_precedence_and_tie_rule():
    # host 0 is over-committed (first step 30 > c): its cheap follow-ups come right after its first step
    path = uc.greedy_path_separable(np.array([30.0, 5.0, 5.0]), np.array([3, 2, 1]), 12.0, 1.0)
    assert path["host"].tolist() == [1, 2, 1, 0, 0, 0]
    assert path["step"].tolist() == [0, 0, 1, 0, 1, 2]
    assert path["cost"].tolist() == [5.0, 5.0, 12.0, 30.0, 12.0, 12.0]
    for h in range(3):
        steps = path["step"][path["host"] == h]
        assert np.all(np.diff(steps) == 1)
    empty = uc.greedy_path_separable(np.zeros(3), np.zeros(3, dtype=int), 12.0, 1.0)
    assert uc.curve_at_budgets(empty["cum_cost"], empty["cum_gain"], [0.0, 5.0, INF]).tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------------------------
# 2. 0/1 host actions (preemption)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_knapsack_greedy_between_zero_and_optimum_and_relaxation(seed):
    rng = np.random.default_rng(2000 + seed)
    n = int(rng.integers(3, 9))
    cost = np.round(rng.uniform(0.0, 8.0, size=n), 2)
    cost[rng.random(n) < 0.15] = 0.0                               # CPU-only evictions cost no GPU
    gain = rng.integers(-2, 9, size=n).astype(float)
    path = uc.greedy_knapsack_01(cost, gain)
    budgets = sorted(set([0.0, INF] + list(np.round(rng.uniform(0, cost.sum() + 1, 15), 2))))
    got = uc.curve_at_budgets(path["cum_cost"], path["cum_gain"], budgets)
    want = brute_knapsack(cost, np.maximum(gain, 0.0), budgets)
    ub = uc.fractional_knapsack_curve(cost, gain, budgets)
    assert np.all(np.diff(got) >= -1e-12)
    assert np.all(got <= want + 1e-9)
    assert np.all(want <= ub + 1e-9)
    assert np.all(ub - got <= max(gain.max(), 0.0) + 1e-9)          # gap bounded by one host
    assert got[-1] == pytest.approx(gain[gain > 0].sum())
    assert got[0] == pytest.approx(gain[(gain > 0) & (cost <= 0)].sum())


# ---------------------------------------------------------------------------------------------
# 3. ASI fleet-hour curves: monotone, closed-form endpoints, 2x2 identity
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed,probe", [(s, p) for s in range(8) for p in [(1.0, 12.0), (8.0, 96.0), (4.0, 48.0)]])
def test_asi_hour_curves_monotone_and_closed_form_endpoints(seed, probe):
    g, c = probe
    rng = np.random.default_rng(3000 + seed)
    st, cluster = synth_asi_state(rng)
    out = uc.asi_hour_curves(st, cluster, g, c)

    idle = st["cap_gpu"] - st["used_gpu_active"] - st["standby_gpu"]
    y0 = sql_like_y(idle, st["cap_cpu"] - st["cpu_v0_all"], g, c)
    assert out["y0"] == pytest.approx(y0)

    for line in uc.ASI_CORE_LINES + uc.ASI_GPU_LINES:
        dy = out[f"{line}|dy_abs"]
        assert dy[0] >= 0.0
        assert np.all(np.diff(dy) >= -1e-9), line
        assert dy[-1] == pytest.approx(out[f"{line}|endpoint"])     # last budget is inf
        assert np.all(np.diff(out[f"{line}|dy_frac"]) >= -1e-9)
        assert out[f"{line}|dy_frac"][-1] == pytest.approx(out[f"{line}|endpoint"])
        if f"{line}|ub_abs" in out:
            assert np.all(out[f"{line}|ub_abs"] >= dy - 1e-9), line

    # b = inf endpoints equal the "relax everything" totals of the existing E1 code
    kg0 = np.floor(np.maximum(0.0, idle) / g)
    assert out["A1_cpu_add|endpoint"] == pytest.approx(g * kg0.sum() - y0)
    y_a3 = sql_like_y(idle, st["cap_cpu"] - st["cpu_v1_gpupods_only"], g, c)
    assert out["A3_ub_delete_cpuonly|endpoint"] == pytest.approx(y_a3 - y0)
    y_a4 = sql_like_y(st["cap_gpu"] - st["req_gpu_hp"], st["cap_cpu"] - st["cpu_hp_only"], g, c)
    assert out["A4_preempt_nonHP_reqbasis|sum_all_hosts"] == pytest.approx(y_a4 - y0)
    y_a4u = sql_like_y(st["cap_gpu"] - st["used_hp"], st["cap_cpu"] - st["cpu_hp_only"], g, c)
    assert out["A4_preempt_nonHP_usedbasis|sum_all_hosts"] == pytest.approx(y_a4u - y0)

    # restrictions can only lower an endpoint and a relaxation bound (the greedy itself is only a
    # heuristic on over-committed hosts, so pointwise ordering is asserted in the convex test below)
    assert out["A3_ub_delete_cpuonly_LPonly|endpoint"] <= out["A3_ub_delete_cpuonly|endpoint"] + 1e-9
    assert out["A3_cluster_dest|endpoint"] <= out["A3_ub_delete_cpuonly|endpoint"] + 1e-9
    assert out["A3_ub_delete_cpuonly|endpoint"] <= out["A1_cpu_add|endpoint"] + 1e-9
    assert np.all(out["A3_ub_delete_cpuonly_LPonly|ub_abs"] <= out["A3_ub_delete_cpuonly|ub_abs"] + 1e-9)
    assert np.all(out["A3_ub_delete_cpuonly|ub_abs"] <= out["A1_cpu_add|ub_abs"] + 1e-9)
    for line in ("A1_cpu_add", "A3_ub_delete_cpuonly", "A3_ub_delete_cpuonly_LPonly"):
        assert np.all(out[f"{line}|dy_abs_best"] >= out[f"{line}|dy_abs"] - 1e-9)
        assert np.all(out[f"{line}|dy_abs_best"] >= out[f"{line}|dy_abs_envelope"] - 1e-9)
        assert np.all(out[f"{line}|dy_abs_best"] <= out[f"{line}|ub_abs"] + 1e-9)
        assert out[f"{line}|dy_abs_envelope"][-1] == pytest.approx(out[f"{line}|endpoint"])
    assert np.all(out["A4_preempt_LPonly_usedbasis|dy_abs"][-1] <= out["A4_preempt_nonHP_usedbasis|dy_abs"][-1] + 1e-9)
    # consistent (used) basis can never lose admissible GPUs; endpoint = all-host sum there
    assert out["A4_preempt_nonHP_usedbasis|endpoint"] == pytest.approx(out["A4_preempt_nonHP_usedbasis|sum_all_hosts"])
    assert out["A4_preempt_nonHP_reqbasis|endpoint"] >= out["A4_preempt_nonHP_reqbasis|sum_all_hosts"] - 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_asi_core_lines_are_nested_when_no_host_is_overcommitted(seed):
    rng = np.random.default_rng(3500 + seed)
    st, cluster = synth_asi_state(rng, overcommit=False)
    out = uc.asi_hour_curves(st, cluster, 1.0, 12.0)
    assert out["A1_cpu_add|overcommit_steps"] == 0.0
    assert np.all(out["A3_ub_delete_cpuonly_LPonly|dy_abs"] <= out["A3_ub_delete_cpuonly|dy_abs"] + 1e-9)
    assert np.all(out["A3_cluster_dest|dy_abs"] <= out["A3_ub_delete_cpuonly|dy_abs"] + 1e-9)
    assert np.all(out["A3_ub_delete_cpuonly|dy_abs"] <= out["A1_cpu_add|dy_abs"] + 1e-9)
    for line in ("A1_cpu_add", "A3_ub_delete_cpuonly", "A3_ub_delete_cpuonly_LPonly"):
        np.testing.assert_allclose(out[f"{line}|dy_abs_envelope"], out[f"{line}|dy_abs"])


@pytest.mark.parametrize("seed", range(8))
def test_asi_two_by_two_decomposition_sums(seed):
    rng = np.random.default_rng(4000 + seed)
    st, cluster = synth_asi_state(rng)
    out = uc.asi_hour_curves(st, cluster, 1.0, 12.0)
    for scope in ("nonHP", "LPonly"):
        for basis in ("req", "used"):
            k = f"decomp_{scope}_{basis}basis"
            assert out[f"{k}|dG"] + out[f"{k}|dC"] + out[f"{k}|interaction"] == pytest.approx(out[f"{k}|dGC"])
            assert out[f"{k}|dGC"] == pytest.approx(out[f"A4_preempt_{scope}_{basis}basis|sum_all_hosts"])
        assert out[f"decomp_{scope}_usedbasis|dG"] >= -1e-9
        assert out[f"decomp_{scope}_usedbasis|dC"] >= -1e-9


def test_asi_cluster_destination_cap_binds_and_relaxes():
    rng = np.random.default_rng(7)
    st, cluster = synth_asi_state(rng, n=80, n_clusters=2)
    tight = uc.asi_hour_curves(st, cluster, 1.0, 12.0)
    # add one huge empty CPU-only destination per cluster: the cap no longer binds
    st2 = {k: np.r_[v, np.zeros(2)] for k, v in st.items()}
    st2["cap_cpu"][-2:] = 1e9
    cluster2 = np.r_[cluster, [0, 1]]
    loose = uc.asi_hour_curves(st2, cluster2, 1.0, 12.0)
    np.testing.assert_allclose(loose["A3_cluster_dest|dy_abs"], loose["A3_ub_delete_cpuonly|dy_abs"])
    np.testing.assert_allclose(loose["A3_ub_delete_cpuonly|dy_abs"], tight["A3_ub_delete_cpuonly|dy_abs"])
    assert tight["A3_cluster_dest|endpoint"] <= tight["A3_ub_delete_cpuonly|endpoint"] + 1e-9
    # with no destination capacity at all nothing can move
    st3 = {k: v.copy() for k, v in st.items()}
    none = uc.asi_hour_curves(st3, np.arange(len(cluster), dtype=np.int64), 1.0, 12.0)   # every host alone
    assert none["A3_cluster_dest|endpoint"] == 0.0


def test_asi_null_capacity_matches_duckdb_greatest_semantics():
    rng = np.random.default_rng(11)
    st, cluster = synth_asi_state(rng, n=30)
    st["cap_gpu"][3] = np.nan
    st["cap_cpu"][5] = np.nan
    out = uc.asi_hour_curves(st, cluster, 1.0, 12.0)
    assert np.isfinite(out["y0"])
    assert out["n_invalid_cap"] == 2.0
    for k, v in out.items():
        assert np.all(np.isfinite(np.atleast_1d(v))), k


def test_accumulate_sums_arrays_and_scalars():
    rng = np.random.default_rng(5)
    a = uc.asi_hour_curves(*synth_asi_state(rng), 1.0, 12.0)
    b = uc.asi_hour_curves(*synth_asi_state(rng), 1.0, 12.0)
    tot: dict = {}
    uc.accumulate(tot, a)
    uc.accumulate(tot, b)
    assert tot["y0"] == pytest.approx(a["y0"] + b["y0"])
    np.testing.assert_allclose(tot["A1_cpu_add|dy_abs"], a["A1_cpu_add|dy_abs"] + b["A1_cpu_add|dy_abs"])
    assert a["y0"] != tot["y0"] or b["y0"] == 0.0                   # inputs are not mutated


# ---------------------------------------------------------------------------------------------
# 4. PAI: first-fit packing never exceeds capacity; legacy aggregate re-implementation
# ---------------------------------------------------------------------------------------------
def synth_pai(rng, n_src=12, n_dst=4, n_inst=60):
    src_free_gpu = rng.choice([0.0, 1.0, 2.0, 4.0, 8.0], size=n_src)
    src_slack_cpu = np.round(rng.uniform(-20.0, 40.0, size=n_src), 1)
    src_slack_mem = np.round(rng.uniform(-50.0, 400.0, size=n_src), 1)
    inst_host = rng.integers(0, n_src, size=n_inst)
    inst_cpu = rng.choice([1.0, 2.0, 4.0, 6.0, 8.0, 16.0], size=n_inst)
    inst_mem = rng.choice([4.0, 8.0, 16.0, 32.0], size=n_inst)
    dst_cpu = np.round(rng.uniform(10.0, 64.0, size=n_dst), 1)
    dst_mem = np.round(rng.uniform(40.0, 256.0, size=n_dst), 1)
    return src_free_gpu, src_slack_cpu, src_slack_mem, inst_host, inst_cpu, inst_mem, dst_cpu, dst_mem


@pytest.mark.parametrize("seed,unit", [(s, u) for s in range(15) for u in ("cores", "instances")])
def test_first_fit_never_exceeds_destination_capacity(seed, unit):
    rng = np.random.default_rng(5000 + seed)
    fgpu, scpu, smem, ih, icpu, imem, dcpu, dmem = synth_pai(rng)
    pg, pc, pm = 1.0, 12.0, 32.0
    r = uc.greedy_relocation_integral(fgpu, scpu, smem, ih, icpu, imem, dcpu, dmem, pg, pc, pm, cost_unit=unit)
    used_cpu = np.bincount(r["assign_dst"], weights=icpu[r["assign_inst"]], minlength=len(dcpu))
    used_mem = np.bincount(r["assign_dst"], weights=imem[r["assign_inst"]], minlength=len(dmem))
    assert np.all(used_cpu <= dcpu + 1e-6)
    assert np.all(used_mem <= dmem + 1e-6)
    np.testing.assert_allclose(r["dst_free_cpu_after"], dcpu - used_cpu, atol=1e-9)
    np.testing.assert_allclose(r["dst_free_mem_after"], dmem - used_mem, atol=1e-9)
    assert len(set(r["assign_inst"].tolist())) == len(r["assign_inst"])        # nobody moved twice
    assert np.all(np.diff(r["cum_dy"]) > 0) and np.all(np.diff(r["cum_cores"]) > 0)
    # recount admissible GPUs from the final state: baseline + curve endpoint
    freed_cpu = np.bincount(ih[r["assign_inst"]], weights=icpu[r["assign_inst"]], minlength=len(fgpu))
    freed_mem = np.bincount(ih[r["assign_inst"]], weights=imem[r["assign_inst"]], minlength=len(fgpu))
    y_after = float(uc.pai_slots(fgpu, scpu + freed_cpu, smem + freed_mem, pg, pc, pm).sum() * pg)
    y_before = float(uc.pai_slots(fgpu, scpu, smem, pg, pc, pm).sum() * pg)
    assert r["y_base"] == pytest.approx(y_before)
    end = float(r["cum_dy"][-1]) if r["cum_dy"].size else 0.0
    assert y_after == pytest.approx(y_before + end)
    assert r["cum_instances"].size == 0 or r["cum_instances"][-1] == len(r["assign_inst"])


def test_integral_relocation_cannot_beat_unlimited_destination():
    rng = np.random.default_rng(99)
    fgpu, scpu, smem, ih, icpu, imem, dcpu, dmem = synth_pai(rng)
    tight = uc.greedy_relocation_integral(fgpu, scpu, smem, ih, icpu, imem, dcpu, dmem, 1.0, 12.0, 32.0)
    big = uc.greedy_relocation_integral(fgpu, scpu, smem, ih, icpu, imem, np.full(1, 1e9), np.full(1, 1e9), 1.0, 12.0, 32.0)
    none = uc.greedy_relocation_integral(fgpu, scpu, smem, ih, icpu, imem, np.zeros(2), np.zeros(2), 1.0, 12.0, 32.0)
    e = lambda r: float(r["cum_dy"][-1]) if r["cum_dy"].size else 0.0  # noqa: E731
    assert e(none) == 0.0
    assert e(tight) <= e(big) + 1e-9
    # with unlimited destinations every source ends with all its CPU-only instances' potential used
    freed_cpu = np.bincount(ih, weights=icpu, minlength=len(fgpu))
    freed_mem = np.bincount(ih, weights=imem, minlength=len(fgpu))
    y_all = float(uc.pai_slots(fgpu, scpu + freed_cpu, smem + freed_mem, 1.0, 12.0, 32.0).sum())
    assert big["y_base"] + e(big) == pytest.approx(y_all)


def test_legacy_aggregate_hand_example():
    # three GPU hosts, probe 1G/12C/32M; the CPU pool has 20 free cores, hosts shed in table order
    free_gpu = np.array([2.0, 4.0, 1.0])
    free_cpu = np.array([10.0, 12.0, 0.0])
    free_mem = np.array([640.0, 640.0, 640.0])
    reloc = np.array([14.0, 30.0, 50.0])
    y0, dy = uc.pai_legacy_a3_aggregate(free_gpu, free_cpu, free_mem, reloc, 20.0, 1.0, 12.0, 32.0)
    assert y0 == 1.0                                               # host 1 admits one probe
    # host 0 gets 14 cores (24 free -> 2 probes), host 1 gets the remaining 6 (18 free -> 1 probe)
    assert dy == 2.0
    assert uc.pai_legacy_a3_aggregate(free_gpu, free_cpu, free_mem, reloc, 0.0, 1.0, 12.0, 32.0) == (1.0, 0.0)


# ---------------------------------------------------------------------------------------------
# 5. CP-SAT budget sweep on toy instances
# ---------------------------------------------------------------------------------------------
def synth_sub(rng, n_hosts=6, n_inst=14):
    return {
        "fg": rng.integers(0, 5, size=n_hosts).tolist(),
        "fc_base": rng.integers(0, 30, size=n_hosts).tolist(),
        "inst_host": rng.integers(0, n_hosts, size=n_inst).tolist(),
        "inst_freed": rng.integers(1, 17, size=n_inst).tolist(),
        "inst_cost": [],
        "pool_free": int(rng.integers(20, 120)),
    }


@pytest.mark.parametrize("seed", range(12))
def test_cpsat_optimum_dominates_greedy_and_zero_budget_is_baseline(seed):
    rng = np.random.default_rng(6000 + seed)
    sub = synth_sub(rng)
    sub["inst_cost"] = [f + int(rng.integers(0, 2)) for f in sub["inst_freed"]]     # ceil >= floor
    base = uc.baseline_probes_relaxed(sub, 1, 12)
    prev = None
    for k in [0, 1, 2, 4, 8, 64]:
        opt = uc.solve_cpsat_relocation_budget(sub, k, 1, 12)
        grd = uc.greedy_relocation_relaxed(sub, k, 1, 12)
        assert opt["status"] == "OPTIMAL"
        assert grd["baseline_probes"] == base
        assert grd["moves_used"] <= k and opt["moves_used"] <= k
        assert opt["probes_admitted"] >= grd["probes_admitted"] >= base
        if k == 0:
            assert opt["probes_admitted"] == base == grd["probes_admitted"]
        if prev is not None:
            assert opt["probes_admitted"] >= prev
        prev = opt["probes_admitted"]
        r = uc.regret(opt["probes_admitted"], grd["probes_admitted"], base)
        assert 0.0 <= r <= 1.0


def test_cpsat_handles_empty_instance_and_other_probe():
    sub = {"fg": [8, 16], "fc_base": [100, 50], "inst_host": [], "inst_freed": [], "inst_cost": [], "pool_free": 0}
    opt = uc.solve_cpsat_relocation_budget(sub, 5, 8, 96)
    assert opt["status"] == "OPTIMAL" and opt["probes_admitted"] == 1 and opt["gpus_admitted"] == 8
    assert uc.baseline_probes_relaxed(sub, 8, 96) == 1
    assert uc.greedy_relocation_relaxed(sub, 5, 8, 96)["probes_admitted"] == 1
    assert uc.regret(10, 10, 10) == 0.0 and uc.regret(12, 11, 10) == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# 6. gate and bootstrap helpers
# ---------------------------------------------------------------------------------------------
def test_gate_tolerances():
    # master_summary keeps two decimals for ASI: a true 1167.1649 must pass, 1167.18 must fail
    assert uc.check_gate("a", 1167.1649, 1167.16, abs_tol=0.005)["pass"]
    assert not uc.check_gate("a", 1167.18, 1167.16, abs_tol=0.005)["pass"]
    assert uc.check_gate("p", 150.62857142857143, uc.PAI_GATE["8G_96C"]["dy_a3_legacy"])["pass"]
    assert not uc.check_gate("p", 150.63, uc.PAI_GATE["8G_96C"]["dy_a3_legacy"])["pass"]
    assert uc.ASI_CORE_BUDGETS[0] == 0.0 and uc.ASI_CORE_BUDGETS[-1] == INF
    assert uc.PAI_INST_BUDGETS[:8] == [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def test_block_bootstrap_ci_brackets_mean_and_is_deterministic():
    rng = np.random.default_rng(3)
    vals = rng.normal(10.0, 2.0, size=(60, 3))
    blocks = np.repeat(np.arange(12), 5)
    m1, lo1, hi1 = uc.block_bootstrap_mean_ci(vals, blocks, n_boot=500)
    m2, lo2, hi2 = uc.block_bootstrap_mean_ci(vals, blocks, n_boot=500)
    np.testing.assert_allclose(m1, vals.mean(axis=0))
    assert np.all(lo1 <= m1) and np.all(m1 <= hi1)
    np.testing.assert_array_equal(lo1, lo2)
    np.testing.assert_array_equal(hi1, hi2)
    _, lo, _ = uc.block_bootstrap_mean_ci(vals[:5, 0], blocks[:5], n_boot=100)       # single block: no CI
    assert np.isnan(lo[0])
