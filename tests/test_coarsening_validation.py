"""Unit tests for src/multitrace/run_coarsening_validation.py (synthetic data only).

Run:  .venv/bin/python -m pytest tests/test_coarsening_validation.py -q
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "multitrace"
sys.path.insert(0, str(SRC))

import run_coarsening_validation as cv  # noqa: E402

H = 3600.0

# ----------------------------------------------------------------------------
# Hand-computed example.  Probe: 2 GPUs + 48 cores.
#
# Host 0: 8 GPUs, 96 cores.
#   A  GPU pod   g=4 c=40  [0h, 4h)
#   B  CPU-only      c=20  [1.5h, 2.25h)      start in hour 1 (p=.5), end in hour 2 (p=.25)
#   C  CPU-only      c=30  [2.5h, 2.75h)      single in hour 2 (p=.25)
#   D  GPU pod   g=2 c=10  [0.5h, 1.5h)       start hour 0 (p=.5), end hour 1 (p=.5)
#   E  CPU-only      c=4   [0.5h, 3.5h)       start hour 0 (p=.5), interior 1-2, end hour 3 (p=.5)
# Host 1: 2 GPUs, 52 cores.
#   F  CPU-only      c=8   [0h, 4h)           start hour 0 (p=1), interior 1-2, end hour 3 (p=1)
# ----------------------------------------------------------------------------
M_IDX = np.array([0, 0, 0, 0, 0, 1])
START = np.array([0.0, 1.5, 2.5, 0.5, 0.5, 0.0]) * H
END = np.array([4.0, 2.25, 2.75, 1.5, 3.5, 4.0]) * H
REQ_CPU = np.array([40.0, 20.0, 30.0, 10.0, 4.0, 8.0])
REQ_GPU = np.array([4.0, 0.0, 0.0, 2.0, 0.0, 0.0])
CAP_GPU = np.array([8.0, 2.0])
CAP_CPU = np.array([96.0, 52.0])
CAP_MEM = np.array([1000.0, 1000.0])
PROBE = [("2G_48C", 2.0, 48.0, 1.0)]


def _coarse():
    cpu_c, r1 = cv.to_centi(REQ_CPU)
    gpu_c, r2 = cv.to_centi(REQ_GPU)
    assert r1 == 0.0 and r2 == 0.0
    return cv.coarsen_to_host_hour(M_IDX, START, END, cpu_c, gpu_c, 2, 0, 4)


def _truth(probes=PROBE, cap_mem=CAP_MEM, mem=None, chunk_hosts=256):
    cpu_c, _ = cv.to_centi(REQ_CPU)
    gpu_c, _ = cv.to_centi(REQ_GPU)
    mem = np.zeros(len(M_IDX)) if mem is None else mem
    return cv.sweep_truth(M_IDX, START, END, cpu_c, gpu_c, mem, CAP_CPU, CAP_GPU, cap_mem, 0, 4, probes, chunk_hosts)


def test_hour_span_end_on_boundary_does_not_touch_next_hour():
    hmin, hmax = cv.hour_span(np.array([0.0, 3600.0, 3599.0, 10.0]), np.array([3600.0, 3601.0, 3601.0, 20.0]))
    assert hmin.tolist() == [0, 1, 0, 0]
    assert hmax.tolist() == [0, 1, 1, 0]


def test_coarsened_host_hour_table_matches_hand_values():
    c = _coarse()
    np.testing.assert_array_equal(c["n_rows"], [[3, 4, 4, 2], [1, 1, 1, 1]])
    np.testing.assert_allclose(c["cpu_v0"], [[54, 74, 94, 44], [8, 8, 8, 8]])
    np.testing.assert_allclose(c["cpu_v1"], [[50, 50, 40, 40], [0, 0, 0, 0]])
    np.testing.assert_allclose(c["cpu_gpu_pres"], [[45, 45, 40, 40], [0, 0, 0, 0]])
    np.testing.assert_allclose(c["cpu_co_interior"], [[0, 4, 4, 0], [0, 8, 8, 0]])
    np.testing.assert_allclose(c["cpu_co_boundary"], [[4, 20, 50, 4], [8, 0, 0, 8]])
    np.testing.assert_allclose(c["cpu_tavg"], [[47, 59, 56.5, 42], [8, 8, 8, 8]])
    np.testing.assert_allclose(c["used_gpu_h"], [[5, 5, 4, 4], [0, 0, 0, 0]])


def test_v3p_three_levels_match_hand_values():
    c = _coarse()
    np.testing.assert_allclose(cv.v3p_cpu(c, 0.0), [[45, 49, 44, 40], [0, 8, 8, 0]])
    np.testing.assert_allclose(cv.v3p_cpu(c, 0.5), [[47, 59, 69, 42], [4, 8, 8, 4]])
    np.testing.assert_allclose(cv.v3p_cpu(c, 1.0), [[49, 69, 94, 44], [8, 8, 8, 8]])


def test_attribution_numerators_match_hand_values():
    c = _coarse()

    def num(cpu):
        n, d = cv.attribute(CAP_GPU, CAP_CPU, c["used_gpu_h"], cpu, 2.0, 48.0)
        np.testing.assert_allclose(d, [[3, 3, 4, 4], [2, 2, 2, 2]])
        return n

    np.testing.assert_allclose(num(c["cpu_v0"]), [[3, 3, 4, 0], [2, 2, 2, 2]])
    np.testing.assert_allclose(num(c["cpu_v1"]), [[3, 3, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_allclose(num(cv.v3p_cpu(c, 0.0)), [[0, 3, 0, 0], [0, 2, 2, 0]])
    # host 1, hours 0 and 3 under pi=0.5: free CPU = 52 - 4 = 48, which is NOT < 48 (strict)
    np.testing.assert_allclose(num(cv.v3p_cpu(c, 0.5)), [[0, 3, 4, 0], [0, 2, 2, 0]])
    np.testing.assert_allclose(num(cv.v3p_cpu(c, 1.0)), [[3, 3, 4, 0], [2, 2, 2, 2]])
    np.testing.assert_allclose(num(c["cpu_tavg"]), [[0, 3, 4, 0], [2, 2, 2, 2]])  # T2


def test_sweep_truth_matches_hand_values():
    t = _truth()
    np.testing.assert_allclose(t["idle_h"], [[3, 3, 4, 4], [2, 2, 2, 2]])
    np.testing.assert_allclose(t["cshort"]["2G_48C"], [[1, 3, 2, 0], [2, 2, 2, 2]])
    np.testing.assert_allclose(t["cshort_mem"]["2G_48C"], t["cshort"]["2G_48C"])
    np.testing.assert_allclose(t["host_frac_mem"]["2G_48C"], [[0.5, 1.0, 0.5, 0.0], [1, 1, 1, 1]])
    c = _coarse()
    np.testing.assert_allclose(t["cpu_tavg"], c["cpu_tavg"], atol=1e-12)
    np.testing.assert_allclose(t["gpu_tavg"], c["used_gpu_h"], atol=1e-12)


def test_sweep_truth_is_independent_of_host_chunking():
    a, b = _truth(chunk_hosts=256), _truth(chunk_hosts=1)
    np.testing.assert_array_equal(a["cshort"]["2G_48C"], b["cshort"]["2G_48C"])
    np.testing.assert_array_equal(a["idle_h"], b["idle_h"])


def test_sweep_truth_memory_condition_is_sensitivity_only():
    t = _truth(probes=[("2G_48C", 2.0, 48.0, 2000.0)])  # probe memory exceeds every host
    np.testing.assert_allclose(t["cshort"]["2G_48C"], [[1, 3, 2, 0], [2, 2, 2, 2]])
    assert float(t["cshort_mem"]["2G_48C"].sum()) == 0.0


def test_evaluate_shares_bias_and_ratios():
    c, t = _coarse(), _truth()
    ev = cv.evaluate(t, c, CAP_GPU, CAP_CPU, 0.5, np.zeros(4, dtype=int), np.ones(4, dtype=bool), PROBE)
    rec = ev["per_probe"]["2G_48C"]
    assert rec["T1_share"] == pytest.approx(14 / 22)
    expected = {"V0": 18, "V1": 6, "V3p_lo": 7, "V3p_c": 11, "V3p_hi": 18, "T2": 15}
    for basis, numer in expected.items():
        b = rec["bases"][basis]
        assert b["share"] == pytest.approx(numer / 22), basis
        assert b["ratio_to_T1"] == pytest.approx(numer / 14), basis
        assert b["bias_pp"] == pytest.approx(100 * (numer - 14) / 22), basis
    # V0 CPU occupancy / true time-averaged occupancy over all host-hours
    assert ev["v0_over_true_time_avg_cpu"] == pytest.approx((54 + 74 + 94 + 44 + 32) / (47 + 59 + 56.5 + 42 + 32))

    # host 0 only via row_mask: T1 6/14, V3p_c 7/14
    mask = np.zeros((2, 4), dtype=bool)
    mask[0] = True
    ev0 = cv.evaluate(t, c, CAP_GPU, CAP_CPU, 0.5, np.zeros(4, dtype=int), np.ones(4, dtype=bool), PROBE, row_mask=mask)
    r0 = ev0["per_probe"]["2G_48C"]
    assert r0["T1_share"] == pytest.approx(6 / 14)
    assert r0["bases"]["V3p_c"]["share"] == pytest.approx(7 / 14)
    assert r0["bases"]["V1"]["share"] == pytest.approx(6 / 14)


def test_evaluate_uses_test_hours_only_and_reports_block_range():
    c, t = _coarse(), _truth()
    test_mask = np.array([False, True, True, False])
    ev = cv.evaluate(t, c, CAP_GPU, CAP_CPU, 0.5, np.array([0, 1, 2, 3]), test_mask, PROBE)
    rec = ev["per_probe"]["2G_48C"]
    # hours 1-2: T1 = (3+2 + 2+2) / (3+4 + 2+2) = 9/11 ; V0 = (3+4+2+2)/11 = 1
    assert rec["T1_share"] == pytest.approx(9 / 11)
    assert rec["bases"]["V0"]["share"] == pytest.approx(1.0)
    # per block: hour 1 -> V0 5/5 vs T1 5/5 = 1 ; hour 2 -> 6/6 vs 4/6 = 1.5
    assert rec["bases"]["V0"]["block_ratio_min"] == pytest.approx(1.0)
    assert rec["bases"]["V0"]["block_ratio_max"] == pytest.approx(1.5)
    assert ev["n_test_hours"] == 2 and ev["n_test_blocks"] == 2


def test_boundary_classification_and_presence():
    obs = cv.boundary_observations(START, END)
    got = sorted(zip(obs["src"].tolist(), obs["kind"].tolist(), obs["hour"].tolist(), np.round(obs["p"], 6).tolist()))
    assert got == sorted([
        (0, 0, 0, 1.0), (0, 1, 3, 1.0),      # A start / end
        (1, 0, 1, 0.5), (1, 1, 2, 0.25),     # B
        (2, 2, 2, 0.25),                     # C single
        (3, 0, 0, 0.5), (3, 1, 1, 0.5),      # D
        (4, 0, 0, 0.5), (4, 1, 3, 0.5),      # E
        (5, 0, 0, 1.0), (5, 1, 3, 1.0),      # F
    ])

    split = np.array(["train"] * 10)
    bp = cv.boundary_presence(START, END, REQ_CPU, REQ_GPU > 0, -2, 10, split)
    cs = cv.pooled_presence(bp, "train", False, "start")
    ce = cv.pooled_presence(bp, "train", False, "end")
    c1 = cv.pooled_presence(bp, "train", False, "single")
    assert (cs["n"], ce["n"], c1["n"]) == (3, 3, 1)
    assert cs["unweighted"] == pytest.approx(2.0 / 3)
    assert cs["cpu_weighted"] == pytest.approx(20.0 / 32)
    assert ce["unweighted"] == pytest.approx(1.75 / 3)
    assert ce["cpu_weighted"] == pytest.approx(15.0 / 32)
    assert c1["unweighted"] == pytest.approx(0.25)
    gs = cv.pooled_presence(bp, "train", True, "start")
    ge = cv.pooled_presence(bp, "train", True, "end")
    g1 = cv.pooled_presence(bp, "train", True, "single")
    assert (gs["n"], ge["n"], g1["n"]) == (2, 2, 0)
    assert gs["unweighted"] == pytest.approx(0.75) and ge["unweighted"] == pytest.approx(0.75)
    assert math.isnan(g1["unweighted"])
    assert set(bp["span_len_bucket"]) == {"1h", "2-6h"}
    assert int(bp.loc[bp["span_len_bucket"] == "1h", "n_entity_hours"].sum()) == 1


def test_boundary_presence_excludes_first_and_last_window_hours():
    split = np.array(["train"] * 4)
    bp = cv.boundary_presence(START, END, REQ_CPU, REQ_GPU > 0, 0, 4, split)
    # only hours 1 and 2 survive: B start, D end, B end, C single
    assert int(bp["n_entity_hours"].sum()) == 4
    assert cv.pooled_presence(bp, "train", True, "end")["n"] == 1
    assert cv.pooled_presence(bp, "train", False, "start")["unweighted"] == pytest.approx(0.5)


def test_pi_hat_asi_style_is_mean_of_hourly_means_over_gpu_pods_with_g_ge_1():
    all_hours = np.ones(4, dtype=bool)
    res = cv.estimate_pi_hat_asi_style(START, END, REQ_GPU, 0, 4, all_hours)
    # hour 0: A 1.0, D 0.5 -> .75 ; hour 1: D .5 ; hour 3: A 1.0
    assert res["pi_hat"] == pytest.approx((0.75 + 0.5 + 1.0) / 3)
    assert res["n_hours_used"] == 3 and res["n_rows"] == 4
    only_h1 = np.array([False, True, False, False])
    assert cv.estimate_pi_hat_asi_style(START, END, REQ_GPU, 0, 4, only_h1)["pi_hat"] == pytest.approx(0.5)
    # fractional GPU pods (g < 1) are excluded from the estimator, as in ASI
    frac = cv.estimate_pi_hat_asi_style(START, END, REQ_GPU * 0.2, 0, 4, all_hours)
    assert math.isnan(frac["pi_hat"])


def test_pi_gate_pass_and_fail():
    split = np.array(["train"] * 10)
    bp = cv.boundary_presence(START, END, REQ_CPU, REQ_GPU > 0, -2, 10, split)
    gate = cv.pi_gate(bp)
    assert gate["passed"] is False and gate["v3p_central_allowed"] is False  # no single-hour GPU pod
    assert gate["partial_gate"] is True and gate["datasets_not_run"] == ["lingjun23"]
    single = next(r for r in gate["checks"] if r["boundary_type"] == "single")
    assert single["n_gpu"] == 0 and single["passed"] is False

    # identical timing for CPU-only and GPU instances -> every check passes with diff 0
    s = np.array([0.5, 2.25, 4.5]) * H
    e = np.array([1.5, 2.5, 6.75]) * H
    s2, e2 = np.concatenate([s, s]), np.concatenate([e, e])
    is_gpu = np.array([True] * 3 + [False] * 3)
    bp2 = cv.boundary_presence(s2, e2, np.ones(6), is_gpu, -2, 12, np.array(["train"] * 12))
    gate2 = cv.pi_gate(bp2)
    assert gate2["passed"] is True
    assert all(r["abs_diff"] == pytest.approx(0.0) and r["ratio"] == pytest.approx(1.0) for r in gate2["checks"])

    # CPU-only instances much shorter in their boundary hours -> fails on ratio / difference
    e3 = np.concatenate([e, s + np.array([60.0, 60.0, 60.0])])
    bp3 = cv.boundary_presence(s2, e3, np.ones(6), is_gpu, -2, 12, np.array(["train"] * 12))
    assert cv.pi_gate(bp3)["passed"] is False


# ----------------------------------------------------------------------------
# Randomised checks against naive implementations
# ----------------------------------------------------------------------------

def _random_instance(seed, n=400, n_hosts=5, span_h=9):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, n_hosts, n)
    start = rng.integers(-2 * 3600, span_h * 3600, n).astype(float)
    dur = np.where(rng.random(n) < 0.5, rng.integers(1, 1800, n), rng.integers(1800, 5 * 3600, n)).astype(float)
    # some intervals aligned to hour boundaries
    aligned = rng.random(n) < 0.15
    start[aligned] = np.floor(start[aligned] / H) * H
    dur[aligned] = np.maximum(H, np.round(dur[aligned] / H) * H)
    end = start + dur
    gpu = np.where(rng.random(n) < 0.5, 0.0, rng.choice([0.25, 0.5, 1.0, 2.0, 4.0], n))
    cpu = rng.choice([0.5, 1.0, 2.0, 6.0, 12.0, 24.0], n)
    mem = rng.choice([1.0, 8.0, 32.0], n)
    return m, start, end, cpu, gpu, mem


def _naive_coarsen(m, start, end, cpu, gpu, n_hosts, h0, n_hours):
    keys = ["n_rows", "cpu_v0", "cpu_v1", "cpu_gpu_pres", "cpu_co_interior", "cpu_co_boundary", "cpu_tavg", "used_gpu_h"]
    out = {k: np.zeros((n_hosts, n_hours)) for k in keys}
    for i in range(len(m)):
        hmin = int(math.floor(start[i] / H))
        hmax = int(math.ceil(end[i] / H)) - 1
        for h in range(hmin, hmax + 1):
            k = h - h0
            if not (0 <= k < n_hours):
                continue
            p = (min(end[i], (h + 1) * H) - max(start[i], h * H)) / H
            assert p > 0
            out["n_rows"][m[i], k] += 1
            out["cpu_v0"][m[i], k] += cpu[i]
            out["cpu_tavg"][m[i], k] += cpu[i] * p
            if gpu[i] > 0:
                out["cpu_v1"][m[i], k] += cpu[i]
                out["cpu_gpu_pres"][m[i], k] += cpu[i] * min(1.0, max(0.0, (gpu[i] * p) / gpu[i]))
                out["used_gpu_h"][m[i], k] += gpu[i] * p
            elif hmin < h < hmax:  # present in h-1 and h+1
                out["cpu_co_interior"][m[i], k] += cpu[i]
            else:
                out["cpu_co_boundary"][m[i], k] += cpu[i]
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_difference_array_coarsening_equals_naive_expansion(seed):
    m, start, end, cpu, gpu, _ = _random_instance(seed)
    cpu_c, _ = cv.to_centi(cpu)
    gpu_c, _ = cv.to_centi(gpu)
    fast = cv.coarsen_to_host_hour(m, start, end, cpu_c, gpu_c, 5, 0, 8)
    slow = _naive_coarsen(m, start, end, cpu, gpu, 5, 0, 8)
    for k in slow:
        np.testing.assert_allclose(fast[k], slow[k], rtol=0, atol=1e-9, err_msg=k)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_construction_invariant_lo_le_t2_le_hi_le_v0(seed):
    m, start, end, cpu, gpu, _ = _random_instance(seed)
    cpu_c, _ = cv.to_centi(cpu)
    gpu_c, _ = cv.to_centi(gpu)
    c = cv.coarsen_to_host_hour(m, start, end, cpu_c, gpu_c, 5, 0, 8)
    lo, cen, hi = cv.v3p_cpu(c, 0.0), cv.v3p_cpu(c, 0.37), cv.v3p_cpu(c, 1.0)
    eps = 1e-9
    assert np.all(lo <= c["cpu_tavg"] + eps)
    assert np.all(c["cpu_tavg"] <= hi + eps)
    assert np.all(lo <= cen + eps) and np.all(cen <= hi + eps)
    assert np.all(hi <= c["cpu_v0"] + eps)
    assert np.all(c["cpu_v1"] <= c["cpu_v0"] + eps)
    # hence the CPU-short numerator is monotone: lo <= hi <= V0 per host-hour
    cap_gpu, cap_cpu = np.full(5, 8.0), np.full(5, 64.0)
    n_lo, _ = cv.attribute(cap_gpu, cap_cpu, c["used_gpu_h"], lo, 1.0, 12.0)
    n_hi, _ = cv.attribute(cap_gpu, cap_cpu, c["used_gpu_h"], hi, 1.0, 12.0)
    n_v0, _ = cv.attribute(cap_gpu, cap_cpu, c["used_gpu_h"], c["cpu_v0"], 1.0, 12.0)
    assert np.all(n_lo <= n_hi + eps) and np.all(n_hi <= n_v0 + eps)


@pytest.mark.parametrize("seed", [0, 1])
def test_sweep_truth_equals_per_second_brute_force(seed):
    n_hosts, n_hours = 4, 6
    m, start, end, cpu, gpu, mem = _random_instance(seed, n=250, n_hosts=n_hosts, span_h=7)
    cap_gpu, cap_cpu, cap_mem = np.array([8.0, 8.0, 4.0, 2.0]), np.array([64.0, 96.0, 48.0, 32.0]), np.array([64.0, 512.0, 64.0, 16.0])
    probes = [("1G_12C", 1.0, 12.0, 32.0), ("2G_24C", 2.0, 24.0, 64.0)]
    cpu_c, _ = cv.to_centi(cpu)
    gpu_c, _ = cv.to_centi(gpu)
    t = cv.sweep_truth(m, start, end, cpu_c, gpu_c, mem, cap_cpu, cap_gpu, cap_mem, 0, n_hours, probes, chunk_hosts=3)

    n_sec = n_hours * 3600
    used = {k: np.zeros((n_hosts, n_sec + 1)) for k in ("c", "g", "m")}
    for i in range(len(m)):
        a, b = int(max(start[i], 0)), int(min(end[i], n_sec))
        if b <= a:
            continue
        for key, val in (("c", cpu_c[i]), ("g", gpu_c[i]), ("m", mem[i])):
            used[key][m[i], a] += val
            used[key][m[i], b] -= val
    uc = np.cumsum(used["c"], axis=1)[:, :n_sec]
    ug = np.cumsum(used["g"], axis=1)[:, :n_sec]
    um = np.cumsum(used["m"], axis=1)[:, :n_sec]
    idle_c = np.maximum(0, np.rint(cap_gpu * 100)[:, None] - ug)
    idle = idle_c / 100.0

    def per_hour(x):
        return x.reshape(n_hosts, n_hours, 3600).sum(axis=2) / 3600.0

    np.testing.assert_allclose(t["idle_h"], per_hour(idle), atol=1e-9)
    np.testing.assert_allclose(t["cpu_tavg"], per_hour(uc) / 100.0, atol=1e-9)
    for name, pg, pc, pm in probes:
        cond = (np.floor(idle_c / 100.0) >= pg) & ((np.rint(cap_cpu * 100)[:, None] - uc) < pc * 100)
        cond_m = cond & ((cap_mem[:, None] - um) >= pm - 1e-9)
        np.testing.assert_allclose(t["cshort"][name], per_hour(idle * cond), atol=1e-9, err_msg=name)
        np.testing.assert_allclose(t["cshort_mem"][name], per_hour(idle * cond_m), atol=1e-9, err_msg=name)
        np.testing.assert_allclose(t["host_frac_mem"][name], per_hour(cond_m.astype(float)), atol=1e-9, err_msg=name)
        assert float(t["cshort"][name].sum()) > 0  # the comparison is not vacuous


# ----------------------------------------------------------------------------
# Decision rules
# ----------------------------------------------------------------------------

def _fake_eval(ratios_by_basis, t1_shares):
    per_probe = {}
    for j, t1 in enumerate(t1_shares):
        per_probe[f"p{j}"] = {
            "T1_share": t1,
            "T1_evaluable": t1 >= cv.R2_MIN_TRUTH_SHARE,
            "bases": {b: {"ratio_to_T1": ratios_by_basis[b][j]} for b in cv.BASES},
        }
    return {"per_probe": per_probe}


def test_r2_requires_four_of_five_and_ignores_tiny_truth_shares():
    good, bad = [1.0, 1.1, 0.9, 1.2, 3.0], [2.0, 2.0, 2.0, 1.0, 1.0]
    ratios = {b: good for b in cv.BASES}
    ratios["V0"] = bad
    r2 = cv.r2_acceptability(_fake_eval(ratios, [0.05] * 5))
    assert r2["conclusive"] and r2["n_required"] == 4
    assert r2["bases"]["V3p_c"]["acceptable"] is True and r2["bases"]["V3p_c"]["n_ok"] == 4
    assert r2["bases"]["V0"]["acceptable"] is False
    assert cv.decide(r2, True)["r2_outcome"] == "supports_v3p_as_primary_basis"
    assert cv.decide(r2, False)["v3p_central_reportable"] is False

    # only two probes evaluable -> inconclusive regardless of ratios
    r2b = cv.r2_acceptability(_fake_eval(ratios, [0.05, 0.05, 0.001, 0.001, 0.001]))
    assert r2b["conclusive"] is False
    assert all(not v["acceptable"] for v in r2b["bases"].values())
    assert cv.decide(r2b, True)["r2_outcome"] == "inconclusive_too_few_evaluable_probes"

    # three evaluable probes -> need ceil(0.8*3) = 3
    r2c = cv.r2_acceptability(_fake_eval(ratios, [0.05, 0.05, 0.05, 0.001, 0.001]))
    assert r2c["n_required"] == 3 and r2c["bases"]["V3p_c"]["acceptable"] is True


def test_decision_table_branches():
    ok, bad = [1.0] * 5, [2.0] * 5
    shares = [0.05] * 5

    def outcome(**kw):
        ratios = {b: ok for b in cv.BASES}
        ratios.update(kw)
        return cv.decide(cv.r2_acceptability(_fake_eval(ratios, shares)), True)["r2_outcome"]

    assert outcome() == "no_difference_between_bases_on_pai20"
    assert outcome(V0=bad) == "supports_v3p_as_primary_basis"
    assert outcome(V3p_c=bad) == "error_from_pi_borrowing_demote_central"
    assert outcome(T2=bad) == "hourly_averaging_itself_loses_information"
    assert outcome(T2=bad, V3p_c=bad, V0=bad) == "hourly_averaging_itself_loses_information"


# ----------------------------------------------------------------------------
# End-to-end on a synthetic PAI20-shaped parquet set (DuckDB loader, CLI, R0 gate)
# ----------------------------------------------------------------------------

def _write_synthetic_pai20(root: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    d = root / "pai20"
    d.mkdir(parents=True)
    mach = pd.DataFrame({
        "machine": [f"m{i}" for i in range(6)],
        "gpu_type": ["T4", "T4", "V100", "MISC", "", ""],
        "cap_cpu": ["96", "96", "64", "64", "96", "96"],
        "cap_mem": ["512", "512", "512", "512", "512", "512"],
        "cap_gpu": ["8", "8", "2", "8", "0", "0"],
    })
    n = 4000
    days = 16
    start = rng.integers(0, days * 86400, n)
    dur = np.where(rng.random(n) < 0.6, rng.integers(30, 3000, n), rng.integers(3000, 30 * 3600, n))
    plan_gpu = np.where(rng.random(n) < 0.45, 0, rng.choice([25, 50, 100, 200, 400], n))
    plan_cpu = rng.choice([100, 600, 1200, 2400, 4800], n)
    task = pd.DataFrame({
        "job_name": [f"j{i}" for i in range(n)],
        "task_name": "worker",
        "inst_num": "1",
        "status": "Terminated",
        "start_time": (start - rng.integers(0, 600, n)).astype(str),
        "end_time": (start + dur).astype(str),
        "plan_cpu": plan_cpu.astype(str),
        "plan_mem": rng.choice([4.0, 16.0, 29.3], n).astype(str),
        "plan_gpu": plan_gpu.astype(str),
        "gpu_type": "T4",
    })
    end = np.array([str(v) for v in (start + dur)], dtype=object)
    end[rng.random(n) < 0.02] = None  # a few censored instances whose task also has no usable end
    inst = pd.DataFrame({
        "job_name": task["job_name"],
        "task_name": "worker",
        "inst_name": [f"i{i}" for i in range(n)],
        "worker_name": [f"w{i}" for i in range(n)],
        "inst_id": [f"id{i}" for i in range(n)],
        "status": "Terminated",
        "start_time": start.astype(str),
        "end_time": end,
        "machine": rng.choice(mach["machine"].to_numpy(), n),
    })
    task.loc[inst["end_time"].isna(), "end_time"] = None
    mach.to_parquet(d / "pai_machine_spec.parquet", index=False)
    task.to_parquet(d / "pai_task_table.parquet", index=False)
    inst.to_parquet(d / "pai_instance_table.parquet", index=False)


def test_end_to_end_pipeline_on_synthetic_parquet(tmp_path):
    _write_synthetic_pai20(tmp_path / "derived")
    mach, intervals = cv.load_pai20_intervals(tmp_path / "derived")
    assert len(mach) == 6 and len(intervals) == 4000
    assert intervals["end_s"].isna().sum() > 0
    assert set(["machine", "start_s", "end_s", "req_cpu", "req_gpu", "req_mem", "worker_name"]) <= set(intervals.columns)
    assert intervals["req_cpu"].max() == pytest.approx(48.0) and intervals["req_gpu"].max() == pytest.approx(4.0)

    payload, bp = cv.run_coarsening_validation(mach, intervals, chunk_hosts=2)
    json.dumps(payload, allow_nan=False)  # strictly JSON-serialisable
    assert payload["population"]["n_gpu_hosts"] == 4
    assert payload["window"]["n_train_hours"] > 0 and payload["window"]["n_test_hours"] > 0
    assert payload["consistency"]["n_host_hours_violating_lo_le_tavg_le_hi_le_v0"] == 0
    assert payload["consistency"]["max_abs_cpu_tavg_diff_sweep_vs_coarsen"] < 1e-6
    assert 0.0 < payload["pi"]["pi_hat_asi_style_train"] <= 1.0
    for probe, rec in payload["evaluation_all_gpu_hosts"]["per_probe"].items():
        s = {b: rec["bases"][b]["share"] for b in cv.BASES}
        assert s["V3p_lo"] <= s["V3p_c"] + 1e-12 <= s["V3p_hi"] + 2e-12, probe
        assert s["V3p_hi"] <= s["V0"] + 1e-12, probe
        assert s["V3p_lo"] <= s["T2"] + 1e-12 <= s["V3p_hi"] + 2e-12, probe
        assert 0.0 <= rec["T1_share"] <= 1.0
    assert {"start", "end", "single"} <= set(bp["boundary_type"])
    assert len(payload["pi_external_validity_gate"]["checks"]) == 3

    # R0 on synthetic data must fail (it is anchored to the real PAI20 numbers)
    r0 = cv.replicate_e1_snapshot(mach, intervals)
    assert r0["passed"] is False and r0["n_instances"] != cv.R0_EXPECTED_N_INSTANCES
    assert set(r0["cpu_only_short_host_share_by_probe"]) == {p[0] for p in cv.PROBES}


def test_cli_refuses_to_write_when_r0_fails_and_writes_with_skip(tmp_path):
    _write_synthetic_pai20(tmp_path / "derived")
    script = str(SRC / "run_coarsening_validation.py")
    res_fail = tmp_path / "res_fail"
    p = subprocess.run(
        [sys.executable, script, "--derived-root", str(tmp_path / "derived"), "--results-root", str(res_fail)],
        capture_output=True, text=True,
    )
    assert p.returncode == 3, p.stderr
    assert "R0 regression gate FAILED" in p.stderr
    assert not res_fail.exists() or not list(res_fail.rglob("results.json"))

    res_ok = tmp_path / "res_ok"
    p = subprocess.run(
        [sys.executable, script, "--derived-root", str(tmp_path / "derived"), "--results-root", str(res_ok), "--skip-r0"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr
    files = list(res_ok.rglob("results.json"))
    assert len(files) == 1 and files[0].parts[-5:-2] == ("E1c", "test", "coarsening-validation")
    out = json.loads(files[0].read_text())
    assert out["r0_skipped"] is True and out["prereg"] == "PREREG_COARSEN.md"
    assert (files[0].parent / "pai20_boundary_presence.csv").exists()
    assert (files[0].parent / "pi_external_validity.json").exists()
    assert (files[0].parent / "DONE").exists()


def test_missing_parquet_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        cv.load_pai20_intervals(tmp_path / "nowhere")
