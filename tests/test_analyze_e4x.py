"""Synthetic-data unit tests for src/multitrace/fgd/analyze_e4x.py (PREREG_E4X.md section 5).

No simulator output is read. Run with:
    .venv/bin/python -m pytest tests/test_analyze_e4x.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "multitrace" / "fgd"))

import analyze_e4x as ax  # noqa: E402
import e4x_registry as reg  # noqa: E402


def runs(arm, workloads, seeds, m1, source="E4/confirm", moves=0, rollbacks=0):
    """One row per (workload, seed); `m1` is a number or a function of (workload index, seed)."""
    rows = []
    for wi, w in enumerate(workloads):
        for s in seeds:
            v = m1(wi, s) if callable(m1) else m1
            rows.append({"source": source, "arm": arm, "workload": w, "seed": s, "m1": float(v), "x130": float(v) + 1.0, "frag": 100.0 - float(v), "wall_s": 100.0,
                         "moves": moves, "rollbacks": rollbacks, "leak": 0, "fatal": 0})
    return pd.DataFrame(rows)


S, W = reg.SEEDS_HELD_OUT, reg.H18


def test_paired_uses_same_seed_pairs_and_ignores_unmatched():
    df = pd.concat([runs("A", ["w1"], [1, 2, 3], lambda wi, s: 10 + s), runs("B", ["w1"], [1, 2], lambda wi, s: 9 + 2 * s)])
    d = ax.paired(df, "A", "B", ["w1", "w2"], [1, 2, 3])
    assert d["w1"] == pytest.approx(((11 - 11) + (12 - 13)) / 2)      # seed 3 has no partner
    assert np.isnan(d["w2"])


def test_sign_test_and_spearman():
    assert ax.sign_test_two_sided(18, 0) == pytest.approx(2 / 2 ** 18)
    assert ax.sign_test_two_sided(9, 9) == 1.0
    assert ax.sign_test_two_sided(0, 0) == 1.0
    assert ax.spearman(np.arange(5.0), np.array([1, 2, 3, 4, 5.0])) == pytest.approx(1.0)
    assert ax.spearman(np.arange(5.0), np.array([3, 3, 3, 3, 3.0])) == 0.0


def x1_frame(r_bonus):
    base = 90.0
    parts = [runs(ax.FGD, W, S, base), runs(ax.R, W, S, lambda wi, s: base + 0.3 + r_bonus * (1 + 0.01 * wi), moves=80, rollbacks=1)]
    # each native policy is the best one on a different third of the workloads
    for j, a in enumerate(ax.NATIVE):
        parts.append(runs(a, W, S, lambda wi, s, j=j: base + (0.3 if wi % 4 == j else 0.1), moves=30, rollbacks=200))
    return pd.concat(parts, ignore_index=True)


def test_x1_compares_against_the_best_native_policy_per_workload():
    res = ax.x1_native(x1_frame(+0.2))
    env = res["cobas_r_vs_native_envelope"]
    assert env["n"] == 18 and env["wins"] == 18
    assert env["mean"] == pytest.approx(0.2 * (1 + 0.01 * 8.5), abs=1e-6)        # R is 0.3 + bonus, the envelope 0.3 everywhere
    assert env["verdict"].startswith("better")
    assert set(env["envelope_winner_by_workload"].values()) == set(ax.NATIVE)
    # against a single native policy the gap is larger than against the envelope
    assert res["cobas_r_vs_each_native"][ax.R03]["mean"] > env["mean"]
    assert res["counts"][ax.R03]["cobas_r_rollback_reduction_pct"] == pytest.approx(99.5)
    worse = ax.x1_native(x1_frame(-0.2))["cobas_r_vs_native_envelope"]
    assert worse["verdict"] == "not better than the best native policy" and worse["losses"] == 18
    tie = ax.x1_native(x1_frame(0.0))["cobas_r_vs_native_envelope"]
    assert tie["verdict"] == "not better than the best native policy"


def depth_frame(slope):
    parts = []
    for i, (_, arm) in enumerate(ax.DEPTH):
        parts.append(runs(arm, W, S, lambda wi, s, i=i: 90 + slope * i + 0.001 * wi))
    return pd.concat(parts, ignore_index=True)


def test_x3_depth_verdicts():
    up = ax.x3_depth(depth_frame(+0.1))
    assert up["n_positive"] == 18 and up["verdict"] == "deeper is better" and up["mean_m1_by_k"]["inf"] > up["mean_m1_by_k"]["1"]
    down = ax.x3_depth(depth_frame(-0.1))
    assert down["verdict"] == "shallower is better"
    # a peak at k=16: rank correlation is zero in every workload
    parts = [runs(arm, W, S, lambda wi, s, i=i: 90 - 0.1 * abs(i - 2)) for i, (_, arm) in enumerate(ax.DEPTH)]
    flat = ax.x3_depth(pd.concat(parts, ignore_index=True))
    assert flat["n_positive"] == 0 and flat["n_negative"] == 0 and flat["verdict"] == "no monotone trend; mean M1 peaks at k=16"
    assert set(up["vs_k16"]) == {"1", "4", "64", "inf"}


def test_x5_grid_expectations():
    parts = [runs(ax.FGD, reg.XF12, S, 90.0, source="E4x/x5_crossfactor")]
    for arm in (ax.K16, ax.R, "S08-CoBAS-noJoint-online"):
        def val(wi, s):
            g, c = divmod(wi, len(reg.XF_CPU_SIDE))                   # XF12 is ordered gpu-major
            return 90.0 + (-0.2 + 0.3 * c) * (1 if g < 3 else -1)     # the last multi-GPU level decreases with CPU load
        parts.append(runs(arm, reg.XF12, S, val, source="E4x/x5_crossfactor"))
    res = ax.x5_crossfactor(pd.concat(parts, ignore_index=True))["k16_vs_fgd"]
    assert res["rows_non_decreasing_in_cpu_load"] == 3 and res["n_rows"] == 4
    assert res["lowest_cpu_column_negative"] == 3
    assert res["grid_pp"]["multigpu20"]["cpu300"] == pytest.approx(0.4)


def test_x6_uses_twenty_seeds_and_completeness_counts_runs():
    s20 = reg.SEEDS_HELD_OUT + reg.SEEDS_EXTRA
    df = pd.concat([runs(ax.FGD, W, s20, 90.0), runs(ax.K16, W, s20, lambda wi, s: 90.2 if s < 62 else 90.6), runs(ax.R, W, s20, 90.5)], ignore_index=True)
    res = ax.x6_seeds(df)["k16_vs_fgd"]
    assert res["seeds10"]["mean"] == pytest.approx(0.2) and res["seeds20"]["mean"] == pytest.approx(0.4) and res["consistent_sign"]
    tree = pd.concat([runs(a, W, reg.SEEDS_EXTRA, 90.0, source="E4x/x6_seeds") for a in (ax.FGD, ax.K16, ax.R)], ignore_index=True)
    assert ax.completeness(tree, "x6_seeds") == {"n_expected": 540, "n_done": 540, "complete": True, "fatal_invariants": 0, "prior_leak_violations": 0,
                                                 "wall_s_median_by_arm": {ax.FGD: 100.0, ax.K16: 100.0, ax.R: 100.0}}
    assert not ax.completeness(tree.iloc[:-1], "x6_seeds")["complete"]
    # the top-16 lookahead arm was dropped by the smoke cost gate and is not expected
    assert ax.completeness(tree, "x8_lookahead")["n_expected"] == 180


def test_collect_pvalues_walks_nested_results():
    node = {"a": {"p_exact_twosided": 0.01, "b": {"sign_test_p": 0.5, "mean": 1.0}}, "c": {"p_exact_twosided": None}}
    assert sorted(ax.collect_pvalues(node)) == [("a", 0.01), ("a/b", 0.5)]
