"""Unit tests for src/multitrace/shapley_attr.py and the pure parts of run_shapley_attr.py.

Synthetic data only (repository policy CV-GEN-01: no real-data computation on a laptop).
Run:  .venv/bin/python -m pytest tests/test_shapley_attr.py -q
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "multitrace"))
sys.path.insert(0, str(REPO / "src"))

import shapley_attr as sa  # noqa: E402
from shapley_attr import Probe  # noqa: E402

GC = ("G", "C")
GCP = ("G", "C", "P")


def host(idle, cpu, idle_hp=None, cpu_hp=None, mem=None, model=None):
    st = {"idle_gpu": np.atleast_1d(np.asarray(idle, float)), "free_cpu": np.atleast_1d(np.asarray(cpu, float))}
    if idle_hp is not None:
        st["idle_gpu_hp"] = np.atleast_1d(np.asarray(idle_hp, float))
        st["free_cpu_hp"] = np.atleast_1d(np.asarray(cpu_hp, float))
    if mem is not None:
        st["free_mem"] = np.atleast_1d(np.asarray(mem, float))
    if model is not None:
        st["model"] = np.atleast_1d(np.asarray(model))
    return st


def random_state(rng, n=400, with_model=True):
    cap_gpu = rng.choice([1, 2, 4, 8], size=n).astype(float)
    cap_cpu = rng.choice([32, 64, 96, 128, 192], size=n).astype(float)
    cap_mem = rng.choice([128, 256, 512], size=n).astype(float)
    g_hp = cap_gpu * rng.uniform(0, 1, n)
    g_lp = (cap_gpu - g_hp) * rng.uniform(0, 1, n)
    c_hp = cap_cpu * rng.uniform(0, 1, n)
    c_lp = (cap_cpu - c_hp) * rng.uniform(0, 1, n)
    # make a good share of hosts have whole-number idle GPUs, as in real traces
    whole = rng.uniform(size=n) < 0.6
    g_hp = np.where(whole, np.floor(g_hp), g_hp)
    g_lp = np.where(whole, np.floor(g_lp), g_lp)
    st = {
        "idle_gpu": cap_gpu - g_hp - g_lp,
        "idle_gpu_hp": cap_gpu - g_hp,
        "free_cpu": cap_cpu - c_hp - c_lp,
        "free_cpu_hp": cap_cpu - c_hp,
        "free_mem": cap_mem * rng.uniform(0, 1, n),
    }
    if with_model:
        st["model"] = rng.choice(np.array(["A100", "L20", "H20"]), size=n)
    return st


# --------------------------------------------------------------------------- hand-computed table (paper intro example)
def test_hand_table_4g48c_and_8g96c():
    """Host with 4 idle GPUs and 32 free cores (papers/cobas_cscwd2027.tex:53)."""
    st = host(4, 32)
    v48 = sa.coalition_values(st, Probe(4, 48), GC)
    v96 = sa.coalition_values(st, Probe(8, 96), GC)
    # index: 0 none, 1 {G}, 2 {C}, 3 {G, C}
    assert v48.tolist() == [0.0, 0.0, 4.0, 4.0]
    assert v96.tolist() == [0.0, 0.0, 0.0, 4.0]


def test_dummy_player_4g48c():
    v = sa.coalition_values(host(4, 32), Probe(4, 48), GC)
    phi = sa.shapley(v)
    assert phi[0] == pytest.approx(0.0)  # G is a dummy: the host already has 4 whole cards
    assert phi[1] == pytest.approx(4.0)


def test_symmetry_8g96c():
    v = sa.coalition_values(host(4, 32), Probe(8, 96), GC)
    phi = sa.shapley(v)
    assert phi[0] == pytest.approx(2.0)
    assert phi[1] == pytest.approx(2.0)
    # 'both short' is exactly the Harsanyi dividend of the coalition {G, C}
    div = sa.harsanyi(v)
    assert div[sa.mask_of(GC, GC)] == pytest.approx(4.0)
    assert div[sa.mask_of(GC, ["G"])] == pytest.approx(0.0)
    assert div[sa.mask_of(GC, ["C"])] == pytest.approx(0.0)


def test_three_player_hand_example():
    """8-GPU / 96-core host: HP uses 2 GPUs + 40 cores, LP uses 4 GPUs + 40 cores; probe 4G/48C.
    all-priority view: idle 2 GPUs, 16 cores;  HP-only view: idle 6 GPUs, 56 cores."""
    st = host(idle=2, cpu=16, idle_hp=6, cpu_hp=56)
    v = sa.coalition_values(st, Probe(4, 48), GCP)
    expect = {(): 0, ("G",): 0, ("C",): 0, ("G", "C"): 2, ("P",): 4, ("G", "P"): 4, ("C", "P"): 4, ("G", "C", "P"): 6}
    for sub, val in expect.items():
        assert v[sa.mask_of(GCP, sub)] == pytest.approx(val), sub
    phi = sa.shapley(v)
    assert phi.tolist() == pytest.approx([1.0, 1.0, 4.0])
    band = sa.order_band(v)
    assert band["lo"].tolist() == pytest.approx([0.0, 0.0, 4.0])
    assert band["hi"].tolist() == pytest.approx([2.0, 2.0, 4.0])
    assert sa.check_efficiency(phi, v) <= 1e-12
    assert sa.check_monotone(v) == 0
    # relaxing G is bounded by the host's own idle GPUs, never unbounded
    assert v[-1] == pytest.approx(6.0)


def test_k_cap_single_copy():
    st = host(8, 500)
    assert sa.coalition_values(st, Probe(2, 8), GC, k_cap=None)[0] == pytest.approx(8.0)
    assert sa.coalition_values(st, Probe(2, 8), GC, k_cap=1)[0] == pytest.approx(2.0)
    assert sa.coalition_values(st, Probe(2, 8), GC, k_cap=1)[-1] == pytest.approx(2.0)


# --------------------------------------------------------------------------- axioms on random states
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("k_cap", [None, 1])
def test_efficiency_and_monotonicity_random(seed, k_cap):
    rng = np.random.default_rng(seed)
    st = random_state(rng)
    players = ("G", "C", "M", "T", "P")
    for g, c, m in [(1, 8, 32), (4, 48, 128), (8, 96, 256)]:
        v = sa.coalition_values(st, Probe(g, c, mem=m, model="A100"), players, k_cap=k_cap)
        phi = sa.shapley(v)
        assert sa.check_efficiency(phi, v) <= 1e-9
        assert sa.check_monotone(v) == 0
        assert np.all(phi >= -1e-9)  # monotone game -> non-negative Shapley values
        assert abs(phi.sum() - (v[-1] - v[0])) <= 1e-9 * max(1.0, abs(v[-1] - v[0]))


@pytest.mark.parametrize("seed", [10, 11])
def test_shapley_inside_order_band_and_band_matches_permutations(seed):
    rng = np.random.default_rng(seed)
    st = random_state(rng, n=300)
    players = ("G", "C", "M", "P")
    v = sa.coalition_values(st, Probe(4, 48, mem=128), players)
    phi = sa.shapley(v)
    band = sa.order_band(v)
    assert np.all(phi >= band["lo"] - 1e-9) and np.all(phi <= band["hi"] + 1e-9)
    # brute force over all d! orders
    margs = np.array([sa.waterfall(v, perm) for perm in itertools.permutations(range(len(players)))])
    assert band["lo"].tolist() == pytest.approx(margs.min(axis=0).tolist())
    assert band["hi"].tolist() == pytest.approx(margs.max(axis=0).tolist())
    # Shapley is the plain average of the d! waterfalls
    assert phi.tolist() == pytest.approx(margs.mean(axis=0).tolist())
    # each waterfall is efficient on its own
    assert margs.sum(axis=1) == pytest.approx(np.full(len(margs), v[-1] - v[0]))


def test_linearity_host_sum_equals_pooled():
    rng = np.random.default_rng(7)
    st = random_state(rng, n=250)
    probe = Probe(4, 48, mem=128)
    players = ("G", "C", "M", "P")
    per_host = sa.coalition_values_per_host(st, probe, players)  # (2**d, n)
    pooled = sa.coalition_values(st, probe, players)
    assert per_host.sum(axis=1).tolist() == pytest.approx(pooled.tolist())
    phi_host = sa.shapley(per_host)  # (d, n)
    assert phi_host.sum(axis=1).tolist() == pytest.approx(sa.shapley(pooled).tolist())


def test_harsanyi_dividends_sum_to_grand_coalition():
    rng = np.random.default_rng(5)
    v = sa.coalition_values(random_state(rng), Probe(8, 96), GCP)
    div = sa.harsanyi(v)
    assert div.sum() == pytest.approx(v[-1])
    # Shapley = sum over coalitions containing i of dividend / |S|
    phi = sa.shapley(v)
    for i in range(3):
        acc = sum(div[m] / bin(m).count("1") for m in range(1, 8) if m & (1 << i))
        assert phi[i] == pytest.approx(acc)


# --------------------------------------------------------------------------- the two rules in use are the two extreme waterfalls
def _classify(ig, ic, gpu_req, cpu_req, split_both):
    """The frozen rule (src/analyze.py:classify, vectorised build_aggregates.py:610-628); returns the cpu and both sums."""
    import analyze  # noqa: WPS433 - repository module under src/

    _frac, _whole, cpu_short, both = analyze.classify(ig, ic, gpu_req, cpu_req, split_both)
    return float(cpu_short), float(both)


@pytest.mark.parametrize("g,c", [(1, 8), (4, 48), (8, 96), (8, 128)])
def test_official_and_paper_rules_are_the_two_extreme_orders_k1(g, c):
    rng = np.random.default_rng(42 + g)
    n = 2000
    cap = rng.choice([1, 2, 4, 8], size=n).astype(float)
    ig = np.where(rng.uniform(size=n) < 0.7, np.floor(cap * rng.uniform(0, 1.2, n)), cap * rng.uniform(0, 1, n))
    ig = np.clip(ig, 0, cap)
    ic = rng.choice([0, 4, 8, 16, 32, 48, 64, 96, 128, 200], size=n).astype(float)
    st = {"idle_gpu": ig, "free_cpu": ic}
    v = sa.coalition_values(st, Probe(g, c), GC, k_cap=1)

    official_cpu, _ = _classify(ig, ic, g, c, split_both=False)
    paper_cpu, both = _classify(ig, ic, g, c, split_both=True)

    c_last = sa.waterfall(v, ["G", "C"], players=GC)[1]   # relax G first, CPU last
    c_first = sa.waterfall(v, ["C", "G"], players=GC)[1]  # relax CPU first
    assert c_last == pytest.approx(official_cpu)   # official script: 'GPU also short' lumped into CPU
    assert c_first == pytest.approx(paper_cpu)     # paper text: CPU-only
    band = sa.order_band(v)
    assert band["lo"][1] == pytest.approx(paper_cpu)
    assert band["hi"][1] == pytest.approx(official_cpu)
    # the gap between the two rules is the 'both short' mass, and two-player Shapley splits it in half
    assert official_cpu - paper_cpu == pytest.approx(both)
    assert sa.shapley(v)[1] == pytest.approx(0.5 * (official_cpu + paper_cpu))


# --------------------------------------------------------------------------- model pinning and gang probes
def test_model_player_is_structural():
    st = host(idle=[4, 4], cpu=[100, 100], model=["A100", "L20"])
    v = sa.coalition_values(st, Probe(4, 48, model="A100"), ("G", "C", "T"))
    assert v[0] == pytest.approx(4.0)
    assert v[sa.mask_of(("G", "C", "T"), ["T"])] == pytest.approx(8.0)
    phi = sa.shapley(v)
    assert phi.tolist() == pytest.approx([0.0, 0.0, 4.0])


def test_gang_probe_asw_player():
    # one cluster, two ASWs, 100 usable GPUs each (25 hosts x 4 GPUs); a 128-GPU gang fits only across ASWs
    n = 50
    st = {
        "idle_gpu": np.full(n, 4.0),
        "free_cpu": np.full(n, 96.0),
        "gang_across": np.array(["c0"] * n),
        "gang_within": np.array(["c0|a0"] * 25 + ["c0|a1"] * 25),
    }
    players = ("G", "C", "A")
    v = sa.coalition_values(st, Probe(gpu=1, cpu=12, gang=128), players)
    assert v[0] == pytest.approx(0.0)
    assert v[sa.mask_of(players, ["A"])] == pytest.approx(128.0)
    phi = sa.shapley(v)
    assert phi.tolist() == pytest.approx([0.0, 0.0, 128.0])
    assert sa.check_monotone(v) == 0


def test_gang_groups_must_be_nested():
    st = {
        "idle_gpu": np.full(4, 4.0), "free_cpu": np.full(4, 96.0),
        "gang_across": np.array(["c0", "c0", "c1", "c1"]),
        "gang_within": np.array(["a0", "a1", "a1", "a2"]),  # a1 straddles two clusters
    }
    with pytest.raises(ValueError):
        sa.coalition_values(st, Probe(gpu=1, cpu=12, gang=8), ("G", "A"))


def test_input_validation():
    with pytest.raises(ValueError):
        sa.coalition_values(host(4, 32), Probe(4, 48), ("G", "X"))
    with pytest.raises(ValueError):  # HP-only idle must not be smaller than all-priority idle
        sa.coalition_values(host(4, 32, idle_hp=3, cpu_hp=32), Probe(4, 48), GCP)
    with pytest.raises(ValueError):
        sa.shapley(np.zeros(6))


# --------------------------------------------------------------------------- runner: pure parts on synthetic frames
def _synthetic_asi_frame(rng, n=600):
    import pandas as pd

    import run_shapley_attr as rs

    cap_gpu = rng.choice([1, 2, 4, 8], size=n).astype(float)
    cap_cpu = rng.choice([64, 96, 128], size=n).astype(float)
    data = {
        "hour": rng.integers(0, 24, n),
        "cluster_id": rng.choice(np.array(["c0", "c1"]), size=n),
        "gpu_spec_public": rng.choice(np.array(["A100", "L20"]), size=n),
        "cap_gpu": cap_gpu,
        "cap_cpu": cap_cpu,
    }
    data["asw_id"] = np.char.add(np.char.add(data["cluster_id"].astype(str), "-"), rng.integers(0, 3, n).astype(str))
    rem_g, rem_c = cap_gpu.copy(), cap_cpu.copy()
    for p in rs.PRIOS:
        used = np.floor(rem_g * rng.uniform(0, 0.7, n))
        rem_g -= used
        standby = np.zeros(n)
        cg = np.floor(rem_c * rng.uniform(0, 0.5, n))
        rem_c -= cg
        co = np.floor(rem_c * rng.uniform(0, 0.5, n))
        rem_c -= co
        data[f"{p}_used_gpu_hours"] = used * rng.uniform(0.5, 1.0, n)
        data[f"{p}_standby_gpu_hours"] = standby
        data[f"{p}_gpu_req"] = used
        data[f"{p}_cpu_req_gpu_pods"] = cg
        data[f"{p}_cpu_req_cpuonly"] = co
    return pd.DataFrame(data)


def test_runner_asi_tables_and_judgement_on_synthetic_frames():
    import run_shapley_attr as rs

    rng = np.random.default_rng(123)
    days = [7, 8, 14 + 7, 14 + 8, 35, 36, 109, 110]  # test, test, test, test, test, test, replication, replication
    splits = [rs.asi_day_split(d) for d in days]
    assert splits == ["test"] * 6 + ["replication"] * 2
    per_day = {}
    for _ in days:
        fr = _synthetic_asi_frame(rng)
        for lab, tab in rs.asi_frame_tables(fr).items():
            per_day.setdefault(lab, []).append(tab)
    tables = {lab: np.stack(rows) for lab, rows in per_day.items()}
    n_labels = len(rs.OTHER_MODES) * len(rs.CPU_BASES) * len(rs.GPU_BASES) * len(rs.K_CAPS) * len(rs.ASI_PROBES)
    assert len(tables) == n_labels
    assert all(arr.shape == (len(days), 8) for arr in tables.values())

    out = rs._asi_judgements(days, splits, tables)
    assert len(out) == len(rs.OTHER_MODES) * len(rs.ASI_PROBES)
    for key, j in out.items():
        assert j["gate"]["pass"], key
        assert j["gate"]["efficiency_residual_rel_max"] <= 1e-9
        assert j["n_test_units"] == 6
        s = j["primary_summary"]
        assert sum(s["shapley"].values()) == pytest.approx(s["trapped"])
        assert "verdict" in j and "replication_summary" in j
        for p in rs.ASI_PLAYERS:
            assert s["band_lo"][p] - 1e-9 <= s["shapley"][p] <= s["band_hi"][p] + 1e-9

    # treating 'Other' as non-evictable can only shrink what relaxing P unlocks
    for p_name, *_ in rs.ASI_PROBES:
        lab = "V0|used_std|kinf|{}|" + p_name
        a = tables[lab.format("other_evictable")].sum(axis=0)
        b = tables[lab.format("other_as_hp")].sum(axis=0)
        assert a[-1] >= b[-1] - 1e-9
        assert a[0] == pytest.approx(b[0])  # nothing relaxed: identical baseline


def test_runner_structural_T_and_gang_tables():
    import run_shapley_attr as rs

    fr = _synthetic_asi_frame(np.random.default_rng(9), n=800)
    t_tabs = rs.asi_frame_tables_with_T(fr, ["A100", "L20"])
    assert set(t_tabs) == {f"{m}|{p}" for m in ("A100", "L20") for p in rs.ASI_PRIMARY_PROBES}
    for tab in t_tabs.values():
        assert tab.shape == (16,) and sa.check_monotone(tab) == 0
    g_tabs = rs.asi_frame_tables_gang(fr, 16, 12.0)
    (tab,) = g_tabs.values()
    assert tab.shape == (16,) and sa.check_monotone(tab) == 0
    assert np.all(np.mod(tab, 16) == 0)  # whole gangs only, in every coalition


def test_runner_block_bootstrap_and_stability_flags():
    import run_shapley_attr as rs

    # a game where C clearly dominates on every unit: stable, and not a 'negative' result
    unit = sa.coalition_values(host(idle=[4] * 10 + [2], cpu=[8] * 10 + [100]), Probe(4, 48), GC)
    units = np.stack([unit * (1 + 0.01 * i) for i in range(12)])
    j = rs.judge_object(GC, {"kinf": units, "k1": units}, "kinf", block_ids=[i // 2 for i in range(12)],
                        primary_replication=units[:2])
    assert j["top"] == "C" and j["stable"] and j["robust"]
    assert j["criterion2_frac_units_same_top"] == pytest.approx(1.0)
    assert j["criterion3_block_bootstrap"]["excludes_zero"]
    assert j["verdict"].startswith("STABLE+ROBUST")
    # the top player flips between two specs of the family -> negative result C
    flipped = units[:, [0, 2, 1, 3]]  # swap the roles of G and C
    j2 = rs.judge_object(GC, {"kinf": units, "k1": flipped}, "kinf", block_ids=[i // 2 for i in range(12)])
    assert not j2["criterion1_same_top_across_family"] and j2["negative_C_no_stable_dominant"]
    assert not j2["stable"]
    # no test units -> explicit verdict instead of a fake conclusion
    j3 = rs.judge_object(GC, {"kinf": units[:0], "k1": units[:0]}, "kinf", block_ids=[])
    assert j3["verdict"] == "NO_TEST_UNITS"


def test_from_master_summary_arithmetic():
    import run_shapley_attr as rs

    ms = REPO / "results_summary" / "master_summary.json"
    if not ms.exists():
        pytest.skip("master_summary.json not present")
    res = rs.from_master_summary(ms)
    row = next(r for r in res["pai20_two_constraint_band"] if r["probe"] == "8G_96C")
    assert row["cpu_band_pct"] == pytest.approx([1.5924, 84.1471], abs=1e-3)
    assert row["gpu_band_pct"] == pytest.approx([10.0402, 92.5949], abs=1e-3)
    assert row["cpu_two_player_shapley_pct"] == pytest.approx(0.5 * (1.5924 + 84.1471), abs=1e-3)
    assert abs(row["closure_residual_pp"]) < 0.05
