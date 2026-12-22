"""Synthetic-data unit tests for src/multitrace/run_borg_e9v2.py (PREREG_BORG_E9V2.md).

No trace data is read. Run with:
    .venv/bin/python -m pytest tests/test_borg_e9v2.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "multitrace"))

import run_borg_e9v2 as bv  # noqa: E402

try:  # the frozen module needs duckdb, scipy and spec/ref at import time
    from run_borg_e9 import _simulate_borg_2d_window as frozen_window
except Exception:  # pragma: no cover - depends on the local environment
    frozen_window = None

US = 1_000_000
T0, T1 = bv.window_bounds(0)


def sampled_ids(n, keep=bv.EXTRACT_KEEP, want=True):
    """Collection ids (instance_index 0) whose sample key is below / not below `keep`."""
    out, c = [], 1
    while len(out) < n:
        if (int(bv.sample_key(np.array([c]), np.array([0]))[0]) < keep) == want:
            out.append(c)
        c += 1
    return out


def make_stream(rows):
    return pd.DataFrame(rows, columns=["t_in", "t_out", "req_cpu", "req_mem"]).astype(float)


# ---------------------------------------------------------------------------------------------
# extraction SQL
# ---------------------------------------------------------------------------------------------
def test_intervals_sql_builds_runs_from_events(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    a, b, c = sampled_ids(3)
    (not_sampled,) = sampled_ids(1, want=False)
    req = {"cpus": 0.01, "memory": 0.02}
    ev = [
        # instance a: run 10-20 (evicted), restarted at the same microsecond, run 20-30, restarted at 40 and never ends
        (10, 3, a, 0, None, req), (20, 4, a, 0, None, req), (20, 3, a, 0, None, req), (30, 6, a, 0, None, req), (40, 3, a, 0, None, req),
        # instance b: scheduled before the trace starts (time 0), killed at 50; SUBMIT rows are ignored
        (0, 0, b, 0, None, req), (0, 3, b, 0, None, req), (50, 7, b, 0, None, req),
        # instance c runs inside an alloc set: excluded
        (5, 3, c, 0, 77, req), (9, 6, c, 0, 77, req),
        # not in the sample: excluded
        (5, 3, not_sampled, 0, None, req), (9, 6, not_sampled, 0, None, req),
    ]
    df = pd.DataFrame(ev, columns=["time", "type", "collection_id", "instance_index", "alloc_collection_id", "resource_request"])
    f = tmp_path / "instance_events-000000000000.parquet.gz"
    con = duckdb.connect()
    con.register("df", df)
    con.execute(f"COPY (SELECT time, type, collection_id, instance_index, alloc_collection_id::BIGINT AS alloc_collection_id, "
                f"resource_request FROM df) TO '{f}' (FORMAT PARQUET)")
    iv = con.execute(bv.intervals_sql([str(f)], t_last=10**9)).df()
    got = sorted((int(r.collection_id), int(r.t_start), None if pd.isna(r.t_end) else int(r.t_end)) for r in iv.itertuples())
    assert got == sorted([(a, 10, 20), (a, 20, 30), (a, 40, None), (b, 0, 50)])
    assert set(iv["req_cpu"]) == {0.01} and set(iv["req_mem"]) == {0.02}
    # events at or after the horizon are not read: the run that ends after it stays open
    iv2 = con.execute(bv.intervals_sql([str(f)], t_last=45)).df()
    assert pd.isna(iv2.loc[iv2["collection_id"] == b, "t_end"]).all()


def test_sample_key_matches_its_sql_form():
    duckdb = pytest.importorskip("duckdb")
    rng = np.random.default_rng(0)
    cid = rng.integers(1, 4 * 10**11, 500)
    idx = rng.integers(0, 5000, 500)
    df = pd.DataFrame({"collection_id": cid, "instance_index": idx})  # noqa: F841
    sql = duckdb.connect().execute(f"SELECT {bv.sample_key_sql()} AS k FROM df").df()["k"].to_numpy()
    assert np.array_equal(sql, bv.sample_key(cid, idx))


# ---------------------------------------------------------------------------------------------
# windows and machine sets
# ---------------------------------------------------------------------------------------------
def test_window_stream_clamps_orders_and_thins():
    ids = sampled_ids(4, keep=1)                                     # survive every thinning rate
    (dropped,) = sampled_ids(1, keep=1, want=False)
    iv = pd.DataFrame({
        "collection_id": ids + [dropped, ids[0]],
        "instance_index": [0, 0, 0, 0, 0, 1],
        "t_start": [T0 - 50 * US, T0 - 90 * US, T0 + 10 * US, T1 - 5 * US, T0 + 1 * US, T1 + 1],
        "t_end": [T0 + 30 * US, np.nan, T0 + 20 * US, T1 + 99 * US, T0 + 2 * US, T1 + 9],
        "req_cpu": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "req_mem": [0.01] * 6,
    })
    s = bv.window_stream(iv, 0, keep=1)
    # running-at-start tasks first, in order of their observed start; then arrivals by time; the last row is outside the window
    assert s["req_cpu"].tolist() == [0.2, 0.1, 0.3, 0.4]
    assert s["t_in"].tolist() == [T0, T0, T0 + 10 * US, T1 - 5 * US]
    assert s["t_out"].tolist() == [T1, T0 + 30 * US, T0 + 20 * US, T1]
    assert (s["t_out"] > s["t_in"]).all()


def test_choose_keep_respects_the_event_cap(monkeypatch):
    n = 3000
    rng = np.random.default_rng(1)
    iv = pd.DataFrame({"collection_id": rng.integers(1, 10**9, n), "instance_index": rng.integers(0, 100, n),
                       "t_start": T0 + rng.integers(0, bv.WINDOW_LEN_US - 10, n), "t_end": np.nan, "req_cpu": 0.01, "req_mem": 0.01})
    monkeypatch.setattr(bv, "THIN_LADDER", [1000, 500, 100])
    monkeypatch.setattr(bv, "MAX_EVENTS_PER_WINDOW", 2000)
    keep, counts = bv.choose_keep(iv)
    assert keep == 500 and max(counts) <= 2000
    assert len(bv.window_stream(iv, 0, 1000)) == n


def test_choose_machines_is_a_minimal_nested_prefix():
    rng = np.random.default_rng(2)
    mach = pd.DataFrame({"cap_cpu": rng.choice([0.25, 0.5, 1.0], 400), "cap_mem": rng.choice([0.25, 0.5, 1.0], 400)})
    stream = make_stream([(T0, T1, 0.02, 0.01)] * 2000)               # mean demand 40 CPU, 20 memory
    sels = {ld: bv.choose_machines(mach, stream, ld, seed=5) for ld in (0.8, 1.0, 1.2)}
    for ld, sel in sels.items():
        cc, cm = mach["cap_cpu"].to_numpy()[sel], mach["cap_mem"].to_numpy()[sel]
        assert cc.sum() * ld >= 40 - 1e-9 and cm.sum() * ld >= 20 - 1e-9
        assert cc[:-1].sum() * ld < 40 or cm[:-1].sum() * ld < 20    # one machine fewer would not be enough
    assert len(sels[1.2]) < len(sels[1.0]) < len(sels[0.8])
    assert np.array_equal(sels[0.8][: len(sels[1.2])], sels[1.2])    # same shuffle, shorter prefix
    assert not np.array_equal(bv.choose_machines(mach, stream, 1.0, seed=6), sels[1.0])


# ---------------------------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------------------------
def random_stream(rng, n=1500, span_s=8_000, dur_hi_s=3000):
    t = np.sort(rng.integers(0, span_s, n)) * US + T0
    d = rng.integers(60, dur_hi_s, n) * US
    return make_stream(list(zip(t, t + d, rng.choice([0.01, 0.02, 0.05, 0.11], n), rng.choice([0.01, 0.03, 0.06, 0.09], n))))


def test_toy_reject_and_in_window_accounting():
    cap = np.array([1.0])
    s = make_stream([
        (T0, T0 + 3600 * US, 0.6, 0.1),             # admitted, 1 h
        (T0 + 60 * US, T0 + 7200 * US, 0.6, 0.1),   # does not fit -> rejected
        (T0 + 3600 * US, T0 + 7200 * US, 0.4, 0.1), # the first task left exactly now -> admitted, 1 h
    ])
    for pol in bv.POLICIES:
        r = bv.simulate(cap, cap, s, pol)
        assert r["rejected_tasks"] == 1 and r["conservation_violations"] == 0
        assert r["adm_cpu_pct"] == pytest.approx(100 * (0.6 + 0.4) / (0.6 + 0.6 * 119 / 60 + 0.4))
        assert r["admitted_pct"] == pytest.approx(0.5 * (r["adm_cpu_pct"] + r["adm_mem_pct"]))


@pytest.mark.parametrize("seed", range(4))
def test_conservation_and_determinism_under_overload(seed):
    rng = np.random.default_rng(seed)
    s = random_stream(rng)
    cap_c, cap_m = rng.choice([0.5, 1.0], 12), rng.choice([0.5, 1.0], 12)
    for pol in bv.POLICIES:
        r = bv.simulate(cap_c, cap_m, s, pol)
        assert r["conservation_violations"] == 0
        assert r["rejected_tasks"] > 0                               # the pool is far too small
        assert 0 < r["admitted_pct"] < 100
        assert r == bv.simulate(cap_c, cap_m, s, pol, bv.prior_schedule(s))


def test_everything_fits_on_a_large_pool():
    s = random_stream(np.random.default_rng(9))
    cap = np.full(400, 1.0)
    for pol in bv.POLICIES:
        r = bv.simulate(cap, cap, s, pol)
        assert r["rejected_tasks"] == 0 and r["admitted_pct"] == pytest.approx(100.0)


def test_prior_uses_strictly_earlier_tasks_only():
    s = random_stream(np.random.default_rng(3), n=1200)
    base = bv.prior_schedule(s)
    changed = s.copy()
    changed.loc[500:, ["req_cpu", "req_mem"]] = 0.5                   # alter tasks 500.. only
    alt = bv.prior_schedule(changed)
    assert base[250] == alt[250] and base[500] == alt[500]            # priors at positions <= 500 never see them
    assert base[750] != alt[750]
    assert min(base) == bv.PRIOR_REFRESH


@pytest.mark.skipif(frozen_window is None, reason="frozen Borg replay not importable here")
@pytest.mark.parametrize("seed", range(3))
def test_placement_engine_matches_the_frozen_replay(seed):
    """Same scores, same prior, same tie-breaking: on a stream the frozen code can express (durations under its 2 h cap,
    no window clamping) both must reject the same number of tasks and admit the same CPU-hours."""
    rng = np.random.default_rng(40 + seed)
    s = random_stream(rng, n=1200)
    cap_c, cap_m = rng.choice([0.5, 1.0], 10), rng.choice([0.5, 1.0], 10)
    mach = pd.DataFrame({"cap_cpu": cap_c, "cap_mem": cap_m})
    arr = pd.DataFrame({"t_sub_us": s["t_in"], "req_cpu": s["req_cpu"], "req_mem": s["req_mem"], "dur_s": (s["t_out"] - s["t_in"]) / US})
    for pol in bv.POLICIES:
        old = frozen_window(mach, arr, pol, cap_scale=1.0)
        new = bv.simulate(cap_c, cap_m, s, pol)
        assert new["rejected_tasks"] == old["rejected_tasks"], pol
        assert new["adm_cpu_pct"] * new["offered_cpu_h"] / 100 == pytest.approx(old["admitted_cpu_ncu_hours"], abs=1e-3), pol


def test_gap_share():
    probes = [(1.0, 1.0, 1.0)]
    # machine 1 has CPU only, machine 2 memory only: two single-dimension copies each way, none jointly
    assert bv.gap_share(np.array([2.0, 0.0]), np.array([0.0, 2.0]), probes) == pytest.approx(1.0)
    assert bv.gap_share(np.array([2.0, 2.0]), np.array([2.0, 2.0]), probes) == pytest.approx(0.0)
    assert bv.gap_share(np.array([0.0]), np.array([0.0]), probes) == 0.0


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
def fake_results(delta_k16_vs_fgd, n_cells=8):
    out = []
    for ci in range(n_cells):
        rows = []
        for w in range(4):
            for load in bv.LOADS:
                for pol in bv.POLICIES:
                    adm = 90.0 + ci * 0.1
                    if pol == "CoBAS-2D-k16":
                        adm += delta_k16_vs_fgd * (1 + 0.1 * ci)
                    if pol == "Tetris-2D":
                        adm += 2.0 * (1 if ci % 2 else -1) * (1 + 0.1 * ci)
                    rows.append({"cell": f"cell_{ci}", "window": w, "load": load, "policy": pol, "admitted_pct": adm, "adm_cpu_pct": adm,
                                 "adm_mem_pct": adm, "reject_pct": 100 - adm, "gap_share_mean": 0.01, "n_machines": 100, "n_tasks": 1000,
                                 "offered_cpu_h": 5.0 + ci + w, "offered_mem_h": 3.0 + ci + w, "conservation_violations": 0})
        out.append({"cell": f"cell_{ci}", "keep_per_mille": 10, "events_per_window": [1000] * 4, "rows": rows,
                    "deterministic_rerun_identical": True, "elapsed_s": 1.0})
    return out


def test_analyze_verdicts_follow_the_registered_rules():
    up = bv.analyze(fake_results(+1.0))
    assert up["gates"]["all_pass"] and up["n_cells"] == 8
    p = up["contrasts"]["load_1"]["B-P"]
    assert p["wins"] == 8 and p["losses"] == 0
    assert p["p_exact_twosided"] == pytest.approx(2 / 256)            # smallest possible exact p with 8 cells
    assert up["verdicts_primary_load"]["B-P"] == "better" and up["verdicts_primary_load"]["B-K1"] == "better"
    assert up["verdicts_primary_load"]["B-K2"] == "no significant difference"      # Tetris is ahead in 4 cells and behind in 4
    down = bv.analyze(fake_results(-1.0))
    assert down["verdicts_primary_load"]["B-P"] == "worse"
    flat = bv.analyze(fake_results(0.0))
    assert flat["verdicts_primary_load"]["B-P"] == "no significant difference"
    assert "p_holm" not in up["contrasts"]["load_1"]["B-K3"]          # the depth ablation is outside the Holm family


def test_gates_catch_violations_and_unequal_streams():
    res = fake_results(0.5)
    res[0]["rows"][0]["conservation_violations"] = 1
    assert not bv.analyze(res)["gates"]["G1_conservation"]["pass"]
    res = fake_results(0.5)
    res[1]["rows"][0]["offered_cpu_h"] += 1e-3
    g = bv.analyze(res)["gates"]
    assert not g["G2_same_stream_for_all_policies"]["pass"] and not g["all_pass"]
    res = fake_results(0.5)
    res[2]["deterministic_rerun_identical"] = False
    assert not bv.analyze(res)["gates"]["G3_deterministic"]["pass"]


def test_holm():
    assert bv.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
