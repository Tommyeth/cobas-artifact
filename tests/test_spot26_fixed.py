"""Synthetic-data unit tests for src/multitrace/spot26_replay_fixed.py (DEVIATION_SPOT26.md).

No trace data is read. Run with:
    .venv/bin/python -m pytest tests/test_spot26_fixed.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "multitrace"))

import spot26_replay_fixed as sf  # noqa: E402

try:  # the frozen module needs duckdb and ortools at import time
    from run_pai_spot_lingjun_helios import simulate_spot_block as frozen_sim
except Exception:  # pragma: no cover - depends on the local environment
    frozen_sim = None

H = 3600.0
PROBES = [("M", 8.0, 16.0, 1.0)]
MED = {("M", "HP"): 5 * H, ("M", "Spot"): 10 * H}


def nodes(n=1, gpus=8.0, cpus=64.0, model="M"):
    return pd.DataFrame({"gpu_model": [model] * n, "gpu_capacity_num": [gpus] * n, "cpu_num": [cpus] * n})


def jobs(rows):
    cols = ["submit_time", "gpu_model", "worker_num", "gpu_request", "cpu_request", "duration", "job_type"]
    return pd.DataFrame(rows, columns=cols)


def toy_block():
    """One 8-GPU node. A Spot job is preempted by an HP job; its stale completion record fires at t=10h."""
    return jobs([
        (0.0, "M", 1, 8.0, 16.0, 10 * H, "Spot"),     # A: runs 0-10h unless preempted
        (1 * H, "M", 1, 8.0, 16.0, 5 * H, "HP"),      # B: preempts A, runs 1-6h
        (7 * H, "M", 1, 8.0, 16.0, 5 * H, "HP"),      # C: node is free again, runs 7-12h
        (10.5 * H, "M", 1, 8.0, 16.0, 5 * H, "HP"),   # D: node is still held by C -> must be rejected
    ])


def test_toy_fixed_rejects_the_job_that_only_fits_on_ghost_capacity():
    r = sf.simulate_spot_block_fixed(nodes(), toy_block(), PROBES, MED, "CoBAS-full-preempt")
    assert r["preempted_spot_jobs"] == 1
    assert r["admitted_hp_gpu_hours"] == pytest.approx(80.0)        # B and C only
    assert r["rejected_hp_jobs"] == 1                                # D
    assert r["expost_preempt_lost_gpu_hours"] == pytest.approx(8.0)  # A ran one hour on 8 GPUs
    assert r["admitted_spot_gpu_hours"] == pytest.approx(8.0)
    assert r["over_capacity_events"] == 0


@pytest.mark.skipif(frozen_sim is None, reason="frozen simulator not importable here")
def test_toy_frozen_admits_work_the_node_cannot_hold():
    r = frozen_sim(nodes(), toy_block(), PROBES, MED, "CoBAS-full-preempt")
    assert r["admitted_hp_gpu_hours"] == pytest.approx(120.0)        # D admitted while C still holds the node
    assert r["rejected_hp_jobs"] == 0


def random_block(rng, n_jobs=400, n_nodes=6):
    t = np.sort(rng.uniform(0, 40 * H, n_jobs))
    return jobs([
        (float(t[i]), "M", int(rng.choice([1, 1, 2])), float(rng.choice([1.0, 2.0, 4.0, 8.0])), float(rng.choice([8.0, 16.0, 32.0])),
         float(rng.uniform(0.2, 12.0) * H), str(rng.choice(["HP", "Spot"], p=[0.6, 0.4])))
        for i in range(n_jobs)
    ]), nodes(n_nodes)


@pytest.mark.parametrize("seed", range(6))
def test_fixed_never_exceeds_physical_gpu_hours(seed):
    """All GPU-hours credited (HP in full, Spot net of the preempted remainder) must fit in capacity x elapsed time."""
    blk, nd = random_block(np.random.default_rng(seed))
    span_h = (float((blk["submit_time"] + blk["duration"]).max()) - float(blk["submit_time"].min())) / H
    bound = float(nd["gpu_capacity_num"].sum()) * span_h
    for pol in sf.POLICIES:
        r = sf.simulate_spot_block_fixed(nd, blk, PROBES, MED, pol)
        assert r["over_capacity_events"] == 0
        assert r["admitted_hp_gpu_hours"] + r["admitted_spot_gpu_hours"] <= bound + 1e-6


@pytest.mark.skipif(frozen_sim is None, reason="frozen simulator not importable here")
@pytest.mark.parametrize("seed", range(6))
def test_non_preempting_policies_are_unchanged_by_the_fix(seed):
    blk, nd = random_block(np.random.default_rng(100 + seed))
    for pol in sf.POLICIES:
        if pol in sf.PREEMPTING:
            continue
        a, b = frozen_sim(nd, blk, PROBES, MED, pol), sf.simulate_spot_block_fixed(nd, blk, PROBES, MED, pol)
        assert all(a[m] == b[m] for m in sf.METRICS), pol


@pytest.mark.skipif(frozen_sim is None, reason="frozen simulator not importable here")
def test_fix_only_removes_credit_from_the_preempting_policy():
    worse = 0
    for seed in range(6):
        blk, nd = random_block(np.random.default_rng(200 + seed), n_jobs=600, n_nodes=4)
        a = frozen_sim(nd, blk, PROBES, MED, "CoBAS-full-preempt")
        b = sf.simulate_spot_block_fixed(nd, blk, PROBES, MED, "CoBAS-full-preempt")
        if a["preempted_spot_jobs"] == 0:
            assert all(a[m] == b[m] for m in sf.METRICS)
        worse += int(b["admitted_hp_gpu_hours"] < a["admitted_hp_gpu_hours"])
    assert worse >= 1                                                # the defect is visible on contended synthetic blocks


def test_block_inputs_use_only_past_jobs_for_the_prior():
    rng = np.random.default_rng(7)
    n = 900
    jb = pd.DataFrame({
        "submit_time": np.sort(rng.uniform(0, 9 * sf.BLOCK_LEN, n)), "gpu_model": "M", "worker_num": 1,
        "gpu_request": rng.choice([1.0, 8.0], n), "cpu_request": rng.choice([8.0, 16.0], n),
        "duration": rng.uniform(600, 7200, n), "job_type": rng.choice(["HP", "Spot"], n),
    })
    # jobs of the last block ask for a shape that never occurs earlier
    late = jb["submit_time"] >= 8 * sf.BLOCK_LEN
    jb.loc[late, "gpu_request"] = 3.0
    sub_nodes, med_dur, blocks = sf.build_block_inputs(nodes(10), jb, ["M"], 0.70)
    assert len(sub_nodes) == 7
    assert [b for b, _, _ in blocks] == [1, 2, 4, 5, 7, 8]           # blocks with id % 3 == 0 are training blocks
    last_probes = blocks[-1][2]
    assert all(pg != 3.0 for _, pg, _, _ in last_probes)             # the block's own jobs are not in its prior
    assert sum(w for *_, w in last_probes) == pytest.approx(1.0)


def test_gates():
    row = lambda v, pol, hp: {"version": v, "regime": "r", "block_id": 1, "policy": pol, "admitted_hp_gpu_hours": hp,  # noqa: E731
                              "admitted_spot_gpu_hours": 1.0, "rejected_hp_jobs": 0, "preempted_spot_jobs": 0, "expost_preempt_lost_gpu_hours": 0.0}
    rows = [row("frozen", "BestFit", 10.0), row("fixed", "BestFit", 10.0), row("frozen", "CoBAS-full-preempt", 12.0), row("fixed", "CoBAS-full-preempt", 11.0)]
    assert sf.gate_non_preempting_identical(rows)["pass"]
    rows[1]["admitted_hp_gpu_hours"] = 9.0
    assert not sf.gate_non_preempting_identical(rows)["pass"]
    master = {"spot26": {"v2_node_scaled_regimes": {"r": [dict(row("x", "BestFit", 10.0))]}}}
    assert sf.gate_published({"r": [row("frozen", "BestFit", 10.0)]}, master)["pass"]
    assert not sf.gate_published({"r": [row("frozen", "BestFit", 10.5)]}, master)["pass"]
