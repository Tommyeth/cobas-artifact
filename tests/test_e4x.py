"""Unit tests for the E4x registry, runner front-end and cross-factor workload builder (no simulator run)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FGD_DIR = REPO / "src" / "multitrace" / "fgd"
sys.path.insert(0, str(FGD_DIR))

import e4x_registry as reg  # noqa: E402
import make_crossfactor_workloads as xf  # noqa: E402
import run_e4x  # noqa: E402

EXPECTED_RUNS = {
    "x1_native_rearr": 540, "x2_e4b_fullarms": 600, "x3_depth": 540, "x4a_prior_oracle": 360, "x4b_ordered": 270,
    "x5_crossfactor": 480, "x6_seeds": 540, "x7_rearr_budget": 900, "x8_lookahead": 360, "x9_memcap": 180,
}


def test_run_counts_match_the_preregistration():
    assert {e: len(reg.build_jobs(e)) for e in reg.EXPERIMENTS} == EXPECTED_RUNS
    assert sum(EXPECTED_RUNS.values()) == 4770


def test_job_keys_are_unique_across_the_whole_suite_and_disjoint_from_e4b_primary():
    keys = [reg.job_key(j) for e in reg.EXPERIMENTS for j in reg.build_jobs(e)]
    assert len(keys) == len(set(keys))
    primary = {f"E4b/confirm_b/{a}/{w}/{s}" for a in (reg.FGD, reg.K16, reg.COBAS_R) for w in reg.H6 for s in range(52, 62)}
    assert not (set(keys) & primary)
    # x2 together with the E4b primary arms gives the full tier-1 grid on the six workloads
    x2 = {reg.job_key(j) for j in reg.build_jobs("x2_e4b_fullarms")}
    assert len(x2 | primary) == 13 * 6 * 10


def test_frozen_arm_ids_exist_in_the_frozen_runner_and_new_ids_do_not():
    src = (FGD_DIR / "run_e4_suite.py").read_text(encoding="utf-8")
    frozen_ids = set(re.findall(r'^    "([A-Z][0-9A-Za-z]*-[^"]+)": \{$', src, flags=re.M))
    assert set(reg.FROZEN_ARM_IDS) <= frozen_ids
    assert not (set(reg.NEW_ARMS) & frozen_ids)
    for e in reg.EXPERIMENTS.values():
        for a in e["arms"]:
            assert a in frozen_ids or a in reg.NEW_ARMS


def test_new_arms_differ_from_their_frozen_template_only_in_the_intended_setting():
    pytest.importorskip("yaml")
    import run_e4_suite as base

    def strip(spec):
        s = json.loads(json.dumps(spec))
        s.pop("family", None), s.pop("provenance", None)
        return s

    k16, r09, r03 = strip(base.ARMS[reg.K16]), strip(base.ARMS[reg.COBAS_R]), strip(base.ARMS["R03-FGD-fragMultiPod"])
    for aid, key, val in [("S07k4-CoBAS-k4-online", "depthK", 4), ("S07k64-CoBAS-k64-online", "depthK", 64),
                          ("S07kinf-CoBAS-kinf-online", "depthK", 0), ("S07r4-CoBAS-k16-rollout4", "rolloutTopK", 4),
                          ("S07r16-CoBAS-k16-rollout16", "rolloutTopK", 16), ("S07m-CoBAS-k16-memInCap", "memInCap", True)]:
        got = strip(reg.NEW_ARMS[aid])
        assert got["ext_cfg"]["cobasScore"][key] == val
        got["ext_cfg"]["cobasScore"] = {k: v for k, v in got["ext_cfg"]["cobasScore"].items() if k != key or k in k16["ext_cfg"]["cobasScore"]}
        got["ext_cfg"]["cobasScore"][key] = k16["ext_cfg"]["cobasScore"].get(key, got["ext_cfg"]["cobasScore"].get(key))
        if key not in k16["ext_cfg"]["cobasScore"]:
            got["ext_cfg"]["cobasScore"].pop(key)
        assert got == k16, aid
    for aid, key, val in [("R09r005-CoBAS-R-rho0.5pct", "rho", 0.005), ("R09r010-CoBAS-R-rho1pct", "rho", 0.01),
                          ("R09r050-CoBAS-R-rho5pct", "rho", 0.05), ("R09b2-CoBAS-R-b2", "maxMovesPerFailB", 2),
                          ("R09b8-CoBAS-R-b8", "maxMovesPerFailB", 8)]:
        got = strip(reg.NEW_ARMS[aid])
        assert got["ext_cfg"]["onlineRearrange"][key] == val
        got["ext_cfg"]["onlineRearrange"][key] = r09["ext_cfg"]["onlineRearrange"][key]
        assert got == r09, aid
    for aid, pol in [("R01-FGD-cosSim", "cosSim"), ("R02-FGD-fragOnePod", "fragOnePod"), ("R04-FGD-randomVictim", "randomVictim")]:
        got = strip(reg.NEW_ARMS[aid])
        assert got["ext_cfg"]["onlineRearrange"]["policy"] == pol
        got["ext_cfg"]["onlineRearrange"]["policy"] = "fragMultiPod"
        assert got == r03, aid


def test_workload_sets():
    assert len(reg.H18) == 18 == len(set(reg.H18)) and not (set(reg.H18) & set(reg.DEV5))
    assert len(reg.XF12) == 12 == len(set(reg.XF12)) and reg.XF12[0] == "xmg20c100" and reg.XF12[-1] == "xmg50c300"
    assert not (set(reg.XF12) & set(reg.H18 + reg.DEV5))
    assert reg.XF_RECIPES["xmg40c250"] == {"gpu_side": "multigpu40", "cpu_side": "cpu250"}


def test_cost_model_marks_inferred_parts():
    rows = {r["exp_id"]: r for r in reg.summarise()}
    assert rows["x3_depth"]["est_core_h_inferred_part"] == 0.0
    assert rows["x8_lookahead"]["est_core_h_inferred_part"] == rows["x8_lookahead"]["est_core_h"] > 0
    assert rows["x2_e4b_fullarms"]["est_core_h"] == pytest.approx(
        60 * 2 * sum(reg.MEASURED_WALL_S[a] for a in reg.EXPERIMENTS["x2_e4b_fullarms"]["arms"]) / 3600.0, abs=0.1)
    total = sum(r["est_core_h"] for r in rows.values())
    assert 3000 < total < 9000


def test_unshuffled_option_only_in_x4b_and_smoke():
    for e in reg.EXPERIMENTS:
        flags = {j["shuffle"] for j in reg.build_jobs(e)}
        assert flags == ({False} if e == "x4b_ordered" else {True})
    smoke = reg.build_smoke_jobs()
    assert {j["arm"] for j in smoke if j["shuffle"]} == set(reg.NEW_ARMS)
    assert sum(1 for j in smoke if not j["shuffle"]) == 1


def test_emit_jobs_and_list(tmp_path, monkeypatch, capsys):
    out = tmp_path / "jobs.jsonl"
    monkeypatch.setattr(sys, "argv", ["run_e4x.py", "--emit-jobs", str(out), "--experiments", "x3_depth,x9_memcap"])
    assert run_e4x.main() == 0
    jobs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(jobs) == 720 and {j["exp_id"] for j in jobs} == {"x3_depth", "x9_memcap"}
    assert all({"experiment", "split", "workload", "arm", "seed", "shuffle", "est_core_s", "priority"} <= set(j) for j in jobs)
    monkeypatch.setattr(sys, "argv", ["run_e4x.py", "--list"])
    assert run_e4x.main() == 0
    assert "TOTAL" in capsys.readouterr().out


def test_crossfactor_combine_takes_gpu_pods_from_one_side_and_cpu_only_pods_from_the_other():
    gpu_side = pd.DataFrame({"name": ["a", "b", "c"], "cpu_milli": [8000, 4000, 2000], "memory_mib": [1, 2, 3],
                             "num_gpu": [8, 1, 0], "gpu_milli": [1000, 500, 0]})
    cpu_side = pd.DataFrame({"name": ["p", "q", "r"], "cpu_milli": [16000, 32000, 6000], "memory_mib": [4, 5, 6],
                             "num_gpu": [0, 0, 1], "gpu_milli": [0, 0, 1000], "gpu_spec": ["", "", "T4"]})
    out = xf.combine(gpu_side, cpu_side)
    assert list(out.columns) == xf.BASE_COLS
    assert out["name"].tolist() == ["openb-pod-0000", "openb-pod-0001", "openb-pod-0002", "openb-pod-0003"]
    assert out["num_gpu"].tolist() == [8, 1, 0, 0] and out["cpu_milli"].tolist() == [8000, 4000, 16000, 32000]
    d = xf.describe(out)
    assert d == {"n_pods": 4, "n_gpu_pods": 2, "n_cpu_only_pods": 2, "n_multi_gpu_pods": 1, "gpu_demand": 8.5,
                 "gpu_pod_cpu_cores": 12, "cpu_only_cpu_cores": 48}
    with pytest.raises(ValueError):
        xf.combine(gpu_side.drop(columns=["gpu_milli"]), cpu_side)
