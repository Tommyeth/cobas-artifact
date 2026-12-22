"""Unit tests for the E4b replication wrapper and analysis (synthetic data only; no simulator run)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "multitrace" / "fgd"))
sys.path.insert(0, str(REPO / "src" / "multitrace" / "report"))

import analyze_e4b as an  # noqa: E402
import run_e4b_replication as rb  # noqa: E402

FROZEN_CSV = REPO / "results_summary" / "fgd23_e4_workload_arm_summary.csv"


def test_job_list_is_the_preregistered_grid():
    jobs = rb.build_jobs()
    assert len(jobs) == 180 == len(set(jobs))
    assert {w for w, _, _ in jobs} == set(rb.WORKLOADS_B)
    assert {a for _, a, _ in jobs} == set(rb.ARMS_B)
    assert {s for _, _, s in jobs} == set(range(52, 62))
    # the two arms of the primary contrast come first, CoBAS-R last
    assert all(a != "R09-CoBAS-R" for _, a, _ in jobs[:120])
    assert all(a == "R09-CoBAS-R" for _, a, _ in jobs[120:])


def test_replication_workloads_are_disjoint_from_everything_already_run():
    frozen = pd.read_csv(FROZEN_CSV)
    already = set(frozen["workload"].unique())
    assert len(already) == 17
    assert not (set(rb.WORKLOADS_B) & already)


def test_gate_verdict():
    frozen = {"m1_alloc_pct": 94.0, "alloc_x130_pct": 94.2, "allo_bins": {"0": 0.0}}
    assert rb.gate_verdict({"m1_alloc_pct": 94.0, "alloc_x130_pct": 94.2, "allo_bins": {"0": 0.0}}, frozen)["bit_exact_curve"]
    assert rb.gate_verdict({"m1_alloc_pct": 94.04, "alloc_x130_pct": 94.2}, frozen)["pass"]
    assert not rb.gate_verdict({"m1_alloc_pct": 94.2, "alloc_x130_pct": 94.2}, frozen)["pass"]
    assert not rb.gate_verdict({"m1_alloc_pct": 94.0, "alloc_x130_pct": 94.2}, None)["pass"]


def _synthetic_runs(effect_k16: dict[str, float], effect_r: float = 0.2, drop: tuple | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for w in rb.WORKLOADS_B:
        for s in rb.SEEDS_B:
            base = 94.0 + rng.normal(0, 0.1)
            vals = {an.FGD: base, an.K16: base + effect_k16[w], an.R: base + effect_k16[w] + effect_r}
            for arm, v in vals.items():
                if drop == (w, arm, s):
                    continue
                rows.append({"workload": w, "family": an.workload_family(w), "arm": arm, "seed": s, "m1_alloc_pct": v,
                             "alloc_x130_pct": v, "frag_x130_pct": 5.0, "wall_s": 1.0, "moves_committed": 0,
                             "rollback_events": 0, "prior_max_idx_violations": 0, "fatal_invariants": 0})
    return pd.DataFrame(rows)


def test_per_workload_diffs_are_seed_paired_means():
    eff = {w: 0.1 * (i + 1) for i, w in enumerate(rb.WORKLOADS_B)}
    d = an.per_workload_diffs(_synthetic_runs(eff), an.K16, an.FGD)
    for w in rb.WORKLOADS_B:
        assert d[w] == pytest.approx(eff[w], abs=1e-9)


def test_completeness_detects_a_missing_run():
    eff = {w: 0.1 for w in rb.WORKLOADS_B}
    assert an.completeness(_synthetic_runs(eff))["n_done"] == 180
    c = an.completeness(_synthetic_runs(eff, drop=("cpu300", an.R, 55)))
    assert c["n_done"] == 179 and c["missing"] == [("cpu300", an.R, 55)]


def test_frozen_contrast_reproduces_the_committed_number():
    old = an.frozen_diffs(FROZEN_CSV, an.K16, an.FGD)
    assert len(old) == 12
    assert float(old.mean()) == pytest.approx(0.18726, abs=1e-4)  # results_summary/fgd23_e4_paired_contrasts.csv, E4-P
    assert an.exact_wilcoxon_hl(old.to_numpy())["p_exact_twosided"] == pytest.approx(0.23339844, abs=1e-6)


def test_analysis_pools_18_workloads_and_applies_the_rules():
    eff = {"cpu037": 0.0, "cpu072": 0.05, "cpu235": 0.8, "cpu300": 1.0, "gpushare20": 0.2, "gpuspec05": 0.4}
    res = an.analyse(_synthetic_runs(eff), FROZEN_CSV)
    p = res["contrasts"]["E4B-P"]
    assert p["new6"]["n"] == 6 and p["frozen12"]["n"] == 12 and p["pooled18"]["n"] == 18
    assert p["predicted_positive_hits"] == 4 and p["predicted_positive_n"] == 4
    assert p["R1_direction_replicated"] is True
    assert p["pooled18_p_holm"] >= p["pooled18"]["p_exact_twosided"] - 1e-12
    assert p["R2_pooled_significant"] == (p["pooled18_p_holm"] < 0.05)
    assert set(p["by_family_new"]) == {"cpu", "gpushare", "gpuspec"}
    k3 = res["contrasts"]["E4B-K3"]
    assert k3["new6"]["mean"] == pytest.approx(0.2, abs=1e-6) and "verdict" not in k3


def test_negative_replication_is_reported_as_such():
    eff = {w: -0.5 for w in rb.WORKLOADS_B}
    p = an.analyse(_synthetic_runs(eff), FROZEN_CSV)["contrasts"]["E4B-P"]
    assert p["R1_direction_replicated"] is False and p["predicted_positive_hits"] == 0
    assert "supported" not in p["verdict"]


def test_holm():
    assert an.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert an.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert an.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])
