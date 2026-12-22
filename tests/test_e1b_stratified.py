"""Synthetic-data unit tests for `src/multitrace/run_e1b_stratified.py` (E1bs).

No real trace data is read here. Run with:
    .venv/bin/python -m pytest tests/test_e1b_stratified.py -q
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "multitrace"))

import run_e1b_stratified as m  # noqa: E402

N_PERM, N_BOOT = 200, 200


# --------------------------------------------------------------------------------------------
# Synthetic cluster-hour table
# --------------------------------------------------------------------------------------------
def make_table(seed: int, mode: str, n_clusters: int = 6, n_days: int = 140) -> pd.DataFrame:
    """One row per (day, hour, cluster) in the final table format.

    A 5-level latent "idle level" L drives exposure up and delay down inside every cluster, so the
    pooled exposure-delay correlation is negative even when they are independent given L.
      mode="simpson"       exposure and delay independent within (cluster, L)
      mode="true_negative" delay also falls with the exposure's own noise within (cluster, L)
      mode="flat_poscontrol" like simpson, but the positive-control exposure has no effect
    TRAIN rows get exactly balanced levels per cluster so that the TRAIN quintile cut points fall
    strictly between the five idle values and stratification recovers L exactly.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for ci in range(n_clusters):
        days = np.repeat(np.arange(n_days), 24)
        hours = np.tile(np.arange(24), n_days)
        split = np.array([m.asi_day_split(int(d)) for d in days])
        n = len(days)
        lvl = rng.integers(0, 5, size=n)
        tr = np.flatnonzero(split == "train")
        assert len(tr) % 5 == 0, "generator needs TRAIN rows divisible by 5"
        lvl[tr] = rng.permutation(np.resize(np.arange(5), len(tr)))
        e_x = rng.normal(0.0, 0.05, n)
        x = np.clip(0.30 + 0.10 * lvl + 0.02 * ci + e_x, 0.0, 1.0)
        z = rng.uniform(0.0, 1.0, n)
        log_y = 4.0 - 0.6 * lvl + 0.3 * ci + rng.normal(0.0, 0.5, n)
        if mode != "flat_poscontrol":
            log_y = log_y + 0.8 * z
        if mode == "true_negative":
            log_y = log_y - 6.0 * e_x
        n_new = rng.poisson(30, n) + 5
        frames.append(pd.DataFrame({
            "day": days, "hour": hours, "cluster_id": f"c{ci}", "split": split,
            "block7": days // 7, "hour_of_day": hours,
            "n_servers_active": 100, "n_valid_sched_delay": n_new, m.ARR: n_new,
            m.X_MAIN: x, m.X_V1: np.clip(x - 0.05, 0, 1), m.X_OHP: x, m.X_APPROX: x,
            m.X_LAG: np.roll(x, 1), m.X_POS: z,
            m.Y_MAIN: np.exp(log_y), m.Y_NEG: np.exp(rng.normal(3.0, 0.5, n)),
            m.IDLE: 0.10 + 0.15 * lvl, m.LP: rng.uniform(0, 0.3, n), m.MISS: rng.uniform(0, 0.2, n),
            "_lvl": lvl,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def simpson():
    return m.run_analysis(make_table(11, "simpson"), seed=1, n_perm=N_PERM, n_boot=N_BOOT)


# --------------------------------------------------------------------------------------------
# (i) Simpson case -> B1
# --------------------------------------------------------------------------------------------
def test_simpson_unadjusted_negative_but_stratified_inside_placebo_band(simpson):
    res = simpson
    assert res["unadjusted"]["rho"] < -0.2
    assert res["unadjusted"]["p_raw"] < 1e-20
    prim = res["primary_stratified"]
    # Stratification recovers the latent level exactly, so only sampling noise is left. The seed
    # is fixed; a different seed lands outside the 95% band about 1 time in 20 by construction.
    assert abs(prim["rho"]) <= prim["placebo"]["null_p95_abs_rho"]
    assert abs(prim["rho"]) <= m.HALF_THRESHOLD
    assert res["mechanism_legs"]["both_in_expected_direction"]
    pos = res["positive_control_cluster_x_arrivals"]
    assert pos["rho"] > pos["placebo"]["null_p95_abs_rho"]
    assert res["decision"]["label"] == "B1"
    assert res["decision"]["checks"]["at_least_halved"]


def test_simpson_strata_recover_latent_level():
    tab = make_table(11, "simpson")
    samp, info = m.assign_strata(tab)
    assert (samp["idle_bin"].to_numpy() == samp["_lvl"].to_numpy()).all()
    assert info["clusters_using_pooled_cuts"] == []


# --------------------------------------------------------------------------------------------
# (ii) genuine within-stratum negative association -> B2
# --------------------------------------------------------------------------------------------
def test_true_within_stratum_negative_gives_b2():
    res = m.run_analysis(make_table(12, "true_negative"), seed=2, n_perm=N_PERM, n_boot=N_BOOT)
    prim = res["primary_stratified"]
    assert prim["rho"] < -0.2
    assert prim["rho"] < -prim["placebo"]["null_p95_abs_rho"]
    lo, hi = prim["block_bootstrap"]["ci95"]
    assert lo < hi < 0
    assert res["decision"]["label"] == "B2"


# --------------------------------------------------------------------------------------------
# (iii) positive control flattened -> B3 (takes precedence over B1)
# --------------------------------------------------------------------------------------------
def test_flat_positive_control_gives_b3():
    res = m.run_analysis(make_table(13, "flat_poscontrol"), seed=3, n_perm=N_PERM, n_boot=N_BOOT)
    pos = res["positive_control_cluster_x_arrivals"]
    assert pos["rho"] <= pos["placebo"]["null_p95_abs_rho"]
    assert res["decision"]["label"] == "B3"


def test_decide_branches_are_pure_and_ordered():
    base = dict(placebo_p95=0.02, boot_ci=(-0.03, 0.03), pos_ctrl_rho=0.10, pos_ctrl_placebo_p95=0.02,
                leg1_rho=0.2, leg2_rho=-0.2)
    assert m.decide(rho_strat=-0.01, **base)["label"] == "B1"
    assert m.decide(rho_strat=-0.06, **{**base, "boot_ci": (-0.09, -0.03)})["label"] == "B2"
    # still negative but the block-bootstrap interval covers zero -> undetermined
    assert m.decide(rho_strat=-0.06, **{**base, "boot_ci": (-0.12, 0.01)})["label"] == "B4"
    # inside the band but a mechanism leg points the wrong way -> undetermined, not B1
    assert m.decide(rho_strat=-0.01, **{**base, "leg2_rho": 0.05})["label"] == "B4"
    # inside a wide placebo band but not halved -> undetermined
    assert m.decide(rho_strat=-0.05, **{**base, "placebo_p95": 0.06})["label"] == "B4"
    # sign flips to clearly positive -> undetermined
    assert m.decide(rho_strat=0.08, **{**base, "boot_ci": (0.04, 0.12)})["label"] == "B4"
    # positive control gone -> B3 regardless of everything else
    assert m.decide(rho_strat=-0.01, **{**base, "pos_ctrl_rho": 0.01})["label"] == "B3"
    assert m.decide(rho_strat=float("nan"), **base)["label"] == "B4"


# --------------------------------------------------------------------------------------------
# (iv) Fisher-z pooling degenerates to plain Spearman for a single stratum
# --------------------------------------------------------------------------------------------
def test_single_stratum_equals_scipy_spearman():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = 0.3 * x + rng.normal(size=300)
    y[:40] = np.round(y[:40], 0)  # ties
    df = pd.DataFrame({"x": x, "y": y, "s": "only"})
    got = m.stratified_spearman(df, "x", "y", "s")
    assert got["n_strata_used"] == 1 and got["n_rows_used"] == 300
    assert got["rho"] == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)


def test_pooling_weights_are_n_minus_3_and_degenerate_strata_are_skipped():
    rng = np.random.default_rng(1)
    a = pd.DataFrame({"x": rng.normal(size=50), "s": "a"})
    a["y"] = a["x"] + rng.normal(size=50)
    b = pd.DataFrame({"x": rng.normal(size=20), "s": "b"})
    b["y"] = -b["x"] + rng.normal(size=20)
    c = pd.DataFrame({"x": np.zeros(30), "y": rng.normal(size=30), "s": "c"})  # constant exposure
    got = m.stratified_spearman(pd.concat([a, b, c], ignore_index=True), "x", "y", "s")
    ra, rb = stats.spearmanr(a["x"], a["y"])[0], stats.spearmanr(b["x"], b["y"])[0]
    expect = np.tanh((47 * np.arctanh(ra) + 17 * np.arctanh(rb)) / 64)
    assert got["rho"] == pytest.approx(expect, abs=1e-12)
    assert got["n_strata_used"] == 2 and got["n_strata_degenerate"] == 1


# --------------------------------------------------------------------------------------------
# (v) sparse-cell merging
# --------------------------------------------------------------------------------------------
def test_merge_adjacent_rule_is_deterministic():
    assert m._merge_adjacent([3, 4, 20, 2, 30], 10) == [[0, 1, 2, 3], [4]]
    assert m._merge_adjacent([12, 15, 11], 10) == [[0], [1], [2]]
    assert m._merge_adjacent([1, 1, 1], 10) == [[0, 1, 2]]
    assert m._merge_adjacent([20, 0, 5, 20], 10) == [[0, 1, 2], [3]]


def test_sparse_cells_are_merged_to_at_least_min_n_and_tiny_clusters_dropped():
    rng = np.random.default_rng(5)
    rows = []
    for idle_bin, n in enumerate([3, 4, 20, 2, 30]):
        rows += [{"cluster_id": "A", "idle_bin": idle_bin, "arr_bin": int(rng.integers(0, 3))} for _ in range(n)]
    rows += [{"cluster_id": "B", "idle_bin": 2, "arr_bin": 1} for _ in range(6)]       # < 10 in total
    rows += [{"cluster_id": "C", "idle_bin": int(rng.integers(0, 5)), "arr_bin": int(rng.integers(0, 3))} for _ in range(400)]
    df = pd.DataFrame(rows)
    lab = m.merge_sparse_strata(df, "cluster_id", ("idle_bin", "arr_bin"), (5, 3), min_n=10)
    counts = lab.value_counts()
    assert counts.min() >= 10
    assert lab[df["cluster_id"] == "B"].isna().all()
    assert lab[df["cluster_id"] != "B"].notna().all()
    # no stratum ever spans two clusters
    assert all(df.loc[lab == s, "cluster_id"].nunique() == 1 for s in counts.index)
    # same input -> same labels
    assert lab.equals(m.merge_sparse_strata(df, "cluster_id", ("idle_bin", "arr_bin"), (5, 3), min_n=10))


def test_analysis_strata_all_have_min_rows(simpson):
    assert simpson["strata_info"]["min_stratum_rows"] >= m.MIN_STRATUM_N
    assert simpson["strata_info"]["n_rows_without_stratum"] == 0


# --------------------------------------------------------------------------------------------
# (vi) reproducibility under a fixed seed
# --------------------------------------------------------------------------------------------
def test_placebo_and_bootstrap_are_reproducible():
    samp, _ = m.assign_strata(make_table(21, "simpson", n_clusters=3))
    p1 = m.within_stratum_placebo(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_perm=100, seed=7)
    p2 = m.within_stratum_placebo(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_perm=100, seed=7)
    p3 = m.within_stratum_placebo(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_perm=100, seed=8)
    assert p1 == p2
    assert p1["null_p95_abs_rho"] != p3["null_p95_abs_rho"]
    assert p1["observed_rho"] == pytest.approx(m.stratified_spearman(samp, m.X_MAIN, m.Y_MAIN, "stratum")["rho"], abs=1e-12)
    b1 = m.block_bootstrap_ci(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_boot=100, seed=7)
    b2 = m.block_bootstrap_ci(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_boot=100, seed=7)
    b3 = m.block_bootstrap_ci(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_boot=100, seed=8)
    assert b1 == b2 and b1["ci95"] != b3["ci95"]
    assert b1["n_blocks"] == samp["block7"].nunique() and b1["ci95"][0] < b1["ci95"][1]


def test_permutation_null_is_centred_when_strata_are_exhaustive():
    samp, _ = m.assign_strata(make_table(22, "simpson", n_clusters=3))
    p = m.within_stratum_placebo(samp, m.X_MAIN, m.Y_MAIN, "stratum", n_perm=300, seed=3)
    assert abs(p["null_mean_rho"]) < 0.01


# --------------------------------------------------------------------------------------------
# (vii) cut points use TRAIN rows only
# --------------------------------------------------------------------------------------------
def _cuts_as_lists(info):
    return {k: {c: v.tolist() for c, v in d["by_cluster"].items()} for k, d in info["cutpoints"].items()}


def test_cutpoints_depend_only_on_train_rows():
    tab = make_table(31, "simpson", n_clusters=3)
    _, base = m.assign_strata(tab)
    changed_test = tab.copy()
    is_test = changed_test["split"] == "test"
    changed_test.loc[is_test, m.IDLE] = changed_test.loc[is_test, m.IDLE] * 3.0 + 1.0
    changed_test.loc[is_test, m.ARR] = changed_test.loc[is_test, m.ARR] + 1000
    changed_test.loc[is_test, m.LP] = 0.99
    _, after_test = m.assign_strata(changed_test)
    assert _cuts_as_lists(base) == _cuts_as_lists(after_test)

    changed_train = tab.copy()
    is_train = changed_train["split"] == "train"
    changed_train.loc[is_train, m.IDLE] = changed_train.loc[is_train, m.IDLE] * 3.0 + 1.0
    _, after_train = m.assign_strata(changed_train)
    assert _cuts_as_lists(base)["idle_bin"] != _cuts_as_lists(after_train)["idle_bin"]


def test_small_cluster_falls_back_to_pooled_cutpoints():
    rng = np.random.default_rng(4)
    train = pd.DataFrame({"cluster_id": ["big"] * 200 + ["tiny"] * 5, "v": rng.uniform(size=205)})
    cuts = m.compute_cutpoints(train, "v", 5)
    assert "big" in cuts["by_cluster"] and "tiny" not in cuts["by_cluster"]
    df = pd.DataFrame({"cluster_id": ["tiny", "tiny"], "v": [0.0, 1.0]})
    assert m.apply_cutpoints(df, "v", cuts).tolist() == [0, 4]


# --------------------------------------------------------------------------------------------
# Supporting checks: split copy, partial rank, gate, DuckDB table build on tiny synthetic parquet
# --------------------------------------------------------------------------------------------
def test_day_split_copy_matches_original_source():
    src = (REPO / "src" / "multitrace" / "run_asi_xmaas.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in {"ASI_BUFFER_DAYS", "ASI_REPL_DAYS"})
            or (isinstance(n, ast.FunctionDef) and n.name == "asi_day_split")]
    assert len(keep) == 3
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "orig", "exec"), ns)  # noqa: S102
    assert all(ns["asi_day_split"](d) == m.asi_day_split(d) for d in range(185))
    assert sum(m.asi_day_split(d) == "test" for d in range(185)) == 82


def test_partial_rank_removes_group_confounding():
    rng = np.random.default_rng(9)
    g = rng.integers(0, 8, size=4000)
    x = g + rng.normal(size=4000)
    y = -g + rng.normal(size=4000)
    df = pd.DataFrame({"x": x, "y": y, "g": g})
    assert stats.spearmanr(x, y)[0] < -0.5
    got = m.partial_rank_spearman(df, "x", "y", ["g"])
    assert abs(got["rho"]) < 0.06 and got["n"] == 4000 and got["k_params"] == 8


def test_reproduction_gate_pass_and_fail():
    tab = make_table(41, "simpson", n_clusters=2)
    s = m.analysis_sample(tab, "test")
    rho = float(stats.spearmanr(s[m.X_MAIN], s[m.Y_MAIN])[0])
    assert m.check_reproduction_gate(tab, expected_n=len(s), expected_rho=rho)["pass"]
    assert not m.check_reproduction_gate(tab, expected_n=len(s) + 1, expected_rho=rho)["pass"]
    assert not m.check_reproduction_gate(tab, expected_n=len(s), expected_rho=rho + 0.001)["pass"]
    assert not m.check_reproduction_gate(tab)["pass"]  # the real gate must not pass on synthetic data


def _write_inputs(root: Path) -> tuple[Path, Path, Path, Path]:
    raw, v2d, v1d, dld = root / "server_hourly", root / "server_hour_v2", root / "server_hour", root / "delay_cluster_hour"
    srv = pd.DataFrame({"server_id": ["s1", "s2", "s3"], "cluster_id": ["c1"] * 3, "asw_id": ["a"] * 3,
                        "gpu_spec_public": ["X"] * 3, "gpu_count": [8, 8, 8], "cpu_capacity_cores": [96.0, 96.0, 96.0]})
    for day, hour in [(6, 23), (7, 0), (7, 1)]:
        p = raw / f"day={day}" / f"hour={hour:02d}"
        p.mkdir(parents=True)
        srv.to_parquet(p / "part-000.parquet", index=False)

    def v2row(sid, day, hour, act, std, v0, cen):
        return {"server_id": sid, "day": day, "hour": hour, "used_gpu_active": act, "standby_gpu": std,
                "cpu_v0": v0, "cpu_v3p_lo": cen, "cpu_v3p_central": cen, "cpu_v3p_hi": v0}

    def v1row(sid, day, hour, **kw):
        base = {f"{p}_{c}": 0.0 for p in ("HP", "LP", "Other")
                for c in ("gpu_req", "cpu_req_gpu_pods", "cpu_req_cpuonly", "used_gpu_hours", "standby_gpu_hours")}
        base.update(kw)
        return {"server_id": sid, "day": day, "hour": hour, **base}

    s1_v1 = dict(HP_used_gpu_hours=1.0, LP_used_gpu_hours=1.0, HP_standby_gpu_hours=1.0, HP_cpu_req_gpu_pods=20.0,
                 LP_cpu_req_gpu_pods=10.0, HP_cpu_req_cpuonly=30.0, LP_cpu_req_cpuonly=20.0)
    v2d.mkdir()
    v1d.mkdir()
    dld.mkdir()
    # day 6 hour 23: only s1 has pods; it is CPU-short with 4 idle GPUs -> x = 4/4
    pd.DataFrame([v2row("s1", 6, 23, 4.0, 0.0, 90.0, 70.0)]).to_parquet(v2d / "day=006.parquet", index=False)
    pd.DataFrame([v1row("s1", 6, 23, HP_used_gpu_hours=4.0, HP_cpu_req_gpu_pods=90.0)]).to_parquet(v1d / "day=006.parquet", index=False)
    # day 7 hour 0: s1 CPU-short with 5 idle GPUs, s2 GPU-short, s3 pod-less; hour 1: s1 is fine
    pd.DataFrame([
        v2row("s1", 7, 0, 2.0, 1.0, 80.0, 60.0),
        v2row("s2", 7, 0, 6.0, 0.0, 10.0, 10.0),
        v2row("s1", 7, 1, 0.0, 0.0, 10.0, 10.0),
    ]).to_parquet(v2d / "day=007.parquet", index=False)
    pd.DataFrame([
        v1row("s1", 7, 0, **s1_v1),
        v1row("s2", 7, 0, HP_used_gpu_hours=6.0, HP_cpu_req_gpu_pods=10.0),
        v1row("s1", 7, 1, HP_cpu_req_gpu_pods=10.0),
    ]).to_parquet(v1d / "day=007.parquet", index=False)
    pd.DataFrame([
        {"day": 7, "hour": 0, "cluster_id": "c1", "n_new_gpu_pods": 10, "n_valid_sched_delay": 8, "n_sched_gt_60s": 1,
         "n_sched_gt_300s": 0, "sched_delay_p50_s": 5.0, "sched_delay_p95_s": 100.0, "ready_delay_p95_s": 50.0},
        {"day": 7, "hour": 1, "cluster_id": "c1", "n_new_gpu_pods": 6, "n_valid_sched_delay": 6, "n_sched_gt_60s": 0,
         "n_sched_gt_300s": 0, "sched_delay_p50_s": 2.0, "sched_delay_p95_s": 20.0, "ready_delay_p95_s": 30.0},
    ]).to_parquet(dld / "day=007.parquet", index=False)
    return raw, v2d, v1d, dld


def test_build_cluster_hour_table_on_tiny_synthetic_parquet(tmp_path):
    raw, v2d, v1d, dld = _write_inputs(tmp_path)
    out = tmp_path / "e1b_cluster_hour.parquet"
    table, inv = m.build_cluster_hour_table(raw, v2d, v1d, dld, out_path=out, enforce_gate=False)
    assert out.exists() and len(pd.read_parquet(out)) == 3
    assert inv["reproduction_gate"]["pass"] is False
    r = table.set_index(["day", "hour"]).loc[(7, 0)]
    assert r["n_servers_all"] == 3 and r["n_servers_active"] == 2          # pod-less s3 outside the active universe
    assert r["idle_gpu_active"] == pytest.approx(7.0)
    assert r[m.X_MAIN] == pytest.approx(5 / 7)                             # s1: floor(5)>=4 and 96-60<48
    assert r["x_v0"] == pytest.approx(5 / 7)
    assert r[m.X_V1] == pytest.approx(0.0)                                 # GPU-pod CPU only: 96-30>=48
    assert r[m.X_OHP] == pytest.approx(5 / 7)                              # HP CPU only: 96-50<48
    assert r[m.X_APPROX] == pytest.approx(5 / 15)                          # all hosts incl. pod-less s3
    assert r[m.X_POS] == pytest.approx(0.5)                                # s2 has floor(2)<4 idle GPUs
    assert r[m.IDLE] == pytest.approx(15 / 24)
    assert r[m.LP] == pytest.approx(1 / 24)
    assert r[m.MISS] == pytest.approx(0.2)
    assert r["split"] == "test" and r["block7"] == 1
    assert r[m.X_LAG] == pytest.approx(1.0)                                # exposure at day 6, hour 23
    r1 = table.set_index(["day", "hour"]).loc[(7, 1)]
    assert r1[m.X_MAIN] == pytest.approx(0.0) and r1[m.X_LAG] == pytest.approx(5 / 7)
    r0 = table.set_index(["day", "hour"]).loc[(6, 23)]
    assert np.isnan(r0[m.Y_MAIN]) and np.isnan(r0[m.X_LAG]) and r0["split"] == "train"


def test_build_enforces_gate_by_default(tmp_path):
    raw, v2d, v1d, dld = _write_inputs(tmp_path)
    with pytest.raises(RuntimeError, match="reproduction gate FAILED"):
        m.build_cluster_hour_table(raw, v2d, v1d, dld, out_path=None)


def test_main_refuses_macos(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(m.platform, "system", lambda: "Darwin")
    rc = m.main(["--derived-root", str(tmp_path), "--raw-root", str(tmp_path), "--results-root", str(tmp_path)])
    assert rc == 2 and "CV-GEN-01" in capsys.readouterr().err
