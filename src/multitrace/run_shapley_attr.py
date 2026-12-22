"""E11: Shapley-style multi-constraint attribution of stranded idle GPUs.

Pre-registration: PREREG_SHAPLEY.md (must be committed before any real-data run).
Post-freeze descriptive supplement; it does not touch the frozen runners.

Entry points
    --from-master-summary [PATH]   pure arithmetic on already-stored numbers (no trace data)
    --task pai20                   PAI20 TEST snapshots, players {G, C, M}, GPU-weighted   (host-a)
    --task asi-drive               ASI26 test + replication days, players {G, C, P} (+T, +A) (Colab)
    --task asi-local-pilot         local days 109-115 (replication split) -- pilot only

Layout expected under the roots (same as the existing runners):
    {raw_root}/asi26/raw/server_hourly/day=*/hour=*/part-000.parquet
    {derived_root}/asi26/derived/server_hour/day=*.parquet
    {derived_root}/pai20/pai_{machine_spec,instance_table,task_table}.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shapley_attr import (  # noqa: E402
    Probe,
    check_efficiency,
    check_monotone,
    coalition_values,
    shapley,
    summarize,
    trapped,
)

EXPERIMENT = "E11"
NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")  # same namespace as the other runners
EFFICIENCY_TOL = 1e-9
BOOT_B = 2000
BOOT_SEED = 20261127

# ASI probes: identical to the E10 specification curve (run_colab_fgd_and_defense.py:634-639)
ASI_PROBES: list[tuple[str, float, float]] = [
    ("1G_8C", 1.0, 8.0), ("1G_12C", 1.0, 12.0),
    ("2G_24C", 2.0, 24.0), ("4G_32C", 4.0, 32.0),
    ("4G_48C", 4.0, 48.0), ("4G_64C", 4.0, 64.0),
    ("8G_96C", 8.0, 96.0), ("8G_128C", 8.0, 128.0),
]
ASI_PRIMARY_PROBES = ("4G_48C", "8G_96C")
ASI_PLAYERS = ("G", "C", "P")
CPU_BASES = ("V0", "V1")
GPU_BASES = ("used_std", "req")
K_CAPS: dict[str, float | None] = {"k1": 1.0, "kinf": None}
OTHER_MODES = ("other_evictable", "other_as_hp")  # which side the 'Other' priority class falls on when P is relaxed
PRIMARY_OTHER = "other_evictable"
PRIMARY_ASI_BASE = ("V0", "used_std", "kinf", PRIMARY_OTHER)
PRIOS = ("HP", "LP", "Other")
PRIO_COLS = ("used_gpu_hours", "standby_gpu_hours", "gpu_req", "cpu_req_gpu_pods", "cpu_req_cpuonly")

# PAI20 probes: identical to run_pai_spot_lingjun_helios.py:174-180
PAI_PROBES: list[tuple[str, float, float, float]] = [
    ("1G_6C", 1.0, 6.0, 32.0),
    ("1G_12C", 1.0, 12.0, 32.0),
    ("2G_24C", 2.0, 24.0, 64.0),
    ("4G_48C", 4.0, 48.0, 128.0),
    ("8G_96C", 8.0, 96.0, 256.0),
]
PAI_PRIMARY_PROBE = "8G_96C"
PAI_PLAYERS = ("G", "C", "M")

# ASI day split: copied verbatim from run_asi_xmaas.py:56-66 (kept local so this file has no heavy imports;
# _assert_split_matches_upstream() cross-checks it whenever run_asi_xmaas is importable).
ASI_BUFFER_DAYS = {108, 116, 149, 157}
ASI_REPL_DAYS = set(range(109, 116)) | set(range(150, 157))


def asi_day_split(day: int) -> str:
    if day in ASI_BUFFER_DAYS:
        return "buffer"
    if day in ASI_REPL_DAYS:
        return "replication"
    blk = day // 7
    return "train" if (blk % 2 == 0) else "test"


def _assert_split_matches_upstream() -> str:
    try:
        from run_asi_xmaas import asi_day_split as upstream  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on host environment
        return f"not_checked ({type(exc).__name__})"
    bad = [d for d in range(185) if upstream(d) != asi_day_split(d)]
    if bad:
        raise SystemExit(f"GATE FAIL: asi_day_split differs from run_asi_xmaas on days {bad[:10]}")
    return "identical_on_0..184"


# --------------------------------------------------------------------------- small utilities
def apply_determinism() -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


def refuse_on_darwin(allow: bool) -> None:
    if platform.system() == "Darwin" and not allow:
        print("ERROR: real-data computation on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        raise SystemExit(2)


def rclone_copy(src: str, dst: str, transfers: int = 8) -> None:
    subprocess.run(
        ["rclone", "copy", src, dst, "--transfers", str(transfers), "--checkers", "16",
         "--drive-chunk-size", "128M", "--retries", "8", "--low-level-retries", "15"],
        check=True,
    )


def save_experiment_output(
    results_root: Path,
    dataset: str,
    split: str,
    arm: str,
    payload: dict[str, Any],
    metrics: list[dict[str, Any]],
    extra_files: dict[str, Any] | None = None,
) -> Path:
    """Same on-disk contract as run_pai_spot_lingjun_helios.save_experiment_output."""
    key_obj = {"dataset": dataset, "experiment": EXPERIMENT, "split": split, "arm": arm}
    run_id = str(uuid.uuid5(NAMESPACE_COBAS, json.dumps(key_obj, sort_keys=True)))
    out_dir = results_root / dataset / EXPERIMENT / split / arm / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, obj in (extra_files or {}).items():
        (out_dir / name).write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    man = {
        "schema_version": 1,
        "run_id": run_id,
        "dataset": dataset,
        "experiment": EXPERIMENT,
        "split": split,
        "arm": arm,
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exit_code": 0,
        "metrics": metrics,
    }
    man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(man_bytes)
    (out_dir / "DONE").write_text(
        json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(), "end_utc": man["end_utc"]}) + "\n"
    )
    return out_dir


# --------------------------------------------------------------------------- pre-registered judgement
def _rank_players(values: np.ndarray, players: Sequence[str]) -> dict[str, Any]:
    """Top / second player by Shapley value of one pooled coalition table."""
    phi = shapley(values)
    t = float(trapped(values))
    order = np.argsort(-phi, kind="stable")
    top = int(order[0])
    second = int(order[1]) if len(order) > 1 else top
    den = t if abs(t) > 0 else float("nan")
    return {
        "trapped": t,
        "top": players[top] if t > 0 else None,
        "second": players[second] if t > 0 else None,
        "share_gap_top_minus_second": float((phi[top] - phi[second]) / den) if t > 0 else None,
    }


def block_bootstrap_gap(
    per_unit: np.ndarray,
    block_ids: Sequence[int],
    i_top: int,
    i_second: int,
    n_boot: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Percentile CI of (share_top - share_second) under a block bootstrap.

    per_unit: (n_units, 2**d) coalition tables per day / snapshot; blocks are resampled
    with replacement and their tables summed (the game is additive over time)."""
    blocks = np.asarray(block_ids)
    uniq = np.unique(blocks)
    block_sums = np.stack([per_unit[blocks == b].sum(axis=0) for b in uniq], axis=0)  # (n_blocks, 2**d)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    pooled = block_sums[draws].sum(axis=1)  # (n_boot, 2**d)
    phi = shapley(pooled.T)  # (d, n_boot)
    t = pooled[:, -1] - pooled[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(t > 0, (phi[i_top] - phi[i_second]) / t, np.nan)
    gap = gap[np.isfinite(gap)]
    if gap.size == 0:
        return {"n_blocks": int(len(uniq)), "n_boot": 0, "ci95_lo": None, "ci95_hi": None, "excludes_zero": False}
    lo, hi = np.percentile(gap, [2.5, 97.5])
    return {
        "n_blocks": int(len(uniq)),
        "n_boot": int(gap.size),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def judge_object(
    players: Sequence[str],
    family_test: dict[str, np.ndarray],
    primary_label: str,
    block_ids: Sequence[int],
    primary_replication: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply the PREREG_SHAPLEY.md decision rules to one (dataset, probe) object.

    family_test: label -> (n_units, 2**d) per-day (or per-snapshot) coalition tables on TEST units
                 for every spec in the pre-registered family (accounting bases x k).
    """
    d = len(players)
    pooled = {lab: arr.sum(axis=0) for lab, arr in family_test.items()}
    prim_units = family_test[primary_label]
    prim = pooled[primary_label]

    eff = max(check_efficiency(shapley(v), v) for v in pooled.values())
    mono = sum(check_monotone(v) for v in pooled.values()) + sum(check_monotone(arr.T) for arr in family_test.values())
    gate_ok = bool(eff <= EFFICIENCY_TOL and mono == 0)

    rank = _rank_players(prim, players)
    out: dict[str, Any] = {
        "primary_label": primary_label,
        "n_test_units": int(prim_units.shape[0]),
        "gate": {"efficiency_residual_rel_max": eff, "monotone_violations": int(mono), "pass": gate_ok},
        "primary_summary": summarize(prim, players),
        "top_by_spec": {lab: _rank_players(v, players)["top"] for lab, v in pooled.items()},
    }
    if not gate_ok:
        out["verdict"] = "NO_CONCLUSION_GATE_FAILED"
        return out
    if prim_units.shape[0] == 0:
        out["verdict"] = "NO_TEST_UNITS"
        return out
    if rank["top"] is None:
        out["verdict"] = "NO_TRAPPED_GPUS"
        return out

    i_top = list(players).index(rank["top"])
    i_second = list(players).index(rank["second"])

    # criterion 1: same top player across the whole family
    c1 = all(t == rank["top"] for t in out["top_by_spec"].values())
    # criterion 2: same top player on >= 90% of TEST units with trapped > 0
    unit_tops = []
    for row in prim_units:
        r = _rank_players(row, players)
        if r["top"] is not None:
            unit_tops.append(r["top"])
    frac_same = float(np.mean([t == rank["top"] for t in unit_tops])) if unit_tops else 0.0
    c2 = frac_same >= 0.90
    # criterion 3: block-bootstrap CI of (top - second) share excludes 0
    boot = block_bootstrap_gap(prim_units, block_ids, i_top, i_second)
    c3 = bool(boot["excludes_zero"])
    stable = bool(c1 and c2 and c3)

    repl_top = None
    if primary_replication is not None and primary_replication.size:
        repl_top = _rank_players(primary_replication.sum(axis=0), players)["top"]

    s = out["primary_summary"]
    widths = {p: s["band_hi_share"][p] - s["band_lo_share"][p] for p in players}
    mids = {p: 0.5 * (s["band_hi_share"][p] + s["band_lo_share"][p]) for p in players}
    rank_shap = sorted(players, key=lambda p: -s["shapley_share"][p])
    rank_mid = sorted(players, key=lambda p: -mids[p])
    neg_a = all(w <= 0.05 for w in widths.values())
    neg_b = bool(d >= 3 and all(abs(s["shapley_share"][p] - mids[p]) < 0.02 for p in players) and rank_shap == rank_mid)
    neg_c = bool((not c1) or (repl_top is not None and repl_top != rank["top"]))

    out.update({
        "top": rank["top"],
        "second": rank["second"],
        "share_gap_top_minus_second": rank["share_gap_top_minus_second"],
        "criterion1_same_top_across_family": bool(c1),
        "criterion2_frac_units_same_top": frac_same,
        "criterion2_pass": bool(c2),
        "criterion3_block_bootstrap": boot,
        "criterion3_pass": c3,
        "stable": stable,
        "replication_top": repl_top,
        "robust": bool(stable and repl_top is not None and repl_top == rank["top"]),
        "band_width_share": widths,
        "band_midpoint_share": mids,
        "negative_A_order_irrelevant": bool(neg_a),
        "negative_B_shapley_equals_midpoint": neg_b,
        "negative_C_no_stable_dominant": neg_c,
    })
    flags = [k for k, v in (("NEG_A", neg_a), ("NEG_B", neg_b), ("NEG_C", neg_c)) if v]
    out["verdict"] = ("STABLE" if stable else "NOT_STABLE") + ("+ROBUST" if out["robust"] else "") + ("|" + "|".join(flags) if flags else "")
    return out


# --------------------------------------------------------------------------- (a) arithmetic on stored numbers
def from_master_summary(path: Path) -> dict[str, Any]:
    """Two-constraint order band implied by numbers that are already in master_summary.json.

    PAI20 (host-share basis, single-copy host game: a host is worth 1 iff the probe fits):
        CPU relaxed first  -> cpu_only_short        (paper-text definition; band minimum)
        CPU relaxed last   -> cpu_short_nonexcl     (official-script lumping; band maximum)
        two-player Shapley -> midpoint of the two
    The closure residual (mid_C + mid_G) - (1 - feasible) is non-zero only because the stored
    labels also condition on memory.
    ASI26: only the CPU band is recoverable from stored columns (no gpu_only column)."""
    ms = json.loads(Path(path).read_text(encoding="utf-8"))
    pai_rows = []
    for r in ms["pai20"]["e1_test_summary_by_probe"]:
        c_lo, c_hi = float(r["cpu_only_short"]), float(r["cpu_short_nonexcl"])
        g_lo, g_hi = float(r["gpu_only_short"]), float(r["gpu_short_nonexcl"])
        c_mid, g_mid = 0.5 * (c_lo + c_hi), 0.5 * (g_lo + g_hi)
        infeasible = 1.0 - float(r["feasible_share"])
        pai_rows.append({
            "probe": r["probe"],
            "basis": "share of GPU hosts (TEST snapshots), stored labels",
            "feasible_pct": round(100 * float(r["feasible_share"]), 4),
            "both_short_pct": round(100 * float(r["both_cpu_gpu_short"]), 4),
            "cpu_band_pct": [round(100 * c_lo, 4), round(100 * c_hi, 4)],
            "gpu_band_pct": [round(100 * g_lo, 4), round(100 * g_hi, 4)],
            "cpu_two_player_shapley_pct": round(100 * c_mid, 4),
            "gpu_two_player_shapley_pct": round(100 * g_mid, 4),
            "sum_shapley_pct": round(100 * (c_mid + g_mid), 4),
            "infeasible_pct": round(100 * infeasible, 4),
            "closure_residual_pp": round(100 * (c_mid + g_mid - infeasible), 4),
        })
    asi_rows = []
    for r in ms["asi26"]["e1_4440h"]:
        lo = float(r["v0_cpu_only_idle_gpu_pct"])
        both = float(r["v0_both_cpu_gpu_short_pct"])
        asi_rows.append({
            "probe": r["probe_id"],
            "basis": "pct of idle GPU-hours, V0, TEST days, label weights = all idle GPUs of the host",
            "cpu_only_pct": round(lo, 4),
            "both_pct": round(both, 4),
            "cpu_label_band_pct": [round(lo, 4), round(lo + both, 4)],
            "cpu_label_midpoint_pct": round(lo + 0.5 * both, 4),
        })
    return {
        "source": str(path),
        "note": "pure arithmetic on stored aggregates; no trace data read; two-constraint case only (pre-declared as non-contribution)",
        "pai20_two_constraint_band": pai_rows,
        "asi26_cpu_label_band": asi_rows,
    }


# --------------------------------------------------------------------------- (b) PAI20
def pai_snapshot_state(g_snap: Any) -> dict[str, np.ndarray]:
    return {
        "idle_gpu": g_snap["free_gpu"].to_numpy(dtype=float),
        "free_cpu": g_snap["free_cpu"].to_numpy(dtype=float),
        "free_mem": g_snap["free_mem"].to_numpy(dtype=float),
    }


def pai_snapshot_tables(g_snap: Any) -> dict[str, np.ndarray]:
    """label 'probe|k' -> coalition table over PAI_PLAYERS for one snapshot (GPU-weighted)."""
    st = pai_snapshot_state(g_snap)
    out: dict[str, np.ndarray] = {}
    for p_name, pg, pc, pm in PAI_PROBES:
        probe = Probe(gpu=pg, cpu=pc, mem=pm)
        for k_name, k_cap in K_CAPS.items():
            out[f"{p_name}|{k_name}"] = coalition_values(st, probe, PAI_PLAYERS, k_cap=k_cap)
    return out


def run_pai20(derived_root: Path, results_root: Path, master_summary: Path | None) -> dict[str, Any]:
    """PAI20 TEST snapshots; snapshot loop mirrors run_pai_spot_lingjun_helios.py:124-216."""
    import duckdb
    import pandas as pd

    t0 = time.monotonic()
    pai_der = derived_root / "pai20"
    need = [pai_der / f"{n}.parquet" for n in ("pai_machine_spec", "pai_instance_table", "pai_task_table")]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"GATE FAIL: PAI20 parquet missing (run the frozen PAI runner's ETL first): {missing}")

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
            COALESCE(TRY_CAST(t.plan_cpu AS DOUBLE), 0.0) / 100.0 AS req_cpu,
            COALESCE(TRY_CAST(t.plan_mem AS DOUBLE), 0.0) AS req_mem,
            COALESCE(TRY_CAST(t.plan_gpu AS DOUBLE), 0.0) / 100.0 AS req_gpu
        FROM '{pai_der / "pai_instance_table.parquet"}' i
        JOIN '{pai_der / "pai_task_table.parquet"}' t
          ON i.job_name = t.job_name AND i.task_name = t.task_name
        WHERE i.machine IS NOT NULL AND i.machine != ''
          AND TRY_CAST(i.start_time AS DOUBLE) IS NOT NULL
    """).df()
    con.close()

    iv = intervals.dropna(subset=["end_s"]).copy()
    iv = iv[iv["end_s"] > iv["start_s"]]
    t_min = float(np.percentile(iv["start_s"], 5))
    t_max = float(np.percentile(iv["end_s"], 95))
    snap_times = np.linspace(t_min, t_max, 96)
    starts = iv["start_s"].to_numpy()
    ends = iv["end_s"].to_numpy()

    per_snap: dict[str, list[np.ndarray]] = {}
    snap_idx: list[int] = []
    block_ids: list[int] = []
    label_rows: list[dict[str, Any]] = []
    for s_idx, ts in enumerate(snap_times):
        block_id = int((ts - t_min) // (3 * 86400))
        if (block_id % 4) == 0:  # TRAIN block
            continue
        act = iv.loc[(starts <= ts) & (ends > ts)]
        occ = act.groupby("machine", as_index=False).agg(
            used_cpu=("req_cpu", "sum"), used_mem=("req_mem", "sum"), used_gpu=("req_gpu", "sum"),
        )
        snap = mach.merge(occ, on="machine", how="left").fillna({"used_cpu": 0.0, "used_mem": 0.0, "used_gpu": 0.0})
        snap["free_cpu"] = np.maximum(0.0, snap["cap_cpu"] - snap["used_cpu"])
        snap["free_mem"] = np.maximum(0.0, snap["cap_mem"] - snap["used_mem"])
        snap["free_gpu"] = np.maximum(0.0, snap["cap_gpu"] - snap["used_gpu"])
        g_snap = snap[snap["cap_gpu"] > 0]

        for lab, tab in pai_snapshot_tables(g_snap).items():
            per_snap.setdefault(lab, []).append(tab)
        snap_idx.append(int(s_idx))
        block_ids.append(block_id)

        # host-share labels, recomputed exactly as the frozen runner does, for the regression gate
        for p_name, pg, pc, pm in PAI_PROBES:
            gpu_ok = np.floor(g_snap["free_gpu"].to_numpy()) >= pg
            cpu_ok = g_snap["free_cpu"].to_numpy() >= pc
            mem_ok = g_snap["free_mem"].to_numpy() >= pm
            label_rows.append({
                "probe": p_name,
                "feasible_share": float(np.mean(gpu_ok & cpu_ok & mem_ok)),
                "both_cpu_gpu_short": float(np.mean((~cpu_ok) & (~gpu_ok))),
                "cpu_only_short": float(np.mean((~cpu_ok) & gpu_ok & mem_ok)),
                "gpu_only_short": float(np.mean(cpu_ok & (~gpu_ok) & mem_ok)),
            })

    tables = {lab: np.stack(rows, axis=0) for lab, rows in per_snap.items()}
    labels_now = pd.DataFrame(label_rows).groupby("probe", as_index=False).mean(numeric_only=True)

    # regression gate against the frozen results (same interval set, same snapshots)
    regression: dict[str, Any] = {"status": "not_checked_no_master_summary"}
    if master_summary is not None and master_summary.exists():
        ref = {r["probe"]: r for r in json.loads(master_summary.read_text(encoding="utf-8"))["pai20"]["e1_test_summary_by_probe"]}
        max_abs = 0.0
        for _, r in labels_now.iterrows():
            for col in ("feasible_share", "both_cpu_gpu_short", "cpu_only_short", "gpu_only_short"):
                max_abs = max(max_abs, abs(float(r[col]) - float(ref[r["probe"]][col])))
        regression = {"status": "checked", "max_abs_diff_vs_master_summary": max_abs, "pass": bool(max_abs <= 1e-9)}
        if not regression["pass"]:
            raise SystemExit(f"GATE FAIL: PAI20 labels do not reproduce master_summary (max abs diff {max_abs:.3e})")

    by_probe: dict[str, Any] = {}
    for p_name, *_ in PAI_PROBES:
        fam = {k_name: tables[f"{p_name}|{k_name}"] for k_name in K_CAPS}
        by_probe[p_name] = judge_object(PAI_PLAYERS, fam, "kinf", block_ids)
        by_probe[p_name]["summary_k1"] = summarize(fam["k1"].sum(axis=0), PAI_PLAYERS)

    gate_ok = all(v["gate"]["pass"] for v in by_probe.values())
    payload = {
        "dataset": "pai20",
        "experiment": EXPERIMENT,
        "prereg": "PREREG_SHAPLEY.md",
        "players": list(PAI_PLAYERS),
        "weighting": "GPUs (sum over TEST snapshots of usable GPUs on GPU hosts)",
        "provenance": "observed state + hypothetical-relaxation",
        "n_test_snapshots": len(snap_idx),
        "n_instances_valid": int(len(iv)),
        "regression_gate": regression,
        "primary_probe": PAI_PRIMARY_PROBE,
        "by_probe": by_probe,
        "gate_pass": bool(gate_ok),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    per_unit = {"snap_idx": snap_idx, "block_id": block_ids, "players": list(PAI_PLAYERS),
                "tables": {lab: arr.tolist() for lab, arr in tables.items()}}
    prim = by_probe[PAI_PRIMARY_PROBE]["primary_summary"]
    out_dir = save_experiment_output(
        results_root, "pai20", "test", "shapley-GCM-gpu-weighted", payload,
        [{"name": f"shapley_share_{p}_8G96C_kinf", "value": float(prim["shapley_share"][p]), "unit": "1",
          "provenance": "observed+hypothetical-relaxation"} for p in PAI_PLAYERS],
        extra_files={"per_unit_coalitions.json": per_unit},
    )
    print(f"[PAI20 E11] done in {payload['elapsed_s']}s -> {out_dir}", flush=True)
    if not gate_ok:
        raise SystemExit("GATE FAIL: efficiency / monotonicity gate failed on PAI20 (results written, no conclusion allowed)")
    return payload


# --------------------------------------------------------------------------- (c) ASI26
def asi_state(frame: Any, cpu_basis: str, gpu_basis: str, other_mode: str) -> dict[str, np.ndarray]:
    """Host-hour state arrays from a joined frame (raw server_hourly LEFT JOIN derived server_hour).

    GPU occupancy   used_std: used_gpu_hours + standby_gpu_hours     req: gpu_request sum
    CPU occupancy   V0: all pods' cpu requests                       V1: GPU pods' cpu requests only
    P relaxed       occupancy restricted to HP (other_evictable) or HP + Other (other_as_hp)
    """
    def col(name: str) -> np.ndarray:
        return np.nan_to_num(np.asarray(frame[name], dtype=float), nan=0.0)

    def gpu_occ(p: str) -> np.ndarray:
        if gpu_basis == "used_std":
            return col(f"{p}_used_gpu_hours") + col(f"{p}_standby_gpu_hours")
        if gpu_basis == "req":
            return col(f"{p}_gpu_req")
        raise ValueError(gpu_basis)

    def cpu_occ(p: str) -> np.ndarray:
        if cpu_basis == "V0":
            return col(f"{p}_cpu_req_gpu_pods") + col(f"{p}_cpu_req_cpuonly")
        if cpu_basis == "V1":
            return col(f"{p}_cpu_req_gpu_pods")
        raise ValueError(cpu_basis)

    if other_mode == "other_evictable":
        keep = ("HP",)
    elif other_mode == "other_as_hp":
        keep = ("HP", "Other")
    else:
        raise ValueError(other_mode)
    cap_gpu, cap_cpu = col("cap_gpu"), col("cap_cpu")
    g_all = sum(gpu_occ(p) for p in PRIOS)
    c_all = sum(cpu_occ(p) for p in PRIOS)
    g_hp = sum(gpu_occ(p) for p in keep)
    c_hp = sum(cpu_occ(p) for p in keep)
    return {
        "idle_gpu": np.maximum(0.0, cap_gpu - g_all),
        "free_cpu": np.maximum(0.0, cap_cpu - c_all),
        "idle_gpu_hp": np.maximum(0.0, cap_gpu - g_hp),
        "free_cpu_hp": np.maximum(0.0, cap_cpu - c_hp),
    }


def asi_frame_tables(frame: Any) -> dict[str, np.ndarray]:
    """label 'cpu|gpu|k|other|probe' -> coalition table over ASI_PLAYERS for one day's host-hours."""
    out: dict[str, np.ndarray] = {}
    for other in OTHER_MODES:
        for cb in CPU_BASES:
            for gb in GPU_BASES:
                st = asi_state(frame, cb, gb, other)
                for p_name, pg, pc in ASI_PROBES:
                    probe = Probe(gpu=pg, cpu=pc)
                    for k_name, k_cap in K_CAPS.items():
                        out[f"{cb}|{gb}|{k_name}|{other}|{p_name}"] = coalition_values(st, probe, ASI_PLAYERS, k_cap=k_cap)
    return out


def asi_frame_tables_with_T(frame: Any, models: Sequence[str]) -> dict[str, np.ndarray]:
    """Structural variant with the model-pinning player T, primary accounting only.
    label 'model|probe' -> coalition table over (G, C, P, T)."""
    cb, gb, _k, other = PRIMARY_ASI_BASE
    st = dict(asi_state(frame, cb, gb, other))
    st["model"] = np.asarray(frame["gpu_spec_public"]).astype(str)
    out: dict[str, np.ndarray] = {}
    for model in models:
        for p_name, pg, pc in ASI_PROBES:
            if p_name not in ASI_PRIMARY_PROBES:
                continue
            out[f"{model}|{p_name}"] = coalition_values(st, Probe(gpu=pg, cpu=pc, model=model), ("G", "C", "P", "T"))
    return out


def asi_frame_tables_gang(frame: Any, gang: int, cores_per_gpu: float) -> dict[str, np.ndarray]:
    """Gang probe (N GPUs inside one ASW vs. across the cluster), players (G, C, P, A), primary accounting.
    Hosts without asw_id are dropped (as in the Fig. 14 check).  Groups are per hour."""
    cb, gb, _k, other = PRIMARY_ASI_BASE
    asw = np.asarray(frame["asw_id"]).astype(str)
    ok = ~np.isin(asw, ["None", "nan", "", "NULL", "<NA>"])
    sub = {k: np.asarray(v)[ok] for k, v in frame.items()} if isinstance(frame, dict) else frame.loc[ok]
    st = dict(asi_state(sub, cb, gb, other))
    hour = np.asarray(sub["hour"]).astype(str)
    cluster = np.asarray(sub["cluster_id"]).astype(str)
    asw_s = np.asarray(sub["asw_id"]).astype(str)
    st["gang_across"] = np.char.add(np.char.add(hour, "|"), cluster)
    st["gang_within"] = np.char.add(np.char.add(st["gang_across"], "|"), asw_s)
    probe = Probe(gpu=1.0, cpu=cores_per_gpu, gang=gang)
    return {f"gang{gang}_c{cores_per_gpu:g}": coalition_values(st, probe, ("G", "C", "P", "A"))}


_PRIO_SELECT = ",\n            ".join(
    f"COALESCE(CAST(d.{p}_{c} AS DOUBLE), 0.0) AS {p}_{c}" for p in PRIOS for c in PRIO_COLS
)


def load_asi_day(con: Any, raw_files: Sequence[Path], derived_file: Path | None, day: int) -> Any:
    """One day of host-hours: raw server_hourly LEFT JOIN derived server_hour (pod-less servers are kept),
    same join keys as run_asi_xmaas.py:809-836 / run_colab_fgd_and_defense.py:602-626."""
    raw_list = "[" + ", ".join(f"'{p}'" for p in raw_files) + "]"
    if derived_file is None:
        raise SystemExit(f"GATE FAIL: derived server_hour missing for day {day}")
    return con.execute(f"""
        SELECT
            CAST(s.hour AS INTEGER) AS hour,
            CAST(s.cluster_id AS VARCHAR) AS cluster_id,
            CAST(s.asw_id AS VARCHAR) AS asw_id,
            CAST(s.gpu_spec_public AS VARCHAR) AS gpu_spec_public,
            COALESCE(CAST(s.gpu_count AS DOUBLE), 0.0) AS cap_gpu,
            COALESCE(CAST(s.cpu_capacity_cores AS DOUBLE), 0.0) AS cap_cpu,
            CASE WHEN d.server_id IS NULL THEN 1 ELSE 0 END AS is_podless,
            {_PRIO_SELECT}
        FROM read_parquet({raw_list}, hive_partitioning=true, union_by_name=true) s
        LEFT JOIN (SELECT * FROM read_parquet('{derived_file}') WHERE CAST(day AS INTEGER) = {int(day)}) d
          ON CAST(s.server_id AS VARCHAR) = CAST(d.server_id AS VARCHAR)
         AND CAST(s.hour AS INTEGER) = CAST(d.hour AS INTEGER)
    """).df()


def _index_asi_files(raw_dir: Path, derived_dir: Path) -> tuple[dict[int, list[Path]], dict[int, Path]]:
    raw_by_day: dict[int, list[Path]] = {}
    for p in sorted(raw_dir.glob("day=*/hour=*/part-000.parquet")):
        m = re.search(r"day=(\d+)", str(p))
        if m:
            raw_by_day.setdefault(int(m.group(1)), []).append(p)
    der_by_day: dict[int, Path] = {}
    for p in sorted(derived_dir.glob("day=*.parquet")):
        m = re.search(r"day=(\d+)", p.name)
        if m:
            der_by_day[int(m.group(1))] = p
    return raw_by_day, der_by_day


def _asi_judgements(
    days: list[int],
    splits: list[str],
    tables: dict[str, np.ndarray],
) -> dict[str, Any]:
    is_test = np.array([s == "test" for s in splits])
    is_repl = np.array([s == "replication" for s in splits])
    blocks_test = [d // 7 for d, t in zip(days, is_test) if t]
    out: dict[str, Any] = {}
    for other in OTHER_MODES:
        for p_name, *_ in ASI_PROBES:
            fam = {
                f"{cb}|{gb}|{k}": tables[f"{cb}|{gb}|{k}|{other}|{p_name}"][is_test]
                for cb in CPU_BASES for gb in GPU_BASES for k in K_CAPS
            }
            prim_label = "|".join(PRIMARY_ASI_BASE[:3])
            repl = tables[f"{'|'.join(PRIMARY_ASI_BASE[:3])}|{other}|{p_name}"][is_repl]
            j = judge_object(ASI_PLAYERS, fam, prim_label, blocks_test, primary_replication=repl)
            j["summary_by_spec"] = {lab: summarize(arr.sum(axis=0), ASI_PLAYERS) for lab, arr in fam.items()}
            if repl.size:
                j["replication_summary"] = summarize(repl.sum(axis=0), ASI_PLAYERS)
                j["replication_summary_by_spec"] = {
                    f"{cb}|{gb}|{k}": summarize(tables[f"{cb}|{gb}|{k}|{other}|{p_name}"][is_repl].sum(axis=0), ASI_PLAYERS)
                    for cb in CPU_BASES for gb in GPU_BASES for k in K_CAPS
                }
            out[f"{other}|{p_name}"] = j
    return out


def run_asi(
    raw_root: Path,
    derived_root: Path,
    results_root: Path,
    days: list[int],
    split_of: dict[int, str],
    arm: str,
    t_models: Sequence[str] | None,
    with_gang: bool,
    allow_missing_days: bool,
    frame_loader: Any = None,
) -> dict[str, Any]:
    """Shared ASI driver.  frame_loader(day) -> DataFrame overrides the DuckDB loader (local pilot)."""
    t0 = time.monotonic()
    con = None
    if frame_loader is None:
        import duckdb

        raw_dir = raw_root / "asi26/raw/server_hourly"
        der_dir = derived_root / "asi26/derived/server_hour"
        raw_by_day, der_by_day = _index_asi_files(raw_dir, der_dir)
        con = duckdb.connect()
        con.execute("SET threads=2; SET preserve_insertion_order=true; SET memory_limit='6GB'; "
                    "SET disabled_optimizers='filter_pushdown';")  # same setting as the E10 loader
        missing = [d for d in days if d not in raw_by_day or d not in der_by_day]
        short = [d for d in days if d in raw_by_day and len(raw_by_day[d]) != 24]
        if (missing or short) and not allow_missing_days:
            raise SystemExit(f"GATE FAIL: missing days {missing}; days without 24 hourly files {short} "
                             f"(raw={raw_dir}, derived={der_dir}); pass --allow-missing-days to proceed and report them")
        days = [d for d in days if d not in missing]

        def frame_loader(day: int) -> Any:  # noqa: F811
            return load_asi_day(con, raw_by_day[day], der_by_day.get(day), day)
    else:
        missing, short = [], []

    per_day: dict[str, list[np.ndarray]] = {}
    per_day_t: dict[str, list[np.ndarray]] = {}
    per_day_gang: dict[str, list[np.ndarray]] = {}
    n_rows: list[int] = []
    models: list[str] | None = list(t_models) if t_models else None
    for i, day in enumerate(days):
        td = time.monotonic()
        frame = frame_loader(day)
        n_rows.append(int(len(frame)))
        for lab, tab in asi_frame_tables(frame).items():
            per_day.setdefault(lab, []).append(tab)
        if t_models is not None and "gpu_spec_public" in frame:
            if not models:  # auto: the four models with the largest GPU capacity on the first loaded day
                cap = frame.groupby("gpu_spec_public")["cap_gpu"].sum().sort_values(ascending=False)
                models = [str(m) for m in cap.index[:4]]
            for lab, tab in asi_frame_tables_with_T(frame, models).items():
                per_day_t.setdefault(lab, []).append(tab)
        if with_gang:
            for lab, tab in asi_frame_tables_gang(frame, 128, 12.0).items():
                per_day_gang.setdefault(lab, []).append(tab)
        print(f"[ASI26 E11] day={day:03d} ({split_of[day]}) rows={len(frame)} {time.monotonic()-td:.1f}s "
              f"[{i+1}/{len(days)}]", flush=True)
    if con is not None:
        con.close()

    splits = [split_of[d] for d in days]
    tables = {lab: np.stack(rows, axis=0) for lab, rows in per_day.items()}
    judgements = _asi_judgements(days, splits, tables)

    is_test = np.array([s == "test" for s in splits])
    structural_T: dict[str, Any] = {}
    for lab, rows in per_day_t.items():
        arr = np.stack(rows, axis=0)[is_test]
        if arr.size:
            structural_T[lab] = summarize(arr.sum(axis=0), ("G", "C", "P", "T"))
    gang: dict[str, Any] = {}
    for lab, rows in per_day_gang.items():
        arr = np.stack(rows, axis=0)[is_test]
        if arr.size:
            gang[lab] = summarize(arr.sum(axis=0), ("G", "C", "P", "A"))

    gate_ok = all(v["gate"]["pass"] for v in judgements.values())
    payload = {
        "dataset": "asi26",
        "experiment": EXPERIMENT,
        "prereg": "PREREG_SHAPLEY.md",
        "players": list(ASI_PLAYERS),
        "weighting": "GPU-hours (sum over host-hours of usable GPUs); pod-less servers included",
        "provenance": "observed state + hypothetical-relaxation",
        "day_split_check": _assert_split_matches_upstream(),
        "n_days": len(days),
        "n_test_days": int(is_test.sum()),
        "n_replication_days": int(sum(s == "replication" for s in splits)),
        "missing_days": missing,
        "days_without_24_files": short,
        "host_hours_total": int(sum(n_rows)),
        "primary_accounting": {"cpu_basis": PRIMARY_ASI_BASE[0], "gpu_basis": PRIMARY_ASI_BASE[1],
                               "k": PRIMARY_ASI_BASE[2], "other_mode": PRIMARY_OTHER},
        "primary_probes": list(ASI_PRIMARY_PROBES),
        "judgements": judgements,
        "structural_with_T_models": models,
        "structural_with_T": structural_T,
        "gang_128": gang,
        "gate_pass": bool(gate_ok),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    per_unit = {"days": days, "splits": splits, "n_rows": n_rows, "players": list(ASI_PLAYERS),
                "tables": {lab: arr.tolist() for lab, arr in tables.items()}}
    metrics = []
    for p_name in ASI_PRIMARY_PROBES:
        j = judgements.get(f"{PRIMARY_OTHER}|{p_name}", {})
        s = j.get("primary_summary")
        if s:
            metrics += [{"name": f"shapley_share_{pl}_{p_name}", "value": float(s["shapley_share"][pl]), "unit": "1",
                         "provenance": "observed+hypothetical-relaxation"} for pl in ASI_PLAYERS]
    out_dir = save_experiment_output(results_root, "asi26", "test+replication", arm, payload, metrics,
                                     extra_files={"per_unit_coalitions.json": per_unit})
    print(f"[ASI26 E11] done in {payload['elapsed_s']}s -> {out_dir}", flush=True)
    if not gate_ok:
        raise SystemExit("GATE FAIL: efficiency / monotonicity gate failed on ASI26 (results written, no conclusion allowed)")
    return payload


def run_asi_drive(args: argparse.Namespace) -> dict[str, Any]:
    raw_root, derived_root = args.raw_root, args.derived_root
    if args.source == "rclone":
        work = args.local_work
        rclone_copy(f"{args.remote}/asi26/derived/server_hour", str(work / "asi26/derived/server_hour"), transfers=12)
        rclone_copy(f"{args.remote}/asi26/raw/server_hourly", str(work / "asi26/raw/server_hourly"), transfers=12)
        raw_root = derived_root = work
    split_of = {d: asi_day_split(d) for d in range(185)}
    days = [d for d in range(185) if split_of[d] in ("test", "replication")]
    if args.max_days:
        days = days[: args.max_days]
    t_models = None if args.no_T else [m for m in (args.t_models or "").split(",") if m]
    payload = run_asi(raw_root, derived_root, args.results_root, days, split_of, "shapley-GCP-4440h",
                      t_models, args.with_gang, args.allow_missing_days)
    if args.source == "rclone" and args.remote_results:
        rclone_copy(str(args.results_root / "asi26" / EXPERIMENT), f"{args.remote_results}/asi26/{EXPERIMENT}", transfers=4)
    return payload


def local_pod_to_server_hour(pod: Any) -> Any:
    """Per-server sums with the same column names as the Drive table asi26/derived/server_hour
    (mirrors ingest_colab.asi_pod_derived:380-404 for the columns E11 needs; cf. analyze.per_server)."""
    import pandas as pd

    df = pod.copy()
    for c in ["gpu_request", "cpu_request_cores", "used_gpu_hours"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    gpu = df["gpu_request"] > 0
    std = df["state_public"].eq("Standby")
    pr = df["priority_class"].fillna("NA")
    out: dict[str, Any] = {"server_id": df["server_id"].values}
    for p in PRIOS:
        m = pr.eq(p)
        out[f"{p}_gpu_req"] = np.where(m, df["gpu_request"], 0.0)
        out[f"{p}_cpu_req_gpu_pods"] = np.where(m & gpu, df["cpu_request_cores"], 0.0)
        out[f"{p}_cpu_req_cpuonly"] = np.where(m & ~gpu, df["cpu_request_cores"], 0.0)
        out[f"{p}_used_gpu_hours"] = np.where(m & gpu & ~std, df["used_gpu_hours"], 0.0)
        out[f"{p}_standby_gpu_hours"] = np.where(m & gpu & std, df["used_gpu_hours"], 0.0)
    return pd.DataFrame(out).groupby("server_id", sort=False).sum().reset_index()


def run_asi_local_pilot(args: argparse.Namespace) -> dict[str, Any]:
    """Pilot on the locally cached days 109-115 (even hours).  These days are the REPLICATION split:
    the output is a pilot / code check, never a TEST conclusion.  Do not run before PREREG_SHAPLEY.md is committed."""
    import pandas as pd

    data = args.local_data
    pod_cols = ["server_id", "state_public", "priority_class", "gpu_request", "cpu_request_cores", "used_gpu_hours"]
    days = [d for d in range(109, 116) if (data / "pod" / f"day={d}").exists()]
    if not days:
        raise SystemExit(f"GATE FAIL: no local pod partitions under {data / 'pod'}")

    def loader(day: int) -> Any:
        frames = []
        for hour in range(0, 24, 2):
            pf = data / "pod" / f"day={day}" / f"hour={hour:02d}.parquet"
            sf = data / "server" / f"day={day}" / f"hour={hour:02d}.parquet"
            if not (pf.exists() and sf.exists()):
                continue
            agg = local_pod_to_server_hour(pd.read_parquet(pf, columns=pod_cols))
            srv = pd.read_parquet(sf)
            fr = pd.DataFrame({
                "server_id": srv["server_id"].values,
                "hour": hour,
                "cluster_id": srv["cluster_id"].astype(str).values if "cluster_id" in srv else "NA",
                "asw_id": srv["asw_id"].astype(str).values if "asw_id" in srv else "NA",
                "gpu_spec_public": srv["gpu_spec_public"].astype(str).values if "gpu_spec_public" in srv else "NA",
                "cap_gpu": pd.to_numeric(srv["gpu_count"], errors="coerce").fillna(0.0).values,
                "cap_cpu": pd.to_numeric(srv["cpu_capacity_cores"], errors="coerce").fillna(0.0).values,
            }).merge(agg, on="server_id", how="left")
            fr["is_podless"] = fr["HP_gpu_req"].isna().astype(int)
            frames.append(fr.fillna(0.0))
        if not frames:
            raise SystemExit(f"GATE FAIL: no local hours for day {day}")
        return pd.concat(frames, ignore_index=True)

    split_of = {d: asi_day_split(d) for d in days}
    return run_asi(data, data, args.results_root, days, split_of, "shapley-GCP-local-pilot-d109-115",
                   None, False, True, frame_loader=loader)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    apply_determinism()
    repo = Path(__file__).resolve().parents[2]
    default_ms = repo / "results_summary/master_summary.json"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-master-summary", nargs="?", const=str(default_ms), default=None, metavar="PATH",
                    help="two-constraint band from stored aggregates (pure arithmetic, allowed on any host)")
    ap.add_argument("--out", type=Path, default=None, help="where --from-master-summary writes its JSON")
    ap.add_argument("--task", choices=["pai20", "asi-drive", "asi-local-pilot"], default=None)
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces/raw")
    ap.add_argument("--derived-root", type=Path, default=Path.home() / "traces/derived")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--source", choices=["local", "rclone"], default="local")
    ap.add_argument("--remote", type=str, default="example-remote:cluster-traces")
    ap.add_argument("--remote-results", type=str, default="")
    ap.add_argument("--local-work", type=Path, default=Path("/content/local_e11"))
    ap.add_argument("--local-data", type=Path, default=repo / "data")
    ap.add_argument("--master-summary", type=Path, default=default_ms,
                    help="reference for the PAI20 regression gate")
    ap.add_argument("--t-models", type=str, default="",
                    help="comma-separated gpu_spec_public values for the structural T variant; empty = top-4 by capacity")
    ap.add_argument("--no-T", action="store_true", help="skip the structural model-pinning variant")
    ap.add_argument("--with-gang", action="store_true", help="also compute the 128-GPU gang game (G, C, P, A)")
    ap.add_argument("--allow-missing-days", action="store_true")
    ap.add_argument("--max-days", type=int, default=0, help="smoke test: only the first N test/replication days")
    ap.add_argument("--allow-darwin", action="store_true", help="override CV-GEN-01 for the local pilot only")
    args = ap.parse_args()

    if args.from_master_summary is not None:
        res = from_master_summary(Path(args.from_master_summary))
        text = json.dumps(res, indent=2, ensure_ascii=False)
        print(text)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        if args.task is None:
            return

    if args.task is None:
        ap.error("nothing to do: pass --from-master-summary and/or --task")
    refuse_on_darwin(args.allow_darwin and args.task == "asi-local-pilot")
    if args.task == "pai20":
        run_pai20(args.derived_root, args.results_root, args.master_summary)
    elif args.task == "asi-drive":
        run_asi_drive(args)
    elif args.task == "asi-local-pilot":
        run_asi_local_pilot(args)


if __name__ == "__main__":
    main()
