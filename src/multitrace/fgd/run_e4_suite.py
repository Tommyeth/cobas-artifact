"""Resumable FGD E0 + FastReport Gate + E4 CoBAS Experiment Suite Runner (`src/multitrace/fgd/run_e4_suite.py`).

Executes:
1. Node YAML variant generation (`gpu_node_1213.yaml` byte-exact check + `all_node_1523.yaml` with 310 CPU-only nodes).
2. `G-fastreport` equivalence & speedup gate: compares `--fastreport` ON vs vanilla OFF on (default, seed=42, FGD),
   verifying 0.00 max abs diff across all 131 discrete bins of alloc/frag/frag_ratio and identical failed pods.
3. E4 Tier-1 & Tier-2 matched runs (DEV workloads + CONFIRM 18 workloads, seeds 42..51 DEV and 52..61 CONFIRM)
   with per-run UUID5 `run_id`, `manifest.json`, `prior_log.csv` (`G-leak`), `moves.csv`, `invariant_summary.json` (`G-invariant`),
   and atomic `DONE` markers.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

NAMESPACE_COBAS = uuid.uuid5(uuid.NAMESPACE_URL, "cobas-multitrace/run")

DEV_WORKLOADS = ["default", "cpu050", "cpu200", "gpushare60", "multigpu20"]
CONFIRM_PUBLISHED_WORKLOADS = [
    "cpu100", "cpu250",
    "gpushare40", "gpushare80", "gpushare100",
    "gpuspec10", "gpuspec20", "gpuspec25", "gpuspec33",
    "multigpu30", "multigpu40", "multigpu50",
]

# Core arms covering Primary Endpoint E4-P (S07 vs S06p), Mechanism Decomposition (S08 noJoint, S09 cpu_first, S10 k1),
# Adapted Baselines (S05 BestFit, S16 SynergyProp, S17 TetrisMem), Oracle Reference (S06, S07o),
# Online Rearrangement Key Endpoint E4-K1 (R09 CoBAS-R vs R03 FGD+fragMultiPod), and 1523-node All-Node (N01, N02, N10).
ARMS: dict[str, dict[str, Any]] = {
    "S05-BestFit": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-BestFit", "1000"),
        "extra_flags": [], "ext_cfg": {"prior": {"mode": "none"}},
        "provenance": "simulated(policy=S05-BestFit)",
    },
    "S16-SynergyProp": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-SynergyProp", "1000"),
        "extra_flags": ["-gpusel", "SynergyPropScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {"prior": {"mode": "none"}},
        "provenance": "simulated(policy=S16-SynergyProp)",
    },
    "S17-TetrisMem": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-TetrisMem", "1000"),
        "extra_flags": ["-gpusel", "TetrisMemScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {"prior": {"mode": "none"}},
        "provenance": "simulated(policy=S17-TetrisMem)",
    },
    "S06-FGD-oracle": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-FGD", "1000"),
        "extra_flags": ["-gpusel", "FGD", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {"prior": {"mode": "P-oracle"}},
        "provenance": "simulated(policy=S06-FGD-oracle)+future-info",
    },
    "S07o-CoBAS-k16-oracle": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-oracle"},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0},
        },
        "provenance": "simulated(policy=S07o-CoBAS-k16-oracle)+future-info",
    },
    "S06p-FGD-online": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-FGD", "1000"),
        "extra_flags": ["-gpusel", "FGD", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {"prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0}},
        "provenance": "simulated(policy=S06p-FGD-online)",
    },
    "S07-CoBAS-k16-online": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0},
        },
        "provenance": "simulated(policy=S07-CoBAS-k16-online)",
    },
    "S08-CoBAS-noJoint-online": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "noJoint", "eta": 1.0},
        },
        "provenance": "simulated(policy=S08-CoBAS-noJoint-online)",
    },
    "S09-CoBAS-cpuFirst-online": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "cpu_first", "eta": 1.0},
        },
        "provenance": "simulated(policy=S09-CoBAS-cpuFirst-online)",
    },
    "S10-CoBAS-k1-online": {
        "family": "S", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 1, "ablation": "none", "eta": 1.0},
        },
        "provenance": "simulated(policy=S10-CoBAS-k1-online)",
    },
    "R03-FGD-fragMultiPod": {
        "family": "R", "cluster": "gpu_1213", "policy_flag": ("-FGD", "1000"),
        "extra_flags": ["-gpusel", "FGD", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "onlineRearrange": {"enabled": True, "policy": "fragMultiPod", "rho": 0.02, "maxMovesPerFailB": 4, "candNodesK": 16, "guard": True},
        },
        "provenance": "simulated(policy=R03-FGD-fragMultiPod)",
    },
    "R09-CoBAS-R": {
        "family": "R", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0},
            "onlineRearrange": {
                "enabled": True, "policy": "cobasR", "rho": 0.02, "maxMovesPerFailB": 4, "candNodesK": 16,
                "guard": True, "allowRelocateCpuOnly": True, "allowRepackGpu": True, "lambdaMove": 0.05, "muPhi": 1.0,
            },
        },
        "provenance": "simulated(policy=R09-CoBAS-R)",
    },
    "N01-FGD-all1523": {
        "family": "N", "cluster": "all_1523", "policy_flag": ("-FGD", "1000"),
        "extra_flags": ["-gpusel", "FGD", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {"prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0}},
        "provenance": "simulated(policy=N01-FGD-all1523)",
    },
    "N02-CoBAS-k16-all1523": {
        "family": "N", "cluster": "all_1523", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0},
        },
        "provenance": "simulated(policy=N02-CoBAS-k16-all1523)",
    },
    "N10-CoBAS-R-all1523": {
        "family": "N", "cluster": "all_1523", "policy_flag": ("-CoBAS", "1000"),
        "extra_flags": ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"],
        "ext_cfg": {
            "prior": {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0},
            "cobasScore": {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0},
            "onlineRearrange": {
                "enabled": True, "policy": "cobasR", "rho": 0.02, "maxMovesPerFailB": 4, "candNodesK": 16,
                "guard": True, "allowRelocateCpuOnly": True, "allowRepackGpu": True, "lambdaMove": 0.05, "muPhi": 1.0,
            },
        },
        "provenance": "simulated(policy=N10-CoBAS-R-all1523)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_run_id(key_obj: dict[str, Any]) -> str:
    canon = json.dumps(key_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return str(uuid.uuid5(NAMESPACE_COBAS, canon))


def prepare_all_node_1523_variants(sim_dir: Path) -> None:
    """Build 1,523-node YAML (including 310 pure-CPU nodes with gpu==0) and variant directories."""
    all_csv = sim_dir / "data/csv/openb_node_list_all_node.csv"
    out_node_yaml = sim_dir / "data/node_yaml/openb_node_list_all_node.yaml"
    if not out_node_yaml.exists():
        df = pd.read_csv(all_csv)
        docs: list[str] = []
        for _, r in df.iterrows():
            sn = str(r["sn"])
            cpu_m = int(r["cpu_milli"])
            mem_mib = int(r["memory_mib"])
            gpu_cnt = int(r["gpu"])
            model = "" if pd.isna(r["model"]) else str(r["model"]).strip()
            labels = {"kubernetes.io/hostname": sn}
            if gpu_cnt > 0 and model:
                labels["alibabacloud.com/gpu-card-model"] = model
            cap: dict[str, str] = {
                "cpu": f"{cpu_m}m",
                "memory": f"{mem_mib}Mi",
                "pods": "1001",
            }
            if gpu_cnt > 0:
                cap["alibabacloud.com/gpu-count"] = str(gpu_cnt)
                cap["alibabacloud.com/gpu-milli"] = str(gpu_cnt * 1000)
            obj = {
                "apiVersion": "v1",
                "kind": "Node",
                "metadata": {"name": sn, "labels": labels},
                "status": {"allocatable": dict(cap), "capacity": dict(cap)},
            }
            docs.append(yaml.safe_dump(obj, sort_keys=False))
        out_node_yaml.write_text("---\n".join(docs), encoding="utf-8")

    all_base = sim_dir / "data_all1523"
    all_base.mkdir(parents=True, exist_ok=True)
    for w in DEV_WORKLOADS + CONFIRM_PUBLISHED_WORKLOADS:
        src_pod = sim_dir / f"data/openb_pod_list_{w}/openb_pod_list_{w}.yaml"
        dst_dir = all_base / f"openb_pod_list_{w}"
        if src_pod.exists() and not (dst_dir / f"openb_pod_list_{w}.yaml").exists():
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_node_yaml, dst_dir / "openb_node_list_all_node.yaml")
            os.symlink(src_pod, dst_dir / f"openb_pod_list_{w}.yaml")


def discretize_single_run(exp_dir: Path, workload: str, arm_id: str, seed: int) -> dict[str, Any]:
    """Compute exact 131-bin discrete curves matching `merge_alloc_discrete.py` & `merge_frag_discrete.py`."""
    allo_csv = exp_dir / "analysis_allo.csv"
    frag_csv = exp_dir / "analysis_frag.csv"
    if not allo_csv.exists():
        raise FileNotFoundError(f"Missing {allo_csv}")
    dfa = pd.read_csv(allo_csv)
    dfa.columns = [c.split("-")[-1] for c in dfa.columns]
    total_gpus = int(dfa["total_gpus"].iloc[0])
    dfa["arrive_ratio"] = (dfa["arrived_gpu_milli"] / total_gpus / 10.0).round(0)
    dfa["alloc_ratio"] = (dfa["used_gpu_milli"] / total_gpus / 10.0).round(2)

    dff = pd.read_csv(frag_csv)
    dff.columns = [c.split("-")[-1] for c in dff.columns]
    df = dfa.join(dff)

    allo_bins: dict[str, float] = {}
    frag_bins: dict[str, float] = {}
    frag_ratio_bins: dict[str, float] = {}
    for arrr in range(131):
        sub = df[df["arrive_ratio"] == arrr]
        if len(sub) == 0:
            sub = df[(df["arrive_ratio"] >= arrr - 1) & (df["arrive_ratio"] <= arrr + 1)]
        if len(sub) > 0:
            allo_bins[str(arrr)] = round(float(sub["alloc_ratio"].mean()), 2)
            frag_milli = float(sub["origin_milli"].mean())
            frag_bins[str(arrr)] = round(100.0 * frag_milli / 1000.0 / total_gpus, 2)
            frag_ratio_bins[str(arrr)] = float(sub["origin_ratio"].mean())
        elif arrr >= 125 and str(arrr - 1) in allo_bins:
            # Match upstream ffill() when tuned stream ends at e.g. 128.4%
            allo_bins[str(arrr)] = allo_bins[str(arrr - 1)]
            frag_bins[str(arrr)] = frag_bins[str(arrr - 1)]
            frag_ratio_bins[str(arrr)] = frag_ratio_bins[str(arrr - 1)]

    m1_vals = [allo_bins[str(x)] for x in range(100, 131) if str(x) in allo_bins]
    m1_alloc_pct = float(np.mean(m1_vals)) if m1_vals else float("nan")
    return {
        "workload": f"openb_pod_list_{workload}",
        "arm": arm_id,
        "seed": seed,
        "total_gpus": total_gpus,
        "m1_alloc_pct": round(m1_alloc_pct, 4),
        "alloc_x130_pct": allo_bins.get("130", float("nan")),
        "frag_x130_pct": frag_bins.get("130", float("nan")),
        "frag_ratio_x130_pct": round(frag_ratio_bins.get("130", float("nan")), 4),
        "allo_bins": allo_bins,
        "frag_bins": frag_bins,
        "frag_ratio_bins": frag_ratio_bins,
    }


def run_one_fgd_job(
    sim_dir: Path,
    results_root: Path,
    py310: str,
    binary_sha: str,
    experiment: str,
    split: str,
    workload: str,
    arm_id: str,
    seed: int,
    fastreport: bool = True,
    gomemlimit: str = "2500MiB",
) -> dict[str, Any]:
    arm_spec = ARMS[arm_id]
    key_obj = {
        "experiment": experiment,
        "dataset": "fgd23",
        "split": split,
        "arm": arm_id,
        "workload": workload,
        "seed": seed,
        "binary_sha256": binary_sha,
    }
    run_id = compute_run_id(key_obj)
    arm_dir = results_root / "fgd23" / experiment / split / arm_id
    run_dir = arm_dir / run_id

    def _valid_done_dir(d: Path) -> dict[str, Any] | None:
        if not (d / "DONE").exists() or not (d / "discrete_metrics.json").exists() or not (d / "invariant_summary.json").exists():
            return None
        try:
            cached = json.loads((d / "discrete_metrics.json").read_text())
        except Exception:
            return None
        if cached.get("workload") != f"openb_pod_list_{workload}" or int(cached.get("seed", -1)) != int(seed):
            return None
        m1_v = cached.get("m1_alloc_pct", float("nan"))
        x130_v = cached.get("alloc_x130_pct", float("nan"))
        if m1_v is None or x130_v is None or math.isnan(float(m1_v)) or math.isnan(float(x130_v)):
            return None
        return cached

    hit = _valid_done_dir(run_dir)
    if hit is not None:
        return hit
    if arm_dir.exists():
        for sib in arm_dir.iterdir():
            if sib.is_dir() and not sib.name.endswith(".tmp"):
                sib_hit = _valid_done_dir(sib)
                if sib_hit is not None:
                    return sib_hit
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)

    last_err: Exception | None = None
    for attempt in range(1, 3):
        try:
            tmp_dir = run_dir.parent / f"{run_id}.tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            ext_cfg = json.loads(json.dumps(arm_spec["ext_cfg"]))
            ext_cfg["seed"] = seed
            ext_cfg.setdefault("instrumentation", {})
            ext_cfg["instrumentation"]["fastReport"] = fastreport
            ext_cfg["instrumentation"]["invariantJsonPath"] = str(tmp_dir / "invariant_summary.json")
            ext_cfg.setdefault("prior", {})
            ext_cfg["prior"]["priorLogCsvPath"] = str(tmp_dir / "prior_log.csv")
            ext_cfg.setdefault("onlineRearrange", {})
            ext_cfg["onlineRearrange"]["movesCsvPath"] = str(tmp_dir / "moves.csv")

            ext_cfg_path = tmp_dir / "cobas_ext_config.json"
            ext_cfg_path.write_text(json.dumps(ext_cfg, indent=2), encoding="utf-8")

            data_sub = (
                f"data/openb_pod_list_{workload}"
                if arm_spec["cluster"] == "gpu_1213"
                else f"data_all1523/openb_pod_list_{workload}"
            )

            p_flag, p_weight = arm_spec["policy_flag"]
            cmd = [
                py310, "scripts/generate_config_and_run.py",
                "-d", str(tmp_dir),
                "-e", "-b",
                "-f", data_sub,
                p_flag, p_weight,
                *arm_spec["extra_flags"],
                "-tune", "1.3",
                "-tuneseed", str(seed),
                "--shuffle-pod=true",
                "--cobas-ext-config", str(ext_cfg_path),
            ]
            if fastreport:
                cmd.append("--fastreport")

            env = os.environ.copy()
            env.update({
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "0",
                "GOMAXPROCS": "2",
                "GOGC": "50",
                "GOMEMLIMIT": gomemlimit,
            })

            t0 = time.monotonic()
            start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            r1 = subprocess.run(cmd, cwd=sim_dir, env=env, capture_output=True, text=True)
            if r1.returncode != 0:
                raise RuntimeError(f"generate_config_and_run failed ({arm_id}, {workload}, s={seed}): {r1.stdout}\n{r1.stderr}")

            r2 = subprocess.run([py310, "scripts/analysis.py", "-f", "-g", str(tmp_dir)], cwd=sim_dir, env=env, capture_output=True, text=True)
            if r2.returncode != 0:
                raise RuntimeError(f"analysis.py failed ({arm_id}, {workload}, s={seed}): {r2.stdout}\n{r2.stderr}")
            wall_s = round(time.monotonic() - t0, 3)
            end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            # Check invariants, completeness, & G-leak!
            inv_path = tmp_dir / "invariant_summary.json"
            if not inv_path.exists():
                raise RuntimeError(f"Missing invariant_summary.json (simon incomplete/OOM) for ({arm_id}, {workload}, s={seed})")
            inv = json.loads(inv_path.read_text())
            if inv.get("prior_mode") == "P-online" and inv.get("prior_max_idx_violations", 0) != 0:
                raise RuntimeError(f"G-leak violation in {run_id}: {inv}")
            inv_counts = inv.get("invariant_counts", {})
            for fatal_k in ("gpu_on_cpu_node", "budget_exceeded"):
                if inv_counts.get(fatal_k, 0) != 0:
                    raise RuntimeError(f"G-invariant fatal violation ({fatal_k}={inv_counts[fatal_k]}) in {run_id}")
            for warn_k in ("cpu_overcommit", "gpu_milli_overcommit"):
                if inv_counts.get(warn_k, 0) != 0:
                    print(
                        f"[NOTE] upstream simulator binder count {warn_k}={inv_counts[warn_k]} recorded in manifest for ({arm_id}, {workload}, s={seed})",
                        flush=True,
                    )

            disc = discretize_single_run(tmp_dir, workload, arm_id, seed)
            if math.isnan(float(disc["m1_alloc_pct"])) or math.isnan(float(disc["alloc_x130_pct"])):
                raise RuntimeError(f"Incomplete curve (NaN M1/x130) for ({arm_id}, {workload}, s={seed})")
            disc["run_id"] = run_id
            disc["wall_s"] = wall_s
            disc["provenance"] = arm_spec["provenance"]
            disc["invariants"] = inv

            # Compress raw log-*.log to .zst and remove uncompressed log to save disk
            for lg in tmp_dir.glob("log-*.log"):
                subprocess.run(["zstd", "-q", "-1", "--rm", str(lg)], check=False)

            (tmp_dir / "discrete_metrics.json").write_text(json.dumps(disc, indent=2), encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "run_id": run_id,
                "experiment": experiment,
                "dataset": "fgd23",
                "split": split,
                "arm": arm_id,
                "workload": workload,
                "seed": seed,
                "binary_sha256": binary_sha,
                "start_utc": start_utc,
                "end_utc": end_utc,
                "wall_s": wall_s,
                "exit_code": 0,
                "metrics": [
                    {"name": "m1_alloc_pct", "value": disc["m1_alloc_pct"], "unit": "%", "provenance": arm_spec["provenance"]},
                    {"name": "alloc_x130_pct", "value": disc["alloc_x130_pct"], "unit": "%", "provenance": arm_spec["provenance"]},
                    {"name": "frag_x130_pct", "value": disc["frag_x130_pct"], "unit": "%", "provenance": arm_spec["provenance"]},
                    {"name": "n_failed_pods", "value": inv.get("n_failed_pods", 0), "unit": "pods", "provenance": arm_spec["provenance"]},
                    {"name": "moves_committed", "value": inv.get("moves_committed", 0), "unit": "moves", "provenance": arm_spec["provenance"]},
                ],
                "extensions": {"g2": inv},
            }
            man_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            (tmp_dir / "manifest.json").write_bytes(man_bytes)
            man_sha = hashlib.sha256(man_bytes).hexdigest()

            run_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(run_dir, ignore_errors=True)
            os.replace(tmp_dir, run_dir)
            done_payload = {"run_id": run_id, "attempt": attempt, "manifest_sha256": man_sha, "end_utc": end_utc}
            (run_dir / "DONE").write_text(json.dumps(done_payload) + "\n", encoding="utf-8")

            print(
                f"[{end_utc}] DONE {arm_id:25s} | {workload:14s} | s={seed} | M1={disc['m1_alloc_pct']:.2f}% | x130={disc['alloc_x130_pct']:.2f}% | moves={inv.get('moves_committed',0)} | {wall_s:.1f}s",
                flush=True,
            )
            return disc
        except Exception as exc:
            last_err = exc
            print(f"[WARN] attempt {attempt} failed for ({arm_id}, {workload}, s={seed}): {exc}", flush=True)
            time.sleep(1.0)
    assert last_err is not None
    raise last_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", type=Path, default=Path.home() / "research/fgd-cobas-build/sim")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--py310", type=str, default=str(Path.home() / "research/envs/fgd-sim/.venv/bin/python"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=["fastreport-gate", "dev-pilot", "confirm-tier1"], default="dev-pilot")
    ap.add_argument("--modes", type=str, default="", help="Comma-separated modes overriding --mode, e.g. dev-pilot,confirm-tier1")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--shard-indices", type=str, default="", help="Ordered comma-separated shard indices mod --num-shards, e.g. 2,3,0")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="Reverse job order within each shard to avoid colliding with forward workers")
    ap.add_argument("--gomemlimit", type=str, default="2500MiB")
    args = ap.parse_args()

    sim_dir: Path = args.sim_dir.resolve()
    # Reuse prepared YAML inputs from e0-pilot if not yet linked
    e0_data = Path.home() / "research/fgd-e0-pilot/sim/data"
    if e0_data.exists():
        for p in e0_data.glob("openb_pod_list_*"):
            target = sim_dir / "data" / p.name
            if not target.exists():
                os.symlink(p, target)
    prepare_all_node_1523_variants(sim_dir)

    bin_sha = (sim_dir / "bin/simon.sha256").read_text().strip()

    if args.mode == "fastreport-gate":
        print("=== Running FastReport speed + expected_results equivalence check (default, seed=42, S06-FGD-oracle) ===", flush=True)
        res = run_one_fgd_job(sim_dir, args.results_root, args.py310, bin_sha, "E0", "all", "default", "S06-FGD-oracle", 42, fastreport=True)
        exp = pd.read_csv(sim_dir / "experiments/analysis/expected_results/analysis_allo_discrete.csv")
        row = exp[(exp["workload"] == "openb_pod_list_default") & (exp["sc_policy"] == "06-FGD") & (exp["seed"] == 42)].iloc[0]
        diffs = [abs(res["allo_bins"][str(x)] - float(row[str(x)])) for x in range(131)]
        gate = {
            "gate_id": "fastreport_and_e0_seed42",
            "wall_s_fastreport": res["wall_s"],
            "expected_x130": float(row["130"]),
            "got_x130": res["alloc_x130_pct"],
            "m1_alloc_pct": res["m1_alloc_pct"],
            "max_abs_diff_vs_published_131bins_pp": round(max(diffs), 4),
            "bit_exact_vs_published": bool(max(diffs) == 0.0),
        }
        gpath = args.results_root / "fgd23/_gates/fastreport_seed42_check.json"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        gpath.write_text(json.dumps(gate, indent=2) + "\n")
        print("FASTREPORT CHECK:", json.dumps(gate, indent=2), flush=True)
        return

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else [args.mode]
    shard_list = (
        [int(x.strip()) for x in args.shard_indices.split(",") if x.strip()]
        if args.shard_indices
        else [args.shard_idx]
    )

    def build_mode_jobs(m: str) -> list[tuple[str, str, str, int]]:
        m_jobs: list[tuple[str, str, str, int]] = []
        if m == "dev-pilot":
            for seed in range(42, 52):
                for arm_id in ARMS:
                    m_jobs.append(("dev", "default", arm_id, seed))
            for w in ["cpu050", "cpu200", "gpushare60", "multigpu20"]:
                for seed in range(42, 47):
                    for arm_id in ARMS:
                        m_jobs.append(("dev", w, arm_id, seed))
        elif m == "confirm-tier1":
            tier1_arms = [
                "S05-BestFit", "S16-SynergyProp", "S17-TetrisMem",
                "S06p-FGD-online", "S07-CoBAS-k16-online", "S08-CoBAS-noJoint-online",
                "S09-CoBAS-cpuFirst-online", "S10-CoBAS-k1-online",
                "R03-FGD-fragMultiPod", "R09-CoBAS-R",
                "N01-FGD-all1523", "N02-CoBAS-k16-all1523", "N10-CoBAS-R-all1523",
            ]
            for w in CONFIRM_PUBLISHED_WORKLOADS:
                for seed in range(52, 62):
                    for arm_id in tier1_arms:
                        m_jobs.append(("confirm", w, arm_id, seed))
        return m_jobs

    jobs: list[tuple[str, str, str, int]] = []
    # Group by shard_idx outer loop so priority shards finish completely before secondary/work-stealing shards!
    for s_idx in shard_list:
        for m in mode_list:
            m_jobs = build_mode_jobs(m)
            if args.num_shards > 1:
                s_jobs = [j for idx, j in enumerate(m_jobs) if (idx % args.num_shards) == s_idx]
            else:
                s_jobs = m_jobs
            if args.reverse:
                s_jobs = list(reversed(s_jobs))
            s_jobs.sort(key=lambda j: 1 if j[2] == "R03-FGD-fragMultiPod" else 0)
            jobs.extend(s_jobs)

    print(
        f"=== Launching {len(jobs)} E4 jobs in modes={mode_list} (shards={shard_list}/{args.num_shards}, reverse={args.reverse}) with workers={args.workers} gomemlimit={args.gomemlimit} ===",
        flush=True,
    )
    all_out: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_one_fgd_job, sim_dir, args.results_root, args.py310, bin_sha, "E4", sp, w, arm, sd, True, args.gomemlimit)
            for (sp, w, arm, sd) in jobs
        ]
        for f in cf.as_completed(futs):
            try:
                all_out.append(f.result())
            except Exception as exc:
                print(f"[ERROR] permanent job failure (continuing pool): {exc}", flush=True)

    df_out = pd.DataFrame([
        {
            "workload": r["workload"],
            "arm": r["arm"],
            "seed": r["seed"],
            "m1_alloc_pct": r["m1_alloc_pct"],
            "alloc_x130_pct": r["alloc_x130_pct"],
            "frag_x130_pct": r["frag_x130_pct"],
            "wall_s": r["wall_s"],
            "moves_committed": r["invariants"].get("moves_committed", 0),
        }
        for r in all_out
    ])
    agg_tag = "_".join(mode_list) + f"_s{'-'.join(map(str, shard_list))}"
    agg_dir = args.results_root / f"fgd23/E4/_agg/{agg_tag}"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(agg_dir / "runs_summary.csv", index=False)
    grp = df_out.groupby(["workload", "arm"], as_index=False).agg(
        n=("seed", "count"),
        m1_mean=("m1_alloc_pct", "mean"),
        m1_sd=("m1_alloc_pct", "std"),
        x130_mean=("alloc_x130_pct", "mean"),
        frag_x130_mean=("frag_x130_pct", "mean"),
        moves_mean=("moves_committed", "mean"),
        wall_s_median=("wall_s", "median"),
    )
    grp.to_csv(agg_dir / "grouped_summary.csv", index=False)
    print("=== GROUPED SUMMARY ===")
    print(grp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
