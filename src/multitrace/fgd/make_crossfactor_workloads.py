"""Build the twelve cross-factor FGD23 workloads of experiment x5
(`src/multitrace/fgd/make_crossfactor_workloads.py`). Pre-registration: PREREG_E4X.md.

Construction (no new distribution is invented): the GPU pods of a published `multigpuNN` variant are combined with
the CPU-only pods of a published `cpuNNN` variant. In the published traces the `cpuNNN` variants keep the default
GPU pods and change only the CPU-only pods, and the `multigpuNN` variants keep the default CPU-only pods and change
only the GPU pods (checked on the server, 2026-11-27), so the two factors are separable.

Output per workload, in the simulator's own layout and produced with the simulator's own converter:
    data/csv/openb_pod_list_<name>.csv
    data/openb_pod_list_<name>/openb_pod_list_<name>.yaml (+ the 1,213-node YAML)
plus `data/crossfactor_manifest.json` with SHA-256 of every input and output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e4x_registry as reg  # noqa: E402

BASE_COLS = ["name", "cpu_milli", "memory_mib", "num_gpu", "gpu_milli"]


def combine(gpu_side: pd.DataFrame, cpu_side: pd.DataFrame) -> pd.DataFrame:
    """GPU pods (num_gpu > 0) of `gpu_side`, then CPU-only pods (num_gpu == 0) of `cpu_side`, renamed sequentially.
    Only the five columns shared by every published variant are kept (the multigpu CSVs have no others)."""
    for df, label in ((gpu_side, "gpu_side"), (cpu_side, "cpu_side")):
        missing = [c for c in BASE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{label} lacks columns {missing}")
    g = gpu_side.loc[gpu_side["num_gpu"] > 0, BASE_COLS]
    c = cpu_side.loc[cpu_side["num_gpu"] == 0, BASE_COLS]
    out = pd.concat([g, c], ignore_index=True)
    out["name"] = [f"openb-pod-{i:04d}" for i in range(len(out))]
    for col in ("cpu_milli", "memory_mib", "num_gpu", "gpu_milli"):
        out[col] = out[col].astype("int64")
    return out


def describe(df: pd.DataFrame) -> dict[str, Any]:
    g = df[df["num_gpu"] > 0]
    c = df[df["num_gpu"] == 0]
    return {
        "n_pods": int(len(df)), "n_gpu_pods": int(len(g)), "n_cpu_only_pods": int(len(c)),
        "n_multi_gpu_pods": int((g["num_gpu"] > 1).sum()),
        "gpu_demand": round(float((g["num_gpu"] * g["gpu_milli"]).sum()) / 1000.0, 1),
        "gpu_pod_cpu_cores": int(g["cpu_milli"].sum() // 1000), "cpu_only_cpu_cores": int(c["cpu_milli"].sum() // 1000),
    }


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_all(sim_dir: Path, py: str, force: bool = False) -> dict[str, Any]:
    data = sim_dir / "data"
    manifest: dict[str, Any] = {"recipes": reg.XF_RECIPES, "workloads": {}}
    for name, rec in reg.XF_RECIPES.items():
        src_g = data / "csv" / f"openb_pod_list_{rec['gpu_side']}.csv"
        src_c = data / "csv" / f"openb_pod_list_{rec['cpu_side']}.csv"
        out_csv = data / "csv" / f"openb_pod_list_{name}.csv"
        out_dir = data / f"openb_pod_list_{name}"
        out_yaml = out_dir / f"openb_pod_list_{name}.yaml"
        df = combine(pd.read_csv(src_g), pd.read_csv(src_c))
        if out_csv.exists() and not force:
            if not pd.read_csv(out_csv).equals(df):
                raise RuntimeError(f"{out_csv} exists and differs from the recipe; refusing to overwrite (use --force)")
        else:
            df.to_csv(out_csv, index=False)
        if force or not out_yaml.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data / "node_yaml" / "openb_node_list_gpu_node.yaml", out_dir / "openb_node_list_gpu_node.yaml")
            # same call as the simulator's prepare_input.sh
            subprocess.run([py, "pod_csv_to_yaml.py", f"csv/openb_pod_list_{name}.csv"], cwd=data, check=True)
        if not out_yaml.exists():
            raise RuntimeError(f"converter did not produce {out_yaml}")
        n_yaml = sum(1 for line in out_yaml.read_text(encoding="utf-8").splitlines() if line.strip() == "kind: Pod")
        if n_yaml != len(df):
            raise RuntimeError(f"{name}: YAML has {n_yaml} pods, CSV has {len(df)}")
        manifest["workloads"][name] = {
            **rec, **describe(df), "csv_sha256": _sha(out_csv), "yaml_sha256": _sha(out_yaml),
            "gpu_side_csv_sha256": _sha(src_g), "cpu_side_csv_sha256": _sha(src_c),
        }
    (data / "crossfactor_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", type=Path, default=Path.home() / "research/fgd-cobas-build/sim")
    ap.add_argument("--py", type=str, default=str(Path.home() / "research/envs/fgd-sim/.venv/bin/python"),
                    help="interpreter that can run the simulator's pod_csv_to_yaml.py")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if platform.system() == "Darwin":
        print("ERROR: this writes into the simulator directory on the compute server; not for macOS [CV-GEN-01].", file=sys.stderr)
        return 2
    man = build_all(args.sim_dir.resolve(), args.py, args.force)
    for name, m in man["workloads"].items():
        print(f"{name:10s} pods={m['n_pods']:6d} gpu_pods={m['n_gpu_pods']:5d} multi={m['n_multi_gpu_pods']:4d} "
              f"gpu_demand={m['gpu_demand']:8.1f} cpu_only_cores={m['cpu_only_cpu_cores']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
