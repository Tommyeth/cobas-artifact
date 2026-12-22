# From archived statistics to new runs

The [offline replay](../scripts/reproduce.py) is the short path to the paper's estimates. A full replay of the original computational campaign requires Linux, separately obtained trace files and substantial compute. The commands below distinguish building, preparing data and actually launching simulations.

## Build the frozen Linux x86-64 simulator

Use Git, Bash, Python 3.12 and Go 1.20.4. A newer Go installation with toolchain selection can download the pinned version. Run from the repository root. The script uses the vendored dependencies, an isolated module cache and a fresh output tree. It leaves the checkout untouched and refuses to overwrite an existing build directory.

```sh
mkdir -p build
git init -q build/upstream
git -C build/upstream fetch --depth=1 https://github.com/hkust-adsl/kubernetes-scheduler-simulator.git 8f3d6417353c5083c6d56617f255fadd8dc306bc
git -C build/upstream checkout --detach FETCH_HEAD
bash go/build_simon.sh
```

The [upstream source](https://github.com/hkust-adsl/kubernetes-scheduler-simulator/tree/8f3d6417353c5083c6d56617f255fadd8dc306bc) carries the [Apache 2.0 license](../go/UPSTREAM-LICENSE). The patch modifies command flags, simulation hooks, reporting and experiment configuration. The overlay adds the scoring policies, online prior and rearrangement logic. The build writes `build/sim/bin/simon` and `build/sim/bin/cobas-scoredump`. The [launch manifest](../results/fgd23_E4b/launch_manifest.json) records the replication design.

## Prepare the FGD23 inputs

The upstream checkout includes the FGD23 CSV inputs. Use a separate Python 3.10 environment for its pinned scripts. Activate the analysis environment described in the README before running these commands. The subshell restores the analysis environment after input generation.

```bash
set -e
python3.10 -m venv build/input-env
(
  . build/input-env/bin/activate
  python -m pip install -r build/sim/requirements.txt
  cd build/sim/data
  bash prepare_input.sh
)
python src/multitrace/fgd/run_e4x.py --list
```

## Launching new FGD runs

Run on Linux x86-64. Use the same shell for these Bash commands. The first command runs the seed-42 gate. Inspect `build/run-results/fgd23/_gates/fastreport_seed42_check.json` before launching the full suite.

```bash
runner=src/multitrace/fgd
paths=(--sim-dir "$PWD/build/sim" --results-root "$PWD/build/run-results" --py310 "$PWD/build/input-env/bin/python")
python "$runner/run_e4_suite.py" "${paths[@]}" --mode fastreport-gate
```

The following steps are expensive. E4 runs 2,010 simulations. E4b requires the E4 reference runs, validates two frozen development keys, then runs 180 further simulations. Adjust worker counts to available CPU and memory.

```bash
python "$runner/run_e4_suite.py" "${paths[@]}" --modes dev-pilot,confirm-tier1 --workers 4
python "$runner/run_e4b_replication.py" "${paths[@]}" --mode gate
python "$runner/run_e4b_replication.py" "${paths[@]}" --mode confirm-b --workers 4
python "$runner/analyze_e4b.py" --results-root "$PWD/build/run-results" \
  --frozen-summary-csv results_summary/fgd23_e4_workload_arm_summary.csv --out build/new_e4b.json
```

The E4x registry lists 4,770 candidate runs. The archived analysis covers 3,510 runs in x1, x2, x3, x4a, x4b, x5, x6 and x9. The x7 and x8 groups are outside the reported results. For E4x see [PREREG_E4X](../PREREG_E4X.md) and `python src/multitrace/fgd/run_e4x.py --help`. Keep replication, sensitivity and exploratory runs separate from the frozen outputs. The optional cluster job scheduler requires an independently configured environment. Historical paths in the original runners describe the study layout. Supply local paths explicitly. Example storage aliases will not resolve without configuration.

## Other traces and analysis boundaries

| Study | Trace provider | Entry points in `src/multitrace/` |
|---|---|---|
| Idle resource accounting | [ASI26](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2026), [PAI20](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020) | `run_asi_xmaas.py`, `run_pai_spot_lingjun_helios.py`, `run_e1b_stratified.py`, `run_shapley_attr.py`, `run_unlock_curves.py`, `run_coarsening_validation.py` |
| Scheduling | [FGD23](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023) | `fgd/run_e4_suite.py`, `fgd/run_tfgd_baremetal.py` |
| Dynamic and CPU–memory replay | [Spot26](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu), [Borg19](https://github.com/google/cluster-data/blob/master/ClusterData2019.md) | `spot26_replay_fixed.py`, `run_borg_e9v2.py` |
| Additional trace checks | [Philly](https://github.com/msr-fiddle/philly-traces), [Helios](https://github.com/S-Lab-System-Group/HeliosData), [Lingjun](https://github.com/alibaba/alibaba-lingjun-dataset-2023), [xMaaS](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas) | `run_asi_xmaas.py`, `run_pai_spot_lingjun_helios.py` |

Obtain datasets from their providers under the applicable terms. The original runners expect staged inputs and some use rclone. Read each runner's arguments and the corresponding protocol before attempting a new run. The full [aggregation script](../src/multitrace/report/build_all_stats_and_tables.py) expects the complete original nine-trace result hierarchy. Running it on the compact public results directory will fail. Use `python scripts/reproduce.py` for the distributed data.

The [manuscript checker](../src/multitrace/report/verify_paper_claims.py) is optional and requires separate TeX and PDF files. It checks numerical anchors, retired wording, page count and fonts. It does not evaluate the validity of the experimental design.

```sh
python src/multitrace/report/verify_paper_claims.py \
  --master-json results_summary/master_summary.json \
  --supplement-json results_summary/supplement_summary.json \
  --tex-path /path/to/cobas_cscwd2027.tex --pdf-path /path/to/cobas_cscwd2027.pdf
```
