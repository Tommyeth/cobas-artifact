# CoBAS

**Counterfactual Bottleneck-Aware Collaborative Scheduling for Heterogeneous GPU Clusters**

Research artifact for the IEEE CSCWD 2027 submission.

CoBAS evaluates placements by asking how each action changes the cluster's ability to fit future requests. This repository provides the simulator changes, experiment runners, study protocols, statistical analysis and archived results.

## Reproduce the results on CPU

Use Python 3.12 in a clean virtual environment. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
python -m pytest -q
```

After dependency installation the replay and tests work offline. They require no cloud account, trace download or Go compiler. [The replay](scripts/reproduce.py) writes to `build/` and fails if a checked statistic differs from its archived value.

| Step | Archived starting point | Output |
|---|---|---|
| E4 | [Workload × policy statistics](results_summary/fgd23_e4_workload_arm_summary.csv), covering 450 development and 1,560 confirmation runs | 13 confirmation means and 20 paired contrasts, including exact signed-rank tests and adjusted p-values |
| E4b | [180 replication runs](results/fgd23_E4b/e4b_analysis.runs.csv) | Six-workload replication and pooled 18-workload comparisons |
| Supplements | [Result JSON files](results) for 11 analyses | Reconstructed summary checked against [the reference](results_summary/supplement_summary.json) |
| Figures | [Frozen statistics](results_summary/master_summary.json), curves and reconstructed supplements | Three quantitative figures in PNG and PDF under `build/figures/` |

The replay starts with seed-averaged records for E4, individual run metrics for E4b and analysis outputs for E4x. The E4x summaries cover 3,510 sensitivity runs. Raw production traces and full simulation logs are excluded. To generate new records, follow the [build and experiment guide](docs/EXPERIMENTS.md).

## Interpreting the benchmark

On the 12 prespecified workloads, mean high-load GPU allocation was 93.84% for FGD-online, 94.03% for CoBAS-k16 and 94.23% for CoBAS-R. The two overall paired comparisons against FGD-online had two-sided p-values of 0.233 and 0.110. Improvements varied by workload family. The [replication analysis](results/fgd23_E4b/e4b_analysis.json) reports results for six additional workloads separately.

![FGD23 arrival curves, paired gains by workload family and mean high-load allocation by policy](docs/fig2_fgd_main_ablation.png)

The build script checks the frozen simulator binary. Matching binaries still produced small differences across hosts. Of 52 repeated jobs, 35 differed, with a maximum absolute difference of 0.2429 percentage points. See the [repeat measurements](results/fgd23_E4x/repeat_runs.json) and [deviation record](DEVIATION_E4X_REPRO.md). For Spot26 use the [corrected replay](results/spot26_E5fixed/spot26_fixed.json) described in the [correction note](DEVIATION_SPOT26.md).

## Code and evidence

- [Scoring model](spec/ref/cobas_ref.py), [configuration](spec/cobas_defaults.yaml), [Go overlay](go/fgd-overlay) and [patch](go/patches)
- [Experiment runners](src/multitrace), [FGD analysis](src/multitrace/fgd), [reporting scripts](src/multitrace/report) and [tests](tests)
- [Replication protocol](PREREG_E4B.md), [sensitivity protocol](PREREG_E4X.md), [Borg replay](PREREG_BORG_E9V2.md), [coarsening](PREREG_COARSEN.md), [stratification](PREREG_E1BS.md), [attribution](PREREG_SHAPLEY.md) and [relaxation analysis](PREREG_UNLOCK.md)

Original study records are in Chinese. The public copy normalizes host labels, storage aliases and result paths. Numerical results are unchanged.
