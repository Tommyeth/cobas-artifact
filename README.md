# CoBAS: reproduction artifact

Code, analysis scripts, run manifests, and result summaries for the paper

> **CoBAS: Counterfactual Bottleneck-Aware Collaborative Scheduling for Heterogeneous GPU Clusters**
> IEEE CSCWD 2027 submission.

**Status: being populated.** The files listed below are being added and checked; this README will be updated with exact commands once they are in place.

## What this repository will contain

- **Simulator patch.** The CoBAS scoring plugin and the checked-rearrangement hook as an overlay and patch on Alibaba's Kubernetes scheduler simulator (`Open-Gpu-Share`, upstream commit `8f3d6417353c5083c6d56617f255fadd8dc306bc`), with a script that rebuilds the static `simon` binary (expected SHA-256 `52b2a6bfb832e70343da30162c09e68f3ef408dd13ef770222e0b6ced2bedc69`).
- **Experiment runners** for every result in the paper: the FGD23 benchmark (2,010 frozen runs, the 180-run pre-registered replication, and the 3,510-run sensitivity suite), the ASI26 and PAI20 diagnosis, the corrected Spot26 replay, and the Borg19 CPU--memory replay.
- **Pre-registrations and deviation notes** written before the corresponding runs.
- **Analysis and reporting scripts** that recompute every table, figure, and number in the paper from run outputs, plus a checker that compares every number in the manuscript with the result files.
- **Result summaries** (per-run metrics and aggregated statistics) so that tables and figures can be regenerated without re-running the simulations.

## Reproducibility notes

- Raw cluster traces are **not** redistributed. Each trace (Alibaba ClusterData, Microsoft Philly, SenseTime Helios, Google ClusterData 2019) is downloaded from its public source under its own license.
- Simulator runs are **not bit-reproducible**: repeating a run on a second host changed $M_1$ by up to 0.24 percentage points (median 0.02) in every policy family, including upstream FGD. Reported results use the first run of each job; the repeated pairs are included.
- All compute ran on Linux x86_64 with Python 3.12 and Go 1.20.4.
