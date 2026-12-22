"""E4x registry: arms, experiments and job lists for the post-freeze sensitivity suite on the FGD23 simulator
(`src/multitrace/fgd/e4x_registry.py`). Pre-registration: PREREG_E4X.md.

Pure Python, no third-party imports, so the scheduler on any host can build and cost the job list.
Nothing here changes the frozen runner: frozen arms are referenced by id and resolved from
`run_e4_suite.ARMS` at run time; new arms are frozen arms with exactly one group of settings changed.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

CORES_PER_RUN = 2  # the frozen runner sets GOMAXPROCS=2

# ---------------------------------------------------------------------------------------------- workloads
DEV5 = ["default", "cpu050", "cpu200", "gpushare60", "multigpu20"]
H12 = ["cpu100", "cpu250", "gpushare40", "gpushare80", "gpushare100",
       "gpuspec10", "gpuspec20", "gpuspec25", "gpuspec33", "multigpu30", "multigpu40", "multigpu50"]
H6 = ["cpu037", "cpu072", "cpu235", "cpu300", "gpushare20", "gpuspec05"]
H18 = H12 + H6
# Cross-factor workloads built by make_crossfactor_workloads.py: GPU pods of multigpuNN + CPU-only pods of cpuNNN.
XF_GPU_SIDE = ["multigpu20", "multigpu30", "multigpu40", "multigpu50"]
XF_CPU_SIDE = ["cpu100", "cpu250", "cpu300"]


def xf_name(gpu_side: str, cpu_side: str) -> str:
    return f"x{gpu_side.replace('multigpu', 'mg')}{cpu_side.replace('cpu', 'c')}"


XF12 = [xf_name(g, c) for g in XF_GPU_SIDE for c in XF_CPU_SIDE]
XF_RECIPES = {xf_name(g, c): {"gpu_side": g, "cpu_side": c} for g in XF_GPU_SIDE for c in XF_CPU_SIDE}

SEEDS_HELD_OUT = list(range(52, 62))
SEEDS_EXTRA = list(range(62, 72))

# ---------------------------------------------------------------------------------------------- arms
FGD, K16, COBAS_R = "S06p-FGD-online", "S07-CoBAS-k16-online", "R09-CoBAS-R"
TIER1_ARMS = [
    "S05-BestFit", "S16-SynergyProp", "S17-TetrisMem", FGD, K16, "S08-CoBAS-noJoint-online",
    "S09-CoBAS-cpuFirst-online", "S10-CoBAS-k1-online", "R03-FGD-fragMultiPod", COBAS_R,
    "N01-FGD-all1523", "N02-CoBAS-k16-all1523", "N10-CoBAS-R-all1523",
]
FROZEN_ARM_IDS = TIER1_ARMS + ["S06-FGD-oracle", "S07o-CoBAS-k16-oracle"]

_PRIOR_ONLINE = {"mode": "P-online", "coldStartMode": "arrived_empirical", "coldStartMinPods": 50, "refreshEveryXPct": 1.0}
_FGD_FLAGS = ["-gpusel", "FGD", "-dimext", "share", "-norm", "max"]
_COBAS_FLAGS = ["-gpusel", "CoBASScore", "-dimext", "share", "-norm", "max"]
_SCORE = {"kernel": "cobas_int", "depthK": 16, "ablation": "none", "eta": 1.0}
_REARR_COBAS = {"enabled": True, "policy": "cobasR", "rho": 0.02, "maxMovesPerFailB": 4, "candNodesK": 16, "guard": True,
                "allowRelocateCpuOnly": True, "allowRepackGpu": True, "lambdaMove": 0.05, "muPhi": 1.0}
_REARR_NATIVE = {"enabled": True, "policy": "fragMultiPod", "rho": 0.02, "maxMovesPerFailB": 4, "candNodesK": 16, "guard": True}


def _fgd_arm(arm_id: str, rearr: dict[str, Any] | None = None) -> dict[str, Any]:
    ext: dict[str, Any] = {"prior": dict(_PRIOR_ONLINE)}
    if rearr is not None:
        ext["onlineRearrange"] = rearr
    return {"family": "X", "cluster": "gpu_1213", "policy_flag": ("-FGD", "1000"), "extra_flags": list(_FGD_FLAGS),
            "ext_cfg": ext, "provenance": f"simulated(policy={arm_id})"}


def _cobas_arm(arm_id: str, score: dict[str, Any] | None = None, rearr: dict[str, Any] | None = None) -> dict[str, Any]:
    ext: dict[str, Any] = {"prior": dict(_PRIOR_ONLINE), "cobasScore": {**_SCORE, **(score or {})}}
    if rearr is not None:
        ext["onlineRearrange"] = {**_REARR_COBAS, **rearr}
    return {"family": "X", "cluster": "gpu_1213", "policy_flag": ("-CoBAS", "1000"), "extra_flags": list(_COBAS_FLAGS),
            "ext_cfg": ext, "provenance": f"simulated(policy={arm_id})"}


NEW_ARMS: dict[str, dict[str, Any]] = {}
# X1: the simulator's other native rearrangement policies under FGD scoring, same budget as R03 / R09.
for _aid, _pol in [("R01-FGD-cosSim", "cosSim"), ("R02-FGD-fragOnePod", "fragOnePod"), ("R04-FGD-randomVictim", "randomVictim")]:
    NEW_ARMS[_aid] = _fgd_arm(_aid, {**_REARR_NATIVE, "policy": _pol})
# X3: multi-copy depth (k=1 is frozen S10, k=16 is frozen S07; depthK <= 0 means no cap).
for _aid, _k in [("S07k4-CoBAS-k4-online", 4), ("S07k64-CoBAS-k64-online", 64), ("S07kinf-CoBAS-kinf-online", 0)]:
    NEW_ARMS[_aid] = _cobas_arm(_aid, {"depthK": _k})
# X7: rearrangement budget, one factor at a time around the frozen R09 (rho=0.02, b=4).
for _aid, _ov in [("R09r005-CoBAS-R-rho0.5pct", {"rho": 0.005}), ("R09r010-CoBAS-R-rho1pct", {"rho": 0.01}),
                  ("R09r050-CoBAS-R-rho5pct", {"rho": 0.05}), ("R09b2-CoBAS-R-b2", {"maxMovesPerFailB": 2}),
                  ("R09b8-CoBAS-R-b8", {"maxMovesPerFailB": 8})]:
    NEW_ARMS[_aid] = _cobas_arm(_aid, None, _ov)
# X8: one-step rollout lookahead on the CoBAS kernel (rolloutTopK=0 is frozen S07).
for _aid, _r in [("S07r4-CoBAS-k16-rollout4", 4), ("S07r16-CoBAS-k16-rollout16", 16)]:
    NEW_ARMS[_aid] = _cobas_arm(_aid, {"rolloutTopK": _r})
# X9: memory inside the multi-copy cap.
NEW_ARMS["S07m-CoBAS-k16-memInCap"] = _cobas_arm("S07m-CoBAS-k16-memInCap", {"memInCap": True})

# Measured mean wall seconds per run on the frozen 2,062 runs (host-a manifests, 2026-11-27).
MEASURED_WALL_S = {
    "S05-BestFit": 362, "S16-SynergyProp": 572, "S17-TetrisMem": 717, FGD: 551, K16: 840,
    "S08-CoBAS-noJoint-online": 915, "S09-CoBAS-cpuFirst-online": 804, "S10-CoBAS-k1-online": 1022,
    "R03-FGD-fragMultiPod": 816, COBAS_R: 2765, "N01-FGD-all1523": 635, "N02-CoBAS-k16-all1523": 898,
    "N10-CoBAS-R-all1523": 2994, "S06-FGD-oracle": 545, "S07o-CoBAS-k16-oracle": 839,
}
# New arms have no measurement yet: (analogue arm, multiplier). Multipliers other than 1.0 are INFERRED.
EST_ANALOGUE = {
    "R01-FGD-cosSim": ("R03-FGD-fragMultiPod", 1.0), "R02-FGD-fragOnePod": ("R03-FGD-fragMultiPod", 1.0),
    "R04-FGD-randomVictim": ("R03-FGD-fragMultiPod", 1.0),
    "S07k4-CoBAS-k4-online": (K16, 1.0), "S07k64-CoBAS-k64-online": (K16, 1.0), "S07kinf-CoBAS-kinf-online": (K16, 1.0),
    "R09r005-CoBAS-R-rho0.5pct": (COBAS_R, 0.7), "R09r010-CoBAS-R-rho1pct": (COBAS_R, 0.85),
    "R09r050-CoBAS-R-rho5pct": (COBAS_R, 1.5), "R09b2-CoBAS-R-b2": (COBAS_R, 0.9), "R09b8-CoBAS-R-b8": (COBAS_R, 1.2),
    "S07r4-CoBAS-k16-rollout4": (K16, 5.0), "S07r16-CoBAS-k16-rollout16": (K16, 10.0),
    "S07m-CoBAS-k16-memInCap": (K16, 1.0),
}


def est_wall_s(arm_id: str) -> float:
    if arm_id in MEASURED_WALL_S:
        return float(MEASURED_WALL_S[arm_id])
    base, mult = EST_ANALOGUE[arm_id]
    return float(MEASURED_WALL_S[base]) * mult


def arm_is_measured(arm_id: str) -> bool:
    return arm_id in MEASURED_WALL_S or EST_ANALOGUE[arm_id][1] == 1.0


def arm_config_sha256(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------- experiments
# priority: lower runs first. `experiment`/`split` decide the result path fgd23/<experiment>/<split>/<arm>/<run_id>.
EXPERIMENTS: dict[str, dict[str, Any]] = {
    "x1_native_rearr": {
        "title": "Native rearrangement policies at CoBAS-R's budget (best-of-natives envelope)",
        "experiment": "E4x", "split": "x1_native_rearr", "priority": 1,
        "workloads": H18, "seeds": SEEDS_HELD_OUT,
        "arms": ["R01-FGD-cosSim", "R02-FGD-fragOnePod", "R04-FGD-randomVictim"],
    },
    "x2_e4b_fullarms": {
        "title": "Remaining ten tier-1 arms on the six E4b workloads",
        "experiment": "E4b", "split": "confirm_b", "priority": 2,
        "workloads": H6, "seeds": SEEDS_HELD_OUT,
        "arms": [a for a in TIER1_ARMS if a not in (FGD, K16, COBAS_R)],
    },
    "x3_depth": {
        "title": "Multi-copy depth dose-response (k = 4, 64, uncapped)",
        "experiment": "E4x", "split": "x3_depth", "priority": 3,
        "workloads": H18, "seeds": SEEDS_HELD_OUT,
        "arms": ["S07k4-CoBAS-k4-online", "S07k64-CoBAS-k64-online", "S07kinf-CoBAS-kinf-online"],
    },
    "x4a_prior_oracle": {
        "title": "Oracle-prior reference arms on all held-out workloads",
        "experiment": "E4x", "split": "x4a_prior_oracle", "priority": 4,
        "workloads": H18, "seeds": SEEDS_HELD_OUT,
        "arms": ["S06-FGD-oracle", "S07o-CoBAS-k16-oracle"],
    },
    "x4b_ordered": {
        "title": "Primary arms with pods in trace order (upstream --shuffle-pod=false) instead of shuffled",
        "experiment": "E4x", "split": "x4b_ordered", "priority": 4,
        # multigpu* CSVs carry no creation_time; their file order is the only order there is.
        "workloads": H18, "seeds": SEEDS_HELD_OUT[:5],
        "arms": [FGD, K16, COBAS_R], "opts": {"shuffle": False},
    },
    "x5_crossfactor": {
        "title": "Cross-factor workloads: multi-GPU share x CPU-only load (12 generated workloads)",
        "experiment": "E4x", "split": "x5_crossfactor", "priority": 5,
        "workloads": XF12, "seeds": SEEDS_HELD_OUT,
        "arms": [FGD, K16, COBAS_R, "S08-CoBAS-noJoint-online"], "requires": "make_crossfactor_workloads.py",
    },
    "x6_seeds": {
        "title": "Ten more seeds (62-71) for the three primary arms",
        "experiment": "E4x", "split": "x6_seeds", "priority": 6,
        "workloads": H18, "seeds": SEEDS_EXTRA, "arms": [FGD, K16, COBAS_R],
    },
    "x7_rearr_budget": {
        "title": "CoBAS-R move budget and per-arrival victim cap, one factor at a time",
        "experiment": "E4x", "split": "x7_rearr_budget", "priority": 7,
        "workloads": H18, "seeds": SEEDS_HELD_OUT,
        "arms": ["R09r005-CoBAS-R-rho0.5pct", "R09r010-CoBAS-R-rho1pct", "R09r050-CoBAS-R-rho5pct",
                 "R09b2-CoBAS-R-b2", "R09b8-CoBAS-R-b8"],
    },
    "x8_lookahead": {
        "title": "One-step rollout lookahead on the CoBAS kernel (top-4, top-16)",
        "experiment": "E4x", "split": "x8_lookahead", "priority": 8,
        "workloads": H18, "seeds": SEEDS_HELD_OUT,
        "arms": ["S07r4-CoBAS-k16-rollout4", "S07r16-CoBAS-k16-rollout16"], "requires": "pilot (cost unknown)",
    },
    "x9_memcap": {
        "title": "Memory inside the multi-copy cap",
        "experiment": "E4x", "split": "x9_memcap", "priority": 9,
        "workloads": H18, "seeds": SEEDS_HELD_OUT, "arms": ["S07m-CoBAS-k16-memInCap"],
    },
}
SMOKE_SPLIT = "smoke"


def job_key(job: dict[str, Any]) -> str:
    return f"{job['experiment']}/{job['split']}/{job['arm']}/{job['workload']}/{job['seed']}"


def build_jobs(exp_id: str) -> list[dict[str, Any]]:
    """Seed-major job list of one experiment. Every job is self-describing (the scheduler needs nothing else)."""
    e = EXPERIMENTS[exp_id]
    shuffle = bool(e.get("opts", {}).get("shuffle", True))
    jobs = []
    for seed in e["seeds"]:
        for w in e["workloads"]:
            for arm in e["arms"]:
                wall = est_wall_s(arm)
                jobs.append({
                    "exp_id": exp_id, "experiment": e["experiment"], "split": e["split"], "workload": w, "arm": arm,
                    "seed": seed, "shuffle": shuffle, "priority": e["priority"],
                    "est_wall_s": wall, "est_core_s": wall * CORES_PER_RUN, "est_measured": arm_is_measured(arm),
                })
    return jobs


def build_smoke_jobs() -> list[dict[str, Any]]:
    """One run per new arm (plus the unshuffled option) on a DEV workload: checks that every new configuration
    executes with zero fatal invariants before anything is enqueued. Results live under split `smoke`."""
    jobs = [{"exp_id": "smoke", "experiment": "E4x", "split": SMOKE_SPLIT, "workload": "default", "arm": a, "seed": 42,
             "shuffle": True, "priority": 0, "est_wall_s": est_wall_s(a), "est_core_s": est_wall_s(a) * CORES_PER_RUN,
             "est_measured": arm_is_measured(a)} for a in NEW_ARMS]
    jobs.append({"exp_id": "smoke", "experiment": "E4x", "split": SMOKE_SPLIT + "_ordered", "workload": "default", "arm": FGD,
                 "seed": 42, "shuffle": False, "priority": 0, "est_wall_s": est_wall_s(FGD),
                 "est_core_s": est_wall_s(FGD) * CORES_PER_RUN, "est_measured": True})
    return jobs


def summarise(exp_ids: list[str] | None = None) -> list[dict[str, Any]]:
    rows = []
    for exp_id in (exp_ids or sorted(EXPERIMENTS, key=lambda k: (EXPERIMENTS[k]["priority"], k))):
        jobs = build_jobs(exp_id)
        rows.append({
            "exp_id": exp_id, "priority": EXPERIMENTS[exp_id]["priority"], "runs": len(jobs),
            "est_core_h": round(sum(j["est_core_s"] for j in jobs) / 3600.0, 1),
            "est_core_h_inferred_part": round(sum(j["est_core_s"] for j in jobs if not j["est_measured"]) / 3600.0, 1),
            "title": EXPERIMENTS[exp_id]["title"],
        })
    return rows


def resolve_arm(arm_id: str, frozen_arms: dict[str, Any]) -> dict[str, Any]:
    """Arm specification: frozen arms come from run_e4_suite.ARMS untouched, new arms from NEW_ARMS."""
    if arm_id in frozen_arms:
        return frozen_arms[arm_id]
    return copy.deepcopy(NEW_ARMS[arm_id])
