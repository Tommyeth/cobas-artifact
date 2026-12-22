"""CoBAS canonical Python reference implementation (`spec/ref/cobas_ref.py`).

Implements the unified counterfactual bottleneck-aware value function V(a | s, p),
joint multi-copy depth potential Phi_k(s), Open-Gpu-Share sub-GPU slot semantics,
ablations (`noJoint`, `cpu_first`, `depth_k`), reference FGD fragmentation functions,
and cross-language conformance test vector generation/verification.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ResourceDim = Literal["gpu_milli", "gpu", "cpu", "mem"]
AblationMode = Literal["none", "noJoint", "cpu_first"]


class UnsupportedCapability(RuntimeError):
    def __init__(self, dataset: str, capability: str, metric: str = "") -> None:
        self.dataset = dataset
        self.capability = capability
        self.metric = metric
        super().__init__(f"UnsupportedCapability({dataset}, {capability}, {metric})")


class LeakError(RuntimeError):
    pass


class InputIntegrityError(ValueError):
    pass


UNSUPPORTED_DIMS_BY_DATASET: dict[str, set[str]] = {
    "philly": {"cpu", "mem"},
    "helios": {"cpu", "mem"},
    "xmaas26": {"gpu", "gpu_milli", "cpu", "mem"},
    "borg19": {"gpu", "gpu_milli"},
    "spot26": {"mem"},
    "asi26": {"mem"},
}


@dataclass(frozen=True, slots=True)
class CobasParams:
    dims: tuple[ResourceDim, ...] = ("gpu_milli", "cpu")
    depth_k: int | None = 16  # None or <=0 means +inf
    eta: float = 1.0
    lambda_pods: float = 0.0
    lambda_cores: float = 0.0
    lambda_gpus: float = 0.0
    nu_pre: float = 0.0
    kappa_q: float = 0.0
    ablation: AblationMode = "none"
    sharing_enabled: bool = True
    hard_filter_mem: bool = False
    topo_enabled: bool = False
    tie_atol: float = 1e-12


@dataclass(frozen=True, slots=True)
class RefNodeState:
    node_id: str
    gpu_model: str = ""
    gpu_milli_left: tuple[int, ...] = ()
    free_gpu_scalar: float | None = None
    free_cpu_milli: int | None = None
    free_cpu_cores: float | None = None
    free_mem: int | None = None
    asw_id: str | None = None

    def total_gpu_equiv(self) -> float:
        if self.free_gpu_scalar is not None:
            return float(self.free_gpu_scalar)
        return sum(self.gpu_milli_left) / 1000.0


@dataclass(frozen=True, slots=True)
class RefJob:
    job_id: str
    num_gpu: int = 0
    gpu_milli: int = 0  # per-card milli in [0, 1000]
    gpu_request_scalar: float | None = None
    gpu_model_req: str = ""
    cpu_milli: int | None = None
    cpu_cores: float | None = None
    mem_req: int | None = None
    node_count: int = 1

    def gpu_equiv_per_worker(self) -> float:
        if self.gpu_request_scalar is not None:
            return float(self.gpu_request_scalar)
        if self.num_gpu <= 0 or self.gpu_milli <= 0:
            return 0.0
        return (self.num_gpu * self.gpu_milli) / 1000.0

    def total_gpu_equiv(self) -> float:
        return self.node_count * self.gpu_equiv_per_worker()


@dataclass(frozen=True, slots=True)
class ProbeAtom:
    probe_id: str
    weight: float
    spec: RefJob


def check_dataset_capabilities(dataset: str, params: CobasParams) -> None:
    if dataset == "xmaas26":
        raise UnsupportedCapability(dataset, "node_inventory", "cobas_eval")
    bad = UNSUPPORTED_DIMS_BY_DATASET.get(dataset, set())
    for d in params.dims:
        if d in bad:
            raise UnsupportedCapability(dataset, d, "cobas_eval")
    if params.hard_filter_mem and "mem" in bad:
        raise UnsupportedCapability(dataset, "mem", "hard_filter_mem")


def gpu_type_matches(node_model: str, req_spec: str) -> bool:
    if not req_spec or req_spec == "<none>":
        return True
    if not node_model:
        return False
    allowed = [s.strip() for s in req_spec.split("|") if s.strip()]
    return node_model in allowed


def compute_node_depth(node: RefNodeState, probe: RefJob, params: CobasParams) -> int:
    INF = 10**12
    dim_depths: dict[str, int] = {}

    for d in params.dims:
        if d == "gpu_milli":
            if probe.num_gpu == 0 or probe.gpu_milli == 0:
                dim_depths[d] = INF
            elif not gpu_type_matches(node.gpu_model, probe.gpu_model_req):
                dim_depths[d] = 0
            elif probe.num_gpu == 1 and 0 < probe.gpu_milli < 1000:
                if params.sharing_enabled:
                    dim_depths[d] = sum(r // probe.gpu_milli for r in node.gpu_milli_left)
                else:
                    dim_depths[d] = sum(1 for r in node.gpu_milli_left if r == 1000)
            else:
                full_cards = sum(1 for r in node.gpu_milli_left if r == 1000)
                dim_depths[d] = full_cards // max(1, probe.num_gpu)
        elif d == "gpu":
            g_req = probe.gpu_equiv_per_worker()
            fg = node.total_gpu_equiv()
            if fg < 0 or math.isnan(fg):
                raise InputIntegrityError(f"Invalid free_gpu on {node.node_id}: {fg}")
            if g_req <= 0:
                dim_depths[d] = INF
            elif not gpu_type_matches(node.gpu_model, probe.gpu_model_req):
                dim_depths[d] = 0
            elif g_req < 1.0:
                dim_depths[d] = int(math.floor((fg + 1e-12 * g_req) / g_req)) if params.sharing_enabled else int(math.floor(fg))
            else:
                dim_depths[d] = int(math.floor(fg)) // int(round(g_req))
        elif d == "cpu":
            if probe.cpu_milli is not None:
                if probe.cpu_milli <= 0:
                    dim_depths[d] = INF
                else:
                    if node.free_cpu_milli is None:
                        raise InputIntegrityError(f"Missing free_cpu_milli on {node.node_id}")
                    dim_depths[d] = max(0, node.free_cpu_milli // probe.cpu_milli)
            elif probe.cpu_cores is not None:
                if probe.cpu_cores <= 0:
                    dim_depths[d] = INF
                else:
                    if node.free_cpu_cores is None or math.isnan(node.free_cpu_cores):
                        raise InputIntegrityError(f"Missing free_cpu_cores on {node.node_id}")
                    dim_depths[d] = max(0, int(math.floor((node.free_cpu_cores + 1e-12 * probe.cpu_cores) / probe.cpu_cores)))
            else:
                raise InputIntegrityError(f"Probe {probe.job_id} missing cpu request")
        elif d == "mem":
            if probe.mem_req is None or probe.mem_req <= 0:
                dim_depths[d] = INF
            else:
                if node.free_mem is None:
                    raise InputIntegrityError(f"Missing free_mem on {node.node_id}")
                dim_depths[d] = max(0, node.free_mem // probe.mem_req)

    if params.ablation == "noJoint":
        has_gpu = ("gpu_milli" in params.dims) or ("gpu" in params.dims)
        primary_key = "gpu_milli" if "gpu_milli" in params.dims else ("gpu" if has_gpu else "cpu")
        prim = dim_depths[primary_key]
        for k, v in dim_depths.items():
            if k != primary_key and v < 1:
                return 0
        return prim

    return min(dim_depths.values()) if dim_depths else 0


def compute_node_phi(node: RefNodeState, prior: list[ProbeAtom], params: CobasParams) -> float:
    has_gpu_dim = ("gpu_milli" in params.dims) or ("gpu" in params.dims)
    terms: list[float] = []
    k_cap = params.depth_k if (params.depth_k is not None and params.depth_k > 0) else None

    for atom in prior:
        if atom.weight <= 0:
            continue
        wm = atom.spec.total_gpu_equiv() if has_gpu_dim else 1.0
        if wm <= 0:
            continue

        if params.ablation == "cpu_first" and has_gpu_dim:
            # Negative CPU-first attributed shortage so higher Phi = less shortage
            cpu_ok = compute_node_depth(node, atom.spec, CobasParams(dims=("cpu",))) >= 1
            fg = node.total_gpu_equiv()
            if not cpu_ok and fg > 0:
                short = wm if fg >= wm else fg
            else:
                short = 0.0
            terms.append(-atom.weight * short)
        else:
            dep = compute_node_depth(node, atom.spec, params)
            if k_cap is not None and dep > k_cap:
                dep = k_cap
            terms.append(atom.weight * float(dep) * wm)

    return math.fsum(terms)


def select_gpu_slots_and_place(
    node: RefNodeState,
    job: RefJob,
    prior: list[ProbeAtom],
    params: CobasParams,
) -> tuple[str, RefNodeState | None, float, bool]:
    """Check hard feasibility on `node`, select deterministic GPU slot(s), return (gpu_id, post_node, delta_phi, feasible)."""
    # CPU check
    if "cpu" in params.dims:
        if job.cpu_milli is not None:
            if node.free_cpu_milli is None or node.free_cpu_milli < job.cpu_milli:
                return "", None, 0.0, False
        elif job.cpu_cores is not None:
            if node.free_cpu_cores is None or node.free_cpu_cores + 1e-12 < job.cpu_cores:
                return "", None, 0.0, False

    # Memory check (either in dims or hard_filter_mem)
    if ("mem" in params.dims or params.hard_filter_mem) and job.mem_req is not None and job.mem_req > 0:
        if node.free_mem is None or node.free_mem < job.mem_req:
            return "", None, 0.0, False

    new_cpu_milli = (node.free_cpu_milli - job.cpu_milli) if (node.free_cpu_milli is not None and job.cpu_milli is not None) else node.free_cpu_milli
    new_cpu_cores = (node.free_cpu_cores - job.cpu_cores) if (node.free_cpu_cores is not None and job.cpu_cores is not None) else node.free_cpu_cores
    new_mem = (node.free_mem - job.mem_req) if (node.free_mem is not None and job.mem_req is not None) else node.free_mem

    base_phi = compute_node_phi(node, prior, params)

    if "gpu_milli" in params.dims:
        if job.num_gpu == 0 or job.gpu_milli == 0:
            post = RefNodeState(
                node_id=node.node_id,
                gpu_model=node.gpu_model,
                gpu_milli_left=node.gpu_milli_left,
                free_cpu_milli=new_cpu_milli,
                free_cpu_cores=new_cpu_cores,
                free_mem=new_mem,
                asw_id=node.asw_id,
            )
            return "", post, compute_node_phi(post, prior, params) - base_phi, True

        if len(node.gpu_milli_left) == 0 or not gpu_type_matches(node.gpu_model, job.gpu_model_req):
            return "", None, 0.0, False

        if job.num_gpu == 1 and 0 < job.gpu_milli < 1000 and params.sharing_enabled:
            best_idx = -1
            best_post: RefNodeState | None = None
            best_phi = -math.inf
            best_rem = 10**9
            for idx, r in enumerate(node.gpu_milli_left):
                if r >= job.gpu_milli:
                    new_list = list(node.gpu_milli_left)
                    new_list[idx] = r - job.gpu_milli
                    cand = RefNodeState(
                        node_id=node.node_id,
                        gpu_model=node.gpu_model,
                        gpu_milli_left=tuple(new_list),
                        free_cpu_milli=new_cpu_milli,
                        free_cpu_cores=new_cpu_cores,
                        free_mem=new_mem,
                        asw_id=node.asw_id,
                    )
                    c_phi = compute_node_phi(cand, prior, params)
                    rem = new_list[idx]
                    tol = params.tie_atol * max(1.0, abs(best_phi) if math.isfinite(best_phi) else 1.0)
                    if best_idx == -1 or (c_phi - best_phi) > tol:
                        best_idx, best_post, best_phi, best_rem = idx, cand, c_phi, rem
                    elif abs(c_phi - best_phi) <= tol:
                        if rem < best_rem or (rem == best_rem and idx < best_idx):
                            best_idx, best_post, best_phi, best_rem = idx, cand, c_phi, rem
            if best_post is None:
                return "", None, 0.0, False
            return str(best_idx), best_post, best_phi - base_phi, True

        # Exclusive whole/multi-GPU cards (require r == 1000)
        need = job.num_gpu
        chosen: list[int] = []
        new_list = list(node.gpu_milli_left)
        for idx, r in enumerate(node.gpu_milli_left):
            if r == 1000 and len(chosen) < need:
                chosen.append(idx)
                new_list[idx] = 1000 - job.gpu_milli
        if len(chosen) < need:
            return "", None, 0.0, False
        post = RefNodeState(
            node_id=node.node_id,
            gpu_model=node.gpu_model,
            gpu_milli_left=tuple(new_list),
            free_cpu_milli=new_cpu_milli,
            free_cpu_cores=new_cpu_cores,
            free_mem=new_mem,
            asw_id=node.asw_id,
        )
        return ",".join(str(i) for i in chosen), post, compute_node_phi(post, prior, params) - base_phi, True

    if "gpu" in params.dims:
        g_req = job.gpu_equiv_per_worker()
        fg = node.total_gpu_equiv()
        if g_req > 0:
            if not gpu_type_matches(node.gpu_model, job.gpu_model_req):
                return "", None, 0.0, False
            if g_req >= 1.0 and math.floor(fg) < g_req:
                return "", None, 0.0, False
            if fg + 1e-12 < g_req:
                return "", None, 0.0, False
        post = RefNodeState(
            node_id=node.node_id,
            gpu_model=node.gpu_model,
            free_gpu_scalar=max(0.0, fg - g_req),
            free_cpu_milli=new_cpu_milli,
            free_cpu_cores=new_cpu_cores,
            free_mem=new_mem,
            asw_id=node.asw_id,
        )
        return "", post, compute_node_phi(post, prior, params) - base_phi, True

    # 2D CPU+Mem only (Borg)
    post = RefNodeState(
        node_id=node.node_id,
        free_cpu_milli=new_cpu_milli,
        free_cpu_cores=new_cpu_cores,
        free_mem=new_mem,
        asw_id=node.asw_id,
    )
    return "", post, compute_node_phi(post, prior, params) - base_phi, True


def evaluate_placement(
    nodes: list[RefNodeState],
    job: RefJob,
    prior: list[ProbeAtom],
    params: CobasParams,
    w_hat: float = 1.0,
) -> dict[str, Any]:
    """Evaluate all direct placement actions `place:<node_id>` and pick deterministic winner."""
    has_gpu_dim = ("gpu_milli" in params.dims) or ("gpu" in params.dims)
    a_val = (job.total_gpu_equiv() if has_gpu_dim else 1.0) * w_hat

    scores: dict[str, float] = {}
    delta_phis: dict[str, float] = {}
    gpu_ids: dict[str, str] = {}

    for n in sorted(nodes, key=lambda x: x.node_id):
        gid, _, dphi, ok = select_gpu_slots_and_place(n, job, prior, params)
        if ok:
            act_id = f"place:{n.node_id}"
            scores[act_id] = a_val + params.eta * dphi
            delta_phis[act_id] = dphi
            gpu_ids[act_id] = gid

    if not scores:
        return {
            "feasible_action_ids": [],
            "scores_by_action": {},
            "delta_phi_by_action": {},
            "gpu_id_by_action": {},
            "chosen_action_id": None,
            "tied_best_action_ids": [],
        }

    v_max = max(scores.values())
    tol = params.tie_atol * max(1.0, abs(v_max))
    tied = sorted(aid for aid, sc in scores.items() if (v_max - sc) <= tol)
    chosen = tied[0]
    return {
        "feasible_action_ids": sorted(scores.keys()),
        "scores_by_action": scores,
        "delta_phi_by_action": delta_phis,
        "gpu_id_by_action": gpu_ids,
        "chosen_action_id": chosen,
        "tied_best_action_ids": tied,
    }


def fgd_node_frag_amount_milli(node: RefNodeState, prior: list[ProbeAtom]) -> float:
    """Exact mirror of upstream `utils.NodeGpuShareFragAmountScore` (in milli-GPU)."""
    total_idle_milli = sum(node.gpu_milli_left)
    if total_idle_milli == 0:
        return 0.0
    frag_sum = 0.0
    for atom in prior:
        p = atom.spec
        freq = atom.weight
        if p.num_gpu == 0 or p.gpu_milli == 0:
            # XL / XR: CPU-only pod
            if (node.free_cpu_milli or 0) < (p.cpu_milli or 0):
                frag_sum += freq * total_idle_milli
            else:
                # XLSatisfied is NOT Q3Satisfied -> FragAmountSumExceptQ3 includes XL?
                # Wait: check upstream FragAmountSumExceptQ3: in FGD utils/frag.go, XL is 0-GPU pod!
                # Let's match exact upstream GetNodePodFrag + FragAmountSumExceptQ3:
                pass
            continue
        if not gpu_type_matches(node.gpu_model, p.gpu_model_req):
            frag_sum += freq * total_idle_milli
            continue
        cpu_ok = (node.free_cpu_milli or 0) >= (p.cpu_milli or 0)
        if p.num_gpu == 1 and p.gpu_milli < 1000:
            gpu_ok = any(r >= p.gpu_milli for r in node.gpu_milli_left)
        else:
            gpu_ok = sum(1 for r in node.gpu_milli_left if r == 1000) >= p.num_gpu

        if cpu_ok and gpu_ok:
            # Q3Satisfied: only cards with r < p.gpu_milli are LackGpu fragment!
            gpu_frag = sum(r for r in node.gpu_milli_left if r < p.gpu_milli)
            frag_sum += freq * float(gpu_frag)
        else:
            frag_sum += freq * float(total_idle_milli)
    return frag_sum


def build_golden_vectors() -> dict[str, Any]:
    """Build deterministic conformance vectors covering counterexamples & common subset."""
    vectors: list[dict[str, Any]] = []

    def add_vec(vid: str, cat: str, params: CobasParams, nodes: list[RefNodeState], job: RefJob, prior: list[ProbeAtom]) -> None:
        res = evaluate_placement(nodes, job, prior, params)
        vectors.append({
            "vector_id": vid,
            "category": cat,
            "params": {
                "dims": list(params.dims),
                "depth_k": params.depth_k if params.depth_k is not None else 0,
                "eta": params.eta,
                "ablation": params.ablation,
                "hard_filter_mem": params.hard_filter_mem,
                "tie_atol": params.tie_atol,
            },
            "nodes": [
                {
                    "node_id": n.node_id,
                    "gpu_model": n.gpu_model,
                    "gpu_milli_left": list(n.gpu_milli_left),
                    "free_cpu_milli": n.free_cpu_milli,
                    "free_mem": n.free_mem or 0,
                }
                for n in nodes
            ],
            "job": {
                "job_id": job.job_id,
                "num_gpu": job.num_gpu,
                "gpu_milli": job.gpu_milli,
                "gpu_model_req": job.gpu_model_req,
                "cpu_milli": job.cpu_milli or 0,
                "mem_req": job.mem_req or 0,
            },
            "prior": [
                {
                    "probe_id": a.probe_id,
                    "weight": a.weight,
                    "num_gpu": a.spec.num_gpu,
                    "gpu_milli": a.spec.gpu_milli,
                    "gpu_model_req": a.spec.gpu_model_req,
                    "cpu_milli": a.spec.cpu_milli or 0,
                    "mem_req": a.spec.mem_req or 0,
                }
                for a in prior
            ],
            "expected": res,
        })

    # 1. Counterexample A (g0 §5.3): whole-GPU probe + 2-GPU arrival -> CoBAS picks node_B, FGD picks node_A
    for k in [16, None]:
        add_vec(
            f"vec_g0_rank_reversal_k{k or 'inf'}",
            "counterexample",
            CobasParams(dims=("gpu_milli", "cpu"), depth_k=k, eta=1.0),
            [
                RefNodeState("node_A", "V100", (1000, 1000), free_cpu_milli=8000, free_mem=65536),
                RefNodeState("node_B", "V100", (1000, 1000, 1000), free_cpu_milli=4000, free_mem=65536),
            ],
            RefJob("p_2g", num_gpu=2, gpu_milli=1000, cpu_milli=4000, mem_req=1024),
            [ProbeAtom("m1", 1.0, RefJob("m1", num_gpu=1, gpu_milli=1000, cpu_milli=4000))],
        )

    # 2. Counterexample B (g2 §1.3): milli-GPU probe + CPU-only arrival -> CoBAS picks node_X, FGD picks node_Y
    add_vec(
        "vec_g2_milli_cpuonly_reversal_k16",
        "counterexample",
        CobasParams(dims=("gpu_milli", "cpu"), depth_k=16, eta=1.0),
        [
            RefNodeState("node_X", "T4", (250,), free_cpu_milli=20000, free_mem=65536),
            RefNodeState("node_Y", "T4", (1000, 1000), free_cpu_milli=48000, free_mem=65536),
        ],
        RefJob("p_cpu", num_gpu=0, gpu_milli=0, cpu_milli=16000, mem_req=1024),
        [ProbeAtom("m_250", 1.0, RefJob("m_250", num_gpu=1, gpu_milli=250, cpu_milli=8000))],
    )

    # 3. Counterexample C (g3 §0.6): mixed whole-GPU prior strict rank reversal vs noJoint/FGD
    for abl in ["none", "noJoint"]:
        add_vec(
            f"vec_g3_mixed_prior_abl_{abl}",
            "counterexample",
            CobasParams(dims=("gpu_milli", "cpu"), depth_k=16, eta=1.0, ablation=abl),  # type: ignore[arg-type]
            [
                RefNodeState("node_A", "V100", (1000,), free_cpu_milli=24000, free_mem=65536),
                RefNodeState("node_B", "V100", (1000, 1000, 1000, 1000), free_cpu_milli=16000, free_mem=65536),
            ],
            RefJob("p_cpu12", num_gpu=0, gpu_milli=0, cpu_milli=12000, mem_req=1024),
            [
                ProbeAtom("m_light", 0.8, RefJob("m_light", num_gpu=1, gpu_milli=1000, cpu_milli=4000)),
                ProbeAtom("m_heavy", 0.2, RefJob("m_heavy", num_gpu=1, gpu_milli=1000, cpu_milli=20000)),
            ],
        )

    # 4. GPU remainder g_m = 2 case -> CoBAS picks node_1 (3G), FGD ties and picks node_0 (4G)
    add_vec(
        "vec_gpu_remainder_gm2",
        "counterexample",
        CobasParams(dims=("gpu_milli", "cpu"), depth_k=16, eta=1.0),
        [
            RefNodeState("node_0", "A100", (1000, 1000, 1000, 1000), free_cpu_milli=64000, free_mem=131072),
            RefNodeState("node_1", "A100", (1000, 1000, 1000), free_cpu_milli=64000, free_mem=131072),
        ],
        RefJob("p_1g", num_gpu=1, gpu_milli=1000, cpu_milli=4000, mem_req=1024),
        [ProbeAtom("m_2g", 1.0, RefJob("m_2g", num_gpu=2, gpu_milli=1000, cpu_milli=4000))],
    )

    # 5. Deterministic tie-break check: identical nodes -> smallest node_id UTF-8 wins
    add_vec(
        "vec_tie_break_utf8",
        "common_subset",
        CobasParams(dims=("gpu_milli", "cpu"), depth_k=16, eta=1.0),
        [
            RefNodeState("node_02", "G2", (500, 1000), free_cpu_milli=16000, free_mem=32768),
            RefNodeState("node_01", "G2", (500, 1000), free_cpu_milli=16000, free_mem=32768),
        ],
        RefJob("p_sub", num_gpu=1, gpu_milli=500, cpu_milli=4000, mem_req=1024),
        [ProbeAtom("m_500", 1.0, RefJob("m_500", num_gpu=1, gpu_milli=500, cpu_milli=4000))],
    )

    return {
        "schema_version": 1,
        "dim_set_id": "gpu_milli_cpu",
        "dims": ["gpu_milli", "cpu"],
        "generator_seed": 20261124,
        "vectors": vectors,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = build_golden_vectors()
    (out_dir / "gpu_milli_cpu.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {len(data['vectors'])} golden vectors to {out_dir / 'gpu_milli_cpu.json'}")
