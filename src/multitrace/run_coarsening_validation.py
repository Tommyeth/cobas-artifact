"""Coarsening validation of hourly CPU-shortage accounting on PAI20
(`src/multitrace/run_coarsening_validation.py`).

Pre-registration: `PREREG_COARSEN.md` (must be committed before any real-data run).

Idea: PAI20 has exact per-instance [start, end) intervals, so the instantaneous per-host
occupancy is known (truth T1).  We coarsen the same intervals into an ASI26-style hourly
pod table and apply the ASI accounting rules verbatim (V0 / V1 / V3p-lo / central / hi),
then compare the resulting "CPU-only-blocked share of idle GPUs" against the truth.

ASI26 definitions mirrored here (line numbers refer to `src/multitrace/run_asi_xmaas.py`):
  * interior / boundary hour of a pod ............ :1098-1101
  * pi_hat = hour-mean of clip(u/g) over boundary GPU pods with g >= 1 ... :1110-1114, :1186
  * V0   = sum of cpu_request over all pod rows ............................ :1129
  * V3p  = GPU pods c*clip(u/g); CPU-only interior c, boundary {0, pi, 1}*c  :1116-1122
  * V1   = sum of cpu_request over GPU pod rows ............................. :828
  * used_gpu = sum of used_gpu_hours (active + standby) ..................... :1127-1128, :1296
  * attribution: FLOOR(idle) >= g AND (cap_cpu - cpu) < c, weight = idle .... :1311-1319
  * share = SUM(numerator) / SUM(idle) over all cluster-hours ............... :1339-1346

PAI20 loading mirrors `src/multitrace/run_pai_spot_lingjun_helios.py` :124-164 (closed
world: rows without an end time are dropped, exactly as the existing E1 does).

All core computations are pure functions of ndarrays / DataFrames so that they can be
unit-tested on synthetic data (`tests/test_coarsening_validation.py`).  Repository policy
CV-GEN-01: real-data runs happen on the Linux server only, never on a laptop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HOUR = 3600.0
CENTI = 100  # PAI20 plan_cpu / plan_gpu are stored in 1/100 core and 1/100 GPU
MEM_UNIT = 1_000_000  # memory is carried as int64 micro-units inside the sweep

# Same probe list as run_pai_spot_lingjun_helios.py :174-180  (name, GPUs, cores, memory)
PROBES: list[tuple[str, float, float, float]] = [
    ("1G_6C", 1.0, 6.0, 32.0),
    ("1G_12C", 1.0, 12.0, 32.0),
    ("2G_24C", 2.0, 24.0, 64.0),
    ("4G_48C", 4.0, 48.0, 128.0),
    ("8G_96C", 8.0, 96.0, 256.0),
]

# R0 regression anchors (results_summary/master_summary.json, pai20 block)
R0_EXPECTED_N_INSTANCES = 5_748_416
R0_EXPECTED_CPU_ONLY_SHORT_4G48C = 0.017097180658371396
R0_TOL = 1e-6

# Pre-registered tolerances (PREREG_COARSEN.md)
PI_MAX_ABS_DIFF = 0.10
PI_RATIO_MIN = 0.80
PI_RATIO_MAX = 1.25
R2_RATIO_MIN = 0.80
R2_RATIO_MAX = 1.25
R2_MIN_TRUTH_SHARE = 0.005
R2_MIN_EVALUABLE = 3
R2_REQUIRED_FRACTION = 0.8  # 4 of 5; ceil(0.8 * n_evaluable) when fewer probes are evaluable
ASI_BORROWED_PI = 0.52  # the constant used in the paper's ASI26 V3p-central (sensitivity only)

BOUNDARY_KINDS = ["start", "end", "single"]
SPAN_BUCKETS = ["1h", "2-6h", "7-24h", ">24h"]  # specs/06 section 4.2.2
BASES = ["T2", "V0", "V1", "V3p_lo", "V3p_c", "V3p_hi", "V3p_c_pi052"]


# ============================================================================
# 1. Hour arithmetic
# ============================================================================

def hour_span(start_s: np.ndarray, end_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last absolute hour bucket [3600h, 3600(h+1)) overlapped by [start, end).

    Requires end > start (specs/07 section 6.2).  An interval ending exactly on an hour
    boundary does not touch the following hour.
    """
    start_s = np.asarray(start_s, dtype=np.float64)
    end_s = np.asarray(end_s, dtype=np.float64)
    hmin = np.floor(start_s / HOUR).astype(np.int64)
    hmax = (np.ceil(end_s / HOUR) - 1.0).astype(np.int64)
    return hmin, np.maximum(hmax, hmin)


def boundary_seconds(start_s: np.ndarray, end_s: np.ndarray, hmin: np.ndarray, hmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seconds of presence in the first hour and in the last hour of each interval.

    For a single-hour interval both values equal end - start.
    """
    sec_first = np.minimum(end_s, (hmin + 1) * HOUR) - start_s
    sec_last = end_s - np.maximum(start_s, hmax * HOUR)
    return sec_first, sec_last


def to_centi(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert cores / GPUs to exact integer 1/100 units; also return the max rounding residual."""
    x = np.asarray(x, dtype=np.float64)
    scaled = x * CENTI
    r = np.rint(scaled)
    resid = float(np.max(np.abs(scaled - r))) if len(x) else 0.0
    return r.astype(np.int64), resid


# ============================================================================
# 2. Coarsening into an ASI-style host-hour table (difference arrays, O(N + M*H))
# ============================================================================

def _range_add(n_hosts: int, n_hours: int, m: np.ndarray, lo: np.ndarray, hi: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Add w to grid cells (m, lo..hi) inclusive, clipped to the grid.

    Weights must be integer-valued so that the float64 cumulative sum is exact.
    """
    lo_c = np.clip(lo, 0, n_hours)
    hi_c = np.clip(hi + 1, 0, n_hours)
    ok = hi_c > lo_c
    width = n_hours + 1
    d = np.bincount(m[ok] * width + lo_c[ok], weights=w[ok], minlength=n_hosts * width)
    d -= np.bincount(m[ok] * width + hi_c[ok], weights=w[ok], minlength=n_hosts * width)
    return np.cumsum(d.reshape(n_hosts, width), axis=1)[:, :n_hours]


def _point_add(n_hosts: int, n_hours: int, m: np.ndarray, k: np.ndarray, w: np.ndarray) -> np.ndarray:
    ok = (k >= 0) & (k < n_hours)
    return np.bincount(m[ok] * n_hours + k[ok], weights=w[ok], minlength=n_hosts * n_hours).reshape(n_hosts, n_hours)


def coarsen_to_host_hour(
    m_idx: np.ndarray,
    start_s: np.ndarray,
    end_s: np.ndarray,
    cpu_c: np.ndarray,
    gpu_c: np.ndarray,
    n_hosts: int,
    h0: int,
    n_hours: int,
) -> dict[str, np.ndarray]:
    """Collapse exact intervals into ASI-style host-hour aggregates without expanding rows.

    ASI row model: one row per (pod, hour) iff the pod is present in that hour, with
    gpu_request = g, cpu_request_cores = c, used_gpu_hours = g * p where p is the exact
    overlap fraction.  Hence clip(used_gpu_hours / gpu_request, 0, 1) == p.

    Returns arrays of shape (n_hosts, n_hours), CPU in cores and GPU in GPU-hours:
      n_rows           number of pod rows on the host in the hour
      cpu_v0           sum c over all rows                               (ASI :1129)
      cpu_v1           sum c over GPU-pod rows                           (ASI :828)
      cpu_gpu_pres     sum c*p over GPU-pod rows                         (ASI :1119)
      cpu_co_interior  sum c over CPU-only rows present in h-1 and h+1   (ASI :1100, :1120)
      cpu_co_boundary  sum c over CPU-only rows in a boundary hour       (ASI :1101, :1121-1122)
      cpu_tavg         sum c*p over all rows = true time-averaged CPU occupancy (T2 basis)
      used_gpu_h       sum g*p over rows = sum of used_gpu_hours         (ASI :1127-1128)
    """
    m = np.asarray(m_idx, dtype=np.int64)
    start_s = np.asarray(start_s, dtype=np.float64)
    end_s = np.asarray(end_s, dtype=np.float64)
    c = np.asarray(cpu_c, dtype=np.float64)
    g = np.asarray(gpu_c, dtype=np.float64)
    if len(m) and (m.min() < 0 or m.max() >= n_hosts):
        raise ValueError("m_idx out of range; filter unknown machines before coarsening")
    if np.any(end_s <= start_s):
        raise ValueError("intervals must satisfy end > start")

    hmin, hmax = hour_span(start_s, end_s)
    sec_first, sec_last = boundary_seconds(start_s, end_s, hmin, hmax)
    lo = hmin - h0
    hi = hmax - h0
    multi = hmax > hmin
    is_gpu = g > 0
    is_co = ~is_gpu
    ones = np.ones(len(m))

    def presence_weighted(sel: np.ndarray, w: np.ndarray) -> np.ndarray:
        """sum over rows of w * overlap_seconds, in (unit * seconds)."""
        out = _range_add(n_hosts, n_hours, m[sel], lo[sel] + 1, hi[sel] - 1, w[sel] * HOUR)
        out += _point_add(n_hosts, n_hours, m[sel], lo[sel], w[sel] * sec_first[sel])
        s2 = sel & multi
        out += _point_add(n_hosts, n_hours, m[s2], hi[s2], w[s2] * sec_last[s2])
        return out

    n_rows = _range_add(n_hosts, n_hours, m, lo, hi, ones)
    cpu_v0_c = _range_add(n_hosts, n_hours, m, lo, hi, c)
    cpu_v1_c = _range_add(n_hosts, n_hours, m[is_gpu], lo[is_gpu], hi[is_gpu], c[is_gpu])
    cpu_gpu_cs = presence_weighted(is_gpu, c)
    cpu_co_cs = presence_weighted(is_co, c)
    gpu_cs = presence_weighted(is_gpu, g)
    co_int_c = _range_add(n_hosts, n_hours, m[is_co], lo[is_co] + 1, hi[is_co] - 1, c[is_co])
    co_bnd_c = _point_add(n_hosts, n_hours, m[is_co], lo[is_co], c[is_co])
    s2 = is_co & multi
    co_bnd_c += _point_add(n_hosts, n_hours, m[s2], hi[s2], c[s2])

    per_h = CENTI * HOUR
    return {
        "n_rows": n_rows,
        "cpu_v0": cpu_v0_c / CENTI,
        "cpu_v1": cpu_v1_c / CENTI,
        "cpu_gpu_pres": cpu_gpu_cs / per_h,
        "cpu_co_interior": co_int_c / CENTI,
        "cpu_co_boundary": co_bnd_c / CENTI,
        "cpu_tavg": (cpu_gpu_cs + cpu_co_cs) / per_h,
        "used_gpu_h": gpu_cs / per_h,
    }


def v3p_cpu(coarse: dict[str, np.ndarray], pi: float) -> np.ndarray:
    """ASI V3p CPU demand with boundary weight pi (0 = lo, 1 = hi).  ASI :1120-1122."""
    return coarse["cpu_gpu_pres"] + coarse["cpu_co_interior"] + pi * coarse["cpu_co_boundary"]


# ============================================================================
# 3. Attribution on an hourly table (ASI :1311-1319)
# ============================================================================

def attribute(
    cap_gpu: np.ndarray,
    cap_cpu: np.ndarray,
    used_gpu_h: np.ndarray,
    cpu_demand: np.ndarray,
    g: float,
    c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (numerator, idle) per host-hour.

    idle = GREATEST(0, cap_gpu - used_gpu); CPU-only-blocked iff
    FLOOR(idle) >= g AND (cap_cpu - cpu_demand) < c; weight = idle.
    """
    idle = np.maximum(0.0, np.asarray(cap_gpu, dtype=np.float64)[:, None] - used_gpu_h)
    short = (np.floor(idle) >= g) & ((np.asarray(cap_cpu, dtype=np.float64)[:, None] - cpu_demand) < c)
    return idle * short, idle


# ============================================================================
# 4. Instantaneous truth by sweep line
# ============================================================================

def sweep_truth(
    m_idx: np.ndarray,
    start_s: np.ndarray,
    end_s: np.ndarray,
    cpu_c: np.ndarray,
    gpu_c: np.ndarray,
    mem: np.ndarray,
    cap_cpu: np.ndarray,
    cap_gpu: np.ndarray,
    cap_mem: np.ndarray,
    h0: int,
    n_hours: int,
    probes: list[tuple[str, float, float, float]] | None = None,
    chunk_hosts: int = 256,
) -> dict[str, Any]:
    """Exact per-host occupancy over time, integrated within each hour.

    T1 numerator per (host, hour) and probe: integral of idle(t) * 1[floor(idle(t)) >= g and
    cap_cpu - used_cpu(t) < c] dt, in GPU-hours; denominator: integral of idle(t) dt.
    Conditions are evaluated in exact integer 1/100 units.

    Also returned: the same numerator with the extra condition free_mem(t) >= probe memory
    (sensitivity; ASI has no host memory), the host-time fraction of that condition (cross-check
    against the existing snapshot E1, which is a host share), and the time-averaged CPU / GPU
    occupancy (must equal the coarsened `cpu_tavg` / `used_gpu_h`).
    """
    probes = PROBES if probes is None else probes
    n_hosts = len(cap_cpu)
    m_all = np.asarray(m_idx, dtype=np.int64)
    w0 = h0 * HOUR
    w1 = (h0 + n_hours) * HOUR
    s_all = np.maximum(np.asarray(start_s, dtype=np.float64), w0)
    e_all = np.minimum(np.asarray(end_s, dtype=np.float64), w1)
    keep = e_all > s_all
    m_all, s_all, e_all = m_all[keep], s_all[keep], e_all[keep]
    c_all = np.asarray(cpu_c, dtype=np.int64)[keep]
    g_all = np.asarray(gpu_c, dtype=np.int64)[keep]
    mem_all = np.rint(np.asarray(mem, dtype=np.float64)[keep] * MEM_UNIT).astype(np.int64)

    cap_cpu_c = np.rint(np.asarray(cap_cpu, dtype=np.float64) * CENTI).astype(np.int64)
    cap_gpu_c = np.rint(np.asarray(cap_gpu, dtype=np.float64) * CENTI).astype(np.int64)
    cap_mem_u = np.rint(np.asarray(cap_mem, dtype=np.float64) * MEM_UNIT).astype(np.int64)

    order = np.argsort(m_all, kind="stable")
    m_all, s_all, e_all, c_all, g_all, mem_all = (a[order] for a in (m_all, s_all, e_all, c_all, g_all, mem_all))

    shape = (n_hosts, n_hours)
    out: dict[str, Any] = {
        "idle_h": np.zeros(shape),
        "cpu_tavg": np.zeros(shape),
        "gpu_tavg": np.zeros(shape),
        "cshort": {p[0]: np.zeros(shape) for p in probes},
        "cshort_mem": {p[0]: np.zeros(shape) for p in probes},
        "host_frac_mem": {p[0]: np.zeros(shape) for p in probes},
    }
    cut_t = w0 + HOUR * np.arange(n_hours + 1, dtype=np.float64)

    for m_lo in range(0, n_hosts, chunk_hosts):
        m_hi = min(n_hosts, m_lo + chunk_hosts)
        n_loc = m_hi - m_lo
        a, b = np.searchsorted(m_all, [m_lo, m_hi], side="left")
        ml = m_all[a:b] - m_lo
        z = np.zeros(n_loc * (n_hours + 1), dtype=np.int64)

        # Events: +request at start, -request at end, zero-delta cuts at every hour boundary
        ev_m = np.concatenate([ml, ml, np.repeat(np.arange(n_loc, dtype=np.int64), n_hours + 1)])
        ev_t = np.concatenate([s_all[a:b], e_all[a:b], np.tile(cut_t, n_loc)])
        ev_c = np.concatenate([c_all[a:b], -c_all[a:b], z])
        ev_g = np.concatenate([g_all[a:b], -g_all[a:b], z])
        ev_mem = np.concatenate([mem_all[a:b], -mem_all[a:b], z])
        del z
        srt = np.lexsort((ev_t, ev_m))
        ev_m, ev_t = ev_m[srt], ev_t[srt]
        # Each host's deltas net to zero, so one global integer cumsum is exact per host
        u_c = np.cumsum(ev_c[srt])
        u_g = np.cumsum(ev_g[srt])
        u_mem = np.cumsum(ev_mem[srt])
        del ev_c, ev_g, ev_mem, srt

        dt = np.zeros(len(ev_t))
        same = ev_m[1:] == ev_m[:-1]
        dt[:-1] = np.where(same, ev_t[1:] - ev_t[:-1], 0.0)
        seg = dt > 0
        ev_m, ev_t, dt, u_c, u_g, u_mem = ev_m[seg], ev_t[seg], dt[seg], u_c[seg], u_g[seg], u_mem[seg]

        k = np.minimum(np.floor((ev_t - w0) / HOUR).astype(np.int64), n_hours - 1)
        flat = ev_m * n_hours + k
        size = n_loc * n_hours
        gm = ev_m + m_lo
        idle_c = np.maximum(0, cap_gpu_c[gm] - u_g)
        idle = idle_c / CENTI
        free_cpu_c = cap_cpu_c[gm] - u_c
        free_mem_u = cap_mem_u[gm] - u_mem
        dth = dt / HOUR

        def acc(w: np.ndarray) -> np.ndarray:
            return np.bincount(flat, weights=w, minlength=size).reshape(n_loc, n_hours)

        out["idle_h"][m_lo:m_hi] = acc(idle * dth)
        out["cpu_tavg"][m_lo:m_hi] = acc(u_c * dt) / (CENTI * HOUR)
        out["gpu_tavg"][m_lo:m_hi] = acc(u_g * dt) / (CENTI * HOUR)
        for name, pg, pc, pm in probes:
            cond = (idle_c // CENTI >= int(round(pg))) & (free_cpu_c < int(round(pc * CENTI)))
            cond_mem = cond & (free_mem_u >= int(round(pm * MEM_UNIT)))
            out["cshort"][name][m_lo:m_hi] = acc(idle * dth * cond)
            out["cshort_mem"][name][m_lo:m_hi] = acc(idle * dth * cond_mem)
            out["host_frac_mem"][name][m_lo:m_hi] = acc(dth * cond_mem)
        del ev_m, ev_t, dt, u_c, u_g, u_mem, flat
    return out


# ============================================================================
# 5. Boundary-hour presence and the pi gate
# ============================================================================

def boundary_observations(start_s: np.ndarray, end_s: np.ndarray) -> dict[str, np.ndarray]:
    """One observation per boundary (instance, hour): kind 0=start, 1=end, 2=single.

    Returns arrays `src` (index of the instance), `hour` (absolute), `p` (exact overlap
    fraction in (0, 1]), `kind`, `span` (number of hours the instance touches).
    """
    start_s = np.asarray(start_s, dtype=np.float64)
    end_s = np.asarray(end_s, dtype=np.float64)
    hmin, hmax = hour_span(start_s, end_s)
    sec_first, sec_last = boundary_seconds(start_s, end_s, hmin, hmax)
    idx = np.arange(len(start_s))
    multi = hmax > hmin
    single = ~multi
    span = hmax - hmin + 1
    src = np.concatenate([idx[multi], idx[multi], idx[single]])
    hour = np.concatenate([hmin[multi], hmax[multi], hmin[single]])
    p = np.concatenate([sec_first[multi], sec_last[multi], sec_first[single]]) / HOUR
    kind = np.concatenate([
        np.zeros(int(multi.sum()), dtype=np.int8),
        np.ones(int(multi.sum()), dtype=np.int8),
        np.full(int(single.sum()), 2, dtype=np.int8),
    ])
    return {"src": src, "hour": hour, "p": p, "kind": kind, "span": span[src]}


def _span_bucket(span: np.ndarray) -> np.ndarray:
    return np.digitize(span, [2, 7, 25]).astype(np.int8)  # 0:1h 1:2-6h 2:7-24h 3:>24h


def boundary_presence(
    start_s: np.ndarray,
    end_s: np.ndarray,
    req_cpu: np.ndarray,
    is_gpu: np.ndarray,
    h0: int,
    n_hours: int,
    hour_split: np.ndarray,
    dataset: str = "pai20",
) -> pd.DataFrame:
    """Exact boundary-hour presence table (schema: specs/06 section 4.2.2, boundary rows only).

    `hour_split[k]` is the split label of window hour h0 + k.  Observations falling outside
    the window or in its first / last hour are excluded (specs/07 section 6.2).
    """
    obs = boundary_observations(start_s, end_s)
    k = obs["hour"] - h0
    ok = (k >= 1) & (k <= n_hours - 2)
    src = obs["src"][ok]
    df = pd.DataFrame({
        "split": np.asarray(hour_split)[k[ok]],
        "is_gpu_work": np.asarray(is_gpu, dtype=bool)[src],
        "kind": obs["kind"][ok],
        "bucket": _span_bucket(obs["span"][ok]),
        "p": obs["p"][ok],
        "c": np.asarray(req_cpu, dtype=np.float64)[src],
    })
    df["cp"] = df["c"] * df["p"]
    grp = df.groupby(["split", "is_gpu_work", "kind", "bucket"], sort=True, observed=True).agg(
        n_entity_hours=("p", "size"),
        sum_p=("p", "sum"),
        total_cpu_req_cores=("c", "sum"),
        sum_cp=("cp", "sum"),
    ).reset_index()
    grp["mean_presence_unweighted"] = grp["sum_p"] / grp["n_entity_hours"]
    grp["mean_presence_cpu_weighted"] = np.where(
        grp["total_cpu_req_cores"] > 0, grp["sum_cp"] / grp["total_cpu_req_cores"].replace(0, np.nan), np.nan
    )
    grp.insert(0, "dataset", dataset)
    grp["boundary_type"] = grp["kind"].map(dict(enumerate(BOUNDARY_KINDS)))
    grp["span_len_bucket"] = grp["bucket"].map(dict(enumerate(SPAN_BUCKETS)))
    return grp.drop(columns=["kind", "bucket"])


def pooled_presence(bp: pd.DataFrame, split: str, is_gpu: bool, kind: str | None = None) -> dict[str, float]:
    """Pool the boundary table over span buckets (and over kinds when kind is None)."""
    sel = bp[(bp["split"] == split) & (bp["is_gpu_work"] == is_gpu)]
    if kind is not None:
        sel = sel[sel["boundary_type"] == kind]
    n = int(sel["n_entity_hours"].sum())
    cores = float(sel["total_cpu_req_cores"].sum())
    return {
        "n": n,
        "unweighted": float(sel["sum_p"].sum() / n) if n > 0 else float("nan"),
        "cpu_weighted": float(sel["sum_cp"].sum() / cores) if cores > 0 else float("nan"),
    }


def pi_gate(bp: pd.DataFrame, split: str = "train", dataset: str = "pai20") -> dict[str, Any]:
    """Pre-set external-validity gate (g1-static section 3.2; specs/07 section 6.2).

    Per boundary type: |pi_cpu - pi_gpu| <= 0.10 and 0.80 <= pi_cpu / pi_gpu <= 1.25, on
    unweighted means.  An empty group fails the gate.  CPU-weighted means are reported too.
    """
    checks = []
    for kind in BOUNDARY_KINDS:
        pc = pooled_presence(bp, split, False, kind)
        pg = pooled_presence(bp, split, True, kind)
        row: dict[str, Any] = {
            "dataset": dataset,
            "boundary_type": kind,
            "pi_cpu": pc["unweighted"],
            "pi_gpu": pg["unweighted"],
            "pi_cpu_cpu_weighted": pc["cpu_weighted"],
            "pi_gpu_cpu_weighted": pg["cpu_weighted"],
            "n_cpu": pc["n"],
            "n_gpu": pg["n"],
        }
        if pc["n"] == 0 or pg["n"] == 0 or not pg["unweighted"] > 0:
            row.update({"abs_diff": None, "ratio": None, "passed": False})
        else:
            diff = abs(pc["unweighted"] - pg["unweighted"])
            ratio = pc["unweighted"] / pg["unweighted"]
            row.update({
                "abs_diff": diff,
                "ratio": ratio,
                "passed": bool(diff <= PI_MAX_ABS_DIFF and PI_RATIO_MIN <= ratio <= PI_RATIO_MAX),
            })
        checks.append(row)
    passed = all(r["passed"] for r in checks)
    return {
        "split_used": split,
        "checks": checks,
        "passed": bool(passed),
        "v3p_central_allowed": bool(passed),
        "partial_gate": True,
        "datasets_run": [dataset],
        "datasets_not_run": ["lingjun23"],
        "tolerances": {"max_abs_diff": PI_MAX_ABS_DIFF, "ratio_min": PI_RATIO_MIN, "ratio_max": PI_RATIO_MAX},
    }


def estimate_pi_hat_asi_style(
    start_s: np.ndarray,
    end_s: np.ndarray,
    req_gpu: np.ndarray,
    h0: int,
    n_hours: int,
    hour_mask: np.ndarray,
) -> dict[str, Any]:
    """The ASI estimator (:1110-1114, :1186) applied to exact PAI20 intervals.

    Boundary rows of GPU pods with g >= 1; per-hour mean of clip(u/g, 0, 1) = p; then the
    mean of the hourly means over the masked hours that have at least one such row.
    """
    g = np.asarray(req_gpu, dtype=np.float64)
    sel = g >= 1.0
    obs = boundary_observations(np.asarray(start_s)[sel], np.asarray(end_s)[sel])
    k = obs["hour"] - h0
    ok = (k >= 0) & (k < n_hours)
    k = k[ok]
    p = np.clip(obs["p"][ok], 0.0, 1.0)
    s = np.bincount(k, weights=p, minlength=n_hours)
    n = np.bincount(k, minlength=n_hours)
    use = np.asarray(hour_mask, dtype=bool) & (n > 0)
    if not use.any():
        return {"pi_hat": float("nan"), "n_hours_used": 0, "n_rows": 0}
    return {"pi_hat": float(np.mean(s[use] / n[use])), "n_hours_used": int(use.sum()), "n_rows": int(n[use].sum())}


# ============================================================================
# 6. Evaluation against the truth
# ============================================================================

def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    from scipy import stats

    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rho = stats.spearmanr(x, y).statistic
    return None if np.isnan(rho) else float(rho)


def evaluate(
    truth: dict[str, Any],
    coarse: dict[str, np.ndarray],
    cap_gpu: np.ndarray,
    cap_cpu: np.ndarray,
    pi_hat: float,
    hour_block: np.ndarray,
    test_mask: np.ndarray,
    probes: list[tuple[str, float, float, float]] | None = None,
    row_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare each accounting basis B with the instantaneous truth T1 on TEST hours.

    `row_mask` (host x hour, bool) restricts both truth and baselines to the same host-hours
    (used for the "hosts with at least one pod row" variant that mirrors ASI Stage 4's inner join).
    """
    probes = PROBES if probes is None else probes
    test_mask = np.asarray(test_mask, dtype=bool)
    hour_block = np.asarray(hour_block)
    mask = np.ones_like(coarse["cpu_v0"], dtype=bool) if row_mask is None else np.asarray(row_mask, dtype=bool)
    blocks = np.unique(hour_block[test_mask])

    cpu_by_basis = {
        "T2": coarse["cpu_tavg"],
        "V0": coarse["cpu_v0"],
        "V1": coarse["cpu_v1"],
        "V3p_lo": v3p_cpu(coarse, 0.0),
        "V3p_c": v3p_cpu(coarse, pi_hat),
        "V3p_hi": v3p_cpu(coarse, 1.0),
        "V3p_c_pi052": v3p_cpu(coarse, ASI_BORROWED_PI),
    }

    def share(num_h: np.ndarray, den_h: np.ndarray, sel: np.ndarray) -> float:
        d = float(den_h[sel].sum())
        return float(num_h[sel].sum() / d) if d > 0 else float("nan")

    per_probe: dict[str, Any] = {}
    for name, pg, pc, _pm in probes:
        t1_num_h = (truth["cshort"][name] * mask).sum(axis=0)
        t1_den_h = (truth["idle_h"] * mask).sum(axis=0)
        t1 = share(t1_num_h, t1_den_h, test_mask)
        t1_mem = share((truth["cshort_mem"][name] * mask).sum(axis=0), t1_den_h, test_mask)
        hours_ok = test_mask & (t1_den_h > 0)
        t1_blocks = {int(b): share(t1_num_h, t1_den_h, test_mask & (hour_block == b)) for b in blocks}
        rec: dict[str, Any] = {
            "T1_share": t1,
            "T1_share_mem_ok": t1_mem,
            "T1_evaluable": bool(t1 >= R2_MIN_TRUTH_SHARE),
            "bases": {},
        }
        for bname, cpu in cpu_by_basis.items():
            num, den = attribute(cap_gpu, cap_cpu, coarse["used_gpu_h"], cpu, pg, pc)
            num_h = (num * mask).sum(axis=0)
            den_h = (den * mask).sum(axis=0)
            b = share(num_h, den_h, test_mask)
            ok2 = hours_ok & (den_h > 0)
            ratios = []
            for blk in blocks:
                bs = share(num_h, den_h, test_mask & (hour_block == blk))
                tb = t1_blocks[int(blk)]
                if tb > 0 and not math.isnan(bs):
                    ratios.append(bs / tb)
            rec["bases"][bname] = {
                "share": b,
                "bias_pp": 100.0 * (b - t1),
                "ratio_to_T1": (b / t1) if t1 > 0 else None,
                "hourly_spearman_vs_T1": _spearman(num_h[ok2] / den_h[ok2], t1_num_h[ok2] / t1_den_h[ok2]),
                "block_ratio_min": min(ratios) if ratios else None,
                "block_ratio_max": max(ratios) if ratios else None,
                "n_blocks": len(ratios),
            }
        rec["n_test_hours_with_idle"] = int(hours_ok.sum())
        per_probe[name] = rec

    names = [p[0] for p in probes]
    t1_vec = np.array([per_probe[n]["T1_share"] for n in names])
    ranking: dict[str, Any] = {}
    for bname in cpu_by_basis:
        b_vec = np.array([per_probe[n]["bases"][bname]["share"] for n in names])
        ranking[bname] = {
            "probe_order_preserved": bool(np.array_equal(np.argsort(-t1_vec, kind="stable"), np.argsort(-b_vec, kind="stable"))),
            "probe_spearman": _spearman(b_vec, t1_vec),
        }

    tm = mask[:, test_mask]
    tavg_sum = float((coarse["cpu_tavg"][:, test_mask] * tm).sum())
    churn = float((coarse["cpu_v0"][:, test_mask] * tm).sum() / tavg_sum) if tavg_sum > 0 else None
    return {
        "per_probe": per_probe,
        "ranking": ranking,
        "v0_over_true_time_avg_cpu": churn,
        "n_test_hours": int(test_mask.sum()),
        "n_test_blocks": int(len(blocks)),
    }


def r2_acceptability(ev: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered R2: a basis is acceptable iff B/T1 in [0.8, 1.25] on at least
    ceil(0.8 * n_evaluable) evaluable probes (4 of 5); probes with T1 < 0.5% are not evaluable;
    fewer than 3 evaluable probes -> inconclusive."""
    evaluable = [n for n, r in ev["per_probe"].items() if r["T1_evaluable"]]
    need = math.ceil(R2_REQUIRED_FRACTION * len(evaluable)) if evaluable else 0
    res: dict[str, Any] = {"evaluable_probes": evaluable, "n_required": need, "conclusive": len(evaluable) >= R2_MIN_EVALUABLE, "bases": {}}
    for bname in BASES:
        n_ok = 0
        logs = []
        for n in evaluable:
            r = ev["per_probe"][n]["bases"][bname]["ratio_to_T1"]
            if r is not None and R2_RATIO_MIN <= r <= R2_RATIO_MAX:
                n_ok += 1
            logs.append(abs(math.log(r)) if r is not None and r > 0 else float("inf"))
        res["bases"][bname] = {
            "n_ok": n_ok,
            "acceptable": bool(res["conclusive"] and n_ok >= need),
            "mean_abs_log_ratio": float(np.mean(logs)) if logs else None,
        }
    return res


def decide(r2: dict[str, Any], r1_passed: bool) -> dict[str, Any]:
    """Map results to the pre-registered conclusions (PREREG_COARSEN.md, result -> conclusion table)."""
    if not r2["conclusive"]:
        outcome = "inconclusive_too_few_evaluable_probes"
    else:
        acc = {b: r2["bases"][b]["acceptable"] for b in BASES}
        if not acc["T2"]:
            outcome = "hourly_averaging_itself_loses_information"
        elif acc["V3p_c"] and not acc["V0"]:
            outcome = "supports_v3p_as_primary_basis"
        elif acc["V3p_c"] and acc["V0"]:
            outcome = "no_difference_between_bases_on_pai20"
        else:
            outcome = "error_from_pi_borrowing_demote_central"
    finite = {b: v["mean_abs_log_ratio"] for b, v in r2["bases"].items() if v["mean_abs_log_ratio"] is not None and b not in ("T2", "V3p_c_pi052")}
    closest = min(finite, key=finite.get) if finite and r2["conclusive"] else None  # type: ignore[arg-type]
    return {
        "r2_outcome": outcome,
        "closest_basis_excluding_T2": closest,
        "v1_closest_note": "PAI20 only, not extrapolated to ASI26" if closest == "V1" else None,
        "r1_pi_gate_passed": bool(r1_passed),
        "v3p_central_reportable": bool(r1_passed),
        "r1_action_if_failed": "report only the [V3p-lo, V3p-hi] band; do not report V3p-central as a point estimate",
    }


# ============================================================================
# 7. PAI20 loading and the R0 regression gate
# ============================================================================

def load_pai20_intervals(derived_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Machine spec and instance intervals; same join and filters as
    run_pai_spot_lingjun_helios.py :124-149, plus instance / task identifiers."""
    import duckdb

    pai_der = Path(derived_root) / "pai20"
    need = ["pai_machine_spec", "pai_task_table", "pai_instance_table"]
    missing = [n for n in need if not (pai_der / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(
            f"missing PAI20 parquet under {pai_der}: {missing}. Run run_pai_spot_lingjun_helios.py first "
            "(it converts ~/traces/raw/pai20/*.tar.gz), or pass --derived-root."
        )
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
            TRY_CAST(t.start_time AS DOUBLE) AS task_submit_s,
            COALESCE(TRY_CAST(t.plan_cpu AS DOUBLE), 0.0) / 100.0 AS req_cpu,
            COALESCE(TRY_CAST(t.plan_mem AS DOUBLE), 0.0) AS req_mem,
            COALESCE(TRY_CAST(t.plan_gpu AS DOUBLE), 0.0) / 100.0 AS req_gpu,
            i.job_name AS job_name,
            i.task_name AS task_name,
            i.worker_name AS worker_name,
            t.gpu_type AS task_gpu_type
        FROM '{pai_der / "pai_instance_table.parquet"}' i
        JOIN '{pai_der / "pai_task_table.parquet"}' t
          ON i.job_name = t.job_name AND i.task_name = t.task_name
        WHERE i.machine IS NOT NULL AND i.machine != ''
          AND TRY_CAST(i.start_time AS DOUBLE) IS NOT NULL
    """).df()
    con.close()
    return mach, intervals


def closed_world(intervals: pd.DataFrame) -> pd.DataFrame:
    """Same censoring rule as the existing E1 (:163-164): drop rows without end, require end > start."""
    iv = intervals.dropna(subset=["end_s"]).copy()
    return iv[iv["end_s"] > iv["start_s"]]


def analysis_window(iv: pd.DataFrame) -> tuple[float, float]:
    """Active span exactly as :166-167."""
    return float(np.percentile(iv["start_s"], 5)), float(np.percentile(iv["end_s"], 95))


def replicate_e1_snapshot(mach: pd.DataFrame, intervals: pd.DataFrame) -> dict[str, Any]:
    """R0: reproduce the already-published PAI20 numbers with the new loader.

    Verbatim re-implementation of run_pai_spot_lingjun_helios.py :152-155 (instance count)
    and :166-228 (96 instantaneous snapshots, TEST blocks, host-share labels incl. memory).
    """
    valid_wait = (intervals["start_s"] - intervals["task_submit_s"]).dropna()
    n_instances = int((valid_wait >= 0).sum())
    iv = closed_world(intervals)
    t_min, t_max = analysis_window(iv)
    snap_times = np.linspace(t_min, t_max, 96)
    starts = iv["start_s"].to_numpy()
    ends = iv["end_s"].to_numpy()
    rows: list[dict[str, Any]] = []
    for s_idx, ts in enumerate(snap_times):
        block_id = int((ts - t_min) // (3 * 86400))
        if (block_id % 4) == 0:
            continue
        act = iv.loc[(starts <= ts) & (ends > ts)]
        occ = act.groupby("machine", as_index=False).agg(
            used_cpu=("req_cpu", "sum"), used_mem=("req_mem", "sum"), used_gpu=("req_gpu", "sum")
        )
        snap = mach.merge(occ, on="machine", how="left").fillna({"used_cpu": 0.0, "used_mem": 0.0, "used_gpu": 0.0})
        snap["free_cpu"] = np.maximum(0.0, snap["cap_cpu"] - snap["used_cpu"])
        snap["free_mem"] = np.maximum(0.0, snap["cap_mem"] - snap["used_mem"])
        snap["free_gpu"] = np.maximum(0.0, snap["cap_gpu"] - snap["used_gpu"])
        g_snap = snap[snap["cap_gpu"] > 0]
        for p_name, pg, pc, pm in PROBES:
            gpu_ok = np.floor(g_snap["free_gpu"].to_numpy()) >= pg
            cpu_ok = g_snap["free_cpu"].to_numpy() >= pc
            mem_ok = g_snap["free_mem"].to_numpy() >= pm
            rows.append({"snap_idx": s_idx, "probe": p_name, "cpu_only_short": float(np.mean((~cpu_ok) & gpu_ok & mem_ok))})
    df = pd.DataFrame(rows)
    by_probe = df.groupby("probe")["cpu_only_short"].mean().to_dict()
    got = float(by_probe.get("4G_48C", float("nan")))
    ok_n = n_instances == R0_EXPECTED_N_INSTANCES
    ok_s = abs(got - R0_EXPECTED_CPU_ONLY_SHORT_4G48C) <= R0_TOL
    return {
        "n_instances": n_instances,
        "n_instances_expected": R0_EXPECTED_N_INSTANCES,
        "n_closed_world_intervals": int(len(iv)),
        "n_test_snapshots": int(df["snap_idx"].nunique()),
        "cpu_only_short_host_share_by_probe": {k: float(v) for k, v in by_probe.items()},
        "cpu_only_short_4G48C_expected": R0_EXPECTED_CPU_ONLY_SHORT_4G48C,
        "tolerance": R0_TOL,
        "passed": bool(ok_n and ok_s),
    }


def build_hour_grid(t_min: float, t_max: float) -> dict[str, Any]:
    """Whole hours inside [t_min, t_max]; 3-day blocks as :189-190 (block % 4 == 0 -> TRAIN)."""
    h0 = int(math.ceil(t_min / HOUR))
    h1 = int(math.floor(t_max / HOUR))
    n_hours = h1 - h0
    if n_hours < 4:
        raise ValueError(f"analysis window too short: {n_hours} hours")
    hour_start = (h0 + np.arange(n_hours)) * HOUR
    block = np.floor((hour_start - t_min) / (3 * 86400)).astype(np.int64)
    test = (block % 4) != 0
    return {
        "h0": h0,
        "n_hours": n_hours,
        "hour_block": block,
        "test_mask": test,
        "hour_split": np.where(test, "test", "train"),
    }


# ============================================================================
# 8. Driver
# ============================================================================

def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run_coarsening_validation(mach: pd.DataFrame, intervals: pd.DataFrame, chunk_hosts: int = 256) -> tuple[dict[str, Any], pd.DataFrame]:
    """Everything after loading: returns (payload, boundary-presence table)."""
    iv = closed_world(intervals)
    t_min, t_max = analysis_window(iv)
    grid = build_hour_grid(t_min, t_max)
    h0, n_hours = grid["h0"], grid["n_hours"]

    if mach["machine"].duplicated().any():
        raise ValueError("duplicate machine ids in pai_machine_spec")
    gpu_hosts = mach[mach["cap_gpu"] > 0].reset_index(drop=True)
    if gpu_hosts[["cap_cpu", "cap_gpu", "cap_mem"]].isna().any().any():
        raise ValueError("NaN capacity on a GPU host; refusing to guess")
    cap_cpu = gpu_hosts["cap_cpu"].to_numpy(dtype=np.float64)
    cap_gpu = gpu_hosts["cap_gpu"].to_numpy(dtype=np.float64)
    cap_mem = gpu_hosts["cap_mem"].to_numpy(dtype=np.float64)

    start_all = iv["start_s"].to_numpy(dtype=np.float64)
    end_all = iv["end_s"].to_numpy(dtype=np.float64)
    req_cpu_all = iv["req_cpu"].to_numpy(dtype=np.float64)
    req_gpu_all = iv["req_gpu"].to_numpy(dtype=np.float64)
    is_gpu_all = req_gpu_all > 0

    m_idx_all = pd.Index(gpu_hosts["machine"]).get_indexer(iv["machine"])
    on_gpu_host = m_idx_all >= 0
    m_idx = m_idx_all[on_gpu_host].astype(np.int64)
    s, e = start_all[on_gpu_host], end_all[on_gpu_host]
    cpu_c, cpu_resid = to_centi(req_cpu_all[on_gpu_host])
    gpu_c, gpu_resid = to_centi(req_gpu_all[on_gpu_host])
    mem = iv["req_mem"].to_numpy(dtype=np.float64)[on_gpu_host]

    # --- pi: boundary-hour presence (all instances on any machine) and the ASI-style estimator
    bp = boundary_presence(start_all, end_all, req_cpu_all, is_gpu_all, h0, n_hours, grid["hour_split"])
    gate = pi_gate(bp, split="train")
    pi_train = estimate_pi_hat_asi_style(start_all, end_all, req_gpu_all, h0, n_hours, ~grid["test_mask"])
    pi_hat = pi_train["pi_hat"]
    if math.isnan(pi_hat):
        raise ValueError("no boundary GPU rows with g >= 1 on TRAIN hours; pi_hat undefined")
    bp_gpu_hosts = boundary_presence(s, e, req_cpu_all[on_gpu_host], is_gpu_all[on_gpu_host], h0, n_hours, grid["hour_split"])
    pi_block = {
        "pi_hat_asi_style_train": pi_hat,
        "pi_hat_asi_style_train_n_hours": pi_train["n_hours_used"],
        "pi_hat_asi_style_train_n_rows": pi_train["n_rows"],
        "pi_hat_asi_style_test": estimate_pi_hat_asi_style(start_all, end_all, req_gpu_all, h0, n_hours, grid["test_mask"])["pi_hat"],
        "true_cpu_only_boundary_presence_train_all_hosts": pooled_presence(bp, "train", False),
        "true_cpu_only_boundary_presence_train_gpu_hosts": pooled_presence(bp_gpu_hosts, "train", False),
        "true_gpu_boundary_presence_train_all_hosts": pooled_presence(bp, "train", True),
        "asi_borrowed_constant": ASI_BORROWED_PI,
        "note": "V3p-central multiplies CPU-only boundary cores by pi, so the CPU-weighted CPU-only value on GPU hosts is the quantity pi stands in for",
    }

    # --- coarsen and sweep
    coarse = coarsen_to_host_hour(m_idx, s, e, cpu_c, gpu_c, len(gpu_hosts), h0, n_hours)
    truth = sweep_truth(m_idx, s, e, cpu_c, gpu_c, mem, cap_cpu, cap_gpu, cap_mem, h0, n_hours, PROBES, chunk_hosts)

    consistency = {
        "max_abs_cpu_tavg_diff_sweep_vs_coarsen": float(np.max(np.abs(truth["cpu_tavg"] - coarse["cpu_tavg"]))),
        "max_abs_gpu_tavg_diff_sweep_vs_coarsen": float(np.max(np.abs(truth["gpu_tavg"] - coarse["used_gpu_h"]))),
        "n_host_hours_violating_lo_le_tavg_le_hi_le_v0": int(np.sum(
            (v3p_cpu(coarse, 0.0) > coarse["cpu_tavg"] + 1e-6)
            | (coarse["cpu_tavg"] > v3p_cpu(coarse, 1.0) + 1e-6)
            | (v3p_cpu(coarse, 1.0) > coarse["cpu_v0"] + 1e-6)
        )),
        "centi_rounding_max_residual_cpu": cpu_resid,
        "centi_rounding_max_residual_gpu": gpu_resid,
    }
    if consistency["max_abs_cpu_tavg_diff_sweep_vs_coarsen"] > 1e-6 or consistency["max_abs_gpu_tavg_diff_sweep_vs_coarsen"] > 1e-6:
        raise RuntimeError(f"sweep and coarsening disagree on time-averaged occupancy: {consistency}")
    if consistency["n_host_hours_violating_lo_le_tavg_le_hi_le_v0"]:
        raise RuntimeError(f"construction invariant lo <= T2 <= hi <= V0 violated: {consistency}")

    test = grid["test_mask"]
    ev_all = evaluate(truth, coarse, cap_gpu, cap_cpu, pi_hat, grid["hour_block"], test, PROBES)
    ev_rows = evaluate(truth, coarse, cap_gpu, cap_cpu, pi_hat, grid["hour_block"], test, PROBES, row_mask=coarse["n_rows"] > 0)
    r2 = r2_acceptability(ev_all)
    decision = decide(r2, gate["passed"])
    r2_rows = r2_acceptability(ev_rows)

    host_share_mem = {
        name: float(truth["host_frac_mem"][name][:, test].sum() / (len(gpu_hosts) * int(test.sum())))
        for name, *_ in PROBES
    }

    payload = {
        "dataset": "pai20",
        "experiment": "E1c-coarsening-validation",
        "provenance": "observed intervals -> reconstructed hourly table; post-freeze descriptive supplement",
        "prereg": "PREREG_COARSEN.md",
        "window": {
            "t_min_s": t_min,
            "t_max_s": t_max,
            "h0": h0,
            "n_hours": n_hours,
            "n_train_hours": int((~test).sum()),
            "n_test_hours": int(test.sum()),
            "n_test_blocks": int(len(np.unique(grid["hour_block"][test]))),
            "block_rule": "3-day blocks from t_min; block % 4 == 0 -> TRAIN (run_pai_spot_lingjun_helios.py :189-190)",
        },
        "population": {
            "n_closed_world_intervals": int(len(iv)),
            "n_intervals_on_gpu_hosts": int(on_gpu_host.sum()),
            "n_gpu_hosts": int(len(gpu_hosts)),
            "n_cpu_only_instances_on_gpu_hosts": int((~is_gpu_all[on_gpu_host]).sum()),
            "n_gpu_instances_on_gpu_hosts": int(is_gpu_all[on_gpu_host].sum()),
        },
        "dimensions": "GPU and CPU only (ASI26 has no host memory); memory appears only in T1_share_mem_ok",
        "pi": pi_block,
        "pi_external_validity_gate": gate,
        "consistency": consistency,
        "truth_host_share_cpu_only_short_incl_mem_test": host_share_mem,
        "evaluation_all_gpu_hosts": ev_all,
        "evaluation_hosts_with_pod_rows": ev_rows,
        "r2": r2,
        "r2_hosts_with_pod_rows_sensitivity": r2_rows,
        "decision": decision,
        "unsupported": {"O_HP": "PAI20 has no priority column", "lingjun23": "not run; the pi gate is partial (3 of 6 checks)"},
    }
    return _jsonable(payload), bp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived-root", type=Path, default=Path.home() / "traces/derived")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "research/results/multitrace")
    ap.add_argument("--skip-r0", action="store_true", help="skip the regression gate (result is then flagged r0_skipped)")
    ap.add_argument("--chunk-hosts", type=int, default=256)
    args = ap.parse_args()

    # Imported lazily: the existing runner pulls in ortools; the pure functions above do not need it.
    from run_pai_spot_lingjun_helios import apply_determinism, save_experiment_output

    apply_determinism()
    t0 = time.monotonic()
    mach, intervals = load_pai20_intervals(args.derived_root)
    print(f"[E1c] loaded {len(intervals)} instance rows, {len(mach)} machines in {time.monotonic() - t0:.1f}s", flush=True)

    if args.skip_r0:
        r0: dict[str, Any] = {"skipped": True, "passed": None}
        print("[E1c] R0 regression gate SKIPPED (--skip-r0)", flush=True)
    else:
        r0 = replicate_e1_snapshot(mach, intervals)
        print(f"[E1c] R0: {json.dumps(_jsonable(r0))}", flush=True)
        if not r0["passed"]:
            print("[E1c] R0 regression gate FAILED: no new numbers are written (PREREG_COARSEN.md R0).", file=sys.stderr, flush=True)
            sys.exit(3)

    payload, bp = run_coarsening_validation(mach, intervals, chunk_hosts=args.chunk_hosts)
    payload["r0_regression_gate"] = _jsonable(r0)
    payload["r0_skipped"] = bool(args.skip_r0)
    prereg = Path(__file__).resolve().parents[2] / "PREREG_COARSEN.md"
    payload["prereg_sha256"] = hashlib.sha256(prereg.read_bytes()).hexdigest() if prereg.exists() else None
    payload["elapsed_s"] = round(time.monotonic() - t0, 2)

    c48 = payload["evaluation_all_gpu_hosts"]["per_probe"]["4G_48C"]
    out_dir = save_experiment_output(
        args.results_root, "pai20", "E1c", "test", "coarsening-validation", payload,
        [
            {"name": "t1_cpu_only_blocked_idle_gpu_share_4G48C", "value": c48["T1_share"], "unit": "1", "provenance": "observed+derived"},
            {"name": "v3p_central_ratio_to_truth_4G48C", "value": c48["bases"]["V3p_c"]["ratio_to_T1"], "unit": "1", "provenance": "reconstructed+estimated"},
            {"name": "pi_hat_asi_style_train", "value": payload["pi"]["pi_hat_asi_style_train"], "unit": "1", "provenance": "observed+derived"},
        ],
    )
    bp.to_csv(out_dir / "pai20_boundary_presence.csv", index=False)
    (out_dir / "pi_external_validity.json").write_text(json.dumps(payload["pi_external_validity_gate"], indent=2) + "\n", encoding="utf-8")
    print(f"[E1c] pi gate passed={payload['pi_external_validity_gate']['passed']} | decision={payload['decision']['r2_outcome']}", flush=True)
    print(f"[E1c] coarsening validation complete in {payload['elapsed_s']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
