"""Shapley-style multi-constraint attribution of stranded idle GPUs (pure numpy).

Players are scheduling constraints.  A coalition R is the set of constraints that
are *relaxed*; v(R) is the number of idle GPUs a probe can use once the constraints
in R are ignored.  See PREREG_SHAPLEY.md for the pre-registered definitions.

Players
    G  whole-card count / card granularity
    C  CPU
    M  host memory
    T  GPU model pinning
    P  low-priority occupancy (relaxed = only HP occupancy counts)
    A  ASW switch boundary (gang probes only)

Coalition values are stored as a float array of length 2**d indexed by bitmask:
bit i set  <=>  players[i] is relaxed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ALL_PLAYERS: tuple[str, ...] = ("G", "C", "M", "T", "P", "A")


@dataclass(frozen=True)
class Probe:
    """A probe pod archetype.

    gpu    GPUs per copy (g).  For gang probes this is the per-unit GPU count (1).
    cpu    CPU cores per copy (c).  For gang probes: cores per GPU.
    mem    memory per copy; None = memory is not part of the probe.
    model  required GPU model; None = any model.
    gang   gang size N in GPUs; None = ordinary single-host probe.
    """

    gpu: float
    cpu: float
    mem: float | None = None
    model: str | None = None
    gang: int | None = None


# --------------------------------------------------------------------------- bitmask helpers
def mask_of(players: Sequence[str], subset: Iterable[str]) -> int:
    idx = {p: i for i, p in enumerate(players)}
    m = 0
    for p in subset:
        m |= 1 << idx[p]
    return m


def subset_of(players: Sequence[str], mask: int) -> tuple[str, ...]:
    return tuple(p for i, p in enumerate(players) if mask & (1 << i))


def _n_players(values: np.ndarray) -> int:
    n = int(values.shape[0])
    d = n.bit_length() - 1
    if n < 1 or (1 << d) != n:
        raise ValueError(f"coalition array length must be a power of two, got {n}")
    return d


def _validate_players(players: Sequence[str]) -> None:
    if len(set(players)) != len(players):
        raise ValueError(f"duplicate players: {players}")
    bad = [p for p in players if p not in ALL_PLAYERS]
    if bad:
        raise ValueError(f"unknown players {bad}; allowed {ALL_PLAYERS}")


# --------------------------------------------------------------------------- characteristic function
def relaxed_usable(
    state: Mapping[str, Any],
    probe: Probe,
    R: Iterable[str],
    k_cap: float | None = None,
) -> np.ndarray:
    """Per-host idle GPUs usable by `probe` when the constraints in `R` are relaxed.

    state keys (arrays of equal length, one entry per host):
        idle_gpu, free_cpu                 occupancy counted over all priorities
        idle_gpu_hp, free_cpu_hp           occupancy counted over HP only (needed iff P in R)
        free_mem, free_mem_hp              optional
        model                              optional (needed iff probe.model is set)

    Relaxations
        P in R   use the *_hp arrays (non-HP occupancy removed)
        C in R   CPU copies k_C = +inf            else floor(free_cpu / c)
        M in R   memory copies k_M = +inf         else floor(free_mem / m)
        G in R   u = min(I, g * min(k_C, k_M))    else g * min(floor(I / g), k_C, k_M)
                 (bounded by the host's own idle GPUs I, never infinite)
        T in R   every host is eligible           else only hosts whose model == probe.model
        A        handled in coalition_total (grouping of gang probes)

    k_cap caps the number of copies per host (k_cap=1 is the single-copy game that
    matches the weights of the official ASI script; None = no cap).
    """
    Rs = frozenset(R)
    use_hp = "P" in Rs
    if use_hp and ("idle_gpu_hp" not in state or "free_cpu_hp" not in state):
        raise KeyError("P relaxed but state lacks idle_gpu_hp / free_cpu_hp")
    idle = np.maximum(np.asarray(state["idle_gpu_hp" if use_hp else "idle_gpu"], dtype=float), 0.0)
    fcpu = np.maximum(np.asarray(state["free_cpu_hp" if use_hp else "free_cpu"], dtype=float), 0.0)
    g = float(probe.gpu)
    if g <= 0:
        raise ValueError("probe.gpu must be positive")

    k_host: Any = np.full(idle.shape, np.inf)
    if "C" not in Rs and probe.cpu and probe.cpu > 0:
        k_host = np.minimum(k_host, np.floor(fcpu / float(probe.cpu)))
    if "M" not in Rs and probe.mem is not None and probe.mem > 0:
        key = "free_mem_hp" if (use_hp and "free_mem_hp" in state) else "free_mem"
        if key not in state:
            raise KeyError("probe has a memory request but state lacks free_mem")
        fmem = np.maximum(np.asarray(state[key], dtype=float), 0.0)
        k_host = np.minimum(k_host, np.floor(fmem / float(probe.mem)))
    if k_cap is not None and np.isfinite(k_cap):
        k_host = np.minimum(k_host, float(k_cap))

    if "G" in Rs:
        u = np.minimum(idle, g * k_host)
    else:
        u = g * np.minimum(np.floor(idle / g), k_host)

    if "T" not in Rs and probe.model is not None:
        if "model" not in state:
            raise KeyError("probe pins a GPU model but state lacks 'model'")
        u = np.where(np.asarray(state["model"]) == probe.model, u, 0.0)
    return u


def _group_sum(keys: np.ndarray, u: np.ndarray) -> np.ndarray:
    _, inv = np.unique(np.asarray(keys), return_inverse=True)
    return np.bincount(inv.ravel(), weights=u)


def coalition_total(
    state: Mapping[str, Any],
    probe: Probe,
    R: Iterable[str],
    k_cap: float | None = None,
) -> float:
    """v(R): total usable GPUs.  Gang probes round to whole gangs per group:
    A relaxed -> groups = state['gang_across'] (e.g. hour x cluster);
    otherwise  -> groups = state['gang_within'] (e.g. hour x cluster x ASW).
    The whole-gang rounding is kept in every coalition."""
    Rs = frozenset(R)
    u = relaxed_usable(state, probe, Rs, k_cap=k_cap)
    if probe.gang is None:
        return float(u.sum())
    n = float(probe.gang)
    key = "gang_across" if "A" in Rs else "gang_within"
    if key not in state:
        raise KeyError(f"gang probe needs state['{key}']")
    sums = _group_sum(state[key], u)
    return float(n * np.floor(sums / n).sum())


def _check_coalition_inputs(state: Mapping[str, Any], probe: Probe, players: Sequence[str]) -> None:
    _validate_players(players)
    if "A" in players and probe.gang is None:
        raise ValueError("player A requires a gang probe")
    if "T" in players and probe.model is None:
        raise ValueError("player T requires probe.model")
    if "M" in players and probe.mem is None:
        raise ValueError("player M requires probe.mem")
    if "P" in players:
        for k_all, k_hp in (("idle_gpu", "idle_gpu_hp"), ("free_cpu", "free_cpu_hp")):
            a = np.maximum(np.asarray(state[k_all], dtype=float), 0.0)
            h = np.maximum(np.asarray(state[k_hp], dtype=float), 0.0)
            if np.any(h < a - 1e-9):
                raise ValueError(f"{k_hp} must be >= {k_all} on every host (HP occupancy <= total occupancy)")
    if probe.gang is not None and "gang_across" in state and "gang_within" in state:
        if not is_nested(state["gang_within"], state["gang_across"]):
            raise ValueError("gang_within must refine gang_across (each ASW group inside one cluster group)")


def is_nested(fine: Any, coarse: Any) -> bool:
    """True iff every `fine` group lies inside exactly one `coarse` group."""
    _, fi = np.unique(np.asarray(fine), return_inverse=True)
    _, ci = np.unique(np.asarray(coarse), return_inverse=True)
    fi = fi.ravel()
    ci = ci.ravel()
    if fi.size == 0:
        return True
    lo = np.full(fi.max() + 1, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(fi.max() + 1, -1, dtype=np.int64)
    np.minimum.at(lo, fi, ci)
    np.maximum.at(hi, fi, ci)
    return bool(np.all(lo == hi))


def coalition_values(
    state: Mapping[str, Any],
    probe: Probe,
    players: Sequence[str],
    k_cap: float | None = None,
) -> np.ndarray:
    """All 2**d coalition totals, indexed by bitmask over `players`.
    Constraints that are not listed in `players` stay enforced in every coalition."""
    _check_coalition_inputs(state, probe, players)
    d = len(players)
    out = np.empty(1 << d, dtype=float)
    for m in range(1 << d):
        out[m] = coalition_total(state, probe, subset_of(players, m), k_cap=k_cap)
    return out


def coalition_values_per_host(
    state: Mapping[str, Any],
    probe: Probe,
    players: Sequence[str],
    k_cap: float | None = None,
) -> np.ndarray:
    """Shape (2**d, n_hosts).  Only for non-gang probes, where the game is host-additive."""
    if probe.gang is not None:
        raise ValueError("gang probes are not host-additive")
    _check_coalition_inputs(state, probe, players)
    d = len(players)
    rows = [relaxed_usable(state, probe, subset_of(players, m), k_cap=k_cap) for m in range(1 << d)]
    return np.stack(rows, axis=0)


# --------------------------------------------------------------------------- game-theoretic summaries
def shapley(values: Any) -> np.ndarray:
    """Exact Shapley values from the full coalition table.
    `values` has shape (2**d, ...); the result has shape (d, ...)."""
    v = np.asarray(values, dtype=float)
    d = _n_players(v)
    n = 1 << d
    fd = math.factorial(d)
    phi = np.zeros((d,) + v.shape[1:], dtype=float)
    for i in range(d):
        bit = 1 << i
        for s_mask in range(n):
            if s_mask & bit:
                continue
            s = bin(s_mask).count("1")
            w = math.factorial(s) * math.factorial(d - s - 1) / fd
            phi[i] += w * (v[s_mask | bit] - v[s_mask])
    return phi


def waterfall(values: Any, order: Sequence[Any], players: Sequence[str] | None = None) -> np.ndarray:
    """Marginal contribution of each player when constraints are relaxed in `order`
    (first element is relaxed first).  `order` holds player indices, or names if
    `players` is given.  Result is indexed by player position, shape (d, ...)."""
    v = np.asarray(values, dtype=float)
    d = _n_players(v)
    if players is not None:
        idx = {p: i for i, p in enumerate(players)}
        order_idx = [idx[o] for o in order]
    else:
        order_idx = [int(o) for o in order]
    if sorted(order_idx) != list(range(d)):
        raise ValueError(f"order must be a permutation of the {d} players")
    out = np.zeros((d,) + v.shape[1:], dtype=float)
    m = 0
    for i in order_idx:
        nxt = m | (1 << i)
        out[i] = v[nxt] - v[m]
        m = nxt
    return out


def order_band(values: Any) -> dict[str, np.ndarray]:
    """Min / max marginal of each player over all d! relaxation orders.

    Every coalition S not containing i is the prefix of some order, so the extrema
    over orders equal the extrema over S of v(S u {i}) - v(S).  Returns lo, hi
    (shape (d,)) and the prefix masks lo_mask / hi_mask that attain them."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1:
        raise ValueError("order_band expects a 1-D coalition array")
    d = _n_players(v)
    lo = np.full(d, np.inf)
    hi = np.full(d, -np.inf)
    lo_mask = np.zeros(d, dtype=np.int64)
    hi_mask = np.zeros(d, dtype=np.int64)
    for i in range(d):
        bit = 1 << i
        for s_mask in range(1 << d):
            if s_mask & bit:
                continue
            mg = v[s_mask | bit] - v[s_mask]
            if mg < lo[i]:
                lo[i], lo_mask[i] = mg, s_mask
            if mg > hi[i]:
                hi[i], hi_mask[i] = mg, s_mask
    return {"lo": lo, "hi": hi, "lo_mask": lo_mask, "hi_mask": hi_mask}


def harsanyi(values: Any) -> np.ndarray:
    """Harsanyi dividends (Moebius transform): div(S) = sum_{T subset S} (-1)^{|S|-|T|} v(T).
    The dividend of {G, C} is the 'both short' interaction term."""
    a = np.array(values, dtype=float, copy=True)
    d = _n_players(a)
    for i in range(d):
        bit = 1 << i
        for s_mask in range(1 << d):
            if s_mask & bit:
                a[s_mask] -= a[s_mask ^ bit]
    return a


def trapped(values: Any) -> np.ndarray:
    """v(all relaxed) - v(nothing relaxed): the quantity that Shapley splits."""
    v = np.asarray(values, dtype=float)
    return v[-1] - v[0]


def check_efficiency(phi: Any, values: Any) -> float:
    """Relative efficiency residual |sum(phi) - (v(N) - v(0))| / max(1, |v(N) - v(0)|)."""
    p = np.asarray(phi, dtype=float)
    t = trapped(values)
    res = np.abs(p.sum(axis=0) - t) / np.maximum(1.0, np.abs(t))
    return float(np.max(res))


def check_monotone(values: Any, rtol: float = 1e-9) -> int:
    """Number of (S, i) pairs with v(S u {i}) < v(S) beyond tolerance (must be 0)."""
    v = np.asarray(values, dtype=float)
    d = _n_players(v)
    scale = np.maximum(1.0, np.max(np.abs(v), axis=0))
    bad = 0
    for i in range(d):
        bit = 1 << i
        for s_mask in range(1 << d):
            if s_mask & bit:
                continue
            bad += int(np.sum((v[s_mask | bit] - v[s_mask]) < -rtol * scale))
    return bad


def shares(phi: Any, values: Any) -> np.ndarray:
    """phi as a fraction of the trapped total (NaN-free: zeros when nothing is trapped)."""
    p = np.asarray(phi, dtype=float)
    t = trapped(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(t) > 0, p / t, 0.0)
    return out


def summarize(values: Any, players: Sequence[str]) -> dict[str, Any]:
    """JSON-ready summary of one coalition table."""
    v = np.asarray(values, dtype=float)
    d = _n_players(v)
    if d != len(players):
        raise ValueError("players do not match coalition table size")
    phi = shapley(v)
    band = order_band(v)
    div = harsanyi(v)
    t = float(trapped(v))
    den = t if abs(t) > 0 else float("nan")
    return {
        "players": list(players),
        "v_none_relaxed": float(v[0]),
        "v_all_relaxed": float(v[-1]),
        "trapped": t,
        "coalition_values": {"+".join(subset_of(players, m)) or "none": float(v[m]) for m in range(1 << d)},
        "shapley": {p: float(phi[i]) for i, p in enumerate(players)},
        "shapley_share": {p: (float(phi[i] / den) if den == den else 0.0) for i, p in enumerate(players)},
        "band_lo": {p: float(band["lo"][i]) for i, p in enumerate(players)},
        "band_hi": {p: float(band["hi"][i]) for i, p in enumerate(players)},
        "band_lo_share": {p: (float(band["lo"][i] / den) if den == den else 0.0) for i, p in enumerate(players)},
        "band_hi_share": {p: (float(band["hi"][i] / den) if den == den else 0.0) for i, p in enumerate(players)},
        "band_lo_prefix": {p: "+".join(subset_of(players, int(band["lo_mask"][i]))) or "none" for i, p in enumerate(players)},
        "band_hi_prefix": {p: "+".join(subset_of(players, int(band["hi_mask"][i]))) or "none" for i, p in enumerate(players)},
        "harsanyi": {"+".join(subset_of(players, m)): float(div[m]) for m in range(1, 1 << d)},
        "efficiency_residual_rel": check_efficiency(phi, v),
        "monotone_violations": check_monotone(v),
    }
