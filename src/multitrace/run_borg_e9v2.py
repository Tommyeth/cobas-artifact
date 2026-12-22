"""Borg19 E9v2: contended two-dimensional (CPU x memory) placement replay on all eight cells
(`src/multitrace/run_borg_e9v2.py`). Pre-registration: PREREG_BORG_E9V2.md. Written before any E9v2 run.

Replaces the frozen E9e replay (`run_borg_e9.py`), which used the first 400 machines and the first 8,000 sampled
arrivals of each cell at one capacity setting and left five of eight cells without a single rejection.

What is replayed: the running intervals Borg actually executed. Every SCHEDULE event of a sampled task instance opens
an interval that lasts until the instance's next end event. A window replays all intervals that overlap it: those
already running at the window start enter at the start, the others at their observed start time. A task that does not
fit anywhere on arrival is rejected and dropped (no queue, no priorities, no preemption).

How contention is set: machines are a seeded random sample of the cell; their number is the smallest that brings the
time-averaged offered demand on the binding dimension to `load` x capacity (load 0.8, 1.0, 1.2).

Steps (each resumable):
  extract   one DuckDB pass per cell over all instance_events shards -> intervals parquet (no policy involved)
  replay    5 policies x 3 loads x 4 windows per cell
  analyze   per-cell contrasts, exact sign-flip Wilcoxon across the 8 cells, Holm
"""
from __future__ import annotations

import argparse
import heapq
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "report"))

CELLS = ["cell_a", "cell_b", "cell_c", "cell_d", "cell_e", "cell_f", "cell_g", "cell_h"]
POLICIES = ["BestFit-2D", "Tetris-2D", "FGD-2D", "CoBAS-2D-k1", "CoBAS-2D-k16"]
LOADS = [0.8, 1.0, 1.2]
PRIMARY_LOAD = 1.0
DAY_US = 86_400_000_000
TRACE_START_US = 600_000_000
WINDOW_START_DAYS = [2, 9, 16, 23]
WINDOW_LEN_US = DAY_US
SAMPLE_MOD = 1000
EXTRACT_KEEP = 20                      # extraction keeps sample keys < 20, i.e. 2% of task instances
THIN_LADDER = [20, 10, 5, 2, 1]
MAX_EVENTS_PER_WINDOW = 200_000
MIN_MACHINES = 30
SEED_BASE = 20261128
PRIOR_REFRESH = 250
GAP_EVERY = 500
DEFAULT_PROBES = [(0.02, 0.02, 0.5), (0.08, 0.08, 0.3), (0.20, 0.20, 0.2)]
PRIOR_QS = [0.15, 0.35, 0.55, 0.75, 0.90, 0.97]
CONTRASTS = [
    ("B-P", "CoBAS-2D-k16", "FGD-2D", "primary: capped multi-copy vs single-copy fragmentation score"),
    ("B-K1", "CoBAS-2D-k16", "BestFit-2D", "key secondary"),
    ("B-K2", "CoBAS-2D-k16", "Tetris-2D", "key secondary"),
    ("B-K3", "CoBAS-2D-k16", "CoBAS-2D-k1", "depth ablation, reported only"),
]
HOLM_FAMILY = ["B-P", "B-K1", "B-K2"]
ALPHA = 0.05


def sample_key_sql() -> str:
    return f"(((collection_id % 1000003) * 7919 + instance_index * 104729) % {SAMPLE_MOD})"


def sample_key(collection_id: np.ndarray, instance_index: np.ndarray) -> np.ndarray:
    return ((collection_id.astype(np.int64) % 1000003) * 7919 + instance_index.astype(np.int64) * 104729) % SAMPLE_MOD


def window_bounds(w: int) -> tuple[int, int]:
    t0 = TRACE_START_US + WINDOW_START_DAYS[w] * DAY_US
    return t0, t0 + WINDOW_LEN_US


# ---------------------------------------------------------------------------------------------
# extraction (no policy)
# ---------------------------------------------------------------------------------------------
def intervals_sql(i_glob: list[str], t_last: int) -> str:
    """Running intervals of sampled top-level instances. Borg v3 event types: SCHEDULE=3; EVICT=4, FAIL=5, FINISH=6,
    KILL=7, LOST=8 end a run. At equal timestamps end events sort before SCHEDULE."""
    return f"""
        WITH ev AS (
            SELECT collection_id, instance_index, time, type,
                   resource_request.cpus AS c, resource_request.memory AS m
            FROM read_parquet({i_glob})
            WHERE type IN (3, 4, 5, 6, 7, 8)
              AND time >= 0 AND time < {t_last}
              AND (alloc_collection_id IS NULL OR alloc_collection_id = 0)
              AND {sample_key_sql()} < {EXTRACT_KEEP}
        ),
        seq AS (
            SELECT *, LEAD(time) OVER (PARTITION BY collection_id, instance_index
                                       ORDER BY time, CASE WHEN type = 3 THEN 1 ELSE 0 END) AS t_next
            FROM ev
        )
        SELECT collection_id, instance_index, time AS t_start, t_next AS t_end, c AS req_cpu, m AS req_mem
        FROM seq
        WHERE type = 3 AND c > 0 AND m > 0 AND (t_next IS NULL OR t_next > time)
        ORDER BY t_start, collection_id, instance_index
    """


MACHINES_SQL = """
    SELECT machine_id, ARG_MAX(capacity.cpus, time) AS cap_cpu, ARG_MAX(capacity.memory, time) AS cap_mem
    FROM read_parquet({m_glob})
    WHERE machine_id > 0 AND capacity IS NOT NULL AND capacity.cpus > 0 AND capacity.memory > 0
    GROUP BY machine_id ORDER BY machine_id
"""


def extract_cell(raw_root: Path, out_dir: Path, cell: str, tmp_duckdb: Path, threads: int, mem_gb: int) -> dict[str, Any]:
    import duckdb

    done = out_dir / f"{cell}.extract.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.monotonic()
    c_dir = raw_root / "borg19" / cell
    i_glob = [str(p) for p in sorted(c_dir.glob("instance_events-*.parquet.gz"))]
    m_glob = [str(p) for p in sorted(c_dir.glob("machine_events-*.parquet.gz"))]
    tmp_duckdb.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads={threads}; SET memory_limit='{mem_gb}GB'; SET temp_directory='{tmp_duckdb}';")
    t_last = window_bounds(len(WINDOW_START_DAYS) - 1)[1]
    iv = con.execute(intervals_sql(i_glob, t_last)).df()
    mach = con.execute(MACHINES_SQL.format(m_glob=m_glob)).df()
    con.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(out_dir / f"{cell}.intervals.parquet", index=False)
    mach.to_parquet(out_dir / f"{cell}.machines.parquet", index=False)
    info = {"cell": cell, "n_instance_event_shards": len(i_glob), "n_intervals_sampled": int(len(iv)), "n_machines": int(len(mach)),
            "extract_keep_per_mille": EXTRACT_KEEP, "elapsed_s": round(time.monotonic() - t0, 1)}
    done.write_text(json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------------------------------------
# window construction
# ---------------------------------------------------------------------------------------------
def window_stream(iv: pd.DataFrame, w: int, keep: int) -> pd.DataFrame:
    """Replay stream of one window: intervals overlapping [t0, t1), clamped to the window, thinned to `keep` per mille.
    Order: running-at-start tasks first (by observed start), then arrivals by time."""
    t0, t1 = window_bounds(w)
    ts = iv["t_start"].to_numpy(dtype=np.int64)
    te = iv["t_end"].astype("float64").to_numpy()                    # NaN = still running at the extraction horizon
    te = np.where(np.isnan(te), np.inf, te)
    key = sample_key(iv["collection_id"].to_numpy(), iv["instance_index"].to_numpy())
    m = (ts < t1) & (te > t0) & (key < keep)
    s = iv.loc[m, ["collection_id", "instance_index", "t_start", "req_cpu", "req_mem"]].copy()
    s["orig_start"] = ts[m]
    s["t_in"] = np.maximum(ts[m], t0)
    s["t_out"] = np.minimum(te[m], float(t1))
    s = s.sort_values(["t_in", "orig_start", "collection_id", "instance_index"], kind="mergesort").reset_index(drop=True)
    return s[["t_in", "t_out", "req_cpu", "req_mem"]]


def choose_keep(iv: pd.DataFrame) -> tuple[int, list[int]]:
    """Largest ladder rate for which every window has at most MAX_EVENTS_PER_WINDOW replay events."""
    for keep in THIN_LADDER:
        counts = [len(window_stream(iv, w, keep)) for w in range(len(WINDOW_START_DAYS))]
        if max(counts) <= MAX_EVENTS_PER_WINDOW:
            return keep, counts
    return THIN_LADDER[-1], counts


def offered(stream: pd.DataFrame) -> dict[str, float]:
    h = (stream["t_out"].to_numpy(dtype=float) - stream["t_in"].to_numpy(dtype=float)) / 3.6e9
    return {"cpu_h": float(np.sum(stream["req_cpu"].to_numpy() * h)), "mem_h": float(np.sum(stream["req_mem"].to_numpy() * h))}


def choose_machines(mach: pd.DataFrame, stream: pd.DataFrame, load: float, seed: int) -> np.ndarray:
    """Indices (into `mach`) of the machine sample: the shortest prefix of a seeded shuffle whose capacity brings the
    time-averaged offered demand to at most `load` x capacity in both dimensions (so it equals `load` on the binding one)."""
    off = offered(stream)
    win_h = WINDOW_LEN_US / 3.6e9
    need_c, need_m = off["cpu_h"] / win_h / load, off["mem_h"] / win_h / load
    order = np.random.default_rng(seed).permutation(len(mach))
    cc = np.cumsum(mach["cap_cpu"].to_numpy(dtype=float)[order])
    cm = np.cumsum(mach["cap_mem"].to_numpy(dtype=float)[order])
    ok = np.flatnonzero((cc >= need_c) & (cm >= need_m))
    n = int(ok[0]) + 1 if len(ok) else len(mach)
    return order[:n]


# ---------------------------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------------------------
def score(policy: str, free_c, free_m, cap_c, cap_m, idx, rc, rm, probes) -> np.ndarray:
    """Scores of the feasible machines `idx`; formulas copied from the frozen `_simulate_borg_2d_window`."""
    nc, nm = free_c[idx] - rc, free_m[idx] - rm
    if policy == "BestFit-2D":
        return -(nc / np.maximum(cap_c[idx], 1e-9) + nm / np.maximum(cap_m[idx], 1e-9))
    if policy == "Tetris-2D":
        return (rc * free_c[idx] / np.maximum(cap_c[idx], 1e-9)) + (rm * free_m[idx] / np.maximum(cap_m[idx], 1e-9))
    s = np.zeros(len(idx))
    if policy == "FGD-2D":
        for pc, pm, wt in probes:
            s += wt * np.where(nm >= pm, np.floor(nc / pc) * pc, 0.0)
        return s
    k = 1.0 if policy == "CoBAS-2D-k1" else 16.0
    for pc, pm, wt in probes:
        before = np.minimum(k, np.minimum(np.floor(free_c[idx] / pc), np.floor(free_m[idx] / pm)))
        after = np.minimum(k, np.minimum(np.floor(nc / pc), np.floor(nm / pm)))
        s += wt * (after - before) * (pc + pm)
    return s


def gap_share(free_c, free_m, probes) -> float:
    """Share of single-dimension probe copies that cannot be placed jointly, weighted over the current probes."""
    num = den = 0.0
    for pc, pm, wt in probes:
        n_c, n_m = np.floor(free_c / pc), np.floor(free_m / pm)
        single = min(float(n_c.sum()), float(n_m.sum()))
        num += wt * (single - float(np.minimum(n_c, n_m).sum()))
        den += wt * single
    return num / den if den > 0 else 0.0


def prior_schedule(stream: pd.DataFrame) -> dict[int, list[tuple[float, float, float]]]:
    """Probe sets by refresh position. They depend on the task stream only (every earlier task, admitted or not),
    so all policies and loads of one window share them."""
    rcs, rms = stream["req_cpu"].to_numpy(dtype=float), stream["req_mem"].to_numpy(dtype=float)
    out: dict[int, list[tuple[float, float, float]]] = {}
    for i in range(PRIOR_REFRESH, len(rcs), PRIOR_REFRESH):
        cq, mq = np.quantile(rcs[:i], PRIOR_QS), np.quantile(rms[:i], PRIOR_QS)          # strictly earlier tasks only
        out[i] = [(max(1e-4, float(cq[q])), max(1e-4, float(mq[q])), 1.0 / len(PRIOR_QS)) for q in range(len(PRIOR_QS))]
    return out


def simulate(cap_c_in: np.ndarray, cap_m_in: np.ndarray, stream: pd.DataFrame, policy: str,
             priors: dict[int, list[tuple[float, float, float]]] | None = None) -> dict[str, Any]:
    if priors is None:
        priors = prior_schedule(stream)
    cap_c, cap_m = cap_c_in.astype(float).copy(), cap_m_in.astype(float).copy()
    free_c, free_m = cap_c.copy(), cap_m.copy()
    t_in = stream["t_in"].to_numpy(dtype=float)
    t_out = stream["t_out"].to_numpy(dtype=float)
    rcs, rms = stream["req_cpu"].to_numpy(dtype=float), stream["req_mem"].to_numpy(dtype=float)
    hours = (t_out - t_in) / 3.6e9
    heap: list[tuple[float, int, float, float]] = []      # same record and tie order as the frozen replay
    probes = list(DEFAULT_PROBES)
    adm_c = adm_m = 0.0
    rejected = 0
    violations = 0
    gaps: list[float] = []
    for i in range(len(t_in)):
        now = t_in[i]
        while heap and heap[0][0] <= now:
            _, mi, rc_done, rm_done = heapq.heappop(heap)
            free_c[mi] += rc_done
            free_m[mi] += rm_done
            if free_c[mi] > cap_c[mi] + 1e-9 or free_m[mi] > cap_m[mi] + 1e-9:
                violations += 1
        if i in priors:
            probes = priors[i]
        if i % GAP_EVERY == 0:
            gaps.append(gap_share(free_c, free_m, probes))
        rc, rm = rcs[i], rms[i]
        idx = np.flatnonzero((free_c + 1e-12 >= rc) & (free_m + 1e-12 >= rm))
        if len(idx) == 0:
            rejected += 1
            continue
        mi = int(idx[int(np.argmax(score(policy, free_c, free_m, cap_c, cap_m, idx, rc, rm, probes)))])
        free_c[mi] -= rc
        free_m[mi] -= rm
        if free_c[mi] < -1e-9 or free_m[mi] < -1e-9:
            violations += 1
        adm_c += rc * hours[i]
        adm_m += rm * hours[i]
        heapq.heappush(heap, (t_out[i], mi, rc, rm))
    while heap:
        _, mi, rc_done, rm_done = heapq.heappop(heap)
        free_c[mi] += rc_done
        free_m[mi] += rm_done
    if not (np.allclose(free_c, cap_c, atol=1e-6) and np.allclose(free_m, cap_m, atol=1e-6)):
        violations += 1
    off_c, off_m = float(np.sum(rcs * hours)), float(np.sum(rms * hours))
    return {
        "n_tasks": int(len(t_in)), "rejected_tasks": int(rejected), "reject_pct": 100.0 * rejected / max(1, len(t_in)),
        "adm_cpu_pct": 100.0 * adm_c / off_c if off_c > 0 else 100.0, "adm_mem_pct": 100.0 * adm_m / off_m if off_m > 0 else 100.0,
        "admitted_pct": 50.0 * ((adm_c / off_c if off_c > 0 else 1.0) + (adm_m / off_m if off_m > 0 else 1.0)),
        "offered_cpu_h": off_c, "offered_mem_h": off_m, "gap_share_mean": float(np.mean(gaps)) if gaps else 0.0,
        "conservation_violations": int(violations),
    }


def replay_cell(args: tuple[str, str, str]) -> dict[str, Any]:
    cell, extract_dir, out_dir = args
    out = Path(out_dir) / f"{cell}.replay.json"
    if out.exists():
        return json.loads(out.read_text())
    t0 = time.monotonic()
    iv = pd.read_parquet(Path(extract_dir) / f"{cell}.intervals.parquet")
    mach = pd.read_parquet(Path(extract_dir) / f"{cell}.machines.parquet")
    keep, counts = choose_keep(iv)
    cap_c_all, cap_m_all = mach["cap_cpu"].to_numpy(dtype=float), mach["cap_mem"].to_numpy(dtype=float)
    ci = CELLS.index(cell) if cell in CELLS else 99
    rows: list[dict[str, Any]] = []
    rerun_identical = True
    for w in range(len(WINDOW_START_DAYS)):
        stream = window_stream(iv, w, keep)
        priors = prior_schedule(stream)
        n_warm = int((stream["t_in"].to_numpy() == window_bounds(w)[0]).sum())
        for load in LOADS:
            sel = choose_machines(mach, stream, load, SEED_BASE + 100 * ci + w)
            for pol in POLICIES:
                r = simulate(cap_c_all[sel], cap_m_all[sel], stream, pol, priors)
                if w == 0 and load == PRIMARY_LOAD and pol == POLICIES[-1]:
                    rerun_identical = r == simulate(cap_c_all[sel], cap_m_all[sel], window_stream(iv, w, keep), pol)
                r.update({"cell": cell, "window": w, "load": load, "policy": pol, "n_machines": int(len(sel)), "n_running_at_start": n_warm,
                          "cap_cpu": float(cap_c_all[sel].sum()), "cap_mem": float(cap_m_all[sel].sum())})
                rows.append(r)
        print(f"[E9v2] {cell} window {w}: {len(stream)} tasks, done at {time.monotonic() - t0:.0f}s", flush=True)
    res = {"cell": cell, "keep_per_mille": keep, "events_per_window": counts, "rows": rows,
           "deterministic_rerun_identical": bool(rerun_identical), "elapsed_s": round(time.monotonic() - t0, 1)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def gates(df: pd.DataFrame, cell_results: list[dict[str, Any]]) -> dict[str, Any]:
    g1 = int(df["conservation_violations"].sum())
    spread = df.groupby(["cell", "window", "load"])[["offered_cpu_h", "offered_mem_h", "n_tasks", "n_machines"]].nunique().to_numpy().max()
    g3 = all(c["deterministic_rerun_identical"] for c in cell_results)
    small = df[df["n_machines"] < MIN_MACHINES][["cell", "window", "load", "n_machines"]].drop_duplicates().to_dict(orient="records")
    return {"G1_conservation": {"pass": g1 == 0, "violations": g1},
            "G2_same_stream_for_all_policies": {"pass": int(spread) == 1},
            "G3_deterministic": {"pass": bool(g3)},
            "flag_small_machine_sets": small,
            "all_pass": bool(g1 == 0 and int(spread) == 1 and g3)}


def analyze(cell_results: list[dict[str, Any]]) -> dict[str, Any]:
    from build_all_stats_and_tables import exact_wilcoxon_hl

    df = pd.DataFrame([r for c in cell_results for r in c["rows"]])
    g = gates(df, cell_results)
    metrics = ["admitted_pct", "adm_cpu_pct", "adm_mem_pct", "reject_pct", "gap_share_mean"]
    per_cell = df.groupby(["load", "cell", "policy"], as_index=False)[metrics + ["n_machines", "n_tasks"]].mean()
    by_policy = per_cell.groupby(["load", "policy"], as_index=False)[metrics].mean()
    contrasts: dict[str, Any] = {}
    for load in LOADS:
        piv = per_cell[per_cell["load"] == load].pivot(index="cell", columns="policy", values="admitted_pct")
        block = {}
        for cid, a, b, note in CONTRASTS:
            d = (piv[a] - piv[b]).dropna()
            st = exact_wilcoxon_hl(d.to_numpy())
            st.update({"arm": a, "baseline": b, "note": note, "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum()),
                       "per_cell_diff_pp": {k: round(float(v), 6) for k, v in d.items()}})
            block[cid] = st
        adj = holm([block[c]["p_exact_twosided"] for c in HOLM_FAMILY])
        for c, p in zip(HOLM_FAMILY, adj):
            block[c]["p_holm"] = p
        contrasts[f"load_{load:g}"] = block
    prim = contrasts[f"load_{PRIMARY_LOAD:g}"]
    verdicts = {}
    for cid in HOLM_FAMILY:
        st = prim[cid]
        if st["p_holm"] < ALPHA:
            verdicts[cid] = "better" if st["mean"] > 0 else "worse"
        else:
            verdicts[cid] = "no significant difference"
    best = by_policy[by_policy["load"] == PRIMARY_LOAD].sort_values("admitted_pct", ascending=False)["policy"].tolist()
    return {"experiment": "borg19-E9v2", "prereg": "PREREG_BORG_E9V2.md", "n_cells": int(df["cell"].nunique()), "gates": g,
            "design": {"loads": LOADS, "primary_load": PRIMARY_LOAD, "window_start_days": WINDOW_START_DAYS, "window_len_h": 24,
                       "policies": POLICIES, "max_events_per_window": MAX_EVENTS_PER_WINDOW},
            "cells": [{k: c[k] for k in ("cell", "keep_per_mille", "events_per_window", "elapsed_s")} for c in cell_results],
            "by_policy": by_policy.round(6).to_dict(orient="records"), "per_cell": per_cell.round(6).to_dict(orient="records"),
            "contrasts": contrasts, "verdicts_primary_load": verdicts, "ranking_primary_load": best}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "replay", "analyze", "all"])
    ap.add_argument("--raw-root", type=Path, default=Path.home() / "traces/raw")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "research/results/multitrace/borg19/E9v2")
    ap.add_argument("--tmp-duckdb", type=Path, default=Path.home() / "traces/tmp/duckdb_e9v2")
    ap.add_argument("--cells", type=str, default=",".join(CELLS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--duckdb-threads", type=int, default=6)
    ap.add_argument("--duckdb-mem-gb", type=int, default=10)
    args = ap.parse_args()
    if platform.system() == "Darwin":
        print("ERROR: compute execution on macOS is prohibited by repository policy [CV-GEN-01].", file=sys.stderr)
        return 2
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    ext = args.out_dir / "extract"
    if args.step in ("extract", "all"):
        for cell in cells:
            print(f"[E9v2 extract] {json.dumps(extract_cell(args.raw_root, ext, cell, args.tmp_duckdb, args.duckdb_threads, args.duckdb_mem_gb))}", flush=True)
    if args.step in ("replay", "all"):
        (args.out_dir / "replay").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(replay_cell, [(c, str(ext), str(args.out_dir / "replay")) for c in cells]):
                print(f"[E9v2 replay] {res['cell']} keep={res['keep_per_mille']} events={res['events_per_window']} {res['elapsed_s']}s", flush=True)
    if args.step in ("analyze", "all"):
        results = [json.loads((args.out_dir / "replay" / f"{c}.replay.json").read_text()) for c in cells]
        summary = analyze(results)
        (args.out_dir / "e9v2_analysis.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
        print(json.dumps({"gates": summary["gates"], "verdicts": summary["verdicts_primary_load"], "ranking": summary["ranking_primary_load"]}, indent=1))
        for r in summary["by_policy"]:
            print(f"load {r['load']:.1f} {r['policy']:14s} admitted {r['admitted_pct']:8.4f}%  rejected {r['reject_pct']:7.4f}%  gap {r['gap_share_mean']:.5f}")
        for cid, st in summary["contrasts"][f"load_{PRIMARY_LOAD:g}"].items():
            print(f"{cid:5s} {st['arm']} - {st['baseline']}: mean {st['mean']:+.4f} pp, {st['wins']}/{st['losses']}, p={st['p_exact_twosided']:.4f}, holm={st.get('p_holm')}")
        print("E9V2_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
