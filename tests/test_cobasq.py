"""Unit tests for the cobasq coordinator and the worker's pure logic (no simulator, no network)."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "multitrace" / "sched"))

import cobasq as cq  # noqa: E402
import cobasq_worker as cw  # noqa: E402

BIN = cq.FROZEN_BINARY_SHA256
T0 = 1_000_000.0


def mk_job(i: int, arm: str = "S07k4-CoBAS-k4-online", est: float = 800.0, prio: int = 3, split: str = "x3_depth") -> dict:
    return {"exp_id": split, "experiment": "E4x", "split": split, "workload": f"wl{i:03d}", "arm": arm, "seed": 52,
            "shuffle": True, "priority": prio, "est_wall_s": est, "arm_config_sha256": "abc"}


def key(j: dict) -> str:
    return f"{j['experiment']}/{j['split']}/{j['arm']}/{j['workload']}/{j['seed']}"


def result_tar(spec: dict, curve_val: float = 90.0, wall_s: float = 600.0, run_id: str | None = None, **over) -> bytes:
    run_id = run_id or hashlib.sha256(key(spec).encode()).hexdigest()[:32]
    man = {"experiment": spec["experiment"], "split": spec["split"], "arm": spec["arm"], "workload": spec["workload"],
           "seed": spec["seed"], "exit_code": 0, "binary_sha256": BIN, "run_id": run_id, "wall_s": wall_s}
    man.update(over.get("manifest", {}))
    man_b = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode()
    disc = {"workload": f"openb_pod_list_{spec['workload']}", "seed": spec["seed"], "arm": spec["arm"], "m1_alloc_pct": curve_val,
            "allo_bins": {str(i): curve_val for i in range(131)}, "frag_bins": {str(i): 1.0 for i in range(131)}}
    disc.update(over.get("discrete", {}))
    inv = {"prior_mode": "P-online", "prior_max_idx_violations": 0, "invariant_counts": {"gpu_on_cpu_node": 0, "budget_exceeded": 0}}
    inv.update(over.get("invariants", {}))
    js = {"arm_config_sha256": "abc", "shuffle_requested": spec.get("shuffle", True)}
    js.update(over.get("job_spec", {}))
    files = {"manifest.json": man_b, "DONE": json.dumps({"run_id": run_id, "manifest_sha256": hashlib.sha256(man_b).hexdigest()}).encode(),
             "discrete_metrics.json": json.dumps(disc).encode(), "invariant_summary.json": json.dumps(inv).encode(), "job_spec.json": json.dumps(js).encode()}
    for drop in over.get("drop", []):
        files.pop(drop)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(f"{over.get('dirname', run_id)}/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for extra_name in over.get("extra_members", []):
            ti = tarfile.TarInfo(extra_name)
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"x"))
    return buf.getvalue()


@pytest.fixture()
def q(tmp_path):
    qq = cq.Queue(tmp_path / "home", tmp_path / "results")
    qq.set_meta("canary_curve_sha256", "CANARY")
    qq.set_meta("canary_job", json.dumps({"experiment": "E4x_canary", "workload": "default", "arm": "S06p-FGD-online", "seed": 42}))
    return qq


def add_worker(q, wid: str, stable: bool = False, canary: bool = True) -> None:
    q.hello({"worker_id": wid, "kind": "ssh" if stable else "colab", "stable": stable, "cores": 12, "mem_gb": 50, "slots": 5}, now=T0)
    if canary:
        assert q.canary(wid, {"curve_sha256": "CANARY", "binary_sha256": BIN}, now=T0)["canary_state"] == "pass"


def non_audit_jobs(n: int, **kw) -> list[dict]:
    out, i = [], 0
    while len(out) < n:
        j = mk_job(i, **kw)
        if not cq.is_audit_job(key(j)):
            out.append(j)
        i += 1
    return out


def audit_job(**kw) -> dict:
    i = 0
    while True:
        j = mk_job(i, **kw)
        if cq.is_audit_job(key(j)):
            return j
        i += 1


def test_enqueue_is_idempotent_and_marks_about_two_percent_as_audits(q):
    jobs = [mk_job(i) for i in range(1000)]
    r1 = q.enqueue(jobs, "PREREG_E4X.md", "sha")
    r2 = q.enqueue(jobs, "PREREG_E4X.md", "sha")
    assert r1["added"] == 1000 and r2 == {"added": 0, "skipped_existing": 1000, "audit_jobs": 0}
    assert 8 <= r1["audit_jobs"] <= 35


def test_no_jobs_before_a_passed_canary(q):
    q.enqueue(non_audit_jobs(3), "p", "s")
    add_worker(q, "w1", canary=False)
    assert q.claim("w1", 2, now=T0)["error"] == "canary_required"
    assert q.canary("w1", {"curve_sha256": "WRONG", "binary_sha256": BIN}, now=T0)["canary_state"] == "fail"
    assert q.claim("w1", 2, now=T0)["error"] == "canary_required"
    assert q.canary("w1", {"curve_sha256": "CANARY", "binary_sha256": "not-frozen"}, now=T0)["canary_state"] == "fail"
    assert q.canary("w1", {"curve_sha256": "CANARY", "binary_sha256": BIN}, now=T0)["canary_state"] == "pass"
    assert len(q.claim("w1", 2, now=T0)["jobs"]) == 2
    assert q.claim("nobody", 1, now=T0)["jobs"] == []


def test_complete_stores_the_result_and_accounts_core_hours(q, tmp_path):
    [j] = non_audit_jobs(1)
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    [item] = q.claim("w1", 1, now=T0)["jobs"]
    out = q.complete("w1", item["lease_id"], result_tar(item["job"], wall_s=600.0), now=T0 + 600)
    assert out["status"] == "done"
    run_dir = tmp_path / "results" / "fgd23" / "E4x" / "x3_depth" / j["arm"] / out["run_id"]
    assert (run_dir / "DONE").is_file() and (run_dir / "discrete_metrics.json").is_file()
    s = q.status(now=T0 + 600)
    assert s["totals"] == {"done": 1} and s["consumed_core_h"] == pytest.approx(600 * 2 / 3600, abs=0.06)
    assert q.complete("w1", item["lease_id"], result_tar(item["job"]), now=T0 + 700)["status"] == "unknown_lease"


@pytest.mark.parametrize("over,why", [
    ({"manifest": {"binary_sha256": "deadbeef"}}, "frozen binary"),
    ({"manifest": {"seed": 53}}, "seed"),
    ({"manifest": {"arm": "S06p-FGD-online"}}, "arm"),
    ({"discrete": {"allo_bins": {"0": 1.0}}}, "incomplete"),
    ({"invariants": {"prior_max_idx_violations": 2}}, "leak"),
    ({"invariants": {"invariant_counts": {"gpu_on_cpu_node": 1, "budget_exceeded": 0}}}, "invariant"),
    ({"job_spec": {"arm_config_sha256": "other"}}, "arm configuration"),
    ({"job_spec": {"shuffle_requested": False}}, "shuffle"),
    ({"drop": ["invariant_summary.json"]}, "missing"),
    ({"dirname": "not-the-run-id"}, "run_id"),
    ({"extra_members": ["../evil"]}, "unsafe"),
    ({"extra_members": ["/abs/evil"]}, "unsafe"),
])
def test_bad_uploads_are_rejected_and_the_job_goes_back(q, tmp_path, over, why):
    [j] = non_audit_jobs(1)
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    [item] = q.claim("w1", 1, now=T0)["jobs"]
    out = q.complete("w1", item["lease_id"], result_tar(item["job"], **over), now=T0 + 10)
    assert out["status"] == "rejected" and why in out["reason"]
    assert q.status(now=T0 + 10)["totals"] == {"pending": 1}
    assert not list((tmp_path / "results").rglob("DONE"))
    assert not list((tmp_path / "home" / "incoming").iterdir())


def test_expired_lease_returns_to_the_queue_and_three_strikes_fail(q):
    [j] = non_audit_jobs(1, est=600.0)
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    t = T0
    for attempt in range(cq.MAX_ATTEMPTS):
        [item] = q.claim("w1", 1, now=t)["jobs"]
        assert item["lease_expires"] == pytest.approx(t + max(cq.LEASE_MIN_S, 3 * 600.0))
        t = item["lease_expires"] + 1
        assert q.reap(now=t) == 1
    assert q.status(now=t)["totals"] == {"failed": 1}
    assert q.claim("w1", 1, now=t)["jobs"] == []


def test_heartbeat_extends_the_lease_and_reports_revoked_ones(q):
    [j] = non_audit_jobs(1, est=100.0)
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    [item] = q.claim("w1", 1, now=T0)["jobs"]
    late = item["lease_expires"] - 10
    hb = q.heartbeat("w1", [item["lease_id"], "f" * 32], now=late)
    assert hb["keep"] == [item["lease_id"]] and hb["revoked"] == ["f" * 32]
    assert q.reap(now=item["lease_expires"] + 1) == 0  # extended
    assert q.reap(now=late + cq.HEARTBEAT_EXTEND_S + 1) == 1


def test_returned_job_does_not_burn_an_attempt(q):
    [j] = non_audit_jobs(1)
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    for _ in range(10):
        [item] = q.claim("w1", 1, now=T0)["jobs"]
        assert q.fail("w1", item["lease_id"], "memory guard", free_retry=True, now=T0)["status"] == "pending"
    [item] = q.claim("w1", 1, now=T0)["jobs"]
    assert q.fail("w1", item["lease_id"], "boom", now=T0)["status"] == "pending"


def test_long_jobs_wait_for_stable_workers_while_short_ones_remain(q):
    short = non_audit_jobs(2, est=600.0, split="short")
    long_ = non_audit_jobs(2, est=3000.0, split="long")
    q.enqueue(short + long_, "p", "s")
    add_worker(q, "colab1", stable=False)
    add_worker(q, "phys1", stable=True)
    got = q.claim("colab1", 4, now=T0)["jobs"]
    assert {i["job"]["split"] for i in got} == {"short"} and len(got) == 2
    got2 = q.claim("phys1", 4, now=T0)["jobs"]
    assert [i["job"]["split"] for i in got2] == ["long", "long"]


def test_preemptible_worker_takes_long_jobs_when_no_stable_worker_is_around(q):
    q.enqueue(non_audit_jobs(2, est=3000.0), "p", "s")
    add_worker(q, "colab1", stable=False)
    assert len(q.claim("colab1", 2, now=T0)["jobs"]) == 2


def test_priority_order_then_stable_takes_longest_first(q):
    jobs = non_audit_jobs(1, est=500.0, prio=5, split="late") + non_audit_jobs(1, est=500.0, prio=1, split="early") \
        + non_audit_jobs(1, est=900.0, prio=1, split="early2")
    q.enqueue(jobs, "p", "s")
    add_worker(q, "phys1", stable=True)
    got = [i["job"]["split"] for i in q.claim("phys1", 3, now=T0)["jobs"]]
    assert got == ["early2", "early", "late"]


def test_audit_job_needs_two_different_workers_with_identical_curves(q):
    j = audit_job()
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    add_worker(q, "w2")
    [a] = q.claim("w1", 1, now=T0)["jobs"]
    assert q.complete("w1", a["lease_id"], result_tar(a["job"]), now=T0 + 1)["status"] == "audit_pending"
    assert q.claim("w1", 1, now=T0 + 2)["jobs"] == []          # the same worker may not audit itself
    [b] = q.claim("w2", 1, now=T0 + 2)["jobs"]
    assert q.complete("w2", b["lease_id"], result_tar(b["job"]), now=T0 + 3)["status"] == "done"
    assert not q.status(now=T0 + 3)["alerts"]


def test_audit_mismatch_is_flagged(q):
    j = audit_job()
    q.enqueue([j], "p", "s")
    add_worker(q, "w1")
    add_worker(q, "w2")
    [a] = q.claim("w1", 1, now=T0)["jobs"]
    q.complete("w1", a["lease_id"], result_tar(a["job"], curve_val=90.0), now=T0 + 1)
    [b] = q.claim("w2", 1, now=T0 + 2)["jobs"]
    assert q.complete("w2", b["lease_id"], result_tar(b["job"], curve_val=91.0), now=T0 + 3)["status"] == "mismatch"
    s = q.status(now=T0 + 3)
    assert s["totals"] == {"mismatch": 1} and s["alerts"][0]["event"] == "RESULT_MISMATCH"


def test_budget_stops_claims(q):
    q.enqueue(non_audit_jobs(5, est=1800.0), "p", "s")       # 1 core-hour each
    q.set_meta("budget_core_h", 2.0)
    add_worker(q, "w1")
    assert len(q.claim("w1", 5, now=T0)["jobs"]) == 2
    assert q.claim("w1", 5, now=T0).get("budget_exhausted") is True


def test_drain_stops_claims_and_is_reported_in_heartbeat(q):
    q.enqueue(non_audit_jobs(2), "p", "s")
    add_worker(q, "w1")
    q.set_meta("drain", "1")
    assert q.claim("w1", 2, now=T0) == {"jobs": [], "drain": True}
    assert q.heartbeat("w1", [], now=T0)["drain"] is True


def test_rpc_only_accepts_whitelisted_verbs_and_plain_tokens(q):
    for argv in ([], ["status"], ["rm", "-rf", "/"], ["claim", "w1; cat /etc/passwd"], ["claim", "$(id)"], ["init"], ["enqueue"]):
        out = io.BytesIO()
        assert cq.rpc_dispatch(q, argv, io.BytesIO(b""), out) == 2
        assert json.loads(out.getvalue()) == {"error": "forbidden"}
    out = io.BytesIO()
    assert cq.rpc_dispatch(q, ["ping"], io.BytesIO(b""), out) == 0 and json.loads(out.getvalue())["pong"] is True


def test_rpc_round_trip_hello_canary_claim_complete(q):
    [j] = non_audit_jobs(1)
    q.enqueue([j], "p", "s")

    def call(argv, payload=b""):
        out = io.BytesIO()
        assert cq.rpc_dispatch(q, argv, io.BytesIO(payload), out) == 0
        return json.loads(out.getvalue())

    h = call(["hello"], json.dumps({"worker_id": "colab-a", "kind": "colab", "cores": 12, "mem_gb": 50, "slots": 5}).encode())
    assert h["canary_state"] == "required" and h["canary_job"]["workload"] == "default"
    assert call(["canary", "colab-a"], json.dumps({"curve_sha256": "CANARY", "binary_sha256": BIN}).encode())["canary_state"] == "pass"
    [item] = call(["claim", "colab-a", "3"])["jobs"]
    assert call(["heartbeat", "colab-a", item["lease_id"]])["keep"] == [item["lease_id"]]
    assert call(["complete", "colab-a", item["lease_id"]], result_tar(item["job"]))["status"] == "done"


def test_authorized_key_line_pins_the_key_to_the_rpc_entry(tmp_path, capsys):
    pub = tmp_path / "k.pub"
    pub.write_text("ssh-ed25519 AAAAC3Nza cobasq-worker\n")
    assert cq.main(["--home", str(tmp_path / "h"), "authorized-key-line", "--pubkey", str(pub)]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith('restrict,command="COBASQ_HOME=') and line.endswith("ssh-ed25519 AAAAC3Nza cobasq-worker")
    assert " rpc\" ssh-ed25519" in line and "pty" not in line


def test_worker_slot_policy_leaves_the_reserve_alone():
    cfg = {**cw.DEFAULTS, "reserve_cores": 2, "reserve_mem_gb": 8.0, "mem_per_job_gb": 3.0}
    assert cw.slot_limit(12, cfg) == 5 and cw.slot_limit(2, cfg) == 0 and cw.slot_limit(8, {**cfg, "max_slots": 2}) == 2
    assert cw.startable_now(running=0, n_cpu=12, mem_avail_gb=50.0, load1=1.0, cfg=cfg) == 5
    assert cw.startable_now(running=3, n_cpu=12, mem_avail_gb=50.0, load1=6.0, cfg=cfg) == 2
    assert cw.startable_now(running=0, n_cpu=12, mem_avail_gb=13.0, load1=1.0, cfg=cfg) == 1      # memory-bound
    assert cw.startable_now(running=0, n_cpu=12, mem_avail_gb=9.0, load1=1.0, cfg=cfg) == 0
    assert cw.startable_now(running=1, n_cpu=12, mem_avail_gb=50.0, load1=20.0, cfg=cfg) == 0     # host oversubscribed


def test_worker_packs_only_the_small_result_files(tmp_path):
    run = tmp_path / "abc123"
    run.mkdir()
    for name in ("DONE", "manifest.json", "discrete_metrics.json", "invariant_summary.json", "job_spec.json", "prior_log.csv"):
        (run / name).write_text("{}")
    (run / "analysis_allo.csv").write_text("x" * 100000)
    (run / "log-big.log.zst").write_bytes(b"\0" * 100000)
    with tarfile.open(fileobj=io.BytesIO(cw.pack_result(run))) as tf:
        names = sorted(tf.getnames())
    assert names == sorted(f"abc123/{n}" for n in ("DONE", "manifest.json", "discrete_metrics.json", "invariant_summary.json", "job_spec.json", "prior_log.csv"))


def test_worker_and_coordinator_agree_on_the_curve_hash():
    d = {"allo_bins": {"0": 1.0, "1": 2.0}, "frag_bins": {"0": 0.5}, "m1_alloc_pct": 3.0}
    assert cw.curve_sha256(d) == cq.curve_sha256(d)
