"""Synthetic, field-qualified packets and atomic standalone review promotion."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
from importlib import resources
import json
from shutil import copytree
import sqlite3
import subprocess
import sys
from threading import Barrier, Thread

import numpy as np
import pytest

from microscopy.position_viewer.cache import build_position_cache
from microscopy.position_viewer.proposals import adjudicate_proposal, ingest_proposal, list_proposals
from microscopy.position_viewer.review_store import StandaloneReviewStore, ensure_proposal_schema
from microscopy.position_viewer.server import FastThreadingHTTPServer, PositionDataset
from microscopy.position_viewer.triage import build_packets
from microscopy.storage import Conflict

ANSWER = '{"decision": "division", "evidence_frames": [10, 17], "lower_frame": 10, "upper_frame": 17}'
ACCEPT = dict(action="accept", reason="Checked movie", expected_revision=0)


def make_cache(tmp_path, *, fields=1, digest="a" * 64, delayed=False):
    pixels = np.arange(3 * 8 * 12, dtype=np.uint16).reshape(3, 8, 12)
    record = dict(founder_id="F1", x=4, y=5, decision="divided", baseline_frame=int(delayed),
                  delayed_start=delayed, last_valid_frame=1, division_frame=2)
    root = build_position_cache(tmp_path / "cache Ω", pixels, records=[record], strain="hidden")
    path = root / "1" / "tracking.json"
    data = json.loads(path.read_bytes())
    # Frame 12 is fluorescence-only. No structure packet can cite it.
    data.update(manifest_digest=digest, frames=[10, 12, 17, 21], times=[0, 2, 7, 11],
                acquisition_family="synthetic", defocused_frames=[])
    path.write_text(json.dumps(data))
    (root / "1" / "channels.json").write_text('{"Phase":[0,2,3],"Fluor":[1]}')
    (root / "1" / "anchors.json").write_text(json.dumps([[[4, 5]]] * 4))
    for i in range(2, fields + 1):
        copytree(root / "1", root / str(i))
    (root / "positions.json").write_text(json.dumps([{"pos": str(i)} for i in range(1, fields + 1)]))
    return root


def packets(ds, directory):
    build_packets(ds, directory)
    return [dict(json.loads(line), model_id="synthetic/build-1", response_json=ANSWER)
            for line in (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def case(tmp_path):
    with closing(PositionDataset([make_cache(tmp_path)], reviews_db=tmp_path / "db", preload_ram=False)) as ds:
        yield ds, packets(ds, tmp_path / "bundle")[0]


def decide(ds, pid, *, actor="reviewer", **changes):
    return adjudicate_proposal(ds, pid, {**ACCEPT, **changes}, actor=actor)


def test_schema_replay_resource_and_unsupported_build(tmp_path, monkeypatch):
    resource = resources.files("microscopy.position_viewer").joinpath("proposal_store_schema.sql")
    assert "CREATE TABLE IF NOT EXISTS machine_proposals" in resource.read_text(encoding="utf-8")
    store = StandaloneReviewStore.for_cache(tmp_path / "db", [make_cache(tmp_path)])
    with store.connect() as db:
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA recursive_triggers").fetchone() == (1,)
        ensure_proposal_schema(db)
        ensure_proposal_schema(db)
        db.execute("BEGIN")
        with pytest.raises(ValueError, match="outside"):
            ensure_proposal_schema(db)
        assert db.in_transaction
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 0))
    with pytest.raises(ValueError, match="3.38"):
        with store.proposal_connection():
            pass
    assert store.save("1", "F1", dict(type="set_event", decision="exclude"), 0) == 1


def test_blinding_hashes_replay_and_human_reads(case, tmp_path):
    ds, req = case
    packet = tmp_path / "bundle" / "packets" / req["packet_id"]
    manifest = (packet / "manifest.json").read_bytes()
    assert b"hidden" not in manifest and b"F1" not in manifest and b"decision" not in manifest
    assert sha256(manifest).hexdigest() == req["evidence"]["packet_hash"]
    assert json.loads(manifest)["frames"] == [10, 17, 21]
    for image in json.loads(manifest)["images"]:
        assert image["sha256"] == sha256((packet / image["file"]).read_bytes()).hexdigest()
    assert req == packets(ds, tmp_path / "second")[0]
    store = ds.review_store
    assert req["target_id"] == '["founder","1","F1"]'
    assert req["run_fingerprint"] == store.cache_fingerprint[3:]
    pid = ingest_proposal(ds, req)
    assert ingest_proposal(ds, req) == pid
    with pytest.raises(Conflict, match="attempt"):
        ingest_proposal(ds, dict(req, response_json=ANSWER + " "))
    assert ingest_proposal(ds, dict(req, attempt=1)) != pid
    assert store.count() == 0 and store.history() == [] and store.snapshot() == (0, {})
    assert not ds.position_data("1")[0]["records"][0]["reviewed"]
    queue = list_proposals(ds)
    assert queue["revision"] == 0 and len(queue["proposals"]) == 2
    row = queue["proposals"][0]
    assert row["response_hash"] == sha256(ANSWER.encode()).hexdigest()
    assert row["model_version"] == req["model_id"] and row["prompt_hash"] == req["prompt_hash"]
    assert row["calibrated_risk"] is row["calibration_version"] is None
    assert row["initial_route"] == "human_review"
    decide(ds, pid)
    assert ingest_proposal(ds, req) == pid  # late delivery retry after promotion
    with store.connect() as db:
        db.execute("PRAGMA recursive_triggers=OFF")
        for table in ("machine_proposals", "machine_proposal_adjudications"):
            for sql in (f"UPDATE {table} SET proposal_id=1", f"DELETE FROM {table}",
                        f"INSERT OR REPLACE INTO {table} SELECT * FROM {table}"):
                with pytest.raises(sqlite3.IntegrityError):
                    db.execute(sql)


def test_binding_checked_on_every_access(case, tmp_path):
    ds, req = case
    pid = ingest_proposal(ds, req)
    with pytest.raises(ValueError, match="fingerprint"):
        StandaloneReviewStore.for_cache(ds.review_store.path, [make_cache(tmp_path / "other")])
    store = ds.review_store
    ds.review_store = StandaloneReviewStore(store.path, cache_fingerprint=store.cache_fingerprint)
    with pytest.raises(ValueError, match="for_cache"):
        list_proposals(ds)
    ds.review_store = store
    with store.connect() as db:
        db.execute("UPDATE cache_identity SET cache_fingerprint=?", ("v1:" + "0" * 64,))
    for call in (lambda: list_proposals(ds), lambda: ingest_proposal(ds, req), lambda: decide(ds, pid)):
        with pytest.raises(Conflict, match="fingerprint"):
            call()
    assert not store.history()


def test_missing_provenance_and_delayed_start(tmp_path):
    with closing(PositionDataset([make_cache(tmp_path, digest=None)], reviews_db=tmp_path / "db")) as ds:
        with pytest.raises(ValueError, match="manifest_digest"):
            packets(ds, tmp_path / "invalid")
        assert not (tmp_path / "invalid").exists()
    cache = make_cache(tmp_path / "other", delayed=True)
    with closing(PositionDataset([cache], reviews_db=tmp_path / "db2")) as ds:
        req = packets(ds, tmp_path / "valid")[0]
        req["response_json"] = '{"decision":"no_division","evidence_frames":[17]}'
        with pytest.raises(ValueError, match="Delayed-start"):
            decide(ds, ingest_proposal(ds, req), full_window_verified=True)


@pytest.mark.parametrize("bad", [
    dict(decision="exclude", evidence_frames=[12]),
    dict(decision="division", evidence_frames=[10, 17], lower_frame=17, upper_frame=10),
    dict(decision="division", evidence_frames=[10, 17], lower_frame=10, upper_frame=21),
    dict(decision="lost", evidence_frames=[10, 17], lower_frame=10.0, upper_frame=17),
    dict(decision="no_division", evidence_frames=[10], full_window_verified=True),
    dict(abstain=True, reason=" "), dict(abstain=True, reason="unclear", decision="lost"),
    dict(decision="exclude", evidence_frames=[]), dict(decision="invalid", evidence_frames=[10]),
])
def test_invalid_answers(case, bad):
    ds, req = case
    with pytest.raises(ValueError):
        ingest_proposal(ds, dict(req, response_json=json.dumps(bad)))
    assert list_proposals(ds)["proposals"] == []


def test_abstention_and_human_edit(case):
    ds, req = case
    pid = ingest_proposal(ds, dict(req, response_json='{"abstain":true,"reason":"unclear"}'))
    assert list_proposals(ds)["proposals"][0]["initial_route"] == "human_review"
    with pytest.raises(ValueError, match="abstention"):
        decide(ds, pid)
    with pytest.raises(ValueError, match="override"):
        decide(ds, pid, action="edit", review=dict(founder_id="F2", decision="exclude"))
    with pytest.raises(ValueError, match="valid frame"):
        decide(ds, pid, action="edit", review=dict(decision="lost", lower_frame=21, upper_frame=17))
    assert decide(ds, pid, action="edit", review=dict(decision="exclude"))["revision"] == 1
    assert ds.review_store.history()[0]["operation"]["decision"] == "exclude"


def test_stale_evidence_and_rejection_are_audit_only(case):
    ds, req = case
    pid = ingest_proposal(ds, req)
    other = ingest_proposal(ds, dict(req, attempt=1))
    decide(ds, other, action="reject")
    with pytest.raises(Conflict, match="target"):
        decide(ds, pid, founder_id="other")
    path = ds.cache_roots[0] / "1" / "Phase-2048.npy"
    np.save(path, np.load(path, allow_pickle=False) + 1)
    for call in (lambda: list_proposals(ds), lambda: ingest_proposal(ds, req), lambda: decide(ds, pid)):
        with pytest.raises(Conflict, match="Stale"):
            call()
    decide(ds, pid, action="mark_stale")
    assert ds.review_store.snapshot() == (0, {})
    assert not ds.review_store.history()
    with ds.review_store.connect() as db:
        assert db.execute("SELECT action,human_review_revision FROM machine_proposal_adjudications "
                          "ORDER BY proposal_id").fetchall() == [("stale", None), ("rejected", None)]


def test_simultaneous_reviewers(case):
    ds, req = case
    ids = [ingest_proposal(ds, dict(req, attempt=i)) for i in range(2)]
    barrier = Barrier(2)

    def save(pid):
        barrier.wait(timeout=5)
        try:
            return decide(ds, pid, actor=f"user{pid}")["revision"]
        except Conflict:
            return 0

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(save, ids)) == [0, 1]
    assert len(ds.review_store.history()) == 1
    assert len(list_proposals(ds)["proposals"]) == 1


def test_failed_adjudication_rolls_back_review(case):
    ds, req = case
    pid = ingest_proposal(ds, req)
    with ds.review_store.connect() as db:
        db.execute("""CREATE TRIGGER fail BEFORE INSERT ON machine_proposal_adjudications
                      WHEN EXISTS (SELECT 1 FROM revisions)
                      BEGIN SELECT RAISE(ABORT, 'injected'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        decide(ds, pid)
    assert ds.review_store.snapshot() == (0, {}) and not ds.review_store.history()
    assert len(list_proposals(ds)["proposals"]) == 1


def test_cli_and_authenticated_http_round_trip(tmp_path):
    cache, db, output = make_cache(tmp_path), tmp_path / "db", tmp_path / "packets Ω"

    def cli(command, *options):
        return subprocess.run([sys.executable, "-m", "microscopy.position_viewer.triage", command,
                               "--cache-dir", cache, "--reviews-db", db, *options],
                              check=True, capture_output=True, text=True).stdout

    cli("packets", "--out-dir", output)
    req = json.loads((output / "requests.jsonl").read_bytes())
    req.update(model_id="synthetic/build-1", response_json='{"decision":"no_division","evidence_frames":[10,21]}')
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps(req) + "\n")
    assert cli("ingest", "--responses", responses) == cli("ingest", "--responses", responses)
    with FastThreadingHTTPServer([cache], reviews_db=db, preload_ram=False) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()

        def request(body=None, auth=True):
            headers = {"Cookie": f"{server.cookie_name}={server.token}"} if auth else {}
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as http:
                if body is None:
                    http.request("GET", "/api/proposals", headers=headers)
                else:
                    http.request("POST", "/api/proposals/1/adjudicate", json.dumps(body), headers)
                result = http.getresponse()
                raw = result.read()
                return result.status, json.loads(raw) if auth else raw

        try:
            assert request(auth=False)[0] == request(ACCEPT, auth=False)[0] == 403
            assert request()[1]["proposals"][0]["proposal_id"] == 1
            assert request(ACCEPT)[0] == 400
            assert request(dict(ACCEPT, evidence_hash="0" * 64))[0] == 409
            assert request(dict(ACCEPT, full_window_verified=1))[0] == 400
            ds = server.default_dataset
            assert ds.save_review(dict(pos="1", founder_id="F1", decision="exclude", expected_revision=0))[0] == 200
            assert request(ACCEPT)[0] == 409
            assert request()[1]["proposals"][0]["requires_reconfirmation"]
            body = dict(ACCEPT, expected_revision=1, full_window_verified=True, actor="spoofed")
            assert request(body)[0] == 409
            assert request(dict(body, reconfirm=True)) == (200, dict(proposal_id=1, action="accepted", revision=2))
            assert request(dict(body, expected_revision=2))[0] == 409
            assert request() == (200, {"revision": 2, "proposals": []})
            assert ds.position_data("1")[0]["records"][0]["decision"] == "not_grown"
            op = ds.review_store.history()[-1]["operation"]
            assert op["actor"] == ds._actor and op["full_window_verified"] is True
            with ds.review_store.connect() as conn:
                assert conn.execute("""SELECT human_actor,reason,reviewed_against_revision,
                                     human_review_revision FROM machine_proposal_adjudications""").fetchone() == (
                    ds._actor, ACCEPT["reason"], 1, 2)
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_stale_request_and_changed_cache_metadata(case):
    ds, req = case
    with pytest.raises(Conflict, match="packet"):
        ingest_proposal(ds, dict(req, prompt_hash="0" * 64))
    with pytest.raises(ValueError, match="Duplicate"):
        ingest_proposal(ds, dict(req, response_json='{"decision":"lost",' + ANSWER[1:]))
    pid = ingest_proposal(ds, req)
    with pytest.raises(ValueError, match="reviewer"):
        decide(ds, pid, actor=" ")
    with pytest.raises(ValueError, match="structure packet"):
        decide(ds, pid, action="edit", review=dict(decision="lost", lower_frame=10, upper_frame=12))
    ds.review_store.save("1", "F1", dict(type="set_event", decision="exclude"), 0)
    with pytest.raises(Conflict, match="packet revision"):
        ingest_proposal(ds, dict(req, attempt=1))
    path = ds.cache_roots[0] / "1" / "tracking.json"
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), manifest_digest="b" * 64)))
    with pytest.raises(Conflict, match="fingerprint"):
        decide(ds, pid, expected_revision=1, reconfirm=True)


def test_calibration_holds_out_fields_and_routes_contact(tmp_path):
    cache = make_cache(tmp_path, fields=5)
    path = cache / "5" / "tracking.json"
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), acquisition_family="shifted")))
    with closing(PositionDataset([cache], reviews_db=tmp_path / "db", preload_ram=False)) as ds:
        requests = packets(ds, tmp_path / "initial")
        ids = [ingest_proposal(ds, req) for req in requests[:3]]
        decide(ds, ids[0], action="reject")
        decide(ds, ids[1], action="reject")
        decide(ds, ids[2])
        updated = packets(ds, tmp_path / "next")
        held = ingest_proposal(ds, dict(updated[0], attempt=1))
        supported = ingest_proposal(ds, updated[3])
        shifted = ingest_proposal(ds, updated[4])
        risky = ingest_proposal(ds, dict(updated[3], attempt=1,
                                         response_json=json.dumps(dict(json.loads(ANSWER), contact=True))))
        items = {r["proposal_id"]: r for r in list_proposals(ds)["proposals"]}
        for pid in (held, shifted, risky):
            assert items[pid]["initial_route"] == "human_review"
            assert items[pid]["calibrated_risk"] is items[pid]["calibration_version"] is None
        assert items[supported]["initial_route"] in {"rank_only", "random_audit"}
        assert items[supported]["calibrated_risk"] == pytest.approx(2 / 3)
        assert items[supported]["calibration_version"].startswith("field-mean-v1:")
