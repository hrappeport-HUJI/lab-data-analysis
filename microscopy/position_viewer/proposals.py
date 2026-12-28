"""Cache-bound machine suggestions. Only explicit human adjudication can save a review."""

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import re

import numpy as np
from PIL import Image

from ..storage import Conflict
from ._format import NATIVE, PIXEL_DTYPE, channel_name
from .review_store import CANONICAL_TO_VIEWER_DECISION, cache_fingerprint

TASK = "founder_event"
PROMPT_VERSION = "founder-event-v1"
PROMPT = {
    "prompt": (
        "Review the founder at anchor_xy in acquisition order. Return a JSON object with "
        "decision (division, lost, exclude or no_division), evidence_frames (acquisition "
        "numbers), and lower_frame and upper_frame for division or lost. Flag contact "
        "or uncertain identity with contact or identity_change (booleans). If uncertain, "
        "return only abstain=true and a nonempty reason."
    ),
    "config": {"temperature": 0},
}
ACTIONS = {"accept": "accepted", "edit": "edited", "reject": "rejected", "mark_stale": "stale"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return sha256(_canonical(value).encode()).hexdigest()


def _text(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {key}")
    return value.strip()


def _integer(value, key):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"Invalid {key}")
    return value


@contextmanager
def _session(dataset, *, write=False):
    store = dataset.review_store
    if store is None:
        raise PermissionError("Machine proposals require a standalone reviews database")
    with store.proposal_connection() as db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        bound = db.execute("SELECT cache_fingerprint FROM cache_identity WHERE singleton=1").fetchone()
        if store.cache_sources != (dataset.cache_roots, dataset.positions_file):
            raise Conflict("The viewer and review store use different cache sources")
        actual = cache_fingerprint(*store.cache_sources)
        if (not re.fullmatch(r"v1:[0-9a-f]{64}", actual) or not bound
                or actual != bound[0] or actual != store.cache_fingerprint):
            raise Conflict("Cache fingerprint mismatch. Reload the original cache.")
        revision = db.execute("SELECT COALESCE(MAX(revision), 0) FROM revisions").fetchone()[0]
        yield db, actual[3:], revision


def _target(target_id):
    target = json.loads(_text(target_id, "target_id"))
    if not isinstance(target, list) or len(target) != 3:
        raise ValueError("Invalid target_id")
    kind, pos, fid = target
    if (kind != "founder" or not isinstance(pos, str) or not isinstance(fid, str)
            or target_id != _canonical([kind, pos, fid])):
        raise ValueError("Invalid target_id")
    return pos, fid


def _field(dataset, pos):
    if pos not in dataset.position_ids:
        raise ValueError("Unknown position")
    meta = json.loads(dataset.pixel_path(pos, "tracking.json").read_bytes())
    digest = meta.get("manifest_digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Machine proposals require a bound manifest_digest")
    return meta


def _evidence(dataset, pos, fid, meta, output=None):
    """Recreate the exact packet from native cache bytes, bypassing viewer RAM stacks."""
    matches = [(i, r) for i, r in enumerate(meta["records"]) if str(r.get("founder_id")) == fid]
    if len(matches) != 1 or not fid:
        raise ValueError("Unknown or ambiguous founder")
    index, record = matches[0]
    channel = channel_name(meta["structure_channel"])
    timeline = meta.get("frames", list(range(len(meta["times"]))))
    indices = json.loads(dataset.pixel_path(pos, "channels.json").read_bytes())[channel]
    if (len(timeline) != len(meta["times"]) or not indices
            or any(type(i) is not int or not 0 <= i < len(timeline) for i in indices)
            or any(type(f) is not int or f < 0 for f in timeline)
            or timeline != sorted(set(timeline)) or indices != sorted(set(indices))):
        raise ValueError("Invalid acquisition frame map")
    frames = [timeline[i] for i in indices]
    anchors_path = dataset.pixel_path(pos, "anchors.json")
    anchors = json.loads(anchors_path.read_bytes()) if anchors_path else None
    path = dataset.pixel_path(pos, f"{channel}-{NATIVE}.npy")
    if path is None:
        raise ValueError("Missing native packet evidence")
    stack = np.load(path, mmap_mode="r", allow_pickle=False)
    h, w = meta["height"], meta["width"]
    if stack.dtype != PIXEL_DTYPE or stack.shape != (len(indices), h, w):
        raise ValueError("Invalid native packet stack")
    images, sources, crops = [], [], []
    for plane, i in zip(stack, indices):
        x, y = anchors[i][index] if anchors else (record["x"], record["y"])
        x, y = round(x), round(y)
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Founder outside image")
        x0, y0, x1, y1 = max(0, x - 64), max(0, y - 64), min(w, x + 64), min(h, y + 64)
        crop = np.ascontiguousarray(plane[y0:y1, x0:x1])
        crops.append([x0, y0, x1, y1])
        sources.append(sha256(crop.tobytes()).hexdigest())
        buf = BytesIO()
        Image.fromarray(crop).save(buf, format="PNG")
        png = buf.getvalue()
        name = f"{len(images):06}.png"
        images.append({"file": name, "sha256": sha256(png).hexdigest(), "anchor_xy": [x - x0, y - y0]})
        if output is not None:
            (output / name).write_bytes(png)
    manifest = dict(version=1, frames=frames, channels=[channel], images=images)
    if output is not None:
        (output / "manifest.json").write_bytes(_canonical(manifest).encode())
    evidence = dict(version=1, manifest_hash=meta["manifest_digest"], packet_hash=_digest(manifest),
                    frames=frames, channels=[channel], crops=crops, source_hashes=sources,
                    mask_digest=meta.get("mask_digest"), engine_digest=meta.get("engine_digest"))
    return evidence, record


def _request(run, target, evidence, revision):
    request = dict(run_fingerprint=run, target_id=target, manifest_hash=evidence["manifest_hash"],
                   evidence_hash=_digest(evidence), base_review_revision=revision,
                   task=TASK, prompt_version=PROMPT_VERSION, prompt_hash=_digest(PROMPT))
    return dict(request, packet_id=_digest(request))


def write_packets(dataset, root):
    """Write a private join file and a blinded subtree into an empty staging directory."""
    with _session(dataset) as (_, run, revision):
        positions = sorted(dataset.position_ids)  # Release the snapshot before rendering.
    packets = root / "packets"
    packets.mkdir()
    (packets / "prompt.json").write_bytes(_canonical(PROMPT).encode())
    count = 0
    with (root / "requests.jsonl").open("w", encoding="utf-8") as stream:
        for pos in positions:
            meta = _field(dataset, pos)
            for record in meta["records"]:
                fid = str(record["founder_id"])
                target = _canonical(["founder", pos, fid])
                staging = packets / ".pending"
                staging.mkdir()
                evidence, _ = _evidence(dataset, pos, fid, meta, staging)
                request = _request(run, target, evidence, revision)
                staging.rename(packets / request["packet_id"])
                stream.write(_canonical(dict(request, evidence=evidence, attempt=0)) + "\n")
                count += 1
    return count


def _unique_keys(pairs):
    # SQLite JSON extraction and Python disagree on which duplicate key wins.
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate response key")
    return dict(pairs)


def _response(raw, frames):
    if not isinstance(raw, str):
        raise ValueError("response_json must be the exact JSON string")
    answer = json.loads(raw, object_pairs_hook=_unique_keys)
    if not isinstance(answer, dict):
        raise ValueError("Expected an object in response_json")
    if answer.get("abstain") is True:
        _text(answer.get("reason"), "abstention reason")
        if set(answer) != {"abstain", "reason"}:
            raise ValueError("Abstentions cannot propose a decision or frames")
        return answer
    allowed = {"decision", "lower_frame", "upper_frame", "evidence_frames",
               "contact", "identity_change", "abstain", "reason"}
    if set(answer) - allowed or any(type(answer.get(k, False)) is not bool
                                    for k in ("contact", "identity_change", "abstain")):
        raise ValueError("Invalid response fields")
    if "reason" in answer:
        _text(answer["reason"], "reason")
    decision = answer.get("decision")
    if decision not in ("division", "lost", "exclude", "no_division"):
        raise ValueError("Invalid proposed decision")
    cited = answer.get("evidence_frames")
    if (not isinstance(cited, list) or not cited
            or any(type(f) is not int or f not in frames for f in cited)):
        raise ValueError("Evidence frames must belong to the packet")
    if decision in ("division", "lost"):
        lo, hi = answer.get("lower_frame"), answer.get("upper_frame")
        if type(lo) is not int or type(hi) is not int or lo >= hi or lo not in cited or hi not in cited:
            raise ValueError("Event bounds must be ordered, cited packet frames")
    elif "lower_frame" in answer or "upper_frame" in answer:
        raise ValueError("Unexpected event bounds")
    return answer


def _calibration(db, dataset, run, model, pos, meta, record, answer, evidence_hash):
    """Leave this entire field out. Weight other fields equally within a supported stratum."""
    family = meta.get("acquisition_family")
    decision = answer.get("decision")
    if (not isinstance(family, str) or not family.strip() or answer.get("abstain")
            or answer.get("contact") or answer.get("identity_change") or decision in ("lost", "exclude")
            or record.get("flags") or record.get("decision") != CANONICAL_TO_VIEWER_DECISION[decision]):
        return None, None, "human_review"
    rows = db.execute("""
        SELECT p.proposal_id, p.target_id, p.response_hash, a.action
        FROM machine_proposals p JOIN machine_proposal_adjudications a USING (proposal_id)
        WHERE p.run_fingerprint=? AND p.manifest_hash=? AND p.task=? AND p.model_version=?
          AND p.prompt_hash=? AND a.action!='stale'
          AND json_extract(p.response_json, '$.decision')=?
          AND NOT coalesce(json_extract(p.response_json, '$.contact'), 0)
          AND NOT coalesce(json_extract(p.response_json, '$.identity_change'), 0)
        ORDER BY p.proposal_id
    """, (run, meta["manifest_digest"], TASK, model, _digest(PROMPT), decision))
    errors, support, families = defaultdict(list), [], {}
    for row in rows:
        other, _ = _target(row["target_id"])
        if other == pos:
            continue
        if other not in families:
            families[other] = _field(dataset, other).get("acquisition_family")
        if families[other] == family:
            errors[other].append(row["action"] != "accepted")
            support.append(tuple(row))
    if len(errors) < 3:
        return None, None, "human_review"
    risk = sum(sum(group) / len(group) for group in errors.values()) / len(errors)
    version = "field-mean-v1:" + _digest([family, decision, 3, support])
    # Stable ten-percent audit sample, independent of the model's confidence.
    route = "random_audit" if int(evidence_hash, 16) % 10 == 0 else "rank_only"
    return version, risk, route


def ingest_proposal(dataset, request):
    """Ingest a private request row extended with model_id and exact response_json."""
    if not isinstance(request, dict):
        raise ValueError("Expected a request object")
    pos, fid = _target(request.get("target_id"))
    attempt = _integer(request.get("attempt", 0), "attempt")
    base = _integer(request.get("base_review_revision"), "base_review_revision")
    model = _text(request.get("model_id"), "model_id")
    with _session(dataset, write=True) as (db, run, revision):
        meta = _field(dataset, pos)
        evidence, record = _evidence(dataset, pos, fid, meta)
        expected = _request(run, request["target_id"], evidence, base)
        if (any(request.get(k) != v for k, v in expected.items())
                or _digest(request.get("evidence")) != expected["evidence_hash"]):
            raise Conflict("Stale packet or mismatched request")
        frames = evidence["frames"]
        raw = request.get("response_json")
        answer = _response(raw, frames)
        response_hash = sha256(raw.encode("utf-8")).hexdigest()
        key = dict(manifest_hash=expected["manifest_hash"], run_fingerprint=run,
                   target_id=expected["target_id"], evidence_hash=expected["evidence_hash"],
                   task=TASK, model_version=model, prompt_version=PROMPT_VERSION,
                   prompt_hash=expected["prompt_hash"], attempt=attempt)
        previous = db.execute("""
            SELECT proposal_id, response_hash, base_review_revision FROM machine_proposals
            WHERE manifest_hash=:manifest_hash AND run_fingerprint=:run_fingerprint
              AND target_id=:target_id AND evidence_hash=:evidence_hash AND task=:task
              AND model_version=:model_version AND prompt_version=:prompt_version
              AND prompt_hash=:prompt_hash AND attempt=:attempt
        """, key).fetchone()
        if previous:
            if previous["response_hash"] != response_hash or previous["base_review_revision"] != base:
                raise Conflict("Conflicting proposal attempt")
            return previous["proposal_id"]
        if base != revision:
            raise Conflict("Stale packet revision. Generate a fresh request.")
        version, risk, route = _calibration(db, dataset, run, model, pos, meta, record,
                                            answer, key["evidence_hash"])
        values = dict(key, frame_first=frames[0], frame_last=frames[-1],
                      channels_json=_canonical(evidence["channels"]), base_review_revision=base,
                      response_json=raw, response_hash=response_hash, calibration_version=version,
                      calibrated_risk=risk, initial_route=route)
        columns = ", ".join(values)
        params = ", ".join(":" + k for k in values)
        return db.execute(f"INSERT INTO machine_proposals ({columns}) VALUES ({params})", values).lastrowid


def _check_evidence(dataset, row, run):
    pos, fid = _target(row["target_id"])
    meta = _field(dataset, pos)
    if row["run_fingerprint"] != run or row["manifest_hash"] != meta["manifest_digest"]:
        raise Conflict("Proposal belongs to another cache")
    evidence, _ = _evidence(dataset, pos, fid, meta)
    if (row["evidence_hash"] != _digest(evidence)
            or sha256(row["response_json"].encode()).hexdigest() != row["response_hash"]):
        raise Conflict("Stale evidence. Generate a fresh packet.")
    return _response(row["response_json"], evidence["frames"]), evidence["frames"]


def list_proposals(dataset):
    """Return the open queue with one consistent human revision token."""
    with _session(dataset) as (db, run, revision):
        rows = db.execute("""
            SELECT p.* FROM machine_proposals p
            LEFT JOIN machine_proposal_adjudications a USING (proposal_id)
            WHERE a.proposal_id IS NULL
            ORDER BY p.initial_route, p.calibrated_risk, p.proposal_id
        """)
        proposals = []
        for row in rows:
            answer, frames = _check_evidence(dataset, row, run)
            item = dict(row)
            del item["response_json"]
            item["channels"] = json.loads(item.pop("channels_json"))
            item["frames"] = frames
            item["response"] = answer
            item["requires_reconfirmation"] = row["base_review_revision"] != revision
            proposals.append(item)
        return {"revision": revision, "proposals": proposals}


def adjudicate_proposal(dataset, proposal_id, payload, *, actor):
    """Resolve once. The server supplies the actor separately from the untrusted body."""
    with _session(dataset, write=True) as (db, run, revision):
        actor = _text(actor, "reviewer")
        reason = _text(payload.get("reason"), "reason")
        action = _text(payload.get("action"), "action")
        if action not in ACTIONS:
            raise ValueError("Unknown proposal action")
        if _integer(payload.get("expected_revision"), "expected_revision") != revision:
            raise Conflict("Reviews changed. Reload before adjudicating.")
        row = db.execute("SELECT * FROM machine_proposals WHERE proposal_id=?",
                         (_integer(proposal_id, "proposal_id"),)).fetchone()
        if not row:
            raise ValueError("Unknown proposal")
        if db.execute("SELECT 1 FROM machine_proposal_adjudications WHERE proposal_id=?",
                      (proposal_id,)).fetchone():
            raise Conflict("Proposal already adjudicated")
        pos, fid = _target(row["target_id"])
        if (payload.get("pos", pos) != pos or payload.get("founder_id", fid) != fid
                or payload.get("target_id", row["target_id"]) != row["target_id"]
                or payload.get("evidence_hash", row["evidence_hash"]) != row["evidence_hash"]):
            raise Conflict("Proposal target or evidence mismatch")
        if action != "mark_stale":
            answer, frames = _check_evidence(dataset, row, run)
        elif row["run_fingerprint"] != run or row["manifest_hash"] != _field(dataset, pos)["manifest_digest"]:
            raise Conflict("Proposal belongs to another cache")
        new_revision = None
        if action in ("accept", "edit"):
            if revision != row["base_review_revision"] and payload.get("reconfirm") is not True:
                raise Conflict("Reconfirm against the current review before saving.")
            if action == "accept":
                if answer.get("abstain"):
                    raise ValueError("Cannot accept an abstention")
                review = {k: answer[k] for k in ("decision", "lower_frame", "upper_frame") if k in answer}
            else:
                review = payload.get("review")
                if not isinstance(review, dict):
                    raise ValueError("An edit requires a review object")
                if any(k in review for k in ("action", "pos", "founder_id", "actor", "expected_revision")):
                    raise ValueError("Cannot override the proposal target or reviewer")
            review = dict(review, pos=pos, founder_id=fid, expected_revision=revision,
                          full_window_verified=payload.get("full_window_verified"))
            _, _, op, _ = dataset._validate_review(review, actor=actor)
            for key in ("lower_frame", "upper_frame"):
                if key in op and op[key] not in frames:
                    raise ValueError("Edited bounds must belong to the structure packet")
            new_revision = dataset.review_store._save_in_transaction(db, pos, fid, op, revision)
            if not db.execute("SELECT 1 FROM revisions WHERE revision=? AND pos=? AND founder_id=?",
                              (new_revision, pos, fid)).fetchone():
                raise Conflict("Human revision does not match the proposal")
        db.execute("""
            INSERT INTO machine_proposal_adjudications
                (proposal_id, human_actor, action, reason, reviewed_against_revision, human_review_revision)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (proposal_id, actor, ACTIONS[action], reason, revision, new_revision))
    if new_revision is not None:
        dataset._invalidate_reviews()
    return dict(proposal_id=proposal_id, action=ACTIONS[action], revision=new_revision or revision)
