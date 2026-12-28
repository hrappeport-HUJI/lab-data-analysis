"""Tests for viewer UX/latency fixes, standalone SQLite reviews, review reports, and onboarding."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import tifffile

from microscopy.onboarding import (
    PRESETS,
    discover_raw_experiment,
    list_presets,
    load_position_map,
    register_preset,
    run_onboarding,
    validate_onboarding,
)
from microscopy.position_viewer.cache import build_position_cache, write_anchors_index
from microscopy.position_viewer.review_store import StandaloneReviewStore
from microscopy.position_viewer.server import FastThreadingHTTPServer, WEB
from microscopy.review_report import generate_cache_report, render_markdown_report


@contextmanager
def _serving(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get_json(url: str):
    with urlopen(url, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _make_sample_cache(root: Path, *, pos: str = "1"):
    phase = np.full((6, 64, 64), 1000, dtype=np.uint16)
    records = [
        {
            "founder_id": "F1",
            "x": 20.0,
            "y": 20.0,
            "decision": "divided",
            "reviewed": False,
            "is_doublet": False,
            "baseline_frame": 0,
            "last_single_frame": 2,
            "division_frame": 3,
            "last_valid_frame": 5,
            "event_frame": 3,
        },
        {
            "founder_id": "D1",
            "x": 44.0,
            "y": 40.0,
            "decision": "unresolved",
            "reviewed": False,
            "is_doublet": True,
            "initial_count": 2,
            "baseline_frame": 0,
            "last_valid_frame": 2,
            "event_frame": 2,
            "tracking_end_reason": "contact",
        },
        {
            "founder_id": "F2",
            "x": 30.0,
            "y": 48.0,
            "decision": "not_grown",
            "reviewed": False,
            "is_doublet": False,
            "baseline_frame": 0,
            "last_valid_frame": 5,
            "event_frame": 5,
            "pi_status": "probably_dead",
            "pi_surge_frame": 4,
        },
    ]
    assigned = {
        f: {
            0: [[[18, 18], [22, 18], [22, 22], [18, 22]]],
            1: [[[42, 38], [46, 38], [46, 42], [42, 42]]],
        }
        for f in range(6)
    }
    return build_position_cache(
        root,
        phase,
        pos=pos,
        strain="WT",
        times=[float(i * 300) for i in range(6)],
        records=records,
        assigned=assigned,
    )


def test_viewer_ui_defaults_and_simplified_review_card():
    html = (WEB / "position.html").read_text(encoding="utf-8")
    js = (WEB / "position.js").read_text(encoding="utf-8")
    explorer_html = (WEB / "explorer.html").read_text(encoding="utf-8")

    assert '<option value="fate" selected>by fate</option>' in html
    assert "With reviews</button>" in explorer_html
    assert 'data-review-mode="adjudicated"' in explorer_html
    assert "Last certain frame" not in js
    assert "More (tags, doublet, PI)" in js
    assert 'polygon(p, "#ffffff", lw + 2.8, false)' in js
    assert 'highlightSelectedEvent(true)' in js
    assert 'scrollIntoView({ block: "center" })' in js


def test_anchors_index_written_and_backfilled(tmp_path):
    cache_dir = _make_sample_cache(tmp_path / "cache", pos="1")
    anchors_path = cache_dir / "1" / "anchors.json"
    assert anchors_path.is_file()
    anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
    assert len(anchors) == 6
    assert anchors[0][0] == [20.0, 20.0]

    # Remove anchors.json, verify fallback works and write_anchors_index recreates it cleanly
    anchors_path.unlink()
    with FastThreadingHTTPServer([cache_dir], no_auth=True) as srv:
        meta, _ = srv.position_data("1")
        assert len(meta["anchors"]) == 6
        assert meta["anchors"][0][0] == [20.0, 20.0]

    recreated = write_anchors_index(cache_dir / "1")
    assert recreated.is_file()
    assert json.loads(recreated.read_text(encoding="utf-8")) == anchors


def test_lazy_background_ram_promotion_nonblocking(tmp_path, monkeypatch):
    import microscopy.position_viewer.server as srv_mod

    cache_dir = _make_sample_cache(tmp_path / "cache", pos="1")
    # Force our small test .npy file above the eager threshold so we exercise the
    # instant mmap first-hit + background RAM promotion on second hit.
    monkeypatch.setattr(srv_mod, "RAM_EAGER_PRELOAD_MAX_BYTES", 0)
    stack_path = cache_dir / "1" / "Phase-2048.npy"
    assert stack_path.is_file()

    with FastThreadingHTTPServer([cache_dir], preload_ram=True, no_auth=True) as srv:
        first = srv.stack(stack_path)
        assert isinstance(first, np.memmap)
        # Second access triggers background RAM promotion without blocking.
        second = srv.stack(stack_path)
        assert second.shape == first.shape
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = srv.stack(stack_path)
            if not isinstance(cur, np.memmap):
                break
            time.sleep(0.02)
        assert not isinstance(srv.stack(stack_path), np.memmap)


def test_standalone_reviews_db_persistence_conflict_revert_and_report(tmp_path):
    cache_dir = _make_sample_cache(tmp_path / "cache", pos="1")
    reviews_db = tmp_path / "reviews.sqlite"

    # Mutually exclusive validation
    with pytest.raises(ValueError, match="not both"):
        FastThreadingHTTPServer([cache_dir], project_dir=tmp_path, reviews_db=reviews_db, no_auth=True)

    with _serving(FastThreadingHTTPServer([cache_dir], reviews_db=reviews_db, no_auth=True)) as srv:
        base = f"http://127.0.0.1:{srv.server_port}"
        st, meta = _get_json(f"{base}/position-data/meta?pos=1")
        assert st == 200
        assert meta["review_enabled"] is True
        assert meta["review_revision"] == 0

        # Save an edit on F1 (change division frame from 3 -> 4 + failure tag + comment)
        st, body = _post_json(
            f"{base}/position-data/review",
            {
                "pos": "1",
                "founder_id": "F1",
                "action": "set_event",
                "expected_revision": 0,
                "decision": "division",
                "lower_frame_idx": 3,
                "upper_frame_idx": 4,
                "failure_tags": ["over_seg"],
                "primary_tag": "over_seg",
                "note": "Septum visible at frame 4",
            },
        )
        assert st == 200
        assert body["revision"] == 1
        assert body["founder"]["reviewed"] is True
        assert body["founder"]["division_frame"] == 4
        assert body["founder"]["primary_tag"] == "over_seg"
        assert body["founder"]["note"] == "Septum visible at frame 4"

        # Stale expected_revision must return 409 Conflict
        st, conflict = _post_json(
            f"{base}/position-data/review",
            {
                "pos": "1",
                "founder_id": "D1",
                "action": "set_event",
                "expected_revision": 0,
                "decision": "no division",
                "full_window_verified": True,
            },
        )
        assert st == 409
        assert conflict["current_revision"] == 1

        # Save a second edit changing D1 from unresolved -> no_division with doublet override
        st, body2 = _post_json(
            f"{base}/position-data/review",
            {
                "pos": "1",
                "founder_id": "D1",
                "action": "set_event",
                "expected_revision": 1,
                "decision": "no division",
                "full_window_verified": True,
                "doublet_override": False,
                "failure_tags": ["premature_contact"],
                "note": "Actually a single intact cell",
            },
        )
        assert st == 200
        assert body2["revision"] == 2
        assert body2["founder"]["decision"] == "not_grown"
        assert body2["founder"]["is_doublet"] is False

        # Explorer modes reflect standalone reviews
        _, adj = _get_json(f"{base}/position-data/explorer?mode=adjudicated")
        _, raw = _get_json(f"{base}/position-data/explorer?mode=raw")
        _, rev_only = _get_json(f"{base}/position-data/explorer?mode=reviewed_only")
        assert adj["review_summary"]["n_reviewed"] == 2
        assert adj["n"] == 3
        assert raw["n"] == 3
        assert rev_only["n"] == 2

    # Restart server on the same SQLite DB: reviews must persist!
    with _serving(FastThreadingHTTPServer([cache_dir], reviews_db=reviews_db, no_auth=True)) as srv2:
        base2 = f"http://127.0.0.1:{srv2.server_port}"
        _, meta2 = _get_json(f"{base2}/position-data/meta?pos=1")
        assert meta2["review_revision"] == 2
        f1 = next(r for r in meta2["records"] if r["founder_id"] == "F1")
        assert f1["reviewed"] is True
        assert f1["division_frame"] == 4

        # Generate Review-to-Iteration report directly from cache + standalone DB
        report, paths = generate_cache_report([cache_dir], reviews_db, out_dir=tmp_path / "report")
        assert report["summary"]["n_total"] == 3
        assert report["summary"]["n_reviewed"] == 2
        assert report["summary"]["n_agreed"] == 1
        assert report["summary"]["n_disagreed"] == 1
        assert report["summary"]["doublet_overrides"] == 1
        assert report["division_timing"]["n_shared_divisions"] == 1
        assert report["division_timing"]["mean_bias_frames"] == -1.0  # raw 3 - human 4
        assert report["failure_mode_pareto"][0]["tag"] in {"over_seg", "premature_contact"}
        assert paths["json"].is_file()
        assert paths["markdown"].is_file()
        assert paths["csv"].is_file()
        md = render_markdown_report(report)
        assert "Confusion Matrix" in md
        assert "Failure-Mode Pareto" in md

        # Revert D1 back to auto call
        st, rev_body = _post_json(
            f"{base2}/position-data/review",
            {
                "pos": "1",
                "founder_id": "D1",
                "action": "clear_event",
                "expected_revision": 2,
            },
        )
        assert st == 200
        assert rev_body["revision"] == 3
        assert rev_body["founder"]["reviewed"] is False
        assert rev_body["founder"]["decision"] == "unresolved"
        assert len(StandaloneReviewStore(reviews_db).history()) == 3


def _make_raw_experiment(raw_dir: Path):
    """Create a synthetic 2-position, 2-channel, 5-frame raw TIFF folder."""
    for pos_idx, bg_shift in ((0, 0), (1, 50)):
        phase_dir = raw_dir / f"Pos{pos_idx}" / "Phase"
        yfp_dir = raw_dir / f"Pos{pos_idx}" / "YFP"
        phase_dir.mkdir(parents=True)
        yfp_dir.mkdir(parents=True)
        for fr in range(5):
            phase = np.full((64, 64), 2000 + bg_shift, dtype=np.uint16)
            yfp = np.full((64, 64), 300, dtype=np.uint16)
            # Single dark cell at (30, 30) that elongates and splits at frame 3
            if fr < 3:
                phase[26:34, 28:36] = 800
                yfp[26:34, 28:36] = 1200 + 100 * fr
            else:
                phase[22:30, 28:36] = 800
                phase[33:41, 28:36] = 800
                yfp[22:30, 28:36] = 1500
                yfp[33:41, 28:36] = 1500
            tifffile.imwrite(phase_dir / f"img_{fr:04d}.tif", phase)
            tifffile.imwrite(yfp_dir / f"img_{fr:04d}.tif", yfp)


def test_onboarding_freeform_position_map_and_presets(tmp_path):
    raw_dir = tmp_path / "raw_exp"
    _make_raw_experiment(raw_dir)

    # Free-form CSV position map with arbitrary user metadata columns
    csv_map = tmp_path / "positions.csv"
    csv_map.write_text(
        "pos,condition,antibiotic,conc_ug_ml,replicate\n"
        "Pos0,WT_ctrl,none,0,rep1\n"
        "Pos1,WT_amp,ampicillin,50,rep2\n",
        encoding="utf-8",
    )
    loaded = load_position_map(csv_map)
    assert [e["pos"] for e in loaded] == ["0", "1"]
    assert loaded[1]["strain"] == "WT_amp"
    assert loaded[1]["antibiotic"] == "ampicillin"
    assert loaded[1]["conc_ug_ml"] == "50"

    # Also test dict JSON map
    json_map = tmp_path / "positions.json"
    json_map.write_text(json.dumps({"Pos0": "ctrl", "Pos1": {"condition": "treated", "dose": 10}}), encoding="utf-8")
    loaded_json = load_position_map(json_map)
    assert loaded_json[0]["strain"] == "ctrl"
    assert loaded_json[1]["dose"] == 10

    # Discovery & validation
    val = validate_onboarding(raw_dir, position_map=csv_map, frame_interval_s=300.0)
    assert val["ok"] is True
    assert val["structure_channel"] == "Phase"
    assert set(val["channels"]) == {"Phase", "YFP"}

    # Preset 1: raw_viewer
    out_raw = tmp_path / "out_raw"
    m_raw = run_onboarding(
        raw_dir, out_raw, position_map=csv_map, presets=["raw_viewer"], frame_interval_s=300.0
    )
    assert Path(m_raw["reviews_db"]).is_file()
    with pytest.raises(ValueError, match="fingerprint"):
        StandaloneReviewStore(m_raw["reviews_db"], cache_fingerprint="different")
    pos_json = json.loads((Path(m_raw["primary_cache_dir"]) / "positions.json").read_text(encoding="utf-8"))
    assert pos_json[1]["antibiotic"] == "ampicillin"

    # Preset 2: colony_fluorescence
    out_col = tmp_path / "out_colony"
    m_col = run_onboarding(
        raw_dir, out_col, position_map=csv_map, presets=["colony_fluorescence"], frame_interval_s=300.0
    )
    col_csv = Path(m_col["results"]["colony_fluorescence"]["colony_fluorescence_csv"])
    assert col_csv.is_file()
    with col_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10  # 2 positions x 5 frames
    assert float(rows[0]["YFP_mean_net"]) > 500.0

    # Preset 3: founder_v2 with threshold fallback + live server smoke check
    out_fv2 = tmp_path / "out_fv2"
    m_fv2 = run_onboarding(
        raw_dir,
        out_fv2,
        position_map=csv_map,
        presets=["founder_v2"],
        frame_interval_s=300.0,
        use_omnipose=False,
        allow_threshold_fallback=True,
    )
    assert m_fv2["results"]["founder_v2"]["total_founders"] >= 2
    with _serving(
        FastThreadingHTTPServer(
            [m_fv2["primary_cache_dir"]],
            reviews_db=m_fv2["reviews_db"],
            no_auth=True,
        )
    ) as srv:
        base = f"http://127.0.0.1:{srv.server_port}"
        st, exp = _get_json(f"{base}/position-data/explorer")
        assert st == 200
        assert "antibiotic" in exp["spec"]["columns"]
        assert exp["review_summary"]["review_enabled"] is True

    # Extensible custom preset registration (agent workflow)
    called = []
    try:
        register_preset(
            "custom_test_preset",
            lambda ctx: (called.append(len(ctx["entries"])) or {"preset": "custom_test_preset", "ok": True}),
            description="Custom agent test preset",
        )
        assert any(p["name"] == "custom_test_preset" for p in list_presets())
        out_custom = tmp_path / "out_custom"
        m_custom = run_onboarding(raw_dir, out_custom, position_map=csv_map, presets=["custom_test_preset"])
        assert called == [2]
        assert m_custom["results"]["custom_test_preset"]["ok"] is True
    finally:
        PRESETS.pop("custom_test_preset", None)


def test_review_fingerprint_is_immutable_and_legacy_history_survives(tmp_path):
    path = tmp_path / "reviews.sqlite"
    legacy = StandaloneReviewStore(path)
    op = {"type": "set_event", "decision": "exclude", "note": "original review"}
    legacy.save("1", "F1", op, 0)
    # Existing databases have only the two review tables.
    with legacy.connect() as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='cache_identity'").fetchone() is None
    stamped = StandaloneReviewStore(path, cache_fingerprint="first")
    assert stamped.snapshot() == legacy.snapshot()
    again = StandaloneReviewStore(path, cache_fingerprint="first")
    assert again.history() == legacy.history()
    with pytest.raises(ValueError, match="fingerprint"):
        StandaloneReviewStore(path, cache_fingerprint="second")
    again.save("1", "F1", {"type": "clear_event"}, 1)
    # Even with zero current reviews, the audit history still belongs to the first run.
    with pytest.raises(ValueError, match="fingerprint"):
        StandaloneReviewStore(path, cache_fingerprint="second")
    assert StandaloneReviewStore(path, cache_fingerprint="first").revision() == 2


@pytest.mark.parametrize("change", ["run", "manifest", "centroid", "regenerated"])
def test_standalone_viewer_and_report_reject_reused_founder_ids(tmp_path, change):
    import shutil
    from microscopy.position_viewer.server import PositionDataset

    original = _make_sample_cache(tmp_path / "original")
    if change == "centroid":
        (original / "cache_manifest.json").unlink()  # legacy cache without a generated ID
    db = tmp_path / "reviews.sqlite"
    viewer = PositionDataset([original], reviews_db=db, preload_ram=False)
    try:
        viewer.review_store.save("1", "F1", {"type": "set_event", "decision": "exclude"}, 0)
    finally:
        viewer.close()
    # Moving a cache or rebuilding the optional anchors index does not change its identity.
    copy = shutil.copytree(original, tmp_path / "copy")
    write_anchors_index(copy / "1")
    assert generate_cache_report([copy], db)[0]["summary"]["n_reviewed"] == 1
    if change == "regenerated":
        copy = _make_sample_cache(tmp_path / "rebuilt")
    else:
        path = copy / "1" / "tracking.json"
        metadata = json.loads(path.read_bytes())
        if change == "centroid":
            metadata["records"][0]["x"] += 10
        else:
            metadata["run_id" if change == "run" else "manifest_digest"] = "changed"
        path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fingerprint"):
        PositionDataset([copy], reviews_db=db, preload_ram=False)
    with pytest.raises(ValueError, match="fingerprint"):
        generate_cache_report([copy], db)
    assert generate_cache_report([original], db)[0]["summary"]["n_reviewed"] == 1
