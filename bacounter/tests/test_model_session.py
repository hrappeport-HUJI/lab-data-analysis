"""Session v2: auto/review split, v1 migration, atomic save, review survival."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bacounter.config import PipelineConfig
from bacounter.io import calibrate, to_rgb_uint8
from bacounter.model import Detection, Review, Session, SpotRecord, Status
from bacounter.pipeline import analyse_image, regrid_plate
from bacounter.session import load_session, save_session
from bacounter.tests.synth import PlateSpec, Spot, loaded, make_scan


def test_final_is_review_else_auto():
    auto = Detection("classical", "2.0.0", Status.TNTC, raw_count=3, estimate=80.0, points=[[1, 2]])
    rec = SpotRecord("A1", auto=auto)
    assert rec.final().status is Status.TNTC and rec.final().source == "auto"
    rec.review = Review(points=[[1, 2], [3, 4], [5, 6]])
    fin = rec.final()
    assert fin.count == 3 and fin.status is Status.OK and fin.source == "review"
    rec.review = Review(count=0)
    assert rec.final().status is Status.EMPTY
    rec.review = Review(accepted=True)
    assert rec.final().status is Status.TNTC and rec.final().count == 3
    rec.review = Review(status=Status.UNREADABLE)
    assert rec.final().status is Status.UNREADABLE
    assert auto.raw_count == 3 and auto.status is Status.TNTC  # auto never edited


def test_v1_session_migrates(tmp_path):
    v1 = {
        "schema_version": 1,
        "scan": {"path": "plate.tif", "sha256": "abc", "width": 100, "height": 80, "dpi": 600},
        "plates": [{
            "id": 1, "label": "plate-1", "quad": [[0, 0], [100, 0], [100, 80], [0, 80]], "low_signal": False,
            "grid": {"rows": 8, "cols": 12, "corners": [[10, 10], [87, 10], [87, 66], [10, 66]], "spot_frac": 0.9},
            "spots": [
                {"row": 0, "col": 0, "label": "A1", "roi": [0, 0, 5, 5], "status": "ok", "reviewed": True,
                 "notes": "checked", "result": {"points": [[1, 1], [2, 2]], "count": 2, "method": "manual",
                                                "params": {}, "flags": [], "area_stats": {"coverage": 0.1}}},
                {"row": 0, "col": 1, "label": "A2", "roi": [7, 0, 12, 5], "status": "tntc", "reviewed": False,
                 "notes": "", "result": {"points": [], "count": 900, "method": "watershed", "params": {},
                                         "flags": ["tntc"], "area_stats": {"coverage": 0.8}}},
            ],
        }],
        "method": "watershed", "params": {}, "created": 1.0, "modified": 2.0,
    }
    path = tmp_path / "old.bacounter.json"
    path.write_text(json.dumps(v1), encoding="utf-8")
    s = load_session(path)
    assert s.migrated_from == 1 and s.schema_version == 2
    p = s.plates[0]
    assert p.grid.source == "manual" and p.grid.col_vec == pytest.approx([7.0, 0.0])
    a1, a2 = p.spots["A1"], p.spots["A2"]
    assert a1.review is not None and a1.review.count == 2 and a1.review.note == "checked"
    assert a2.review is None and a2.auto.status is Status.TNTC and a2.auto.raw_count == 900
    assert "roi" not in json.dumps(s.to_dict())
    save_session(s, tmp_path / "new.json")
    again = load_session(tmp_path / "new.json")
    assert again.plates[0].spots["A1"].final().count == 2


def test_atomic_save_with_relative_image_path(tmp_path):
    img_dir = tmp_path / "scans"
    img_dir.mkdir()
    (img_dir / "x.tif").write_bytes(b"0")
    from bacounter.model import ScanInfo

    s = Session(scan=ScanInfo(path=str(img_dir / "x.tif")))
    out = tmp_path / "results" / "x" / "session.json"
    save_session(s, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["scan"]["path"] == "../../scans/x.tif"
    assert not [p for p in out.parent.iterdir() if p.name.endswith(".tmp")]
    assert Path(load_session(out).scan.path) == (img_dir / "x.tif").resolve()


def test_review_survives_recount_and_regrid():
    spots = {"A1": Spot(n=5), "B2": Spot(n=7)}
    img, _ = make_scan(PlateSpec(spots=spots, palette="amber_lb"), dpi=300, seed=21)
    first = analyse_image(loaded(img, 300))
    rec = first.plates[0].spots["A1"]
    rec.review = Review(count=6, note="one hidden under glare", by="tester",
                        auto_raw_count=rec.auto.raw_count, auto_engine_version=rec.auto.engine_version)
    # Recount with a different configuration: auto changes, review stays.
    cfg = PipelineConfig.from_dict({"count": {"countable_max": 2}})
    second = analyse_image(loaded(img, 300), cfg, previous=first)
    r2 = second.plates[0].spots["A1"]
    assert r2.auto.status is Status.DENSE and r2.auto.raw_count == 5
    assert r2.review.count == 6 and r2.final().count == 6 and r2.final().status is Status.OK
    # Regrid by hand (shift by one pitch): auto moves, the review keyed by well stays.
    grid = second.plates[0].grid
    from bacounter.model import GridSpec

    shifted = GridSpec(origin=[grid.origin[0] + grid.col_vec[0], grid.origin[1] + grid.col_vec[1]],
                       col_vec=list(grid.col_vec), row_vec=list(grid.row_vec))
    second.scan.px_per_mm = 300 / 25.4
    regrid_plate(img, second, second.plates[0].label, shifted, cfg)
    p = second.plates[0]
    assert p.grid.source == "manual"
    assert p.spots["A1"].review.count == 6
    assert p.spots["A1"].auto.raw_count == 0  # A2's empty droplet now sits under "A1"
    third = analyse_image(loaded(img, 300), cfg, previous=second)
    assert third.plates[0].grid.source == "manual"  # manual grid kept on recount
    assert third.plates[0].spots["A1"].review.count == 6


def test_dtype_normalisation_is_fixed_not_per_image():
    a = np.full((4, 4), 32768, dtype=np.uint16)
    b = np.array([[0, 65535]], dtype=np.uint16)
    assert to_rgb_uint8(a)[0, 0, 0] == 128  # same value -> same output, regardless of the image max
    assert to_rgb_uint8(b)[0, 1, 0] == 255
    assert to_rgb_uint8(np.full((2, 2, 3), 0.5, dtype=np.float32))[0, 0, 0] == 128


def test_calibration_rules():
    assert calibrate(600, 600 / 25.4 * 1.01).source == "dpi"
    c = calibrate(72, 600 / 25.4)
    assert c.source == "plate_geometry" and c.mismatch
    assert calibrate(None, 23.0).source == "plate_geometry"
    assert calibrate(600, None, override_px_per_mm=20.0).source == "config"
    with pytest.raises(ValueError):
        calibrate(None, None)


def test_config_rejects_unknown_options():
    with pytest.raises(ValueError):
        PipelineConfig.from_dict({"count": {"no_such_option": 1}})
    with pytest.raises(ValueError):
        PipelineConfig.from_dict({"export": {"tntc_value": "zero"}})
