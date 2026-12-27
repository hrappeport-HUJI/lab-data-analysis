"""Batch CLI, exports, dilution join, web review API and the Lab Hub glue."""

from __future__ import annotations

import csv
import json
import threading
import urllib.request

import pytest

from bacounter.cli import main
from bacounter.config import CountConfig
from bacounter.dilutions import DilutionTable, inconsistent_keys
from bacounter.model import Status
from bacounter.session import load_session


def _rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return {(r["scan"], r["plate"], r["well"]): r for r in csv.DictReader(handle)}


@pytest.fixture(scope="module")
def run_out(small_scan_files, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    root = small_scan_files
    rc = main(["run", str(root / "scans"), "--out", str(out), "--plates", str(root / "plates.csv"),
               "--dilutions", str(root / "dilution_plates.csv")])
    assert rc == 0
    return out


def test_run_writes_every_output(run_out):
    for rel in ("counts.csv", "manifest.json", "review.html", "scan_a/session.json", "scan_a/counts.csv",
                "scan_a/counts.xlsx", "scan_a/overlay_P1.png", "scan_a/plate_P1.jpg", "scan_b/overlay_P2.png"):
        assert (run_out / rel).is_file(), rel
    manifest = json.loads((run_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["engine"] == "classical" and manifest["scans"][0]["px_per_mm_source"] == "dpi"
    assert manifest["config"]["count"]["countable_max"] is None
    rows = _rows(run_out / "counts.csv")
    assert len(rows) == 192
    assert rows[("scan_a", "P1", "B1")]["count"] == "5"
    assert rows[("scan_a", "P1", "A2")]["value"] == "TNTC" and rows[("scan_a", "P1", "A2")]["raw_count"] != ""
    assert rows[("scan_b", "P2", "A1")]["count"] == "6"


def test_xlsx_keeps_v1_layout(run_out):
    from openpyxl import load_workbook

    wb = load_workbook(run_out / "scan_a" / "counts.xlsx")
    assert wb.sheetnames == ["grid_P1", "counts", "metadata"]
    grid = wb["grid_P1"]
    assert grid["B2"].value == 40 or abs(int(grid["B2"].value) - 40) <= 6  # A1
    assert grid["C2"].value == "TNTC"  # A2
    header = [c.value for c in wb["counts"][1]][:10]
    assert header == ["plate", "well", "row", "col", "count", "status", "flags", "method", "reviewed", "n_points"]


def test_cfu_per_ml_and_dilution_flag(run_out):
    rows = _rows(run_out / "counts.csv")
    b1 = rows[("scan_a", "P1", "B1")]
    assert float(b1["total_dilution"]) == 1e5 and float(b1["cfu_per_mL"]) == pytest.approx(5 * 1e5 * 1000 / 5)
    assert b1["medium"] == "LB" and b1["label"] == "P1 B1"
    assert rows[("scan_a", "P1", "A2")]["cfu_per_mL"] == ""  # TNTC: no CFU unless configured
    # Column 1: 40 / 5 / 1 across 10x steps is consistent; column 2: 8 and 8 is not.
    for w in ("A1", "B1", "C1"):
        assert "dilution_inconsistent" not in rows[("scan_a", "P1", w)]["flags"]
    for w in ("B2", "C2"):
        assert "dilution_inconsistent" in rows[("scan_a", "P1", w)]["flags"]
    assert rows[("scan_b", "P2", "A1")]["dilution_plate"] == ""


def test_dilution_rules_unit():
    cfg = CountConfig()
    table = DilutionTable.from_rows([
        {"dilution_plate": "P9", "well": "A1", "total_dilution": "1e-4", "plated_uL": "10"},
        {"dilution_plate": "P9", "well": "B1", "total_dilution": "1e5", "cfu_per_mL_factor": "2e7"},
    ])
    assert table.lookup("P9", "a1").total_dilution == 1e4 and table.lookup("P9", "A1").factor == 1e6
    assert table.lookup("P9", "B1").factor == 2e7
    assert table.lookup("P9", "A1").group == table.lookup("P9", "B1").group

    def item(key, d, status, count):
        return {"key": key, "group": "g", "dilution": d, "status": status, "count": count}

    ok = [item(1, 1e4, Status.OK, 50), item(2, 1e5, Status.OK, 6), item(3, 1e6, Status.EMPTY, 0)]
    assert inconsistent_keys(ok, cfg) == set()
    flat = [item(1, 1e4, Status.OK, 50), item(2, 1e5, Status.OK, 45)]
    assert inconsistent_keys(flat, cfg) == {1, 2}
    crowded = [item(1, 1e4, Status.OK, 3), item(2, 1e5, Status.TNTC, None)]
    assert inconsistent_keys(crowded, cfg) == {1, 2}
    noisy = [item(1, 1e4, Status.OK, 2), item(2, 1e5, Status.OK, 1)]
    assert inconsistent_keys(noisy, cfg) == set()  # Poisson noise at tiny counts is not flagged


def test_rerun_is_idempotent_and_force_keeps_reviews(run_out, small_scan_files):
    from bacounter.web_review import apply_review

    session_path = run_out / "scan_a" / "session.json"
    before = session_path.read_text(encoding="utf-8")
    apply_review(run_out, "scan_a", "P1", "D4", {"count": 4, "note": "fourth colony at rim"}, by="tester")
    root = small_scan_files
    args = ["run", str(root / "scans"), "--out", str(run_out), "--plates", str(root / "plates.csv"),
            "--dilutions", str(root / "dilution_plates.csv")]
    assert main(args) == 0
    s = load_session(session_path)
    assert s.plates[0].spots["D4"].review.count == 4  # unchanged scan: skipped, review kept
    assert main(args + ["--force"]) == 0
    s = load_session(session_path)
    d4 = s.plates[0].spots["D4"]
    assert d4.review.count == 4 and d4.review.by == "tester" and d4.auto.raw_count == 3
    assert d4.final().count == 4
    rows = _rows(run_out / "counts.csv")
    assert rows[("scan_a", "P1", "D4")]["count"] == "4" and rows[("scan_a", "P1", "D4")]["raw_count"] == "3"
    assert rows[("scan_a", "P1", "D4")]["reviewed"] == "True"
    assert before != session_path.read_text(encoding="utf-8")
    apply_review(run_out, "scan_a", "P1", "D4", None)
    assert load_session(session_path).plates[0].spots["D4"].review is None


def test_web_review_api_round_trip(run_out):
    from bacounter.web_review import make_server

    httpd = make_server(run_out, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        payload = json.loads(urllib.request.urlopen(base + "/api/payload").read())
        scan = next(s for s in payload["scans"] if s["name"] == "scan_a")
        plate = scan["plates"][0]
        f6 = next(s for s in plate["spots"] if s["well"] == "F6")
        assert f6["flags"] and f6["review"] is None and plate["drop_r"] > 0
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "BaCounter review" in page and "__BACOUNTER_PAYLOAD__" not in page
        assert urllib.request.urlopen(base + "/" + plate["image"]).status == 200
        pts = [f6["c"], [f6["c"][0] + 5, f6["c"][1]]]
        body = json.dumps({"scan": "scan_a", "plate": "P1", "well": "F6", "by": "web",
                           "review": {"points": pts, "note": "two"}}).encode("utf-8")
        req = urllib.request.Request(base + "/api/review", data=body, headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req).read())["ok"] is True
        bad = urllib.request.Request(base + "/api/review", data=b'{"scan": "../etc", "plate": "1", "well": "A1"}')
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(bad)
        assert err.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/scan_a/session.json")
        assert err.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
    rec = load_session(run_out / "scan_a" / "session.json").plates[0].spots["F6"]
    assert rec.review.by == "web" and rec.final().count == 2 and rec.auto.raw_count == 1
    assert len(rec.review.points) == 2
    assert _rows(run_out / "counts.csv")[("scan_a", "P1", "F6")]["count"] == "2"
    assert '"F6"' in (run_out / "review.html").read_text(encoding="utf-8")


def test_import_reviews_from_static_page(run_out, tmp_path):
    from bacounter.web_review import import_reviews

    path = tmp_path / "reviews.json"
    path.write_text(json.dumps({"by": "labmate", "reviews": [
        {"scan": "scan_b", "plate": "P2", "well": "H12", "review": {"status": "unreadable", "note": "smudge"}},
    ]}), encoding="utf-8")
    assert import_reviews(run_out, path) == 1
    rec = load_session(run_out / "scan_b" / "session.json").plates[0].spots["H12"]
    assert rec.final().status is Status.UNREADABLE and rec.review.by == "labmate"
    assert _rows(run_out / "counts.csv")[("scan_b", "P2", "H12")]["value"] == "NA"


def test_hub_spotplate_type(small_scan_files, tmp_path):
    from microscopy.position_viewer.experiment_types import get_experiment_type, list_experiment_types

    assert "spotplate" in [t["id"] for t in list_experiment_types()]
    spec = get_experiment_type("spotplate")
    assert spec.viewer_kind == "static_artifacts" and spec.map_kind == "plates"
    raw = small_scan_files / "scans"
    scan = spec.scan_fn(str(raw))
    assert scan["n_scans"] == 2 and scan["n_plates"] == 2
    assert scan["dilutions_csv"].endswith("dilution_plates.csv")
    rows = scan["plate_rows"]
    rows[0].update(label="P1", dilution_plate="P1")
    cfg = spec.job_config_fn({"plate_rows": rows, "presets": ["bacounter_count"]}, raw_path=raw,
                             run_out=tmp_path / "output", scan=scan)
    assert cfg["plates_csv"] and cfg["dilutions_csv"]
    messages = []
    summary = spec.run_fn(cfg, exp_name="test", progress_cb=messages.append)
    assert summary["n_plates"] == 2 and summary["n_colonies"] > 0 and summary["n_flagged"] > 0
    assert summary["artifacts"]["viewer"] == "review.html"
    for rel in summary["artifacts"].values():
        assert (tmp_path / "output" / rel).is_file(), rel
    assert "executed_commit" in summary and messages
