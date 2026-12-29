"""Tests for microscopy/tools/drive_viewer.py (executable surface map & browser verification CLI)."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from microscopy.tools.drive_viewer import SURFACES, find_chromium

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "drive_viewer.py"


def _run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120)


def test_doctor_emits_valid_json_and_known_surfaces():
    r = _run_cli("doctor")
    assert r.returncode in (0, 2), r.stderr
    data = json.loads(r.stdout)
    assert data["status"] in ("ready", "blocked")
    assert data["ok"] == (r.returncode == 0)
    assert set(data["surfaces"]) == set(SURFACES)
    assert data["demo_importable"] is True


def test_check_http_only_covers_all_mapped_surfaces():
    r = _run_cli("check", "--surface", "all", "--http-only")
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(r.stdout)
    assert data["ok"] is True
    assert data["status"] == "passed"
    for name in SURFACES:
        routes = data["surfaces"][name]["http"]
        assert routes and all(item["ok"] for item in routes), routes


def test_up_and_down_preserves_evidence_and_stops_owned_pid(tmp_path):
    work_dir = tmp_path / "work"
    evidence_dir = tmp_path / "evidence"
    marker = evidence_dir / "proof.txt"

    r_up = _run_cli("up", "--surface", "workbench", "--work-dir", str(work_dir), "--evidence-dir", str(evidence_dir))
    assert r_up.returncode == 0, r_up.stderr
    session = json.loads(r_up.stdout)
    assert session["ok"] is True
    assert session["url"].startswith("http://127.0.0.1:")
    assert session["pid"] > 0
    marker.write_text("survives teardown", encoding="utf-8")

    r_down = _run_cli("down", "--state", session["state_file"], "--clean-work-dir")
    assert r_down.returncode == 0, r_down.stderr
    down_data = json.loads(r_down.stdout)
    assert down_data["ok"] is True
    assert marker.read_text(encoding="utf-8") == "survives teardown"
    assert not work_dir.exists()


@pytest.mark.skipif(find_chromium() is None, reason="No Chromium/Chrome/Edge browser installed locally")
def test_check_full_browser_saves_reload_and_screenshots(tmp_path):
    evidence = tmp_path / "evidence"
    r = _run_cli("check", "--surface", "all", "--evidence-dir", str(evidence))
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(r.stdout)
    assert data["ok"] is True
    assert data["status"] == "passed"
    wb_browser = data["surfaces"]["workbench"]["browser"][0]
    assert wb_browser["ok"] is True
    assert wb_browser["interactive"]["reloaded_note_matches"] is True
    assert wb_browser["interactive"]["stored_ops"] >= 1
    assert Path(wb_browser["screenshot"]).is_file()
    assert Path(wb_browser["screenshot"]).stat().st_size > 0
