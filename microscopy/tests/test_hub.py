"""Tests for the multi-experiment NQB Lab Experiment Hub, folder browser, ScanLag, and /exp/<id>/ routing."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
from threading import Thread
import time

import numpy as np
import pytest
import tifffile

from microscopy.position_viewer import server as viewer
from microscopy.position_viewer.hub import browse_directories
from microscopy.storage import write_json


@contextmanager
def listening(*roots, **options):
    options.setdefault("port", 0)
    with viewer.FastThreadingHTTPServer(roots, **options) as srv:
        thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield srv
        finally:
            srv.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def http_req(port, path, *, method="GET", body=None, headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, resp.headers, data
    finally:
        conn.close()


def _make_cache(root, pos="0", condition="Control"):
    folder = root / pos
    write_json(
        folder / "tracking.json",
        {
            "condition": condition,
            "times": [0.0, 300.0],
            "frames": [0, 1],
            "height": 32,
            "width": 32,
            "records": [
                {
                    "founder_id": f"{pos}_f1",
                    "x": 16.0,
                    "y": 16.0,
                    "decision": "divided",
                    "last_single_frame": 0,
                    "division_frame": 1,
                    "event_frame": 1,
                    "baseline_frame": 0,
                }
            ],
        },
    )
    write_json(folder / "channels.json", {"Phase": [0, 1]})
    np.save(folder / "Phase-2048.npy", np.full((2, 32, 32), 1000, dtype=np.uint16))
    write_json(folder / "anchors.json", [[[16.0, 16.0]], [[16.0, 16.0]]])
    return folder


def _make_raw_experiment(root):
    for pos_name, intensity in (("Pos0", 500), ("Pos1", 800)):
        pdir = root / pos_name
        pdir.mkdir(parents=True, exist_ok=True)
        for t in range(3):
            img = np.full((48, 48), intensity, dtype=np.uint16)
            img[16:32, 16:32] = intensity + 2000 + t * 200
            tifffile.imwrite(pdir / f"img_00000000{t}_Phase_000.tif", img)
    return root


def test_browse_directories(tmp_path):
    root_listing = browse_directories("")
    assert root_listing["path"] == ""
    assert root_listing["parent"] is None
    assert len(root_listing["dirs"]) >= 1
    assert len(root_listing["drives"]) >= 1
    assert isinstance(root_listing["shortcuts"], list)
    assert root_listing["breadcrumbs"] == []

    raw = _make_raw_experiment(tmp_path / "exp_raw")
    res = browse_directories(str(raw))
    assert res["pos_dirs"] == 2
    assert [d["name"] for d in res["dirs"]] == ["Pos0", "Pos1"]
    assert all(d["is_pos"] is True for d in res["dirs"])
    assert len(res["breadcrumbs"]) >= 2
    assert res["breadcrumbs"][-1]["name"] == "exp_raw"

    sub = browse_directories(str(raw / "Pos0"))
    assert sub["tiff_count"] == 3
    assert sub["total_files"] == 3
    assert len(sub["files"]) == 3
    assert all(f["ext"] == ".tif" and f["size"] > 0 for f in sub["files"])
    assert sub["parent"] == str(raw.resolve())

    with pytest.raises(FileNotFoundError):
        browse_directories(str(tmp_path / "does_not_exist"))


def test_discover_nested_micromanager_acquisition_root(tmp_path):
    from microscopy.onboarding import discover_raw_experiment

    outer = tmp_path / "KLYEPEC_TBLS_PI_12_11_26"
    acq = outer / "KLYEPECTBLsPI_1"
    for pos_name in ("Pos0", "Pos1"):
        pdir = acq / pos_name
        pdir.mkdir(parents=True, exist_ok=True)
        for t in range(2):
            img = np.full((16, 16), 500 + t * 50, dtype=np.uint16)
            tifffile.imwrite(pdir / f"img_00000000{t}_GFP_000.tif", img)
            tifffile.imwrite(pdir / f"img_00000000{t}_PhaseDAPI_000.tif", img)

    # Selecting the outer wrapper folder auto-unwraps to KLYEPECTBLsPI_1
    res = discover_raw_experiment(outer)
    assert res["raw_root"] == str(acq.resolve())
    assert res["fields"] == ["0", "1"]
    assert res["channels"] == ["GFP", "PhaseDAPI"]
    assert res["structure_channel"] == "PhaseDAPI"

    # Adding a second acquisition folder inside outer yields a clear error
    acq2 = outer / "KLYEPECTBLsPI_2" / "Pos0"
    acq2.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(acq2 / "img_000000000_PhaseDAPI_000.tif", np.zeros((16, 16), dtype=np.uint16))
    with pytest.raises(ValueError, match="Found multiple acquisition folders"):
        discover_raw_experiment(outer)


def test_hub_default_dataset_and_path_preserving_auth(tmp_path, monkeypatch):
    cache = tmp_path / "klyepec_cache"
    _make_cache(cache, pos="0", condition="KLYEPEC")
    reviews_db = tmp_path / "reviews.sqlite"
    hub_dir = tmp_path / "hub"

    monkeypatch.setattr(viewer, "access_key", lambda: "k" * 32)
    with listening(
        cache,
        reviews_db=reviews_db,
        hub_dir=hub_dir,
        default_name="KLYEPEC v2",
        default_owner="Alice",
        allow_clients=["100.64.0.0/10"],
    ) as srv:
        port = srv.server_port
        # Path-preserving ?key= redirect on /hub and /exp/<id>/position
        st, hdrs, _ = http_req(port, f"/hub?key={'k' * 32}")
        assert st == 303
        assert hdrs["Location"] == "/hub"
        cookie = hdrs["Set-Cookie"].split(";")[0]

        st, hdrs, _ = http_req(port, f"/exp/klyepec-v2/position?key={'k' * 32}&pos=0")
        assert st == 303
        assert hdrs["Location"] == "/exp/klyepec-v2/position?pos=0"

        # Hub HTML & API work with cookie
        st, _, body = http_req(port, "/hub", headers={"Cookie": cookie})
        assert st == 200 and b"NQB Lab Experiment Hub" in body

        st, _, body = http_req(port, "/hub-api/experiments", headers={"Cookie": cookie})
        assert st == 200
        exps = json.loads(body)["experiments"]
        assert len(exps) == 1
        assert exps[0]["id"] == "klyepec-v2"
        assert exps[0]["owner"] == "Alice"
        assert exps[0]["status"] == "ready"
        assert exps[0]["n_positions"] == 1
        assert exps[0]["n_founders"] == 1

        # /exp/<id> redirects to /exp/<id>/position
        st, hdrs, _ = http_req(port, "/exp/klyepec-v2", headers={"Cookie": cookie})
        assert st == 303 and hdrs["Location"] == "/exp/klyepec-v2/position"

        # /exp/<id>/position-data/meta includes hub_enabled + experiment_name
        st, _, body = http_req(port, "/exp/klyepec-v2/position-data/meta?pos=0", headers={"Cookie": cookie})
        assert st == 200
        meta = json.loads(body)
        assert meta["hub_enabled"] is True
        assert meta["experiment_name"] == "KLYEPEC v2"

        # Save a review via /exp/<id>/position-data/review and verify report & Hub counts
        st, _, body = http_req(
            port,
            "/exp/klyepec-v2/position-data/review",
            method="POST",
            headers={"Cookie": cookie},
            body={
                "pos": "0",
                "founder_id": "0_f1",
                "expected_revision": 0,
                "action": "set_event",
                "decision": "no_division",
                "full_window_verified": True,
                "failure_tags": ["false_division"],
                "primary_tag": "false_division",
                "actor": "Bob",
            },
        )
        assert st == 200
        assert json.loads(body)["revision"] == 1

        # Live review count updates on Hub listing
        st, _, body = http_req(port, "/hub-api/experiments", headers={"Cookie": cookie})
        assert json.loads(body)["experiments"][0]["n_reviewed"] == 1

        # Review report endpoints: JSON, Markdown, CSV
        st, _, body = http_req(port, "/hub-api/experiments/klyepec-v2/report?format=json", headers={"Cookie": cookie})
        assert st == 200
        rep = json.loads(body)["report"]
        assert rep["summary"]["n_reviewed"] == 1
        assert rep["failure_mode_pareto"][0]["tag"] == "false_division"

        st, hdrs, body = http_req(port, "/hub-api/experiments/klyepec-v2/report?format=md", headers={"Cookie": cookie})
        assert st == 200 and b"Review-to-Iteration Report" in body
        assert "attachment;" in hdrs["Content-Disposition"]

        st, hdrs, body = http_req(port, "/hub-api/experiments/klyepec-v2/report?format=csv", headers={"Cookie": cookie})
        assert st == 200 and b"false_division" in body
        assert "attachment;" in hdrs["Content-Disposition"]


def test_hub_standalone_end_to_end_onboarding_job(tmp_path):
    raw_dir = _make_raw_experiment(tmp_path / "bobs_usb")
    hub_dir = tmp_path / "hub"

    with listening(hub_dir=hub_dir, no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        assert srv.links[0].endswith("/hub")

        # Root '/' serves Hub HTML in hub-only mode
        st, _, body = http_req(port, "/")
        assert st == 200 and b"NQB Lab Experiment Hub" in body

        # Presets catalog
        st, _, body = http_req(port, "/hub-api/presets")
        assert st == 200
        names = [p["name"] for p in json.loads(body)["presets"]]
        assert "raw_viewer" in names and "founder_v2" in names

        # Step 1: scan raw folder
        st, _, body = http_req(port, "/hub-api/scan", method="POST", body={"raw_dir": str(raw_dir)})
        assert st == 200
        scan = json.loads(body)
        assert scan["n_positions"] == 2
        assert scan["structure_channel"] == "Phase"

        # Step 2 + 3: submit experiment with position map and presets
        st, _, body = http_req(
            port,
            "/hub-api/experiments",
            method="POST",
            body={
                "name": "Bob Ampicillin Test",
                "owner": "Bob",
                "raw_dir": str(raw_dir),
                "presets": ["raw_viewer"],
                "position_rows": [
                    {"pos": "0", "condition": "Control", "strain": "WT"},
                    {"pos": "1", "condition": "Amp 5ug/mL", "strain": "WT"},
                ],
                "frame_interval_s": 300,
                "use_omnipose": False,
                "allow_threshold_fallback": True,
            },
        )
        assert st == 201
        created = json.loads(body)
        exp_id = created["id"]
        assert exp_id == "bob-ampicillin-test"

        # Poll until background worker completes
        deadline = time.monotonic() + 30
        exp = created
        while time.monotonic() < deadline and exp["status"] in {"queued", "running"}:
            time.sleep(0.1)
            st, _, body = http_req(port, f"/hub-api/experiments/{exp_id}")
            assert st == 200
            exp = json.loads(body)
        assert exp["status"] == "ready", exp
        assert exp["n_positions"] == 2
        assert exp["viewer_url"] == f"/exp/{exp_id}/position"

        # Mounted viewer serves Bob's experiment with his condition labels
        st, _, body = http_req(port, f"/exp/{exp_id}/position")
        assert st == 200 and b"Position viewer" in body

        st, _, body = http_req(port, f"/exp/{exp_id}/data-explorer")
        assert st == 200 and b"Founder Data Explorer" in body

        st, _, body = http_req(port, f"/exp/{exp_id}/position-data/list")
        assert st == 200
        pos_list = json.loads(body)
        assert [p["pos"] for p in pos_list] == ["0", "1"]
        assert pos_list[0]["condition"] == "Control"
        assert pos_list[1]["condition"] == "Amp 5ug/mL"
        assert pos_list[0]["strain"] == "WT"

        # Unregister from Hub (raw TIFFs untouched!)
        st, _, body = http_req(port, f"/hub-api/experiments/{exp_id}", method="DELETE")
        assert st == 200 and json.loads(body)["deleted"] is True
        assert (raw_dir / "Pos0" / "img_000000000_Phase_000.tif").is_file()
        assert http_req(port, f"/exp/{exp_id}/position")[0] == 404


def test_hub_user_folders_and_experiment_rename_persists(tmp_path):
    cache = tmp_path / "exp_cache"
    _make_cache(cache, pos="0", condition="KLYEPEC")
    reviews_db = tmp_path / "reviews.sqlite"
    hub_dir = tmp_path / "hub"

    with listening(
        cache,
        reviews_db=reviews_db,
        hub_dir=hub_dir,
        default_name="KLYEPEC v2",
        no_auth=True,
        preload_ram=False,
    ) as srv:
        port = srv.server_port

        # Default user folder is "Hagai" with the default experiment inside
        st, _, body = http_req(port, "/hub-api/users")
        assert st == 200
        users = json.loads(body)["users"]
        assert [u["name"] for u in users] == ["Hagai"]
        assert users[0]["experiment_count"] == 1
        assert (hub_dir / "users" / "hagai").is_dir()

        # Cannot delete a non-empty user folder
        st, _, body = http_req(port, "/hub-api/users/Hagai", method="DELETE")
        assert st == 400

        # Create a new user folder "Bob"
        st, _, body = http_req(port, "/hub-api/users", method="POST", body={"name": "Bob"})
        assert st == 201
        assert json.loads(body)["name"] == "Bob"
        assert (hub_dir / "users" / "bob").is_dir()

        # Duplicate user (case-insensitive) rejected
        st, _, _ = http_req(port, "/hub-api/users", method="POST", body={"name": "bob"})
        assert st == 400

        # Rename experiment and move it to Bob's folder via PATCH
        st, _, body = http_req(
            port,
            "/hub-api/experiments/klyepec-v2",
            method="PATCH",
            body={"name": "KLYEPEC Renamed", "owner": "Bob"},
        )
        assert st == 200
        updated = json.loads(body)
        assert updated["name"] == "KLYEPEC Renamed"
        assert updated["owner"] == "Bob"

        # Viewer meta reflects renamed experiment immediately (cache invalidated)
        st, _, body = http_req(port, "/exp/klyepec-v2/position-data/meta?pos=0")
        assert st == 200
        assert json.loads(body)["experiment_name"] == "KLYEPEC Renamed"

        # Empty "Hagai" folder can now be deleted, while "Bob" cannot
        st, _, _ = http_req(port, "/hub-api/users/Bob", method="DELETE")
        assert st == 400
        st, _, body = http_req(port, "/hub-api/users/Hagai", method="DELETE")
        assert st == 200 and json.loads(body)["deleted"] is True

    # Restart server pointing to the same hub_dir & cache: custom name & owner persist!
    with listening(
        cache,
        reviews_db=reviews_db,
        hub_dir=hub_dir,
        default_name="KLYEPEC v2",
        no_auth=True,
        preload_ram=False,
    ) as srv2:
        port2 = srv2.server_port
        st, _, body = http_req(port2, "/hub-api/experiments")
        assert st == 200
        exps = json.loads(body)["experiments"]
        assert len(exps) == 1
        assert exps[0]["name"] == "KLYEPEC Renamed"
        assert exps[0]["owner"] == "Bob"

        st, _, body = http_req(port2, "/exp/klyepec-v2/position-data/meta?pos=0")
        assert st == 200
        assert json.loads(body)["experiment_name"] == "KLYEPEC Renamed"


def _make_scanlag_raw(root):
    sdir = root / "Scanner1"
    sdir.mkdir(parents=True, exist_ok=True)
    img = np.full((32, 32), 200, dtype=np.uint8)
    for hhmm in ("1000", "1030", "1100"):
        tifffile.imwrite(sdir / f"exp1_1-5.1u_20260412_{hhmm}.tiff", img)
    return root


def test_scanlag_conditions_csv_and_browse_detection(tmp_path):
    from microscopy.position_viewer.experiment_types import write_scanlag_conditions_csv

    raw = _make_scanlag_raw(tmp_path / "scanlag_raw")
    res = browse_directories(str(raw / "Scanner1"))
    assert res["scanlag_scans"] == 3

    out_csv = tmp_path / "out" / "conditions.csv"
    rows = [
        {"scanner": "Scanner1", "plate": "1", "condition": "Control", "strain": "WT", "replicate": "", "exclude": False},
        {"scanner": "Scanner1", "plate": "2", "condition": "Control", "strain": "WT", "replicate": "", "exclude": False},
        {"scanner": "Scanner1", "plate": "3", "condition": "Control", "strain": "WT", "replicate": "", "exclude": False},
        {"scanner": "Scanner1", "plate": "4", "condition": "Amp 5ug", "strain": "WT", "replicate": "", "exclude": False},
        {"scanner": "Scanner1", "plate": "5", "condition": "", "strain": "", "replicate": "", "exclude": True},
        {"scanner": "Scanner1", "plate": "6", "condition": "", "strain": "", "replicate": "", "exclude": True},
    ]
    csv_path, excludes = write_scanlag_conditions_csv(rows, out_csv)
    assert csv_path == out_csv and out_csv.is_file()
    assert excludes == ["Scanner1:5-6"]
    text = out_csv.read_text(encoding="utf-8")
    assert "condition,scanner,plates,strain" in text
    assert "replicate" not in text  # empty extra column dropped
    assert "Control,Scanner1,1-3,WT" in text
    assert "Amp 5ug,Scanner1,4,WT" in text


def test_hub_experiment_types_and_scanlag_artifacts(tmp_path, monkeypatch):
    from pathlib import Path
    from microscopy.position_viewer import experiment_types as exp_types

    raw_dir = _make_scanlag_raw(tmp_path / "scanlag_exp")
    hub_dir = tmp_path / "hub"

    def fake_scanlag_job(cfg, *, exp_name="", progress_cb=None, cancel_event=None, register_proc=None):
        out = Path(cfg["out_dir"])
        (out / "analysis").mkdir(parents=True, exist_ok=True)
        (out / "density").mkdir(parents=True, exist_ok=True)
        (out / "analysis" / "viewer.html").write_text(
            "<!doctype html><html><body><h1>ScanLag Viewer</h1><script>console.log(1)</script></body></html>",
            encoding="utf-8",
        )
        (out / "analysis" / "histograms.html").write_text(
            "<!doctype html><html><body><h1>Histograms</h1></body></html>",
            encoding="utf-8",
        )
        (out / "density" / "index.html").write_text(
            "<!doctype html><html><body><h1>Density</h1></body></html>",
            encoding="utf-8",
        )
        (out / "density" / "plate1.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
        return {
            "n_scanners": 1,
            "n_plates": 4,
            "n_colonies": 128,
            "n_conditions": 2,
            "n_flagged": 1,
            "artifacts": {
                "viewer": "analysis/viewer.html",
                "histograms": "analysis/histograms.html",
                "density": "density/index.html",
            },
        }

    monkeypatch.setattr(exp_types, "run_scanlag_job", fake_scanlag_job)

    with listening(hub_dir=hub_dir, no_auth=True, preload_ram=False) as srv:
        port = srv.server_port

        # Experiment types endpoint lists microscopy and scanlag
        st, _, body = http_req(port, "/hub-api/types")
        assert st == 200
        types_list = json.loads(body)["types"]
        type_ids = [t["id"] for t in types_list]
        assert "microscopy" in type_ids and "scanlag" in type_ids
        sl_spec = next(t for t in types_list if t["id"] == "scanlag")
        assert sl_spec["viewer_kind"] == "static_artifacts"
        assert "scanlag_full" in [p["name"] for p in sl_spec["presets"]]

        # ScanLag scan endpoint
        st, _, body = http_req(
            port,
            "/hub-api/scan",
            method="POST",
            body={"experiment_type": "scanlag", "raw_dir": str(raw_dir), "plates_per_scanner": 6},
        )
        assert st == 200
        scan = json.loads(body)
        assert scan["experiment_type"] == "scanlag"
        assert scan["n_scanners"] == 1
        assert scan["total_scans"] == 3
        assert scan["n_plates"] == 6
        assert scan["scanners"][0]["interval_min"] == 30.0

        # Submit ScanLag experiment (with space in owner name to verify %20 encoding!)
        st, _, body = http_req(
            port,
            "/hub-api/experiments",
            method="POST",
            body={
                "experiment_type": "scanlag",
                "name": "Plate Lag Test",
                "owner": "Lab Team",
                "raw_dir": str(raw_dir),
                "presets": ["scanlag_full"],
                "detector": "unet",
                "plate_rows": [
                    {"scanner": "1-5.1u", "plate": "1", "condition": "Ctrl", "exclude": False},
                    {"scanner": "1-5.1u", "plate": "6", "condition": "", "exclude": True},
                ],
            },
        )
        assert st == 201
        created = json.loads(body)
        exp_id = created["id"]
        assert created["experiment_type"] == "scanlag"

        deadline = time.monotonic() + 15
        exp = created
        while time.monotonic() < deadline and exp["status"] in {"queued", "running"}:
            time.sleep(0.05)
            st, _, body = http_req(port, f"/hub-api/experiments/{exp_id}")
            assert st == 200
            exp = json.loads(body)
        assert exp["status"] == "ready", exp
        assert exp["viewer_url"] == f"/exp/{exp_id}/files/analysis/viewer.html"
        assert exp["artifact_urls"]["histograms"] == f"/exp/{exp_id}/files/analysis/histograms.html"
        assert exp["summary"]["n_colonies"] == 128

        # /exp/<id> redirects to primary static artifact
        st, hdrs, _ = http_req(port, f"/exp/{exp_id}")
        assert st == 303 and hdrs["Location"] == f"/exp/{exp_id}/files/analysis/viewer.html"

        # Script-bearing HTML artifact gets sticky bar with %20 encoding, target=_top, and sandbox CSP
        st, hdrs, body = http_req(port, f"/exp/{exp_id}/files/analysis/viewer.html")
        assert st == 200
        assert b"ScanLag Viewer" in body
        assert b"NQB Lab Experiment Hub" in body
        assert b"#folder=Lab%20Team" in body
        assert b'target="_top"' in body
        assert "sandbox allow-scripts" in hdrs["Content-Security-Policy"]
        assert "allow-same-origin" not in hdrs["Content-Security-Policy"]

        # Script-free HTML report disables scripts while keeping same-origin image cookies working
        st, hdrs, body = http_req(port, f"/exp/{exp_id}/files/density/index.html")
        assert st == 200
        assert "script-src 'none'" in hdrs["Content-Security-Policy"]

        # Binary asset served cleanly without injection
        st, hdrs, body = http_req(port, f"/exp/{exp_id}/files/density/plate1.png")
        assert st == 200
        assert body == b"\x89PNG\r\n\x1a\nFAKEPNG"

        # Path traversal outside out_dir rejected
        st, _, _ = http_req(port, f"/exp/{exp_id}/files/../../hub.sqlite")
        assert st in (403, 404)


def test_omnipose_segment_stack_and_condition_vs_strain(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path
    from microscopy import fast_omnipose, onboarding

    raw_dir = _make_raw_experiment(tmp_path / "cond_vs_strain_raw")
    out_dir = tmp_path / "cond_vs_strain_out"
    pos_map = tmp_path / "position_map.csv"
    pos_map.write_text(
        "pos,condition,strain\n0,Control,WT\n1,Amp 5ug/mL,WT\n",
        encoding="utf-8",
    )

    called = {"frames": 0, "loads": 0}

    class FakeRunner:
        def __init__(self, **_kwargs):
            pass

        def gpu_session(self, *_args, **_kwargs):
            return nullcontext()

        def load_model(self):
            called["loads"] += 1
            return 0.0

        def segment_normalized_fp32(self, norm, **_kwargs):
            called["frames"] += 1
            m = np.zeros(norm.shape, dtype=np.int32)
            m[18:30, 18:30] = 1
            return m, 0.0, 0.0

    monkeypatch.setattr(fast_omnipose, "FastOmniposeRunner", FakeRunner)

    manifest = onboarding.run_onboarding(
        raw_dir,
        out_dir,
        position_map=pos_map,
        presets=["founder_v2"],
        frame_interval_s=300,
        use_omnipose=True,
        allow_threshold_fallback=False,
    )
    assert called["loads"] == 1
    assert called["frames"] >= 2
    res = manifest["results"]["founder_v2"]
    assert res["used_threshold_fallback"] is False
    assert res["segmentation_methods"] == {"0": "omnipose", "1": "omnipose"}

    cache_dir = Path(res["cache_dir"])
    t0 = json.loads((cache_dir / "0" / "tracking.json").read_bytes())
    t1 = json.loads((cache_dir / "1" / "tracking.json").read_bytes())
    assert t0["condition"] == "Control" and t0["strain"] == "WT"
    assert t1["condition"] == "Amp 5ug/mL" and t1["strain"] == "WT"
    assert t0["segmentation_method"] == "omnipose"


def test_delete_and_recreate_allocates_fresh_output_dir(tmp_path):
    raw_dir = _make_raw_experiment(tmp_path / "recreate_raw")
    hub_dir = tmp_path / "hub"

    with listening(hub_dir=hub_dir, no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        payload = {
            "name": "Repeat Exp",
            "owner": "Hagai",
            "raw_dir": str(raw_dir),
            "presets": ["raw_viewer"],
            "frame_interval_s": 300,
        }
        st, _, body = http_req(port, "/hub-api/experiments", method="POST", body=payload)
        assert st == 201
        first = json.loads(body)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and first["status"] in {"queued", "running"}:
            time.sleep(0.05)
            first = json.loads(http_req(port, f"/hub-api/experiments/{first['id']}")[2])
        assert first["status"] == "ready"

        # Delete from Hub, then recreate with the exact same name & owner
        st, _, _ = http_req(port, f"/hub-api/experiments/{first['id']}", method="DELETE")
        assert st == 200

        st, _, body = http_req(port, "/hub-api/experiments", method="POST", body=payload)
        assert st == 201
        second = json.loads(body)
        assert second["id"] != first["id"]
        assert second["out_dir"] != first["out_dir"]


def test_scanlag_conditions_csv_case_insensitive_and_layout_roundtrip(tmp_path):
    import csv
    import subprocess
    from microscopy.position_viewer.experiment_types import (
        find_scanlag_python,
        scanlag_code_dir,
        write_scanlag_conditions_csv,
    )

    out_csv = tmp_path / "conditions.csv"
    rows = [
        {"Scanner": "S1", "Plate": "1", "Plates": "ignored", "Condition": "Control", "Strain": "WT", "Exclude": "false"},
        {"Scanner": "S1", "Plate": "2", "Plates": "ignored", "Condition": "Control", "Strain": "WT", "Exclude": "0"},
        {"Scanner": "S1", "Plate": "3", "Plates": "ignored", "Condition": "Drug", "Strain": "WT", "Exclude": "no"},
        {"Scanner": "S1", "Plate": "6", "Condition": "Bad", "Exclude": "YES"},
    ]
    csv_path, excludes = write_scanlag_conditions_csv(rows, out_csv)
    assert csv_path == out_csv
    assert excludes == ["S1:6"]
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        assert reader.fieldnames.count("plates") == 1
        parsed_rows = list(reader)
    by_cond = {r["condition"]: r["plates"] for r in parsed_rows}
    assert by_cond == {"Control": "1-2", "Drug": "3"}

    # Fallback scanner grouping when zero conditions are labelled
    fb_csv, fb_excl = write_scanlag_conditions_csv(
        [{"scanner": "S1", "plate": "6", "condition": "", "exclude": True}],
        tmp_path / "fallback.csv",
        fallback_scanners=["S1"],
        plates_per_scanner=6,
    )
    assert fb_csv is not None and fb_excl == ["S1:6"]
    with fb_csv.open("r", encoding="utf-8", newline="") as handle:
        fb_rows = list(csv.DictReader(handle))
    assert fb_rows == [{"condition": "S1", "scanner": "S1", "plates": "1-5"}]

    # Round-trip through ScanLag's actual read_layout() using env-scanlag
    sl_py = find_scanlag_python()
    check_code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.append({str(scanlag_code_dir())!r}); "
        "from scanlag.analysis.conditions import read_layout; "
        f"df = read_layout(Path({str(out_csv)!r})); "
        "print(json.dumps(df.to_dict(orient='records')))"
    )
    res = subprocess.run([sl_py, "-c", check_code], capture_output=True, text=True, timeout=60)
    if res.returncode != 0 and "ModuleNotFoundError" in res.stderr:
        pytest.skip(f"ScanLag dependencies not installed in {sl_py}: {res.stderr.splitlines()[-1]}")
    assert res.returncode == 0, res.stderr
    entries = json.loads(res.stdout)
    assert entries == [
        {"condition": "Control", "scanner": "S1", "plate": 1},
        {"condition": "Control", "scanner": "S1", "plate": 2},
        {"condition": "Drug", "scanner": "S1", "plate": 3},
    ]


def test_scanlag_subprocess_args_and_retry_and_unc_and_frame_validation(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    from microscopy.position_viewer import experiment_types as exp_types

    # 1. UNC paths are blocked everywhere
    with pytest.raises(ValueError, match="UNC"):
        browse_directories(r"\\evil-server\share")

    # 2. Verify run_scanlag_job CLI flags (--max-colonies 500, stdin=DEVNULL) and job.log
    raw_dir = _make_scanlag_raw(tmp_path / "sl_cli_raw")
    out_dir = tmp_path / "sl_cli_out"
    cond_csv = out_dir / "conditions.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_csv.write_text("condition,scanner,plates\nCtrl,1-5.1u,1-5\n", encoding="utf-8")

    seen_cmds = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            assert kwargs.get("stdin") == subprocess.DEVNULL
            seen_cmds.append(list(cmd))
            if "scanlag_pipeline.py" in cmd[1]:
                (out_dir / "density").mkdir(parents=True, exist_ok=True)
                (out_dir / "density" / "density.csv").write_text("scanner,plate,est_colonies,verdict\n1-5.1u,1,42,ok\n", encoding="utf-8")
            elif "scanlag_analysis.py" in cmd[1]:
                (out_dir / "analysis").mkdir(parents=True, exist_ok=True)
                (out_dir / "analysis" / "all_colonies.csv").write_text("condition,plate\nCtrl,1\n", encoding="utf-8")
            elif "scanlag_viewer.py" in cmd[1]:
                (out_dir / "analysis" / "viewer.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
            self.stdout = iter(["step progress line\n"])

        def wait(self):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(exp_types.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(exp_types, "gpu_lock_disabled", lambda: True)

    summary = exp_types.run_scanlag_job(
        {
            "raw_dir": str(raw_dir),
            "out_dir": str(out_dir),
            "presets": ["scanlag_full"],
            "detector": "unet",
            "plates_per_scanner": 6,
            "conditions_csv": str(cond_csv),
            "exclude_specs": ["1-5.1u:6"],
        },
        exp_name="CLI Check",
    )
    assert len(seen_cmds) == 3
    pipe_cmd = seen_cmds[0]
    assert "--max-colonies" in pipe_cmd and pipe_cmd[pipe_cmd.index("--max-colonies") + 1] == "500"
    assert "--exclude" in pipe_cmd and "1-5.1u:6" in pipe_cmd
    assert (out_dir / "job.log").is_file()
    assert summary["artifacts"]["job_log"] == "job.log"
    assert summary["artifacts"]["density"] == "density/index.html"

    # 3. Retry a failed ScanLag job + verify UNC blocked via HTTP + invalid raw frame rejected + port-scoped cookie
    attempts = {"n": 0}

    def flaky_scanlag(cfg, *, exp_name="", progress_cb=None, cancel_event=None, register_proc=None):
        attempts["n"] += 1
        out = Path(cfg["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "job.log").write_text(f"attempt {attempts['n']}\n", encoding="utf-8")
        if attempts["n"] == 1:
            raise RuntimeError("Transient GPU OOM")
        (out / "density").mkdir(parents=True, exist_ok=True)
        (out / "density" / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
        return {
            "n_scanners": 1,
            "n_plates": 6,
            "n_colonies": 50,
            "n_conditions": 1,
            "n_flagged": 0,
            "artifacts": {"density": "density/index.html", "job_log": "job.log"},
        }

    monkeypatch.setattr(exp_types, "run_scanlag_job", flaky_scanlag)
    cache = tmp_path / "def_cache"
    _make_cache(cache, pos="0", condition="Ctrl")
    hub_dir = tmp_path / "hub2"
    reviews_db = tmp_path / "rev.sqlite"

    with listening(cache, reviews_db=reviews_db, hub_dir=hub_dir, default_name="DefExp", no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        assert srv.cookie_name == f"{viewer.COOKIE}_{port}"

        # UNC path blocked over HTTP
        st, _, _ = http_req(port, "/hub-api/browse?path=%5C%5Cserver%5Cshare")
        assert st == 400

        # Invalid raw frame rejected by review endpoint
        st, _, _ = http_req(
            port,
            "/exp/defexp/position-data/review",
            method="POST",
            body={
                "pos": "0",
                "founder_id": "0_f1",
                "expected_revision": 0,
                "action": "set_event",
                "decision": "divided",
                "lower_frame": 0,
                "upper_frame": 999,
            },
        )
        assert st == 400

        # Deleting default experiment unmounts /exp/defexp/position
        st, _, _ = http_req(port, "/hub-api/experiments/defexp", method="DELETE")
        assert st == 200
        st, _, _ = http_req(port, "/exp/defexp/position")
        assert st == 404

        # Failed ScanLag job exposes job.log and succeeds on /retry
        st, _, body = http_req(
            port,
            "/hub-api/experiments",
            method="POST",
            body={
                "experiment_type": "scanlag",
                "name": "Flaky Plate",
                "owner": "Hagai",
                "raw_dir": str(raw_dir),
                "presets": ["scanlag_density_only"],
            },
        )
        assert st == 201
        exp_id = json.loads(body)["id"]
        deadline = time.monotonic() + 10
        exp = json.loads(body)
        while time.monotonic() < deadline and exp["status"] in {"queued", "running"}:
            time.sleep(0.05)
            exp = json.loads(http_req(port, f"/hub-api/experiments/{exp_id}")[2])
        assert exp["status"] == "failed"
        assert "job_log" in exp["artifact_urls"]
        st, _, log_body = http_req(port, exp["artifact_urls"]["job_log"])
        assert st == 200 and b"attempt 1" in log_body

        st, _, body = http_req(port, f"/hub-api/experiments/{exp_id}/retry", method="POST")
        assert st == 200
        exp = json.loads(body)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and exp["status"] in {"queued", "running"}:
            time.sleep(0.05)
            exp = json.loads(http_req(port, f"/hub-api/experiments/{exp_id}")[2])
        assert exp["status"] == "ready"
        assert attempts["n"] == 2


def test_founders_csv_export_feedback_inbox_and_review_status(tmp_path):
    import csv
    import io

    cache = tmp_path / "exp_cache"
    _make_cache(cache, pos="0", condition="Amp 5ug")
    reviews_db = tmp_path / "reviews.sqlite"
    hub_dir = tmp_path / "hub"

    with listening(
        cache,
        reviews_db=reviews_db,
        hub_dir=hub_dir,
        default_name="Bob Assay",
        default_owner="Bob",
        no_auth=True,
        preload_ram=False,
    ) as srv:
        port = srv.server_port

        # 1. Save a human review overriding founder 0_f1
        st, _, body = http_req(
            port,
            "/exp/bob-assay/position-data/review",
            method="POST",
            body={
                "pos": "0",
                "founder_id": "0_f1",
                "expected_revision": 0,
                "action": "set_event",
                "decision": "no_division",
                "full_window_verified": True,
                "note": "Checked manually — never divided",
                "actor": "Bob",
            },
        )
        assert st == 200, body

        # 2. Export adjudicated CSV (UTF-8 BOM, reflects saved review & note)
        st, hdrs, raw_csv = http_req(port, "/exp/bob-assay/position-data/export.csv?mode=adjudicated")
        assert st == 200
        assert raw_csv.startswith(b"\xef\xbb\xbf")
        assert "attachment;" in hdrs.get("Content-Disposition", "")
        assert "bob-assay_founders.csv" in hdrs.get("Content-Disposition", "")
        rows = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"))))
        assert len(rows) == 1
        f1 = next(r for r in rows if r["founder_id"] == "0_f1")
        assert f1["fate"] == "no division"
        assert f1["raw_fate"] == "division"
        assert f1["reviewed"] == "yes"
        assert f1["changed_by_review"] == "yes"
        assert f1["review_note"] == "Checked manually — never divided"
        assert f1["review_actor"] == "Bob"

        # 3. Export raw CSV keeps automated call while retaining reviewed flag
        st, hdrs, raw_only = http_req(port, "/exp/bob-assay/position-data/export.csv?mode=raw")
        assert st == 200
        assert "bob-assay_founders_raw.csv" in hdrs.get("Content-Disposition", "")
        raw_rows = list(csv.DictReader(io.StringIO(raw_only.decode("utf-8-sig"))))
        f1_raw = next(r for r in raw_rows if r["founder_id"] == "0_f1")
        assert f1_raw["fate"] == "division"

        # 4. Toggle review_status on experiment card
        st, _, body = http_req(
            port,
            "/hub-api/experiments/bob-assay",
            method="PATCH",
            body={"review_status": "done"},
        )
        assert st == 200 and json.loads(body)["review_status"] == "done"

        st, _, _ = http_req(
            port,
            "/hub-api/experiments/bob-assay",
            method="PATCH",
            body={"review_status": "bogus"},
        )
        assert st == 400

        st, _, body = http_req(
            port,
            "/hub-api/experiments/bob-assay",
            method="PATCH",
            body={"review_status": ""},
        )
        assert st == 200 and json.loads(body)["review_status"] == ""

        # 5. Lab Feedback Inbox CRUD + feedback.md mirror
        st, _, body = http_req(
            port,
            "/hub-api/feedback",
            method="POST",
            body={
                "author": "Bob",
                "category": "analysis",
                "message": "Pos 0 frame 1 splits too early on founder 0_f1",
                "exp_id": "bob-assay",
                "context": {"pos": "0", "frame": "1", "founder_id": "0_f1"},
            },
        )
        assert st == 201
        fb = json.loads(body)
        fb_id = fb["id"]
        assert fb["exp_name"] == "Bob Assay"
        assert fb["status"] == "open"
        assert fb["context"]["founder_id"] == "0_f1"

        fb_md = hub_dir / "feedback.md"
        assert fb_md.is_file()
        md_text = fb_md.read_text(encoding="utf-8")
        assert "Pos 0 frame 1 splits too early" in md_text
        assert "Bob Assay" in md_text

        st, _, body = http_req(port, "/hub-api/feedback?status=open")
        assert st == 200
        listing = json.loads(body)
        assert listing["open_count"] == 1
        assert len(listing["items"]) == 1

        st, _, body = http_req(
            port,
            f"/hub-api/feedback/{fb_id}",
            method="PATCH",
            body={"status": "resolved"},
        )
        assert st == 200 and json.loads(body)["status"] == "resolved"
        assert json.loads(http_req(port, "/hub-api/feedback")[2])["open_count"] == 0
        assert "## Resolved" in fb_md.read_text(encoding="utf-8")

        st, _, body = http_req(port, f"/hub-api/feedback/{fb_id}", method="DELETE")
        assert st == 200 and json.loads(body)["deleted"] is True
        assert json.loads(http_req(port, "/hub-api/feedback")[2])["total_count"] == 0


def test_cookie_persists_across_restart_and_unlock_page(tmp_path, monkeypatch):
    hub_dir = tmp_path / "hub"
    monkeypatch.setattr(viewer, "access_key", lambda: "k" * 32)

    with listening(hub_dir=hub_dir, no_auth=False, preload_ram=False) as srv1:
        port = srv1.server_port
        # Browser HTML request without cookie gets friendly unlock page with status 403
        st, hdrs, body = http_req(port, "/hub", headers={"Accept": "text/html"})
        assert st == 403
        assert "text/html" in hdrs.get("Content-Type", "")
        assert b"Unlock Hub" in body

        # Login with access key sets persistent 1-year cookie
        st, hdrs, _ = http_req(port, "/hub?key=" + "k" * 32)
        assert st == 303 and hdrs["Location"] == "/hub"
        set_cookie = hdrs["Set-Cookie"]
        assert "Max-Age=31536000" in set_cookie
        cookie_pair = set_cookie.split(";")[0]

        st, _, _ = http_req(port, "/hub", headers={"Cookie": cookie_pair})
        assert st == 200

    # Restart server on the exact same port: saved cookie STILL works!
    with listening(hub_dir=hub_dir, port=port, no_auth=False, preload_ram=False) as srv2:
        assert srv2.server_port == port
        st, _, body = http_req(port, "/hub", headers={"Cookie": cookie_pair})
        assert st == 200 and b"NQB Lab Experiment Hub" in body


def test_founder_v2_stop_on_event_and_no_silent_fallback(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path
    from microscopy import fast_omnipose, onboarding

    # Create a 2-position, 8-frame phase-only experiment with a dark cell that grows and splits
    raw_dir = tmp_path / "phase_only_raw"
    for pos_name in ("Pos0", "Pos1"):
        pdir = raw_dir / pos_name
        pdir.mkdir(parents=True, exist_ok=True)
        for t in range(8):
            img = np.full((64, 64), 2000, dtype=np.uint16)
            if t < 2:
                # Single dark bacterium
                img[28:36, 26:38] = 800
            else:
                # Two separated dark daughters with > 1.4x total area
                img[27:37, 18:30] = 800
                img[27:37, 34:46] = 800
            tifffile.imwrite(pdir / f"img_{t:09d}_Phase_000.tif", img)

    called = {"loads": 0, "frames": 0}
    progress_msgs = []

    class DividingFakeRunner:
        min_roi_size = 64
        context_pad = 4

        def __init__(self, **_kwargs):
            pass

        def gpu_session(self, *_args, **_kwargs):
            return nullcontext()

        def load_model(self):
            called["loads"] += 1
            return 0.1

        def segment_normalized_fp32(self, norm, **_kwargs):
            called["frames"] += 1
            from scipy import ndimage as ndi
            # Segment dark pixels directly in normalized canvas
            lbl, _ = ndi.label(norm < 0.5)
            return lbl.astype(np.int32), 0.0, 0.0

    monkeypatch.setattr(fast_omnipose, "FastOmniposeRunner", DividingFakeRunner)

    out_dir = tmp_path / "phase_only_out"
    manifest = onboarding.run_onboarding(
        raw_dir,
        out_dir,
        presets=["founder_v2"],
        frame_interval_s=300,
        use_omnipose=True,
        allow_threshold_fallback=False,
        progress_cb=progress_msgs.append,
    )
    res = manifest["results"]["founder_v2"]
    assert res["used_threshold_fallback"] is False
    assert res["segmentation_methods"] == {"0": "omnipose", "1": "omnipose"}
    assert called["loads"] == 1
    # Stop-on-event retires the divided founder by frame 3 (persist=2), so far fewer than 2*8=16 frames run!
    assert called["frames"] < 16
    assert any("Pos 0" in m for m in progress_msgs)

    t0 = json.loads((Path(res["cache_dir"]) / "0" / "tracking.json").read_bytes())
    assert len(t0["records"]) == 1
    rec = t0["records"][0]
    assert rec["decision"] == "divided"
    assert rec["r_0"] is not None
    assert rec["pi_0"] is None and rec["pi_max"] is None

    # Strict mode: if Omnipose fails to load and allow_threshold_fallback=False, raise loudly
    class FailingRunner:
        def __init__(self, **_kwargs):
            pass

        def gpu_session(self, *_args, **_kwargs):
            return nullcontext()

        def load_model(self):
            raise ModuleNotFoundError("No module named 'torch'")

    monkeypatch.setattr(fast_omnipose, "FastOmniposeRunner", FailingRunner)
    with pytest.raises(RuntimeError, match="Omnipose GPU"):
        onboarding.run_onboarding(
            raw_dir,
            tmp_path / "phase_only_fail",
            presets=["founder_v2"],
            frame_interval_s=300,
            use_omnipose=True,
            allow_threshold_fallback=False,
        )


def test_microscopy_job_dispatches_to_gpu_python_subprocess(tmp_path, monkeypatch):
    import sys
    from microscopy.position_viewer import experiment_types as et
    from microscopy.position_viewer.hub import HubManager

    raw_dir = _make_raw_experiment(tmp_path / "gpu_dispatch_raw")
    out_dir = tmp_path / "gpu_dispatch_out"

    captured = {}

    def fake_run_subprocess(cmd, *, cwd, env, step_label, log_path=None, progress_cb=None, **_kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env)
        captured["step_label"] = step_label
        captured["log_path"] = log_path
        if progress_cb is not None:
            progress_cb("Omnipose GPU · [1/2] Pos 0")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "onboarding_manifest.json").write_text(
            json.dumps({
                "primary_cache_dir": str(out_dir / "cache"),
                "reviews_db": str(out_dir / "reviews.sqlite"),
                "results": {"founder_v2": {"used_threshold_fallback": False}},
            }),
            encoding="utf-8",
        )
        return "ok"

    fake_gpu_py = tmp_path / "fake_gpu_python.exe"
    fake_gpu_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(et, "find_gpu_python", lambda: str(fake_gpu_py))
    monkeypatch.setattr(et, "_run_subprocess", fake_run_subprocess)
    monkeypatch.setattr(et.importlib.util, "find_spec", lambda name: None if name == "cellpose_omni" else object())

    msgs = []
    manifest = et._run_microscopy_job(
        {
            "raw_dir": str(raw_dir),
            "out_dir": str(out_dir),
            "presets": ["founder_v2"],
            "frame_interval_s": 300,
            "use_omnipose": True,
        },
        exp_name="Phase Test",
        progress_cb=msgs.append,
    )
    assert captured["cmd"][0] == str(fake_gpu_py)
    assert "-m" in captured["cmd"] and "microscopy.onboarding" in captured["cmd"]
    assert "--quiet-manifest" in captured["cmd"]
    assert "--allow-threshold-fallback" not in captured["cmd"]
    assert manifest["results"]["founder_v2"]["used_threshold_fallback"] is False
    assert any("Omnipose GPU" in m for m in msgs)

    # Verify HubManager defaults allow_threshold_fallback=False when use_omnipose=True
    hub = HubManager(tmp_path / "hub_defaults")
    try:
        # Pause worker so we just inspect saved job_config
        monkeypatch.setattr(hub._queue, "put", lambda _item: None)
        exp_omni = hub.create_experiment({
            "name": "Omni Exp",
            "owner": "Hagai",
            "raw_dir": str(raw_dir),
            "presets": ["founder_v2"],
            "use_omnipose": True,
        })
        exp_cpu = hub.create_experiment({
            "name": "CPU Exp",
            "owner": "Hagai",
            "raw_dir": str(raw_dir),
            "presets": ["founder_v2"],
            "use_omnipose": False,
        })
        with hub.connect() as db:
            cfg_omni = json.loads(db.execute("SELECT job_config FROM experiments WHERE id=?", (exp_omni["id"],)).fetchone()[0])
            cfg_cpu = json.loads(db.execute("SELECT job_config FROM experiments WHERE id=?", (exp_cpu["id"],)).fetchone()[0])
        assert cfg_omni["use_omnipose"] is True
        assert cfg_omni["allow_threshold_fallback"] is False
        assert cfg_cpu["use_omnipose"] is False
        assert cfg_cpu["allow_threshold_fallback"] is True
    finally:
        hub.close()


def test_explorer_condition_and_strain_categories():
    import csv
    import io
    from microscopy.position_viewer.explorer import build_explorer_bundle, export_founders_csv

    positions = [dict(pos=str(i), condition="medium", strain=s) for i, s in enumerate(["A", "B"])]
    tracking = {p["pos"]: {"records": [{"founder_id": "1"}]} for p in positions}
    bundle = build_explorer_bundle(positions, tracking)
    assert {"condition", "strain"} <= set(bundle["spec"]["filters"])
    assert bundle["spec"]["columns"]["strain"]["kind"] == "category"
    assert bundle["data"]["strain"] == ["A", "B"]
    exported = list(csv.DictReader(io.StringIO(export_founders_csv(positions, tracking))))
    assert [(r["condition"], r["strain"]) for r in exported] == [("medium", "A"), ("medium", "B")]
    for p in positions:
        p["strain"] = p["condition"]
    spec = build_explorer_bundle(positions, tracking)["spec"]
    assert "condition" in spec["columns"] and "strain" not in spec["columns"]


def test_explorer_focus_metadata_and_cached_stack(tmp_path):
    import numpy as np
    from microscopy.position_viewer.explorer import build_explorer_bundle

    root = tmp_path / "cache"
    (root / "0").mkdir(parents=True)
    sharp = np.random.default_rng(7).integers(100, 200, (48, 48), dtype=np.uint16)
    np.save(root / "0" / "Phase-512.npy", np.stack([sharp, sharp, sharp, np.full_like(sharp, 150)]))
    metrics = tmp_path / "explorer_metrics.csv"
    metrics.write_text("pos,condition,strain\n", encoding="utf8")
    positions = [dict(pos="0", condition="medium", strain="A")]
    tracking = {"0": {"times": [10, 70, 130, 250], "records": [{}]}}

    def focus():
        return build_explorer_bundle(positions, tracking, metrics_csv=metrics)["focus"]

    measured = focus()
    assert measured["by_pos"]["0"]["frames"] == [3]
    assert len(measured["by_pos"]["0"]["focus_scores"]) == 4
    assert measured["all_events"] == [dict(pos="0", condition="medium", strain="A",
                                          frame=3, time_min=4, time_hr=4/60)]
    multi_root = build_explorer_bundle(positions, tracking, cache_dirs=[tmp_path / "extra", root])
    assert multi_root["focus"] == measured
    tracking["0"].update(defocused_frames=[1], focus_scores=[3, None, 3, 3])
    supplied = focus()["by_pos"]["0"]
    assert supplied["frames"] == [1] and supplied["times_min"] == [1]
    assert supplied["focus_scores"] == [3, None, 3, 3]
    tracking["0"]["defocused_frames"] = []
    assert focus()["all_events"] == []

def test_wizard_map_controls_in_browser(tmp_path):
    """Exercise actual button, checkbox and keyboard handlers against the shipped HTML."""
    from pathlib import Path
    import shutil
    import subprocess

    node = shutil.which("node")
    browser = next((p for p in (
        shutil.which("chromium"), shutil.which("google-chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ) if p and Path(p).is_file()), None)
    if not node or not browser:
        pytest.skip("Map interaction check requires Node.js and a Chromium browser")

    hub = Path(viewer.__file__).with_name("web") / "hub.html"
    checks = tmp_path / "checks.js"
    checks.write_text(r"""
function verify(ok, message) { if (!ok) throw Error(message); }
const range = $("bulk-range");
const checkboxes = () => [...document.querySelectorAll("#map-table tbody tr td:first-child input")];
const click = id => $(id).click();
const enter = input => input.dispatchEvent(new KeyboardEvent("keydown", {key: "Enter"}));
const fill = col => [...$("bulk-fields").children].find(input => input.dataset.col === col);
const remove = col => document.querySelector('[title=\'Remove "' + col + '" column\']').click();
const ids = Array.from({length: 33}, (_, i) => i);
verify(mapColumns.join() === "pos,condition", "initial columns");
for (const format of [String, i => String(i).padStart(2, "0"), i => "Pos" + i,
                      i => "Pos" + String(i).padStart(3, "0"), i => "pos_" + i,
                      i => i + "-Pos000_000", i => i + "-Pos_001_002"]) {
  mapRows = ids.map(i => ({pos: format(i)}));
  renderMapTable();
  click("map-check-all");
  verify(selectedRows.size === 33, "header selects all");
  range.value = "0-9";
  fill("condition").value = "A";
  click("bulk-apply");
  verify(mapRows.every((r, i) => (r.condition === "A") === (i < 10)), "direct apply " + format(0));
  verify(checkboxes().every((box, i) => box.checked === (i < 10)), "checked rows");
  verify(document.querySelectorAll("#map-table tr.selected").length === 10, "highlight");
  verify($("bulk-count").textContent === "10 of 33 selected" &&
         $("bulk-apply").textContent === "Apply to 10 selected", "counts");
  verify($("map-check-all").indeterminate, "partial selection");
  click("bulk-none");
}
range.value = "1-2, 12-15";
enter(range);
verify(selectedRows.size === 6, "range enter replaces selection");
range.value = "20-22";
range.dispatchEvent(new Event("input"));
verify(selectedRows.size === 3, "live range");
click("bulk-none");
checkboxes()[1].click();
checkboxes()[4].dispatchEvent(new MouseEvent("click", {shiftKey: true}));
verify(selectedRows.size === 4 && range.value === "", "shift-click");
click("bulk-apply");
verify($("bulk-status").textContent.includes("4 positions"), "checked-only fill");
click("bulk-none");
range.value = "0-9";
range.dispatchEvent(new Event("input"));
verify(selectedRows.size === 10, "typed range selects");
checkboxes()[20].click();
verify(range.value === "" && selectedRows.size === 11, "row change clears range");
fill("condition").value = "B";
click("bulk-apply");
verify(mapRows.filter(r => r.condition === "B").length === 11 &&
       $("bulk-status").textContent.includes("(checked)"), "apply uses checked rows only");
range.value = "1-3";
range.dispatchEvent(new Event("input"));
click("map-check-all");
verify(range.value === "" && selectedRows.size === 33, "header change clears range");
click("bulk-none");
const chip = label => [...$("field-chips").children].find(b => b.textContent === "+ " + label);
chip("Strain").click();
verify(fill("strain") && !chip("Strain"), "quick add");
$("map-new-field").value = "Dose";
enter($("map-new-field"));
verify(fill("Dose") && Object.hasOwn(mapRows[0], "Dose"), "custom add");
for (const invalid of ["dose", "scanner", "_n_frames", "pos"]) {
  $("map-new-field").value = invalid;
  click("btn-add-col");
  verify(mapColumns.length === 4, "invalid column " + invalid);
}
for (const col of ["strain", "Dose", "condition"]) {
  remove(col);
  verify(!fill(col) && !mapColumns.includes(col) && mapRows.every(r => !(col in r)), "remove " + col);
}
verify(chip("Strain") && chip("Condition"), "restore chips");
$("paste-text").value = "pos,Dose\n0-Pos_001_002,high";
click("btn-paste-apply");
verify(fill("Dose") && mapRows[0].Dose === "high", "paste new field");
mapRows = ["", "Pos", "Pos_000_000", "_000_001", "S-A", "1-Pos_000_001"].map(pos => ({pos}));
verify(matchingMapRows("0").length === 0, "empty and ambiguous IDs");
verify(matchingMapRows("Pos_000_000, Pos_000_001, S-A").length === 3, "exact site IDs");
mapRows = ids.map(i => ({pos: String(i + 1)}));
verify(matchingMapRows("0-9").length === 9, "one-based positions");
wizType = "scanlag";
$("wiz-name").value = "test";
$("wiz-raw-dir").value = "sample";
$("wiz-owner").append(new Option("owner", "owner", true, true));
apiJson = async () => ({plate_rows: ["S1", "S2"].flatMap(scanner =>
  [1,2,3,4].map(plate => ({scanner, plate})))});
await handleWizardNext();
verify(mapColumns.join() === "scanner,plate,exclude,condition", "ScanLag default columns");
verify(!document.querySelector("#map-table .remove-field"), "protected ScanLag columns");
verify(matchingMapRows("1-3").length === 6 && matchingMapRows("S1:1-3").length === 3 &&
       matchingMapRows("all").length === 8, "plate ranges");
""", encoding="utf-8")

    # Node extracts and syntax-checks the production script. Replace only startup
    # network requests, then run the interaction checks on a local file in Chromium.
    runner = tmp_path / "verify.cjs"
    runner.write_text(r"""
const fs = require("node:fs"), cp = require("node:child_process");
const [hub, checks, browser] = process.argv.slice(2);
const html = fs.readFileSync(hub, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
cp.execFileSync(process.execPath, ["--check"], {input: script});
const test = fs.readFileSync(checks, "utf8");
const startup = "Promise.all([loadExperimentTypes(), loadPresets(), loadHubData()]);";
if (!script.includes(startup)) throw Error("Missing wizard startup");
fs.writeFileSync("map.html", html.replace(startup, () =>
  "(async () => { try {" + test + "; document.body.textContent='MAP_PASSED'; }" +
  "catch (e) { document.body.textContent=e.stack; } })();"));
const url = require("node:url").pathToFileURL(require("node:path").resolve("map.html")).href;
const dom = cp.execFileSync(browser, ["--headless", "--disable-gpu", "--no-sandbox",
  "--disable-extensions", "--user-data-dir=" + process.cwd() + "/profile", "--dump-dom", url],
  {encoding: "utf8", timeout: 45000, stdio: ["ignore", "pipe", "ignore"]});
if (!/<body>MAP_PASSED\s*<\/body>/.test(dom)) throw Error(dom.slice(-1800));
""", encoding="utf-8")
    subprocess.run([node, runner, hub, checks, browser], cwd=tmp_path, check=True, timeout=60)

def test_wizard_position_ids_and_optional_metadata(tmp_path):
    from microscopy.onboarding import load_position_map
    from microscopy.position_viewer.experiment_types import get_experiment_type, write_scanlag_conditions_csv

    raw = tmp_path / "raw"
    for name in ["Pos009", "pos_5", "1-Pos_001_002", "Pos_000_001"]:
        directory = raw / name
        directory.mkdir(parents=True)
        tifffile.imwrite(directory / "img_000_Phase_000.tif", np.zeros((4, 4), dtype=np.uint16))
    scan = get_experiment_type("microscopy").scan_fn(raw)
    assert {p["pos"] for p in scan["positions"]} == {"009", "_5", "1-Pos_001_002", "_000_001"}

    position_map = tmp_path / "position_map.csv"
    position_map.write_text("pos,dose\n009,low\n", encoding="utf-8")
    row, = load_position_map(position_map)
    assert (row["pos"], row["dose"], row["condition"], row["strain"]) == ("009", "low", "", "")

    layout, _ = write_scanlag_conditions_csv(
        [{"scanner": "S1", "plate": "1", "condition": "control", "dose": "low"}],
        tmp_path / "layout.csv",
    )
    assert layout.read_text(encoding="utf-8").splitlines() == ["condition,scanner,plates,dose", "control,S1,1,low"]


def test_folder_permissions_across_viewer_and_hub(tmp_path):
    cache = tmp_path / "cache"
    _make_cache(cache)
    with listening(cache, hub_dir=tmp_path / "hub", default_name="Trial", no_auth=True,
                   reviews_db=tmp_path / "reviews.sqlite", preload_ram=False) as srv:
        def request(path, method="GET", body=None, cookie=""):
            return http_req(srv.server_port, path, method=method, body=body, headers={"Cookie": cookie})

        def cookie(response):
            assert response[0] == 200, response[2]
            return response[1]["Set-Cookie"].split(";")[0]

        users = "/hub-api/users"
        exps = "/hub-api/experiments"
        exp = exps + "/trial"
        base = "/exp/trial"
        assert request(users, "POST", {"name": "Bad", "read_public": False})[0] == 400
        assert request(users, "POST", {"name": "Bob", "password": "bob", "read_public": False})[0] == 201
        grant = cookie(request(users + "/hagai/access", "PATCH", {"new_password": "pw"}))
        assert srv.hub.verify_user_password("HAGAI", "pw")
        assert b"password_hash" not in request(users)[2]
        assert request(users + "/Hagai/unlock", "POST", {"password": "wrong"})[0] == 403
        for path, method, body in [(exps, "POST", {"name": "new"}), (exp, "PATCH", {"name": "X"}),
                                   (exp, "DELETE", None), (exp + "/retry", "POST", None),
                                   (base + "/position-data/review", "POST", {}), ("/position-data/review", "POST", {})]:
            status, _, data = request(path, method, body)
            assert (status, json.loads(data)["code"]) == (403, "folder_locked")
        meta = json.loads(request(base + "/position-data/meta?pos=0")[2])
        assert not meta["review_enabled"] and meta["review_locked_owner"] == "Hagai"
        assert request(exp, "PATCH", {"owner": "Bob"}, grant)[0] == 403
        bob = cookie(request(users + "/bob/unlock", "POST", {"password": "bob"}))
        assert request(exp, "PATCH", {"owner": "Bob"}, bob)[0] == 403
        both = cookie(request(users + "/bob/unlock", "POST", {"password": "bob"}, grant))
        status, _, data = request("/hub-api/feedback", "POST", {"exp_id": "trial", "message": "Trial observation"})
        assert status == 201
        item_url = "/hub-api/feedback/" + str(json.loads(data)["id"])
        assert request(exp, "PATCH", {"owner": "Bob"}, both)[0] == 200
        assert not json.loads(request("/hub-api/feedback")[2])["items"]
        assert request(item_url, "PATCH", {"status": "resolved"})[0] == 403
        assert json.loads(request("/hub-api/feedback", cookie=both)[2])["total_count"] == 1
        assert not json.loads(request(exps)[2])["experiments"]
        assert json.loads(request(exps, cookie=both)[2])["experiments"]
        for path in (base + "/position", base + "/position-data/list", base + "/data-explorer",
                     base + "/files/sample.csv", exp, exp + "/report", "/position", "/position-data/export.csv"):
            assert request(path)[0] == 403, path
        assert request(base + "/position", cookie=both)[0] == 200
        assert request(users + "/Bob/access", "PATCH", {"read_public": True})[0] == 403
        # An unlocked session alone cannot change a protected folder's privacy (H1).
        status, _, data = request(users + "/Bob/access", "PATCH", {"read_public": True}, both)
        assert (status, json.loads(data)["code"]) == (403, "current_password_required")
        status, _, data = request(users + "/Bob/access", "PATCH", {"read_public": True, "current_password": "x"}, both)
        assert (status, json.loads(data)["code"]) == (403, "current_password_invalid")
        assert request(base + "/position")[0] == 403
        assert request(users + "/Bob/access", "PATCH", {"read_public": True, "current_password": "bob"}, both)[0] == 200
        assert request(base + "/position")[0] == 200
        assert request(users + "/Bob/access", "PATCH", {"new_password": "new"}, both)[0] == 403
        locked = cookie(request(users + "/_all/lock", "POST", {}, both))
        assert request(exp, "DELETE", cookie=locked)[0] == 403
        assert request(exp, "DELETE", cookie=both + "x")[0] == 403
        assert request(users + "/Bob/access", "PATCH", {"current_password": "bob", "new_password": "new"}, both)[0] == 200
        assert request(exp, "DELETE", cookie=both)[0] == 403


def test_fork_selection_viewers_and_worker(tmp_path, monkeypatch):
    import os
    import sys
    from pathlib import Path
    from microscopy.position_viewer import experiment_types

    fork = tmp_path / "alice"
    module = fork / "microscopy/position_viewer"
    web = module / "web"
    web.mkdir(parents=True)
    for filename in ("position.html", "position.js", "explorer.html"):
        (web / filename).write_text("alice-" + filename)
    explorer = module / "explorer.py"
    explorer.write_text("def build_explorer_bundle(**kw): return dict(marker='alice', mode=kw['review_mode'])")
    monkeypatch.setenv("MICROSCOPY_CODE_ROOTS", str(tmp_path))
    cache = tmp_path / "cache"
    _make_cache(cache)
    with listening(cache, hub_dir=tmp_path / "hub", default_name="Trial", no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        registry = json.loads(http_req(port, "/hub-api/code-sources?refresh=1")[2])
        assert registry["active"] == registry["sources"][0]["id"] == "main"
        ident = next(s["id"] for s in registry["sources"] if Path(s["path"]) == fork)
        select = "/hub-api/code-sources/select"
        assert http_req(port, select, method="POST", body={"id": str(fork)})[0] == 400
        status, headers, _ = http_req(port, select, method="POST", body={"id": ident})
        assert status == 200
        session = {"Cookie": headers["Set-Cookie"].split(";")[0]}
        # Inspect queued provenance without launching an actual analysis.
        with monkeypatch.context() as patch:
            patch.setattr(srv.hub._queue, "put", lambda item: None)
            status, _, data = http_req(port, "/hub-api/experiments", method="POST", headers=session,
                                       body=dict(name="Fork job", raw_dir=str(_make_raw_experiment(tmp_path / "raw")),
                                                 frame_interval_s=300, code_root="unregistered"))
            assert status == 201, data
            job = json.loads(data)
            assert job["code_source"] == ident
            with srv.hub.connect() as db:
                cfg = json.loads(db.execute("SELECT job_config FROM experiments WHERE id=?", (job["id"],)).fetchone()[0])
                assert Path(cfg["code_root"]) == fork and "code_commit" in cfg and "code_branch" in cfg
                db.execute("UPDATE experiments SET status='failed' WHERE id=?", (job["id"],))
            retry_url = "/hub-api/experiments/" + job["id"] + "/retry"
            status, _, data = http_req(port, retry_url, method="POST", headers=session, body={"code_source": "main"})
            assert status == 200 and json.loads(data)["code_source"] == "main"
        for prefix in ("", "/exp/trial"):
            for route, filename in (("/position", "position.html"), ("/position.js", "position.js"),
                                    ("/data-explorer", "explorer.html")):
                status, headers, data = http_req(port, prefix + route, headers=session)
                assert (status, headers["Cache-Control"], data.decode()) == (200, "no-store", "alice-" + filename)
                assert http_req(port, prefix + route)[2] != data
        url = "/exp/trial/position-data/explorer?mode=raw"
        data = json.loads(http_req(port, url, headers=session)[2])
        assert data["marker"] == "alice" and data["mode"] == "raw" and data["code_source"]["id"] == ident
        explorer.write_text("raise RuntimeError('fork debug message')")
        status, _, data = http_req(port, url, headers=session)
        assert status == 500 and "fork debug message" in json.loads(data)["error"]

    out = tmp_path / "out"

    def run(cmd, *, cwd, env, **kwargs):
        assert cwd == fork and env["PYTHONPATH"].split(os.pathsep)[0] == str(fork)
        assert cmd[0] == sys.executable
        assert "--no-omnipose" in cmd and "--allow-threshold-fallback" in cmd
        (out / "onboarding_manifest.json").write_text('{"fork":true}')

    monkeypatch.setattr(experiment_types, "_run_subprocess", run)
    result = experiment_types._run_microscopy_job(dict(code_root=str(fork), raw_dir=str(cache),
                                                       out_dir=str(out), use_omnipose=False))
    assert result == {"fork": True, "executed_code_root": str(fork), "executed_branch": "", "executed_commit": ""}
    assert json.loads((out / "onboarding_manifest.json").read_text())["executed_code_root"] == str(fork)

def test_existing_folder_migration_and_session_restart(tmp_path):
    import sqlite3
    hub_dir = tmp_path / "legacy"
    hub_dir.mkdir()
    with sqlite3.connect(hub_dir / "hub.sqlite") as db:
        db.execute("CREATE TABLE users (name TEXT PRIMARY KEY COLLATE NOCASE, created_at TEXT NOT NULL)")
        db.execute("INSERT INTO users VALUES ('Orit', '2026-01-01')")
    with listening(hub_dir=hub_dir, no_auth=True) as srv:
        assert srv.hub.get_user_access("orit") == dict(name="Orit", has_password=False, read_public=True)
        status, headers, _ = http_req(srv.server_port, "/hub-api/users/Orit/access", method="PATCH",
                                      body=dict(new_password="pw", read_public=False))
        assert status == 200
        grant = headers["Set-Cookie"].split(";")[0]
        port = srv.server_port
        assert grant.startswith(f"hub_unlocked_{port}=")
        with srv.hub.connect() as db:
            algorithm, iterations, salt, digest = db.execute(
                "SELECT password_hash FROM users WHERE name='Orit'").fetchone()[0].split("$")
            assert algorithm == "pbkdf2_sha256" and int(iterations) >= 200_000
            assert len(bytes.fromhex(salt)) == 16 and len(bytes.fromhex(digest)) == 32
    with listening(hub_dir=hub_dir, port=port, no_auth=True) as srv:
        _, _, data = http_req(srv.server_port, "/hub-api/users", headers={"Cookie": grant})
        assert json.loads(data)["unlocked_folders"] == ["orit"]
        with pytest.raises(ValueError, match="private folder"):
            srv.hub.update_user_access("Orit", current_password="pw", clear_password=True)
        srv.hub.update_user_access("Orit", current_password="pw", clear_password=True, read_public=True)
        assert not srv.hub.get_user_access("Orit")["has_password"]


# ---------------- Regression tests for the review of 23f5dd3..fd90c38 ----------------

def _fake_git_checkout(root, *, branch="feature/x", sha="0123456789abcdef0123456789abcdef01234567",
                       packed=False, detached=False):
    """Create a checkout whose .git/config would run a command if anyone ran git in it."""
    (root / "microscopy/position_viewer").mkdir(parents=True, exist_ok=True)
    git = root / ".git"
    (git / "refs/heads").mkdir(parents=True, exist_ok=True)
    if detached:
        (git / "HEAD").write_text(sha + "\n")
    else:
        (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n")
        if packed:
            (git / "packed-refs").write_text(
                f"# pack-refs with: peeled fully-peeled sorted\n{sha} refs/heads/{branch}\n^{'f' * 40}\n")
        else:
            ref = git / "refs/heads" / branch
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(sha + "\n")
    (git / "config").write_text(f"[core]\n\tfsmonitor = cmd /c echo pwned > {root / 'PWNED'}\n")
    return root


def test_code_sources_read_git_files_without_running_git(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path
    from microscopy.position_viewer import hub as hub_module
    from microscopy.position_viewer._gitinfo import git_head_info

    def no_process(*args, **kwargs):
        raise AssertionError("code-source discovery must not start processes")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setattr(subprocess, "run", no_process)
    forks = tmp_path / "forks"
    loose = _fake_git_checkout(forks / "alice")
    packed = _fake_git_checkout(forks / "bob", branch="dev", sha="ab" * 20, packed=True)
    detached = _fake_git_checkout(forks / "carol", sha="cd" * 20, detached=True)
    assert git_head_info(loose) == {"branch": "feature/x", "commit": "0123456"}
    assert git_head_info(packed) == {"branch": "dev", "commit": "abababa"}
    assert git_head_info(detached) == {"branch": "HEAD", "commit": "cdcdcdc"}
    assert git_head_info(tmp_path) == {"branch": "", "commit": ""}

    # A linked worktree: the .git file points at a gitdir whose refs live in commondir.
    root = tmp_path / "microscopy_root"
    worktree = root / "worktrees" / "main"
    (worktree / "microscopy/position_viewer").mkdir(parents=True)
    gitdir = loose / ".git" / "worktrees" / "main"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/feature/x\n")
    (gitdir / "commondir").write_text("../..\n")
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n")
    assert git_head_info(worktree) == {"branch": "feature/x", "commit": "0123456"}
    traversal = _fake_git_checkout(forks / "dave")
    (traversal / ".git" / "HEAD").write_text("ref: refs/../../../../secret\n")
    assert git_head_info(traversal) == {"branch": "", "commit": ""}

    monkeypatch.setenv("MICROSCOPY_CODE_ROOTS", str(forks))
    monkeypatch.delenv(hub_module.ALLOWED_CODE_SOURCES_ENV, raising=False)
    sources = hub_module.discover_code_sources(roots=[root])
    by_path = {Path(s["path"]): s for s in sources}
    assert sources[0]["id"] == "main" and sources[0]["is_default"] and sources[0]["label"] == "main"
    fork = by_path[worktree.resolve()]
    # A worktree folder named "main" must never look like production main.
    assert (fork["id"], fork["label"], fork["owner_hint"]) != ("main", "main", "")
    assert fork["label"] == "worktrees/main" and fork["owner_hint"] == "shared worktree"
    assert fork["display"] == f"worktrees/main (feature/x @ 0123456) — {worktree.resolve()}"
    assert by_path[loose.resolve()]["label"] == "forks/alice"
    assert by_path[loose.resolve()]["id"].startswith("alice-")  # IDs stay stable for saved jobs
    assert all(s["label"] != "main" for s in sources if not s["is_default"])
    assert not any(p.exists() for p in forks.glob("*/PWNED"))

    allowed = f"{by_path[packed.resolve()]['id']}; {loose}"
    monkeypatch.setenv(hub_module.ALLOWED_CODE_SOURCES_ENV, allowed)
    listed = {Path(s["path"]) for s in hub_module.discover_code_sources(roots=[root])}
    assert listed == {Path(sources[0]["path"]), packed.resolve(), loose.resolve()}


def test_access_changes_need_current_password_and_names_are_normalized(tmp_path):
    from microscopy.position_viewer import hub as hub_module

    hub = hub_module.HubManager(tmp_path / "hub")
    try:
        hub.create_user("Bob", "pw", read_public=False)
        for change in ({"read_public": True}, {"new_password": "x"}, {"clear_password": True, "read_public": True}):
            with pytest.raises(PermissionError, match="current password"):
                hub.update_user_access("Bob", **change)
            with pytest.raises(PermissionError, match="incorrect"):
                hub.update_user_access("Bob", current_password="nope", **change)
        assert hub.get_user_access("bob") == dict(name="Bob", has_password=True, read_public=False)
        assert hub.update_user_access("Bob", current_password="pw", read_public=True)["read_public"]
        hub.create_user("Open")
        assert hub.update_user_access("Open", new_password="z")["has_password"]

        # Hashing happens before the lock; the write refuses a password that changed meanwhile.
        events = []
        real_hash = hub_module._password_hash

        def recording_hash(*args, **kwargs):
            events.append("hash")
            return real_hash(*args, **kwargs)

        class Lock:
            def __init__(self, action=None):
                self.action = action

            def __enter__(self):
                events.append("lock")
                if self.action:
                    self.action()

            def __exit__(self, *exc):
                return False

        hub_module._password_hash = recording_hash
        try:
            hub.update_user_access("Bob", current_password="pw", new_password="pw2", mutation_lock=Lock())
            assert events == ["hash", "hash", "lock"]

            def concurrent_change():
                with hub.connect() as db:
                    db.execute("UPDATE users SET password_hash=? WHERE name='Bob'", (real_hash("other"),))

            with pytest.raises(PermissionError, match="changed while saving"):
                hub.update_user_access("Bob", current_password="pw2", read_public=False,
                                       mutation_lock=Lock(concurrent_change))
        finally:
            hub_module._password_hash = real_hash
        assert hub.verify_user_password("Bob", "other")

        # Look-alike names normalize to the existing folder instead of creating a bypass.
        for lookalike in ("Ha​gai", "‮Hagai", "Hagai\x00", " Hagai\t", "﻿HAGAI"):
            assert hub.owner_name(lookalike).lower() == "hagai"
            with pytest.raises(ValueError, match="already exists"):
                hub.create_user(lookalike)
        for collision in ("hagai!", "hagai?", "HAGAI."):
            with pytest.raises(ValueError, match="too similar"):
                hub.create_user(collision)
            with pytest.raises(ValueError, match="too similar"), hub.connect(immediate=True) as db:
                hub._ensure_user_in_db(db, collision)
        with pytest.raises(ValueError, match="Enter a folder name"):
            hub.create_user("​‌⁠")
        assert hub.create_user("Zoë‍")["name"] == "Zoë"
        assert sorted(u["name"] for u in hub.list_users()) == ["Bob", "Hagai", "Open", "Zoë"]
        assert sorted(p.name for p in hub.users_dir.iterdir()) == ["bob", "hagai", "open", "zo"]
    finally:
        hub.close()


def test_unlock_grants_are_port_scoped_expiring_and_rate_limited(tmp_path):
    import base64

    with listening(hub_dir=tmp_path / "hub", no_auth=True) as srv:
        port = srv.server_port
        srv.hub.create_user("Bob", "pw", read_public=False)
        srv.hub.create_user("Carol", "c", read_public=False)

        def post(path, body, cookie=""):
            return http_req(port, path, method="POST", body=body, headers={"Cookie": cookie})

        def unlocked(cookie):
            return json.loads(http_req(port, "/hub-api/users", headers={"Cookie": cookie})[2])["unlocked_folders"]

        status, headers, _ = post("/hub-api/users/Bob/unlock", {"password": "pw"})
        set_cookie = headers["Set-Cookie"]
        assert status == 200 and set_cookie.startswith(f"hub_unlocked_{port}=")
        for attribute in ("HttpOnly", "SameSite=Lax", "Path=/", f"Max-Age={viewer.UNLOCK_COOKIE_TTL_S}"):
            assert attribute in set_cookie
        name, value = set_cookie.split(";")[0].split("=", 1)
        payload = value.split(".")[0]
        grant = json.loads(base64.urlsafe_b64decode(payload))
        assert (grant["v"], grant["port"], grant["folders"]) == (2, port, ["bob"])
        assert 0 < grant["exp"] - time.time() <= viewer.UNLOCK_COOKIE_TTL_S
        assert unlocked(f"{name}={value}") == ["bob"]
        assert unlocked(f"hub_unlocked={value}") == []  # Unscoped name from older releases.
        assert unlocked(f"hub_unlocked_{port + 1}={value}") == []

        handler = viewer.Handler.__new__(viewer.Handler)
        handler.server = srv

        def forged(**changes):
            claims = dict(grant, **changes)
            data = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
            return f"{name}={data}.{handler._signature(data, claims['folders'])}"

        assert unlocked(forged()) == ["bob"]  # The forging helper signs like the server.
        assert unlocked(forged(exp=int(time.time()) - 1)) == []
        assert unlocked(forged(port=port + 1)) == []
        assert unlocked(forged(v=1)) == []
        assert unlocked(forged(exp="never")) == []

        locked = post(f"/hub-api/users/_all/lock", {}, f"{name}={value}")[1]["Set-Cookie"]
        assert locked.startswith(f"hub_unlocked_{port}=;") and "Max-Age=0" in locked
        source = post("/hub-api/code-sources/select", {"id": "main"})[1]["Set-Cookie"]
        assert source.startswith(f"hub_code_source_{port}=main;")

        # Wrong passwords are limited per client and folder; success clears the count.
        for _ in range(viewer.UNLOCK_MAX_FAILURES - 1):
            assert post("/hub-api/users/Bob/unlock", {"password": "bad"})[0] == 403
        assert post("/hub-api/users/Bob/unlock", {"password": "pw"})[0] == 200
        for _ in range(viewer.UNLOCK_MAX_FAILURES):
            assert post("/hub-api/users/Bob/unlock", {"password": "bad"})[0] == 403
        status, headers, data = post("/hub-api/users/Bob/unlock", {"password": "pw"})
        assert status == 429 and 1 <= int(headers["Retry-After"]) <= viewer.UNLOCK_FAILURE_WINDOW_S
        body = json.loads(data)
        assert body["code"] == "too_many_attempts" and "try again" in body["error"]
        assert post("/hub-api/users/Carol/unlock", {"password": "c"})[0] == 200
        with srv._unlock_failures_lock:
            for key, stamps in srv._unlock_failures.items():
                srv._unlock_failures[key] = [t - viewer.UNLOCK_FAILURE_WINDOW_S - 1 for t in stamps]
        assert post("/hub-api/users/Bob/unlock", {"password": "pw"})[0] == 200


def test_slow_hub_work_runs_outside_folder_locks(tmp_path, monkeypatch):
    import threading

    cache = tmp_path / "cache"
    _make_cache(cache)
    with listening(cache, hub_dir=tmp_path / "hub", default_name="Trial", no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        assert not hasattr(srv, "folder_write_lock")
        entered, release = threading.Event(), threading.Event()
        real_scan = srv.hub.scan_raw

        def slow_scan(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return {"ok": True}

        monkeypatch.setattr(srv.hub, "scan_raw", slow_scan)
        result = {}
        scan = Thread(target=lambda: result.setdefault("scan", http_req(
            port, "/hub-api/scan", method="POST", body={"raw_dir": str(tmp_path)})))
        scan.start()
        try:
            assert entered.wait(5)
            started = time.monotonic()
            assert http_req(port, "/hub-api/experiments/trial", method="PATCH", body={"name": "Renamed"})[0] == 200
            assert http_req(port, "/hub-api/users", method="POST", body={"name": "Dana"})[0] == 201
            assert time.monotonic() - started < 5
        finally:
            release.set()
            scan.join(10)
        assert result["scan"][0] == 200

        # The permission check repeats inside the insert transaction, after the slow scan.
        raw = _make_raw_experiment(tmp_path / "raw")

        def scan_then_protect(*args, **kwargs):
            srv.hub.update_user_access("Dana", new_password="late")
            return real_scan(*args, **kwargs)

        monkeypatch.setattr(srv.hub, "scan_raw", scan_then_protect)
        monkeypatch.setattr(srv.hub._queue, "put", lambda item: None)
        status, _, data = http_req(port, "/hub-api/experiments", method="POST",
                                   body=dict(name="Race", owner="Dana", raw_dir=str(raw), frame_interval_s=300))
        assert status == 403 and "Dana" in json.loads(data)["error"]
        assert not [e for e in srv.hub.list_experiments() if e["name"] == "Race"]


def test_fork_explorer_validates_mode_reuses_focus_and_bounds_processes(tmp_path, monkeypatch):
    import subprocess
    import threading
    from pathlib import Path

    fork = tmp_path / "forks" / "alice"
    module = fork / "microscopy/position_viewer"
    module.mkdir(parents=True)
    (module / "helper.py").write_text("VERSION = 1\n")
    (module / "explorer.py").write_text(
        "from pathlib import Path\n"
        "def build_explorer_bundle(**kw):\n"
        "    return dict(mode=kw['review_mode'], version=Path(__file__).with_name('helper.py').read_text(),\n"
        "                focus={p: [t.get('defocused_frames'), t.get('focus_scores')]\n"
        "                       for p, t in kw['tracking_by_pos'].items()})\n")
    monkeypatch.setenv("MICROSCOPY_CODE_ROOTS", str(tmp_path / "forks"))
    cache = tmp_path / "cache"
    _make_cache(cache)
    sharp = np.random.default_rng(3).integers(100, 200, (32, 32), dtype=np.uint16)
    np.save(cache / "0" / "Phase-512.npy", np.stack([sharp, np.full_like(sharp, 150)]))

    calls = []
    active = {"now": 0, "max": 0}
    guard = threading.Lock()
    real_run = subprocess.run

    def counting_run(*args, **kwargs):
        with guard:
            calls.append(1)
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            time.sleep(0.2)
            return real_run(*args, **kwargs)
        finally:
            with guard:
                active["now"] -= 1

    monkeypatch.setattr(subprocess, "run", counting_run)
    with listening(cache, hub_dir=tmp_path / "hub", default_name="Trial", no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        sources = json.loads(http_req(port, "/hub-api/code-sources?refresh=1")[2])["sources"]
        source = next(s for s in sources if Path(s["path"]) == fork.resolve())
        cookie = http_req(port, "/hub-api/code-sources/select", method="POST",
                          body={"id": source["id"]})[1]["Set-Cookie"].split(";")[0]
        url = "/exp/trial/position-data/explorer?mode="
        status, _, data = http_req(port, url + "bogus", headers={"Cookie": cookie})
        assert status == 400 and b"mode" in data and not calls
        bundle = json.loads(http_req(port, url + "raw", headers={"Cookie": cookie})[2])
        frames, scores = bundle["focus"]["0"]
        assert frames == [1] and len(scores) == 2  # Injected from the parent's cached focus QC.
        assert bundle["version"] == "VERSION = 1\n" and len(calls) == 1
        assert json.loads(http_req(port, url + "raw", headers={"Cookie": cookie})[2]) == bundle
        assert len(calls) == 1
        (module / "helper.py").write_text("VERSION = 22\n")  # Editing any viewer module invalidates.
        assert json.loads(http_req(port, url + "raw", headers={"Cookie": cookie})[2])["version"] == "VERSION = 22\n"
        assert len(calls) == 2

        dataset = srv.get_dataset("trial")
        errors = []

        def load(i):
            try:
                dataset.fork_explorer(dict(source, id=f"parallel-{i}"), "raw", exp_id="trial")
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        workers = [Thread(target=load, args=(i,)) for i in range(5)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        assert not errors and len(calls) == 7 and active["max"] <= 2


def test_public_tiles_stay_cacheable_and_private_tiles_do_not(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    _make_cache(cache)
    with listening(cache, hub_dir=tmp_path / "hub", default_name="Trial", no_auth=True, preload_ram=False) as srv:
        port = srv.server_port
        tile = "/exp/trial/position-data/zoom?pos=0&f=0&x=0&y=0&n=2"
        status, headers, _ = http_req(port, tile)
        assert status == 200 and headers["Cache-Control"] == "private, max-age=86400"
        assert http_req(port, "/exp/trial/position-data/meta?pos=0")[1]["Cache-Control"] == "no-store"

        connections = []
        real_connect = srv.hub.connect

        def counting_connect(*args, **kwargs):
            connections.append(1)
            return real_connect(*args, **kwargs)

        monkeypatch.setattr(srv.hub, "connect", counting_connect)
        srv.hub.invalidate_access_cache()
        for _ in range(6):
            assert http_req(port, tile)[0] == 200
        assert len(connections) <= 1  # One snapshot serves every tile inside the TTL.
        monkeypatch.setattr(srv.hub, "connect", real_connect)

        status, headers, _ = http_req(port, "/hub-api/users/Hagai/access", method="PATCH",
                                      body={"new_password": "pw", "read_public": False})
        cookie = headers["Set-Cookie"].split(";")[0]
        assert http_req(port, tile)[0] == 403  # Invalidated at once, not after the TTL.
        status, headers, _ = http_req(port, tile, headers={"Cookie": cookie})
        assert status == 200 and headers["Cache-Control"] == "no-store"
        status, headers, _ = http_req(port, "/hub-api/users/Hagai/access", method="PATCH", headers={"Cookie": cookie},
                                      body={"current_password": "pw", "read_public": True})
        assert status == 200
        assert http_req(port, tile)[1]["Cache-Control"] == "private, max-age=86400"


def test_browse_and_inputs_cannot_reach_private_hub_folders(tmp_path, monkeypatch):
    from urllib.parse import quote

    hub_dir = tmp_path / "hub"
    with listening(hub_dir=hub_dir, no_auth=True) as srv:
        port = srv.server_port
        srv.hub.create_user("Bob", "pw", read_public=False)
        bob_raw = _make_raw_experiment(srv.hub.users_dir / "bob" / "raw")

        def browse(path, cookie=""):
            return http_req(port, "/hub-api/browse?path=" + quote(str(path)), headers={"Cookie": cookie})

        status, _, data = browse(hub_dir)
        listing = json.loads(data)
        assert status == 200 and "users" not in {d["name"] for d in listing["dirs"]}
        assert "experiments" in {d["name"] for d in listing["dirs"]}
        assert not {"hub.sqlite", ".hub_session_secret"} & {f["name"] for f in listing["files"]}
        for path in (srv.hub.users_dir, srv.hub.users_dir / "bob", bob_raw, srv.hub.users_dir / "hagai"):
            assert browse(path)[0] == 403, path
        assert browse(tmp_path)[0] == 200

        monkeypatch.setattr(srv.hub._queue, "put", lambda item: None)
        steal = dict(name="Steal", owner="Eve", raw_dir=str(bob_raw), frame_interval_s=300)
        status, _, data = http_req(port, "/hub-api/experiments", method="POST", body=steal)
        assert status == 403 and "private Hub folder" in json.loads(data)["error"]
        masks = srv.hub.users_dir / "bob" / "masks"
        masks.mkdir()
        outside = _make_raw_experiment(tmp_path / "raw")
        status, _, data = http_req(port, "/hub-api/experiments", method="POST",
                                   body=dict(steal, raw_dir=str(outside), masks_dir=str(masks)))
        assert status == 403 and "private Hub folder" in json.loads(data)["error"]
        assert http_req(port, "/hub-api/scan", method="POST", body={"raw_dir": str(bob_raw)})[0] == 403

        cookie = http_req(port, "/hub-api/users/Bob/unlock", method="POST",
                          body={"password": "pw"})[1]["Set-Cookie"].split(";")[0]
        session = {"Cookie": cookie}
        assert http_req(port, "/hub-api/scan", method="POST", body={"raw_dir": str(bob_raw)}, headers=session)[0] == 200
        status, _, data = http_req(port, "/hub-api/experiments", method="POST", headers=session,
                                   body=dict(steal, owner="Bob"))
        assert status == 201, data

        # Registered results of private folders are protected wherever they live.
        bob_cache = tmp_path / "bob_cache"
        _make_cache(bob_cache)
        srv.hub.register_existing("bob-old", name="Old", owner="Bob", cache_dirs=[bob_cache])
        external = tmp_path / "archived_outputs"
        external.mkdir()
        with srv.hub.connect() as db:
            db.execute("UPDATE experiments SET out_dir=? WHERE id=?", (str(external), "bob-old"))
        srv.hub.create_user("Alice", "alice-pw", read_public=False)
        alice_cookie = http_req(port, "/hub-api/users/Alice/unlock", method="POST",
                                body={"password": "alice-pw"})[1]["Set-Cookie"].split(";")[0]
        for private in (external, bob_cache):
            assert browse(private, alice_cookie)[0] == 403
            assert browse(private, cookie)[0] == 200
        entries = json.loads(browse(tmp_path, alice_cookie)[2])["dirs"]
        assert not {external.name, bob_cache.name} & {entry["name"] for entry in entries}
        assert bob_cache.resolve() in srv.hub.private_roots()
        assert srv.hub.private_roots(["bob"]) == [(srv.hub.users_dir / "alice").resolve()]
        status, _, _ = http_req(port, "/hub-api/experiments", method="POST",
                                body=dict(steal, raw_dir=str(bob_cache)))
        assert status == 403


def test_retry_keeps_original_code_source_and_records_executed_commit(tmp_path, monkeypatch):
    from pathlib import Path
    from microscopy.position_viewer import experiment_types

    sha = "fe" * 20
    fork = _fake_git_checkout(tmp_path / "forks" / "alice", branch="exp", sha=sha)
    monkeypatch.setenv("MICROSCOPY_CODE_ROOTS", str(tmp_path / "forks"))

    def run(cmd, *, cwd, env, **kwargs):
        assert Path(cwd) == fork.resolve()
        out = Path(cmd[cmd.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "onboarding_manifest.json").write_text(json.dumps(
            {"primary_cache_dir": str(out / "cache"), "reviews_db": str(out / "reviews.sqlite"), "results": {}}))

    monkeypatch.setattr(experiment_types, "_run_subprocess", run)
    with listening(hub_dir=tmp_path / "hub", no_auth=True) as srv:
        port = srv.server_port
        hub = srv.hub
        monkeypatch.setattr(hub._queue, "put", lambda item: None)
        ident = next(s["id"] for s in hub.code_sources(refresh=True) if Path(s["path"]) == fork.resolve())
        exp = hub.create_experiment(dict(name="Fork", raw_dir=str(_make_raw_experiment(tmp_path / "raw")),
                                         frame_interval_s=300, use_omnipose=False, code_source=ident))

        def failed():
            with hub.connect() as db:
                db.execute("UPDATE experiments SET status='failed' WHERE id=?", (exp["id"],))

        retry = f"/hub-api/experiments/{exp['id']}/retry"
        failed()
        # No body and no fork cookie: the original fork is kept (it used to switch to the active main).
        status, _, data = http_req(port, retry, method="POST")
        assert status == 200 and json.loads(data)["code_source"] == ident
        failed()
        assert json.loads(http_req(port, retry, method="POST", body={})[2])["code_source"] == ident
        failed()
        assert json.loads(http_req(port, retry, method="POST", body={"code_source": "main"})[2])["code_source"] == "main"
        failed()
        assert hub.retry_experiment(exp["id"])["code_source"] == "main"
        failed()
        assert hub.retry_experiment(exp["id"], ident)["code_source"] == ident

        # The job records the checkout it actually ran, read when it starts.
        with hub.connect() as db:
            row = db.execute("SELECT run_id, job_config FROM experiments WHERE id=?", (exp["id"],)).fetchone()
        assert json.loads(row["job_config"])["code_commit"] == sha[:7]
        (fork / ".git/refs/heads/exp").write_text("ba" * 20 + "\n")  # The fork moved after queueing.
        hub._run_job(exp["id"], row["run_id"])
        done = hub.get_experiment(exp["id"])
        assert done["status"] == "ready", done["error"]
        assert done["summary"]["executed_branch"] == "exp"
        assert done["summary"]["executed_commit"] == "bababab"
        assert done["summary"]["executed_code_root"] == str(fork.resolve())
        manifest = json.loads((Path(done["out_dir"]) / "onboarding_manifest.json").read_text())
        assert manifest["executed_commit"] == "bababab"

        with hub.connect() as db:
            cfg = dict(json.loads(row["job_config"]), code_source="vanished-1234")
            db.execute("UPDATE experiments SET job_config=? WHERE id=?", (json.dumps(cfg), exp["id"]))
        failed()
        status, _, data = http_req(port, retry, method="POST")
        assert status == 400 and "no longer available" in json.loads(data)["error"]


def test_scanlag_code_dir_override_only_for_forks(tmp_path, monkeypatch):
    import re
    import sys
    from microscopy.position_viewer import experiment_types as et

    env_dir = tmp_path / "env_scanlag"
    (env_dir / "scripts").mkdir(parents=True)
    monkeypatch.setenv("SCANLAG_CODE_DIR", str(env_dir))
    fork = _fake_git_checkout(tmp_path / "fork", branch="scan", sha="12" * 20)
    (fork / "scanlag").mkdir()
    cfg = dict(code_root=str(fork), raw_dir=str(tmp_path), out_dir=str(tmp_path / "out"))
    for main_cfg in (dict(cfg, code_source="main"), cfg):
        with pytest.raises(FileNotFoundError, match=re.escape(str(env_dir.resolve()))):
            et.run_scanlag_job(main_cfg)
    with pytest.raises(FileNotFoundError, match=re.escape(str(fork / "scanlag"))):
        et.run_scanlag_job(dict(cfg, code_source="alice-1234"))

    (fork / "scanlag" / "scripts").mkdir()
    (fork / "scanlag" / "scripts" / "scanlag_pipeline.py").write_text("")
    monkeypatch.setattr(et, "find_scanlag_python", lambda: sys.executable)
    monkeypatch.setattr(et, "_run_subprocess", lambda cmd, **kwargs: None)
    monkeypatch.setattr(et, "_write_density_index_html", lambda *args: None)
    monkeypatch.setattr(et, "_collect_scanlag_summary", lambda out, is_density_only: {"n_plates": 1})
    summary = et.run_scanlag_job(dict(cfg, code_source="alice-1234", presets=["scanlag_density_only"]))
    assert summary == {"n_plates": 1, "executed_code_root": str(fork.resolve()),
                       "executed_branch": "scan", "executed_commit": "1212121"}


def test_explorer_labels_without_condition_or_strain():
    from microscopy.position_viewer.explorer import UNLABELED, build_explorer_bundle

    tracking = {p: {"records": [{"founder_id": "3"}]} for p in ("1", "2")}
    blank = build_explorer_bundle([dict(pos="1"), dict(pos="2")], tracking)
    assert blank["data"]["_label"] == ["Pos 1 · #3", "Pos 2 · #3"]
    assert not {"condition", "strain"} & set(blank["spec"]["columns"])
    assert all("" not in column.get("order", []) for column in blank["spec"]["columns"].values())

    mixed = build_explorer_bundle([dict(pos="1", condition="LB"), dict(pos="2")], tracking)
    column = mixed["spec"]["columns"]["condition"]
    assert column["order"] == ["LB", UNLABELED] and "" not in column["colors"]
    assert mixed["data"]["condition"] == ["LB", UNLABELED]
    assert mixed["data"]["_label"] == ["LB · Pos 1 · #3", "Pos 2 · #3"]
