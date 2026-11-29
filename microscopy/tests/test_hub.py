"""Tests for the multi-experiment Lab Microscopy Hub, folder browser, and /exp/<id>/ routing."""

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
    with viewer.FastThreadingHTTPServer(roots, port=0, **options) as srv:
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
        assert st == 200 and b"Lab Microscopy Hub" in body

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
        assert st == 200 and b"Lab Microscopy Hub" in body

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
