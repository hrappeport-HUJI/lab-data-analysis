import json
import subprocess
import sys
from contextlib import contextmanager
from http.client import HTTPConnection
from queue import Queue
from threading import Thread
from urllib.parse import urlsplit

import numpy as np
import pytest
import tifffile

from microscopy.importing import initialize, template
from microscopy.position_viewer import server as viewer
from microscopy.position_viewer.cache import build_position_cache, build_project_viewer_cache
from microscopy.storage import write_json


DATA = "/position-data/"


@contextmanager
def listening(*roots, **options):
    with viewer.FastThreadingHTTPServer(roots, port=0, **options) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def request(port, path, headers=None, method="GET"):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        assert response.version == 11
        body = response.read()
        if method != "HEAD":
            assert len(body) == int(response.getheader("Content-Length"))
        return response.status, response.headers, body
    finally:
        connection.close()


def payload(server, path):
    status, _, body = request(server.server_port, DATA + path)
    assert status == 200, body
    return body


def read(server, path):
    return json.loads(payload(server, path))


def tracking(root, pos, *, channels=None, **metadata):
    folder = root / pos
    write_json(folder / "tracking.json", {"records": [], "times": [0, 60], **metadata})
    write_json(folder / "channels.json", channels if channels is not None else {"Phase": [0, 1]})
    return folder


def test_discovery_and_position_files(tmp_path):
    root = tmp_path / "cache"
    tracking(root, "P10", strain="S10", label="Tenth position")
    tracking(root, "P2", condition="S2", strain="fallback")
    tracking(root, "P1")
    write_json(root / "unfinished" / "tracking.json", {})
    with listening(root, no_auth=True) as server:
        assert read(server, "list") == [
            {"pos": "P1", "strain": "", "label": "Pos P1"},
            {"pos": "P2", "strain": "S2", "label": "Pos P2"},
            {"pos": "P10", "strain": "S10", "label": "Tenth position"},
        ]
        meta = read(server, "meta?pos=P1")
        assert (meta["height"], meta["width"]) == (2048, 2048)
    default = [{"pos": "P10", "strain": "Z", "label": "Selected by default"}]
    explicit = [{"pos": "P2", "strain": "X", "label": "Second"},
                {"pos": "P1", "strain": "Y", "label": "First"}]
    write_json(root / "positions.json", default)
    selection = tmp_path / "explicit.json"
    write_json(selection, explicit)
    with listening(root, no_auth=True) as auto, listening(root, positions_file=selection, no_auth=True) as custom:
        assert read(auto, "list") == default
        assert read(custom, "list") == explicit
        assert request(custom.server_port, DATA + "meta?pos=P10")[0] == 400
        assert request(custom.server_port, DATA + "meta?pos=..%2f..")[0] == 400


def test_multi_root_file_fallback(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    primary = tracking(first, "2", condition="Primary")
    fallback = tracking(second, "2", condition="Secondary")
    tracking(second, "10")
    np.save(primary / "Phase-2048.npy", np.full((2, 10, 13), 5, dtype="uint16"))
    np.save(fallback / "Phase-2048.npy", np.full((2, 10, 13), 7, dtype="uint16"))
    np.save(fallback / "Phase-512.npy", np.full((2, 10, 13), 9, dtype="uint16"))
    write_json(fallback / "Phase-1-hist.json", [[5], [130]])
    write_json(fallback / "u-1.json", [[[1, 1], [2, 2], [3, 1]]])
    (primary / "channels.json").unlink()
    with listening(first, second, no_auth=True) as server:
        assert [p["pos"] for p in read(server, "list")] == ["2", "10"]
        meta = read(server, "meta?pos=2")
        assert (meta["condition"], meta["height"], meta["width"]) == ("Primary", 10, 13)
        assert read(server, "hist?pos=2&f=1&ch=Phase") == [[5], [130]]
        assert read(server, "u?pos=2&f=1") == [[[1, 1], [2, 2], [3, 1]]]
        assert payload(server, "zoom?pos=2&f=1&x=0&y=0&n=2") == b"\x05\x00" * 4
        assert payload(server, "overview?pos=2&f=1&s=512") == b"\x09\x00" * 130
        assert payload(server, "overview?pos=2&f=1&s=1024") == b"\x05\x00" * 130


@pytest.fixture
def legacy_cache(tmp_path):
    root = tmp_path / "legacy"
    folder = tracking(root, "3", channels={"Phase": [0, 1], "PI": [1]},
                      records=[{"x": 5, "y": 4, "founder_id": "f3", "decision": "divided"}])
    for n in (512, 1024, 2048):
        np.save(folder / f"Phase-{n}.npy", np.full((2, n, n), n, dtype="uint16"))
        np.save(folder / f"PI-{n}.npy", np.full((1, n, n), n + 1, dtype="uint16"))
    packed = np.zeros((2, 2048, 256), dtype="uint8")
    packed[1, :8, :2] = 0b10101010  # half foreground in each 2x2 or 4x4 output pixel
    np.save(folder / "colony.npy", packed)
    polygon = [[1, 2], [3, 2], [2, 5]]
    write_json(folder / "a-1.json", {"0": [polygon]})
    write_json(folder / "u-1.json", [polygon])
    write_json(folder / "PI-1-hist.json", [[2049], [2048 ** 2]])
    return root, polygon


def test_legacy_http_endpoints(legacy_cache):
    root, polygon = legacy_cache
    with listening(root, no_auth=True) as server:
        assert read(server, "list") == [{"pos": "3", "strain": "", "label": "Pos 3"}]
        meta = read(server, "meta?pos=3")
        assert meta["channels"] == {"Phase": [0, 1], "PI": [1]}
        assert meta["anchors"] == [[[5, 4]], [[2.0, 3.0]]]
        assert read(server, "a?pos=3&f=0") == {}
        assert read(server, "u?pos=3&f=0") == []
        assert read(server, "a?pos=3&f=1") == {"0": [polygon]}
        assert read(server, "u?pos=3&f=1") == [polygon]
        assert read(server, "hist?pos=3&f=0&ch=PI") is None
        assert read(server, "hist?pos=3&f=1&ch=PI") == [[2049], [2048 ** 2]]
        for path, mime in (("/", "text/html"), ("/position", "text/html"),
                           ("/position.js", "application/javascript"), ("/position.css", "text/css")):
            status, headers, body = request(server.server_port, path)
            assert status == 200 and body and headers["Content-Type"].startswith(mime)
            status, headers, head = request(server.server_port, path, method="HEAD")
            assert status == 200 and not head and int(headers["Content-Length"]) == len(body)
        assert request(server.server_port, DATA + "meta?pos=3&f=3")[0] == 200
        assert request(server.server_port, DATA + "u?pos=3&f=3")[0] == 400
        assert request(server.server_port, DATA + "overview?pos=3&f=1&s=800")[0] == 400
        assert request(server.server_port, DATA + "zoom?pos=3&f=1&x=2047&y=0&n=2")[0] == 400
        assert request(server.server_port, DATA + "unknown")[0] == 404


@pytest.mark.parametrize("size", [512, 1024, 2048])
def test_legacy_overview_planes_and_popcounts(legacy_cache, size):
    root, _ = legacy_cache
    area = size * size
    step = 2048 // size
    with listening(root, no_auth=True) as server:
        raw = payload(server, f"overview?pos=3&f=1&s={size}&ch=PI&mask=1")
        assert len(raw) == 3 * area
        assert np.all(np.frombuffer(raw, "<u2", area) == size + 1)
        expected = np.zeros((size, size), dtype="uint8")
        expected[:8 // step, :16 // step:(2 if step == 1 else 1)] = 1
        np.testing.assert_array_equal(np.frombuffer(raw, "u1", area, 2 * area).reshape(size, size), expected)
        assert payload(server, f"overview?pos=3&f=0&s={size}&ch=PI") == b""


def test_legacy_zoom_channel_order_and_mask(legacy_cache):
    root, _ = legacy_cache
    with listening(root, no_auth=True) as server:
        route = "zoom?pos=3&f=1&x=7&y=2&n=4"
        both = np.frombuffer(payload(server, route), "<u2").reshape(2, 16)
        assert np.all(both[0] == 2048) and np.all(both[1] == 2049)
        assert payload(server, route + "&ch=PI,Phase") == both[::-1].tobytes()
        assert payload(server, route + "&ch=&mask=1") == bytes([0, 1, 0, 1]) * 4


def test_network_auth_and_loopback(tmp_path, monkeypatch):
    tracking(tmp_path, "1")
    monkeypatch.setattr(viewer, "access_key", lambda: "a" * 32)
    monkeypatch.setattr(viewer, "local_addresses", lambda: {"test-pc"})
    with pytest.raises(ValueError, match="requires --allow-client"):
        viewer.FastThreadingHTTPServer([tmp_path], host="0.0.0.0")
    with pytest.raises(ValueError, match="only on loopback"):
        viewer.FastThreadingHTTPServer([tmp_path], host="0.0.0.0", allow_clients=["127.0.0.1"], no_auth=True)
    with listening(tmp_path, host="0.0.0.0", allow_clients=["192.0.2.7/24"]) as server:
        port = server.server_port
        login = "/position?key=" + "a" * 32
        route = DATA + "list"
        assert server.links == [f"http://{host}:{port}{login}" for host in ("127.0.0.1", "test-pc")]
        assert request(port, route)[0] == 403
        assert request(port, "/position?key=wrong")[0] == 403
        assert request(port, login, {"Host": f"other.invalid:{port}"})[0] == 403
        assert request(port, login, {"Origin": "http://other.invalid"})[0] == 403
        status, headers, _ = request(port, login, {"Origin": f"http://127.0.0.1:{port}"})
        assert status == 303 and headers["Location"] == "/position"
        cookie = headers["Set-Cookie"]
        assert {"HttpOnly", "SameSite=Strict", "Path=/"} <= set(cookie.split("; ")[1:])
        assert request(port, route, {"Cookie": cookie.split(";")[0]})[0] == 200
        assert request(port, route, {"Cookie": f"{viewer.COOKIE}=wrong"})[0] == 403
    with listening(tmp_path) as default, listening(tmp_path, host="localhost", no_auth=True) as local:
        assert request(default.server_port, DATA + "list")[0] == 403
        assert "?key=" in default.links[0]
        assert "?" not in local.links[0]
        assert request(local.server_port, DATA + "list")[0] == 200
        assert request(local.server_port, DATA + "list", {"Origin": "http://other.invalid"})[0] == 403


@pytest.mark.parametrize("subcommand", [[], ["serve"]], ids=["direct", "serve"])
def test_cli_prints_actual_ephemeral_listening_url(tmp_path, subcommand):
    tracking(tmp_path, "1")
    args = [sys.executable, "-m", "microscopy.position_viewer", *subcommand,
            "--cache-dir", str(tmp_path), "--port", "0", "--no-auth"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        lines = Queue()
        reader = Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True)
        reader.start()
        try:
            url = urlsplit(lines.get(timeout=15).strip().split()[-1])
            assert (url.hostname, url.path) == ("127.0.0.1", "/position")
            assert url.port > 0
            assert request(url.port, url.path)[0] == 200
        finally:
            process.terminate()
            process.wait(timeout=5)
            reader.join(timeout=5)


def test_build_rectangular_cache_with_sparse_channels(tmp_path):
    output = tmp_path / "cache"
    height, width = 9, 1025
    phase = np.arange(height * width, dtype=np.uint16).reshape(height, width)
    masks = np.zeros_like(phase, dtype=bool)
    masks[:, :width - 1] = True
    polygon = [[1, 2], [3, 2], [2, 5]]
    build_position_cache(
        output, lambda idx: phase + idx, pos="sample-2", strain="Control",
        label="Control field", times=[0, None],
        channels={"far red": {1: phase + 20}},
        colony_masks=lambda idx: masks, assigned={0: {"0": [polygon]}},
        unassigned={1: [polygon]}, records=[{"x": 2, "y": 3}],
    )
    assert np.load(output / "sample-2" / "colony.npy").shape == (2, height, 129)
    with listening(output, no_auth=True) as server:
        assert read(server, "list") == [{"pos": "sample-2", "strain": "Control", "label": "Control field"}]
        meta = read(server, "meta?pos=sample-2")
        assert (meta["height"], meta["width"], meta["times"]) == (height, width, [0, None])
        assert meta["channels"] == {"Phase": [0, 1], "far red": [1]}
        assert read(server, "hist?pos=sample-2&f=0&ch=far+red") is None
        values, counts = read(server, "hist?pos=sample-2&f=1&ch=far+red")
        assert (values[0], values[-1], sum(counts)) == (20, 20 + phase.size - 1, phase.size)
        assert read(server, "u?pos=sample-2&f=1") == [polygon]
        route = "overview?pos=sample-2&f=1&ch=far+red&mask=1"
        raw = payload(server, route + "&s=2048")
        assert raw == (phase + 20).astype("<u2").tobytes() + masks.astype("u1").tobytes()
        for size, rows in ((512, 4), (1024, 9)):
            raw = payload(server, route + f"&s={size}")
            assert len(raw) == rows * size * 3
            assert np.frombuffer(raw[2 * rows * size:], "u1").reshape(rows, size)[0, 0] == 1
        zoom = payload(server, "zoom?pos=sample-2&f=0&x=1022&y=2&n=3&ch=Phase,far+red&mask=1")
        assert zoom == phase[2:5, 1022:1025].tobytes() + bytes([1, 1, 0]) * 3
    with pytest.raises(FileExistsError):
        build_position_cache(output, [phase])


def test_failed_build_does_not_publish_partial_cache(tmp_path):
    out = tmp_path / "cache"
    with pytest.raises(ValueError, match="Colony mask and frame dimensions differ"):
        build_position_cache(out, [np.zeros((3, 4), dtype="uint16")], colony_masks=[np.zeros((1, 1))])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["standard", "founder_v2"])
def test_project_builder_uses_run_graph_and_label_planes(tmp_path, mode):
    config = template()
    config.update(structure_channel="phase", conditions={"7": "Control"}, frame_interval_s=60, expected_frame_step=2,
                  fluorescence_channels=["FarRed"])
    config["tracking"]["confirmation_frames"] = 0
    if mode == "founder_v2":
        config["tracking"]["events"] = mode
    write_json(tmp_path / "config.json", config)
    raw = tmp_path / "raw"
    shape = (12, 19)
    for frame, channel in [(7, "phase"), (8, "FarRed"), (9, "phase"), (11, "phase")]:
        path = raw / "Pos7" / channel / f"img_{frame:03}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.full(shape, frame, dtype="uint16"))
    project = initialize(raw, tmp_path / "config.json", tmp_path / "project")
    run_id = "synthetic"
    run_dir = project.run_path(run_id)
    (run_dir / "labels").mkdir(parents=True)
    planes = {}
    for frame in [7, 9, 11]:
        labels = np.zeros(shape, dtype=np.uint32)
        if frame != 11:
            labels[2:4, 2:6] = 20
            labels[7:9, 10:12] = 50_000  # orphan, absent from the run's graph
        if frame == 9:
            labels[2:4, 6:8] = 30
        name = f"labels/0000_{frame:09}.npz"
        np.savez(run_dir / name, labels=labels)
        planes[f"7|{frame}"] = name
    nodes = [
        {"id": oid, "field": "7", "frame": frame, "label": label, "x": x, "y": 3,
         "labels_file": planes[f"7|{frame}"]}
        for oid, frame, label, x in [("root", 7, 20, 4), ("daughter-a", 9, 20, 4), ("daughter-b", 9, 30, 7)]
    ]
    run = {"run_id": run_id, "manifest_digest": project.config["manifest_digest"],
           "fields": ["7"], "config": project.config, "quality": [], "observations": nodes,
           "edges": [["root", "daughter-a"], ["root", "daughter-b"]],
           "founders": [{"id": "root", "field": "7", "observation_id": "root",
                        "baseline_frame": 7, "delayed_start": False}]}
    if mode == "founder_v2":
        run.update(edges=[], label_planes=planes, founder_events={
            "root": {"decision": "pi_positive_death", "lower_frame": 7, "upper_frame": 9,
                     "event_frame": 9, "pi_surge_frame": 9, "last_identity_frame": 9,
                     "tracking_end_reason": "pi_positive_death",
                     "pi_0": 150.0, "pi_max": 1200.0, "pi_last": 1100.0,
                     "growth_ratio": 1.4, "elongation_ratio": 1.2,
                     "frame0_scores": {"area0": 320, "baseline_yfp_net": 45.5},
                     "observation_ids": ["root", "daughter-a", "daughter-b"]},
        })
    write_json(run_dir / "run.json", run)
    write_json(project.root / "latest_run.json", {"run_id": run_id})
    before = (run_dir / "run.json").read_bytes()
    output = tmp_path / "cache"
    if mode == "founder_v2":
        subprocess.run([sys.executable, "-m", "microscopy.position_viewer", "build",
                        str(project.root), str(output), "--run-id", run_id, "--field", "7"],
                       check=True, timeout=15)
    else:
        assert build_project_viewer_cache(project.root, output, fields=["7"]) == output
    assert (run_dir / "run.json").read_bytes() == before
    assert not (project.root / "reviews.sqlite").exists()
    with listening(output, no_auth=True) as server:
        assert read(server, "list") == [{"pos": "7", "strain": "Control", "label": "Pos 7"}]
        meta = read(server, "meta?pos=7")
        assert meta["frames"] == [7, 8, 9, 11]
        assert meta["channels"] == {"phase": [0, 2, 3], "FarRed": [1]}
        record, = meta["records"]
        assert record["reviewed"] is False
        key = "division_frame" if mode == "standard" else "pi_surge_frame"
        assert record[key] == 2
        assert record["decision"] == ("divided" if mode == "standard" else "pi_positive_death")
        assert len(read(server, "a?pos=7&f=2")["0"]) == 2
        assert len(read(server, "u?pos=7&f=2")) == 1
        assert read(server, "a?pos=7&f=1") == {}
        assert payload(server, "zoom?pos=7&f=1&x=0&y=0&n=2&ch=FarRed") == b"\x08\x00" * 4
        mask = payload(server, "overview?pos=7&f=2&ch=&mask=1")
        assert sum(mask) == 16
        if mode == "founder_v2":
            bundle = read(server, "explorer")
            assert bundle["n"] == 1
            assert bundle["data"]["pi_0"] == [150.0]
            assert bundle["data"]["pi_max"] == [1200.0]
            assert bundle["data"]["growth_ratio"] == [1.4]
            assert bundle["data"]["area0"] == [320.0]
            assert bundle["data"]["f0_baseline_yfp_net"] == [45.5]


def test_explorer_bundle_endpoints_and_csv_enrichment(tmp_path):
    root = tmp_path / "cache"
    tracking(
        root,
        "22",
        strain="EPEC Tol",
        times={"0": 60.0, "1": 1860.0, "2": 3660.0, "3": 5460.0},
        records=[
            {
                "id": "f22-t0-o2",
                "founder_id": "2",
                "x": 120.5,
                "y": 340.2,
                "decision": "divided",
                "last_single_frame": 1,
                "division_frame": 2,
                "last_valid_frame": 3,
                "pi_0": 200.0,
                "pi_max": 400.0,
                "pi_last": 150.0,
                "pi_status": "divided",
                "tracking_end_reason": "division",
                "reviewed": True,
                "is_doublet": False,
                "label0_ids": [2],
            },
            {
                "id": "f22-t0-o5",
                "founder_id": "5",
                "x": 510.0,
                "y": 90.0,
                "decision": "not_grown",
                "last_valid_frame": 3,
                "pi_0": 800.0,
                "pi_max": 2400.0,
                "pi_last": 2200.0,
                "pi_status": "probably_dead",
                "pi_surge_frame": 2,
                "tracking_end_reason": "pi_positive_death",
                "reviewed": False,
                "is_doublet": True,
                "label0_ids": [5],
            },
        ],
    )
    tracking(
        root,
        "p3_10",
        strain="Pilot_3",
        times=[0.0, 3600.0, 7200.0],
        records=[
            {
                "founder_id": "9",
                "x": 20.0,
                "y": 40.0,
                "decision": "excluded",
                "excluded_reason": "edge",
                "reviewed": False,
            }
        ],
    )
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(
        "founder_id,pos,label0,area0,growth_ratio,custom_metric,treatment\n"
        "f22-t0-o2,22,2,420,2.5,11.5,ampicillin\n"
        "other-id,22,5,310,1.1,4.2,control\n",
        encoding="utf-8",
    )
    with listening(root, metrics_csv=csv_path, no_auth=True) as server:
        status, headers, html = request(server.server_port, "/data-explorer")
        assert status == 200 and headers["Content-Type"].startswith("text/html")
        assert b"bootViewer" in html and b"explorer:focus" in html

        if viewer._find_plotly_js() is not None:
            assert b"/plotly.min.js" in html
            p_status, p_headers, p_body = request(server.server_port, "/plotly.min.js", method="HEAD")
            assert p_status == 200 and p_headers["Content-Type"].startswith("application/javascript")
            assert int(p_headers["Content-Length"]) > 100_000 and not p_body
        else:
            assert viewer.PLOTLY_CDN.encode() in html

        bundle = read(server, "explorer")
        assert bundle["n"] == 3
        assert bundle["ids"] == ["22:0", "22:1", "p3_10:0"]
        data = bundle["data"]
        assert data["_pos"] == ["22", "22", "p3_10"]
        assert data["_record_index"] == [0, 1, 0]
        assert data["_founder_id"] == ["2", "5", "9"]
        assert data["_event_frame"] == [2, 2, 0]
        assert data["outcome"] == ["division", "probably dead (PI)", "exclusion"]
        assert data["founder_type"] == ["singlet", "doublet", "excluded"]
        assert data["lag_h"] == [0.75, None, None]
        assert data["pi_ratio"] == [2.0, 3.0, None]
        assert data["area0"] == [420.0, 310.0, None]
        assert data["growth_ratio"] == [2.5, 1.1, None]
        assert data["custom_metric"] == [11.5, 4.2, None]
        assert data["treatment"] == ["ampicillin", "control", "none"]
        assert bundle["spec"]["columns"]["treatment"]["kind"] == "category"
        assert "treatment" in bundle["spec"]["filters"]
        assert bundle["spec"]["views"][0]["name"] == "Initial PI vs lag"
        assert bundle["spec"]["features"]["cdf"]["column"] == "lag_h"


def test_explorer_empty_cache_and_auth_enforcement(tmp_path, monkeypatch):
    tracking(tmp_path, "1", records=[])
    monkeypatch.setattr(viewer, "access_key", lambda: "b" * 32)
    with listening(tmp_path) as server:
        port = server.server_port
        assert request(port, "/data-explorer")[0] == 403
        assert request(port, DATA + "explorer")[0] == 403
        status, headers, _ = request(port, "/position?key=" + "b" * 32)
        assert status == 303
        cookie = {"Cookie": headers["Set-Cookie"].split(";")[0]}
        assert request(port, "/data-explorer", cookie)[0] == 200
        status, _, body = request(port, DATA + "explorer", cookie)
        assert status == 200
        bundle = json.loads(body)
        assert bundle["n"] == 0 and bundle["ids"] == []


def post_json(port, path, data, headers=None):
    raw = json.dumps(data).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
    if headers:
        req_headers.update(headers)
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("POST", path, body=raw, headers=req_headers)
        response = connection.getresponse()
        assert response.version == 11
        body = response.read()
        assert len(body) == int(response.getheader("Content-Length"))
        return response.status, response.headers, json.loads(body)
    finally:
        connection.close()


def _make_synthetic_project_and_cache(tmp_path, mode="standard"):
    config = template()
    config.update(
        structure_channel="phase",
        conditions={"7": "Control"},
        frame_interval_s=60,
        expected_frame_step=2,
        fluorescence_channels=["FarRed"],
    )
    config["tracking"]["confirmation_frames"] = 0
    if mode == "founder_v2":
        config["tracking"]["events"] = mode
    write_json(tmp_path / "config.json", config)
    raw = tmp_path / "raw"
    shape = (12, 19)
    for frame, channel in [(7, "phase"), (8, "FarRed"), (9, "phase"), (11, "phase")]:
        path = raw / "Pos7" / channel / f"img_{frame:03}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.full(shape, frame, dtype="uint16"))
    project = initialize(raw, tmp_path / "config.json", tmp_path / "project")
    run_id = "synthetic"
    run_dir = project.run_path(run_id)
    (run_dir / "labels").mkdir(parents=True)
    planes = {}
    for frame in [7, 9, 11]:
        labels = np.zeros(shape, dtype=np.uint32)
        if frame != 11:
            labels[2:4, 2:6] = 20
        if frame == 9:
            labels[2:4, 6:8] = 30
        name = f"labels/0000_{frame:09}.npz"
        np.savez(run_dir / name, labels=labels)
        planes[f"7|{frame}"] = name
    nodes = [
        {
            "id": oid,
            "field": "7",
            "frame": frame,
            "label": label,
            "x": x,
            "y": 3,
            "labels_file": planes[f"7|{frame}"],
        }
        for oid, frame, label, x in [
            ("root", 7, 20, 4),
            ("daughter-a", 9, 20, 4),
            ("daughter-b", 9, 30, 7),
        ]
    ]
    run = {
        "run_id": run_id,
        "manifest_digest": project.config["manifest_digest"],
        "fields": ["7"],
        "config": project.config,
        "quality": [],
        "observations": nodes,
        "edges": [["root", "daughter-a"], ["root", "daughter-b"]],
        "founders": [
            {
                "id": "root",
                "field": "7",
                "observation_id": "root",
                "baseline_frame": 7,
                "delayed_start": False,
            }
        ],
    }
    write_json(run_dir / "run.json", run)
    write_json(project.root / "latest_run.json", {"run_id": run_id})
    cache_dir = tmp_path / "cache"
    build_project_viewer_cache(project.root, cache_dir, run_id=run_id, fields=["7"])
    return project, run_id, cache_dir


def test_stall_fixes_ram_preload_and_no_negative_caching(tmp_path):
    root = tmp_path / "cache"
    folder = tracking(root, "1", channels={"Phase": [0, 1]})
    stack = np.arange(2 * 8 * 8, dtype="uint16").reshape(2, 8, 8)
    np.save(folder / "Phase-2048.npy", stack)
    with (
        listening(root, no_auth=True, preload_ram=True) as ram_srv,
        listening(root, no_auth=True, preload_ram=False) as mmap_srv,
    ):
        assert ram_srv.request_queue_size >= 128
        assert viewer.Handler.timeout >= 10
        assert payload(ram_srv, "zoom?pos=1&f=1&x=0&y=0&n=4") == payload(
            mmap_srv, "zoom?pos=1&f=1&x=0&y=0&n=4"
        )
        # Missing overlay must not be negatively cached when the file appears later.
        assert read(ram_srv, "u?pos=1&f=1") == []
        poly = [[[1, 1], [3, 1], [2, 3]]]
        write_json(folder / "u-1.json", poly)
        assert read(ram_srv, "u?pos=1&f=1") == poly


def test_custom_positions_json_categories_flow_to_explorer(tmp_path):
    root = tmp_path / "cache"
    tracking(
        root,
        "1",
        times=[0.0, 3600.0],
        records=[{"founder_id": "f1", "x": 10, "y": 10, "decision": "divided", "last_single_frame": 0, "division_frame": 1}],
    )
    tracking(
        root,
        "2",
        times=[0.0, 3600.0],
        records=[{"founder_id": "f2", "x": 20, "y": 20, "decision": "not_grown", "last_valid_frame": 1}],
    )
    write_json(
        root / "positions.json",
        [
            {"pos": "1", "label": "Well A1", "antibiotic": "Amp", "dose_uM": "10", "replicate": "R1"},
            {"pos": "2", "label": "Well B1", "antibiotic": "None", "dose_uM": "0", "replicate": "R2"},
        ],
    )
    with listening(root, no_auth=True) as server:
        listed = read(server, "list")
        assert listed[0]["antibiotic"] == "Amp"
        assert listed[1]["replicate"] == "R2"
        bundle = read(server, "explorer")
        assert bundle["data"]["antibiotic"] == ["Amp", "None"]
        assert bundle["data"]["dose_uM"] == ["10", "0"]
        assert bundle["data"]["replicate"] == ["R1", "R2"]
        for col in ("antibiotic", "dose_uM", "replicate"):
            assert bundle["spec"]["columns"][col]["kind"] == "category"
            assert col in bundle["spec"]["filters"]


def test_project_backed_review_persistence_conflicts_explorer_and_analysis(tmp_path):
    import csv
    from microscopy.analysis import analyze

    project, run_id, cache_dir = _make_synthetic_project_and_cache(tmp_path)
    with listening(cache_dir, no_auth=True, project_dir=project.root, run_id=run_id) as server:
        meta = read(server, "meta?pos=7")
        assert meta["review_enabled"] is True
        assert meta["review_revision"] == 0
        assert "over_seg" in meta["failure_tag_choices"]
        assert "positive" in meta["pi_override_choices"]
        assert meta["records"][0]["decision"] == "divided"
        assert meta["records"][0]["reviewed"] is False

        # Save an adjudicated change with failure tags, doublet override, and PI override.
        status, _, resp = post_json(
            server.server_port,
            DATA + "review",
            {
                "action": "set_event",
                "pos": "7",
                "founder_id": "root",
                "expected_revision": 0,
                "decision": "no_division",
                "full_window_verified": True,
                "failure_tags": ["over_seg", "false_division"],
                "primary_tag": "over_seg",
                "doublet_override": True,
                "pi_override": "positive",
                "note": "spurious split on bright edge",
                "actor": "alice",
            },
        )
        assert status == 200, resp
        assert resp["revision"] == 1
        f_rec = resp["founder"]
        assert f_rec["reviewed"] is True
        assert f_rec["decision"] == "not_grown"
        assert f_rec["raw_decision"] == "divided"
        assert f_rec["is_doublet"] is True
        assert f_rec["pi_override"] == "positive"
        assert f_rec["pi_status"] == "probably_dead"
        assert f_rec["failure_tags"] == ["over_seg", "false_division"]
        assert f_rec["primary_tag"] == "over_seg"
        assert f_rec["review_actor"] == "alice"

        # Stale expected_revision must return 409 Conflict with latest state.
        c_status, _, c_body = post_json(
            server.server_port,
            DATA + "review",
            {
                "action": "set_event",
                "pos": "7",
                "founder_id": "root",
                "expected_revision": 0,
                "decision": "division",
                "lower_frame_idx": 0,
                "upper_frame_idx": 2,
            },
        )
        assert c_status == 409
        assert c_body["current_revision"] == 1
        assert c_body["founder"]["reviewed"] is True

        # Invalid failure tag must return 400.
        bad_status, _, _ = post_json(
            server.server_port,
            DATA + "review",
            {
                "action": "set_event",
                "pos": "7",
                "founder_id": "root",
                "expected_revision": 1,
                "decision": "no_division",
                "full_window_verified": True,
                "failure_tags": ["not_a_real_tag"],
            },
        )
        assert bad_status == 400

        # Explorer reflects Adjudicated vs Raw vs Reviewed-only + review_summary Pareto.
        adj = read(server, "explorer?mode=adjudicated")
        assert adj["n"] == 1
        assert adj["data"]["outcome"] == ["probably dead (PI)"]
        assert adj["data"]["founder_type"] == ["doublet"]
        assert adj["data"]["primary_tag"] == ["over_seg"]
        rs = adj["review_summary"]
        assert rs["review_enabled"] is True
        assert rs["n_total"] == 1 and rs["n_reviewed"] == 1 and rs["coverage_pct"] == 100.0
        assert rs["agreement_pct"] == 0.0
        assert rs["pareto"] == [{"tag": "over_seg", "count": 1, "share_pct": 100.0}]

        raw_b = read(server, "explorer?mode=raw")
        assert raw_b["n"] == 1
        assert raw_b["data"]["outcome"] == ["division"]
        assert raw_b["data"]["founder_type"] == ["singlet"]

        rev_b = read(server, "explorer?mode=reviewed_only")
        assert rev_b["n"] == 1
        assert rev_b["data"]["outcome"] == ["probably dead (PI)"]

    # Analyze with reviewed_only=True writes the reviewed founder to founders.csv.
    summary_rev = analyze(project, run_id=run_id, reviewed_only=True)
    with (project.root / "results" / summary_rev["result_id"] / "founders.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["id"] == "root"
    assert rows[0]["decision"] == "no_division"
    assert rows[0]["raw_decision"] == "division"
    assert rows[0]["primary_tag"] == "over_seg"

    # Restart server: reviews persist from SQLite, and clear_event reverts cleanly.
    with listening(cache_dir, no_auth=True, project_dir=project.root, run_id=run_id) as restarted:
        meta2 = read(restarted, "meta?pos=7")
        assert meta2["review_revision"] == 1
        assert meta2["records"][0]["reviewed"] is True
        assert meta2["records"][0]["primary_tag"] == "over_seg"

        clr_status, _, clr_resp = post_json(
            restarted.server_port,
            DATA + "review",
            {
                "action": "clear_event",
                "pos": "7",
                "founder_id": "root",
                "expected_revision": 1,
            },
        )
        assert clr_status == 200, clr_resp
        assert clr_resp["revision"] == 2
        assert clr_resp["founder"]["reviewed"] is False
        assert clr_resp["founder"]["decision"] == "divided"

        rev_empty = read(restarted, "explorer?mode=reviewed_only")
        assert rev_empty["n"] == 0
        assert rev_empty["review_summary"]["review_enabled"] is True
        assert rev_empty["review_summary"]["n_reviewed"] == 0

    # After clear_event, analyze(reviewed_only=True) writes 0 rows to founders.csv.
    summary_empty = analyze(project, run_id=run_id, reviewed_only=True)
    with (project.root / "results" / summary_empty["result_id"] / "founders.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        rows_after = list(csv.DictReader(fh))
    assert rows_after == []


def test_project_binding_rejects_mismatched_manifest_or_run(tmp_path):
    project, run_id, cache_dir = _make_synthetic_project_and_cache(tmp_path)
    with pytest.raises(FileNotFoundError):
        viewer.FastThreadingHTTPServer(
            [cache_dir], port=0, no_auth=True, project_dir=project.root, run_id="missing_run"
        )
    # Tamper with manifest_digest in cached tracking.json
    tracking_path = cache_dir / "7" / "tracking.json"
    data = json.loads(tracking_path.read_bytes())
    data["manifest_digest"] = "deadbeef"
    write_json(tracking_path, data)
    with pytest.raises(ValueError, match="manifest"):
        viewer.FastThreadingHTTPServer(
            [cache_dir], port=0, no_auth=True, project_dir=project.root, run_id=run_id
        )




@pytest.mark.parametrize("reverse", [False, True])
def test_metrics_are_position_scoped_and_preserve_reviewed_lag(tmp_path, reverse):
    import csv
    import io
    from microscopy.position_viewer import explorer

    positions = [{"pos": p} for p in ("1", "2")]
    rows = []
    tracking_data = {}
    for p in ("1", "2"):
        records = []
        for i, fid in enumerate(("F1", "T1")):
            records.append(dict(founder_id=fid, decision="divided", reviewed=True,
                                last_single_frame=1, division_frame=3, raw_division_frame=2,
                                raw_last_single_frame=1, raw_decision="divided"))
            rows.append(f"Pos{p},{fid},{100 * int(p) + i},99,99\n")
        tracking_data[p] = dict(times=[0, 3600, 7200, 10800], records=records)
    path = tmp_path / "metrics.csv"
    path.write_text("position,founder_id,area0,lag_h,division_lag_h\n" +
                    "".join(reversed(rows) if reverse else rows))
    assert explorer._load_metrics_csv(path)[0]["F1"] is None
    for mode, lag in (("adjudicated", 2), ("raw", 1.5)):
        options = dict(metrics_csv=path, review_mode=mode)
        data = explorer.build_explorer_bundle(positions, tracking_data, **options)["data"]
        exported = list(csv.DictReader(io.StringIO(explorer.export_founders_csv(positions, tracking_data, **options))))
        assert data["area0"] == [100, 101, 200, 201] == [float(r["area0"]) for r in exported]
        assert data["lag_h"] == [lag] * 4 == [float(r["division_lag_h"]) for r in exported]
        assert "lag_h" not in exported[0]
    path.write_text("position,founder_id,area0\n,F1,10\n3,T1,20\n")
    assert "area0" not in explorer.build_explorer_bundle(positions, tracking_data, metrics_csv=path)["data"]


@pytest.mark.parametrize("project_mode", [True, False])
def test_review_requires_membership_and_explicit_full_window(tmp_path, project_mode):
    project, run_id, cache = _make_synthetic_project_and_cache(tmp_path)
    run_file = project.run_path(run_id) / "run.json"
    run = json.loads(run_file.read_text())
    run["fields"].append("8")
    run["founders"].append(dict(run["founders"][0], field="8", id="other", delayed_start=True))
    write_json(run_file, run)
    tracking(cache, "8", times=[0, 120, 240], frames=[7, 9, 11],
             records=[dict(founder_id="other", decision="not_assessed", x=1, y=1, baseline_frame=1)])
    write_json(cache / "positions.json", [{"pos": "7"}, {"pos": "8"}])
    options = (dict(project_dir=project.root, run_id=run_id) if project_mode
               else dict(reviews_db=tmp_path / "reviews.sqlite"))
    with listening(cache, no_auth=True, **options) as server:
        def reject(message, **changes):
            payload = dict(pos="7", founder_id="root", expected_revision=0, decision="no_division")
            status, _, body = post_json(server.server_port, DATA + "review", {**payload, **changes})
            assert status == 400 and message in body["error"], body

        for action in ("set_event", "clear_event"):
            reject("Unknown founder", pos="8", action=action, decision="division",
                   lower_frame_idx=0, upper_frame_idx=1)
        reject("Confirm identity")
        for flag in (False, 1, "true"):
            reject("Confirm identity", full_window_verified=flag)
        reject("Delayed-start", pos="8", founder_id="other", full_window_verified=True)
        reject("Unsupported", decision="not_assessed")
        assert server.default_dataset._current_review_revision() == 0


def test_committed_review_does_not_depend_on_analytics(tmp_path, monkeypatch):
    tracking(tmp_path, "1", times=[0, 3600, 7200],
             records=[dict(founder_id="a", decision="divided", x=1, y=1, last_valid_frame=1)])
    metrics = tmp_path / "explorer_metrics.csv"
    metrics.write_text("founder_id,area0\na,5\n")
    db = tmp_path / "reviews.sqlite"
    with listening(tmp_path, no_auth=True, reviews_db=db) as server:
        metrics.unlink()
        ds = server.default_dataset
        monkeypatch.setattr(ds, "explorer_bundle", lambda *a: pytest.fail("unexpected summary"))
        payload = dict(pos="1", founder_id="a", expected_revision=0, decision="no_division",
                       full_window_verified=True)
        status, _, result = post_json(server.server_port, DATA + "review", payload)
        assert status == 200 and result["revision"] == 1
        assert result["founder"]["last_valid_frame"] == 2
        assert post_json(server.server_port, DATA + "review", payload)[0] == 409
        assert len(ds.review_store.history()) == 1
        with pytest.raises(ValueError, match="Confirm identity"):
            ds.review_store.save("1", "a", dict(type="set_event", decision="no_division"), 1)
    with listening(tmp_path, no_auth=True, reviews_db=db) as restarted:
        assert read(restarted, "meta?pos=1")["records"][0] == result["founder"]
        assert read(restarted, "explorer")["data"]["followed_h"] == [2]


def test_review_card_outbound_decisions_edits_and_revert():
    import shutil
    if not shutil.which("node"):
        pytest.skip("node not installed")
    source = (viewer.WEB / "position.js").read_text(encoding="utf-8").split("function histX")[0]
    dom = """
const assert = require('node:assert/strict');
class Element {
  constructor(tag){this.tag=tag; this.children=[];}
  append(...items){this.children.push(...items);}
  prepend(item){this.children.unshift(item);}
  replaceChildren(){this.children=[];}
  add(item){this.append(item);}
  all(){return [this,...this.children.flatMap(x=>x instanceof Element ? x.all() : [])];}
}
const root = new Element('card'), window = {location:{pathname:'/'}}, Option = class {};
const document = {createElement:t=>new Element(t), getElementById:id=>id==='card'?root:{checked:true}};
const find = predicate => root.all().find(predicate);
const save = () => find(x=>x.textContent==='Save').onclick();
"""
    checks = """
(async()=>{
  let sent;
  submitReviewPayload=async p=>{sent=p;};
  updateReviewHint=notifyExplorerReviewUpdated=()=>{};
  chosen=0; pos='1';
  const r={founder_id:'a',last_single_frame:2,division_frame:5,last_valid_frame:1,event_frame:4,
    reviewed:true,note:'keep',doublet_override:false,pi_override:'negative',failure_tags:['over_seg']};
  meta={review_enabled:true,records:[r],times:[0,1,2,3,4,5]};
  for(const [expected,aliases] of Object.entries({division:['divided','division'],
      lost:['lost','ghost_lysis','unresolved','loss'],exclude:['exclude','excluded','exclusion']})){
    for(const alias of aliases){
      r.decision=alias; await agree(); assert.equal(sent.decision,expected);
      for(const k of ['note','doublet_override','pi_override','failure_tags'])assert.deepEqual(sent[k],r[k]);
    }
  }
  for(const alias of ['not_assessed','unknown','pi_positive_death','not_grown','no_division','no division']){
    r.decision=alias; sent=null; await agree(); await save(); assert.equal(sent,null);
    const sel=find(x=>x.tag==='select');
    if(!['not_grown','no_division','no division'].includes(alias))assert.equal(sel.value,'');
    sel.value='no division'; sel.onchange(); await save(); assert.equal(sent,null);
    const verify=find(x=>x.type==='checkbox'); verify.checked=true; verify.onchange(); await save();
    assert.equal(sent.full_window_verified,true); assert.equal(sent.decision,'no_division');
  }
  r.decision='divided'; editing=true; card();
  find(x=>x.tag==='textarea').value='new'; await save();
  assert.deepEqual([sent.lower_frame_idx,sent.upper_frame_idx,sent.note],[2,5,'new']);
  await revertReview(); assert.equal(sent.action,'clear_event');
  const raw={founder_id:'a',decision:'division',reviewed:false};
  applyServerFounderUpdate(raw,4,pos,'a'); card();
  assert.deepEqual(record(0),raw); assert.equal(find(x=>x.tag==='textarea').value,'');
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
    subprocess.run(["node"], input=dom + source + checks, text=True, check=True)
