"""End-to-end synthetic tests for paired masks, streaming replay and publication."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from microscopy import onboarding
from microscopy.adapters.mask_source import FrameMasks, MaskPair
from microscopy.adapters.precomputed import PrecomputedSegmenter
from microscopy.engine.bridge import UnifiedEvents
from microscopy.engine.registration import Shift
from microscopy.events import first_observation_gap, summarize
from microscopy.importing import initialize, template
from microscopy.pipeline import _baseline_founders, _extract_nodes, run
from microscopy.position_viewer.__main__ import main as viewer
from microscopy.position_viewer.explorer import build_explorer_bundle
from microscopy.position_viewer.review_store import StandaloneReviewStore
from microscopy.storage import read_json, write_json


def rod(width=36):
    labels = np.zeros((128, 192), np.int32)
    labels[59:70, 96-width//2:96+width//2] = 1
    return labels


def phase(labels):
    return np.where(labels, 50, 120).astype(np.uint16)


def write_masks(root, frame, raw, filtered, layout="phoenix"):
    if layout == "paired":
        path = root / "Pos1" / f"{frame:09}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, labels_raw=raw, labels_filtered=filtered)
    else:
        for half, plane in (("labels_raw", raw), ("labels_filtered", filtered)):
            path = root / half / "Pos1" / f"img_{frame:09}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, labels=plane)


def project(root, movie, *, frames=None, layout="phoenix", sparse=False, **options):
    images = root / "images"
    masks = root / "masks"
    folder = images / "Pos1" / "Phase"
    folder.mkdir(parents=True)
    frames = range(len(movie)) if frames is None else frames
    for frame, (image, raw, filtered) in zip(frames, movie):
        tifffile.imwrite(folder / f"img_{frame}.tif", image)
        write_masks(masks, frame, raw, filtered, layout)
    if sparse:
        (folder.parent / "Green").mkdir()
        tifffile.imwrite(folder.parent / "Green" / "img_1.tif", phase(rod()))
    cfg = dict(template(), structure_channel="Phase", fluorescence_channels=["Green"] if sparse else [],
               frame_interval_s=30, tracking={"events": "unified"},
               segmentation={"adapter": "precomputed", "layout": layout, "labels_dir": str(masks),
                             "min_area_px": 4000})
    cfg.update(options)
    write_json(root / "config.json", cfg)
    return initialize(images, root / "config.json", root / "project")


def movie(*labels):
    return [(phase(m), m, m) for m in labels]


@pytest.mark.parametrize("layout", ["paired", "phoenix"])
def test_reversible_sparse_labels_and_immutable_import(tmp_path, layout):
    m = rod()
    raw = m * np.iinfo(np.int32).max
    write_masks(tmp_path, 17, raw, m*77, layout)
    seg = PrecomputedSegmenter()
    opts = dict(context={"field": "1", "frame": 17},
                parameters={"layout": layout, "labels_dir": tmp_path, "min_area_px": 5000})
    pair = seg.segment_pair(phase(m), **opts)
    assert len(seg.input_paths(**opts)) == (2 if layout == "phoenix" else 1)
    np.testing.assert_array_equal(pair.raw_ids[pair.labels_raw], raw)
    np.testing.assert_array_equal(pair.filtered_ids[pair.labels_filtered], m*77)
    np.testing.assert_array_equal(seg.segment(phase(m), **opts), m)
    np.testing.assert_array_equal(FrameMasks(tmp_path, "1", [17]).read(17, m.shape).labels_filtered, m)


@pytest.mark.parametrize("bad", [rod().astype(object), -rod(), rod().astype(np.uint64)*2**32,
                                  rod().astype(float), rod()[:-1]])
@pytest.mark.parametrize("half", ["raw", "filtered"])
def test_invalid_pairs_rejected_before_cast(tmp_path, bad, half):
    m = rod()
    write_masks(tmp_path, 9, bad if half == "raw" else m, bad if half == "filtered" else m)
    with pytest.raises(ValueError):
        FrameMasks(tmp_path, "1", [9]).read(9, m.shape)


def test_missing_half_before_publication_even_on_excluded_frame(tmp_path):
    p = project(tmp_path, movie(rod(), rod()), quality={"excluded_structure_frames": {"1": [1]}})
    (tmp_path / "masks/labels_raw/Pos1/img_000000001.npz").unlink()
    with pytest.raises(FileNotFoundError):
        run(p)
    assert not (p.root / "latest_run.json").exists()
    assert not list(p.root.glob("runs/*/labels/*.npz"))
    with pytest.raises(FileNotFoundError):
        onboarding.run_onboarding(p.raw, tmp_path / "out", presets=["unified"], masks_dir=tmp_path / "masks")
    assert not (tmp_path / "out/cache").exists()
    assert not (tmp_path / "out/reviews.sqlite").exists()


def test_missing_key_and_ambiguous_archives(tmp_path):
    folder = tmp_path / "Pos1"
    folder.mkdir()
    np.savez(folder / "000000002.npz", labels_filtered=rod())
    with pytest.raises(ValueError, match="Missing"):
        FrameMasks(tmp_path, "1", [2]).read(2, rod().shape)
    np.savez(folder / "img_000000002.npz", labels_raw=rod(), labels_filtered=rod())
    with pytest.raises(ValueError, match="Ambiguous"):
        FrameMasks(tmp_path, "1", [2])


@pytest.mark.parametrize("layout", ["paired", "phoenix"])
def test_resume_requires_both_planes_and_tracks_raw_bytes(tmp_path, layout):
    m = rod()
    p = project(tmp_path, [(phase(m), m*77, m*33)]*2, layout=layout)
    first = run(p)
    rid = first["run_id"]
    second = run(p, resume_from=rid)
    assert second["founder_events"] == first["founder_events"]
    saved = p.run_path(second["run_id"]) / "labels/0000_000000000.npz"
    with np.load(saved, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["raw_ids"][archive["labels_raw"]], m*77)
        np.testing.assert_array_equal(archive["filtered_ids"][archive["labels"]], m*33)
    np.savez(saved, labels=m)
    with pytest.raises(ValueError, match="Incomplete saved"):
        run(p, resume_from=second["run_id"])
    write_masks(tmp_path / "masks", 1, m*78, m*33, layout)
    with pytest.raises(ValueError, match="inputs changed"):
        run(p, resume_from=rid)
    assert run(p)["mask_digest"] != first["mask_digest"]


def test_recovery_overlay_and_explorer_parity_on_sparse_timeline(tmp_path):
    root = tmp_path / "Δ movie"
    m = rod()
    z = np.zeros_like(m)
    orphan = np.roll(m, 35, axis=0)
    fragment = m.copy()
    fragment[:, 86:] = 0
    data = [(phase(m), m, m), (phase(m), m*71, orphan*71), (phase(m), z, z),
            (phase(m), fragment, fragment), (phase(m), m, m)]
    p = project(root, data, frames=[0, 2, 4, 6, 8], sparse=True, expected_frame_step=2, frame_workers=2)
    result = run(p)
    assert result["graph_scope"] == "unified" and not result["edges"]
    event = result["founder_events"]["f0-t0-o1"]
    assert event["decision"] == "no_division" and event["upper_frame"] == event["lower_frame"] == 8
    nodes = {n["id"]: n for n in result["observations"]}
    assert set(nodes) == set(event["observation_ids"])
    assert nodes["f0-t2-o2"]["source"] == "raw" and nodes["f0-t2-o2"]["original_label"] == 71
    assert nodes["f0-t4-o1"]["source"] == "phase"
    assert nodes["f0-t6-o1"]["source"] == "filtered" and nodes["f0-t6-o2"]["source"] == "phase"
    run_dir = p.run_path(result["run_id"])
    with np.load(run_dir / "labels/0000_000000002.npz") as archive:
        np.testing.assert_array_equal(archive["labels"], orphan)
    with np.load(run_dir / result["label_planes"]["1|2"]) as archive:
        np.testing.assert_array_equal(archive["labels"], orphan + 2*m)
    assert result["quality"][1]["optical"]["shift"]["accepted"]
    viewer(["build", str(p.root), str(root / "cache")])
    onboarding.main(["run", "--raw-dir", str(p.raw), "--out-dir", str(root / "out"),
                     "--preset", "unified", "--masks-dir", str(root / "masks"),
                     "--frame-interval-s", "30", "--expected-frame-step", "2", "--no-omnipose"])
    a, b = root / "cache", root / "out/cache"
    StandaloneReviewStore.for_cache(root / "out/reviews.sqlite", [b])
    records = []
    for cache in (a, b):
        tracking = read_json(cache / "1/tracking.json")
        assert tracking["frames"] == [0, 1, 2, 4, 6, 8]
        assert len(tracking["manifest_digest"]) == 64
        for key in ("engine_digest", "mask_digest"):
            assert tracking[key] == result[key]
        records.append(tracking["records"])
        bundle = build_explorer_bundle(read_json(cache / "positions.json"), {"1": tracking})
        assert bundle["n"] == 1 and bundle["data"]["_founder_id"] == ["f0-t0-o1"]
    assert records[0] == records[1]
    assert records[0][0]["last_valid_frame"] == 5 and records[0][0]["decision"] == "not_grown"
    assert read_json(b / "1/u-2.json") and read_json(b / "1/a-2.json")
    assert len(tracking["focus_scores"]) == 6
    for name in ["anchors.json", "channels.json", "colony.npy", "positions.json",
                 *(f"{kind}-{i}.json" for kind in ("a", "u") for i in range(6))]:
        path = Path(name) if name == "positions.json" else Path("1") / name
        assert (a / path).read_bytes() == (b / path).read_bytes()
    assert (root / "out/unified_metrics.csv").is_file()


@pytest.mark.parametrize("frames,excluded,interval", [
    ([0, 1, 2], [2], (1, 2)), ([0, 2, 3], [], (0, 2)), ([0, 1, 2], [0], (0, 0))])
def test_skipped_tail_missing_frame_or_delayed_baseline(tmp_path, frames, excluded, interval):
    p = project(tmp_path, movie(*[rod()]*3), frames=frames,
                quality={"excluded_structure_frames": {"1": excluded}}, founders={"allow_delayed_start": True})
    result = run(p)
    event, = result["founder_events"].values()
    assert event["decision"] == "lost" and event["contains_gap"]
    assert (event["lower_frame"], event["upper_frame"]) == interval
    assert first_observation_gap(frames, {n["frame"] for n in result["observations"]}) == interval
    row, = summarize(p, dict(result, quality_overrides=[], event_overrides={}))
    assert row["decision"] == "lost"


def test_translation_and_baseline_only(tmp_path):
    p = project(tmp_path, movie(rod(), np.roll(rod(), -17, axis=0)))
    result = run(p)
    assert result["quality"][1]["optical"]["shift"]["dy"] == pytest.approx(17, abs=.5)
    assert result["founder_events"]["f0-t0-o1"]["decision"] == "no_division"
    assert run(p, baseline_only=True)["founder_events"]["f0-t0-o1"]["decision"] == "not_assessed"


def test_terminal_split_and_confirmation(tmp_path):
    m = rod(56)
    m[:, 93:100] = 0
    m[:, 100:] *= 2
    for confirm in (False, True):
        labels = [rod(32), rod(44), rod(56), m] + ([m] if confirm else [])
        result = run(project(tmp_path / str(confirm), movie(*labels)))
        event, = result["founder_events"].values()
        assert event["decision"] == ("division" if confirm else "lost")
        assert (event["lower_frame"], event["upper_frame"]) == (2, 3)
        assert event["confirmation_frame"] == (4 if confirm else None)


def test_rejected_shift_censors_and_graph_links_use_source_ids():
    m = rod()
    for accepted in (False, True):
        bridge = UnifiedEvents("1", 0, [3, 4], links={(3, 73): [(4, 98)]})
        nodes = _extract_nodes(m, 0, "1", 3, None, "a.npz")
        founders = _baseline_founders({}, "1", 3, 3, m, nodes)
        bridge.start(3, MaskPair.from_planes(m*73, m.shape), phase(m), nodes, founders)
        bridge.update(4, MaskPair.from_planes(m*98, m.shape), phase(m),
                      _extract_nodes(m, 0, "1", 4, None, "b.npz"), shift=Shift(accepted=accepted))
        event, = bridge.finish(4).values()
        assert event["decision"] == ("no_division" if accepted else "lost")
        assert len(event["observation_ids"]) == 1 + int(accepted)


def test_external_graph_cannot_assign_the_same_mask_twice(tmp_path):
    m = rod()
    previous = m*73 + np.roll(m, 28, axis=0)*942
    links = [[0, 73, 1, 98], [0, 942, 1, 98]]
    p = project(tmp_path, [(phase(previous), previous, previous), (phase(previous), m*98, m*98)],
                tracking={"events": "unified", "unified": {"links": links}})
    with pytest.raises(ValueError, match="duplicate owner"):
        run(p)


def test_live_rescale_uses_full_frames_and_no_threshold_fallback(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from microscopy import fast_omnipose

    calls = []

    class FakeRunner:
        def __init__(self, pretrained_model):
            self._model = self
            self.active = False

        @contextmanager
        def gpu_session(self, job):
            self.active = True
            yield
            self.active = False

        def load_model(self):
            assert self.active

        def eval(self, image, **kwargs):
            assert self.active and image.shape == rod().shape
            calls.append(kwargs["rescale"])
            return (rod(),)

    p = project(tmp_path, movie(rod(), rod()))
    monkeypatch.setattr(fast_omnipose, "FastOmniposeRunner", FakeRunner)
    onboarding.main(["run", "--raw-dir", str(p.raw), "--out-dir", str(tmp_path / "out"),
                     "--preset", "unified", "--rescale", "0.75"])
    assert calls == [.75, .75]
    with pytest.raises(ValueError, match="requires"):
        onboarding.run_onboarding(p.raw, tmp_path / "bad", presets=["unified"], use_omnipose=False,
                                  allow_threshold_fallback=True)
    assert not (tmp_path / "bad/cache").exists()


def test_standalone_gap_cannot_publish_a_negative(tmp_path):
    p = project(tmp_path, movie(rod(), rod()), frames=[2, 4])
    onboarding.run_onboarding(p.raw, tmp_path / "out", presets=["unified"], masks_dir=tmp_path / "masks")
    rec, = read_json(tmp_path / "out/cache/1/tracking.json")["records"]
    assert rec["decision"] == "unresolved"
    assert (rec["last_valid_frame"], rec["event_frame"]) == (0, 1)


def test_compare_runs_checks_derived_masks_and_missing_planes(tmp_path):
    import json
    import shutil
    import subprocess
    import sys

    m = rod()
    z = np.zeros_like(m)
    orphan = np.roll(m, 35, axis=0)
    data = [(phase(m), m, m), (phase(m), m * 71, orphan * 71), (phase(m), z, z)]
    p = project(tmp_path / "src", data, frames=[0, 2, 4], expected_frame_step=2)
    result = run(p)
    run_dir = p.run_path(result["run_id"])
    derived_rel = result["label_planes"]["1|2"]
    assert derived_rel.startswith("derived/")

    ref = tmp_path / "ref_run"
    cand_same = tmp_path / "cand_same"
    cand_derived_diff = tmp_path / "cand_derived_diff"
    ref_missing = tmp_path / "ref_missing"
    cand_missing = tmp_path / "cand_missing"
    for dest in (ref, cand_same, cand_derived_diff, ref_missing, cand_missing):
        shutil.copytree(run_dir, dest)

    script = Path(__file__).resolve().parents[1] / "tools" / "compare_runs.py"

    # 1. Identical copies -> exit 0, valid JSON on stdout, includes derived count & scope
    r_same = subprocess.run([sys.executable, str(script), str(ref), str(cand_same), "--json"],
                            capture_output=True, text=True)
    assert r_same.returncode == 0
    s_same = json.loads(r_same.stdout)
    assert s_same["equivalent"] is True and s_same["incomplete"] is False
    assert s_same["derived_label_planes"] >= 1
    assert "filament_tracks.csv" in s_same["excluded_from_verdict"]

    # 2. Mutate one pixel in the derived mask only -> exit 1 (must NOT certify equivalent)
    derived_path = cand_derived_diff / derived_rel
    with np.load(derived_path, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    arrays["labels"][0, 0] ^= 1
    np.savez(derived_path, **arrays)
    r_diff = subprocess.run([sys.executable, str(script), str(ref), str(cand_derived_diff), "--json"],
                            capture_output=True, text=True)
    assert r_diff.returncode == 1
    s_diff = json.loads(r_diff.stdout)
    assert s_diff["equivalent"] is False and s_diff["incomplete"] is False
    assert s_diff["differences"] >= 1
    assert derived_rel in r_diff.stderr

    # 3. Delete the referenced derived plane from BOTH copies -> exit 2 (incomplete evidence)
    (ref_missing / derived_rel).unlink()
    (cand_missing / derived_rel).unlink()
    r_miss = subprocess.run([sys.executable, str(script), str(ref_missing), str(cand_missing), "--json"],
                            capture_output=True, text=True)
    assert r_miss.returncode == 2
    s_miss = json.loads(r_miss.stdout)
    assert s_miss["equivalent"] is False and s_miss["incomplete"] is True
    assert derived_rel in s_miss["missing_files"]["reference"]
    assert derived_rel in s_miss["missing_files"]["candidate"]
    assert derived_rel in r_miss.stderr
