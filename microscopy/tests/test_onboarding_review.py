import csv
import json

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from microscopy import onboarding as ob


def images(root, channel, frames, size=16):
    folder = root / "Pos0" / channel
    folder.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        tifffile.imwrite(folder / f"img_{frame}.tif", np.ones((size, size), dtype=np.uint16))


def test_missing_and_ambiguous_masks(tmp_path):
    folder = tmp_path / "Pos0"
    folder.mkdir()
    for name in ["mask_0001", "other_0001"]:
        np.save(folder / name, np.zeros((2, 2)))
        with pytest.raises(ValueError, match="mask"):
            ob._load_mask_stack(tmp_path, "0", [1, 2])
    np.save(folder / "mask_0002", np.zeros((2, 2)))
    with pytest.raises(ValueError, match="mask"):
        ob._load_mask_stack(tmp_path, "0", [1, 2])


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("suffix", [".npy", ".npz"])
def test_mask_stack_requires_exact_length_without_indices(tmp_path, count, suffix):
    path = tmp_path / ("Pos0" + suffix)
    stack = np.zeros((count, 2, 2), dtype=np.int32)
    if suffix == ".npy":
        np.save(path, stack)
    else:
        np.savez(path, labels=stack)
    with pytest.raises(ValueError, match=f"exactly 2 masks.*got {count}"):
        ob._load_mask_stack(tmp_path, "0", [3, 5])


def test_indexed_mask_stack_preserves_acquisition_gaps(tmp_path):
    path = tmp_path / "Pos0.npz"
    stack = np.array([np.full((2, 2), f) for f in (5, 3, 4)])
    np.savez(path, labels=stack, frames=[5, 3, 4])
    masks = ob._load_mask_stack(tmp_path, "0", [3, 5])
    assert [m[0, 0] for m in masks] == [3, 5]
    for frames, error in [([5, 3], "one integer"), ([5, 3, 3], "Duplicate"), ([3, 4, 6], "Missing")]:
        np.savez(path, labels=stack, frames=frames)
        with pytest.raises(ValueError, match=error):
            ob._load_mask_stack(tmp_path, "0", [3, 5])


def test_acquisition_interval_preserves_gap(tmp_path):
    images(tmp_path, "Phase", [0, 2])
    assert ob.discover_raw_experiment(tmp_path, frame_interval_s=60)["field_data"]["0"]["times"] == [0, 120]
    shifted = ob.discover_raw_experiment(tmp_path, frame_interval_s=60, frame_origin=-1)
    assert shifted["field_data"]["0"]["times"] == [60, 180]


def test_multislice_requires_selection(tmp_path):
    images(tmp_path, "Phase", [0, 1])
    entries = {f"FrameKey-0-0-{z}": dict(Frame=0, Channel="Phase", FileName=f"Phase/img_{z}.tif",
               **{"ElapsedTime-ms": z, "Exposure-ms": 1}) for z in (0, 1)}
    (tmp_path / "Pos0" / "metadata.txt").write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="slice"):
        ob.discover_raw_experiment(tmp_path)
    paths = ob.discover_raw_experiment(tmp_path, z_slice=1)["field_data"]["0"]["paths"]
    assert paths["Phase"][0].name == "img_1.tif"


def test_undefined_colony_net(tmp_path):
    raw = tmp_path / "raw"
    for ch in ("Phase", "PI"):
        images(raw, ch, [0, 1])
    masks = tmp_path / "masks"
    masks.mkdir()
    np.save(masks / "Pos0.npy", np.stack([np.zeros((16, 16)), np.ones((16, 16))]))
    result = ob.run_onboarding(raw, tmp_path / "out", presets=["colony_fluorescence"], masks_dir=masks)
    with open(result["results"]["colony_fluorescence"]["colony_fluorescence_csv"]) as handle:
        rows = list(csv.DictReader(handle))
    assert [r["PI_status"] for r in rows] == ["empty_mask", "background_unavailable"]
    assert [int(r["colony_area_px"]) for r in rows] == [0, 256]
    assert all(r["PI_mean_net"] == r["PI_sum_net"] == "" for r in rows)


@pytest.mark.parametrize("preset", ["colony_fluorescence", "founder_v2"])
def test_structure_sparse_timeline(tmp_path, preset):
    raw = tmp_path / "raw"
    images(raw, "Phase", [1, 3])
    images(raw, "Epi-GFP", [1, 3], size=48)
    images(raw, "PI", [0, 2, 4], size=48)
    masks = tmp_path / "masks"
    masks.mkdir()
    labels = np.zeros((48, 48), dtype=np.int32)
    labels[20:24, 20:26] = 1
    for frame in (1, 3):
        tifffile.imwrite(raw / "Pos0" / "Phase" / f"img_{frame}.tif",
                         (1000 - labels * 500).astype(np.uint16))
    np.save(masks / "Pos0.npy", np.stack([labels, labels]))
    out = tmp_path / "out"
    result = ob.run_onboarding(raw, out, presets=[preset], frame_interval_s=60, masks_dir=masks)
    folder = out / "cache" / "0"
    track = json.loads((folder / "tracking.json").read_text())
    assert track["frames"] == list(range(5))
    assert track["times"] == [0, 60, 120, 180, 240]
    assert json.loads((folder / "channels.json").read_text())["Phase"] == [1, 3]
    if preset == "colony_fluorescence":
        with open(result["results"][preset]["colony_fluorescence_csv"]) as handle:
            assert [int(r["frame"]) for r in csv.DictReader(handle)] == [1, 3]
    else:
        record, = track["records"]
        assert track["pi_channel"] == "PI"
        assert record["pi_0"] is None
        assert record["baseline_frame"] == 1
        assert record["last_valid_frame"] == 3
        assert json.loads((folder / "a-2.json").read_text()) == {}


def test_mask_numbering_selects_one_complete_mapping(tmp_path):
    folder = tmp_path / "Pos0"
    folder.mkdir()
    for number in range(3):
        np.save(folder / f"mask_{number:04d}.npy", np.full((2, 2), number))
    with pytest.raises(ValueError, match="ambiguous"):
        ob._load_mask_stack(tmp_path, "0", [1, 2])
    for mode, expected in [("index", [0, 1]), ("acquisition", [1, 2])]:
        masks = ob._load_mask_stack(tmp_path, "0", [1, 2], mode)
        assert [mask[0, 0] for mask in masks] == expected

def test_mask_filename_numbers_are_not_interchangeable(tmp_path):
    folder = tmp_path / "Pos0"
    folder.mkdir()
    for frame in (0, 2):
        np.save(folder / f"img_{frame:09d}_Phase_000.npy", np.full((2, 2), frame))
    masks = ob._load_mask_stack(tmp_path, "0", [0, 2])
    assert [mask[0, 0] for mask in masks] == [0, 2]
    for path in folder.iterdir():
        path.rename(folder / f"Pos0_mask_{path.stem.split('_')[1]}.npy")
    with pytest.raises(ValueError, match="mask-frame-pattern"):
        ob._load_mask_stack(tmp_path, "0", [0, 2])
    masks = ob._load_mask_stack(tmp_path, "0", [0, 2], frame_pattern=r"Pos\d+_mask_(?P<frame>\d+)")
    assert [mask[0, 0] for mask in masks] == [0, 2]


def test_backdated_division_reaches_the_review_record(tmp_path):
    raw, masks, out = tmp_path / "raw", tmp_path / "masks", tmp_path / "out"
    images(raw, "Phase", range(6), size=96)
    masks.mkdir()
    stack = np.zeros((6, 96, 96), dtype=np.int32)
    for f, length in enumerate([40, 44, 50, 58, 64, 68]):
        stack[f, 42:54, 48 - length // 2:48 + length // 2] = 1
        if f >= 2:  # Separated at 1.25x growth, before the 1.4x that confirms it.
            stack[f, 42:54, 47:49] = 0
            stack[f, 42:54, 49:][stack[f, 42:54, 49:] == 1] = 2
        tifffile.imwrite(raw / "Pos0" / "Phase" / f"img_{f}.tif", (2000 - 1000 * (stack[f] > 0)).astype(np.uint16))
    np.save(masks / "Pos0.npy", stack)
    ob.run_onboarding(raw, out, presets=["founder_v2"], frame_interval_s=60, masks_dir=masks)
    record, = json.loads((out / "cache" / "0" / "tracking.json").read_text())["records"]
    assert (record["decision"], record["last_single_frame"], record["division_frame"]) == ("divided", 1, 2)
    assert record["flags"] == ["division_backdated"] and record["reviewed"] is False
    assert "reason" not in record  # That field is the reviewer's own exclusion reason.


def _disc(y, x, radius, size=512):
    yy, xx = np.ogrid[:size, :size]
    return (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2


def _phase(colonies, *, darkness=0.25, tilt=0.0, seed=0):
    size = colonies.shape[0]
    y, x = np.mgrid[:size, :size] / size - 0.5
    light = 10000 * (1 + tilt * (x + 0.5 * y - x * x))
    plane = ndimage.gaussian_filter(light * (1 - darkness * colonies), 1)
    return (plane + np.random.default_rng(seed).normal(0, 100, colonies.shape)).astype(np.uint16)


def _small_colonies():
    centres = np.random.default_rng(3).integers(20, 492, (25, 2))
    return np.any([_disc(y, x, 8) for y, x in centres], axis=0)


@pytest.mark.parametrize("colonies", [_disc(256, 256, r) for r in (6, 10, 15, 25, 30)] + [_small_colonies()],
                         ids=["r6", "r10", "r15", "r25", "r30", "many"])
@pytest.mark.parametrize("tilt", [0, 0.2])
def test_small_colony_masks_are_unchanged(colonies, tilt):
    plane = _phase(colonies, tilt=tilt)
    mask, status = ob._colony_mask(plane)
    assert status == "ok"
    np.testing.assert_array_equal(mask, ob._threshold_colony_mask(plane))


@pytest.mark.parametrize(("colonies", "options"), [
    (_disc(256, 256, 35), {}), (_disc(256, 256, 50), {}), (_disc(256, 256, 100), {}), (_disc(400, 400, 200, 800), {}),
    (_disc(256, 256, 100), {"tilt": 0.2}), (_disc(256, 256, 100), {"darkness": 0.08}), (_disc(256, 0, 100), {}),
    (_disc(150, 150, 100) | _disc(400, 400, 10) | _disc(150, 400, 20), {}),
], ids=["r35", "r50", "r100", "r200", "uneven", "faint", "cut_by_edge", "mixed_sizes"])
def test_large_colonies_are_measured_whole(colonies, options):
    plane = _phase(colonies, **options)
    mask, status = ob._colony_mask(plane)
    assert status == "hollow_corrected"
    assert (mask & colonies).sum() / (mask | colonies).sum() > 0.97
    assert ob._threshold_colony_mask(plane).sum() < 0.75 * colonies.sum()  # What was measured before.


def test_true_ring_keeps_its_hole_and_is_flagged():
    hole = _disc(256, 256, 90)
    ring = _disc(256, 256, 130) & ~hole
    mask, status = ob._colony_mask(_phase(ring))
    assert status == "ring_unresolved"
    assert (mask & ring).sum() > 0.97 * ring.sum() and (mask & hole).sum() < 0.03 * hole.sum()
    # Other colonies in the frame do not hide the ring.
    others = _disc(60, 60, 50) | _disc(450, 450, 50)
    assert ob._colony_mask(_phase(ring | others))[1] == "ring_unresolved"


@pytest.mark.parametrize(("spacing", "radius"), [(75, 34), (60, 24), (40, 16)])
def test_crowded_frame_is_flagged_and_left_unchanged(spacing, radius):
    centres = range(spacing // 2, 512, spacing)
    plane = _phase(np.any([_disc(y, x, radius) for y in centres for x in centres], axis=0))
    mask, status = ob._colony_mask(plane)
    assert status == "background_unreliable"
    np.testing.assert_array_equal(mask, ob._threshold_colony_mask(plane))


def test_frame_without_colony_free_area_is_flagged(monkeypatch):
    covered = np.ones((128, 128), dtype=bool)
    covered[:, :30] = False
    monkeypatch.setattr(ob, "_threshold_colony_mask", lambda plane: covered)
    mask, status = ob._colony_mask(np.full((128, 128), 1000, np.uint16))
    assert mask is covered and status == "background_unreliable"


@pytest.mark.parametrize("tilt", [0, 0.2])
def test_empty_frame_has_no_colony(tilt):
    mask, status = ob._colony_mask(_phase(np.zeros((512, 512), bool), tilt=tilt))
    assert not mask.any() and status == "ok"
    assert ob._colony_mask(np.full((64, 64), 500, np.uint16))[1] == "ok"


def test_colony_fluorescence_exports_mask_status(tmp_path):
    raw = tmp_path / "raw"
    ring = _disc(256, 256, 130) & ~_disc(256, 256, 90)
    frames = [_disc(256, 256, 10), _disc(256, 256, 100), ring]
    for channel in ("Phase", "PI"):
        images(raw, channel, range(3))
        for f, colonies in enumerate(frames):
            plane = _phase(colonies) if channel == "Phase" else (100 + 50 * colonies).astype(np.uint16)
            tifffile.imwrite(raw / "Pos0" / channel / f"img_{f}.tif", plane)
    messages = []
    result = ob.run_onboarding(raw, tmp_path / "out", presets=["colony_fluorescence"], frame_interval_s=60,
                               progress_cb=messages.append)["results"]["colony_fluorescence"]
    with open(result["colony_fluorescence_csv"]) as handle:
        rows = list(csv.DictReader(handle))
    assert [r["mask_status"] for r in rows] == ["ok", "hollow_corrected", "ring_unresolved"]
    assert float(rows[1]["PI_sum_net"]) == pytest.approx(50 * frames[1].sum(), rel=0.03)
    warning, = result["warnings"]
    assert warning.startswith("Pos 0: ring_unresolved in 1 of 3 frames")
    assert any(warning in message for message in messages)
