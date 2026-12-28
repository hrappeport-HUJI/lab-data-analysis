"""One synthetic acquisition shared by project, viewer, length and filament paths."""

import csv
from io import StringIO
from itertools import combinations
from math import log
from statistics import median

import numpy as np
import pandas as pd
import pytest
import tifffile

from microscopy import cell_length, filaments, founder_plots
from microscopy.analysis import analyze
from microscopy.fast_omnipose import TilePlacement, save_npz_zlib1, unpack_mosaic_labels
from microscopy.images import read_frame
from microscopy.importing import initialize, template
from microscopy.pipeline import run
from microscopy.position_viewer.cache import build_project_viewer_cache
from microscopy.position_viewer.explorer import build_explorer_bundle, export_founders_csv
from microscopy.storage import Project, digest, read_json, write_json


START = {"1": 5000, "2": 5300}
SPLIT = {"1": 4, "2": 5}
NET_PI = {"1": (50, 5900), "2": (80, 6900)}


def _labels(pos, frame):
    labels = np.zeros((144, 320), dtype=np.uint16)
    # F1 grows symmetrically, then splits. F2 grows without dividing, six blank
    # rows below F1, inside its 3-10 px background annulus.
    half = 12 + 4 * frame
    labels[48:62, 160 - half:160 + half] = 1
    if frame >= SPLIT[pos]:
        labels[48:62, 159:161] = 0
        labels[48:62, 161:160 + half] = 3
    half = 35 + 10 * frame
    labels[68:82, 160 - half:160 + half] = 2
    return labels


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    root = tmp_path_factory.mktemp("two_positions")
    raw, masks = root / "raw", root / "masks"
    with (root / "times.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["field", "frame", "channel", "time_s"])
        for pos, start in START.items():
            folder = raw / f"Pos{pos}"
            (folder / "Phase").mkdir(parents=True)
            (folder / "PI").mkdir()
            for frame in range(9):
                if (pos, frame) == ("1", 6):
                    continue
                stamp = "" if (pos, frame) == ("2", 7) else start + 900 * frame
                labels = _labels(pos, frame)
                save_npz_zlib1(masks / f"Pos{pos}" / f"{frame:09d}.npz", labels)
                phase = np.where(labels, 1000, 2000).astype(np.uint16)
                tifffile.imwrite(folder / "Phase" / f"img_{frame}.tif", phase)
                writer.writerow([pos, frame, "Phase", stamp])
                if frame == 1:
                    pi = np.array([100, 100 + NET_PI[pos][0], 100 + NET_PI[pos][1]], np.uint16)[labels]
                    tifffile.imwrite(folder / "PI" / "img_1.tif", pi)
                    writer.writerow([pos, frame, "PI", stamp])

    cfg = dict(
        template(), structure_channel="Phase", fluorescence_channels=["PI"], metadata_csv="times.csv",
        conditions={"1": "A", "2": "B"}, measurements=[{"name": "baseline_PI", "channel": "PI"}],
        segmentation={"adapter": "precomputed", "labels_dir": str(masks)},
        tracking={"events": "founder_v2"}, founders={"allow_delayed_start": True},
        quality={"excluded_structure_frames": {"1": [0], "2": [0]}},
    )
    write_json(root / "config.json", cfg)
    project = initialize(raw, root / "config.json", root / "project")
    run_id = run(project)["run_id"]
    cache = build_project_viewer_cache(project.root, root / "cache", run_id)
    return project, run_id, cache


def test_project_division_intervals_and_fluorescence(movie):
    project, run_id, _ = movie
    result = analyze(project, run_id)
    folder = project.root / "results" / result["result_id"]
    data = founder_plots.load(folder)
    metrics = pd.read_csv(folder / "founder_metrics.csv")
    for pos, split in SPLIT.items():
        cells = data.founders[data.founders.field.astype(str) == pos].sort_values("initial_y")
        assert list(cells.decision) == ["division", "lost"]  # Delayed start precludes full follow-up.
        f1 = cells.iloc[0]
        assert (f1.baseline_frame, f1.lower_frame, f1.upper_frame) == (1, split - 1, split)
        midpoint = START[pos] + (split - 0.5) * 900
        assert f1.division_midpoint_s == midpoint
        # Frozen analysis and founder plots use the acquisition clock.
        assert f1.lag_h == pytest.approx(midpoint / 3600)
        lag, = metrics.loc[(metrics.founder_id == f1.id) & (metrics.metric == "first_observed_division_h"), "value"]
        assert lag == pytest.approx(midpoint / 3600)
        assert tuple(cells.initial_PI) == NET_PI[pos]
        row = data.measurements.set_index("founder_id").loc[f1.id]
        assert (row.frame, row.time_s, row.units) == (1, START[pos] + 900, "ADU/pixel")
        # The ring around a 32 x 14 rectangle has 812 pixels. F2 covers
        # 38 + 36 + 34 + 32 of them, enough to detect leakage even with a robust median.
        assert row.background_pixels == 812 - 140
        assert (row.raw_mean, row.background_median, row.net_mean) == (100 + NET_PI[pos][0], 100, NET_PI[pos][0])
        assert row.net_integrated == 32 * 14 * NET_PI[pos][0]


def test_viewer_relative_clocks_lengths_and_position_local_ids(movie, tmp_path):
    _, _, cache = movie
    positions = read_json(cache / "positions.json")
    tracking = {pos: read_json(cache / pos / "tracking.json") for pos in START}
    for pos, track in tracking.items():
        frames = [f for f in range(9) if (pos, f) != ("1", 6)]
        assert track["frames"] == frames
        assert track["times"] == [None if (pos, f) == ("2", 7) else START[pos] + 900 * f for f in frames]
        lengths = cell_length.position_lengths(cache / pos)
        f2 = [r for r in lengths if r["record"] == 1]
        timed = [f for f in frames[1:] if (pos, f) != ("2", 7)]
        assert [r["time_h"] for r in f2] == [f / 4 for f in timed]
        assert [r["area_px"] for r in f2] == [14 * (70 + 20 * f) for f in timed]
        assert [r["centerline_px"] for r in f2] == pytest.approx([70 + 20 * f for f in timed], abs=1)
        # Standalone caches reuse F1/F2 at each position. Keep the project cache immutable.
        for i, record in enumerate(track["records"], 1):
            record["founder_id"] = f"F{i}"

    metrics = tmp_path / "metrics.csv"
    metrics.write_text("pos,founder_id,signal\n2,F2,6900\n1,F1,50\n2,F1,80\n1,F2,5900\n")
    bundle = build_explorer_bundle(positions, tracking, metrics_csv=metrics)
    values = bundle["data"]
    assert bundle["n"] == 4
    assert list(zip(values["_pos"], values["_founder_id"])) == [("1", "F1"), ("1", "F2"), ("2", "F1"), ("2", "F2")]
    assert values["signal"] == [50, 5900, 80, 6900]
    assert values["lag_h"] == [0.875, None, 1.125, None]
    rows = list(csv.DictReader(StringIO(export_founders_csv(positions, tracking, metrics_csv=metrics))))
    assert [float(r["signal"]) for r in rows] == [50, 5900, 80, 6900]
    assert [float(r["division_time_min"]) for r in rows if r["founder_id"] == "F1"] == [52.5, 67.5]


@pytest.mark.parametrize("pos", ["1", "2"])
def test_filament_hours_and_elongation_rate(movie, pos):
    project, _, _ = movie
    times = [project.frames.get((pos, f, "Phase"), {}).get("time_s") for f in range(9)]

    def labels(frame):
        path = project.root.parent / "masks" / f"Pos{pos}" / f"{frame:09d}.npz"
        if path.exists():
            with np.load(path) as stored:
                return stored["labels"]

    result = filaments.track_position(
        9, lambda f: read_frame(project, pos, f, "Phase"), labels, times, field=pos,
        cfg=filaments.FilamentConfig(filament_length_px=145, filament_factor=1),
    )
    track, = result["tracks"]
    assert track["confirmed"]
    assert (track["first_long_frame"], track["start_h"], track["max_h"]) == (4, 1, 2)
    assert track["filament_duration_h"] == 1
    assert track["untimed_long_frames"] == (1 if pos == "2" else 0)
    frames = [f for f in range(9) if (pos, f) != ("1", 6)]
    for rows in [result["track_frames"], result["frame_quality"]]:
        assert [r["frame"] for r in rows] == frames
        assert [r["time_h"] for r in rows] == [None if (pos, f) == ("2", 7) else f / 4 for f in frames]
    # A 14 px wide rectangular mask gains 14 * (1 - pi/4) = 3.00 px for rounded caps.
    assert [r["length_px"] for r in result["track_frames"]] == [73 + 20 * f for f in frames]
    timed = [f for f in frames if (pos, f) != ("2", 7)]
    slopes = [log((73 + 20 * b) / (73 + 20 * a)) / ((b - a) / 4) for a, b in combinations(timed, 2)]
    assert track["elongation_rate_per_h"] == round(median(slopes), 4)


@pytest.mark.parametrize("change", ["quality", "manifest"])
def test_resume_rejects_changed_inputs(movie, change):
    original, run_id, _ = movie
    project = Project(original.root)
    if change == "quality":
        project.config["quality"]["min_focus_score"] = 1
    else:
        project.manifest[0]["time_s"] += 1
        project.config["manifest_digest"] = digest(project.manifest)
    with pytest.raises(ValueError, match="different segmentation settings"):
        run(project, resume_from=run_id)


def test_overlap_prefers_the_whole_cell_farthest_from_the_tile_edge():
    cell = _labels("1", 1) == 1
    centered = TilePlacement("center", 15, 95, 120, 200, 0, 0, 55, 160)
    marginal = TilePlacement("edge", 15, 95, 140, 220, 0, 80, 55, 180)
    canvas = np.zeros((80, 160), np.int32)
    canvas[:, :80] = cell[15:95, 120:200]
    canvas[:, 80:] = cell[15:95, 140:220] * 2
    canvas[:, 80:90] = 0  # The marginal tile misses the left end of the same rod.
    for tiles in ([centered, marginal], [marginal, centered]):
        labels = unpack_mosaic_labels(canvas, tiles, cell.shape)
        np.testing.assert_array_equal(labels > 0, cell)
        assert len(np.unique(labels[cell])) == 1


def test_three_condition_exact_holm_family(tmp_path):
    # Independent replicate medians for three conditions, separate from the two fields.
    groups = {
        "A": ([1, 2, 3, 4], [1, 2, 3, 4]),
        "B": ([5, 6, 7, 8], [3.5, 6, 7, 8]),
        "C": ([4.5, 5.5, 6.5, 7.5], [6.5, 9, 10, 11]),
    }
    founders = pd.DataFrame([
        dict(id=f"{c}{i}", condition=c, biological_replicate=f"{c}{i}", decision="division",
             initial_PI=pi, lag_h=lag)
        for c, (signals, lags) in groups.items() for i, (pi, lag) in enumerate(zip(signals, lags))
    ])
    data = founder_plots.Data(founders, pd.DataFrame(), 12, tmp_path)
    table = founder_plots.strain_differences(
        data, "initial_PI_vs_lag", comparisons=list(combinations(groups, 2)), panels=[list(groups)]
    )
    tests = table[table.kind == "unit-level test"].set_index(["variable", "condition"])
    # 70 allocations per pair. The six ordered two-sided tail counts are
    # 2, 2, 2, 4, 8, 48. Holm's running maximum gives 12, 12, 12, 12, 16, 48.
    assert len(tests) == 6
    for metric, raw, adjusted in [
        ("initial_PI", [2, 2, 48], [12, 12, 48]),
        ("lag_h", [4, 2, 8], [12, 12, 16]),
    ]:
        for pair, p, holm in zip(["A vs B", "A vs C", "B vs C"], raw, adjusted):
            row = tests.loc[metric, pair]
            assert row.p == pytest.approx(p / 70)
            assert row.p_holm == pytest.approx(holm / 70)
