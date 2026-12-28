import json
import numpy as np
import pytest

from microscopy import filaments as fil


def _make_phase_frame(
    shape=(256, 256),
    *,
    shading=True,
    noise_sd=25.0,
    seed=0,
):
    """Synthetic phase-contrast agar image with smooth quadratic illumination shading."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    yn = (yy / h) * 2.0 - 1.0
    xn = (xx / w) * 2.0 - 1.0
    bg = 10000.0
    if shading:
        bg = bg + 1200.0 * xn - 900.0 * yn + 600.0 * xn * xn - 500.0 * yn * yn + 300.0 * xn * yn
    img = bg + rng.normal(0.0, noise_sd, size=shape)
    return img.astype(np.float32), np.zeros(shape, dtype=np.int32)


def _draw_rod(img, labels, label_id, y_center, x0, x1, half_width=7, depth=1200.0, septa_x=(), phase_reversed=False):
    """Stamp a horizontal rod cell (continuous or septated chain) into synthetic phase + labels."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = np.clip(xx, x0 + half_width, x1 - half_width)
    dist = np.hypot(xx - cx, yy - y_center)
    mask = dist <= half_width
    halo = (dist > half_width) & (dist <= half_width + 4)
    labels[mask] = label_id
    if phase_reversed:
        img[mask] += depth * 0.9
    else:
        img[mask] -= depth
        img[halo] += depth * 0.35
        for sx in septa_x:
            sep = mask & (np.abs(xx - sx) <= 2.5)
            img[sep] += depth * 1.15
    return mask


def test_quadratic_background_removes_shading_and_flags_3d_buckling():
    # Clean in-focus 2D monolayer under strong uneven illumination
    img, lab = _make_phase_frame(shading=True, seed=1)
    _draw_rod(img, lab, 1, 90, 40, 120, depth=1200.0)
    _draw_rod(img, lab, 2, 160, 80, 180, depth=1200.0)
    fq_good, _ = fil.assess_frame(img, lab, frame=0)
    assert fq_good.usable is True
    assert fq_good.fg_bright_frac < 0.05
    assert fq_good.cell_snr > 10.0

    # Phase-reversed 3D buckled / defocused frame fails automatically even at low coverage
    img_bad, lab_bad = _make_phase_frame(shading=True, seed=2)
    _draw_rod(img_bad, lab_bad, 1, 90, 40, 120, depth=1200.0, phase_reversed=True)
    _draw_rod(img_bad, lab_bad, 2, 160, 80, 180, depth=1200.0, phase_reversed=True)
    fq_bad, _ = fil.assess_frame(img_bad, lab_bad, frame=1)
    assert fq_bad.usable is False
    assert "phase_reversal" in fq_bad.reason
    assert fq_bad.cell_snr < 0.0


def test_should_stop_segmentation_ignores_early_defocus_and_stops_on_3d_soup():
    cfg = fil.FilamentConfig(stop_consecutive_unusable=3, min_cells_before_stop=20)
    # Early defocus on sparse field (n_cells < 20) does NOT abort
    early_defocus = [
        fil.FrameQuality(i, 5, 0.01, 0.8, -2.0, 20.0, 500.0, False, "phase_reversal")
        for i in range(3)
    ]
    assert fil.should_stop_segmentation(early_defocus, cfg) is False

    # After colony has grown (>=20 cells), 3 consecutive unusable frames stop segmentation
    grown = [
        fil.FrameQuality(0, 35, 0.12, 0.05, 12.0, 20.0, 800.0, True),
        fil.FrameQuality(1, 50, 0.25, 0.60, 0.5, 20.0, 800.0, False, "phase_reversal"),
        fil.FrameQuality(2, 65, 0.30, 0.65, 0.2, 20.0, 800.0, False, "phase_reversal"),
        fil.FrameQuality(3, 80, 0.35, 0.70, -0.4, 20.0, 800.0, False, "phase_reversal"),
    ]
    assert fil.should_stop_segmentation(grown[:3], cfg) is False
    assert fil.should_stop_segmentation(grown, cfg) is True


def test_septum_detector_separates_continuous_filament_from_fused_cell_chain():
    img, lab = _make_phase_frame(shape=(256, 360), shading=True, seed=3)
    # Cell 1: continuous 220 px filament
    _draw_rod(img, lab, 1, 80, 40, 260, depth=1200.0)
    # Cell 2: identical 220 px mask geometry, but 3 cells fused end-to-end across two bright septa
    _draw_rod(img, lab, 2, 180, 40, 260, depth=1200.0, septa_x=(113, 187))

    fq, diff = fil.assess_frame(img, lab, frame=0)
    assert fq.usable is True
    opt_fil = fil.measure_cell_optics(diff, fq.bg_mad, fq.cell_depth, lab, 1)
    opt_chain = fil.measure_cell_optics(diff, fq.bg_mad, fq.cell_depth, lab, 2)
    assert opt_fil is not None and opt_chain is not None
    assert opt_fil["septum_prom"] < 0.20
    assert opt_fil["septum_peak"] < -0.60
    assert opt_chain["septum_prom"] > 0.55
    assert opt_chain["septum_peak"] > -0.25


def test_track_position_keeps_true_filament_and_rejects_fused_chain(tmp_path):
    # 7-frame synthetic movie:
    # - Track A (y=75): grows continuously from 60 px to 220 px, then divides on frame 6
    # - Track B (y=175): 2 separate cells on f0-f1 that fuse into a 210 px septated chain on f2-f5
    frames_img = []
    frames_lab = []
    lengths_a = [60, 95, 130, 175, 205, 225]
    for f in range(6):
        img, lab = _make_phase_frame(shape=(260, 340), shading=True, seed=10 + f)
        _draw_rod(img, lab, 1, 75, 40, 40 + lengths_a[f], depth=1200.0)
        if f < 2:
            _draw_rod(img, lab, 2, 175, 40, 135, depth=1200.0)
            _draw_rod(img, lab, 3, 175, 145, 240, depth=1200.0)
        else:
            _draw_rod(img, lab, 2, 175, 40, 240, depth=1200.0, septa_x=(140,))
        # Normal microcolony cells (~55 px) setting population median length
        _draw_rod(img, lab, 4, 225, 40, 95, depth=1200.0)
        _draw_rod(img, lab, 5, 225, 130, 185, depth=1200.0)
        _draw_rod(img, lab, 6, 225, 220, 275, depth=1200.0)
        frames_img.append(img)
        frames_lab.append(lab)
    # Frame 6: Track A divides into two 110 px daughters
    img6, lab6 = _make_phase_frame(shape=(260, 340), shading=True, seed=16)
    _draw_rod(img6, lab6, 1, 75, 40, 148, depth=1200.0)
    _draw_rod(img6, lab6, 2, 75, 155, 265, depth=1200.0)
    _draw_rod(img6, lab6, 4, 225, 40, 95, depth=1200.0)
    _draw_rod(img6, lab6, 5, 225, 130, 185, depth=1200.0)
    _draw_rod(img6, lab6, 6, 225, 220, 275, depth=1200.0)
    frames_img.append(img6)
    frames_lab.append(lab6)

    cfg = fil.FilamentConfig(filament_length_px=165.0, filament_factor=1.8, min_track_frames=4)
    times = [i * 600.0 for i in range(7)]
    res = fil.track_position(
        len(frames_img),
        lambda f: frames_img[f],
        lambda f: frames_lab[f],
        times,
        field="5",
        condition="LB",
        cfg=cfg,
    )
    confirmed = [t for t in res["tracks"] if t["confirmed"]]
    rejected = [t for t in res["tracks"] if not t["confirmed"]]
    assert len(confirmed) == 1
    assert confirmed[0]["birth"] == "founder"
    assert confirmed[0]["end"] == "divided"
    assert confirmed[0]["division_frame"] == 6
    assert confirmed[0]["max_length_px"] == pytest.approx(225.0, rel=0.08)

    # The fused septated chain is caught by both merged_birth and septum QC
    assert len(rejected) == 1
    rej_flags = set(rejected[0]["qc_flags"].split())
    assert {"merged_birth", "septum"} <= rej_flags

    # Combine & write Position Viewer cache
    combined = fil.combine_positions([res])
    assert combined["conditions"]["LB"]["n_confirmed"] == 1
    assert combined["conditions"]["LB"]["divided_fraction"] == 1.0

    cache_dir = fil.build_viewer_cache(
        [res],
        {"5": times},
        tmp_path / "viewer_cache",
        label_readers={"5": lambda f: frames_lab[f]},
    )
    tracking = json.loads((cache_dir / "5" / "tracking.json").read_text(encoding="utf-8"))
    assert tracking["preset"] == "filament_tracks"
    assert len(tracking["records"]) == 2
    assert (cache_dir / "explorer_metrics.csv").is_file()
    assert (cache_dir / "5" / "a-4.json").is_file()

    # Explorer bundle uses max_length_px (not lag_h) for 1-CDF and exposes filament views
    from microscopy.position_viewer.explorer import build_explorer_bundle

    positions = json.loads((cache_dir / "positions.json").read_text(encoding="utf-8"))
    bundle = build_explorer_bundle(
        positions,
        {"5": tracking},
        metrics_csv=cache_dir / "explorer_metrics.csv",
    )
    assert bundle["spec"]["features"]["cdf"]["column"] == "max_length_px"
    assert bundle["spec"]["views"][0]["name"] == "Filament length vs duration"
    assert "tracks across 1 position" in bundle["spec"]["subtitle"]


def test_interrupted_cache_writes_preserve_previous_files(tmp_path, monkeypatch):
    result = {"field": "1", "condition": "original"}
    cache = fil.build_viewer_cache([result], {"1": [5000]}, tmp_path / "cache")
    tracking = cache / "1" / "tracking.json"
    before = tracking.read_bytes()
    with pytest.raises(ValueError, match="JSON"):
        fil.build_viewer_cache([result], {"1": [float("nan")]}, cache)
    assert tracking.read_bytes() == before

    path = cache / "explorer_metrics.csv"
    fil._write_csv(path, [{"pos": 1}])
    before = path.read_bytes()

    def fail(*args):
        raise OSError("interrupted after header")

    monkeypatch.setattr(fil.csv.DictWriter, "writerows", fail)
    with pytest.raises(OSError, match="interrupted"):
        fil._write_csv(path, [{"pos": 2}])
    assert path.read_bytes() == before
    assert not list(cache.rglob(".write-*"))


def test_numba_cache_helper_sets_writable_dir(monkeypatch, tmp_path):
    from microscopy.fast_omnipose import _ensure_writable_numba_cache

    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    cache_dir = _ensure_writable_numba_cache()
    assert cache_dir.is_dir()

    custom = tmp_path / "custom_numba"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(custom))
    assert _ensure_writable_numba_cache() == custom
    assert custom.is_dir()


def _filament_movie(lengths, times, **cfg):
    """One rod with the given length per frame, plus normal cells that set the population median."""
    images, planes = [], []
    for f, length in enumerate(lengths):
        img, lab = _make_phase_frame(shape=(200, 460), seed=50 + f)
        _draw_rod(img, lab, 1, 60, 40, 40 + length)
        for lid, x0 in [(2, 40), (3, 130), (4, 220)]:
            _draw_rod(img, lab, lid, 150, x0, x0 + 55)
        images.append(img)
        planes.append(lab)
    config = fil.FilamentConfig(filament_length_px=150.0, filament_factor=1.8, **cfg)
    return fil.track_position(len(lengths), images.__getitem__, planes.__getitem__, times, condition="c", cfg=config)


GROWING = [70, 95, 130, 175, 205, 240, 280]  # long from frame 3


@pytest.mark.parametrize("missing, start, duration, untimed", [
    ((), 0.5, 0.5, 0),
    ((3,), None, 2 / 6, 1),  # first long frame
    ((5,), 0.5, 0.5, 1),
    ((6,), 0.5, 2 / 6, 1),  # last frame
    ((3, 4, 5), None, None, 3),
    ((3, 4, 5, 6), None, None, 4),
])
def test_missing_timestamps_never_become_hours(tmp_path, missing, start, duration, untimed):
    times = [None if f in missing else f * 600.0 for f in range(7)]
    res = _filament_movie(GROWING, times)
    (track,) = res["tracks"]
    assert track["start_h"] == (None if start is None else pytest.approx(start, abs=1e-3))
    assert track["filament_duration_h"] == (None if duration is None else pytest.approx(duration, abs=1e-3))
    assert track["untimed_long_frames"] == untimed and track["frames_long"] == 4
    assert track["max_h"] == (None if 6 in missing else pytest.approx(1.0))
    for row in res["track_frames"] + res["frame_quality"]:
        assert row["time_h"] == (None if row["frame"] in missing else pytest.approx(row["frame"] / 6, abs=1e-3))
    timed = [r for r in res["track_frames"] if r["time_h"] is not None]
    slopes = [np.log(b["length_px"] / a["length_px"]) / (b["time_h"] - a["time_h"])
              for i, a in enumerate(timed) for b in timed[i + 1:]]
    assert track["elongation_rate_per_h"] == pytest.approx(np.median(slopes), abs=1e-3)

    combined = fil.combine_positions([{**res, "tracks": [{**track, "confirmed": True}]}])
    assert combined["conditions"]["c"]["median_duration_h"] == (
        None if duration is None else pytest.approx(duration, abs=1e-3))
    cache = fil.build_viewer_cache([res], {"0": times}, tmp_path / "cache")
    assert "None" not in (cache / "explorer_metrics.csv").read_text(encoding="utf-8")


def test_no_timestamps_gives_lengths_without_times():
    (track,) = _filament_movie(GROWING, [None] * 7)["tracks"]
    assert track["max_length_px"] > 250
    for key in ("start_h", "max_h", "filament_duration_h", "elongation_rate_per_h"):
        assert track[key] is None


def test_growth_after_division_is_not_counted():
    # Divides after frame 4 at 250 px; only one daughter is segmented and then grows past its mother.
    lengths = [100, 130, 170, 210, 250, 125, 170, 220, 290, 345]
    times = [f * 600.0 for f in range(10)]
    (track,) = _filament_movie(lengths, times)["tracks"]
    (truth,) = _filament_movie(lengths[:5], times[:5])["tracks"]
    assert track["end"] == "divided" and track["division_frame"] == 5
    assert track["max_length_px"] == pytest.approx(250, rel=0.08)  # width is estimated, 345 px later
    assert track["filament_duration_h"] == pytest.approx(2 / 6, abs=1e-3)
    same = ("frames", "frames_long", "first_long_frame", "max_frame", "last_frame", "start_h", "max_h",
            "filament_duration_h", "max_length_px", "elongation_rate_per_h", "clean_fraction_long")
    assert {k: track[k] for k in same} == {k: truth[k] for k in same}


@pytest.mark.parametrize("problem", ["disappeared", "merged", "gap", "cutoff", "late", "short_run", None])
def test_viewer_requires_full_window_for_filament_negative(tmp_path, problem):
    times = [600 * i for i in range(len(GROWING))]
    result = _filament_movie(GROWING, times)
    track, = result["tracks"]
    track["confirmed"] = True
    if problem in {"disappeared", "merged"}:
        track["end"] = problem
    elif problem == "gap":
        del result["track_frames"][2]
    elif problem == "cutoff":
        result["cutoff_frame"] = 6
    elif problem == "short_run":
        times.append(4200)  # the viewer recording continues past the analysis prefix
    elif problem == "late":
        track["first_frame"] = 1
        del result["track_frames"][0]
    cache = fil.build_viewer_cache([result], {"0": times}, tmp_path / "cache")
    rec, = json.loads((cache / "0" / "tracking.json").read_bytes())["records"]
    assert rec["decision"] == ("unresolved" if problem else "no_division")
