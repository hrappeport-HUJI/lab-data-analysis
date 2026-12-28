"""Unit tests for microscopy.founder_tracker and CPU helpers in microscopy.fast_omnipose."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from microscopy.fast_omnipose import (
    AsyncNpzWriter,
    FastOmniposeRunner,
    normalize_frame_quantiles,
    pack_active_rois,
    save_npz_zlib1,
    unpack_mosaic_labels,
)
from microscopy.founder_tracker import (
    FieldTracker,
    TrackerConfig,
    compute_focus_score,
    compute_notch_ratio,
    estimate_frame_shift,
    fast_bg_median,
    filter_phase_dark_labels,
    group_frame0_founders,
    measure_footprint_channels,
    merge_small_labels,
    pick_pi_channel,
    score_frame0_founder,
    track_field,
    track_founder,
)


def _make_bg(shape=(128, 160), val=2000.0, noise=15.0, seed=0):
    rng = np.random.default_rng(seed)
    return (val + rng.normal(0.0, noise, shape)).astype(np.float32)


def _draw_rod(labels, phase, lid, y, x0, x1, half_w=4, cell_phase=1050.0, halo=2250.0):
    labels[y - half_w : y + half_w + 1, x0 : x1 + 1] = lid
    if halo is not None:
        mask = labels == lid
        ring = ndi.binary_dilation(mask, iterations=2) & ~mask & (labels == 0)
        phase[ring] = halo
    phase[y - half_w : y + half_w + 1, x0 : x1 + 1] = cell_phase


def test_estimate_frame_shift_sign_and_gating():
    shape = (160, 160)
    im0 = _make_bg(shape, val=2000.0, noise=2.0, seed=1)
    lbl0 = np.zeros(shape, dtype=np.int32)
    _draw_rod(lbl0, im0, 1, 50, 40, 70)
    _draw_rod(lbl0, im0, 2, 100, 60, 90)
    _draw_rod(lbl0, im0, 3, 75, 95, 120)

    # Move all features by (+4, +6) in image coordinates
    im1 = np.roll(im0, shift=(4, 6), axis=(0, 1))
    dy, dx, err, ok = estimate_frame_shift(im0, im1)
    assert ok
    assert err <= 0.08
    # phase_cross_correlation(prev, curr) returns (-oy, -ox) so (y - dy, x - dx) maps prev -> curr
    assert round(dy) == -4 and round(dx) == -6

    # Uncorrelated blank frame fails error gating and resets to (0, 0)
    blank = np.full(shape, 2000.0, dtype=np.float32)
    dy_b, dx_b, _, ok_b = estimate_frame_shift(im0, blank)
    assert not ok_b
    assert (dy_b, dx_b) == (0.0, 0.0)


def test_phase_dark_filter_removes_ripples_keeps_dark_cells():
    shape = (128, 128)
    ph = _make_bg(shape, val=2000.0, noise=10.0, seed=2)
    lbl = np.zeros(shape, dtype=np.int32)

    # Real bacterium (median ~ 1050 -> ratio ~ 0.525 <= 0.85)
    lbl[30:40, 25:55] = 1
    ph[30:40, 25:55] = 1050.0

    # Background ripple hallucination (median ~ 1960 -> ratio ~ 0.98 > 0.85)
    lbl[70:85, 60:95] = 2
    ph[70:85, 60:95] = 1960.0

    # Borderline ripple whose mean is <0.85 due to a few dark pixels, but median is 0.90 > 0.85
    lbl[20:30, 80:100] = 3
    ph[20:30, 80:100] = 1800.0  # ratio 0.90
    ph[20:24, 80:88] = 600.0  # minority dark artifact pulling mean down to ~0.80

    with pytest.warns(RuntimeWarning, match="dropped 2/3 labels"):
        filtered = filter_phase_dark_labels(lbl, ph, dark_ratio_max=0.85)
    assert (filtered == 1).sum() == (lbl == 1).sum()
    assert (filtered == 2).sum() == 0
    assert (filtered == 3).sum() == 0


def test_dense_phase_filter_uses_unlabelled_background_through_tracking():
    labels = np.zeros((100, 120), dtype=np.int32)
    for i in range(4):
        labels[12:87, 4 + i * 30:26 + i * 30] = i + 1
    assert np.count_nonzero(labels) / labels.size == 0.55
    phase = np.where(labels, 1000, 2000).astype(np.uint16)
    assert fast_bg_median(phase) == 1000
    assert fast_bg_median(phase, labels=labels) == 2000
    np.testing.assert_array_equal(filter_phase_dark_labels(labels, phase), labels)
    tracker = FieldTracker(labels, {"F1": 1}, phase0=phase)
    tracker.step(1, labels, phase_image=phase, shift_override=(0, 0))
    result = tracker.finish(recording_last_frame=1)["F1"]
    assert result.decision == "no_division"
    assert result.r_0 == result.r_last == -0.5


def test_background_fallback_when_sampling_grid_misses_all_background():
    labels = np.full((80, 80), 17, dtype=np.int32)
    phase = np.full_like(labels, 1000)
    labels[1::4] = 0
    phase[1::4] = 2000
    assert fast_bg_median(phase, labels=labels) == 2000
    labels[:] = 17
    assert fast_bg_median(phase, labels=labels) == 1000
    with pytest.warns(RuntimeWarning, match="dropped 1/1 labels"):
        filter_phase_dark_labels(labels, phase)


def test_dividing_rod_with_ripple_suppression():
    T = 10
    shape = (128, 160)
    labs, phs = [], []
    for f in range(T):
        ph = _make_bg(shape, val=2000.0, noise=8.0, seed=10 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            # Grow from width 20 (f0) -> 32 (f3)
            _draw_rod(lbl, ph, 1, 60, 40, 60 + f * 4)
        else:
            # Divide at f=4 into two daughters with >=1.4x total area
            _draw_rod(lbl, ph, 1, 60, 38, 56)
            _draw_rod(lbl, ph, 2, 60, 58, 76)
        # Inject bright background ripple adjacent to dividing cell at f=2..5
        lbl[35:50, 45:65] = 9
        ph[35:50, 45:65] = 2050.0
        labs.append(lbl)
        phs.append(ph)

    res = track_founder(labs, 60.0, 50.0, phase_seq=phs)
    assert res.decision == "division"
    assert (res.lower_frame, res.upper_frame, res.event_frame) == (3, 4, 4)


def test_grazing_neighbor_and_transient_1frame_contact_vs_persistent_fusion():
    shape = (128, 160)

    # Case A: Grazing non-merged neighbor + 1-frame transient merge then separation & division
    labs_a, phs_a = [], []
    for f in range(9):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=20 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 2:
            _draw_rod(lbl, ph, 1, 60, 40, 60 + f * 3)
            _draw_rod(lbl, ph, 2, 74, 40, 60)  # nearby separate neighbor
        elif f == 2:
            # Transient 1-frame contact merge overlapping both founder and neighbor priors
            lbl[56:79, 40:64] = 1
            ph[56:79, 40:64] = 1050.0
        elif f < 5:
            # Separated again
            _draw_rod(lbl, ph, 1, 60, 40, 68)
            _draw_rod(lbl, ph, 2, 75, 40, 60)
        else:
            # Divided cleanly at f=5
            _draw_rod(lbl, ph, 1, 60, 38, 55)
            _draw_rod(lbl, ph, 3, 60, 57, 74)
            _draw_rod(lbl, ph, 2, 75, 40, 60)
        labs_a.append(lbl)
        phs_a.append(ph)

    res_a = track_founder(labs_a, 60.0, 50.0, phase_seq=phs_a)
    assert res_a.decision == "division"
    assert res_a.event_frame == 5
    assert res_a.used_transient_contact_split

    # Case B: Persistent contact merge (>=2 consecutive frames) -> lost (contact)
    labs_b, phs_b = [], []
    for f in range(6):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=30 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 2:
            _draw_rod(lbl, ph, 1, 60, 40, 60)
            _draw_rod(lbl, ph, 2, 73, 40, 60)
        else:
            lbl[56:78, 40:62] = 1
            ph[56:78, 40:62] = 1050.0
        labs_b.append(lbl)
        phs_b.append(ph)

    res_b = track_founder(labs_b, 60.0, 50.0, phase_seq=phs_b)
    assert res_b.decision == "lost"
    assert res_b.tracking_end_reason == "contact"
    assert res_b.event_frame == 3


def _focus_field(n_cells, *, size=512, seed=0):
    """Noise-free phase image and labels of ``n_cells`` separate rods with bright halos."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((size, size), dtype=np.int32)
    image = np.full((size, size), 2000.0, dtype=np.float32)
    centres = np.stack(np.meshgrid(np.arange(40, size - 30, 44), np.arange(40, size - 30, 44)), -1).reshape(-1, 2)
    y, x = np.mgrid[-20:21, -20:21]
    for label, (cy, cx) in enumerate(rng.permutation(centres)[:n_cells], start=1):
        angle = rng.uniform(0, np.pi)
        along, across = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)
        distance = np.hypot(np.maximum(np.abs(along) - 9, 0), across)
        window = np.s_[cy - 20:cy + 21, cx - 20:cx + 21]
        labels[window][distance <= 6] = label
        image[window] = np.select([distance <= 6, distance <= 9], [1300, 2240], image[window])
    return ndi.gaussian_filter(image, 1), labels


def _exposure(image, *, blur=0.0, noise=20.0, seed=0):
    image = ndi.gaussian_filter(image, blur) if blur else image
    return (image + np.random.default_rng(seed).normal(0, noise, image.shape)).astype(np.float32)


def _focus_tracker(labels, phase0, **config):
    y, x = np.argwhere(labels == 1).mean(axis=0)
    return FieldTracker(labels, {"F": (y, x)}, phase0=phase0, cfg=TrackerConfig(**config))


@pytest.mark.parametrize("n_cells", [5, 12, 60])
@pytest.mark.parametrize("noise", [2.0, 20.0])
def test_focus_score_follows_blur_in_sparse_fields(n_cells, noise):
    image, labels = _focus_field(n_cells)
    scores, whole_frame = [], []
    sharp = _exposure(image, noise=noise)
    for blur in (0, 2, 3, 5, 8):
        tracker = _focus_tracker(labels, sharp)
        frame = _exposure(image, blur=blur, noise=noise, seed=1)
        assert tracker.check_focus_and_shift(1, frame, shift_override=(0, 0))[0]  # Pausing is off by default.
        scores.append(tracker.focus_scores[1])
        whole_frame.append(compute_focus_score(frame) / compute_focus_score(sharp))
    assert scores[0] == pytest.approx(1, abs=0.05)
    assert scores[1] < 0.75 and scores[2] < 0.55 and scores[3] < 0.35 and scores[4] < 0.2
    assert np.all(np.diff(scores) < 0)
    if n_cells == 5:
        assert min(whole_frame) > 0.9  # The previous whole-frame score did not see any of these blurs.


@pytest.mark.parametrize("n_cells", [5, 60])
def test_sharp_low_noise_or_dimmer_frame_does_not_look_blurred(n_cells):
    image, labels = _focus_field(n_cells)
    sharp = _exposure(image)
    for frame in (_exposure(image, noise=10, seed=1), _exposure(image, noise=2, seed=2),
                  0.3 * _exposure(image, noise=10, seed=3)):
        tracker = _focus_tracker(labels, sharp, focus_drop_ratio=0.6)
        assert tracker.check_focus_and_shift(1, frame, shift_override=(0, 0))[0]
        assert tracker.focus_scores[1] == pytest.approx(1, abs=0.06)
    assert compute_focus_score(_exposure(image, noise=10, seed=1)) < 0.6 * compute_focus_score(sharp)


@pytest.mark.parametrize("n_cells", [1, 4])
def test_focus_is_not_assessable_with_fewer_than_five_cells(n_cells):
    image, labels = _focus_field(n_cells)
    tracker = _focus_tracker(labels, _exposure(image), focus_drop_ratio=0.9)
    assert tracker.check_focus_and_shift(1, _exposure(image, blur=8), shift_override=(0, 0))[0]
    assert tracker.focus.focus_status == {0: "not_assessable", 1: "not_assessable"}
    assert tracker.focus_scores == {} and tracker.defocused_frames == [] and tracker.last_focus_ratio == 1


def test_focus_cells_follow_stage_drift():
    image, labels = _focus_field(12)
    tracker = _focus_tracker(labels, _exposure(image))
    for frame in range(1, 5):  # 9 px per frame, further than the 5 px margin around each mask.
        moved = np.roll(image, (9 * frame, -9 * frame), (0, 1))
        focused, dy, dx = tracker.check_focus_and_shift(frame, _exposure(moved, seed=frame))
        assert focused and (round(dy), round(dx)) == (-9, 9)
        tracker.step(frame, np.roll(labels, (9 * frame, -9 * frame), (0, 1)), _exposure(moved, seed=frame),
                     shift_override=(dy, dx), force_focused=True)
        assert tracker.focus_scores[frame] == pytest.approx(1, abs=0.08)


def test_focus_ignores_cells_without_labels_and_new_label_numbers():
    # Later frames label only tracked cells, with new numbers; other cells must not count as background.
    image, labels = _focus_field(60)
    tracker = _focus_tracker(np.where(labels <= 8, labels, 0), _exposure(image))
    for frame in range(1, 7):
        renumbered = np.where((labels > 0) & (labels <= 8), (labels + frame) % 8 + 1, 0)
        tracker.step(frame, renumbered, _exposure(image, seed=frame), shift_override=(0, 0))
        assert tracker.focus_scores[frame] == pytest.approx(1, abs=0.05)
    assert all(len(past) == 5 for past in tracker.focus._history.values())
    tracker.check_focus_and_shift(7, _exposure(image, blur=3), shift_override=(0, 0))
    assert tracker.focus_scores[7] < 0.55


def test_blurred_frame_without_segmented_cells_does_not_end_focus_scoring():
    image, labels = _focus_field(12)
    tracker = _focus_tracker(labels, _exposure(image))
    for frame in range(1, 4):
        tracker.step(frame, np.zeros_like(labels), _exposure(image, blur=4, seed=frame), shift_override=(0, 0))
        assert tracker.focus.focus_status[frame] == "scored"
    assert tracker.focus_scores[1] < 0.5
    assert max(tracker.focus.focus_sharpness[f] for f in (1, 2, 3)) < 0.5 * tracker.focus.focus_sharpness[0]
    for frame in range(4, 8):
        tracker.step(frame, np.zeros_like(labels), _exposure(image, seed=frame), shift_override=(0, 0))
    assert tracker.focus.focus_status[7] == "not_assessable"  # The reference masks are too old.


def test_focus_qc_pause_does_not_burn_max_gap():
    image, labels = _focus_field(8)
    sequence = [(_exposure(image, blur=4 if 3 <= f <= 9 else 0, seed=f),
                 np.zeros_like(labels) if 3 <= f <= 9 else labels) for f in range(12)]
    y, x = np.argwhere(labels == 1).mean(axis=0)

    def track(**config):
        return track_founder([lab for _, lab in sequence], y, x, phase_seq=[ph for ph, _ in sequence],
                             shifts={f: (0, 0) for f in range(12)}, cfg=TrackerConfig(**config))

    paused = track(focus_drop_ratio=0.6)  # 7 consecutive defocused frames, more than max_gap=5
    assert paused.contains_defocus_pause
    assert paused.contains_gap
    assert (paused.decision, paused.tracking_end_reason) == ("lost", "incomplete_window")
    assert (paused.lower_frame, paused.upper_frame) == (2, 3)
    assert paused.last_identity_frame == 11
    # Off by default: the blurred frames count as missing.
    unpaused = track()
    assert TrackerConfig().focus_drop_ratio == 0
    assert not unpaused.contains_defocus_pause
    assert (unpaused.decision, unpaused.tracking_end_reason) == ("lost", "missing")


def test_pi_channel_requires_whole_tokens_and_prefers_pi():
    assert pick_pi_channel(["Epi-GFP", "spindle", "DAPI"]) is None
    assert pick_pi_channel(["Epi-GFP", "mCherry"]) == "mCherry"
    assert pick_pi_channel(["Epi-GFP", "mCherry", "Epi_PI-1"]) == "Epi_PI-1"
    assert pick_pi_channel(["PI"], explicit="Red") == "Red"
    assert pick_pi_channel(["PI"], explicit=False) is None


def test_pi_positive_death_in_track_vs_healthy_high_baseline_decay():
    shape = (128, 160)
    # 1. Non-dividing founder turns bright PI-positive in-track at f=4,5 while still dark & segmented
    labs1, phs1, pis1 = [], [], []
    for f in range(10):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=50 + f)
        pi = _make_bg(shape, val=500.0, noise=15.0, seed=60 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        _draw_rod(lbl, ph, 1, 60, 40, 60)
        if f >= 4:
            pi[56:65, 40:61] += 450.0
        labs1.append(lbl)
        phs1.append(ph)
        pis1.append(pi)

    # Default non-circular mode: continues tracking to end, annotates observational PI status
    res_obs = track_founder(labs1, 60.0, 50.0, phase_seq=phs1, pi_seq=pis1)
    assert res_obs.decision == "no_division"
    assert res_obs.last_identity_frame == 9
    assert res_obs.pi_status == "probably_dead"
    assert res_obs.pi_surge_frame == 4
    assert "pi_probably_dead" in res_obs.flags

    # Opt-in legacy PI termination mode still terminates at f=4
    res_dead = track_founder(
        labs1, 60.0, 50.0, phase_seq=phs1, pi_seq=pis1, cfg=TrackerConfig(terminate_on_pi=True)
    )
    assert res_dead.decision == "pi_positive_death"
    assert res_dead.event_frame == 4
    assert res_dead.pi_status == "probably_dead"

    # 2. Healthy founder starts with elevated +650 ADU PI that decays as it grows and divides
    labs2, phs2, pis2 = [], [], []
    for f in range(9):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=70 + f)
        pi = _make_bg(shape, val=500.0, noise=15.0, seed=80 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 40, 60 + f * 4)
            pi[56:65, 40 : 61 + f * 4] += max(50.0, 650.0 - f * 150.0)
        else:
            _draw_rod(lbl, ph, 1, 60, 38, 56)
            _draw_rod(lbl, ph, 2, 60, 58, 76)
            pi[56:65, 38:57] += 80.0
            pi[56:65, 58:77] += 80.0
        labs2.append(lbl)
        phs2.append(ph)
        pis2.append(pi)

    res_healthy = track_founder(labs2, 60.0, 50.0, phase_seq=phs2, pi_seq=pis2)
    assert res_healthy.decision == "division"
    assert res_healthy.event_frame == 4
    assert res_healthy.pi_status == "divided"
    assert "pi_probably_dead" not in res_healthy.flags


def test_ghost_lysis_anti_shove_distinction():
    shape = (128, 160)
    ghost_cfg = TrackerConfig(enable_ghost_lysis=True)

    # Case A: True empty-footprint phase-ghost lysis at f=4
    labs_a, phs_a = [], []
    for f in range(11):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=90 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 40, 60)
        else:
            # Cell vanishes, leaving phase-neutral/bright footprint (~1980, delta_r > +0.25) with empty surroundings
            ph[56:65, 40:61] = 1980.0
        labs_a.append(lbl)
        phs_a.append(ph)

    # Default config has ghost_lysis disabled -> lost (missing)
    res_default = track_founder(labs_a, 60.0, 50.0, phase_seq=phs_a)
    assert res_default.decision == "lost"
    assert res_default.tracking_end_reason == "missing"

    # Opt-in enable_ghost_lysis=True calls ghost_lysis at f=4
    res_lysis = track_founder(labs_a, 60.0, 50.0, phase_seq=phs_a, cfg=ghost_cfg)
    assert res_lysis.decision == "ghost_lysis"
    assert res_lysis.event_frame == 4
    assert res_lysis.delta_r is not None and res_lysis.delta_r >= 0.25

    # Case B: Neighbor shoves cell out and sits within 5 px of old footprint -> NOT ghost_lysis!
    labs_b, phs_b = [], []
    for f in range(12):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=100 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        _draw_rod(lbl, ph, 3, 20, 20, 45)
        _draw_rod(lbl, ph, 4, 100, 100, 130)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 40, 60)
            _draw_rod(lbl, ph, 2, 71, 40, 60)
        else:
            # Neighbor (clearly owned by om) encroaches within 10 px while footprint phase rises
            ph[56:65, 40:61] = 2050.0
            _draw_rod(lbl, ph, 2, 69, 40, 65)
        labs_b.append(lbl)
        phs_b.append(ph)

    res_shove = track_founder(labs_b, 60.0, 50.0, phase_seq=phs_b, cfg=ghost_cfg)
    assert res_shove.decision != "ghost_lysis"
    assert res_shove.decision == "lost"

    # Case C: Unsegmented cell shifts ~9 px (no label in labs_f, but raw phase-dark pixels sit inside halo)
    labs_c, phs_c = [], []
    for f in range(12):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=105 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 40, 60)
        else:
            # Footprint is neutral background, but intact unsegmented dark rod sits 9 px above
            ph[56:65, 40:61] = 2000.0
            ph[47:54, 40:61] = 1050.0
        labs_c.append(lbl)
        phs_c.append(ph)

    res_shift = track_founder(labs_c, 60.0, 50.0, phase_seq=phs_c, cfg=ghost_cfg)
    assert res_shift.decision != "ghost_lysis"
    assert res_shift.decision == "lost"


def test_ghost_lysis_blocked_by_bright_colony_halo():
    """Bright phase-contrast halo from an encroaching colony vetoes ghost_lysis."""
    shape = (128, 160)
    labs, phs = [], []
    for f in range(8):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=140 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        # Anchor rods so phase_cross_correlation measures zero stage drift
        _draw_rod(lbl, ph, 10, 20, 20, 50)
        _draw_rod(lbl, ph, 11, 105, 100, 135)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 40, 60)
        else:
            # No segmented cell or dark core, but bright colony phase halo (>1.15x bg)
            ph[55:65, 39:62] = 2450.0
        labs.append(lbl)
        phs.append(ph)

    res = track_founder(labs, 60.0, 50.0, phase_seq=phs, cfg=TrackerConfig(enable_ghost_lysis=True))
    assert res.decision != "ghost_lysis"
    assert res.decision == "lost"


def test_frame0_doublet_debris_and_yfp_scoring():
    shape = (128, 160)
    ph = _make_bg(shape, val=2000.0, noise=5.0, seed=110)
    yfp = _make_bg(shape, val=400.0, noise=5.0, seed=111)
    lbl = np.zeros(shape, dtype=np.int32)

    # Normal single rods (population reference)
    for idx, y in enumerate([20, 40, 60, 80], start=1):
        _draw_rod(lbl, ph, idx, y, 20, 45, half_w=4)

    # Pinched dumbbell doublet (deep waist notch in middle)
    lbl[18:27, 90:106] = 5
    lbl[20:25, 106:112] = 5  # deep constriction at septum
    lbl[18:27, 112:128] = 5
    ph[lbl == 5] = 1050.0
    yfp[lbl == 5] += 250.0

    # Tiny debris particle
    lbl[105:108, 100:103] = 6
    ph[105:108, 100:103] = 1750.0

    s_norm = score_frame0_founder(lbl, ph, 1)
    s_dbl = score_frame0_founder(lbl, ph, 5, yfp0=yfp)
    s_deb = score_frame0_founder(lbl, ph, 6)

    assert not s_norm["is_doublet"]
    assert s_norm["notch_ratio"] > 0.85
    assert s_dbl["notch_ratio"] < 0.78
    assert s_dbl["is_doublet"]
    assert s_dbl["baseline_yfp_net"] == pytest.approx(250.0, abs=15.0)
    assert s_deb["is_debris"]


def test_no_division_elongation_and_growth_metrics():
    shape = (128, 160)
    labs, phs = [], []
    for f in range(6):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=120 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        # Filamentous growth without septation: width 21 -> 46 (~2.2x)
        _draw_rod(lbl, ph, 1, 60, 40, 60 + f * 5)
        labs.append(lbl)
        phs.append(ph)

    res = track_founder(labs, 60.0, 50.0, phase_seq=phs)
    assert res.decision == "no_division"
    assert res.growth_ratio > 1.8
    assert res.elongation_ratio > 1.8


def test_fast_omnipose_roi_pack_unpack_and_zlib1(tmp_path):
    H, W = 512, 512
    ph = _make_bg((H, W), val=2000.0, noise=10.0, seed=130)
    bboxes = {
        "a": (50, 120, 60, 130),
        "b": (80, 150, 100, 170),  # deliberately overlaps 'a' padded region
        "c": (300, 420, 310, 450),
    }
    lo, hi, bg_med = normalize_frame_quantiles(ph)
    canvas, placements, _ = pack_active_rois(
        ph, bboxes, lo=lo, hi=hi, bg_median=bg_med, min_roi_size=128, context_pad=16
    )
    # Overlapping 'a' and 'b' merge into a single disjoint union tile; 'c' stays separate.
    assert len(placements) == 2
    assert canvas.dtype == np.float32
    assert canvas.shape[0] % 16 == 0 and canvas.shape[1] % 16 == 0
    assert 0.0 <= float(canvas.min()) and float(canvas.max()) <= 1.0
    # Verify pairwise disjointness across all packed placements
    for i, a in enumerate(placements):
        for b in placements[i + 1 :]:
            assert not (a.sy0 < b.sy1 and b.sy0 < a.sy1 and a.sx0 < b.sx1 and b.sx0 < a.sx1)

    # Paint one distinct object at center of each founder inside its placement
    m_canvas = np.zeros(canvas.shape, dtype=np.int32)
    for k, (fid, (y0, y1, x0, x1)) in enumerate(bboxes.items(), start=1):
        gy, gx = (y0 + y1) // 2, (x0 + x1) // 2
        pl = next(p for p in placements if p.sy0 <= gy < p.sy1 and p.sx0 <= gx < p.sx1)
        cy = pl.ty0 + (gy - pl.sy0)
        cx = pl.tx0 + (gx - pl.sx0)
        m_canvas[cy - 6 : cy + 7, cx - 10 : cx + 11] = k

    unpacked = unpack_mosaic_labels(m_canvas, placements, (H, W))
    assert unpacked.shape == (H, W)
    assert len(np.unique(unpacked[unpacked > 0])) == 3

    # Verify zlib level-1 sync and async .npz round-trip
    p_sync = tmp_path / "sync.npz"
    p_async = tmp_path / "async.npz"
    save_npz_zlib1(p_sync, unpacked)
    with AsyncNpzWriter(max_workers=1) as writer:
        writer.submit(p_async, unpacked)
    with np.load(p_sync) as z1, np.load(p_async) as z2:
        assert np.array_equal(z1["labels"], unpacked)
        assert np.array_equal(z2["labels"], unpacked)


def test_mosaic_no_tile_seam_split_and_full_frame_fallback():
    """Overlapping founder ROIs must never slice a seam-straddling cell into two labels."""
    H, W = 512, 512
    ph = _make_bg((H, W), val=2000.0, noise=10.0, seed=131)
    # Two nearby founders whose 160x160 ROIs overlap around x=180
    bboxes = {
        "f1": (120, 150, 120, 150),
        "f2": (120, 150, 210, 240),
    }
    lo, hi, bg_med = normalize_frame_quantiles(ph)

    # 1. Default mode merges overlapping ROIs into one disjoint union tile -> zero seams.
    canvas, placements, _ = pack_active_rois(
        ph, bboxes, lo=lo, hi=hi, bg_median=bg_med, min_roi_size=160, context_pad=16
    )
    assert len(placements) == 1
    pl = placements[0]
    assert pl.sy0 <= 120 and pl.sy1 >= 150 and pl.sx0 <= 120 and pl.sx1 >= 240

    # 2. Even with merge_overlapping=False, unpack_mosaic_labels resolves overlap per object
    # so a rod sitting squarely across the midpoint seam (x=165..195) stays one intact label.
    canvas_ov, placements_ov, _ = pack_active_rois(
        ph,
        bboxes,
        lo=lo,
        hi=hi,
        bg_median=bg_med,
        min_roi_size=160,
        context_pad=16,
        merge_overlapping=False,
    )
    assert len(placements_ov) == 2
    m_ov = np.zeros(canvas_ov.shape, dtype=np.int32)
    # Paint the same global bacterium (y=130..140, x=165..195) inside BOTH tiles
    for k, p in enumerate(placements_ov, start=1):
        ly0, ly1 = 130 - p.sy0, 140 - p.sy0
        lx0, lx1 = 165 - p.sx0, 195 - p.sx0
        m_ov[p.ty0 + ly0 : p.ty0 + ly1, p.tx0 + lx0 : p.tx0 + lx1] = k

    unpacked_ov = unpack_mosaic_labels(m_ov, placements_ov, (H, W))
    seam_labels = np.unique(unpacked_ov[130:140, 165:195])
    seam_labels = seam_labels[seam_labels > 0]
    assert len(seam_labels) == 1, f"Cell was split across tile seam into {seam_labels}"
    assert int(np.sum(unpacked_ov == seam_labels[0])) == 10 * 30

    # 3. Dense ROIs covering >= 75% of the frame fall back to a single full-frame placement.
    dense_bboxes = {
        f"d{i}": (r * 110, r * 110 + 40, c * 110, c * 110 + 40)
        for i, (r, c) in enumerate((r, c) for r in range(4) for c in range(4))
    }
    ff_canvas, ff_placements, _ = pack_active_rois(
        ph, dense_bboxes, lo=lo, hi=hi, bg_median=bg_med, min_roi_size=160, context_pad=16
    )
    assert len(ff_placements) == 1
    assert (ff_placements[0].sy0, ff_placements[0].sy1, ff_placements[0].sx0, ff_placements[0].sx1) == (0, H, 0, W)
    assert ff_canvas.shape == (H, W)


def test_interrupted_npz_write_preserves_previous_labels(tmp_path, monkeypatch):
    path = tmp_path / "labels.npz"
    original = np.ones((8, 8), dtype=np.int32)
    save_npz_zlib1(path, original)

    def fail(fh, *args, **kwargs):
        fh.write(b"partial")
        raise OSError("write interrupted")

    monkeypatch.setattr(np.lib.format, "write_array", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_npz_zlib1(path, original * 2)
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["labels"], original)
    assert list(tmp_path.iterdir()) == [path]


def test_pipeline_founder_v2_end_to_end(tmp_path):
    """End-to-end pipeline.run with tracking.events='founder_v2' + summarize + workbench."""
    import json
    import tifffile
    from microscopy.events import summarize
    from microscopy.importing import initialize
    from microscopy.pipeline import run
    from microscopy.review import materialize
    from microscopy.workbench.adapter import RunReviewModel

    raw = tmp_path / "raw"
    pos_dir = raw / "Pos1"
    pos_dir.mkdir(parents=True)
    lab_dir = tmp_path / "labels" / "Pos1"
    lab_dir.mkdir(parents=True)

    shape = (128, 160)
    for f in range(8):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=200 + f)
        pi = _make_bg(shape, val=200.0, noise=5.0, seed=300 + f)
        lbl = np.zeros(shape, dtype=np.uint16)

        # Founder 1 (top-left): grows and divides at f=4
        if f < 4:
            x1 = 44 + 4 * f
            _draw_rod(lbl, ph, 1, 28, 24, x1)
        else:
            _draw_rod(lbl, ph, 1, 28, 22, 41)
            _draw_rod(lbl, ph, 4, 28, 44, 63)

        # Founder 2 (middle): stays single, surges in PI at f=3..7
        _draw_rod(lbl, ph, 2, 68, 24, 44)
        if f >= 3:
            pi[lbl == 2] += 450.0

        # Founder 3 (bottom-right): stays single, healthy, no division
        _draw_rod(lbl, ph, 3, 102, 95, 118)

        tifffile.imwrite(pos_dir / f"img_{f:09d}_PhaseDAPI_000.tif", ph.astype(np.uint16))
        tifffile.imwrite(pos_dir / f"img_{f:09d}_mCherryDAPI_000.tif", pi.astype(np.uint16))
        np.savez_compressed(lab_dir / f"{f:09d}.npz", labels=lbl)

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "file_pattern": r"Pos(?P<field>\d+)/img_(?P<frame>\d+)_(?P<channel>[^/]+)_000\.tif",
                "structure_channel": "PhaseDAPI",
                "fluorescence_channels": ["mCherryDAPI"],
                "frame_interval_s": 300.0,
                "segmentation": {
                    "adapter": "precomputed",
                    "labels_dir": str(tmp_path / "labels"),
                    "min_area_px": 10,
                },
                "tracking": {
                    "adapter": "overlap",
                    "events": "founder_v2",
                    "founder_v2": {"persist": 2},
                },
                "founders": {"edge_margin_px": 3, "isolation_px": 0},
            }
        )
    )
    p = initialize(raw, cfg_path, tmp_path / "proj")

    res = run(p, fields=["1"])
    assert res["graph_scope"] == "founder_v2"
    assert len(res["founder_events"]) == 3

    data = materialize(p, res["run_id"], [])
    rows = summarize(p, data)
    decs = [r["decision"] for r in rows]
    assert sorted(decs) == ["division", "no_division", "no_division"]
    div_row = next(r for r in rows if r["decision"] == "division")
    assert div_row["upper_frame"] == 4

    # Non-circular PI default: PI-surging founder is tracked to recording end and annotated
    events_by_fid = res["founder_events"]
    assert {ev["pi_channel"] for ev in events_by_fid.values()} == {"mCherryDAPI"}
    statuses = sorted(ev["pi_status"] for ev in events_by_fid.values())
    assert statuses == ["divided", "low_pi", "probably_dead"]
    pi_ev = next(ev for ev in events_by_fid.values() if ev["pi_status"] == "probably_dead")
    assert pi_ev["decision"] == "no_division"
    assert pi_ev["pi_surge_frame"] == 3
    assert pi_ev["last_identity_frame"] == 7
    assert "pi_probably_dead" in pi_ev["flags"]
    assert len(pi_ev["observation_ids"]) == 8

    # Workbench adapter must load founder_v2 runs cleanly
    wb = RunReviewModel(p.root, res["run_id"], read_only=True)
    st = wb.state()
    assert len(st["records"]) == 3
    assert {r["tracking_end_reason"] for r in st["records"]} == {
        "division",
        "recording_end",
    }


def test_early_colony_engulfment_vs_growing_divider():
    shape = (128, 160)

    # Case A: Non-growing founder encircled by >=2 invading neighbors from f=4 onward
    labs_a, phs_a = [], []
    for f in range(9):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=410 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        _draw_rod(lbl, ph, 1, 60, 50, 70)  # founder stays constant size
        if f >= 4:
            # Colony front arrives tightly above and below the founder (within 2 px!)
            _draw_rod(lbl, ph, 2, 50, 46, 74)
            _draw_rod(lbl, ph, 3, 70, 46, 74)
        labs_a.append(lbl)
        phs_a.append(ph)

    res_a = track_founder(labs_a, 60.0, 60.0, phase_seq=phs_a)
    assert res_a.decision == "lost"
    assert res_a.tracking_end_reason == "engulfed"
    assert res_a.event_frame == 4
    assert res_a.last_identity_frame == 3
    assert 4 not in res_a.frame_labels

    # Case B: Invader jump — sudden >=1.6x area jump while crowded on a single frame
    labs_b, phs_b = [], []
    for f in range(8):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=430 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            _draw_rod(lbl, ph, 1, 60, 50, 70)
        else:
            # Founder mask suddenly absorbs extra mass (>1.7x) while flanked by 2 neighbors
            _draw_rod(lbl, ph, 1, 60, 42, 78)
            _draw_rod(lbl, ph, 2, 50, 42, 78)
            _draw_rod(lbl, ph, 3, 70, 42, 78)
        labs_b.append(lbl)
        phs_b.append(ph)

    res_b = track_founder(labs_b, 60.0, 60.0, phase_seq=phs_b)
    assert res_b.decision == "lost"
    assert res_b.tracking_end_reason == "engulfed"
    assert res_b.event_frame == 4
    assert res_b.last_identity_frame == 3

    # Case C: Growing divider (>1.5x area0) with only 2 flanking neighbors (not >=3 strong encirclement) divides cleanly
    labs_c, phs_c = [], []
    for f in range(9):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=450 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 5:
            # Grows to >1.5x before f=4 so growth exemption applies
            _draw_rod(lbl, ph, 1, 60, 45, 65 + f * 4)
        else:
            _draw_rod(lbl, ph, 1, 60, 42, 62)
            _draw_rod(lbl, ph, 4, 60, 65, 85)
        if f >= 4:
            # Two neighbors graze one side (n_oth = 2 < strong_neighbors = 3)
            _draw_rod(lbl, ph, 2, 50, 42, 62)
            _draw_rod(lbl, ph, 3, 50, 65, 85)
        labs_c.append(lbl)
        phs_c.append(ph)

    res_c = track_founder(labs_c, 60.0, 55.0, phase_seq=phs_c)
    assert res_c.decision == "division"
    assert res_c.event_frame == 5


def test_ghost_lysis_field_burst_veto_preserves_single_cell_lysis():
    shape = (200, 240)
    ghost_cfg = TrackerConfig(enable_ghost_lysis=True)
    coords = {
        "c1": (35.0, 45.0),
        "c2": (35.0, 145.0),
        "c3": (100.0, 95.0),
        "c4": (165.0, 45.0),
        "c5": (165.0, 145.0),
    }

    # Case A: Synchronized field-wide disappearance of all 5 founders at f=4..9 -> burst veto blocks ghost_lysis!
    labs_burst, phs_burst = [], []
    for f in range(11):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=500 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        if f < 4:
            for idx, (cy, cx) in enumerate(coords.values(), start=1):
                _draw_rod(lbl, ph, idx, int(cy), int(cx) - 10, int(cx) + 10)
        labs_burst.append(lbl)
        phs_burst.append(ph)

    res_burst = track_field(labs_burst, coords, phase_seq=phs_burst, cfg=ghost_cfg)
    assert all(r.decision == "lost" and r.tracking_end_reason == "missing" for r in res_burst.values())

    # Case B: Single-cell lysis (only c3 vanishes at f=4..9 while 4 others stay intact) -> c3 IS ghost_lysis!
    labs_single, phs_single = [], []
    for f in range(11):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=550 + f)
        lbl = np.zeros(shape, dtype=np.int32)
        for idx, (fid, (cy, cx)) in enumerate(coords.items(), start=1):
            if fid == "c3" and f >= 4:
                continue
            _draw_rod(lbl, ph, idx, int(cy), int(cx) - 10, int(cx) + 10)
        labs_single.append(lbl)
        phs_single.append(ph)

    res_single = track_field(labs_single, coords, phase_seq=phs_single, cfg=ghost_cfg)
    assert res_single["c3"].decision == "ghost_lysis"
    assert res_single["c3"].event_frame == 4
    for fid in ("c1", "c2", "c4", "c5"):
        assert res_single[fid].decision == "no_division"

    # Under default config (enable_ghost_lysis=False), c3 resolves cleanly as lost (missing)
    res_default = track_field(labs_single, coords, phase_seq=phs_single)
    assert res_default["c3"].decision == "lost"
    assert res_default["c3"].tracking_end_reason == "missing"


def test_group_frame0_founders_partitions_singlets_doublets_clusters_edge_ripples():
    shape = (200, 240)
    ph = _make_bg(shape, val=2000.0, noise=5.0, seed=600)
    lbl = np.zeros(shape, dtype=np.int32)

    # 1: Isolated singlet
    _draw_rod(lbl, ph, 1, 50, 40, 60)
    # 2 & 3: Touching doublet pair (2 px gap <= isolation_px=5)
    _draw_rod(lbl, ph, 2, 100, 50, 70)
    _draw_rod(lbl, ph, 3, 100, 73, 93)
    # 4, 5, 6: 3-cell cluster (excluded)
    _draw_rod(lbl, ph, 4, 150, 50, 70)
    _draw_rod(lbl, ph, 5, 150, 73, 93)
    _draw_rod(lbl, ph, 6, 150, 96, 116)
    # 7: Edge cell (within 10 px of border)
    _draw_rod(lbl, ph, 7, 5, 150, 170, half_w=3)
    # 8: Bright background ripple (filtered by phase darkness)
    lbl[40:50, 160:185] = 8
    ph[40:50, 160:185] = 1980.0

    tracked, excluded = group_frame0_founders(lbl, ph, isolation_px=5, edge_margin_px=10, include_doublets=True)
    assert len(tracked) == 2
    singlet = next(t for t in tracked if not t["is_doublet"])
    doublet = next(t for t in tracked if t["is_doublet"])
    assert singlet["label_ids"] == [1]
    assert singlet["initial_count"] == 1
    assert doublet["label_ids"] == [2, 3]
    assert doublet["initial_count"] == 2
    assert len(doublet["seeds"]) == 2

    reasons = {e["reason"]: e for e in excluded}
    assert set(reasons.keys()) == {"edge", "cluster", "not_phase_dark"}
    assert reasons["cluster"]["label_ids"] == [4, 5, 6]
    assert reasons["edge"]["label_ids"] == [7]
    assert reasons["not_phase_dark"]["label_ids"] == [8]

    # When include_doublets=False, the doublet moves to excluded with reason 'not_isolated'
    tracked_no_d, excluded_no_d = group_frame0_founders(
        lbl, ph, isolation_px=5, edge_margin_px=10, include_doublets=False
    )
    assert len(tracked_no_d) == 1
    assert any(e["reason"] == "not_isolated" and e["label_ids"] == [2, 3] for e in excluded_no_d)


def test_paired_doublet_tracking_dividing_and_static_self_contact_immunity():
    shape = (160, 200)

    # Doublet A (y=50): 2 touching cells; right half grows & divides into 2 -> 3 total cells at f=4
    # Doublet B (y=115): 2 touching non-dividing cells that transiently merge into 1 mask on f=3..4
    #                    (must NOT falsely die to self-contact; ends as no_division)
    labs, phs = [], []
    for f in range(8):
        ph = _make_bg(shape, val=2000.0, noise=5.0, seed=700 + f)
        lbl = np.zeros(shape, dtype=np.int32)

        # Doublet A
        _draw_rod(lbl, ph, 1, 50, 40, 58)
        if f < 4:
            _draw_rod(lbl, ph, 2, 50, 60, 78 + f * 3)
        else:
            _draw_rod(lbl, ph, 2, 50, 60, 76)
            _draw_rod(lbl, ph, 3, 50, 78, 96)

        # Doublet B
        if f in (3, 4):
            # Single merged Omnipose mask spanning both halves of the doublet
            _draw_rod(lbl, ph, 10, 115, 40, 80)
        else:
            _draw_rod(lbl, ph, 10, 115, 40, 59)
            _draw_rod(lbl, ph, 11, 115, 61, 80)

        labs.append(lbl)
        phs.append(ph)

    res = track_field(
        labs,
        {
            "dbl_div": [(50.0, 49.0), (50.0, 69.0)],
            "dbl_static": [(115.0, 49.0), (115.0, 70.0)],
        },
        phase_seq=phs,
    )

    r_div = res["dbl_div"]
    assert r_div.decision == "division"
    assert r_div.event_frame == 4
    assert r_div.is_doublet is True
    assert r_div.initial_count == 2
    assert "frame0_doublet_pair" in r_div.flags
    assert r_div.frame_labels[0] == [1, 2]

    r_stat = res["dbl_static"]
    assert r_stat.decision == "no_division"
    assert r_stat.is_doublet is True
    assert r_stat.initial_count == 2
    assert "frame0_doublet_pair" in r_stat.flags
    assert r_stat.last_identity_frame == 7





def test_merge_small_labels_rejoins_tip_and_drops_disconnected_speck():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[4:9, 3:12] = 8
    labels[4:9, 12:14] = 5
    labels[16, 16] = 8  # disconnected speck even though the raw ID is reused
    clean = merge_small_labels(labels, 25)
    assert np.all(clean[4:9, 3:14] == 8)
    assert np.count_nonzero(clean) == 55
    assert labels[16, 16] == 8


@pytest.mark.parametrize(("minimum", "decision"), [(1, "division"), (25, "no_division")])
def test_raw_small_fragment_cannot_confirm_division(minimum, decision):
    first = np.zeros((64, 64), dtype=np.int32)
    first[28:33, 22:32] = 1
    split = first.copy()
    split[28:33, 19:31] = 1
    split[28:33, 31:35] = 2
    result = track_founder([first, split, split], 30, 27, cfg=TrackerConfig(min_cell_area_px=minimum))
    assert result.decision == decision


def test_focus_metadata_across_preflight_and_direct_step():
    image, labels = _focus_field(8)
    sharp, blurred = _exposure(image), _exposure(image, blur=3)
    tracker = _focus_tracker(labels, sharp, focus_drop_ratio=0.6)
    assert not tracker.check_focus_and_shift(1, blurred)[0]
    tracker.pause_defocused(1)
    tracker.step(2, labels, phase_image=sharp)
    tracker.step(3, labels, phase_image=blurred)
    assert tracker.defocused_frames == [1, 3]
    assert tracker.focus_scores == pytest.approx({0: 1, 1: tracker.focus_scores[3], 2: 1, 3: tracker.focus_scores[1]})
    assert tracker.focus_scores[1] < 0.6
    result = tracker.finish(3)["F"]
    assert result.contains_defocus_pause
    assert result.tracking_end_reason == "defocus_truncated"
    assert tracker.focus.check_focus(4, blurred) and tracker.focus.focus_status[4] == "not_assessable"


def test_runner_loads_pretrained_model(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    weights = tmp_path / "fine_tuned"
    with pytest.raises(ValueError, match="model file"):
        FastOmniposeRunner(pretrained_model=weights)
    weights.touch()
    constructor = Mock()
    omni = ModuleType("omnipose")
    omni.core = ModuleType("omnipose.core")
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "omnipose", omni)
    monkeypatch.setitem(sys.modules, "omnipose.core", omni.core)
    monkeypatch.setitem(sys.modules, "cellpose_omni", SimpleNamespace(
        models=SimpleNamespace(CellposeModel=constructor), transforms=object()))
    FastOmniposeRunner(gpu=False, pretrained_model=weights).load_model()
    # Without model_type, cellpose_omni needs the bact_phase_omni architecture spelled out (H4).
    constructor.assert_called_once_with(gpu=False, pretrained_model=str(weights), omni=True,
                                        nclasses=3, nchan=2, dim=2, net_avg=False)


def test_onboarding_focus_timeline_after_tracking_finishes(tmp_path):
    import json
    import tifffile
    from microscopy.onboarding import run_onboarding

    raw = tmp_path / "raw"
    pos = raw / "Pos0"
    pos.mkdir(parents=True)
    masks = tmp_path / "masks"
    masks.mkdir()
    sharp = _make_bg((48, 48)).astype(np.uint16)
    planes = [sharp, np.full_like(sharp, 2000), sharp]
    for idx, plane in enumerate(planes):
        tifffile.imwrite(pos / f"img_{idx:09d}_Phase_000.tif", plane)
    np.save(masks / "Pos0.npy", np.zeros((3, 48, 48), np.int32))
    out = tmp_path / "out"
    manifest = run_onboarding(raw, out, presets=["founder_v2", "raw_viewer"],
                              masks_dir=masks, min_cell_area_px=29)
    assert manifest["min_cell_area_px"] == 29
    for preset in manifest["presets"]:
        data = json.loads((out / f"cache_{preset}" / "0" / "tracking.json").read_bytes())
        assert data["records"] == []
        # No cells to measure focus at, so the blank frame is not called defocused either.
        assert data["defocused_frames"] == []
        assert data["focus_scores"] == [None] * 3
        assert data["focus_status"] == ["not_assessable"] * 3
        assert data["min_cell_area_px"] == 29

@pytest.mark.parametrize(("threshold", "remaining_area"), [(25, 27), (28, 0)])
def test_small_neighbors_accumulate_before_final_cutoff(threshold, remaining_area):
    labels = np.zeros((9, 12), dtype=np.int32)
    labels[3:6, 1:4] = 1
    labels[3:6, 4:7] = 2
    labels[3:6, 7:10] = 3
    cleaned = merge_small_labels(labels, threshold)
    assert np.count_nonzero(cleaned) == remaining_area
    assert len(np.unique(cleaned[cleaned > 0])) <= 1


def test_merge_small_labels_keeps_diagonally_connected_cell_intact():
    labels = np.zeros((16, 16), dtype=np.int32)
    # One 32 px cell whose two halves (16 px each) touch only at a corner.
    labels[2:6, 2:6] = 1
    labels[6:10, 6:10] = 1
    # 4-connected splitting would drop the upper half and give the lower half to this neighbor.
    labels[6:12, 10:16] = 2
    np.testing.assert_array_equal(merge_small_labels(labels, 25), labels)


def test_merge_small_labels_diagonal_contact_and_isolated_opt_out():
    labels = np.zeros((14, 14), dtype=np.int32)
    labels[2:8, 2:8] = 1
    labels[8:10, 8:10] = 2  # A small fragment touching cell 1 only diagonally joins it.
    labels[12, 12] = 3  # Touches nothing: segmentation noise.
    merged = merge_small_labels(labels, 25)
    assert np.all(merged[8:10, 8:10] == 1) and merged[12, 12] == 0
    kept = merge_small_labels(labels, 25, drop_isolated=False)
    assert np.all(kept[8:10, 8:10] == 1) and kept[12, 12] == 3
    assert merge_small_labels(labels, 0) is labels


def test_onboarding_masks_dir_skips_merging_unless_cutoff_requested(tmp_path, monkeypatch):
    import json
    import tifffile
    from microscopy import onboarding

    raw = tmp_path / "raw"
    pos = raw / "Pos0"
    pos.mkdir(parents=True)
    sharp = _make_bg((48, 48)).astype(np.uint16)
    masks = tmp_path / "masks"
    masks.mkdir()
    stack = np.zeros((3, 48, 48), np.int32)
    stack[:, 10:20, 10:20] = 1
    stack[:, 10:12, 20:22] = 2  # A 4 px fragment the user's segmentation kept on purpose.
    sharp[stack[0] > 0] = 1000
    for idx in range(3):
        tifffile.imwrite(pos / f"img_{idx:09d}_Phase_000.tif", sharp)
    np.save(masks / "Pos0.npy", stack)

    cutoffs = []
    real_merge = onboarding.merge_small_labels

    def recording_merge(labels, minimum, **kwargs):
        cutoffs.append(minimum)
        return real_merge(labels, minimum, **kwargs)

    monkeypatch.setattr(onboarding, "merge_small_labels", recording_merge)

    def run(name, **kwargs):
        cutoffs.clear()
        out = tmp_path / name
        manifest = onboarding.run_onboarding(raw, out, presets=["founder_v2"], **kwargs)
        tracking = json.loads((out / "cache" / "0" / "tracking.json").read_bytes())
        saved = json.loads((out / "onboarding_manifest.json").read_bytes())
        assert saved["min_cell_area_px"] == manifest["min_cell_area_px"]
        return manifest, tracking

    manifest, tracking = run("supplied", masks_dir=masks)
    assert (manifest["min_cell_area_px"], manifest["min_cell_area_px_requested"],
            manifest["min_cell_area_px_source"]) == (0, None, "disabled_for_masks_dir")
    assert manifest["results"]["founder_v2"]["min_cell_area_px"] == 0
    assert (tracking["min_cell_area_px"], tracking["min_cell_area_px_source"]) == (0, "disabled_for_masks_dir")
    assert cutoffs and set(cutoffs) == {0}

    manifest, tracking = run("explicit", masks_dir=masks, min_cell_area_px=29)
    assert (manifest["min_cell_area_px"], manifest["min_cell_area_px_requested"],
            manifest["min_cell_area_px_source"]) == (29, 29, "explicit")
    assert tracking["min_cell_area_px"] == 29 and set(cutoffs) == {29}

    manifest, tracking = run("threshold", use_omnipose=False, allow_threshold_fallback=True)
    assert (manifest["min_cell_area_px"], manifest["min_cell_area_px_source"]) == (
        TrackerConfig.min_cell_area_px, "default")
    assert set(cutoffs) == {TrackerConfig.min_cell_area_px}


def test_bright_object_beside_a_dividing_cell_does_not_track_that_cell():
    """The pipeline seeds founders by label ID, so one division is never reported for two founders."""
    from microscopy.founder_tracker import FounderV2Events

    labels, phases = [], []
    for f in range(8):
        lab, ph = np.zeros((128, 160), np.int32), _make_bg(noise=5.0, seed=400 + f)
        if f < 4:
            _draw_rod(lab, ph, 1, 60, 40, 60 + 4 * f, halo=None)
        else:
            _draw_rod(lab, ph, 1, 60, 38, 57, halo=None)
            _draw_rod(lab, ph, 3, 60, 60, 79, halo=None)
        _draw_rod(lab, ph, 2, 68, 44, 56, half_w=2, cell_phase=2300.0, halo=None)  # not phase dark
        labels.append(lab)
        phases.append(ph)

    backend = FounderV2Events({"persist": 2}, project_root=".", field="1", cfg={"structure_channel": "phase"})
    tracker = FieldTracker(labels[0], {"cell": 1, "bright": np.int32(2), "absent": 9}, phase0=phases[0],
                           cfg=backend.tcfg)
    for f in range(1, 8):
        tracker.step(f, labels[f], phase_image=phases[f])
    results = tracker.finish(7)
    assert (results["cell"].decision, results["cell"].upper_frame) == ("division", 4)
    assert results["bright"].decision == results["absent"].decision == "not_segmented"

    # The pipeline backend passes the label of each founder's own first-frame object.
    class Images:
        frames = {("1", 0, "phase")}

    import microscopy.images
    import microscopy.storage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(microscopy.storage, "Project", lambda root: Images())
        patch.setattr(microscopy.images, "read_frame", lambda project, field, frame, channel: phases[frame])
        nodes = [{"id": f"o{i}", "label": i, "y": y, "x": 50.0} for i, y in [(1, 60.0), (2, 68.0)]]
        founders = [{"id": n["id"], "observation_id": n["id"]} for n in nodes]
        backend.start(0, labels[0], nodes, founders)
        assert backend.tracker.active_ids() == ["o1"]
        events = backend.finish(0)
    assert events["o2"]["decision"] == "not_segmented" and events["o2"]["observation_ids"] == ["o2"]


def _growing_founder(start, *, frames=16, birth_area=300, doubling=8, grow=True, split_from=None, noise=0.0, seed=0):
    """Label stack of one 12 px wide cell; it splits at twice the birth area, or from ``split_from`` on.

    Returns ``(labels, first frame drawn as two cells)``.
    """
    rng = np.random.default_rng(seed)
    stack, first_split = [], None
    for f in range(frames):
        area = birth_area * start * (2 ** (f / doubling) if grow else 1) * (1 + noise * rng.normal())
        length = area / 12
        labels = np.zeros((120, 200), dtype=np.int32)
        spans = [(100, length, 1)]
        if f and ((grow and area >= 2 * birth_area * 0.999) or (split_from is not None and f >= split_from)):
            first_split = f if first_split is None else first_split
            spans = [(100 - length / 4 - 1, length / 2 - 1, 1), (100 + length / 4 + 1, length / 2 - 1, 2)]
        for centre, size, label in spans:
            labels[54:67, int(np.ceil(centre - size / 2)):int(centre + size / 2) + 1] = label
        stack.append(labels)
    return stack, first_split


@pytest.mark.parametrize(("start", "backdated"), [
    (1.0, False), (1.2, False), (1.4, False), (1.5, False), (1.7, True), (1.9, True)])
def test_division_is_dated_to_the_first_two_daughter_frame(start, backdated):
    labels, split = _growing_founder(start)
    result = track_founder(labels, 60, 100)
    assert result.decision == "division"
    assert (result.lower_frame, result.upper_frame, result.event_frame) == (split - 1, split, split)
    assert ("division_backdated" in result.flags) is backdated
    assert result.to_dict()["flags"] == result.flags


def test_oversegmented_cell_that_does_not_grow_never_divides():
    for seed in range(40):
        labels, _ = _growing_founder(1.5, grow=False, frames=30, split_from=3, noise=0.08, seed=seed)
        result = track_founder(labels, 60, 100)
        assert result.decision == "no_division", seed
        assert "division_backdated" not in result.flags


def test_backdating_stops_at_a_single_cell_frame():
    # A one-frame false split at frame 2 is separated from the real division by single-cell frames.
    labels, split = _growing_founder(1.0)
    labels[2] = _growing_founder(1.0, split_from=2)[0][2]
    result = track_founder(labels, 60, 100)
    assert (result.lower_frame, result.upper_frame) == (split - 1, split)
    assert "division_backdated" not in result.flags


def test_backdated_lower_bound_is_the_last_observed_single_cell_frame():
    # The cell is not segmented on frame 2, so the split may have happened on frame 2 or 3.
    labels, _ = _growing_founder(1.7, split_from=3)
    labels[1], labels[2] = _growing_founder(1.7, grow=False)[0][1], np.zeros_like(labels[2])
    result = track_founder(labels, 60, 100)
    assert (result.decision, result.lower_frame, result.upper_frame) == ("division", 1, 3)
    assert "division_backdated" in result.flags and result.contains_gap


@pytest.mark.parametrize("problem", ["defocus", "missing_node", "delayed", None])
def test_founder_adapter_checks_observation_window(monkeypatch, tmp_path, problem):
    from microscopy.founder_tracker import FounderV2Events

    monkeypatch.setattr("microscopy.storage.Project", lambda root: None)
    events = FounderV2Events(project_root=tmp_path, field="p", cfg={"structure_channel": "phase"})
    labels = np.zeros((90, 90), dtype=np.int32)
    labels[40:48, 20:55] = 1
    events.start(4, labels, [{"id": "a", "label": 1}],
                 [{"id": "f", "observation_id": "a", "delayed_start": problem == "delayed"}])
    if problem == "defocus":
        events.skip(5)
    else:
        events.update(5, labels, [] if problem == "missing_node" else [{"id": "mid", "label": 1}])
    events.update(6, labels, [{"id": "b", "label": 1}])
    event = events.finish(6)["f"]
    assert event["decision"] == ("lost" if problem else "no_division")
    assert event["contains_gap"] == bool(problem)
    assert event["contains_defocus_pause"] == (problem == "defocus")
    if problem in {"defocus", "missing_node"}:
        assert event["observation_ids"] == ["a", "b"]
        assert (event["lower_frame"], event["upper_frame"]) == (4, 5)
