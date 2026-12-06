"""Registration and identity boundaries with known native-coordinate ground truth."""
import numpy as np
import pytest
from scipy import ndimage

from microscopy.founder_tracker import FieldTracker, estimate_frame_shift, track_field


def test_large_clipped_translation_and_unknown():
    texture = np.random.default_rng(9).normal(size=(512, 768)).astype("f4")
    moved = ndimage.shift(texture, (14.25, -250), order=1, mode="constant")
    reg = estimate_frame_shift(texture, moved, reference_frame=12)
    assert reg.reference_frame == 12 and reg.tile_support >= 3
    assert reg.accepted == pytest.approx((-14.25, 250), abs=1)
    assert reg.confidence == "low"
    assert estimate_frame_shift(texture, np.ones_like(texture)).accepted is None


def test_first_frame_needs_review_when_sharper_neighbors_agree():
    sharp = np.random.default_rng(2).normal(2000, 30, (96, 96)).astype("f4")
    labels = np.zeros(sharp.shape, "i4")
    labels[36:43, 36:43] = 1
    phases = [ndimage.gaussian_filter(sharp, 3), sharp, sharp]
    result = track_field([labels]*3, {"F": (39,39)}, phase_seq=phases, dark_filter_applied=True)["F"]
    assert result.tracking_end_reason == "initial_defocus"
    assert result.frame_labels == {}


@pytest.mark.parametrize("misses", [5, 6])
def test_unique_size_compatible_reacquisition_window(misses):
    labels = np.zeros((96, 96), "i4")
    labels[36:43, 36:43] = 1
    tracker = FieldTracker(labels, {"F": (39,39)})
    for frame in range(1, misses+1):
        tracker.step(frame, labels*0)
    moved = np.roll(labels, 8, axis=1)
    tracker.step(misses+1, moved)
    result = tracker.finish(misses+1)["F"]
    if misses == 5:
        assert result.frame_labels[6] == [1]
        assert "gap_bridge_review:1-5" in result.flags
    else:
        assert result.tracking_end_reason == "missing" and 7 not in result.frame_labels


def test_unclaimed_pieces_after_a_gap_stay_with_the_founder_for_review():
    labels = np.zeros((80,80), "i4")
    labels[36:43, 36:43] = 1
    tracker = FieldTracker(labels, {"F": (39,39)})
    tracker.step(1, labels*0)
    split = np.roll(labels, -4, axis=1) + 2*np.roll(labels, 4, axis=1)
    tracker.step(2, split)
    result = tracker.finish(2)["F"]
    assert result.frame_labels[2] == [1, 2]
    assert result.decision != "division"
    assert "possible_gap_division_review" in result.flags


def test_competing_parents_cannot_claim_one_reappearing_label():
    labels = np.zeros((80, 80), "i4")
    labels[37:43, 32:38] = 1
    labels[37:43, 44:50] = 2
    tracker = FieldTracker(labels, {"A": (40, 35), "B": (40, 47)})
    tracker.step(1, labels * 0)
    merged = np.zeros_like(labels)
    merged[37:43, 38:44] = 1
    tracker.step(2, merged)
    assert all(2 not in r.frame_labels for r in tracker.finish(2).values())


def test_classical_link_transforms_both_pixels_and_centroids():
    from microscopy.adapters.classical import CentroidTracker, OverlapTracker

    labels = np.zeros((40, 90), "i4")
    labels[10:15, 10:15] = 1
    moved = np.roll(labels, 40, axis=1)
    parent = {"id": "a", "x": 12, "y": 12, "area_px": 25, "label": 1}
    child = {**parent, "id": "b", "x": 52, "bbox": [50, 10, 55, 15]}
    for adapter in (OverlapTracker(), CentroidTracker()):
        assert adapter.link([parent], [child], previous_labels=labels, current_labels=moved,
                            parameters={"current_to_previous_yx": [0, -40]}) == [("a", "b")]
    assert parent["x"] == 12 and labels[12, 12] == 1 and moved[12, 52] == 1
