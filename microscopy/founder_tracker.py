"""Vectorized, physically grounded founder-event tracker.

Tracks individual bacterial founders across phase-contrast (and optional
propidium iodide / YFP fluorescence) time-lapse stacks without per-frame
colony-wide object graphs. Key mechanisms:

1. **Stage-drift estimation** via 2x-binned central ``phase_cross_correlation``,
   gated by correlation error and maximum jump to reject corrupted frames.
2. **Phase-darkness label filter** removing Omnipose background-ripple
   hallucinations (labels whose median phase / frame background median exceeds
   ``dark_ratio_max``, default ``0.85``, i.e. refractility ``r > -0.15``).
3. **Focus score** measured at the cells and compared with each cell's own recent
   sharpness (:class:`FocusMonitor`). Scores are recorded for every frame; pausing
   on them is off (``focus_drop_ratio=0``) until a threshold is calibrated on real
   frames. When enabled, defocused frames pause tracking without burning ``max_gap``.
4. **Dynamic-bbox Voronoi-constrained tracking** (``slide=4``, ``through=True``,
   ``max_gap=5``, ``growth=1.4``, ``frac=0.2``, ``persist=2``) with
   single-frame transient contact merge splitting via prior-footprint EDT.
5. **Physically grounded fate calling**:
   - ``division``: confirmed ``>= 2`` daughters for ``persist`` frames after
     reaching ``growth * area0``. Growth only confirms the call: the division is
     dated to the first frame of the unbroken two-daughter run, and the flag
     ``division_backdated`` marks calls whose run began before the growth was reached.
   - ``pi_positive_death``: in-track PI surge above background noise floor
     sustained for ``pi_streak`` frames (safe against healthy cells with
     decaying elevated frame-0 PI), plus persistent high-level baseline dead
     cells that never decay or grow.
   - ``no_division``: intact single-cell (or paired doublet) lineage followed to
     the end of the recording, annotated with ``growth_ratio``,
     ``elongation_ratio``, and observational ``pi_status``.
   - ``lost``: ``contact``, ``engulfed``, ``edge``, ``missing``,
     ``incomplete_window``, or ``defocus_truncated``.
   - ``ghost_lysis`` (opt-in via ``enable_ghost_lysis=True``): abrupt
     phase-neutral/bright transition on loss with empty surroundings.
6. **Frame-0 founder grouping, paired doublets & debris scoring**:
   :func:`group_frame0_founders` separates isolated singlets, touching 2-cell
   doublet pairs (tracked jointly with ``initial_count=2``, ``is_doublet=True``,
   and flag ``"frame0_doublet_pair"`` so downstream analysis can optionally
   include or filter them), and excluded objects (edge, multi-cell clusters,
   non-phase-dark ripples) with explicit exclusion reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as connected_labels, regionprops
from skimage.registration import phase_cross_correlation

from microscopy.colony import _solidity
from microscopy.events import first_observation_gap


@dataclass
class TrackerConfig:
    """Configuration for :class:`FieldTracker` and helper utilities."""

    # Voronoi-constrained lineage tracking
    slide: int = 4
    growth: float = 1.4
    frac: float = 0.2
    persist: int = 2
    max_gap: int = 5
    through: bool = True
    b_contact: float = 0.25
    split_transient_contact: bool = True
    split_ignore_invader_area_frac: float = 0.85
    pad: int = 48
    max_lost_dist_px: int = 6

    # Early colony-encroachment ('engulfed') detection
    enable_engulfment_check: bool = True
    encroach_min_frame: int = 3
    encroach_near_pad: int = 10
    encroach_touch_px: int = 2
    encroach_min_neighbors: int = 2
    encroach_touch_min: float = 0.26
    encroach_touch_delta: float = 0.20
    encroach_near_min: float = 0.26
    encroach_near_delta: float = 0.18
    encroach_persist: int = 2
    encroach_growth_exempt: float = 1.5
    encroach_strong_neighbors: int = 3
    encroach_strong_touch: float = 0.32
    encroach_strong_near: float = 0.32
    encroach_strong_persist: int = 2
    encroach_jump_ratio: float = 1.6

    # Phase-darkness ripple filter (cell_median / bg_median <= 0.85 <=> r <= -0.15)
    dark_ratio_max: float = 0.85

    # Stage-drift estimation (2x-binned central phase_cross_correlation)
    drift_bin: int = 2
    drift_upsample: int = 4
    drift_max_err: float = 0.08
    drift_max_jump: float = 30.0

    # Focus quality control (see FocusMonitor). A frame whose score falls below focus_drop_ratio pauses
    # tracking; 0 never pauses and only records scores.
    focus_drop_ratio: float = 0.0
    focus_baseline_frames: int = 5
    focus_min_cells: int = 5

    # Observational PI trajectory & epistemic annotation (non-circular by default:
    # PI does NOT terminate tracking unless terminate_on_pi=True)
    terminate_on_pi: bool = False
    pi_abs_min: float = 100.0
    pi_noise_mult: float = 6.0
    pi_surge_min: float = 300.0
    pi_streak: int = 2
    pi_high_baseline_min: float = 1000.0
    pi_high_baseline_streak: int = 5
    pi_high_baseline_decay: float = 0.85
    pi_high_baseline_growth: float = 1.2
    pi_probably_dead_max_min: float = 1000.0
    pi_probably_dead_last_min: float = 800.0
    pi_intermediate_min: float = 150.0

    # Anti-shove, field-normalized phase-ghost lysis calling (opt-in; disabled by default)
    enable_ghost_lysis: bool = False
    ghost_delta_r: float = 0.25
    ghost_r_post_min: float = -0.08
    ghost_clear_radius_px: int = 14
    ghost_persist: int = 2
    ghost_dark_ratio: float = 0.78
    ghost_max_dark_px: int = 12
    ghost_bright_ratio: float = 1.15
    ghost_max_bright_px: int = 12
    ghost_min_focus_ratio: float = 0.78
    ghost_max_burst_count: int = 3
    ghost_max_burst_frac: float = 0.25
    ring_inner_px: int = 3
    ring_outer_px: int = 10
    min_ring_pixels: int = 20

    # Frame-0 doublet & debris scoring
    doublet_notch_max: float = 0.78
    doublet_solidity_max: float = 0.89
    doublet_len_z_min: float = 2.0
    doublet_area_z_min: float = 2.0
    debris_area_min: int = 40
    debris_area_z_min: float = -3.0
    min_cell_area_px: int = 25


@dataclass
class FounderResult:
    """Outcome summary for one tracked founder."""

    founder_id: str
    decision: str
    event_frame: int | None
    lower_frame: int
    upper_frame: int
    last_identity_frame: int
    tracking_end_reason: str
    label0: int = 0
    initial_count: int = 1
    is_doublet: bool = False
    area0: int = 0
    max_area: int = 0
    last_area: int = 0
    growth_ratio: float = 1.0
    elongation_ratio: float = 1.0
    pi_0: float | None = None
    pi_max: float | None = None
    pi_last: float | None = None
    pi_surge_max: float | None = None
    pi_surge_frame: int | None = None
    pi_high_frame: int | None = None
    pi_status: str = "no_pi"
    r_0: float | None = None
    r_last: float | None = None
    r_post: float | None = None
    delta_r: float | None = None
    contains_gap: bool = False
    contains_defocus_pause: bool = False
    used_transient_contact_split: bool = False
    flags: list[str] = field(default_factory=list)
    frame0_scores: dict[str, Any] = field(default_factory=dict)
    frame_labels: dict[int, list[int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "founder_id": self.founder_id,
            "decision": self.decision,
            "event_frame": self.event_frame,
            "lower_frame": self.lower_frame,
            "upper_frame": self.upper_frame,
            "last_identity_frame": self.last_identity_frame,
            "tracking_end_reason": self.tracking_end_reason,
            "label0": self.label0,
            "initial_count": self.initial_count,
            "is_doublet": self.is_doublet,
            "area0": self.area0,
            "max_area": self.max_area,
            "last_area": self.last_area,
            "growth_ratio": self.growth_ratio,
            "elongation_ratio": self.elongation_ratio,
            "pi_0": self.pi_0,
            "pi_max": self.pi_max,
            "pi_last": self.pi_last,
            "pi_surge_max": self.pi_surge_max,
            "pi_surge_frame": self.pi_surge_frame,
            "pi_high_frame": self.pi_high_frame,
            "pi_status": self.pi_status,
            "r_0": self.r_0,
            "r_last": self.r_last,
            "r_post": self.r_post,
            "delta_r": self.delta_r,
            "contains_gap": self.contains_gap,
            "contains_defocus_pause": self.contains_defocus_pause,
            "used_transient_contact_split": self.used_transient_contact_split,
            "flags": list(self.flags),
            **{f"f0_{k}": v for k, v in self.frame0_scores.items() if k != "flags"},
        }


def _central_binned(image: np.ndarray, bin_factor: int = 2) -> tuple[np.ndarray, int]:
    """Return central crop (optionally 2x-binned) for fast drift/focus checks."""
    h, w = image.shape[:2]
    if min(h, w) >= 1024:
        sub = image[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4].astype(np.float32)
        if bin_factor > 1:
            bh = (sub.shape[0] // bin_factor) * bin_factor
            bw = (sub.shape[1] // bin_factor) * bin_factor
            sub = sub[:bh, :bw].reshape(bh // bin_factor, bin_factor, bw // bin_factor, bin_factor).mean((1, 3))
            return sub, bin_factor
        return sub, 1
    if min(h, w) >= 64:
        sub = image[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8].astype(np.float32)
        return sub, 1
    return image.astype(np.float32), 1


def estimate_frame_shift(
    prev_phase: np.ndarray,
    curr_phase: np.ndarray,
    cfg: TrackerConfig | None = None,
) -> tuple[float, float, float, bool]:
    """Estimate stage shift ``(dy, dx)`` from ``prev_phase`` to ``curr_phase``.

    Uses 2x-binned central ``phase_cross_correlation`` and gates on both
    ``err <= cfg.drift_max_err`` and ``hypot(dy, dx) <= cfg.drift_max_jump``.
    Note the sign convention: if an object moves by ``(oy, ox)`` in image
    coordinates from ``prev_phase`` to ``curr_phase``, ``dy = -oy, dx = -ox``,
    so a footprint at ``(y, x)`` in ``prev`` is at ``(y - dy, x - dx)`` in ``curr``.

    Returns:
        ``(dy, dx, err, accepted)``. When ``accepted`` is ``False``,
        ``dy`` and ``dx`` are reset to ``0.0``.
    """
    cfg = cfg or TrackerConfig()
    a, scale = _central_binned(prev_phase, cfg.drift_bin)
    b, _ = _central_binned(curr_phase, cfg.drift_bin)
    if a.shape != b.shape or a.size == 0 or float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return 0.0, 0.0, 1.0, False
    shift, err, _ = phase_cross_correlation(a, b, upsample_factor=cfg.drift_upsample, normalization=None)
    dy = float(scale * shift[0])
    dx = float(scale * shift[1])
    err_f = float(err) if np.isfinite(err) else 1.0
    if err_f <= cfg.drift_max_err and float(np.hypot(dy, dx)) <= cfg.drift_max_jump:
        return dy, dx, err_f, True
    return 0.0, 0.0, err_f, False


def compute_focus_score(phase_image: np.ndarray) -> float:
    """Whole-frame sharpness: median absolute Laplacian over the background median.

    Not used for tracking. It mostly measures camera noise in the background, so it hardly reacts to blur
    in sparse fields and drops when the noise does. The Position Viewer uses it for caches that recorded no
    focus scores, where no cell masks are available. Tracking uses :func:`cell_sharpness`.
    """
    h, w = phase_image.shape[:2]
    if h >= 1024 and w >= 1024:
        sub = phase_image[h // 4 : (3 * h) // 4 : 2, w // 4 : (3 * w) // 4 : 2].astype(np.float32)
    else:
        sub = phase_image.astype(np.float32)
    bg_med = float(np.median(sub))
    if bg_med <= 1e-6:
        lo, hi = np.percentile(sub, [1.0, 99.0])
        bg_med = max(float(hi - lo), 1.0)
    return float(np.median(np.abs(ndi.laplace(sub / bg_med))))


def cell_sharpness(
    phase_image: np.ndarray, labels: np.ndarray, dark_ratio_max: float = TrackerConfig.dark_ratio_max,
) -> dict[int, float]:
    """Edge sharpness of every labelled cell, by label; empty when too little background is visible.

    A cell scores the 90th percentile of the smoothed (sigma 1.5 px) gradient inside its mask dilated by
    5 px, minus the same percentile in empty background, over the background median. Empty background is
    more than 15 px from any label and any phase-dark pixel, because labels may cover only tracked cells.
    """
    image = phase_image.astype(np.float32)
    smooth = ndi.gaussian_filter(image, 1.5)
    dy, dx = np.gradient(smooth)
    occupied = (labels > 0) | (smooth < dark_ratio_max * fast_bg_median(image, labels=labels))
    empty = ndi.maximum_filter(occupied.view(np.uint8), 31) == 0
    if np.count_nonzero(empty) < 500:
        return {}
    ys, xs = np.nonzero(empty[::2, ::2])  # A quarter of the background gives the same percentiles.
    ys, xs = 2 * ys, 2 * xs
    background = float(np.median(image[ys, xs]))
    if background <= 0:
        return {}
    noise = float(np.percentile(np.hypot(dy[ys, xs], dx[ys, xs]), 90))
    near = np.where(labels > 0, labels, ndi.maximum_filter(labels, 11))
    inside = near > 0
    owners, values = near[inside], np.hypot(dy[inside], dx[inside])
    order = np.argsort(owners, kind="stable")
    ids, starts = np.unique(owners[order], return_index=True)
    return {int(i): (float(np.percentile(v, 90)) - noise) / background
            for i, v in zip(ids, np.split(values[order], starts[1:]))}


def _shift_labels(labels: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Move labels by the estimated drift: a pixel at ``(y, x)`` goes to ``(y - dy, x - dx)``."""
    iy, ix = int(round(dy)), int(round(dx))
    if iy == 0 and ix == 0:
        return labels
    height, width = labels.shape
    out = np.zeros_like(labels)
    if abs(iy) < height and abs(ix) < width:
        out[max(0, -iy):min(height, height - iy), max(0, -ix):min(width, width - ix)] = (
            labels[max(0, iy):min(height, height + iy), max(0, ix):min(width, width + ix)]
        )
    return out


def merge_small_labels(labels: np.ndarray, min_area_px: int, *, drop_isolated: bool = True) -> np.ndarray:
    """Merge subthreshold label fragments into the neighbor they touch most.

    Fragments are 8-connected pieces of one label, so pixels of one bacterium that touch only
    diagonally stay together. A fragment joins the touching cell with the longest shared edge
    (diagonal contact counts when no edge is shared). Fragments touching no cell are segmentation
    noise and are removed, unless ``drop_isolated=False`` keeps them.
    """
    if min_area_px <= 1:
        return labels
    components = connected_labels(labels, background=0, connectivity=2)
    areas = np.bincount(components.ravel())
    small = np.flatnonzero((areas[1:] > 0) & (areas[1:] < min_area_px)) + 1
    if not small.size:
        return labels
    boxes = ndi.find_objects(components)
    # Work in compact component IDs so sparse or disconnected input IDs are safe.
    originals = np.zeros(len(areas), dtype=labels.dtype)
    originals[components] = labels
    height, width = labels.shape
    cross = ndi.generate_binary_structure(2, 1)
    cross[1, 1] = False
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    for cid in small[np.argsort(areas[small], kind="stable")]:
        if areas[cid] >= min_area_px:
            continue
        ys, xs = boxes[cid - 1]
        y = slice(max(ys.start - 1, 0), min(ys.stop + 1, height))
        x = slice(max(xs.start - 1, 0), min(xs.stop + 1, width))
        patch = components[y, x]
        mask = patch == cid
        edges = ndi.convolve(mask.astype(np.uint8), cross, mode="constant")
        touches = ndi.convolve(mask.astype(np.uint8), ring, mode="constant")
        boundary = (touches > 0) & ~mask & (patch > 0)
        if not boundary.any():
            if drop_isolated:
                patch[mask] = 0
            continue
        neighbors, inverse = np.unique(patch[boundary], return_inverse=True)
        shared = np.bincount(inverse, weights=edges[boundary], minlength=len(neighbors))
        corners = np.bincount(inverse, weights=touches[boundary], minlength=len(neighbors))
        # Prefer an established cell, then the longest edge, any contact, and larger area.
        best = max(range(len(neighbors)), key=lambda i: (
            areas[neighbors[i]] >= min_area_px, shared[i], corners[i], areas[neighbors[i]]
        ))
        target = neighbors[best]
        ty, tx = boxes[target - 1]
        boxes[target - 1] = (slice(min(ys.start, ty.start), max(ys.stop, ty.stop)),
                             slice(min(xs.start, tx.start), max(xs.stop, tx.stop)))
        areas[target] += areas[cid]
        areas[cid] = 0
        patch[mask] = target
    return originals[components]


def fast_bg_median(image: np.ndarray, step: int = 4, *, labels: np.ndarray | None = None) -> float:
    """Sample unlabelled pixels, falling back to the frame median if none exist."""
    h, w = image.shape[:2]
    stride = step if min(h, w) >= step * 16 else 1
    sample = image[::stride, ::stride]
    if labels is not None:
        background = sample[labels[::stride, ::stride] == 0]
        if not background.size and stride > 1:
            background = image[labels == 0]
        if background.size:
            return float(np.median(background))
    return float(np.median(sample))


def filter_phase_dark_labels(
    labels: np.ndarray,
    phase_image: np.ndarray,
    bg_median: float | None = None,
    dark_ratio_max: float = 0.85,
) -> np.ndarray:
    """Zero out non-phase-dark Omnipose labels (e.g. background ripple hallucinations).

    Uses vectorized ``np.bincount`` mean screening followed by exact per-object
    median refinement via ``ndimage.find_objects`` for borderline labels within
    ``+-0.08`` of ``dark_ratio_max``.

    Args:
        labels: 2D integer label image (``0`` = background).
        phase_image: Co-registered 2D phase-contrast intensity image.
        bg_median: Optional precomputed frame background median.
        dark_ratio_max: Maximum allowed ``cell_median / bg_median`` ratio
            (default ``0.85``, equivalent to refractility ``r <= -0.15``).

    Returns:
        Filtered integer label array of the same shape/dtype as ``labels``.
    """
    max_lbl = int(labels.max())
    if max_lbl == 0:
        return labels.copy()
    if bg_median is None:
        bg_median = fast_bg_median(phase_image, labels=labels)
    if bg_median <= 0.0:
        return labels.copy()

    flat_lbl = labels.ravel()
    flat_ph = phase_image.ravel()
    cnts = np.bincount(flat_lbl, minlength=max_lbl + 1)
    sums = np.bincount(flat_lbl, weights=flat_ph, minlength=max_lbl + 1)
    mean_ratios = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0) / bg_median

    lo_band = max(0.0, dark_ratio_max - 0.08)
    hi_band = dark_ratio_max + 0.08

    keep = np.zeros(max_lbl + 1, dtype=bool)
    keep[1:] = (cnts[1:] > 0) & (mean_ratios[1:] <= lo_band)

    borderline = np.flatnonzero((cnts > 0) & (mean_ratios > lo_band) & (mean_ratios <= hi_band))
    borderline = borderline[borderline > 0]
    if borderline.size > 0:
        boxes = ndi.find_objects(labels)
        for lid in borderline:
            box = boxes[int(lid) - 1]
            if box is None:
                continue
            med_ratio = float(np.median(phase_image[box][labels[box] == int(lid)])) / bg_median
            keep[int(lid)] = med_ratio <= dark_ratio_max

    total = int(np.count_nonzero(cnts[1:]))
    dropped = total - int(np.count_nonzero(keep))
    if dropped > total / 2:
        warnings.warn(
            f"Phase-dark filter dropped {dropped}/{total} labels (more than half). "
            "Check the phase background and dark_ratio_max.",
            RuntimeWarning, stacklevel=2,
        )
    out = labels.copy()
    out[~keep[out]] = 0
    return out


def _major_axis_length(mask: np.ndarray) -> float:
    """Fast major-axis length (4 * sqrt(max PCA eigenvalue)) matching regionprops."""
    ys, xs = np.nonzero(mask)
    n = len(ys)
    if n <= 1:
        return float(n)
    yc = ys.astype(np.float64) - float(ys.mean())
    xc = xs.astype(np.float64) - float(xs.mean())
    yy = float(np.dot(yc, yc)) / n
    xx = float(np.dot(xc, xc)) / n
    yx = float(np.dot(yc, xc)) / n
    common = float(np.sqrt((yy - xx) ** 2 + 4.0 * yx * yx))
    lam_max = 0.5 * (yy + xx + common)
    return float(4.0 * np.sqrt(max(lam_max, 0.0)))


def compute_notch_ratio(mask: np.ndarray) -> float:
    """Measure mid-body width constriction along a cell mask's major axis.

    Returns ``min_middle_width / min(left_peak_width, right_peak_width)`` in
    ``(0, 1]``. A value well below ``1.0`` (e.g. ``< 0.78``) indicates a
    deep septum constriction or merged doublet.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) < 12:
        return 1.0
    pts = np.column_stack([ys, xs]).astype(np.float64)
    pts -= pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    proj_maj = pts @ major
    proj_min = pts @ minor
    t_min, t_max = float(proj_maj.min()), float(proj_maj.max())
    length = t_max - t_min
    if length < 8.0:
        return 1.0
    nbins = max(9, int(round(length)))
    edges = np.linspace(t_min, t_max, nbins + 1)
    widths = np.zeros(nbins, dtype=np.float64)
    for b in range(nbins):
        hi_cond = proj_maj <= edges[b + 1] if b == nbins - 1 else proj_maj < edges[b + 1]
        in_b = (proj_maj >= edges[b]) & hi_cond
        cnt = int(in_b.sum())
        if cnt >= 2:
            widths[b] = float(proj_min[in_b].max() - proj_min[in_b].min() + 1.0)
        elif cnt == 1:
            widths[b] = 1.0
    left_slice = widths[max(1, int(0.15 * nbins)) : max(2, int(0.40 * nbins))]
    right_slice = widths[min(nbins - 2, int(0.60 * nbins)) : min(nbins - 1, int(0.85 * nbins))]
    mid_slice = widths[int(0.35 * nbins) : max(int(0.35 * nbins) + 1, int(0.65 * nbins))]
    if not left_slice.size or not right_slice.size or not mid_slice.size:
        return 1.0
    denom = min(float(left_slice.max()), float(right_slice.max()))
    if denom <= 1e-6:
        return 1.0
    return float(min(1.0, float(mid_slice.min()) / denom))


def compute_frame0_population_stats(labels0: np.ndarray) -> dict[str, Any]:
    """Compute field-wide robust area and length statistics at frame 0."""
    boxes = ndi.find_objects(labels0)
    props = regionprops(labels0)
    if not props:
        return {
            "boxes": boxes,
            "props_by_label": {},
            "med_area": 0.0,
            "mad_area": 1.0,
            "med_len": 0.0,
            "mad_len": 1.0,
        }
    areas = np.array([p.area for p in props], dtype=np.float64)
    lens = np.array([p.axis_major_length for p in props], dtype=np.float64)
    med_a = float(np.median(areas))
    mad_a = float(1.4826 * np.median(np.abs(areas - med_a)))
    med_l = float(np.median(lens))
    mad_l = float(1.4826 * np.median(np.abs(lens - med_l)))
    return {
        "boxes": boxes,
        "props_by_label": {int(p.label): p for p in props},
        "med_area": med_a,
        "mad_area": max(mad_a, 1.0),
        "med_len": med_l,
        "mad_len": max(mad_l, 1.0),
    }


def measure_footprint_channels(
    mask: np.ndarray,
    phase_crop: np.ndarray,
    pi_crop: np.ndarray | None = None,
    dark_labels_crop: np.ndarray | None = None,
    bg_phase: float | None = None,
    bg_pi_fallback: float | None = None,
    ring_inner_px: int = 3,
    ring_outer_px: int = 10,
    min_ring_pixels: int = 20,
) -> tuple[float, float | None, float | None, float | None]:
    """Measure phase refractility and net PI intensity on a footprint mask.

    Background PI is estimated strictly on a local annulus
    ``(dilate(mask, ring_outer) & ~dilate(mask, ring_inner)) & (dark_labels == 0)``
    so bright neighbouring cells never contaminate the background reference.

    Returns:
        ``(r_median, pi_net, pi_bg_mad, pi_bg_se)``. PI fields are ``None`` if
        ``pi_crop`` is omitted or ``mask`` is empty.
    """
    n_px = int(mask.sum())
    if n_px == 0:
        return 0.0, None, None, None
    bg_p = float(bg_phase) if bg_phase and bg_phase > 0 else float(np.median(phase_crop))
    r_med = (float(np.median(phase_crop[mask])) - bg_p) / max(bg_p, 1e-6)

    if pi_crop is None:
        return r_med, None, None, None

    inner = ndi.binary_dilation(mask, iterations=ring_inner_px)
    outer = ndi.binary_dilation(mask, iterations=ring_outer_px)
    ring = outer & ~inner
    if dark_labels_crop is not None:
        ring &= dark_labels_crop == 0
    ring_vals = pi_crop[ring]
    if ring_vals.size < min_ring_pixels:
        if dark_labels_crop is not None:
            clean_patch = pi_crop[dark_labels_crop == 0]
            if clean_patch.size >= min_ring_pixels:
                ring_vals = clean_patch
        if ring_vals.size < min_ring_pixels and bg_pi_fallback is not None:
            bg_pi = float(bg_pi_fallback)
            bg_mad = 0.0
            pi_net = float(np.mean(pi_crop[mask])) - bg_pi
            return r_med, pi_net, bg_mad, 0.0
        if ring_vals.size == 0:
            ring_vals = pi_crop.ravel()

    bg_pi = float(np.median(ring_vals))
    bg_mad = float(1.4826 * np.median(np.abs(ring_vals.astype(np.float64) - bg_pi)))
    n_eff = max(1, min(n_px, int(ring_vals.size)))
    bg_se = float(bg_mad / np.sqrt(n_eff))
    pi_net = float(np.mean(pi_crop[mask])) - bg_pi
    return r_med, pi_net, bg_mad, bg_se


def score_frame0_founder(
    labels0: np.ndarray,
    phase0: np.ndarray,
    label_id: int,
    pop_stats: Mapping[str, Any] | None = None,
    yfp0: np.ndarray | None = None,
    bg_phase0: float | None = None,
    cfg: TrackerConfig | None = None,
) -> dict[str, Any]:
    """Compute frame-0 morphology, doublet, debris, and baseline YFP metrics."""
    cfg = cfg or TrackerConfig()
    if pop_stats is None:
        pop_stats = compute_frame0_population_stats(labels0)
    boxes = pop_stats["boxes"]
    prop = pop_stats["props_by_label"].get(int(label_id))
    box = boxes[int(label_id) - 1] if 0 < int(label_id) <= len(boxes) else None
    if prop is None or box is None:
        return {
            "label_id": int(label_id),
            "area0": 0,
            "length_px": 0.0,
            "solidity0": 1.0,
            "notch_ratio": 1.0,
            "touching_neighbour": False,
            "touching_count": 0,
            "length_z": 0.0,
            "area_z": 0.0,
            "refractility0": 0.0,
            "baseline_yfp_net": None,
            "doublet_score": 0.0,
            "is_doublet": False,
            "is_debris": True,
            "flags": ["debris"],
        }

    h, w = labels0.shape
    mask_box = labels0[box] == int(label_id)
    area0 = int(prop.area)
    length_px = float(prop.axis_major_length)
    sol0 = float(prop.solidity)
    notch = compute_notch_ratio(mask_box)

    pad = 12
    y0, y1 = max(0, box[0].start - pad), min(h, box[0].stop + pad)
    x0, x1 = max(0, box[1].start - pad), min(w, box[1].stop + pad)
    sub_lbl = labels0[y0:y1, x0:x1]
    sub_mask = sub_lbl == int(label_id)
    dil2 = ndi.binary_dilation(sub_mask, iterations=2)
    touch_ids = np.unique(sub_lbl[dil2 & (sub_lbl > 0) & (sub_lbl != int(label_id))])
    touch_count = int(touch_ids.size)
    touching = touch_count > 0

    area_z = (area0 - float(pop_stats["med_area"])) / float(pop_stats["mad_area"])
    length_z = (length_px - float(pop_stats["med_len"])) / float(pop_stats["mad_len"])

    if bg_phase0 is None:
        bg_phase0 = fast_bg_median(phase0, labels=labels0)
    r0, yfp_net, _, _ = measure_footprint_channels(
        sub_mask,
        phase0[y0:y1, x0:x1],
        pi_crop=yfp0[y0:y1, x0:x1] if yfp0 is not None else None,
        dark_labels_crop=sub_lbl,
        bg_phase=bg_phase0,
        ring_inner_px=cfg.ring_inner_px,
        ring_outer_px=cfg.ring_outer_px,
        min_ring_pixels=cfg.min_ring_pixels,
    )

    notch_bad = notch < cfg.doublet_notch_max
    sol_bad = sol0 < cfg.doublet_solidity_max
    size_bad = (length_z >= cfg.doublet_len_z_min) and (area_z >= cfg.doublet_area_z_min)

    doublet_score = 0.0
    if notch_bad:
        doublet_score += 0.45
    if sol_bad:
        doublet_score += 0.35
    if touching:
        doublet_score += 0.35
    if size_bad:
        doublet_score += 0.25
    doublet_score = min(1.0, doublet_score)

    is_doublet = bool(touching or (notch_bad and sol_bad) or ((notch_bad or sol_bad) and size_bad))
    is_debris = bool(
        (area0 < cfg.debris_area_min)
        or (area_z < cfg.debris_area_z_min)
        or (r0 > cfg.dark_ratio_max - 1.0)
    )

    flags: list[str] = []
    if touching:
        flags.append("touching_neighbour")
    if is_doublet:
        flags.append("possible_doublet")
    if size_bad and not is_doublet:
        flags.append("elongated_f0")
    if is_debris:
        flags.append("possible_debris")

    return {
        "label_id": int(label_id),
        "area0": area0,
        "length_px": round(length_px, 2),
        "solidity0": round(sol0, 4),
        "notch_ratio": round(notch, 4),
        "touching_neighbour": touching,
        "touching_count": touch_count,
        "length_z": round(float(length_z), 3),
        "area_z": round(float(area_z), 3),
        "refractility0": round(float(r0), 4),
        "baseline_yfp_net": round(float(yfp_net), 2) if yfp_net is not None else None,
        "doublet_score": round(float(doublet_score), 3),
        "is_doublet": is_doublet,
        "is_debris": is_debris,
        "flags": flags,
    }


def _neighborhood_crowding(
    labels: np.ndarray,
    by0: int,
    by1: int,
    bx0: int,
    bx1: int,
    fam_crop: np.ndarray,
    near_pad: int = 10,
    touch_px: int = 2,
) -> tuple[float, float, int]:
    """Return ``(touch_frac, near_frac, n_other_labels)`` around a founder mask."""
    h, w = labels.shape
    ry0, ry1 = max(0, by0 - near_pad), min(h, by1 + near_pad)
    rx0, rx1 = max(0, bx0 - near_pad), min(w, bx1 + near_pad)
    sub_l = labels[ry0:ry1, rx0:rx1]
    sub_m = np.zeros_like(sub_l, dtype=bool)
    sub_m[by0 - ry0 : by1 - ry0, bx0 - rx0 : bx1 - rx0] = fam_crop
    other = (sub_l > 0) & (~sub_m)
    other_px = int(other.sum())
    if other_px == 0:
        return 0.0, 0.0, 0
    non_self = int(sub_l.size - int(fam_crop.sum()))
    near_frac = float(other_px) / max(non_self, 1)
    n_other = int(np.unique(sub_l[other]).size)

    py0, py1 = max(0, by0 - touch_px), min(h, by1 + touch_px)
    px0, px1 = max(0, bx0 - touch_px), min(w, bx1 + touch_px)
    sl2 = labels[py0:py1, px0:px1]
    sm2 = np.zeros_like(sl2, dtype=bool)
    sm2[by0 - py0 : by1 - py0, bx0 - px0 : bx1 - px0] = fam_crop
    dil2 = ndi.binary_dilation(sm2, iterations=touch_px) & (~sm2)
    touch_frac = float((dil2 & (sl2 > 0) & (~sm2)).sum()) / max(int(dil2.sum()), 1)
    return touch_frac, near_frac, n_other


def _first_division(counts: list[tuple[int, int]], persist: int, min_count: int = 2) -> int | None:
    if len(counts) < persist:
        return None
    for i in range(len(counts) - persist + 1):
        if all(n >= min_count for _, n in counts[i : i + persist]):
            return counts[i][0]
    return None


def _normalize_seed_points(spec: Any) -> list[tuple[float, float]]:
    """Normalize a founder seed spec into a list of ``(y, x)`` tuples.

    Accepts either a single ``(y, x)`` coordinate pair (singlet) or a sequence
    of ``(y, x)`` coordinate pairs (e.g. a touching frame-0 doublet pair).
    """
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        a, b = spec[0], spec[1]
        if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
            return [(float(a), float(b))]
    pts: list[tuple[float, float]] = []
    for item in spec:
        pts.append((float(item[0]), float(item[1])))
    return pts


def group_frame0_founders(
    labels0: np.ndarray,
    phase0: np.ndarray | None = None,
    *,
    isolation_px: int = 5,
    edge_margin_px: int = 10,
    include_doublets: bool = True,
    min_area_px: int = 0,
    dark_ratio_max: float = 0.85,
    dark_filter_applied: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition frame-0 objects into tracked founders (singlets + optional doublets) and excluded objects.

    Uses the exact Manhattan dilation radius ``isolation_px`` from
    ``pipeline.py`` to build proximity connected components among phase-dark
    frame-0 labels:
    - Size 1 away from border -> tracked singlet (``initial_count=1``, ``is_doublet=False``).
    - Size 2 away from border -> tracked doublet pair when ``include_doublets=True``
      (``initial_count=2``, ``is_doublet=True``), or excluded as ``not_isolated``
      when ``include_doublets=False``.
    - Size >= 3 -> excluded as ``cluster`` with count detail.
    - Within ``edge_margin_px`` of border -> excluded as ``edge``.
    - Filtered by phase-darkness check -> excluded as ``not_phase_dark``.

    Returns:
        ``(tracked, excluded)`` lists sorted by ``(y, x)`` centroid.
    """
    h, w = labels0.shape[:2]
    raw_boxes = ndi.find_objects(labels0)
    raw_ids = [lid for lid, bx in enumerate(raw_boxes, start=1) if bx is not None]

    if phase0 is not None and not dark_filter_applied:
        l0 = filter_phase_dark_labels(labels0, phase0, dark_ratio_max=dark_ratio_max)
    else:
        l0 = labels0

    dark_boxes = ndi.find_objects(l0)
    dark_ids = {lid for lid, bx in enumerate(dark_boxes, start=1) if bx is not None}

    excluded: list[dict[str, Any]] = []
    kept_dark: list[int] = []
    props_raw: dict[int, tuple[float, float, int, tuple[int, int, int, int]]] = {}

    for lid in raw_ids:
        bx = raw_boxes[lid - 1]
        assert bx is not None
        y0, y1 = int(bx[0].start), int(bx[0].stop)
        x0, x1 = int(bx[1].start), int(bx[1].stop)
        m = labels0[y0:y1, x0:x1] == lid
        ys, xs = np.nonzero(m)
        area = int(ys.size)
        cy = float(ys.mean() + y0) if area else float(0.5 * (y0 + y1))
        cx = float(xs.mean() + x0) if area else float(0.5 * (x0 + x1))
        props_raw[lid] = (cy, cx, area, (y0, y1, x0, x1))

        if area < min_area_px:
            excluded.append(
                {
                    "label_ids": [lid],
                    "y": cy,
                    "x": cx,
                    "area": area,
                    "bbox": (y0, y1, x0, x1),
                    "reason": "too_small",
                    "reason_detail": f"area {area} px < min_area_px ({min_area_px})",
                }
            )
            continue
        if lid not in dark_ids:
            excluded.append(
                {
                    "label_ids": [lid],
                    "y": cy,
                    "x": cx,
                    "area": area,
                    "bbox": (y0, y1, x0, x1),
                    "reason": "not_phase_dark",
                    "reason_detail": f"non-phase-dark object / background ripple (median/bg > {dark_ratio_max:.2f})",
                }
            )
            continue
        kept_dark.append(lid)

    # Build proximity adjacency graph on kept dark labels (Manhattan dilation by isolation_px)
    kept_set = set(kept_dark)
    adj: dict[int, set[int]] = {lid: set() for lid in kept_dark}
    rad = int(max(0, isolation_px))
    if rad > 0:
        for lid in kept_dark:
            _, _, _, (y0, y1, x0, x1) = props_raw[lid]
            py0, py1 = max(0, y0 - rad - 1), min(h, y1 + rad + 1)
            px0, px1 = max(0, x0 - rad - 1), min(w, x1 + rad + 1)
            sub = l0[py0:py1, px0:px1]
            m = sub == lid
            dil = ndi.binary_dilation(m, iterations=rad)
            nbrs = np.unique(sub[dil & (sub > 0) & (~m)])
            for nid in nbrs:
                nid_i = int(nid)
                if nid_i in kept_set:
                    adj[lid].add(nid_i)
                    adj[nid_i].add(lid)

    visited: set[int] = set()
    tracked: list[dict[str, Any]] = []
    for lid in kept_dark:
        if lid in visited:
            continue
        comp: list[int] = []
        stack = [lid]
        visited.add(lid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comp.sort()

        total_area = sum(props_raw[c][2] for c in comp)
        cy = sum(props_raw[c][0] * props_raw[c][2] for c in comp) / max(total_area, 1)
        cx = sum(props_raw[c][1] * props_raw[c][2] for c in comp) / max(total_area, 1)
        uy0 = min(props_raw[c][3][0] for c in comp)
        uy1 = max(props_raw[c][3][1] for c in comp)
        ux0 = min(props_raw[c][3][2] for c in comp)
        ux1 = max(props_raw[c][3][3] for c in comp)
        at_edge = min(ux0, uy0, w - ux1, h - uy1) < edge_margin_px

        if at_edge:
            if len(comp) == 1:
                detail = f"edge (within {edge_margin_px} px of frame border)"
            else:
                detail = f"edge (within {edge_margin_px} px of frame border; {len(comp)} touching objects)"
            excluded.append(
                {
                    "label_ids": comp,
                    "y": cy,
                    "x": cx,
                    "area": total_area,
                    "bbox": (uy0, uy1, ux0, ux1),
                    "reason": "edge",
                    "reason_detail": detail,
                }
            )
            continue

        if len(comp) == 1:
            tracked.append(
                {
                    "label_ids": comp,
                    "seeds": [(props_raw[comp[0]][0], props_raw[comp[0]][1])],
                    "y": cy,
                    "x": cx,
                    "area": total_area,
                    "bbox": (uy0, uy1, ux0, ux1),
                    "initial_count": 1,
                    "is_doublet": False,
                }
            )
        elif len(comp) == 2 and include_doublets:
            tracked.append(
                {
                    "label_ids": comp,
                    "seeds": [(props_raw[c][0], props_raw[c][1]) for c in comp],
                    "y": cy,
                    "x": cx,
                    "area": total_area,
                    "bbox": (uy0, uy1, ux0, ux1),
                    "initial_count": 2,
                    "is_doublet": True,
                }
            )
        else:
            reason = "not_isolated" if len(comp) == 2 else "cluster"
            detail = (
                f"touching doublet (2 objects within {isolation_px} px)"
                if len(comp) == 2
                else f"cluster ({len(comp)} touching objects within {isolation_px} px)"
            )
            excluded.append(
                {
                    "label_ids": comp,
                    "y": cy,
                    "x": cx,
                    "area": total_area,
                    "bbox": (uy0, uy1, ux0, ux1),
                    "reason": reason,
                    "reason_detail": detail,
                }
            )

    tracked.sort(key=lambda item: (item["y"], item["x"]))
    excluded.sort(key=lambda item: (item["y"], item["x"]))
    return tracked, excluded


@dataclass
class _FounderState:
    founder_id: str
    active: bool
    label0: int
    area0: int
    length0: float
    by0: int
    by1: int
    bx0: int
    bx1: int
    fam_crop: np.ndarray
    prev_f: int
    last_seen: int
    max_area: int
    last_area: int
    max_length: float
    last_length: float
    counts: list[tuple[int, int]]
    # Daughters seen on each tracked frame before the growth rule is applied to ``counts``
    raw_counts: dict[int, int] = field(default_factory=dict)
    initial_count: int = 1
    is_doublet: bool = False
    missing: int = 0
    first_missing: int | None = None
    contact_streak: int = 0
    used_transient_contact_split: bool = False
    contains_gap: bool = False
    contains_defocus_pause: bool = False
    started_at_edge: bool = False
    # Early colony-encroachment state
    base_touch_frac: float = 0.0
    base_near_frac: float = 0.0
    encroach_streak: int = 0
    encroach_first_frame: int | None = None
    encroach_prev_frame: int | None = None
    strong_encroach_streak: int = 0
    strong_encroach_first_frame: int | None = None
    strong_encroach_prev_frame: int | None = None
    # Channel history
    r_0: float | None = None
    r_last: float | None = None
    r_post: float | None = None
    delta_r: float | None = None
    ghost_streak: int = 0
    pi_0: float | None = None
    pi_running_min: float | None = None
    pi_max: float | None = None
    pi_last: float | None = None
    pi_surge_max: float = 0.0
    pi_surge_streak: int = 0
    pi_surge_first_frame: int | None = None
    pi_surge_prev_frame: int | None = None
    pi_surge_confirmed_frame: int | None = None
    pi_high_streak: int = 0
    pi_high_first_frame: int | None = None
    pi_high_prev_frame: int | None = None
    pi_high_confirmed_frame: int | None = None
    # Terminal call
    result: FounderResult | None = None
    frame0_scores: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    frame_labels: dict[int, list[int]] = field(default_factory=dict)


class FocusMonitor:
    """Score each frame's sharpness at the cells, before that frame is segmented.

    The cells are those of the previous usable frame, moved by the estimated drift. A cell's ratio is its
    :func:`cell_sharpness` over the median of its last ``focus_baseline_frames`` accepted frames, which it
    inherits from the cell it overlaps in the frame before. The frame's score is the median ratio. With
    fewer than ``focus_min_cells`` such cells the frame is ``not_assessable`` and never pauses tracking.

    ``focus_scores`` holds scored frames only and ``focus_status`` every checked frame. ``focus_sharpness``
    holds the median sharpness before dividing by the baseline: while pausing is off, blurred frames are
    accepted too, so within a long blurred stretch the baseline adapts and the score returns towards 1.
    """

    def __init__(self, cfg: TrackerConfig, phase0: np.ndarray | None = None, labels0: np.ndarray | None = None):
        self.cfg = cfg
        self.defocused_frames: list[int] = []
        self.focus_scores: dict[int, float] = {}
        self.focus_status: dict[int, str] = {}
        self.focus_sharpness: dict[int, float] = {}
        self.last_frame = -1
        # 1.0 when a frame cannot be assessed: only a measured loss of focus vetoes ghost-lysis calls.
        self.last_focus_ratio: float = 1.0
        self._cells: np.ndarray | None = None
        self._cells_shift = (0.0, 0.0)
        self._cells_age = 0
        self._history: dict[int, list[float]] = {}
        self._pending: dict[int, float] = {}
        if phase0 is not None:
            self.last_frame = 0
            self.focus_status[0] = "not_assessable"
            sharpness = cell_sharpness(phase0, labels0, cfg.dark_ratio_max) if labels0 is not None else {}
            if len(sharpness) >= cfg.focus_min_cells:
                self._cells = labels0
                self._history = {cell: [value] for cell, value in sharpness.items()}
                self.focus_scores[0] = 1.0
                self.focus_status[0] = "scored"
                self.focus_sharpness[0] = float(np.median(list(sharpness.values())))

    def check_focus(
        self, frame_idx: int, phase_image: np.ndarray | None, shift: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        """Score a frame once, even when segmentation preflights it; False means tracking should pause.

        ``shift`` is the stage drift accumulated since frame 0.
        """
        if self.last_frame == frame_idx:
            return frame_idx not in self.defocused_frames
        self.last_focus_ratio = 1.0
        self._pending = {}
        if phase_image is None:
            return True
        self.last_frame = frame_idx
        self.focus_status[frame_idx] = "not_assessable"
        if self._cells is None:
            return True
        self._pending = cell_sharpness(phase_image, self._shifted_cells(shift), self.cfg.dark_ratio_max)
        baselines = {cell: float(np.median(past)) for cell, past in self._history.items() if past}
        scored = [cell for cell in self._pending if baselines.get(cell, 0.0) > 0]
        if len(scored) < self.cfg.focus_min_cells:
            return True
        ratio = max(0.0, float(np.median([self._pending[cell] / baselines[cell] for cell in scored])))
        self.last_focus_ratio = self.focus_scores[frame_idx] = ratio
        self.focus_status[frame_idx] = "scored"
        self.focus_sharpness[frame_idx] = float(np.median([self._pending[cell] for cell in scored]))
        if self.cfg.focus_drop_ratio > 0 and ratio < self.cfg.focus_drop_ratio:
            self.defocused_frames.append(frame_idx)
            return False
        return True

    def accept(self, labels: np.ndarray, shift: tuple[float, float]) -> None:
        """Use an accepted frame's cells, now segmented, as the reference for the next frame."""
        for cell, value in self._pending.items():
            past = self._history.setdefault(cell, [])
            past.append(value)
            del past[: -self.cfg.focus_baseline_frames]
        self._pending = {}
        cells = np.unique(labels[labels > 0])
        if cells.size < self.cfg.focus_min_cells:
            # Segmentation finds few cells in a blurred frame. Keep the last good reference for as long as
            # tracking itself bridges missing cells.
            self._cells_age += 1
            if self._cells_age > self.cfg.max_gap:
                self._cells = None
            return
        history: dict[int, list[float]] = {}
        if self._cells is not None:
            previous = self._shifted_cells(shift)
            both = (labels > 0) & (previous > 0)
            pairs, overlap = np.unique(np.stack([labels[both], previous[both]]), axis=1, return_counts=True)
            for k in np.argsort(overlap, kind="stable"):  # The largest overlap is written last.
                history[int(pairs[0, k])] = list(self._history.get(int(pairs[1, k]), []))
        self._cells, self._cells_shift, self._cells_age, self._history = labels, shift, 0, history

    def close(self) -> None:
        """Stop scoring: once tracking ends there are no current cell masks."""
        self._cells = None

    def _shifted_cells(self, shift: tuple[float, float]) -> np.ndarray:
        assert self._cells is not None
        return _shift_labels(self._cells, shift[0] - self._cells_shift[0], shift[1] - self._cells_shift[1])


class FieldTracker:
    """Stateful online/offline founder tracker for one microscopy field.

    Can be driven either frame-by-frame online (e.g. by ``fast_omnipose.py``)
    or in batch via :func:`track_field`.

    A founder is given as a ``(y, x)`` point, several points (a doublet), or the integer ID of its label
    in ``labels0``. Points snap to the nearest label. An ID never does: if the darkness filter removed
    that label, the founder is ``not_segmented`` rather than a second track of its neighbour.
    """

    def __init__(
        self,
        labels0: np.ndarray,
        founders: Mapping[str, int | tuple[float, float] | Sequence[tuple[float, float]]],
        phase0: np.ndarray | None = None,
        pi0: np.ndarray | None = None,
        yfp0: np.ndarray | None = None,
        dark_filter_applied: bool = False,
        cfg: TrackerConfig | None = None,
        *,
        expected_frame_step: int = 1,
    ) -> None:
        self.cfg = cfg or TrackerConfig()
        self.expected_frame_step = expected_frame_step
        self.frames = [0]
        self.H, self.W = labels0.shape[:2]
        self.cum_dy = 0.0
        self.cum_dx = 0.0
        self.cum_shifts: dict[int, tuple[float, float]] = {0: (0.0, 0.0)}
        self.last_frame = 0
        self.last_usable_frame = 0
        self.defocused_after_last_use = False

        bg_p0 = fast_bg_median(phase0, labels=labels0) if phase0 is not None else None
        if phase0 is not None and not dark_filter_applied:
            l0 = filter_phase_dark_labels(labels0, phase0, bg_median=bg_p0, dark_ratio_max=self.cfg.dark_ratio_max)
        else:
            l0 = labels0

        self.prev_usable_labels = l0
        self.prev_phase_bin = _central_binned(phase0, self.cfg.drift_bin)[0] if phase0 is not None else None
        self.focus = FocusMonitor(self.cfg, phase0, l0)

        pop_stats = compute_frame0_population_stats(l0)
        bg_pi0 = fast_bg_median(pi0, labels=l0) if pi0 is not None else None
        self.states: dict[str, _FounderState] = {}

        for fid, seed_spec in founders.items():
            seed_lids: list[int] = []
            if isinstance(seed_spec, (int, np.integer)):
                seed_pts = []
                if seed_spec > 0 and np.any(l0 == seed_spec):
                    seed_lids.append(int(seed_spec))
            else:
                seed_pts = _normalize_seed_points(seed_spec)
            for fy, fx in seed_pts:
                cy = int(round(float(fy)))
                cx = int(round(float(fx)))
                cy_clamped = min(max(cy, 0), self.H - 1)
                cx_clamped = min(max(cx, 0), self.W - 1)
                lid = int(l0[cy_clamped, cx_clamped])
                if lid == 0:
                    rad = self.cfg.max_lost_dist_px + 4
                    y_lo, y_hi = max(0, cy_clamped - rad), min(self.H, cy_clamped + rad + 1)
                    x_lo, x_hi = max(0, cx_clamped - rad), min(self.W, cx_clamped + rad + 1)
                    ys, xs = np.nonzero(l0[y_lo:y_hi, x_lo:x_hi])
                    if len(ys):
                        ys_g = ys + y_lo
                        xs_g = xs + x_lo
                        k = int(np.argmin((ys_g - cy_clamped) ** 2 + (xs_g - cx_clamped) ** 2))
                        if float(np.hypot(ys_g[k] - cy_clamped, xs_g[k] - cx_clamped)) <= self.cfg.max_lost_dist_px:
                            lid = int(l0[ys_g[k], xs_g[k]])
                if lid > 0 and lid not in seed_lids:
                    seed_lids.append(lid)

            seed_lids.sort()
            if not seed_lids:
                res = FounderResult(
                    founder_id=fid,
                    decision="not_segmented",
                    event_frame=None,
                    lower_frame=0,
                    upper_frame=0,
                    last_identity_frame=-1,
                    tracking_end_reason="not_segmented",
                )
                self.states[fid] = _FounderState(
                    founder_id=fid,
                    active=False,
                    label0=0,
                    area0=0,
                    length0=0.0,
                    by0=0,
                    by1=0,
                    bx0=0,
                    bx1=0,
                    fam_crop=np.zeros((0, 0), dtype=bool),
                    prev_f=0,
                    last_seen=-1,
                    max_area=0,
                    last_area=0,
                    max_length=0.0,
                    last_length=0.0,
                    counts=[],
                    result=res,
                )
                continue

            id0 = seed_lids[0]
            initial_count = len(seed_lids)
            is_doublet = initial_count == 2
            seed_boxes = [pop_stats["boxes"][lid - 1] for lid in seed_lids]
            by0 = min(int(b[0].start) for b in seed_boxes)
            by1 = max(int(b[0].stop) for b in seed_boxes)
            bx0 = min(int(b[1].start) for b in seed_boxes)
            bx1 = max(int(b[1].stop) for b in seed_boxes)
            fam_crop = (
                (l0[by0:by1, bx0:bx1] == id0)
                if initial_count == 1
                else np.isin(l0[by0:by1, bx0:bx1], seed_lids)
            )
            area0 = int(fam_crop.sum())
            length0 = _major_axis_length(fam_crop)
            base_touch, base_near, _ = _neighborhood_crowding(
                l0,
                by0,
                by1,
                bx0,
                bx1,
                fam_crop,
                near_pad=self.cfg.encroach_near_pad,
                touch_px=self.cfg.encroach_touch_px,
            )

            scores = (
                score_frame0_founder(
                    l0,
                    phase0,
                    id0,
                    pop_stats=pop_stats,
                    yfp0=yfp0,
                    bg_phase0=bg_p0,
                    cfg=self.cfg,
                )
                if phase0 is not None
                else {"label_id": id0, "area0": area0, "length_px": round(length0, 2), "flags": []}
            )
            if initial_count > 1:
                scores = dict(scores)
                scores["label_ids"] = list(seed_lids)
                scores["area0"] = area0
                scores["initial_count"] = initial_count
                scores["is_doublet"] = is_doublet
                sc_flags = list(scores.get("flags", []))
                tag = "frame0_doublet_pair" if is_doublet else f"frame0_cluster_{initial_count}"
                if tag not in sc_flags:
                    sc_flags.append(tag)
                scores["flags"] = sc_flags

            r0 = scores.get("refractility0") if (phase0 is not None and initial_count == 1) else None
            pi0_net = None
            if pi0 is not None or (phase0 is not None and initial_count > 1):
                pad_pi = self.cfg.ring_outer_px + 2
                py0, py1 = max(0, by0 - pad_pi), min(self.H, by1 + pad_pi)
                px0, px1 = max(0, bx0 - pad_pi), min(self.W, bx1 + pad_pi)
                sub_m = (
                    (l0[py0:py1, px0:px1] == id0)
                    if initial_count == 1
                    else np.isin(l0[py0:py1, px0:px1], seed_lids)
                )
                r0_val, pi0_net, _, _ = measure_footprint_channels(
                    sub_m,
                    phase0[py0:py1, px0:px1] if phase0 is not None else np.ones_like(sub_m, dtype=np.float32),
                    pi_crop=pi0[py0:py1, px0:px1] if pi0 is not None else None,
                    dark_labels_crop=l0[py0:py1, px0:px1],
                    bg_phase=bg_p0,
                    bg_pi_fallback=bg_pi0,
                    ring_inner_px=self.cfg.ring_inner_px,
                    ring_outer_px=self.cfg.ring_outer_px,
                    min_ring_pixels=self.cfg.min_ring_pixels,
                )
                if r0 is None and phase0 is not None:
                    r0 = r0_val
                    if initial_count > 1:
                        scores["refractility0"] = round(float(r0), 4)

            st = _FounderState(
                founder_id=fid,
                active=True,
                label0=id0,
                area0=area0,
                length0=max(length0, 1.0),
                by0=by0,
                by1=by1,
                bx0=bx0,
                bx1=bx1,
                fam_crop=fam_crop,
                prev_f=0,
                last_seen=0,
                max_area=area0,
                last_area=area0,
                max_length=max(length0, 1.0),
                last_length=max(length0, 1.0),
                counts=[(0, initial_count)],
                initial_count=initial_count,
                is_doublet=is_doublet,
                started_at_edge=(by0 == 0 or bx0 == 0 or by1 == self.H or bx1 == self.W),
                base_touch_frac=base_touch,
                base_near_frac=base_near,
                r_0=r0,
                r_last=r0,
                pi_0=pi0_net,
                pi_running_min=pi0_net,
                pi_max=pi0_net,
                pi_last=pi0_net,
                frame0_scores=scores,
                flags=list(scores.get("flags", [])),
                frame_labels={0: list(seed_lids)},
            )
            if pi0_net is not None and pi0_net >= self.cfg.pi_high_baseline_min:
                st.pi_high_streak = 1
                st.pi_high_first_frame = 0
                st.pi_high_prev_frame = 0
            self.states[fid] = st

    def active_ids(self) -> list[str]:
        """Return IDs of still-active founders."""
        return [fid for fid, st in self.states.items() if st.active]

    def active_bboxes(self, next_dy: float = 0.0, next_dx: float = 0.0, pad: int | None = None) -> dict[str, tuple[int, int, int, int]]:
        """Return predicted ``(y0, y1, x0, x1)`` ROIs on the next frame for active founders."""
        pad = self.cfg.pad if pad is None else int(pad)
        out: dict[str, tuple[int, int, int, int]] = {}
        for fid, st in self.states.items():
            if not st.active:
                continue
            prev_cdy, prev_cdx = self.cum_shifts[st.prev_f]
            iy = int(round((self.cum_dy + next_dy) - prev_cdy))
            ix = int(round((self.cum_dx + next_dx) - prev_cdx))
            sby0, sby1 = st.by0 - iy, st.by1 - iy
            sbx0, sbx1 = st.bx0 - ix, st.bx1 - ix
            y0 = max(0, sby0 - pad)
            y1 = min(self.H, sby1 + pad)
            x0 = max(0, sbx0 - pad)
            x1 = min(self.W, sbx1 + pad)
            out[fid] = (y0, y1, x0, x1)
        return out

    def check_focus_and_shift(
        self,
        frame_idx: int,
        phase_image: np.ndarray | None,
        shift_override: tuple[float, float] | None = None,
    ) -> tuple[bool, float, float]:
        """Evaluate focus QC and stage shift on ``phase_image`` before segmentation."""
        dy, dx = 0.0, 0.0
        if shift_override is not None:
            dy, dx = float(shift_override[0]), float(shift_override[1])
        elif phase_image is not None and self.prev_phase_bin is not None:
            curr_bin, scale = _central_binned(phase_image, self.cfg.drift_bin)
            if curr_bin.shape == self.prev_phase_bin.shape and float(np.std(self.prev_phase_bin)) >= 1e-6 and float(np.std(curr_bin)) >= 1e-6:
                s, err, _ = phase_cross_correlation(
                    self.prev_phase_bin, curr_bin, upsample_factor=self.cfg.drift_upsample, normalization=None
                )
                cand_dy = float(scale * s[0])
                cand_dx = float(scale * s[1])
                err_f = float(err) if np.isfinite(err) else 1.0
                if err_f <= self.cfg.drift_max_err and float(np.hypot(cand_dy, cand_dx)) <= self.cfg.drift_max_jump:
                    dy, dx = cand_dy, cand_dx

        shift = (self.cum_dy + dy, self.cum_dx + dx)
        return self.focus.check_focus(frame_idx, phase_image, shift), dy, dx

    @property
    def last_focus_ratio(self) -> float:
        return self.focus.last_focus_ratio

    @property
    def defocused_frames(self) -> list[int]:
        return self.focus.defocused_frames

    @property
    def focus_scores(self) -> dict[int, float]:
        return self.focus.focus_scores

    def _finalize(
        self,
        st: _FounderState,
        decision: str,
        event_frame: int | None,
        lower_frame: int,
        upper_frame: int,
        reason: str,
    ) -> FounderResult:
        st.active = False
        cfg = self.cfg
        if decision == "division":
            pi_status = "divided"
        elif st.pi_0 is None and st.pi_max is None and st.pi_last is None:
            pi_status = "no_pi"
        elif (
            (st.pi_max is not None and st.pi_max >= cfg.pi_probably_dead_max_min)
            or (st.pi_last is not None and st.pi_last >= cfg.pi_probably_dead_last_min)
            or st.pi_surge_confirmed_frame is not None
            or st.pi_high_confirmed_frame is not None
        ):
            pi_status = "probably_dead"
        elif (
            (st.pi_max is not None and st.pi_max >= cfg.pi_intermediate_min)
            or (st.pi_last is not None and st.pi_last >= cfg.pi_intermediate_min)
        ):
            pi_status = "intermediate_pi"
        else:
            pi_status = "low_pi"

        flags = set(st.flags)
        if pi_status == "probably_dead":
            flags.add("pi_probably_dead")

        res = FounderResult(
            founder_id=st.founder_id,
            decision=decision,
            event_frame=event_frame,
            lower_frame=int(lower_frame),
            upper_frame=int(upper_frame),
            last_identity_frame=int(st.last_seen),
            tracking_end_reason=reason,
            label0=st.label0,
            initial_count=st.initial_count,
            is_doublet=st.is_doublet,
            area0=st.area0,
            max_area=st.max_area,
            last_area=st.last_area,
            growth_ratio=round(st.last_area / max(st.area0, 1), 4),
            elongation_ratio=round(st.last_length / max(st.length0, 1.0), 4),
            pi_0=round(st.pi_0, 2) if st.pi_0 is not None else None,
            pi_max=round(st.pi_max, 2) if st.pi_max is not None else None,
            pi_last=round(st.pi_last, 2) if st.pi_last is not None else None,
            pi_surge_max=round(st.pi_surge_max, 2) if st.pi_0 is not None else None,
            pi_surge_frame=st.pi_surge_confirmed_frame,
            pi_high_frame=st.pi_high_confirmed_frame,
            pi_status=pi_status,
            r_0=round(st.r_0, 4) if st.r_0 is not None else None,
            r_last=round(st.r_last, 4) if st.r_last is not None else None,
            r_post=round(st.r_post, 4) if st.r_post is not None else None,
            delta_r=round(st.delta_r, 4) if st.delta_r is not None else None,
            contains_gap=st.contains_gap,
            contains_defocus_pause=st.contains_defocus_pause,
            used_transient_contact_split=st.used_transient_contact_split,
            flags=sorted(flags),
            frame0_scores=dict(st.frame0_scores),
            frame_labels={int(f): list(ls) for f, ls in st.frame_labels.items()},
        )
        st.result = res
        return res

    def pause_defocused(self, frame_idx: int, *, record_defocus: bool = True) -> None:
        """Pause all active founders on a defocused frame without incrementing ``missing``."""
        self.last_frame = max(self.last_frame, frame_idx)
        self.frames.append(frame_idx)
        if record_defocus and frame_idx not in self.defocused_frames:
            self.defocused_frames.append(frame_idx)
        self.defocused_after_last_use = True
        for st in self.states.values():
            if st.active:
                st.contains_defocus_pause = True
                st.contains_gap = True

    def step(
        self,
        frame_idx: int,
        labels: np.ndarray | None,
        phase_image: np.ndarray | None = None,
        pi_image: np.ndarray | None = None,
        shift_override: tuple[float, float] | None = None,
        dark_filter_applied: bool = False,
        force_focused: bool | None = None,
    ) -> dict[str, FounderResult]:
        """Advance tracking by one frame. Returns newly finalized founders on this frame."""
        self.last_frame = max(self.last_frame, frame_idx)
        cfg = self.cfg

        is_focused, dy, dx = self.check_focus_and_shift(frame_idx, phase_image, shift_override=shift_override)
        if force_focused is not None:
            is_focused = bool(force_focused)

        if not is_focused or labels is None:
            self.pause_defocused(frame_idx, record_defocus=not is_focused)
            return {}

        self.frames.append(frame_idx)
        self.defocused_after_last_use = False
        self.cum_dy += dy
        self.cum_dx += dx
        self.cum_shifts[frame_idx] = (self.cum_dy, self.cum_dx)
        if phase_image is not None:
            self.prev_phase_bin = _central_binned(phase_image, cfg.drift_bin)[0]

        bg_p = fast_bg_median(phase_image, labels=labels) if phase_image is not None else None
        if phase_image is not None and not dark_filter_applied:
            labs_f = filter_phase_dark_labels(labels, phase_image, bg_median=bg_p, dark_ratio_max=cfg.dark_ratio_max)
        else:
            labs_f = labels
        bg_pi = fast_bg_median(pi_image, labels=labs_f) if pi_image is not None else None

        if phase_image is not None:
            self.focus.accept(labs_f, (self.cum_dy, self.cum_dx))

        newly_finished: dict[str, FounderResult] = {}
        n_active_start = sum(1 for st in self.states.values() if st.active)
        ghost_candidates: list[tuple[str, _FounderState, int]] = []

        for fid, st in self.states.items():
            if not st.active:
                continue
            prev_cdy, prev_cdx = self.cum_shifts[st.prev_f]
            iy = int(round(self.cum_dy - prev_cdy))
            ix = int(round(self.cum_dx - prev_cdx))
            sby0, sby1 = st.by0 - iy, st.by1 - iy
            sbx0, sbx1 = st.bx0 - ix, st.bx1 - ix

            if sby1 <= 0 or sby0 >= self.H or sbx1 <= 0 or sbx0 >= self.W:
                newly_finished[fid] = self._finalize(st, "lost", frame_idx, st.last_seen, frame_idx, "edge")
                continue

            pad = cfg.pad
            y0, y1 = max(0, sby0 - pad), min(self.H, sby1 + pad)
            x0, x1 = max(0, sbx0 - pad), min(self.W, sbx1 + pad)

            fm = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            cy0, cy1 = max(0, y0 - sby0), min(st.by1 - st.by0, y1 - sby0)
            cx0, cx1 = max(0, x0 - sbx0), min(st.bx1 - st.bx0, x1 - sbx0)
            if cy1 > cy0 and cx1 > cx0:
                fm[sby0 + cy0 - y0 : sby0 + cy1 - y0, sbx0 + cx0 - x0 : sbx0 + cx1 - x0] = st.fam_crop[cy0:cy1, cx0:cx1]

            if not fm.any():
                res = self._handle_missing(
                    st, frame_idx, fm, y0, y1, x0, x1, labs_f, phase_image, bg_p, ghost_candidates=ghost_candidates
                )
                if res is not None:
                    newly_finished[fid] = res
                continue

            oy0, oy1 = max(0, y0 + iy), min(self.H, y1 + iy)
            ox0, ox1 = max(0, x0 + ix), min(self.W, x1 + ix)
            om = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            if oy1 > oy0 and ox1 > ox0:
                om[oy0 - iy - y0 : oy1 - iy - y0, ox0 - ix - x0 : ox1 - ix - x0] = (
                    self.prev_usable_labels[oy0:oy1, ox0:ox1] > 0
                )
            om &= ~fm

            lab = labs_f[y0:y1, x0:x1]
            ids, inv = np.unique(lab, return_inverse=True)
            inv = inv.reshape(lab.shape)
            area = np.bincount(inv.ravel())

            d_fam = ndi.distance_transform_edt(~fm)
            d_oth = ndi.distance_transform_edt(~om) if om.any() else np.full_like(d_fam, np.inf)
            grown = (d_fam <= cfg.slide) & (d_fam < d_oth)
            on_fam = np.bincount(inv.ravel(), weights=grown.ravel())
            on_oth = np.bincount(inv.ravel(), weights=om.ravel())

            members: list[int] = []
            merged: list[int] = []
            for idx, lid in enumerate(ids):
                if lid == 0:
                    continue
                a = float(on_fam[idx] / area[idx])
                b = float(on_oth[idx] / area[idx])
                if a >= 0.5 and b < cfg.b_contact:
                    members.append(idx)
                elif b >= 0.5 and a < 0.5:
                    continue
                elif a >= 0.25 and b >= cfg.b_contact:
                    merged.append(idx)
                elif not cfg.through and a >= 0.5:
                    members.append(idx)

            split_mask: np.ndarray | None = None
            split_applied = False
            area_members = int(sum(area[i] for i in members))
            area_prev = int(fm.sum())
            need_split = bool(merged) and (area_members < cfg.split_ignore_invader_area_frac * area_prev)

            if need_split:
                if cfg.split_transient_contact and st.contact_streak == 0:
                    prior = np.where(fm, 1, np.where(om, 2, 0))
                    _, (piy, pix) = ndi.distance_transform_edt(prior == 0, return_indices=True)
                    nearest = prior[piy, pix]
                    m_merged = np.isin(inv, merged) & (nearest == 1)
                    if m_merged.any():
                        st.contact_streak = 1
                        st.used_transient_contact_split = True
                        split_mask = m_merged
                        split_applied = True
                    else:
                        newly_finished[fid] = self._finalize(st, "lost", frame_idx, st.last_seen, frame_idx, "contact")
                        continue
                else:
                    newly_finished[fid] = self._finalize(st, "lost", frame_idx, st.last_seen, frame_idx, "contact")
                    continue
            else:
                st.contact_streak = 0

            if not members and split_mask is None:
                res = self._handle_missing(
                    st, frame_idx, fm, y0, y1, x0, x1, labs_f, phase_image, bg_p, ghost_candidates=ghost_candidates
                )
                if res is not None:
                    newly_finished[fid] = res
                continue

            # Track recovered cleanly on frame_idx
            st.missing = 0
            st.first_missing = None
            st.ghost_streak = 0
            m_clean = np.isin(inv, members) if members else np.zeros_like(fm)
            m = (m_clean | split_mask) if split_mask is not None else m_clean
            mys, mxs = np.nonzero(m)

            expanded_to_full = False
            new_fam_crop: np.ndarray
            new_by0: int
            new_by1: int
            new_bx0: int
            new_bx1: int
            eff_frac = cfg.frac / st.initial_count
            if (
                (int(mys.min()) == 0 and y0 > 0)
                or (int(mxs.min()) == 0 and x0 > 0)
                or (int(mys.max()) == y1 - y0 - 1 and y1 < self.H)
                or (int(mxs.max()) == x1 - x0 - 1 and x1 < self.W)
            ):
                if members and split_mask is None:
                    member_lids = ids[members]
                    full_m = np.isin(labs_f, member_lids)
                    fys, fxs = np.nonzero(full_m)
                    if not st.started_at_edge and (
                        int(fys.min()) == 0 or int(fxs.min()) == 0 or int(fys.max()) == self.H - 1 or int(fxs.max()) == self.W - 1
                    ):
                        newly_finished[fid] = self._finalize(st, "lost", frame_idx, st.last_seen, frame_idx, "edge")
                        continue
                    new_by0, new_by1 = int(fys.min()), int(fys.max()) + 1
                    new_bx0, new_bx1 = int(fxs.min()), int(fxs.max()) + 1
                    new_fam_crop = full_m[new_by0:new_by1, new_bx0:new_bx1]
                    m_sum = int(new_fam_crop.sum())
                    sub_lab = labs_f[new_by0:new_by1, new_bx0:new_bx1]
                    minimum = max(cfg.min_cell_area_px, eff_frac * m_sum)
                    big_count = sum(1 for lid in member_lids if int((sub_lab == lid).sum()) >= minimum)
                    expanded_to_full = True

            if not expanded_to_full:
                if not st.started_at_edge and (
                    int(mys.min()) + y0 == 0
                    or int(mxs.min()) + x0 == 0
                    or int(mys.max()) + y0 == self.H - 1
                    or int(mxs.max()) + x0 == self.W - 1
                ):
                    newly_finished[fid] = self._finalize(st, "lost", frame_idx, st.last_seen, frame_idx, "edge")
                    continue
                new_by0, new_by1 = int(mys.min()) + y0, int(mys.max()) + y0 + 1
                new_bx0, new_bx1 = int(mxs.min()) + x0, int(mxs.max()) + x0 + 1
                new_fam_crop = m[new_by0 - y0 : new_by1 - y0, new_bx0 - x0 : new_bx1 - x0]
                m_sum = int(new_fam_crop.sum())
                if split_applied and not members:
                    # Single merged blob split by EDT alone must not fabricate a division split
                    big_count = 1
                else:
                    big_areas = [int(area[i]) for i in members]
                    if split_mask is not None:
                        big_areas.append(int(split_mask.sum()))
                    minimum = max(cfg.min_cell_area_px, eff_frac * m_sum)
                    big_count = sum(1 for a_px in big_areas if a_px >= minimum)

            # Early colony-encroachment ('engulfed') check before committing this frame's mask
            prev_area = st.last_area
            eff_exempt = 1.0 + (cfg.encroach_growth_exempt - 1.0) / st.initial_count
            if cfg.enable_engulfment_check and frame_idx >= cfg.encroach_min_frame:
                touch_f, near_f, n_oth = _neighborhood_crowding(
                    labs_f,
                    new_by0,
                    new_by1,
                    new_bx0,
                    new_bx1,
                    new_fam_crop,
                    near_pad=cfg.encroach_near_pad,
                    touch_px=cfg.encroach_touch_px,
                )
                is_crowded = (n_oth >= cfg.encroach_min_neighbors) and (
                    (touch_f >= max(cfg.encroach_touch_min, st.base_touch_frac + cfg.encroach_touch_delta))
                    or (near_f >= max(cfg.encroach_near_min, st.base_near_frac + cfg.encroach_near_delta))
                )
                is_strong = (
                    (n_oth >= cfg.encroach_strong_neighbors)
                    and (touch_f >= max(cfg.encroach_strong_touch, st.base_touch_frac + cfg.encroach_touch_delta))
                    and (near_f >= max(cfg.encroach_strong_near, st.base_near_frac + cfg.encroach_near_delta))
                )
                if (
                    is_crowded
                    and prev_area < eff_exempt * max(st.area0, 1)
                    and m_sum >= cfg.encroach_jump_ratio * max(prev_area, 1)
                ):
                    newly_finished[fid] = self._finalize(
                        st, "lost", frame_idx, st.last_seen, frame_idx, "engulfed"
                    )
                    continue
                if is_crowded:
                    if st.encroach_streak == 0:
                        st.encroach_first_frame = frame_idx
                        st.encroach_prev_frame = st.last_seen
                    st.encroach_streak += 1
                else:
                    st.encroach_streak = 0
                    st.encroach_first_frame = None
                    st.encroach_prev_frame = None
                if is_strong:
                    if st.strong_encroach_streak == 0:
                        st.strong_encroach_first_frame = frame_idx
                        st.strong_encroach_prev_frame = st.last_seen
                    st.strong_encroach_streak += 1
                else:
                    st.strong_encroach_streak = 0
                    st.strong_encroach_first_frame = None
                    st.strong_encroach_prev_frame = None

                if (
                    prev_area < eff_exempt * max(st.area0, 1)
                    and st.encroach_streak >= cfg.encroach_persist
                ):
                    ev_f = int(st.encroach_first_frame if st.encroach_first_frame is not None else frame_idx)
                    lo_f = int(st.encroach_prev_frame if st.encroach_prev_frame is not None else st.last_seen)
                    st.last_seen = lo_f
                    for fr_k in [fr for fr in st.frame_labels if fr >= ev_f]:
                        del st.frame_labels[fr_k]
                    newly_finished[fid] = self._finalize(st, "lost", ev_f, lo_f, ev_f, "engulfed")
                    continue

                if st.strong_encroach_streak >= cfg.encroach_strong_persist:
                    ev_f = int(
                        st.strong_encroach_first_frame if st.strong_encroach_first_frame is not None else frame_idx
                    )
                    lo_f = int(
                        st.strong_encroach_prev_frame if st.strong_encroach_prev_frame is not None else st.last_seen
                    )
                    st.last_seen = lo_f
                    for fr_k in [fr for fr in st.frame_labels if fr >= ev_f]:
                        del st.frame_labels[fr_k]
                    newly_finished[fid] = self._finalize(st, "lost", ev_f, lo_f, ev_f, "engulfed")
                    continue

            st.fam_crop = new_fam_crop
            st.by0, st.by1, st.bx0, st.bx1 = new_by0, new_by1, new_bx0, new_bx1
            tracked_lids = [int(ids[i]) for i in members]
            if split_applied:
                tracked_lids.extend(int(ids[i]) for i in merged)
            if tracked_lids:
                st.frame_labels[int(frame_idx)] = tracked_lids

            st.last_area = m_sum
            st.max_area = max(st.max_area, m_sum)
            cur_len = _major_axis_length(st.fam_crop)
            st.last_length = cur_len
            st.max_length = max(st.max_length, cur_len)

            div_growth = 1.0 + (cfg.growth - 1.0) / st.initial_count
            eff_pi_growth = 1.0 + (cfg.pi_high_baseline_growth - 1.0) / st.initial_count

            # Channel measurements on tracked mask
            if phase_image is not None or pi_image is not None:
                p_ring = cfg.ring_outer_px + 2
                ry0, ry1 = max(0, st.by0 - p_ring), min(self.H, st.by1 + p_ring)
                rx0, rx1 = max(0, st.bx0 - p_ring), min(self.W, st.bx1 + p_ring)
                sub_f_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
                sub_f_mask[st.by0 - ry0 : st.by1 - ry0, st.bx0 - rx0 : st.bx1 - rx0] = st.fam_crop
                r_cur, pi_cur, _, pi_se = measure_footprint_channels(
                    sub_f_mask,
                    phase_image[ry0:ry1, rx0:rx1] if phase_image is not None else np.ones_like(sub_f_mask, dtype=np.float32),
                    pi_crop=pi_image[ry0:ry1, rx0:rx1] if pi_image is not None else None,
                    dark_labels_crop=labs_f[ry0:ry1, rx0:rx1],
                    bg_phase=bg_p,
                    bg_pi_fallback=bg_pi,
                    ring_inner_px=cfg.ring_inner_px,
                    ring_outer_px=cfg.ring_outer_px,
                    min_ring_pixels=cfg.min_ring_pixels,
                )
                if phase_image is not None:
                    st.r_last = r_cur
                if pi_cur is not None:
                    st.pi_last = pi_cur
                    st.pi_max = pi_cur if st.pi_max is None else max(st.pi_max, pi_cur)
                    rmin = pi_cur if st.pi_running_min is None else st.pi_running_min
                    surge = pi_cur - rmin
                    if surge > st.pi_surge_max:
                        st.pi_surge_max = surge
                    thr = max(cfg.pi_abs_min, cfg.pi_noise_mult * (pi_se or 0.0))
                    if pi_cur >= thr and surge >= cfg.pi_surge_min:
                        if st.pi_surge_streak == 0:
                            st.pi_surge_first_frame = frame_idx
                            st.pi_surge_prev_frame = st.last_seen
                        st.pi_surge_streak += 1
                    else:
                        st.pi_surge_streak = 0
                        st.pi_surge_first_frame = None
                        st.pi_surge_prev_frame = None
                    st.pi_running_min = min(rmin, pi_cur)

                    if (
                        st.pi_0 is not None
                        and pi_cur >= cfg.pi_high_baseline_min
                        and pi_cur >= cfg.pi_high_baseline_decay * st.pi_0
                        and m_sum <= eff_pi_growth * st.area0
                    ):
                        if st.pi_high_streak == 0:
                            st.pi_high_first_frame = frame_idx
                            st.pi_high_prev_frame = st.last_seen
                        st.pi_high_streak += 1
                    else:
                        st.pi_high_streak = 0
                        st.pi_high_first_frame = None
                        st.pi_high_prev_frame = None

                    if st.pi_surge_streak >= cfg.pi_streak:
                        ev_f = int(st.pi_surge_first_frame if st.pi_surge_first_frame is not None else frame_idx)
                        if st.pi_surge_confirmed_frame is None:
                            st.pi_surge_confirmed_frame = ev_f
                        if cfg.terminate_on_pi and m_sum < div_growth * st.area0:
                            lo_f = int(st.pi_surge_prev_frame if st.pi_surge_prev_frame is not None else st.last_seen)
                            st.last_seen = frame_idx
                            newly_finished[fid] = self._finalize(
                                st, "pi_positive_death", ev_f, lo_f, ev_f, "pi_positive_death"
                            )
                            continue

                    if st.pi_high_streak >= cfg.pi_high_baseline_streak:
                        ev_f = int(st.pi_high_first_frame if st.pi_high_first_frame is not None else frame_idx)
                        if st.pi_high_confirmed_frame is None:
                            st.pi_high_confirmed_frame = ev_f
                        if cfg.terminate_on_pi:
                            lo_f = int(st.pi_high_prev_frame if st.pi_high_prev_frame is not None else st.last_seen)
                            st.last_seen = frame_idx
                            newly_finished[fid] = self._finalize(
                                st, "pi_positive_death", ev_f, lo_f, ev_f, "pi_positive_death"
                            )
                            continue

            n_daughters = big_count if m_sum >= div_growth * st.area0 else st.initial_count
            st.counts.append((frame_idx, n_daughters))
            st.raw_counts[frame_idx] = big_count
            st.last_seen = frame_idx
            st.prev_f = frame_idx

            div_frame = _first_division(st.counts, cfg.persist, min_count=st.initial_count + 1)
            if div_frame is not None:
                div_idx = next(i for i, (fr, _) in enumerate(st.counts) if fr == div_frame)
                # Growth confirms a division but does not date it: a founder that starts close to
                # dividing separates before it has grown enough. Index 0 is the founder itself.
                while div_idx > 1 and st.raw_counts[st.counts[div_idx - 1][0]] > st.initial_count:
                    div_idx -= 1
                if st.counts[div_idx][0] != div_frame:
                    div_frame = st.counts[div_idx][0]
                    st.flags.append("division_backdated")
                lo_frame = st.counts[div_idx - 1][0] if div_idx > 0 else 0
                newly_finished[fid] = self._finalize(
                    st, "division", div_frame, lo_frame, div_frame, "division"
                )
                continue

            # Optional legacy opt-in: if a single non-dividing cell surges in PI even after >= growth
            if cfg.terminate_on_pi and st.pi_surge_streak >= cfg.pi_streak:
                ev_f = int(st.pi_surge_first_frame if st.pi_surge_first_frame is not None else frame_idx)
                lo_f = int(st.pi_surge_prev_frame if st.pi_surge_prev_frame is not None else st.last_seen)
                newly_finished[fid] = self._finalize(
                    st, "pi_positive_death", ev_f, lo_f, ev_f, "pi_positive_death"
                )

        # Field-normalized ghost_lysis burst veto: a synchronized field-wide disappearance
        # (stage jump, partial defocus, illumination glitch) must not fabricate ghost_lysis calls.
        if ghost_candidates:
            burst_limit = max(
                cfg.ghost_max_burst_count,
                int(np.ceil(cfg.ghost_max_burst_frac * n_active_start)),
            )
            if n_active_start >= 4 and len(ghost_candidates) >= burst_limit:
                for fid, st, _ev_f in ghost_candidates:
                    st.ghost_streak = 0
                    if st.missing > cfg.max_gap:
                        miss_start = st.first_missing if st.first_missing is not None else frame_idx
                        newly_finished[fid] = self._finalize(
                            st, "lost", miss_start, st.last_seen, miss_start, "missing"
                        )
            else:
                for fid, st, ev_f in ghost_candidates:
                    newly_finished[fid] = self._finalize(
                        st, "ghost_lysis", ev_f, st.last_seen, ev_f, "ghost_lysis"
                    )

        self.prev_usable_labels = labs_f
        self.last_usable_frame = frame_idx
        return newly_finished

    def _handle_missing(
        self,
        st: _FounderState,
        frame_idx: int,
        fm_roi: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        labs_f: np.ndarray,
        phase_image: np.ndarray | None,
        bg_p: float | None,
        ghost_candidates: list[tuple[str, _FounderState, int]] | None = None,
    ) -> FounderResult | None:
        cfg = self.cfg
        st.missing += 1
        if st.missing == 1:
            st.first_missing = frame_idx
        # Opt-in anti-shove, focus-gated ghost lysis test (disabled by default via
        # cfg.enable_ghost_lysis=False).
        if (
            cfg.enable_ghost_lysis
            and phase_image is not None
            and fm_roi.any()
            and st.r_last is not None
            and self.last_focus_ratio >= cfg.ghost_min_focus_ratio
        ):
            bg_phase_val = bg_p if (bg_p is not None and bg_p > 0.0) else fast_bg_median(phase_image, labels=labs_f)
            phase_roi = phase_image[y0:y1, x0:x1]
            r_post = (float(np.median(phase_roi[fm_roi])) - bg_phase_val) / max(bg_phase_val, 1e-6)
            delta_r = r_post - st.r_last
            if st.missing == 1:
                st.r_post = r_post
                st.delta_r = delta_r
            if delta_r >= cfg.ghost_delta_r and r_post >= cfg.ghost_r_post_min:
                dil_clear = ndi.binary_dilation(fm_roi, iterations=cfg.ghost_clear_radius_px)
                occupied_labels = bool((labs_f[y0:y1, x0:x1][dil_clear] > 0).any())
                raw_dark_px = int((phase_roi[dil_clear] < cfg.ghost_dark_ratio * bg_phase_val).sum())
                raw_bright_px = int((phase_roi[dil_clear] > cfg.ghost_bright_ratio * bg_phase_val).sum())
                if (
                    not occupied_labels
                    and raw_dark_px <= cfg.ghost_max_dark_px
                    and raw_bright_px <= cfg.ghost_max_bright_px
                ):
                    st.ghost_streak += 1
                    st.r_post = r_post
                    st.delta_r = delta_r
                    if st.ghost_streak >= cfg.ghost_persist:
                        st.contains_gap = True
                        ev_f = st.first_missing if st.first_missing is not None else frame_idx
                        if ghost_candidates is not None:
                            ghost_candidates.append((st.founder_id, st, ev_f))
                            return None
                        return self._finalize(
                            st,
                            "ghost_lysis",
                            ev_f,
                            st.last_seen,
                            ev_f,
                            "ghost_lysis",
                        )
                else:
                    st.ghost_streak = 0
            else:
                st.ghost_streak = 0
        else:
            st.ghost_streak = 0
        if st.missing > 0:
            st.contains_gap = True
        if st.missing > cfg.max_gap:
            miss_start = st.first_missing if st.first_missing is not None else frame_idx
            return self._finalize(st, "lost", miss_start, st.last_seen, miss_start, "missing")
        return None

    def finish(self, recording_last_frame: int | None = None) -> dict[str, FounderResult]:
        """Finalize any remaining active founders at end of recording."""
        self.focus.close()
        if recording_last_frame is None:
            recording_last_frame = self.last_frame
        results: dict[str, FounderResult] = {}
        for fid, st in self.states.items():
            if not st.active:
                assert st.result is not None
                results[fid] = st.result
                continue
            if self.defocused_after_last_use or st.last_seen < self.last_usable_frame:
                miss_start = st.first_missing if st.first_missing is not None else next(
                    (f for f in self.frames if f > st.last_seen), recording_last_frame
                )
                reason = "defocus_truncated" if self.defocused_after_last_use and st.first_missing is None else "missing"
                results[fid] = self._finalize(st, "lost", miss_start, st.last_seen, miss_start, reason)
            elif st.last_seen != recording_last_frame:
                st.contains_gap = True
                results[fid] = self._finalize(
                    st, "lost", recording_last_frame, st.last_seen, recording_last_frame, "incomplete_window"
                )
            elif gap := first_observation_gap(self.frames, st.frame_labels, self.expected_frame_step):
                st.contains_gap = True
                results[fid] = self._finalize(st, "lost", gap[1], *gap, "incomplete_window")
            else:
                results[fid] = self._finalize(
                    st, "no_division", None, recording_last_frame, recording_last_frame, "recording_end"
                )
        return results


def track_field(
    labels_seq: Sequence[np.ndarray],
    founders: Mapping[str, tuple[float, float] | Sequence[tuple[float, float]]],
    phase_seq: Sequence[np.ndarray] | None = None,
    pi_seq: Sequence[np.ndarray] | None = None,
    yfp0: np.ndarray | None = None,
    shifts: Mapping[int, tuple[float, float]] | None = None,
    dark_filter_applied: bool = False,
    cfg: TrackerConfig | None = None,
) -> dict[str, FounderResult]:
    """Track all founders in a single field across ``labels_seq``."""
    if not labels_seq:
        return {}
    cfg = cfg or TrackerConfig()
    tracker = FieldTracker(
        labels_seq[0],
        founders,
        phase0=phase_seq[0] if phase_seq is not None else None,
        pi0=pi_seq[0] if pi_seq is not None else None,
        yfp0=yfp0,
        dark_filter_applied=dark_filter_applied,
        cfg=cfg,
    )
    for f in range(1, len(labels_seq)):
        if not tracker.active_ids():
            break
        tracker.step(
            f,
            labels_seq[f],
            phase_image=phase_seq[f] if phase_seq is not None else None,
            pi_image=pi_seq[f] if pi_seq is not None else None,
            shift_override=shifts.get(f) if shifts is not None else None,
            dark_filter_applied=dark_filter_applied,
        )
    return tracker.finish(recording_last_frame=len(labels_seq) - 1)


def track_founder(
    labels_seq: Sequence[np.ndarray],
    cy: float,
    cx: float,
    phase_seq: Sequence[np.ndarray] | None = None,
    pi_seq: Sequence[np.ndarray] | None = None,
    yfp0: np.ndarray | None = None,
    shifts: Mapping[int, tuple[float, float]] | None = None,
    dark_filter_applied: bool = False,
    cfg: TrackerConfig | None = None,
    founder_id: str = "founder",
) -> FounderResult:
    """Convenience single-founder wrapper around :func:`track_field`."""
    return track_field(
        labels_seq,
        {founder_id: (cy, cx)},
        phase_seq=phase_seq,
        pi_seq=pi_seq,
        yfp0=yfp0,
        shifts=shifts,
        dark_filter_applied=dark_filter_applied,
        cfg=cfg,
    )[founder_id]


def pick_pi_channel(fluorescence: Sequence[str], explicit: Any = None) -> str | None:
    """Prefer a PI token over red-channel aliases, preserving the original name."""
    if explicit is not None:
        return str(explicit) if explicit else None
    fallback = None
    for ch in fluorescence:
        tokens = set(re.split(r"[\W_]+", ch.casefold()))
        if "pi" in tokens:
            return ch
        if fallback is None and tokens & {"mcherry", "mcherrydapi", "rfp"}:
            fallback = ch
    return fallback


class FounderV2Events:
    """Pipeline event-backend wrapper adapting :class:`FieldTracker` to ``pipeline.py``.

    Matches the ``start`` / ``update`` / ``skip`` / ``finish`` contract of
    :class:`microscopy.colony.ColonyEvents` so ``tracking.events = "founder_v2"``
    works seamlessly with ``pipeline.run()``, ``events.summarize()``,
    ``analysis.analyze()``, and ``workbench``.
    """

    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        project_root: str | Any,
        field: str,
        cfg: Mapping[str, Any],
    ):
        from dataclasses import fields as dc_fields

        p = dict(params or {})
        valid = {f.name for f in dc_fields(TrackerConfig)}
        self.tcfg = TrackerConfig(**{k: v for k, v in p.items() if k in valid})
        self.dark_filter_applied = bool(p.get("dark_filter_applied", False))
        self.project_root = str(project_root)
        self.field = field
        self.structure_channel = cfg["structure_channel"]
        self.expected_frame_step = int(cfg.get("expected_frame_step", 1))
        fluor = list(cfg.get("fluorescence_channels", []))
        self.pi_channel = pick_pi_channel(fluor, p.get("pi_channel"))
        yfp = p.get("yfp_channel")
        if yfp is None:
            yfp = next((ch for ch in fluor if "yfp" in ch.lower()), None)
        self.yfp_channel = str(yfp) if yfp else None
        self._project = None
        self.tracker: FieldTracker | None = None
        self.baseline = 0
        self.founder_obs: dict[str, str] = {}
        self.delayed: set[str] = set()
        self.node_index: dict[tuple[int, int], str] = {}

    def _read_optional(self, frame: int, channel: str | None) -> np.ndarray | None:
        if not channel or self._project is None:
            return None
        if (self.field, frame, channel) not in self._project.frames:
            return None
        from .images import read_frame

        return read_frame(self._project, self.field, frame, channel)

    def start(self, frame: int, labels: np.ndarray, current_nodes: Sequence[Mapping[str, Any]], founders: Sequence[Mapping[str, Any]]) -> None:
        from .storage import Project

        self._project = Project(self.project_root)
        self.baseline = int(frame)
        node_by_id = {n["id"]: n for n in current_nodes}
        for n in current_nodes:
            self.node_index[(0, int(n["label"]))] = n["id"]

        founders_map: dict[str, int] = {}
        for f in founders:
            fid = f["id"]
            oid = f["observation_id"]
            self.founder_obs[fid] = oid
            if f.get("delayed_start"):
                self.delayed.add(fid)
            founders_map[fid] = int(node_by_id[oid]["label"])

        ph0 = self._read_optional(self.baseline, self.structure_channel)
        pi0 = self._read_optional(self.baseline, self.pi_channel)
        yfp0 = self._read_optional(self.baseline, self.yfp_channel)
        self.tracker = FieldTracker(
            labels,
            founders_map,
            phase0=ph0,
            pi0=pi0,
            yfp0=yfp0,
            dark_filter_applied=self.dark_filter_applied,
            cfg=self.tcfg,
            expected_frame_step=self.expected_frame_step,
        )

    def update(self, frame: int, labels: np.ndarray, current_nodes: Sequence[Mapping[str, Any]]) -> None:
        if self.tracker is None or not self.tracker.active_ids():
            return
        rel = int(frame) - self.baseline
        if rel <= 0:
            return
        for n in current_nodes:
            self.node_index[(rel, int(n["label"]))] = n["id"]
        ph = self._read_optional(int(frame), self.structure_channel)
        pi = self._read_optional(int(frame), self.pi_channel)
        self.tracker.step(
            rel,
            labels,
            phase_image=ph,
            pi_image=pi,
            dark_filter_applied=self.dark_filter_applied,
        )

    def skip(self, frame: int) -> None:
        if self.tracker is None:
            return
        rel = int(frame) - self.baseline
        if rel > 0:
            self.tracker.pause_defocused(rel)

    def finish(self, recording_last_frame: int) -> dict[str, dict[str, Any]]:
        if self.tracker is None:
            return {}
        rel_last = max(0, int(recording_last_frame) - self.baseline)
        results = self.tracker.finish(recording_last_frame=rel_last)
        events: dict[str, dict[str, Any]] = {}
        for fid, res in results.items():
            obs_ids: list[str] = []
            seen: set[str] = set()
            observed: set[int] = set()
            root_oid = self.founder_obs.get(fid)
            if root_oid:
                obs_ids.append(root_oid)
                seen.add(root_oid)
                observed.add(0)
            for rel_f, lids in sorted(res.frame_labels.items()):
                for lid in lids:
                    oid = self.node_index.get((int(rel_f), int(lid)))
                    if oid and oid not in seen:
                        obs_ids.append(oid)
                        seen.add(oid)
                        observed.add(rel_f)
            ev_frame = (int(res.event_frame) + self.baseline) if res.event_frame is not None else None
            pi_surge_f = (int(res.pi_surge_frame) + self.baseline) if res.pi_surge_frame is not None else None
            pi_high_f = (int(res.pi_high_frame) + self.baseline) if res.pi_high_frame is not None else None
            events[fid] = {
                "decision": res.decision,
                "event_frame": ev_frame,
                "lower_frame": int(res.lower_frame) + self.baseline,
                "upper_frame": int(res.upper_frame) + self.baseline,
                "last_identity_frame": int(res.last_identity_frame) + self.baseline,
                "tracking_end_reason": res.tracking_end_reason,
                "initial_count": int(res.initial_count),
                "is_doublet": bool(res.is_doublet),
                "contains_gap": bool(res.contains_gap),
                "contains_defocus_pause": bool(res.contains_defocus_pause),
                "flags": list(res.flags),
                "observation_ids": obs_ids,
                "growth_ratio": res.growth_ratio,
                "elongation_ratio": res.elongation_ratio,
                "pi_channel": self.pi_channel,
                "pi_0": res.pi_0,
                "pi_max": res.pi_max,
                "pi_last": res.pi_last,
                "pi_surge_max": res.pi_surge_max,
                "pi_surge_frame": pi_surge_f,
                "pi_high_frame": pi_high_f,
                "pi_status": res.pi_status,
                "r_0": res.r_0,
                "r_last": res.r_last,
                "r_post": res.r_post,
                "delta_r": res.delta_r,
                "frame0_scores": dict(res.frame0_scores),
            }
            if res.decision == "no_division":
                # Labels without accepted observation IDs cannot support the export.
                gap = first_observation_gap(self.tracker.frames, observed, self.expected_frame_step)
                if gap or fid in self.delayed:
                    lo, hi = gap or (0, rel_last)
                    events[fid].update(
                        decision="lost", tracking_end_reason="incomplete_window", contains_gap=True,
                        lower_frame=self.baseline + lo, upper_frame=self.baseline + hi,
                        event_frame=self.baseline + hi,
                    )
        return events

