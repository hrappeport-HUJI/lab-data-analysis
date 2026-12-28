"""First-principles microcolony filamentation tracking and optical quality control.

Tracks single cells elongating into filaments inside growing 2D bacterial microcolonies
directly from raw phase-contrast frames and instance-segmentation label planes (no
external lineage database or duplicated label copies required).

Three physical principles prevent false positives:

1. **2D-monolayer optical gate** (:func:`fit_agar_background`, :func:`assess_frame`):
   Fits a 2-pass IRLS 2D quadratic surface to cell-free agar pixels (dilated outside
   colony halos), removing uneven illumination without overfitting to bright 3D phase
   halos. In-focus 2D monolayer cells remain phase-dark relative to agar; 3D buckling
   and defocus invert cell contrast and halt tracking automatically (and can halt
   upstream GPU segmentation via :func:`should_stop_segmentation`).

2. **Phase-contrast centerline septum detection** (:func:`measure_cell_optics`):
   Mask geometry alone cannot distinguish one continuous filament from 2-5 rod cells
   fused end-to-end by segmentation across bright septa. Sampling the background-
   subtracted phase image along each candidate's interior skeleton centerline rejects
   fused cell chains while excluding the final pre-division frame so genuine dividing
   filaments are kept.

3. **Kinematic lineage continuity** (:func:`track_position`):
   Vectorized drift-corrected overlap tracking follows every cell through the monolayer
   stage, recording true birth/end provenance (founder, division, merged, appeared) and
   rejecting transient merge-unmerge artifacts.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.stats import theilslopes

from microscopy.cell_length import area_length, longest_skeleton_path, measure_mask
from microscopy.colony import field_shift
from microscopy.events import first_observation_gap
from microscopy.storage import atomic_path, write_json

LABEL_OVERLAP_STRIDE = 1 << 20


@dataclass(frozen=True)
class FilamentConfig:
    """Physical and tracking thresholds for microcolony filament detection."""

    # Frame-level 2D monolayer optical gate
    bg_subsample: int = 8
    bg_halo_dilate_steps: int = 2  # 2 * 8 = 16 px outside foreground halos
    max_coverage: float = 0.40
    max_fg_bright_frac: float = 0.45
    min_frame_snr: float = 1.5
    stop_consecutive_unusable: int = 3
    min_cells_before_stop: int = 20

    # Overlap tracking
    drift_radius_px: float = 30.0
    min_overlap_frac: float = 0.30
    split_total_overlap_frac: float = 0.50
    division_length_drop: float = 0.72
    default_width_px: float = 14.0

    # Candidate selection & mask geometry QC
    filament_length_px: float = 180.0
    filament_factor: float = 2.5
    min_frames_long: int = 2
    min_track_frames: int = 4
    edge_margin_px: int = 4
    max_shape_disagreement: float = 0.18
    min_clean_fraction: float = 0.60

    # Local optical + internal phase-contrast septum QC
    local_radius_px: int = 80
    max_loc_fg_bright: float = 0.45
    min_own_snr: float = 2.0
    max_septum_prom: float = 0.42
    max_septum_peak: float = -0.35
    septum_eval_samples: int = 4


@dataclass(frozen=True)
class FrameQuality:
    """Monolayer optical diagnostics for one phase + label frame."""

    frame: int
    n_cells: int
    coverage: float
    fg_bright_frac: float
    cell_snr: float
    bg_mad: float
    cell_depth: float
    usable: bool
    reason: str = ""


def fit_agar_background(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    subsample: int = 8,
    halo_dilate_steps: int = 2,
) -> tuple[np.ndarray, float, float, dict[str, float]]:
    """Subtract a robust 2D quadratic surface fitted to cell-free agar pixels.

    Returns ``(diff, bg_mad, cell_depth, stats)`` where ``diff = image - bg_quad`` is
    float32 (negative inside phase-dark cells, positive in bright halos / 3D layers).
    """
    img = np.asarray(image, dtype=np.float32)
    lab = np.asarray(labels)
    h, w = img.shape[:2]
    fg = lab > 0
    s = max(1, int(subsample))
    if min(h, w) < s * 8:
        s = max(1, min(h, w) // 8)
    im_s = img[::s, ::s].astype(np.float64)
    fg_s = fg[::s, ::s]
    bg_s = ~ndimage.binary_dilation(fg_s, iterations=halo_dilate_steps) if halo_dilate_steps > 0 else ~fg_s
    if int(bg_s.sum()) < 50:
        bg_s = ~fg_s

    if int(bg_s.sum()) < 20:
        bg_full = np.full((h, w), float(np.median(img)), dtype=np.float32)
    else:
        ys, xs = np.nonzero(bg_s)
        yn = (ys / max(im_s.shape[0], 1)) * 2.0 - 1.0
        xn = (xs / max(im_s.shape[1], 1)) * 2.0 - 1.0
        vals = im_s[ys, xs]
        design = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])
        coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
        resid = vals - design @ coef
        mad = float(np.median(np.abs(resid - np.median(resid))) * 1.4826 + 1e-6)
        inliers = np.abs(resid) < 3.0 * mad
        if int(inliers.sum()) >= 20:
            coef, *_ = np.linalg.lstsq(design[inliers], vals[inliers], rcond=None)
        yy, xx = np.mgrid[0 : im_s.shape[0], 0 : im_s.shape[1]]
        yn_g = (yy / max(im_s.shape[0], 1)) * 2.0 - 1.0
        xn_g = (xx / max(im_s.shape[1], 1)) * 2.0 - 1.0
        bg_grid = (
            coef[0]
            + coef[1] * xn_g
            + coef[2] * yn_g
            + coef[3] * xn_g * xn_g
            + coef[4] * xn_g * yn_g
            + coef[5] * yn_g * yn_g
        ).astype(np.float32)
        bg_full = ndimage.zoom(bg_grid, (h / im_s.shape[0], w / im_s.shape[1]), order=1)
        if bg_full.shape != (h, w):
            bg_full = bg_full[:h, :w]

    diff = img - bg_full
    bg_vals = diff[::s, ::s][bg_s] if int(bg_s.sum()) >= 20 else diff[~fg]
    if bg_vals.size == 0:
        bg_vals = diff.ravel()
    bg_mad = float(np.median(np.abs(bg_vals - np.median(bg_vals))) * 1.4826 + 1e-6)
    cov = float(fg.mean()) if fg.size else 0.0
    fg_bright = float((diff[fg] > 0).mean()) if fg.any() else 0.0

    # 2 px eroded interior avoids cell-border phase halos when estimating phase-dark depth.
    eroded = (
        fg
        & (lab == np.roll(lab, 2, 0))
        & (lab == np.roll(lab, -2, 0))
        & (lab == np.roll(lab, 2, 1))
        & (lab == np.roll(lab, -2, 1))
    )
    if int(eroded.sum()) > 50:
        cell_depth = float(-np.percentile(diff[eroded], 25))
        cell_snr = float(-np.median(diff[eroded]) / bg_mad)
    elif fg.any():
        cell_depth = float(-np.percentile(diff[fg], 25))
        cell_snr = float(-np.median(diff[fg]) / bg_mad)
    else:
        cell_depth = max(bg_mad * 4.0, 1.0)
        cell_snr = 0.0

    return (
        diff,
        bg_mad,
        max(cell_depth, bg_mad * 2.0),
        {"coverage": cov, "fg_bright_frac": fg_bright, "cell_snr": cell_snr},
    )


def assess_frame(
    image: np.ndarray,
    labels: np.ndarray,
    frame: int = 0,
    cfg: FilamentConfig | None = None,
) -> tuple[FrameQuality, np.ndarray]:
    """Evaluate whether a frame is an in-focus 2D monolayer suitable for filament tracking."""
    cfg = cfg or FilamentConfig()
    lab = np.asarray(labels)
    diff, bg_mad, cell_depth, stats = fit_agar_background(
        image,
        lab,
        subsample=cfg.bg_subsample,
        halo_dilate_steps=cfg.bg_halo_dilate_steps,
    )
    max_lbl = int(lab.max()) if lab.size else 0
    n_cells = int(np.count_nonzero(np.bincount(lab.ravel(), minlength=max_lbl + 1)[1:])) if max_lbl > 0 else 0
    reasons = []
    if stats["coverage"] > cfg.max_coverage:
        reasons.append("coverage")
    if n_cells > 0 and stats["fg_bright_frac"] > cfg.max_fg_bright_frac:
        reasons.append("phase_reversal")
    if n_cells > 0 and stats["cell_snr"] < cfg.min_frame_snr:
        reasons.append("low_snr")
    fq = FrameQuality(
        frame=int(frame),
        n_cells=n_cells,
        coverage=round(stats["coverage"], 4),
        fg_bright_frac=round(stats["fg_bright_frac"], 4),
        cell_snr=round(stats["cell_snr"], 3),
        bg_mad=round(bg_mad, 3),
        cell_depth=round(cell_depth, 3),
        usable=not reasons,
        reason=",".join(reasons),
    )
    return fq, diff


def should_stop_segmentation(history: Sequence[FrameQuality], cfg: FilamentConfig | None = None) -> bool:
    """Return True when the field has persistently transitioned past the 2D monolayer regime.

    Safe against early transient defocus: does not trigger until at least one prior usable
    frame has reached ``cfg.min_cells_before_stop`` cells.
    """
    cfg = cfg or FilamentConfig()
    k = cfg.stop_consecutive_unusable
    if len(history) < k:
        return False
    if max(f.n_cells for f in history) < cfg.min_cells_before_stop:
        return False
    return all(not f.usable for f in history[-k:])


def measure_cell_optics(
    diff: np.ndarray,
    bg_mad: float,
    cell_depth: float,
    labels: np.ndarray,
    label_id: int,
    *,
    local_radius_px: int = 80,
) -> dict[str, float] | None:
    """Measure internal phase-contrast septum prominence and local monolayer contrast for one cell."""
    ys, xs = np.nonzero(labels == label_id)
    if ys.size < 30:
        return None
    h, w = diff.shape[:2]
    y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)
    mask = labels[y0:y1, x0:x1] == label_id
    sub = diff[y0:y1, x0:x1]
    path, _ = longest_skeleton_path(mask)
    if len(path) < 16:
        return None
    sub_s = ndimage.gaussian_filter(sub, 1.0)
    trim = min(5, len(path) // 6)
    interior = path[trim:-trim] if trim > 0 else path
    prof = ndimage.map_coordinates(sub_s, [interior[:, 0], interior[:, 1]], order=1)
    sp = ndimage.gaussian_filter1d(prof / max(cell_depth, 1e-6), 1.5)
    best_prom = 0.0
    best_peak = float(np.max(sp)) if sp.size else -2.0
    if len(sp) > 20:
        best_peak = -2.0
        for k in range(10, len(sp) - 10):
            prom = float(sp[k]) - max(float(np.min(sp[:k])), float(np.min(sp[k + 1 :])))
            if prom > best_prom:
                best_prom = prom
                best_peak = float(sp[k])
    cy, cx = int(ys.mean()), int(xs.mean())
    ry0, ry1 = max(0, cy - local_radius_px), min(h, cy + local_radius_px)
    rx0, rx1 = max(0, cx - local_radius_px), min(w, cx + local_radius_px)
    l_fg = labels[ry0:ry1, rx0:rx1] > 0
    l_diff = diff[ry0:ry1, rx0:rx1]
    loc_fg_bright = float((l_diff[l_fg] > 0).mean()) if l_fg.any() else 0.0
    own_snr = float(-np.median(prof) / max(bg_mad, 1e-6))
    return {
        "septum_prom": round(best_prom, 4),
        "septum_peak": round(best_peak, 4),
        "own_snr": round(own_snr, 3),
        "loc_fg_bright": round(loc_fg_bright, 4),
    }


def _time_h(times_s: Sequence[float | None], frame: int, t0: float) -> float | None:
    """Hours since ``t0``, or None when the frame has no timestamp (never the frame number)."""
    if frame >= len(times_s) or times_s[frame] is None:
        return None
    return round((float(times_s[frame]) - t0) / 3600.0, 4)


def _shift_labels(labels: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Integer-shift a label plane to align with the next frame without interpolating IDs."""
    iy, ix = int(round(dy)), int(round(dx))
    if iy == 0 and ix == 0:
        return labels
    out = np.zeros_like(labels)
    h, w = labels.shape
    src_y = slice(max(0, -iy), min(h, h - iy))
    dst_y = slice(max(0, iy), min(h, h + iy))
    src_x = slice(max(0, -ix), min(w, w - ix))
    dst_x = slice(max(0, ix), min(w, w + ix))
    if src_y.start < src_y.stop and src_x.start < src_x.stop:
        out[dst_y, dst_x] = labels[src_y, src_x]
    return out


def _overlap_links(
    prev_labels: np.ndarray,
    curr_labels: np.ndarray,
    prev_areas: np.ndarray,
    curr_areas: np.ndarray,
    dy: float,
    dx: float,
    min_overlap_frac: float,
) -> tuple[dict[int, list[tuple[int, float, float]]], dict[int, list[tuple[int, float, float]]]]:
    """Compute forward and backward overlap edges between consecutive label planes."""
    shifted = _shift_labels(prev_labels, dy, dx)
    both = (shifted > 0) & (curr_labels > 0)
    fwd: dict[int, list[tuple[int, float, float]]] = {}
    bwd: dict[int, list[tuple[int, float, float]]] = {}
    if not both.any():
        return fwd, bwd
    p_ids = shifted[both].astype(np.int64)
    c_ids = curr_labels[both].astype(np.int64)
    keys = p_ids * LABEL_OVERLAP_STRIDE + c_ids
    uniq, counts = np.unique(keys, return_counts=True)
    for key, ov in zip(uniq.tolist(), counts.tolist()):
        p = int(key // LABEL_OVERLAP_STRIDE)
        c = int(key % LABEL_OVERLAP_STRIDE)
        fp = ov / max(int(prev_areas[p]), 1)
        fc = ov / max(int(curr_areas[c]), 1)
        if fp >= min_overlap_frac or fc >= min_overlap_frac:
            fwd.setdefault(p, []).append((c, fp, fc))
            bwd.setdefault(c, []).append((p, fp, fc))
    for edges in fwd.values():
        edges.sort(key=lambda e: -(e[1] + e[2]))
    for edges in bwd.values():
        edges.sort(key=lambda e: -(e[1] + e[2]))
    return fwd, bwd


def _estimate_position_width(
    sample_frames: Sequence[np.ndarray],
    cfg: FilamentConfig,
) -> float:
    """Estimate the typical single-cell width (px) from a small sample of clean normal cells."""
    widths: list[float] = []
    for lab in sample_frames:
        slices = ndimage.find_objects(lab)
        for lbl_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub = lab[sl] == lbl_id
            area = int(sub.sum())
            if area < 120 or area > 1800:
                continue
            m = measure_mask(sub)
            if m and m["n_parts"] == 1 and m["skeleton_ends"] == 2 and m["fit_width_px"]:
                widths.append(float(m["fit_width_px"]))
                if len(widths) >= 40:
                    return float(np.median(widths))
    return float(np.median(widths)) if widths else cfg.default_width_px


def _cell_centroids_and_bboxes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[slice, slice] | None]]:
    """Fast per-label area, centroid (y, x), and bounding slices."""
    max_lbl = int(labels.max()) if labels.size else 0
    if max_lbl == 0:
        empty = np.zeros(1, dtype=np.float64)
        return np.zeros(1, dtype=np.int64), empty, empty, []
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=max_lbl + 1)
    nz = np.flatnonzero(flat)
    v = flat[nz]
    ys, xs = np.divmod(nz, labels.shape[1])
    cy = np.zeros(max_lbl + 1, dtype=np.float64)
    cx = np.zeros(max_lbl + 1, dtype=np.float64)
    present = areas > 0
    present[0] = False
    cy[present] = np.bincount(v, weights=ys, minlength=max_lbl + 1)[present] / areas[present]
    cx[present] = np.bincount(v, weights=xs, minlength=max_lbl + 1)[present] / areas[present]
    slices = ndimage.find_objects(labels)
    return areas, cy, cx, slices


def track_position(
    num_frames: int,
    phase_reader: Callable[[int], np.ndarray],
    label_reader: Callable[[int], np.ndarray | None],
    times_s: Sequence[float | None],
    *,
    field: str | int = "0",
    condition: str = "",
    cfg: FilamentConfig | None = None,
) -> dict:
    """Track microcolony filaments for one position directly from raw frames and label planes.

    Returns a dictionary containing:
      - ``field``, ``condition``, ``width_px``, ``cutoff_frame``
      - ``frame_quality``: per-frame :class:`FrameQuality` dicts + population stats
      - ``tracks``: per-candidate filament summary rows (confirmed + QC-excluded)
      - ``track_frames``: per-frame measurements for candidate filament tracks

    A track ends at its division: later frames follow one daughter and are left out of every metric.
    Frames without a timestamp have ``time_h`` None and are left out of durations and rates.
    ``untimed_long_frames`` counts those among the long frames; when it is not 0,
    ``filament_duration_h`` is a lower bound (None if fewer than two long frames have times).
    """
    cfg = cfg or FilamentConfig()
    t0 = next((float(t) for t in times_s if t is not None), 0.0)

    # Pass 1: optical monolayer gating + vectorized overlap linking across usable frames.
    fq_history: list[FrameQuality] = []
    frame_rows: list[dict] = []
    usable_frames: list[int] = []
    cutoff_frame: int | None = None

    # Active tracks: track_id -> dict(birth, end, frames=[(f, lbl, area, cy, cx)])
    next_tid = 1
    tracks: dict[int, dict] = {}
    active_by_label: dict[int, int] = {}
    prev_lab: np.ndarray | None = None
    prev_areas: np.ndarray | None = None
    sample_labs: list[np.ndarray] = []

    for f in range(num_frames):
        lab = label_reader(f)
        if lab is None:
            continue
        img = phase_reader(f)
        fq, _ = assess_frame(img, lab, frame=f, cfg=cfg)
        fq_history.append(fq)
        frame_rows.append({**asdict(fq), "time_h": _time_h(times_s, f, t0), "median_area_px": None, "median_length_px": None})

        if should_stop_segmentation(fq_history, cfg):
            cutoff_frame = f
            break
        if not fq.usable:
            continue

        usable_frames.append(f)
        if len(sample_labs) < 5 and fq.n_cells >= 5:
            sample_labs.append(lab)

        areas, cy, cx, _ = _cell_centroids_and_bboxes(lab)
        present_ids = [int(i) for i in np.flatnonzero(areas[1:]) + 1]
        if present_ids:
            frame_rows[-1]["median_area_px"] = round(float(np.median(areas[present_ids])), 1)

        if prev_lab is None or prev_areas is None:
            for lbl in present_ids:
                tid = next_tid
                next_tid += 1
                tracks[tid] = {
                    "track": tid,
                    "birth": "founder" if f == 0 else "appeared",
                    "end": "cutoff",
                    "division_frame": None,
                    "obs": [(f, lbl, int(areas[lbl]), float(cy[lbl]), float(cx[lbl]))],
                }
                active_by_label[lbl] = tid
        else:
            dy, dx = field_shift(prev_lab, lab, radius=cfg.drift_radius_px)
            fwd, bwd = _overlap_links(prev_lab, lab, prev_areas, areas, dy, dx, cfg.min_overlap_frac)
            new_active: dict[int, int] = {}
            used_curr: set[int] = set()

            for p_lbl, tid in active_by_label.items():
                children = fwd.get(p_lbl, [])
                if not children:
                    tracks[tid]["end"] = "disappeared"
                    continue
                if len(children) == 1:
                    c_lbl, fp, fc = children[0]
                    parents = bwd.get(c_lbl, [])
                    if len(parents) == 1:
                        # Clean 1-to-1 continuation
                        tracks[tid]["obs"].append((f, c_lbl, int(areas[c_lbl]), float(cy[c_lbl]), float(cx[c_lbl])))
                        new_active[c_lbl] = tid
                        used_curr.add(c_lbl)
                    else:
                        # Multiple previous cells merged into c_lbl
                        tracks[tid]["end"] = "merged"
                else:
                    # 1-to-many split: check whether children genuinely partition parent (division)
                    tot_fp = sum(e[1] for e in children)
                    strong_children = [e for e in children if e[2] >= cfg.min_overlap_frac]
                    if len(strong_children) >= 2 and tot_fp >= cfg.split_total_overlap_frac:
                        tracks[tid]["end"] = "divided"
                        tracks[tid]["division_frame"] = f
                        for c_lbl, _, _ in strong_children:
                            if c_lbl in used_curr:
                                continue
                            ctid = next_tid
                            next_tid += 1
                            tracks[ctid] = {
                                "track": ctid,
                                "birth": "division",
                                "end": "cutoff",
                                "division_frame": None,
                                "obs": [(f, c_lbl, int(areas[c_lbl]), float(cy[c_lbl]), float(cx[c_lbl]))],
                            }
                            new_active[c_lbl] = ctid
                            used_curr.add(c_lbl)
                    else:
                        # Keep dominant child if one carries the cell
                        c_lbl = children[0][0]
                        if len(bwd.get(c_lbl, [])) == 1 and c_lbl not in used_curr:
                            tracks[tid]["obs"].append((f, c_lbl, int(areas[c_lbl]), float(cy[c_lbl]), float(cx[c_lbl])))
                            new_active[c_lbl] = tid
                            used_curr.add(c_lbl)
                        else:
                            tracks[tid]["end"] = "disappeared"

            # Any remaining current cells either came from a merge or newly appeared
            for c_lbl in present_ids:
                if c_lbl in used_curr:
                    continue
                parents = bwd.get(c_lbl, [])
                birth = "merged" if len(parents) >= 2 else ("division" if len(parents) == 1 else "appeared")
                tid = next_tid
                next_tid += 1
                tracks[tid] = {
                    "track": tid,
                    "birth": birth,
                    "end": "cutoff",
                    "division_frame": None,
                    "obs": [(f, c_lbl, int(areas[c_lbl]), float(cy[c_lbl]), float(cx[c_lbl]))],
                }
                new_active[c_lbl] = tid

            active_by_label = new_active

        prev_lab = lab
        prev_areas = areas

    width_px = _estimate_position_width(sample_labs, cfg)
    for fr in frame_rows:
        if fr["median_area_px"] is not None:
            fr["median_length_px"] = round(area_length(fr["median_area_px"], width_px), 2)

    pop_med_lengths = [fr["median_length_px"] for fr in frame_rows if fr["usable"] and fr["median_length_px"]]
    pop_med_len = float(np.median(pop_med_lengths)) if pop_med_lengths else 60.0
    length_threshold = max(cfg.filament_length_px, cfg.filament_factor * pop_med_len)

    # Filter to tracks whose area-derived length ever reaches the filament threshold.
    candidates: list[dict] = []
    need_frames: set[int] = set()
    for tr in tracks.values():
        max_len = max(area_length(area, width_px) for _, _, area, _, _ in tr["obs"])
        if max_len >= length_threshold:
            candidates.append(tr)
            for f, _, _, _, _ in tr["obs"]:
                need_frames.add(f)

    # Pass 2: measure mask geometry + phase-contrast septum optics ONLY on candidate tracks.
    frame_cache: dict[int, tuple[np.ndarray, np.ndarray, FrameQuality]] = {}
    for f in sorted(need_frames):
        lab = label_reader(f)
        if lab is None:
            continue
        img = phase_reader(f)
        fq, diff = assess_frame(img, lab, frame=f, cfg=cfg)
        frame_cache[f] = (lab, diff, fq)

    track_rows: list[dict] = []
    track_frame_rows: list[dict] = []
    for tr in sorted(candidates, key=lambda r: r["track"]):
        tid = tr["track"]
        obs_rows: list[dict] = []
        for f, lbl, area, cy_v, cx_v in tr["obs"]:
            if f not in frame_cache:
                continue
            lab, diff, fq = frame_cache[f]
            h, w = lab.shape[:2]
            ys, xs = np.nonzero(lab == lbl)
            if ys.size == 0:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            touches_edge = (
                y0 <= cfg.edge_margin_px
                or x0 <= cfg.edge_margin_px
                or y1 >= h - cfg.edge_margin_px
                or x1 >= w - cfg.edge_margin_px
            )
            sub_mask = lab[y0:y1, x0:x1] == lbl
            geom = measure_mask(sub_mask)
            if geom is None:
                continue
            length_px = round(area_length(geom["area_px"], width_px), 2)
            clean_shape = (
                geom["n_parts"] == 1
                and geom["skeleton_ends"] == 2
                and abs(geom["centerline_px"] / max(length_px, 1.0) - 1.0) <= cfg.max_shape_disagreement
            )
            row = {
                "field": str(field),
                "condition": condition,
                "track": tid,
                "frame": f,
                "time_h": _time_h(times_s, f, t0),
                "label_id": lbl,
                "y": round(cy_v, 1),
                "x": round(cx_v, 1),
                "length_px": length_px,
                "is_long": length_px >= length_threshold,
                "clean_shape": clean_shape,
                "touches_edge": touches_edge,
                "septum_prom": None,
                "septum_peak": None,
                "own_snr": None,
                "loc_fg_bright": None,
                **geom,
            }
            obs_rows.append(row)

        if not obs_rows:
            continue

        # Detect length-drop division inside the track if overlap linking didn't already split it
        if tr["end"] != "divided":
            for i in range(1, len(obs_rows)):
                if obs_rows[i - 1]["is_long"] and obs_rows[i]["length_px"] <= cfg.division_length_drop * obs_rows[i - 1]["length_px"]:
                    tr["end"] = "divided"
                    tr["division_frame"] = obs_rows[i]["frame"]
                    # From here on the label is one daughter: its growth is not the filament's.
                    obs_rows = obs_rows[:i]
                    break

        long_rows = [r for r in obs_rows if r["is_long"]]
        eval_rows = long_rows if long_rows else obs_rows[-2:]
        # Exclude the final frame right before a tracked division (genuine filaments form a septum there)
        if tr["end"] == "divided" and len(eval_rows) >= 3:
            eval_rows = eval_rows[:-1]
        elif len(eval_rows) >= 3 and tr["division_frame"] is not None:
            eval_rows = [r for r in eval_rows if r["frame"] < tr["division_frame"]] or eval_rows[:-1]

        sample_idx = np.unique(
            np.linspace(0, len(eval_rows) - 1, min(cfg.septum_eval_samples, len(eval_rows))).round().astype(int)
        )
        optics_list = []
        for idx in sample_idx:
            r = eval_rows[int(idx)]
            lab, diff, fq = frame_cache[r["frame"]]
            opt = measure_cell_optics(
                diff,
                fq.bg_mad,
                fq.cell_depth,
                lab,
                r["label_id"],
                local_radius_px=cfg.local_radius_px,
            )
            if opt is not None:
                r.update(opt)
                optics_list.append(opt)

        track_frame_rows.extend(obs_rows)

        # Track-level metrics and QC flags
        peak_row = max(obs_rows, key=lambda r: r["length_px"])
        first_long = long_rows[0] if long_rows else peak_row
        # Frames without a timestamp cannot bound a duration; the span of the timed ones is a lower bound.
        timed_long = [r["time_h"] for r in (long_rows or [peak_row]) if r["time_h"] is not None]
        untimed_long = len(long_rows or [peak_row]) - len(timed_long)
        duration_h = None
        if timed_long and (len(timed_long) >= 2 or not untimed_long):
            duration_h = round(timed_long[-1] - timed_long[0], 4)
        clean_frac = float(np.mean([r["clean_shape"] for r in long_rows])) if long_rows else 0.0
        any_edge = any(r["touches_edge"] for r in long_rows)

        # Elongation rate up to peak length
        grow_rows = [r for r in obs_rows if r["frame"] <= peak_row["frame"] and r["clean_shape"] and r["time_h"] is not None]
        elong_rate = None
        if len(grow_rows) >= 3:
            t_arr = np.array([r["time_h"] for r in grow_rows], dtype=float)
            l_arr = np.array([r["length_px"] for r in grow_rows], dtype=float)
            if np.ptp(t_arr) > 0:
                elong_rate = round(float(theilslopes(np.log(l_arr), t_arr)[0]), 4)

        min_prom = float(np.min([o["septum_prom"] for o in optics_list])) if optics_list else None
        med_prom = float(np.median([o["septum_prom"] for o in optics_list])) if optics_list else None
        med_peak = float(np.median([o["septum_peak"] for o in optics_list])) if optics_list else None
        med_own_snr = float(np.median([o["own_snr"] for o in optics_list])) if optics_list else None
        med_loc_bright = float(np.median([o["loc_fg_bright"] for o in optics_list])) if optics_list else None

        qc_flags: list[str] = []
        if len(long_rows) < cfg.min_frames_long or len(obs_rows) < cfg.min_track_frames:
            qc_flags.append("brief")
        if any_edge:
            qc_flags.append("edge")
        if clean_frac < cfg.min_clean_fraction:
            qc_flags.append("shape")
        if tr["birth"] == "merged":
            qc_flags.append("merged_birth")
        if med_loc_bright is None or med_loc_bright > cfg.max_loc_fg_bright or (med_own_snr is not None and med_own_snr < cfg.min_own_snr):
            qc_flags.append("monolayer")
        if min_prom is None or min_prom > cfg.max_septum_prom or (med_peak is not None and med_peak > cfg.max_septum_peak):
            qc_flags.append("septum")

        track_rows.append(
            {
                "field": str(field),
                "condition": condition,
                "track": tid,
                "birth": tr["birth"],
                "end": tr["end"],
                "confirmed": not qc_flags,
                "qc_flags": " ".join(qc_flags),
                "frames": len(obs_rows),
                "frames_long": len(long_rows),
                "first_frame": obs_rows[0]["frame"],
                "first_long_frame": first_long["frame"],
                "max_frame": peak_row["frame"],
                "last_frame": obs_rows[-1]["frame"],
                "division_frame": tr["division_frame"],
                "start_h": first_long["time_h"],
                "max_h": peak_row["time_h"],
                "filament_duration_h": duration_h,
                "untimed_long_frames": untimed_long,
                "width_px": round(width_px, 2),
                "first_length_px": obs_rows[0]["length_px"],
                "max_length_px": peak_row["length_px"],
                "elongation_rate_per_h": elong_rate,
                "clean_fraction_long": round(clean_frac, 3),
                "septum_prom": None if min_prom is None else round(min_prom, 4),
                "med_septum_prom": None if med_prom is None else round(med_prom, 4),
                "septum_peak": None if med_peak is None else round(med_peak, 4),
                "own_snr": None if med_own_snr is None else round(med_own_snr, 3),
                "loc_fg_bright": None if med_loc_bright is None else round(med_loc_bright, 4),
                "x": peak_row["x"],
                "y": peak_row["y"],
            }
        )

    return {
        "field": str(field),
        "condition": condition,
        "width_px": round(width_px, 2),
        "pop_median_length_px": round(pop_med_len, 2),
        "length_threshold_px": round(length_threshold, 2),
        "cutoff_frame": cutoff_frame,
        "num_frames": num_frames,
        "n_usable_frames": len(usable_frames),
        "frame_quality": frame_rows,
        "tracks": track_rows,
        "track_frames": track_frame_rows,
    }


def combine_positions(results: Sequence[dict]) -> dict:
    """Pool per-position filament tracking results by condition."""
    all_tracks = [t for res in results for t in res.get("tracks", ())]
    confirmed = [t for t in all_tracks if t.get("confirmed")]
    by_cond: dict[str, list[dict]] = {}
    pos_counts: dict[str, list[int]] = {}
    for res in results:
        cond = str(res.get("condition") or "")
        n_conf = sum(1 for t in res.get("tracks", ()) if t.get("confirmed"))
        pos_counts.setdefault(cond, []).append(n_conf)
    for t in confirmed:
        by_cond.setdefault(str(t.get("condition") or ""), []).append(t)

    summary = {}
    for cond in sorted(pos_counts):
        grp = by_cond.get(cond, [])
        counts = pos_counts[cond]
        durations = [t["filament_duration_h"] for t in grp if t.get("filament_duration_h") is not None]
        rates = [t["elongation_rate_per_h"] for t in grp if t.get("elongation_rate_per_h") is not None]
        summary[cond] = {
            "n_positions": len(counts),
            "n_confirmed": len(grp),
            "n_candidates": sum(1 for t in all_tracks if str(t.get("condition") or "") == cond),
            "median_per_position": float(np.median(counts)) if counts else 0.0,
            "mean_per_position": round(float(np.mean(counts)), 2) if counts else 0.0,
            "median_max_length_px": round(float(np.median([t["max_length_px"] for t in grp])), 1) if grp else None,
            "median_duration_h": round(float(np.median(durations)), 3) if durations else None,
            "median_elongation_rate_per_h": round(float(np.median(rates)), 3) if rates else None,
            "divided_fraction": round(float(np.mean([t["end"] == "divided" for t in grp])), 3) if grp else None,
        }
    return {
        "conditions": summary,
        "confirmed": confirmed,
        "candidates": all_tracks,
    }


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as fh:
        if not rows:
            return
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)


def build_viewer_cache(
    results: Sequence[dict],
    times_by_field: Mapping[str, Sequence[float | None]],
    out_dir: str | Path,
    *,
    label_readers: Mapping[str, Callable[[int], np.ndarray | None]] | None = None,
    base_cache_dir: str | Path | None = None,
) -> Path:
    """Write a clean Position Viewer cache (``positions.json``, ``tracking.json``, ``explorer_metrics.csv``).

    If ``label_readers`` is supplied, writes per-frame contour overlays ``a-<frame>.json``,
    ``u-<frame>.json``, and ``anchors.json`` for every candidate filament track.
    If ``base_cache_dir`` is supplied (an existing Position Viewer cache for the same
    acquisition), hardlinks image stacks, histograms, and ``channels.json`` from it and
    maps acquisition frames onto the viewer's frame index so the output can be served
    directly by ``python -m microscopy.position_viewer serve``.
    """
    import os
    import shutil
    from skimage.measure import find_contours
    from microscopy.position_viewer.cache import _anchors_from_assigned_frame, _write_cache_identity

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    base_root = Path(base_cache_dir) if base_cache_dir is not None else None
    positions_meta: list[dict] = []
    explorer_rows: list[dict] = []

    for res in results:
        pos = str(res["field"])
        cond = str(res.get("condition") or "")
        tracks = sorted(
            res.get("tracks") or [],
            key=lambda t: (not bool(t.get("confirmed")), -float(t.get("max_length_px") or 0.0)),
        )
        tframes = res.get("track_frames") or []
        pos_dir = root / pos
        pos_dir.mkdir(parents=True, exist_ok=True)

        base_tracking: dict = {}
        if base_root is not None and (base_root / pos).is_dir():
            src_dir = base_root / pos
            for item in src_dir.iterdir():
                if (item.suffix == ".npy" and item.name != "colony.npy") or item.name.endswith("-hist.json") or item.name == "channels.json":
                    dst_item = pos_dir / item.name
                    if not dst_item.exists():
                        try:
                            os.link(item, dst_item)
                        except OSError:
                            with atomic_path(dst_item) as temporary:
                                shutil.copy2(item, temporary)
            bt_path = src_dir / "tracking.json"
            if bt_path.is_file():
                base_tracking = json.loads(bt_path.read_bytes())

        acq_frames = base_tracking.get("frames")
        vidx = {int(a): i for i, a in enumerate(acq_frames)} if acq_frames else None
        times = list(base_tracking.get("times") or times_by_field.get(pos) or [])
        n_viewer_frames = len(acq_frames) if acq_frames else len(times)

        if base_tracking.get("height") and base_tracking.get("width") and n_viewer_frames > 0:
            h_img, w_img = int(base_tracking["height"]), int(base_tracking["width"])
            colony_path = pos_dir / "colony.npy"
            if not colony_path.exists():
                with atomic_path(colony_path) as temporary:
                    np.lib.format.open_memmap(
                        temporary, mode="w+", dtype=np.uint8, shape=(n_viewer_frames, h_img, (w_img + 7) // 8)
                    ).flush()

        def _map_frame(f_acq: int | None) -> int | None:
            if f_acq is None:
                return None
            if vidx is None:
                return int(f_acq)
            if int(f_acq) in vidx:
                return vidx[int(f_acq)]
            return min(vidx.values(), key=lambda i: abs(int(acq_frames[i]) - int(f_acq)))

        records: list[dict] = []
        track_to_rec: dict[int, int] = {}
        # An analysis prefix can end before the viewer recording. Both the
        # acquisition and the analysis must support a full-window negative.
        window = range(max(res.get("num_frames", 0), n_viewer_frames,
                           int(acq_frames[-1]) + 1 if acq_frames else 0))
        usable = {q["frame"] for q in res.get("frame_quality", ()) if q["usable"]}
        observed: dict[int, set[int]] = {}
        for row in tframes:
            if row["frame"] in usable:
                observed.setdefault(row["track"], set()).add(row["frame"])
        for idx, tr in enumerate(tracks):
            track_to_rec[int(tr["track"])] = idx
            if not tr["confirmed"]:
                decision = "excluded"
                ev_acq = tr["max_frame"]
            elif tr["end"] == "divided":
                decision = "divided"
                ev_acq = tr["division_frame"] if tr["division_frame"] is not None else tr["last_frame"]
            elif (tr["end"] == "cutoff" and res.get("cutoff_frame") is None
                  and tr["birth"] == "founder" and tr["first_frame"] == 0
                  and tr["last_frame"] == len(window) - 1
                  and first_observation_gap(window, observed.get(tr["track"], set())) is None):
                decision = "no_division"
                ev_acq = tr["last_frame"]
            else:
                decision = "unresolved"
                ev_acq = tr["last_frame"]

            f_base = _map_frame(tr["first_frame"])
            f_div = _map_frame(tr["division_frame"]) if decision == "divided" else None
            f_last = _map_frame(tr["last_frame"])
            f_ev = _map_frame(ev_acq)
            f_last_single = (
                max(f_base or 0, f_div - 1)
                if decision == "divided" and f_div is not None
                else f_last
            )

            fid = f"T{tr['track']}"
            rec = {
                "founder_id": fid,
                "decision": decision,
                "reviewed": False,
                "is_doublet": False,
                "baseline_frame": f_base,
                "division_frame": f_div,
                "last_single_frame": f_last_single,
                "last_valid_frame": f_last,
                "event_frame": f_ev,
                "x": tr["x"],
                "y": tr["y"],
                "excluded_reason": tr["qc_flags"] if decision == "excluded" else None,
                "tracking_end_reason": tr["end"],
                "max_length_px": tr["max_length_px"],
                "filament_duration_h": tr["filament_duration_h"],
                "elongation_rate_per_h": tr["elongation_rate_per_h"],
                "septum_prom": tr["septum_prom"],
                "frames_long": tr["frames_long"],
                "birth": tr["birth"],
            }
            records.append(rec)
            explorer_rows.append(
                {
                    "id": f"{pos}:{idx}",
                    "founder_id": fid,
                    "pos": pos,
                    "condition": cond,
                    "max_length_px": tr["max_length_px"],
                    "filament_duration_h": "" if tr["filament_duration_h"] is None else tr["filament_duration_h"],
                    "elongation_rate_per_h": "" if tr["elongation_rate_per_h"] is None else tr["elongation_rate_per_h"],
                    "septum_prom": "" if tr["septum_prom"] is None else tr["septum_prom"],
                    "septum_peak": "" if tr["septum_peak"] is None else tr["septum_peak"],
                    "own_snr": "" if tr["own_snr"] is None else tr["own_snr"],
                    "loc_fg_bright": "" if tr["loc_fg_bright"] is None else tr["loc_fg_bright"],
                    "frames_long": tr["frames_long"],
                    "birth": tr["birth"],
                    "qc_flags": tr["qc_flags"] or "confirmed",
                }
            )

        cutoff_v = _map_frame(res.get("cutoff_frame"))
        tracking_payload = dict(base_tracking)
        tracking_payload.update(
            {
                "pos": pos,
                "condition": cond,
                "preset": "filament_tracks",
                "times": times,
                "cutoff_frame": cutoff_v,
                "analysed_to_frame": cutoff_v,
                "note": (
                    f"First-principles filament tracks (microscopy.filaments). "
                    f"Monolayer cutoff at acquisition frame {res.get('cutoff_frame')}."
                ),
                "records": records,
            }
        )
        write_json(pos_dir / "tracking.json", tracking_payload, indent=None)

        assigned: dict[int, dict[str, list]] = {i: {} for i in range(n_viewer_frames)}
        if label_readers is not None and pos in label_readers:
            reader = label_readers[pos]
            by_frame: dict[int, list[tuple[int, int]]] = {}
            for tf in tframes:
                ridx = track_to_rec.get(int(tf["track"]))
                if ridx is not None:
                    by_frame.setdefault(int(tf["frame"]), []).append((ridx, int(tf["label_id"])))
            for f_acq, pairs in by_frame.items():
                i_v = _map_frame(f_acq)
                if i_v is None:
                    continue
                lab = reader(f_acq)
                if lab is None:
                    continue
                boxes = ndimage.find_objects(lab)
                frame_polys: dict[str, list] = {}
                for ridx, lbl_id in pairs:
                    if lbl_id <= 0 or lbl_id > len(boxes) or boxes[lbl_id - 1] is None:
                        continue
                    ys_sl, xs_sl = boxes[lbl_id - 1]
                    sub = np.pad((lab[ys_sl, xs_sl] == lbl_id).astype(np.float32), 1)
                    polys = [
                        [[round(float(c[1] + xs_sl.start - 1), 1), round(float(c[0] + ys_sl.start - 1), 1)] for c in cont[::2]]
                        for cont in find_contours(sub, 0.5)
                        if len(cont) >= 3
                    ]
                    if polys:
                        frame_polys[str(ridx)] = polys
                assigned[i_v] = frame_polys

        previous = [[r["x"], r["y"]] for r in records]
        anchors = []
        for i in range(n_viewer_frames):
            write_json(pos_dir / f"a-{i}.json", assigned.get(i, {}), indent=None)
            write_json(pos_dir / f"u-{i}.json", [], indent=None)
            anchors.append(_anchors_from_assigned_frame(previous, assigned.get(i, {})))
        write_json(pos_dir / "anchors.json", anchors, indent=None)

        n_conf = sum(1 for t in tracks if t["confirmed"])
        n_tot = len(tracks)
        label = (
            f"Pos {pos} · {cond} · {n_conf} confirmed ({n_tot} candidates)"
            if cond
            else f"Pos {pos} · {n_conf} confirmed ({n_tot} candidates)"
        )
        positions_meta.append({"pos": pos, "condition": cond, "label": label})

    write_json(root / "positions.json", positions_meta)
    _write_csv(root / "explorer_metrics.csv", explorer_rows)
    _write_cache_identity(root)
    return root
