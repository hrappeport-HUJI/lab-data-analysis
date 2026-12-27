"""Plate background model and colour-difference (ΔE) foreground.

The agar between the droplets is guaranteed bare, so a smooth polynomial fitted
in CIELAB to those inter-spot gaps (robustly, on a ~4 px/mm copy of the plate)
gives the expected agar colour under every spot: illumination gradients,
vignetting and agar tint are removed in one step.  Foreground is the per-pixel
CIELAB distance from that model.  ΔE is unsigned, so colonies lighter, darker
or differently coloured than the agar (cream on amber LB, white on grey,
magenta on chromogenic) are all found without guessing a polarity.  The v1
"flip to the more chromatic class" rule, which inverted the mask on amber agar,
is gone, and so is the crop-median background that failed on confluent spots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab

from bacounter.config import CountConfig
from bacounter.grid import nearest_spot_distance, spot_center
from bacounter.model import GridSpec
from bacounter.plate_detect import block_mean

CHI3_MEDIAN = 1.5382  # median of |N(0, I_3)|; converts median ΔE of noise to sigma


@dataclass
class BackgroundModel:
    coeffs: np.ndarray  # (n_terms, 3) LAB
    center: tuple
    scale: float
    degree: int
    noise_sigma: float
    n_samples: int

    def evaluate(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        X = _design((np.asarray(xs, float) - self.center[0]) / self.scale,
                    (np.asarray(ys, float) - self.center[1]) / self.scale, self.degree)
        return (X @ self.coeffs).reshape(np.shape(xs) + (3,))


def _design(xn: np.ndarray, yn: np.ndarray, degree: int) -> np.ndarray:
    xn = np.ravel(xn)
    yn = np.ravel(yn)
    cols = [xn**i * yn**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    return np.stack(cols, axis=1)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0))


@dataclass
class LowRes:
    lab: np.ndarray
    xs: np.ndarray  # full-resolution x of each low-res pixel centre
    ys: np.ndarray
    saturated: np.ndarray
    inside: np.ndarray  # inside the plate, inset from the walls
    px_per_mm: float  # of the low-res copy


def plate_lowres(img: np.ndarray, quad, px_per_mm: float, cfg: CountConfig) -> LowRes:
    q = np.asarray(quad, dtype=float)
    H, W = img.shape[:2]
    f = max(1, int(round(px_per_mm / cfg.background_px_per_mm)))
    x0 = max(0, int(np.floor(q[:, 0].min())))
    y0 = max(0, int(np.floor(q[:, 1].min())))
    x1 = min(W, int(np.ceil(q[:, 0].max())) + 1)
    y1 = min(H, int(np.ceil(q[:, 1].max())) + 1)
    if x1 - x0 < 2 * f or y1 - y0 < 2 * f:
        raise ValueError("plate lies outside the image")
    region = img[y0:y1, x0:x1]
    small = block_mean(region, f)
    sat = block_mean((region.min(axis=2) >= cfg.saturation_level).astype(np.uint8), f) > 0.2
    h, w = small.shape[:2]
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    xs = x0 + (jj + 0.5) * f - 0.5
    ys = y0 + (ii + 0.5) * f - 0.5
    plate_long, plate_short = (float(v) for v in cfg.plate_size_mm)
    ex = (q[1] - q[0]) / plate_long
    ey = (q[3] - q[0]) / plate_short
    M = np.linalg.inv(np.array([ex, ey]).T)
    u = M[0, 0] * (xs - q[0, 0]) + M[0, 1] * (ys - q[0, 1])
    v = M[1, 0] * (xs - q[0, 0]) + M[1, 1] * (ys - q[0, 1])
    inset = cfg.wall_inset_mm
    inside = (u >= inset) & (u <= plate_long - inset) & (v >= inset) & (v <= plate_short - inset)
    return LowRes(rgb_to_lab(small), xs, ys, sat, inside, px_per_mm / f)


def fit_background(low: LowRes, grid: GridSpec, px_per_mm: float, cfg: CountConfig) -> BackgroundModel:
    drop_r = cfg.drop_diameter_mm / 2.0 * px_per_mm
    gap = low.inside & ~low.saturated
    gap &= nearest_spot_distance(grid, low.xs, low.ys) > drop_r + cfg.gap_margin_mm * px_per_mm
    xs, ys, lab = low.xs[gap], low.ys[gap], low.lab[gap]
    center = (float(low.xs.mean()), float(low.ys.mean()))
    scale = float(max(float(np.ptp(low.xs)), float(np.ptp(low.ys)), 1.0) / 2.0)
    degree = int(cfg.background_degree)
    if xs.size < 3 * (degree + 1) * (degree + 2):
        degree = 0
    if xs.size == 0:
        xs, ys, lab = low.xs[low.inside], low.ys[low.inside], low.lab[low.inside]
        if xs.size == 0:
            xs, ys, lab = low.xs.ravel(), low.ys.ravel(), low.lab.reshape(-1, 3)
    X = _design((xs - center[0]) / scale, (ys - center[1]) / scale, degree)
    keep = np.ones(xs.size, dtype=bool)
    coeffs = np.zeros((X.shape[1], 3))
    for _ in range(4):
        coeffs, *_ = np.linalg.lstsq(X[keep], lab[keep], rcond=None)
        de = np.linalg.norm(lab - X @ coeffs, axis=1)
        med = float(np.median(de[keep])) if keep.any() else 0.0
        new_keep = de <= max(3.0 * med, 1.0)
        if new_keep.sum() < X.shape[1] or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    de = np.linalg.norm(lab - X @ coeffs, axis=1)
    noise = float(np.median(de[keep]) / CHI3_MEDIAN) if keep.any() else 0.0
    return BackgroundModel(coeffs, center, scale, degree, noise, int(keep.sum()))


def lowres_delta_e(low: LowRes, model: BackgroundModel) -> np.ndarray:
    return np.linalg.norm(low.lab - model.evaluate(low.xs, low.ys), axis=-1)


def grid_observations(low: LowRes, de: np.ndarray, grid: GridSpec, px_per_mm: float,
                      cfg: CountConfig) -> list:
    """Foreground centroid near each seeded spot, for :func:`grid.refine_grid`."""
    thr = max(cfg.min_delta_e, cfg.noise_k * max(_lowres_noise(de, low), 0.5))
    fg = (de > thr) & low.inside & ~low.saturated
    drop_r = cfg.drop_diameter_mm / 2.0 * px_per_mm
    search = drop_r + 1.0 * px_per_mm
    drop_area_mm2 = np.pi * (cfg.drop_diameter_mm / 2.0) ** 2
    colony_area_mm2 = np.pi * (cfg.typical_colony_diameter_mm / 2.0) ** 2
    pix_mm2 = 1.0 / low.px_per_mm**2
    obs = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            cx, cy = spot_center(grid, r, c)
            sel = fg & ((low.xs - cx) ** 2 + (low.ys - cy) ** 2 <= search**2)
            n = int(sel.sum())
            if n == 0:
                continue
            area_mm2 = n * pix_mm2
            if area_mm2 < 0.5 * colony_area_mm2:
                continue
            w = de[sel]
            obs.append({
                "row": r,
                "col": c,
                "x": float((low.xs[sel] * w).sum() / w.sum()),
                "y": float((low.ys[sel] * w).sum() / w.sum()),
                "weight": float(min(area_mm2 / colony_area_mm2, 30.0)),
                "filled": bool(area_mm2 >= 0.25 * drop_area_mm2),
            })
    return obs


def _lowres_noise(de: np.ndarray, low: LowRes) -> float:
    vals = de[low.inside]
    return float(np.median(vals) / CHI3_MEDIAN) if vals.size else 0.0


def _local_plane(diff: np.ndarray, gap: np.ndarray, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Robust per-channel plane a + b*x + c*y through the gap pixels of one cell."""
    h, w = gap.shape
    xn = (xx - w / 2.0) / max(w, 1)
    yn = (yy - h / 2.0) / max(h, 1)
    A = np.stack([np.ones(int(gap.sum())), xn[gap], yn[gap]], axis=1)
    B = diff[gap]
    keep = np.ones(len(B), dtype=bool)
    sol = np.zeros((3, 3))
    for _ in range(2):
        sol, *_ = np.linalg.lstsq(A[keep], B[keep], rcond=None)
        res = np.linalg.norm(B - A @ sol, axis=1)
        new_keep = res <= max(3.0 * float(np.median(res)), 1.0)
        if new_keep.sum() < 20:
            break
        keep = new_keep
    full = np.stack([np.ones_like(xn), xn, yn], axis=-1)
    return full @ sol


@dataclass
class SpotSignal:
    rgb: np.ndarray
    delta_e: np.ndarray
    saturated: np.ndarray
    drop: np.ndarray  # round droplet ROI
    origin: tuple  # (x0, y0) of the crop in the image
    center: tuple  # spot centre in crop coordinates
    drop_radius_px: float
    noise_sigma: float
    threshold: float
    low_threshold: float


def spot_signal(img: np.ndarray, window, center_xy, model: BackgroundModel, px_per_mm: float,
                cfg: CountConfig) -> Optional[SpotSignal]:
    x0, y0, x1, y1 = window
    crop = img[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 3:
        return None
    lab = rgb_to_lab(crop)
    h, w = crop.shape[:2]
    jj, ii = np.meshgrid(np.arange(w) + x0, np.arange(h) + y0)
    diff = lab - model.evaluate(jj, ii)
    cx, cy = center_xy[0] - x0, center_xy[1] - y0
    drop_r = cfg.drop_diameter_mm / 2.0 * px_per_mm
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    gap = rr > drop_r + cfg.gap_margin_mm * px_per_mm
    saturated = crop.min(axis=2) >= cfg.saturation_level
    gap &= ~saturated
    if gap.sum() >= 50:  # local planar correction fitted on this cell's own bare corners
        diff = diff - _local_plane(diff, gap, xx, yy)
    sigma = max(0.5, 0.03 * px_per_mm)
    diff = np.stack([ndi.gaussian_filter(diff[..., k], sigma) for k in range(3)], axis=-1)
    de = np.linalg.norm(diff, axis=-1)
    if gap.sum() >= 50:
        noise = float(np.median(de[gap]) / CHI3_MEDIAN)
    else:
        noise = model.noise_sigma
    hi = max(cfg.min_delta_e, cfg.noise_k * noise)
    lo = max(cfg.hysteresis_low_frac * hi, 0.6 * cfg.noise_k * noise)
    return SpotSignal(
        rgb=crop, delta_e=de, saturated=saturated, drop=rr <= drop_r, origin=(x0, y0),
        center=(float(cx), float(cy)), drop_radius_px=float(drop_r), noise_sigma=noise,
        threshold=float(hi), low_threshold=float(lo),
    )
