"""Affine 8x12 grid: SBS seed, refinement to the detected spots, droplet ROI.

``centre(r, c) = origin + c * col_vec + r * row_vec`` covers translation,
rotation, scale and skew.  The seed places A1 at the SBS offset from the plate's
A1 corner with a 9 mm pitch.  Refinement fits the same affine model to the
centroids of the foreground found near each seeded spot (weighted by how much
there is) and records the RMS residual in mm, measured on well-filled spots
whose centroid is a reliable drop centre.

Counting happens inside a round droplet mask per spot, not a square cell, so a
lawn fills its ROI and a neighbour's colonies stay outside it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from bacounter import COLS, ROWS
from bacounter.config import CountConfig
from bacounter.model import GridSpec, well_label


def seed_grid(quad, cfg: Optional[CountConfig] = None) -> GridSpec:
    cfg = cfg or CountConfig()
    q = np.asarray(quad, dtype=float)
    plate_long, plate_short = (float(v) for v in cfg.plate_size_mm)
    ex = (q[1] - q[0]) / plate_long  # px per mm along the columns direction
    ey = (q[3] - q[0]) / plate_short  # px per mm along the rows direction
    ax, ay = (float(v) for v in cfg.a1_offset_mm)
    origin = q[0] + ex * ax + ey * ay
    return GridSpec(
        origin=origin.tolist(),
        col_vec=(ex * cfg.pitch_mm).tolist(),
        row_vec=(ey * cfg.pitch_mm).tolist(),
        rows=ROWS,
        cols=COLS,
        source="seed",
    )


def spot_center(grid: GridSpec, row: int, col: int) -> np.ndarray:
    return np.asarray(grid.origin) + col * np.asarray(grid.col_vec) + row * np.asarray(grid.row_vec)


def spot_centers(grid: GridSpec) -> dict:
    return {well_label(r, c): spot_center(grid, r, c) for r in range(grid.rows) for c in range(grid.cols)}


def pitch_px(grid: GridSpec) -> float:
    return float((np.linalg.norm(grid.col_vec) + np.linalg.norm(grid.row_vec)) / 2.0)


def to_grid_coords(grid: GridSpec, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse affine: image (x, y) -> fractional (col, row)."""
    M = np.array([grid.col_vec, grid.row_vec], dtype=float).T  # columns: col_vec, row_vec
    inv = np.linalg.inv(M)
    dx = xs - grid.origin[0]
    dy = ys - grid.origin[1]
    c = inv[0, 0] * dx + inv[0, 1] * dy
    r = inv[1, 0] * dx + inv[1, 1] * dy
    return c, r


def nearest_spot_distance(grid: GridSpec, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Distance (px) from each point to the nearest grid spot centre."""
    c, r = to_grid_coords(grid, xs, ys)
    ci = np.clip(np.rint(c), 0, grid.cols - 1)
    ri = np.clip(np.rint(r), 0, grid.rows - 1)
    cx = grid.origin[0] + ci * grid.col_vec[0] + ri * grid.row_vec[0]
    cy = grid.origin[1] + ci * grid.col_vec[1] + ri * grid.row_vec[1]
    return np.hypot(xs - cx, ys - cy)


def cell_window(grid: GridSpec, row: int, col: int, shape) -> tuple[int, int, int, int]:
    """Integer window (x0, y0, x1, y1) of one pitch around a spot, clamped to the image."""
    cx, cy = spot_center(grid, row, col)
    half = pitch_px(grid) / 2.0
    H, W = shape[:2]
    x0 = max(0, int(np.floor(cx - half)))
    y0 = max(0, int(np.floor(cy - half)))
    x1 = min(W, int(np.ceil(cx + half)) + 1)
    y1 = min(H, int(np.ceil(cy + half)) + 1)
    return x0, y0, x1, y1


def droplet_mask(shape, center_xy, radius_px: float) -> np.ndarray:
    """Round droplet ROI (bool) in a crop of ``shape`` around ``center_xy`` (crop coords)."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2 <= radius_px**2


def fit_affine(obs: list, weights: Optional[np.ndarray] = None) -> Optional[tuple]:
    """Least-squares affine from [(row, col, x, y)] -> (origin, col_vec, row_vec)."""
    if len(obs) < 3:
        return None
    A = np.array([[1.0, o[1], o[0]] for o in obs])
    B = np.array([[o[2], o[3]] for o in obs])
    w = np.ones(len(obs)) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(w)[:, None]
    sol, *_ = np.linalg.lstsq(A * sw, B * sw, rcond=None)
    return sol[0], sol[1], sol[2]


def refine_grid(
    grid: GridSpec,
    observations: list,
    px_per_mm: float,
    cfg: Optional[CountConfig] = None,
) -> GridSpec:
    """Refine ``grid`` from observations ``{row, col, x, y, weight, filled}``.

    Rejects the refinement (keeps the seed) when observations are too few, do not
    span the grid, or would move it implausibly far; ``residual_mm`` comes from
    the "filled" observations only (lawns / many colonies), since the centroid of
    a few scattered colonies is not the drop centre.
    """
    cfg = cfg or CountConfig()
    obs = [o for o in observations if o["weight"] > 0]
    if len(obs) < 6 or len({o["row"] for o in obs}) < 2 or len({o["col"] for o in obs}) < 3:
        return grid
    keep = list(range(len(obs)))
    fit = None
    for _ in range(3):
        sub = [obs[i] for i in keep]
        fit = fit_affine([(o["row"], o["col"], o["x"], o["y"]) for o in sub], [o["weight"] for o in sub])
        if fit is None:
            return grid
        res = _residuals(fit, sub)
        limit = max(3.0 * float(np.median(res)), 0.5 * px_per_mm)
        new_keep = [keep[i] for i, r in enumerate(res) if r <= limit]
        if len(new_keep) == len(keep) or len(new_keep) < 6:
            break
        keep = new_keep
    origin, col_vec, row_vec = fit
    seed_pitch = pitch_px(grid)
    new = GridSpec(origin=list(map(float, origin)), col_vec=list(map(float, col_vec)),
                   row_vec=list(map(float, row_vec)), rows=grid.rows, cols=grid.cols)
    centre_shift = np.linalg.norm(spot_center(new, 3.5, 5.5) - spot_center(grid, 3.5, 5.5))
    if abs(pitch_px(new) / seed_pitch - 1.0) > 0.05 or centre_shift > 0.5 * seed_pitch:
        return grid
    filled = [obs[i] for i in keep if obs[i].get("filled")]
    residual = None
    if len(filled) >= 4:
        r = _residuals(fit, filled)
        residual = float(np.sqrt(np.mean(np.square(r))) / px_per_mm)
    new.source = "refined"
    new.residual_mm = residual
    new.n_fit = len(keep)
    return new


def _residuals(fit, obs) -> np.ndarray:
    origin, col_vec, row_vec = fit
    pred = np.array([origin + o["col"] * col_vec + o["row"] * row_vec for o in obs])
    meas = np.array([[o["x"], o["y"]] for o in obs])
    return np.linalg.norm(pred - meas, axis=1)
