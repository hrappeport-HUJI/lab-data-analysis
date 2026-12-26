"""Plate detection on a downsampled scan (about 2 px/mm by default).

Plates are separated from the scanner background by Otsu on a smoothed grey
image.  Each blob's principal axes give its angle and extents.  When the pixel
size is known, a blob holding ``n`` plate footprints (plates touching on the
scanner) is split by tiling the known footprint over the blob.  Without a pixel
size, isolated blobs with the SBS aspect ratio provide it (the plate is a ruler).

The returned quad is ordered ``[A1 corner, A12 corner, H12 corner, H1 corner]``:
columns run along the plate's long side.  The A1 corner defaults to top-left for
landscape plates and top-right for portrait plates (a landscape plate turned 90°
clockwise) and can be declared per plate, which also covers mirrored scans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import disk

from bacounter.config import CountConfig

CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")
DEFAULT_A1 = {"landscape": "top-left", "portrait": "top-right"}


@dataclass
class PlateGeom:
    center: tuple
    long_dir: tuple  # unit vector along the plate's long side
    long_px: float
    short_px: float
    footprint_error: float = 0.0  # relative mismatch between the blob and the known footprint

    @property
    def orientation(self) -> str:
        return "landscape" if abs(self.long_dir[0]) >= abs(self.long_dir[1]) else "portrait"


def block_mean(img: np.ndarray, factor: int) -> np.ndarray:
    """Average ``factor x factor`` blocks (float64 result, channels kept)."""
    if factor <= 1:
        return img.astype(np.float64)
    h, w = img.shape[0] // factor, img.shape[1] // factor
    view = img[: h * factor, : w * factor]
    if view.ndim == 2:
        return view.reshape(h, factor, w, factor).mean(axis=(1, 3))
    return view.reshape(h, factor, w, factor, view.shape[2]).mean(axis=(1, 3))


def _blobs(gray: np.ndarray, min_area: float) -> list[dict]:
    g = gaussian(gray, 1.0)
    try:
        t = threshold_otsu(g)
    except ValueError:
        return []
    mask = g > t
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:  # light scanner background
        mask = ~mask
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=disk(2))
    lbl, n = ndi.label(mask)
    blobs = []
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lbl == i)
        if rr.size < min_area:
            continue
        xy = np.column_stack([cc, rr]).astype(np.float64)
        c = xy.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
        e1 = evecs[:, 1]
        e2 = np.array([-e1[1], e1[0]])
        p1 = (xy - c) @ e1
        p2 = (xy - c) @ e2
        L = float(p1.max() - p1.min() + 1.0)
        S = float(p2.max() - p2.min() + 1.0)
        mid = c + e1 * (p1.max() + p1.min()) / 2.0 + e2 * (p2.max() + p2.min()) / 2.0
        blobs.append({"mid": mid, "e1": e1, "e2": e2, "L": L, "S": S, "area": float(rr.size)})
    return blobs


def detect_plates(
    img: np.ndarray, px_per_mm: Optional[float] = None, cfg: Optional[CountConfig] = None
) -> tuple[list[PlateGeom], Optional[float]]:
    """Return plate geometries (full-resolution pixels) and the measured px/mm."""
    cfg = cfg or CountConfig()
    plate_long, plate_short = (float(v) for v in cfg.plate_size_mm)
    aspect = plate_long / plate_short
    H, W = img.shape[:2]
    if px_per_mm:
        f = max(1, int(round(px_per_mm / cfg.detect_px_per_mm)))
    else:
        f = max(1, int(round(max(H, W) / 800.0)))
    small = block_mean(img, f)
    gray = small.mean(axis=2) if small.ndim == 3 else small
    min_area = 0.02 * gray.size
    if px_per_mm:
        s_known = px_per_mm / f
        min_area = min(min_area, 0.4 * plate_long * plate_short * s_known**2)
    blobs = _blobs(gray, min_area)
    if not blobs:
        return [], None

    lone_scales = [
        (b["L"] / plate_long + b["S"] / plate_short) / 2.0
        for b in blobs
        if abs(b["L"] / b["S"] / aspect - 1.0) < 0.1
    ]
    if px_per_mm:
        s = px_per_mm / f
    elif lone_scales:
        s = float(np.median(lone_scales))
    else:
        b = max(blobs, key=lambda b: b["area"])
        s = b["L"] / plate_long
    Lp, Sp = plate_long * s, plate_short * s

    # Blobs with the SBS aspect ratio and a plate-sized area measure px/mm,
    # whatever scale was assumed (a wrong DPI tag must not hide the truth).
    measured = [
        (b["L"] / plate_long + b["S"] / plate_short) / 2.0 * f
        for b in blobs
        if abs(b["L"] / b["S"] / aspect - 1.0) < 0.1
        and abs(b["area"] / (b["L"] * b["S"]) - 1.0) < 0.15
    ]
    plates: list[PlateGeom] = []
    for b in blobs:
        n = int(round(b["area"] / (Lp * Sp)))
        if n == 0:
            if b["area"] < 0.5 * Lp * Sp:
                continue
            n = 1
        if n > 12:  # assumed scale is far off; calibration will re-run detection
            continue
        if n == 1:
            g = _geom(b["mid"], b["e1"], Lp, Sp, f)
            g.footprint_error = max(abs(b["L"] / Lp - 1.0), abs(b["S"] / Sp - 1.0))
            plates.append(g)
            continue
        best = None
        for along_major in (True, False):
            pw, ph = (Lp, Sp) if along_major else (Sp, Lp)
            for nx in range(1, n + 1):
                if n % nx:
                    continue
                ny = n // nx
                err = abs(nx * pw - b["L"]) + abs(ny * ph - b["S"])
                if best is None or err < best[0]:
                    best = (err, along_major, nx, ny, pw, ph)
        _, along_major, nx, ny, pw, ph = best
        long_dir = b["e1"] if along_major else b["e2"]
        err = max(abs(b["L"] / (nx * pw) - 1.0), abs(b["S"] / (ny * ph) - 1.0))
        for i in range(nx):
            for j in range(ny):
                c = b["mid"] + b["e1"] * (i - (nx - 1) / 2.0) * pw + b["e2"] * (j - (ny - 1) / 2.0) * ph
                g = _geom(c, long_dir, Lp, Sp, f)
                g.footprint_error = err
                plates.append(g)

    plates = order_plates(plates)
    measured_ppm = float(np.median(measured)) if measured else None
    return plates, measured_ppm


def _geom(mid_small, long_dir, Lp, Sp, f) -> PlateGeom:
    cx = (mid_small[0] + 0.5) * f - 0.5
    cy = (mid_small[1] + 0.5) * f - 0.5
    u = np.asarray(long_dir, dtype=float)
    u = u / np.linalg.norm(u)
    return PlateGeom(center=(float(cx), float(cy)), long_dir=(float(u[0]), float(u[1])),
                     long_px=float(Lp * f), short_px=float(Sp * f))


def order_plates(plates: list[PlateGeom]) -> list[PlateGeom]:
    """Row-major order: bands top to bottom, then left to right."""
    if not plates:
        return plates
    tol = 0.5 * min(p.short_px for p in plates)
    rest = sorted(plates, key=lambda p: p.center[1])
    out: list[PlateGeom] = []
    while rest:
        y0 = rest[0].center[1]
        band = [p for p in rest if p.center[1] - y0 < tol]
        rest = [p for p in rest if p.center[1] - y0 >= tol]
        out.extend(sorted(band, key=lambda p: p.center[0]))
    return out


def plate_quad(geom: PlateGeom, a1_corner: Optional[str] = None) -> dict:
    """Quad ``[A1, A12, H12, H1]`` plus angle/orientation for a plate geometry."""
    u = np.asarray(geom.long_dir, dtype=float)
    orientation = geom.orientation
    if orientation == "landscape" and u[0] < 0:
        u = -u
    if orientation == "portrait" and u[1] < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    if orientation == "landscape":
        angle = math.degrees(math.atan2(u[1], u[0]))
    else:
        angle = math.degrees(math.atan2(u[1], u[0])) - 90.0
    c = np.asarray(geom.center, dtype=float)
    hl, hs = geom.long_px / 2.0, geom.short_px / 2.0
    corners = {(su, sv): c + su * u * hl + sv * v * hs for su in (-1, 1) for sv in (-1, 1)}
    corner = (a1_corner or DEFAULT_A1[orientation]).strip().lower().replace("_", "-").replace(" ", "-")
    if corner not in CORNERS:
        raise ValueError(f"a1_corner must be one of {CORNERS}, got {a1_corner!r}")
    want_x = -1 if "left" in corner else 1
    want_y = -1 if "top" in corner else 1
    key = None
    for k, p in corners.items():
        d = p - c
        if np.sign(d[0]) == want_x and np.sign(d[1]) == want_y:
            key = k
    if key is None:  # exactly 45 degrees: fall back to the closest corner
        target = c + np.array([want_x, want_y]) * max(hl, hs)
        key = min(corners, key=lambda k: np.linalg.norm(corners[k] - target))
    su, sv = key
    quad = [corners[(su, sv)], corners[(-su, sv)], corners[(-su, -sv)], corners[(su, -sv)]]
    return {
        "quad": [[float(p[0]), float(p[1])] for p in quad],
        "angle_deg": float(angle),
        "orientation": orientation,
        "a1_corner": corner,
    }
