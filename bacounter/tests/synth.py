"""Synthetic 96-spot plate scans (100 % generated; no lab images).

``make_scan`` renders one or more SBS plates on a dark scanner background at a
chosen DPI, agar palette, rotation and orientation, with optional illumination
gradient, dried-drop rings, confluent lawns and stray colonies.  Truth is
returned per plate and well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from bacounter.config import SBS_A1_OFFSET_MM, SBS_PITCH_MM, SBS_PLATE_MM

PALETTES = {
    "amber_lb": {"agar": (192, 142, 62), "colony": (240, 228, 198)},
    "grey": {"agar": (118, 118, 122), "colony": (228, 228, 222)},
    "chromogenic": {"agar": (222, 208, 178), "colony": (176, 42, 120)},
}
SCANNER_BG = (18, 18, 20)


@dataclass
class Spot:
    n: int = 0
    colony_d_mm: float = 0.9
    lawn: bool = False
    ring: bool = False
    ring_strength: float = 0.05
    sep_factor: float = 1.15
    extra_mm: list = field(default_factory=list)  # extra colonies at (dx, dy) mm from the spot centre
    offset_mm: tuple = (0.0, 0.0)  # displace the whole drop


@dataclass
class PlateSpec:
    spots: dict = field(default_factory=dict)  # well -> Spot
    palette: str = "grey"
    angle_deg: float = 0.0
    portrait: bool = False  # landscape plate turned 90° clockwise (A1 at top-right)
    gradient: float = 0.0  # RGB levels added across the plate width (left -> right)
    vignette: float = 0.0  # RGB levels lost at the plate corners (quadratic)
    pitch_mm: float = SBS_PITCH_MM
    grid_shift_mm: tuple = (0.0, 0.0)  # where the pinner actually hit, vs SBS
    drop_d_mm: float = 6.0


def _well_rc(well: str) -> tuple:
    return ord(well[0].upper()) - ord("A"), int(well[1:]) - 1


def _disc(img, cx, cy, r, colour, dome=0.08):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(cx - r - 2)), min(w, int(cx + r + 3))
    y0, y1 = max(0, int(cy - r - 2)), min(h, int(cy + r + 3))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    a = np.clip(r + 0.5 - d, 0.0, 1.0)[..., None]
    shade = (1.0 - dome * np.clip(d / max(r, 1e-6), 0, 1) ** 2)[..., None]
    col = np.asarray(colour, np.float32) * shade
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + col * a


def _place(n, R, sep, rng):
    pts = []
    tries = 0
    while len(pts) < n:
        tries += 1
        if tries > 200000:
            raise RuntimeError(f"cannot place {n} colonies with separation {sep:.2f} in radius {R:.2f}")
        rr = R * math.sqrt(rng.random())
        th = rng.random() * 2 * math.pi
        p = (rr * math.cos(th), rr * math.sin(th))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= sep**2 for q in pts):
            pts.append(p)
    return pts


def render_plate(spec: PlateSpec, ppm: float, rng) -> tuple:
    W = int(round(SBS_PLATE_MM[0] * ppm))
    H = int(round(SBS_PLATE_MM[1] * ppm))
    pal = PALETTES[spec.palette]
    agar = np.asarray(pal["agar"], np.float32)
    img = np.empty((H, W, 3), np.float32)
    img[:] = agar
    wall = int(round(1.2 * ppm))
    img[:wall] = img[-wall:] = agar * 0.8 + 50
    img[:, :wall] = img[:, -wall:] = agar * 0.8 + 50
    truth = {}
    drop_r = spec.drop_d_mm / 2 * ppm
    for well, s in spec.spots.items():
        r, c = _well_rc(well)
        cx = (SBS_A1_OFFSET_MM[0] + spec.grid_shift_mm[0] + c * spec.pitch_mm + s.offset_mm[0]) * ppm
        cy = (SBS_A1_OFFSET_MM[1] + spec.grid_shift_mm[1] + r * spec.pitch_mm + s.offset_mm[1]) * ppm
        if s.ring:
            yy, xx = np.mgrid[int(cy - drop_r - 3):int(cy + drop_r + 4), int(cx - drop_r - 3):int(cx + drop_r + 4)]
            d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
            band = np.abs(d - 0.95 * drop_r) <= 0.15 * ppm
            sub = img[yy[0, 0]:yy[-1, 0] + 1, xx[0, 0]:xx[0, -1] + 1]
            sub[band] *= (1.0 - s.ring_strength)
        if s.lawn:
            lawn_col = np.asarray(pal["colony"], np.float32)
            _disc(img, cx, cy, 0.97 * drop_r, lawn_col, dome=0.03)
        cr = s.colony_d_mm / 2 * ppm
        pts = _place(s.n, drop_r - cr * 1.05, s.sep_factor * 2 * cr, rng) if s.n else []
        for px, py in pts:
            _disc(img, cx + px, cy + py, cr, pal["colony"])
        for dx, dy in s.extra_mm:
            _disc(img, cx + dx * ppm, cy + dy * ppm, cr, pal["colony"])
        truth[well] = {"n": s.n, "lawn": s.lawn, "center_plate_px": (cx, cy)}
    if spec.gradient or spec.vignette:
        xx = (np.arange(W, dtype=np.float32) + 0.5) / W - 0.5
        yy = (np.arange(H, dtype=np.float32) + 0.5) / H - 0.5
        ramp = spec.gradient * xx[None, :] - spec.vignette * (xx[None, :] ** 2 + yy[:, None] ** 2) * 2
        img += ramp[..., None]
    return img, truth


def make_scan(plates, dpi: float = 600, margin_mm: float = 8.0, noise: float = 2.5,
              layout: str = "row", seed: int = 0, gap_mm: float = 12.0) -> tuple:
    """Render ``plates`` (PlateSpec list) side by side (``row``), stacked (``column``)
    or touching (``touching_column``).  Returns (uint8 RGB image, truth list)."""
    if isinstance(plates, PlateSpec):
        plates = [plates]
    rng = np.random.default_rng(seed)
    ppm = dpi / 25.4
    rendered = []
    for spec in plates:
        img, truth = render_plate(spec, ppm, rng)
        if spec.portrait:
            img = np.rot90(img, k=-1)
        rendered.append((spec, img, truth))
    gap = 0.0 if layout.startswith("touching") else gap_mm
    m = margin_mm * ppm
    sizes = []
    for spec, img, _ in rendered:
        h, w = img.shape[:2]
        th = math.radians(spec.angle_deg)
        bw = abs(w * math.cos(th)) + abs(h * math.sin(th))
        bh = abs(w * math.sin(th)) + abs(h * math.cos(th))
        sizes.append((bw, bh))
    vertical = layout in ("column", "touching_column")
    if vertical:
        Wc = int(max(s[0] for s in sizes) + 2 * m)
        Hc = int(sum(s[1] for s in sizes) + 2 * m + gap * ppm * (len(sizes) - 1))
    else:
        Wc = int(sum(s[0] for s in sizes) + 2 * m + gap * ppm * (len(sizes) - 1))
        Hc = int(max(s[1] for s in sizes) + 2 * m)
    canvas = np.empty((Hc, Wc, 3), np.float32)
    canvas[:] = SCANNER_BG
    cursor = m
    truths = []
    for (spec, img, truth), (bw, bh) in zip(rendered, sizes):
        if vertical:
            ccx, ccy = Wc / 2.0, cursor + bh / 2.0
            cursor += bh + gap * ppm
        else:
            ccx, ccy = cursor + bw / 2.0, Hc / 2.0
            cursor += bw + gap * ppm
        h, w = img.shape[:2]
        th = math.radians(spec.angle_deg)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])  # plate -> canvas (x, y)
        if spec.angle_deg == 0:
            x0, y0 = int(round(ccx - w / 2.0)), int(round(ccy - h / 2.0))
            canvas[y0:y0 + h, x0:x0 + w] = img
            off = np.array([x0 + w / 2.0, y0 + h / 2.0])
        else:
            x0, y0 = int(ccx - bw / 2.0) - 2, int(ccy - bh / 2.0) - 2
            oh, ow = int(bh) + 5, int(bw) + 5
            Rinv = R.T
            # (row, col) output -> (row, col) input
            M = np.array([[Rinv[1, 1], Rinv[1, 0]], [Rinv[0, 1], Rinv[0, 0]]])
            out_c = np.array([ccy - y0, ccx - x0])
            in_c = np.array([h / 2.0, w / 2.0])
            offset = in_c - M @ out_c
            mask = ndi.affine_transform(np.ones((h, w), np.float32), M, offset=offset,
                                        output_shape=(oh, ow), order=1, cval=0.0)[..., None]
            region = canvas[y0:y0 + oh, x0:x0 + ow]
            for k in range(3):
                ch = ndi.affine_transform(img[..., k], M, offset=offset, output_shape=(oh, ow), order=1, cval=0.0)
                region[..., k] = region[..., k] * (1 - mask[..., 0]) + ch  # ch is premultiplied by coverage
            off = np.array([ccx, ccy])
        for well, t in truth.items():
            px, py = t["center_plate_px"]
            if spec.portrait:  # rot90 clockwise of the plate image
                Hp = int(round(SBS_PLATE_MM[1] * ppm))
                px, py = Hp - py, px
            v = R @ (np.array([px, py]) - np.array([w / 2.0, h / 2.0]))
            t["center_px"] = tuple(off + v)
        truths.append(truth)
    canvas += rng.normal(0.0, noise, canvas.shape).astype(np.float32)
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8), truths


def loaded(img: np.ndarray, dpi: Optional[float], name: str = "synthetic.tif"):
    from bacounter.io import LoadedImage

    return LoadedImage(array=img, path=name, sha256="synthetic", dpi=dpi)


def write_tiff(path, img: np.ndarray, dpi: Optional[float]) -> None:
    import tifffile

    if dpi:
        tifffile.imwrite(str(path), img, photometric="rgb", resolution=(dpi, dpi), resolutionunit="INCH")
    else:
        tifffile.imwrite(str(path), img, photometric="rgb")
