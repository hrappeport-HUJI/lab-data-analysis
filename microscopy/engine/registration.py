"""Alignment corrections (current -> previous) and local phase-quality flags."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.registration import phase_cross_correlation


@dataclass(frozen=True)
class Shift:
    dy: float = 0.
    dx: float = 0.
    err: float = 0.
    accepted: bool = True
    source: str = "origin"
    centroid_delta: float | None = None
    n_pairs: int = 0
    total_pairs: int = 0
    tile_checks: tuple = ()


def prepare(image, centers):
    step = 2 if min(image.shape) >= 512 else 1
    a = image[::step, ::step].astype(np.float32)
    a = ndi.gaussian_filter(a, .7) - ndi.gaussian_filter(a, 10 / step)
    return a, step, centers


def _pairs(ca, cb, guess, radius):
    """Reciprocal matches after translation, robust to births and lost masks."""
    dist, j = cKDTree(cb + guess).query(ca)
    i = cKDTree(ca).query(cb + guess)[1]
    use = (i[j] == np.arange(len(ca))) & (dist < radius)
    d = (ca - cb[j])[use]
    if not len(d):
        return None, 0, 0
    center = np.median(d, axis=0)
    n = int((np.linalg.norm(d - center, axis=1) < 3).sum())
    return center, n, len(d)


def _tiled_consensus(a, b, step, ca, cb, max_shift, grid, checks):
    """A high-contrast, moving colony can dominate a whole-frame FFT.

    Require at least four independent tiles and reciprocal centroids supporting
    the same displacement. A majority of agreeing pixels in one tile is insufficient.
    """
    votes, regions = [], []
    for i, rows in enumerate(np.array_split(np.arange(a.shape[0]), grid)):
        for j, cols in enumerate(np.array_split(np.arange(a.shape[1]), grid)):
            box = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
            x, y = a[box], b[box]
            if min(x.std(), y.std()) <= 1e-6:
                continue
            d, err, _ = phase_cross_correlation(x, y, upsample_factor=4, normalization=None)
            if err < .96 and np.linalg.norm(d * step) <= max_shift:
                votes.append(d * step)
                regions.append((3*i//grid, 3*j//grid))
    check = dict(grid=grid, eligible=len(votes), inliers=0, regions=0, residuals=[])
    checks.append(check)
    if not votes:
        return None
    votes = np.asarray(votes)
    residuals = np.linalg.norm(votes - np.median(votes, axis=0), axis=1)
    inliers = residuals <= 2
    represented = {region for region, ok in zip(regions, inliers) if ok}
    check.update(inliers=int(inliers.sum()), regions=len(represented), residuals=residuals.tolist())
    if len(represented) < 4 or 2 * inliers.sum() <= len(votes):
        return None
    shift = np.median(votes[inliers], axis=0)
    center, n, total = _pairs(ca, cb, shift, 8)
    delta = None if center is None else float(np.linalg.norm(center - shift))
    check.update(shift=shift.tolist(), n_pairs=n, total_pairs=total, centroid_delta=delta)
    if n >= max(5, .4 * total) and delta <= 2:
        return shift, delta, n, total


def register(previous, current, max_shift=48.) -> Shift:
    """Use consensus after provisional alignment so large jumps don't swap neighbours."""
    a, step, ca = previous
    b, _, cb = current
    err, shift = 1., np.zeros(2)
    if a.std() > 1e-6 and b.std() > 1e-6:
        shift, err, _ = phase_cross_correlation(a, b, upsample_factor=4, normalization=None)
        shift, err = step * shift, float(err)
    plausible = np.isfinite(err) and err < .998 and np.linalg.norm(shift) <= max_shift
    ok = plausible and err < .96
    delta, n, total, source = None, 0, 0, "phase"
    checks = []
    if len(ca) and len(cb):
        guess = shift if plausible else np.zeros(2)
        center, n, total = _pairs(ca, cb, guess, 10 if plausible else max_shift)
        if center is not None:
            delta = float(np.linalg.norm(center - shift))
            if delta <= 3 and (ok or (plausible and n >= 5 and delta < 2)):
                ok, source = True, "phase+centroid"
            elif n >= max(3, .5 * total) and np.linalg.norm(center) <= max_shift:
                if ok and err < .65:
                    ok, source = False, "disagreement"
                else:
                    shift, ok, source = center, True, "centroid"
        if (not ok or err >= .96 or source != "phase+centroid") and min(len(ca), len(cb)) >= 5 and min(a.shape) >= 48:
            tiled = _tiled_consensus(a, b, step, ca, cb, max_shift, 3, checks)
            if tiled is not None:
                shift, delta, n, total = tiled
                ok, source = True, "tiles+centroid"
            # A periodic FFT must resolve both signs of the full search radius.
            elif not ok and (min(a.shape)//6)*step > 2*max_shift:
                tiled = _tiled_consensus(a, b, step, ca, cb, max_shift, 6, checks)
                if tiled is not None:
                    shift, delta, n, total = tiled
                    ok, source = True, "tiled_6x6"
    return Shift(*map(float, shift), err, bool(ok), source, delta, n, total, tuple(checks))


@dataclass
class Tile:
    status: str
    sharpness: float
    contrast: float
    coverage: float


@dataclass
class Quality:
    frame: int
    shift: Shift
    status: str
    tiles: list[list[Tile]]

    def local(self, points, shape):
        idx = (np.asarray(points) * len(self.tiles) // shape).astype(int)
        states = {self.tiles[y][x].status for y, x in idx}
        return next((k for k in ("defocused", "buckled_3d") if k in states), "usable")


def optical_qc(frame, image, labels, shift, reference, grid=4):
    """Contrast and normalized cell-edge gradients relative to the first usable tile."""
    sample = 2 if min(image.shape) >= 512 else 1
    view = image[::sample, ::sample].astype(np.float32)
    fg = labels[::sample, ::sample] > 0
    dy, dx = np.gradient(ndi.gaussian_filter(view, .75))
    edges = np.hypot(dy, dx)
    tiles, populated = [], []
    rows = lambda n: [slice((i*n+grid-1)//grid, ((i+1)*n+grid-1)//grid) for i in range(grid)]
    for iy, y in enumerate(rows(len(view))):
        line = []
        for ix, x in enumerate(rows(view.shape[1])):
            m, a = fg[y, x], view[y, x]
            cov, status = float(m.mean()), "usable"
            sharp = contrast = 0.
            if m.any():
                bg = max(float(np.median(a[~m])) if cov < 1 else float(np.median(a)), 1e-6)
                contrast = 1 - float(np.median(a[m])) / bg
                sharp = float(np.percentile(edges[y, x][m], 90)) / bg
                ref = reference.get((iy, ix), sharp)
                if cov > .55 and (contrast < .09 or sharp < .45*ref):
                    status = "buckled_3d"
                elif sharp < max(.003, .34*ref) or (contrast < .01 and sharp < .04):
                    status = "defocused"
                if status == "usable" and m.sum() >= 20:
                    reference.setdefault((iy, ix), sharp)
                populated.append(status)
            elif np.ptp(a) < 1e-6:
                status = "defocused"
            line.append(Tile(status, sharp, contrast, cov))
        tiles.append(line)
    votes = populated or [t.status for row in tiles for t in row]
    return Quality(frame, shift, max(dict.fromkeys(votes), key=votes.count), tiles)
