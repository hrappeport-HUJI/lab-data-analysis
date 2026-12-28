"""Shared rod and filament geometry, adapted from cell_length and filaments."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.signal import find_peaks
from skimage.morphology import convex_hull_image, skeletonize


def agar(image, labels):
    """Quadratic agar surface by Huber IRLS. Evaluate only on requested crops."""
    step = max(1, min(image.shape) // 96)
    a = image[::step, ::step]
    free = ~ndi.binary_dilation(labels[::step, ::step] > 0)
    if free.sum() < 30:
        free = labels[::step, ::step] == 0
    y, x = np.nonzero(free)
    v = a[free].astype(float)
    if len(v) < 20:
        return lambda ys, xs: float(np.median(a))
    y, x = y * step / image.shape[0], x * step / image.shape[1]
    design = np.column_stack([np.ones(len(v)), y, x, y*y, x*x, y*x])
    w = np.ones_like(v)
    for _ in range(4):
        c = np.linalg.lstsq(design*w[:, None], v*w, rcond=None)[0]
        r = np.abs(v - design @ c) + 1e-6
        w = np.sqrt(np.minimum(1, 2*np.median(r)/r))

    def background(ys, xs):
        y = np.arange(ys.start, ys.stop)[:, None] / image.shape[0]
        x = np.arange(xs.start, xs.stop)[None, :] / image.shape[1]
        return c[0] + c[1]*y + c[2]*x + c[3]*y*y + c[4]*x*x + c[5]*x*y
    return background


def _axis(mask):
    """Longest weighted skeleton path, extended to poles, sampled at ~1 px."""
    pts = np.argwhere(skeletonize(mask))
    if len(pts) < 3:
        return None, 0
    i, j = cKDTree(pts).query_pairs(1.5, output_type="ndarray").T
    d = np.linalg.norm(pts[i] - pts[j], axis=1)
    g = csr_matrix((d, (i, j)), shape=(len(pts),)*2)
    g = g + g.T
    ends = int((np.diff(g.indptr) == 1).sum())
    def far(ds):
        return int(np.argmax(np.where(np.isfinite(ds), ds, -1)))
    start = far(dijkstra(g, indices=0))
    ds, parent = dijkstra(g, indices=start, return_predecessors=True)
    path = [far(ds)]
    while parent[path[-1]] >= 0:
        path.append(parent[path[-1]])
    if len(path) < 3:
        return None, ends
    p = pts[path].astype(float)
    for _ in range(2):
        vec = p[0] - p[min(5, len(p)-1)]
        ray = p[0] + np.arange(0, sum(mask.shape), .25)[:, None]*vec/np.linalg.norm(vec)
        inside = ndi.map_coordinates(mask.astype(float), ray.T, order=1) >= .5
        p = np.vstack([ray[np.argmin(inside)], p])[::-1]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(5, round(s[-1])+1))
    q = np.column_stack([np.interp(u, s, a) for a in p.T])
    q[1:-1] = ndi.gaussian_filter1d(q, 1.5, axis=0, mode="nearest")[1:-1]
    return q, ends


@dataclass
class Profile:
    length: float
    solidity: float
    waist: float
    prominence: float
    ridges: tuple
    ends: int
    centerline: np.ndarray
    widths: np.ndarray
    septum: np.ndarray

    @property
    def morphology(self):
        if len(self.ridges) > 1:
            return "chain"
        if self.ends > 2:
            return "branched"
        return "constricted" if self.ridges else "continuous"


def profile(mask, corrected):
    """Transverse ridge support is the weakest prominence on three parallel traces."""
    mask = np.pad(mask.astype(bool), 1)
    hull = convex_hull_image(mask)
    solidity = float(mask.sum() / hull.sum())
    dt = ndi.distance_transform_edt(mask)
    q, ends = _axis(mask)
    if q is None:
        r = float(2*dt.max())
        return Profile(r, solidity, 1., 0., (), ends, np.empty((0, 2)), np.array([r]), np.zeros(1))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    widths = 2*ndi.map_coordinates(dt, q.T, order=1)
    width = max(2., float(np.percentile(widths, 70)))
    margin = max(3., min(.23*arc[-1], .85*width))
    interior = (arc >= margin) & (arc <= arc[-1]-margin)
    normal = np.gradient(q, axis=0)[:, ::-1] * [1, -1]
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=1)[:, None])
    traces = q[None, :, :] + normal[None, :, :] * np.array([-.21, 0, .21])[:, None, None]*width
    img = ndi.gaussian_filter(np.pad(corrected.astype(float), 1), .9)
    z = ndi.map_coordinates(img, traces.transpose(2, 0, 1), order=1)
    depth = max(1e-6, float(-np.percentile(z, 25)))
    z = ndi.gaussian_filter1d(z / depth, 1.)
    n = max(4, round(width))
    low = ndi.minimum_filter1d(z, 2*n+1, axis=1, origin=n)
    high = ndi.minimum_filter1d(z, 2*n+1, axis=1, origin=-n)
    septum = (z - np.maximum(low, high)).min(axis=0)
    septum[~interior] = 0
    # Short caps can look like ridges. Require a full dark shoulder on both sides.
    peaks, _ = find_peaks(septum, height=.20, distance=max(3, .85*width))
    peaks = peaks[np.minimum(arc[peaks], arc[-1]-arc[peaks]) > .78*width]
    waist = float(widths[interior].min(initial=width)/width)
    return Profile(float(arc[-1]), solidity, waist, float(septum.max()),
                   tuple(float(arc[i]) for i in peaks), ends, q-1, widths, septum)


def band(length):
    for lo, hi in [(100, 180), (180, 300), (300, 401)]:
        if lo <= length < hi and length <= 400:
            return f"{lo}-{hi-1}"
    return None


def could_be_long(points, minimum):
    """Cheap rejection before the geodesic search, including folded shapes."""
    span = np.ptp(points, axis=0)+1
    if np.linalg.norm(span) >= .87*minimum:
        return True
    mask = np.zeros(span+2, bool)
    mask[tuple((points-points.min(0)+1).T)] = True
    skeleton = skeletonize(mask)
    # Bound the digital path by the diagonal steps plus a generous pole allowance.
    count = int(skeleton.sum())
    return np.sqrt(2)*count + 4*np.sqrt(len(points)/np.pi) >= minimum
