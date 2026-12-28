"""Evidence for faint observations and early composite founders."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .septum_filament import profile


def crop(points, shape, pad=8):
    lo = np.maximum(points.min(0) - pad, 0)
    hi = np.minimum(points.max(0) + pad+1, shape)
    box = tuple(map(slice, lo, hi))
    mask = np.zeros(hi-lo, bool)
    mask[tuple((points-lo).T)] = True
    return box, mask


def darkness(points, phase, labels):
    box, mask = crop(points, phase.shape, 12)
    region = phase[box]
    free = (labels[box] == 0) & ~ndi.binary_dilation(mask, iterations=5)
    if free.sum() < 20:
        return 1.
    bg = float(np.median(region[free]))
    return float(np.median(region[mask])) / bg if bg > 0 else 1.


def recover(points, labels_filtered, labels_raw, phase_image, previous_ratio, raw_boxes, claimed, log=None,
            ignore_filtered=()):
    """Return source id and footprint only on vacant, registered pixels."""
    pos = tuple(points.T)
    ignore = set(ignore_filtered)
    def veto(reason):
        if log is not None:
            log["recovery_veto"] = reason
        return None

    def blocked_filtered(where):
        vals = labels_filtered[where]
        if not ignore:
            return bool(vals.any())
        return bool(np.any((vals > 0) & ~np.isin(vals, list(ignore))))

    if blocked_filtered(pos):
        return veto("filtered_overlap")
    if claimed[pos].any():
        return veto("claimed_overlap")
    ids, counts = np.unique(labels_raw[pos], return_counts=True)
    for label, count in zip(ids, counts):
        if not label or count < .45*len(points):
            continue
        box = raw_boxes[label-1]
        raw = np.argwhere(labels_raw[box] == label) + [s.start for s in box]
        where = tuple(raw.T)
        if len(raw) > 1.8*len(points):
            return veto("raw_area")
        if blocked_filtered(where) or claimed[where].any():
            return veto("raw_occupied")
        return int(label), raw
    ratio = darkness(points, phase_image, labels_raw)
    if previous_ratio < .96 and ratio < .96 and abs(ratio-previous_ratio) < .25:
        return 0, points
    return veto("phase_contrast")


@dataclass
class Early:
    two_core: bool
    split: bool
    notch: bool
    debris: bool


def early(mask, corrected, raw, geom, parts):
    """Distance cores separate pinched lobes even when their dark interiors touch."""
    radius = ndi.distance_transform_edt(mask)
    cores, _ = ndi.label(radius >= .7*radius.max(), np.ones((3, 3)))
    sizes = np.bincount(cores.ravel())[1:]
    two = int((sizes >= .02*mask.sum()).sum()) >= 2
    ids, counts = np.unique(raw[mask], return_counts=True)
    split = parts == 2 or ((ids > 0) & (counts >= .18*mask.sum())).sum() >= 2
    notch = geom.solidity < .91 and geom.waist < .77
    halo = corrected[ndi.binary_dilation(mask, iterations=4) & ~mask]
    core = -np.median(corrected[radius >= .6*radius.max()])
    rim = max(0., float(np.percentile(halo, 80))) if len(halo) else 0.
    debris = core <= 0 or (rim > 2*core and (geom.solidity < .8 or mask.sum() < 80))
    return Early(bool(two), bool(split), bool(notch), bool(debris))


def gate(evidence):
    first = evidence[0]
    votes = sum(e.split or (e.two_core and e.notch) for e in evidence)
    if (first.split or first.two_core and first.notch) and votes >= 2:
        return "f0_doublet"
    if first.debris and sum(e.debris for e in evidence) >= 2:
        return "debris"
    return None


def phase_support(footprints, image):
    """Independent, unbridged dark components at registered founder positions.

    Both local views must see exactly the same two substantial seeds. A clipped
    component provides no shape or contact vote, even at the image boundary.
    """
    seeds = {t: p for t, p in footprints.items() if t > 0}
    centers = {t: np.rint(p.mean(0)).astype(int) for t, p in seeds.items()}
    partners, cores = {}, set()
    for t, p in seeds.items():
        extent = int(np.ptp(p, axis=0).max()) + 1
        # A longer neighbour may extend beyond the first view. Expand once
        # to include the pair and surrounding agar, never accept a cut object.
        for pad in (extent, 2*extent):
            box, _ = crop(p, image.shape, pad)
            patch = image[box]
            if not np.ptp(patch):
                continue
            regions, _ = ndi.label(patch <= threshold_otsu(patch), np.ones((3, 3)))
            origin = np.array([sl.start for sl in box])
            component = regions[tuple(centers[t]-origin)]
            if not component:
                continue
            mask = regions == component
            if not mask[[0, -1]].any() and not mask[:, [0, -1]].any():
                break
        else:
            continue
        members = []
        for k, center in centers.items():
            q = center-origin
            if (q >= 0).all() and (q < mask.shape).all() and mask[tuple(q)]:
                members.append(k)
        if len(members) == 2:
            other = next(k for k in members if k != t)
            total = len(p) + len(seeds[other])
            if min(len(p), len(seeds[other])) >= .18*total:
                partners[t] = other
        elif len(members) == 1:
            # Profile the phase silhouette alone. Raw IDs and fitted bridges
            # are deliberately absent from this vote.
            diff = patch - np.median(patch[~mask])
            evidence = early(mask, diff, regions, profile(mask, diff), 1)
            if evidence.two_core and evidence.notch:
                cores.add(t)
    return {t: k for t, k in partners.items() if partners.get(k) == t}, cores


def cell_optics(points, image, raw):
    """Cell contrast and edge strength, normalized to nearby vacant agar."""
    box, mask = crop(points, image.shape, 12)
    patch = image[box].astype(np.float32)
    free = (raw[box] == 0) & ~ndi.binary_dilation(mask, iterations=5)
    if free.sum() < 20:
        return None
    bg = float(np.median(patch[free]))
    if bg <= 0:
        return None
    edges = np.hypot(*np.gradient(ndi.gaussian_filter(patch, .75)))
    return (1-float(np.median(patch[mask]))/bg, float(np.percentile(edges[mask], 90))/bg)
