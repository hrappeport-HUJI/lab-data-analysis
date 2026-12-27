"""Classical engine: hysteresis on ΔE -> shape filter -> droplet ROI -> watershed.

* Foreground is ΔE from the plate background model, with hysteresis between the
  spot's noise-calibrated low and high thresholds; saturated glare is excluded.
* Components thinner than half the minimum colony radius (dried-drop rings,
  scratches) or smaller than half the minimum colony area are dropped.
* Only components whose centroid lies inside the round droplet ROI are counted.
  Others are "edge" colonies (satellites, splash) or, when they touch the cell
  border, a neighbour's colonies bleeding in.  Both are reported, never counted.
* Touching colonies are split by a watershed on the distance transform.  The
  count is the number of regions; no area-based clump correction is applied
  here (area estimates live in ``Detection.estimate``, filled by the pipeline).
* Coverage is measured relative to the droplet, so a confluent round drop is
  ~100 % covered and becomes ``tntc`` instead of "1 colony".
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import apply_hysteresis_threshold
from skimage.segmentation import watershed

from bacounter.config import CountConfig
from bacounter.counting.base import CountingMethod, register_method
from bacounter.model import Detection, Status
from bacounter.segment import SpotSignal


@register_method
class ClassicalCounter(CountingMethod):
    name = "classical"
    version = "2.0.0"

    def count(self, sig: SpotSignal, px_per_mm: float, cfg: CountConfig) -> Detection:
        de = sig.delta_e
        h, w = de.shape
        fg = apply_hysteresis_threshold(de, sig.low_threshold, sig.threshold) & ~sig.saturated
        min_r = cfg.min_colony_diameter_mm / 2.0 * px_per_mm
        min_area = max(3.0, 0.5 * np.pi * min_r**2)
        dist = ndi.distance_transform_edt(fg)
        lbl, n = ndi.label(fg)
        inside = np.zeros_like(fg)
        n_edge = n_bleed = 0
        kept = np.zeros_like(fg)
        for i, sl in enumerate(ndi.find_objects(lbl), start=1):
            if sl is None:
                continue
            m = lbl[sl] == i
            area = int(m.sum())
            if area < min_area or float(dist[sl][m].max()) < 0.5 * min_r:
                continue
            kept[sl] |= m
            yy, xx = np.nonzero(m)
            cy = yy.mean() + sl[0].start
            cx = xx.mean() + sl[1].start
            touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
            if np.hypot(cx - sig.center[0], cy - sig.center[1]) <= sig.drop_radius_px:
                inside[sl] |= m
            elif touches:
                n_bleed += 1
            else:
                n_edge += 1

        drop_area = max(int(sig.drop.sum()), 1)
        coverage = float((kept & sig.drop).sum()) / drop_area
        pts: list = []
        region_areas: list = []
        if inside.any():
            idist = ndi.gaussian_filter(np.where(inside, dist, 0.0), 1.0)
            ilbl, n_in = ndi.label(inside)
            eq_r = np.sqrt(np.bincount(ilbl.ravel())[1:] / np.pi)
            small = eq_r[eq_r <= np.median(eq_r) * 1.25]
            r_typ = float(np.median(small)) if small.size else float(np.median(eq_r))
            min_dist = max(2, int(round(0.7 * max(r_typ, min_r))))
            peaks = peak_local_max(idist, min_distance=min_dist, threshold_abs=0.4 * min_r,
                                   labels=ilbl, exclude_border=False)
            markers = np.zeros(de.shape, dtype=np.int32)
            for k, (pr, pc) in enumerate(peaks, start=1):
                markers[pr, pc] = k
            nxt = len(peaks) + 1
            have = set(np.unique(ilbl[markers > 0]).tolist())
            for j, sl in enumerate(ndi.find_objects(ilbl), start=1):
                if j in have or sl is None:
                    continue
                yy, xx = np.nonzero(ilbl[sl] == j)
                markers[int(yy.mean()) + sl[0].start, int(xx.mean()) + sl[1].start] = nxt
                nxt += 1
            regions = watershed(-idist, markers, mask=inside)
            for j, sl in enumerate(ndi.find_objects(regions), start=1):
                if sl is None:
                    continue
                m = regions[sl] == j
                area = int(m.sum())
                if area < 0.5 * min_area:
                    continue
                yy, xx = np.nonzero(m)
                pts.append([float(xx.mean() + sl[1].start + sig.origin[0]),
                            float(yy.mean() + sl[0].start + sig.origin[1])])
                region_areas.append(area)

        raw = len(pts)
        if coverage >= cfg.tntc_coverage:
            status = Status.TNTC
        elif coverage >= cfg.dense_coverage or (cfg.countable_max is not None and raw > cfg.countable_max):
            status = Status.DENSE
        elif raw == 0:
            status = Status.EMPTY
        else:
            status = Status.OK
        mm2 = 1.0 / px_per_mm**2
        in_drop = sig.drop & kept
        metrics = {
            "fg_area_mm2": float(in_drop.sum() * mm2),
            "median_region_area_mm2": float(np.median(region_areas) * mm2) if region_areas else None,
            "n_edge": int(n_edge),
            "n_bleed": int(n_bleed),
            "median_delta_e": float(np.median(de[inside])) if inside.any() else None,
            "threshold": sig.threshold,
            "noise_sigma": sig.noise_sigma,
            "saturated_frac": float((sig.saturated & sig.drop).sum()) / drop_area,
        }
        return Detection(
            engine=self.name,
            engine_version=self.version,
            status=status,
            raw_count=raw,
            estimate=None,
            points=pts,
            coverage=coverage,
            params={
                "min_delta_e": cfg.min_delta_e,
                "noise_k": cfg.noise_k,
                "drop_diameter_mm": cfg.drop_diameter_mm,
                "min_colony_diameter_mm": cfg.min_colony_diameter_mm,
                "dense_coverage": cfg.dense_coverage,
                "tntc_coverage": cfg.tntc_coverage,
                "countable_max": cfg.countable_max,
            },
            metrics=metrics,
        )
