"""QC "to review" flags, following ScanLag's pattern: reasons, not statuses.

Spot flags come from the automatic detection; plate flags from geometry; the
``dilution_inconsistent`` flag is computed from *final* (reviewed) values at
export / review time, so it updates as spots are reviewed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from bacounter.config import CountConfig
from bacounter.model import Detection, Plate, Status

FLAGS = (
    "grid_residual_high",
    "plate_scale_mismatch",
    "dense",
    "tntc",
    "edge_colonies",
    "glare",
    "low_contrast",
    "size_outlier",
    "neighbour_bleed",
    "dilution_inconsistent",
)
PLATE_FLAGS = ("grid_residual_high", "plate_scale_mismatch")


def ordered(flags) -> list:
    s = set(flags)
    return [f for f in FLAGS if f in s] + sorted(s - set(FLAGS))


def spot_flags(det: Optional[Detection], cfg: CountConfig, plate_colony_area_mm2: Optional[float]) -> list:
    if det is None:
        return []
    m = det.metrics or {}
    flags = []
    if det.status is Status.DENSE:
        flags.append("dense")
    if det.status is Status.TNTC:
        flags.append("tntc")
    if m.get("n_edge"):
        flags.append("edge_colonies")
    if m.get("n_bleed"):
        flags.append("neighbour_bleed")
    if (m.get("saturated_frac") or 0.0) > cfg.glare_fraction:
        flags.append("glare")
    if det.raw_count and m.get("median_delta_e") is not None and m.get("threshold"):
        if m["median_delta_e"] < cfg.low_contrast_factor * m["threshold"]:
            flags.append("low_contrast")
    area = m.get("median_region_area_mm2")
    if (det.status is Status.OK and area and plate_colony_area_mm2
            and max(area / plate_colony_area_mm2, plate_colony_area_mm2 / area) > cfg.size_outlier_factor):
        flags.append("size_outlier")
    return ordered(flags)


def plate_colony_area(plate: Plate) -> Optional[float]:
    """Median single-colony area (mm²) over the plate's countable spots."""
    areas = [
        rec.auto.metrics.get("median_region_area_mm2")
        for rec in plate.spots.values()
        if rec.auto is not None and rec.auto.status is Status.OK
        and rec.auto.metrics.get("median_region_area_mm2")
    ]
    return float(np.median(areas)) if areas else None


def plate_flags(plate: Plate, scale_mismatch: bool, cfg: CountConfig) -> list:
    flags = []
    if plate.grid is not None and plate.grid.residual_mm is not None:
        if plate.grid.residual_mm > cfg.grid_residual_max_mm:
            flags.append("grid_residual_high")
    if scale_mismatch:
        flags.append("plate_scale_mismatch")
    return ordered(flags)
