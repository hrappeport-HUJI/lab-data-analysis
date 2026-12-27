"""Per-experiment configuration.

Every physical parameter is in millimetres and converted with the scan's
calibrated ``px_per_mm``, so one configuration works at 300, 600 or 1200 dpi.
Count cutoffs (``countable_max``, ``dense_coverage``, ``tntc_coverage``) and
the export formatting are configuration, never constants baked into the
pipeline: each experiment chooses its own and the raw count, the estimate and
the status are always stored separately.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Union

PathLike = Union[str, Path]

# ANSI/SBS footprint of an OmniTray / 96-format plate and the 96-well layout.
SBS_PLATE_MM = (127.76, 85.48)
SBS_A1_OFFSET_MM = (14.38, 11.24)
SBS_PITCH_MM = 9.0


@dataclass
class CountConfig:
    """Detection and counting parameters (all lengths in mm)."""

    # Plate and grid geometry.
    plate_size_mm: tuple = SBS_PLATE_MM
    a1_offset_mm: tuple = SBS_A1_OFFSET_MM
    pitch_mm: float = SBS_PITCH_MM
    drop_diameter_mm: float = 6.0
    wall_inset_mm: float = 3.0
    detect_px_per_mm: float = 2.0
    refine_grid: bool = True
    grid_residual_max_mm: float = 1.0
    scale_mismatch_tol: float = 0.05

    # Background model fitted on the bare agar between spots.
    background_degree: int = 2
    background_px_per_mm: float = 4.0
    gap_margin_mm: float = 0.75

    # Foreground separation.
    min_delta_e: float = 10.0
    noise_k: float = 5.0
    hysteresis_low_frac: float = 0.5
    min_colony_diameter_mm: float = 0.25
    typical_colony_diameter_mm: float = 1.0
    saturation_level: int = 250

    # Status cutoffs (per experiment; ``countable_max=None`` means no count cap).
    countable_max: Optional[int] = None
    dense_coverage: float = 0.40
    tntc_coverage: float = 0.70

    # QC.
    glare_fraction: float = 0.01
    low_contrast_factor: float = 1.5
    size_outlier_factor: float = 3.0
    dilution_tolerance: float = 3.0
    dilution_min_count: int = 3
    dilution_z: float = 3.0

    def mm(self, value_mm: float, px_per_mm: float) -> float:
        return float(value_mm) * float(px_per_mm)


@dataclass
class ExportConfig:
    """How final values are written to spreadsheets (CSV always keeps raw columns)."""

    tntc_value: str = "label"  # label | estimate | blank
    dense_value: str = "count"  # count | estimate | label
    tntc_label: str = "TNTC"
    dense_label: str = "DENSE"
    unreadable_label: str = "NA"
    cfu_statuses: tuple = ("ok", "empty")
    cfu_from_estimate: bool = False  # also give CFU/mL for dense/tntc spots from the estimate
    overlay_px_per_mm: float = 10.0

    def __post_init__(self) -> None:
        if self.tntc_value not in ("label", "estimate", "blank"):
            raise ValueError(f"tntc_value must be label|estimate|blank, got {self.tntc_value!r}")
        if self.dense_value not in ("count", "estimate", "label"):
            raise ValueError(f"dense_value must be count|estimate|label, got {self.dense_value!r}")


@dataclass
class PipelineConfig:
    engine: str = "classical"
    count: CountConfig = field(default_factory=CountConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def to_dict(self) -> dict:
        return {"engine": self.engine, "count": asdict(self.count), "export": asdict(self.export)}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "PipelineConfig":
        data = dict(data or {})
        return cls(
            engine=str(data.get("engine") or "classical"),
            count=_build(CountConfig, data.get("count")),
            export=_build(ExportConfig, data.get("export")),
        )

    def detection_hash(self) -> str:
        """Hash of everything that changes automatic results (not export format)."""
        payload = json.dumps({"engine": self.engine, "count": asdict(self.count)}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _build(klass, data: Optional[dict]):
    data = dict(data or {})
    known = {f.name: f for f in fields(klass)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"Unknown {klass.__name__} option(s): {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        default = getattr(klass(), name)
        if isinstance(default, tuple) and isinstance(value, list):
            value = tuple(value)
        kwargs[name] = value
    return klass(**kwargs)


def load_config(path: Optional[PathLike]) -> PipelineConfig:
    """Read a JSON config (``{"count": {...}, "export": {...}}``); defaults if None."""
    if path is None:
        return PipelineConfig()
    return PipelineConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
