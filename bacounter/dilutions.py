"""Optional join to ``dilution_plates.csv``: CFU/mL and the 10x-step check.

The CSV is the one the lab's dilution-plate workflow writes: one row per
dilution-plate well with at least ``dilution_plate``, ``well`` and
``total_dilution`` and either ``cfu_per_mL_factor`` or ``plated_uL``.  Other
columns (``label``, ``source_well``, conditions, replicates) are carried into
the export.  An optional ``spot_well`` column maps a dilution well to a
different spot on the agar plate (default: same well).

Which agar plate came from which dilution plate is set per plate
(``dilution_plate`` in ``plates.csv``), or matched by plate label.

Consistency: within a sample (``sample`` column, else ``source_plate`` +
``source_well``, else the dilution-plate column), adjacent dilution steps must
differ by about their dilution ratio.  A pair is flagged when the observed
ratio is off by more than ``dilution_tolerance``-fold *and* the deviation is
beyond ``dilution_z`` Poisson standard errors, or when the more dilute spot is
dense/TNTC while the less dilute one is countable.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from bacounter.config import CountConfig
from bacounter.model import Status, parse_well

PathLike = Union[str, Path]


def _num(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


@dataclass
class DilutionEntry:
    dilution_plate: str
    well: str
    spot_well: str
    total_dilution: float  # dilution factor >= 1 (e.g. 1e6)
    factor: Optional[float]  # CFU/mL per colony
    group: str
    extra: dict = field(default_factory=dict)


class DilutionTable:
    def __init__(self, entries: list):
        self.entries = {(e.dilution_plate, e.spot_well): e for e in entries}
        self.plates = sorted({e.dilution_plate for e in entries})
        self.extra_columns: list = []
        for e in entries:
            for k in e.extra:
                if k not in self.extra_columns:
                    self.extra_columns.append(k)

    def lookup(self, dilution_plate: str, spot_well: str) -> Optional[DilutionEntry]:
        return self.entries.get((str(dilution_plate), spot_well.upper()))

    @classmethod
    def load(cls, path: PathLike) -> "DilutionTable":
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return cls.from_rows(rows)

    @classmethod
    def from_rows(cls, rows: list) -> "DilutionTable":
        entries = []
        for i, raw in enumerate(rows, start=2):
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k}
            low = {k.lower(): v for k, v in row.items()}
            dp = str(low.get("dilution_plate") or "").strip()
            well = str(low.get("well") or "").strip().upper()
            if not dp or not well:
                raise ValueError(f"dilution_plates.csv line {i}: needs dilution_plate and well")
            parse_well(well)
            spot_well = str(low.get("spot_well") or well).strip().upper()
            total = _num(low.get("total_dilution"))
            if total is None or total <= 0:
                raise ValueError(f"dilution_plates.csv line {i}: total_dilution missing or not positive")
            if total < 1:
                total = 1.0 / total
            factor = _num(low.get("cfu_per_ml_factor"))
            plated = _num(low.get("plated_ul"))
            if factor is None and plated:
                factor = total * 1000.0 / plated
            if low.get("sample"):
                group = f"{dp}|{low['sample']}"
            elif low.get("source_well"):
                group = f"{dp}|{low.get('source_plate') or ''}|{low['source_well']}"
            else:
                group = f"{dp}|col{parse_well(well)[1] + 1}"
            reserved = {"dilution_plate", "well", "spot_well", "total_dilution", "cfu_per_ml_factor"}
            extra = {k: v for k, v in row.items() if k.lower() not in reserved}
            entries.append(DilutionEntry(dp, well, spot_well, float(total), factor, group, extra))
        return cls(entries)


def cfu_per_ml(value: Optional[float], entry: Optional[DilutionEntry]) -> Optional[float]:
    if value is None or entry is None or entry.factor is None:
        return None
    return float(value) * entry.factor


_COUNTABLE = (Status.OK, Status.EMPTY)
_CROWDED = (Status.DENSE, Status.TNTC)


def inconsistent_keys(items: list, cfg: CountConfig) -> set:
    """``items``: dicts with key, group, dilution, status (Status), count.  Returns flagged keys."""
    groups: dict = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    flagged = set()
    tol = math.log(max(cfg.dilution_tolerance, 1.0))
    for members in groups.values():
        members = sorted(members, key=lambda it: it["dilution"])
        for a, b in zip(members, members[1:]):
            if b["dilution"] <= a["dilution"]:
                continue
            expected = math.log(b["dilution"] / a["dilution"])
            if b["status"] in _CROWDED and a["status"] in _COUNTABLE:
                flagged.update((a["key"], b["key"]))
                continue
            if a["status"] not in _COUNTABLE or b["status"] not in _COUNTABLE:
                continue
            ca, cb = a["count"], b["count"]
            if ca is None or cb is None or ca + cb < cfg.dilution_min_count:
                continue
            observed = math.log((ca + 0.5) / (cb + 0.5))
            se = math.sqrt(1.0 / (ca + 0.5) + 1.0 / (cb + 0.5))
            dev = abs(observed - expected)
            if dev > tol and dev > cfg.dilution_z * se:
                flagged.update((a["key"], b["key"]))
    return flagged
