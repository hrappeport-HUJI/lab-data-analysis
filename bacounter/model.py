"""Session v2 data model (plain dataclasses, JSON-serialisable).

The lab rule for every reviewable analysis applies: the algorithm's output is
never edited in place.  Each spot holds

* ``auto``: the latest :class:`Detection` (replaced on every recount), and
* ``review``: the reviewer's :class:`Review` or ``None`` (never touched by the
  pipeline),

and the value everyone uses is ``final = review ?? auto``.  Spots are keyed by
well label, so re-gridding or recounting keeps every review.  ROIs are derived
from the grid on demand and never stored.  All coordinates are image pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from bacounter import COLS, ROWS

SCHEMA_VERSION = 2

Point = list  # [x, y] in image pixels


class Status(str, Enum):
    OK = "ok"
    EMPTY = "empty"
    DENSE = "dense"
    TNTC = "tntc"
    UNREADABLE = "unreadable"
    NOT_COUNTED = "not_counted"


def well_label(row: int, col: int) -> str:
    return f"{chr(ord('A') + row)}{col + 1}"


def parse_well(label: str) -> tuple[int, int]:
    text = str(label).strip().upper()
    if len(text) < 2 or not text[0].isalpha() or not text[1:].isdigit():
        raise ValueError(f"Not a well label: {label!r}")
    return ord(text[0]) - ord("A"), int(text[1:]) - 1


def _points(value) -> list:
    return [[float(p[0]), float(p[1])] for p in (value or [])]


@dataclass
class Detection:
    """One automatic counting result.  Replaced wholesale on recount."""

    engine: str
    engine_version: str
    status: Status
    raw_count: Optional[int] = None
    estimate: Optional[float] = None
    points: list = field(default_factory=list)
    coverage: float = 0.0
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "engine_version": self.engine_version,
            "status": self.status.value,
            "raw_count": self.raw_count,
            "estimate": self.estimate,
            "points": _points(self.points),
            "coverage": float(self.coverage),
            "params": dict(self.params),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        return cls(
            engine=str(d.get("engine", "")),
            engine_version=str(d.get("engine_version", "")),
            status=Status(d.get("status", "not_counted")),
            raw_count=None if d.get("raw_count") is None else int(d["raw_count"]),
            estimate=None if d.get("estimate") is None else float(d["estimate"]),
            points=_points(d.get("points")),
            coverage=float(d.get("coverage") or 0.0),
            params=dict(d.get("params") or {}),
            metrics=dict(d.get("metrics") or {}),
        )


@dataclass
class Review:
    """A reviewer's decision.  Unset fields fall back to ``auto``.

    ``points`` replaces the automatic markers when the reviewer edited them;
    ``count`` overrides the number outright; ``accepted`` records that the
    automatic result was checked and kept.  ``auto_raw_count`` and
    ``auto_engine_version`` snapshot what the reviewer saw, so a later recount
    that changes the automatic result can be shown as "auto changed since review".
    """

    status: Optional[Status] = None
    count: Optional[int] = None
    points: Optional[list] = None
    accepted: bool = False
    note: str = ""
    by: str = ""
    at: float = field(default_factory=time.time)
    auto_raw_count: Optional[int] = None
    auto_engine_version: str = ""

    def to_dict(self) -> dict:
        return {
            "status": self.status.value if self.status else None,
            "count": self.count,
            "points": None if self.points is None else _points(self.points),
            "accepted": bool(self.accepted),
            "note": self.note,
            "by": self.by,
            "at": float(self.at),
            "auto_raw_count": self.auto_raw_count,
            "auto_engine_version": self.auto_engine_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Review":
        status = d.get("status")
        return cls(
            status=Status(status) if status else None,
            count=None if d.get("count") in (None, "") else int(d["count"]),
            points=None if d.get("points") is None else _points(d["points"]),
            accepted=bool(d.get("accepted", False)),
            note=str(d.get("note") or ""),
            by=str(d.get("by") or ""),
            at=float(d.get("at") or time.time()),
            auto_raw_count=None if d.get("auto_raw_count") is None else int(d["auto_raw_count"]),
            auto_engine_version=str(d.get("auto_engine_version") or ""),
        )


@dataclass
class Final:
    status: Status
    count: Optional[int]
    estimate: Optional[float]
    points: list
    source: str  # auto | review | none


@dataclass
class SpotRecord:
    well: str
    auto: Optional[Detection] = None
    review: Optional[Review] = None
    qc: list = field(default_factory=list)  # QC reasons from the automatic pass

    @property
    def row(self) -> int:
        return parse_well(self.well)[0]

    @property
    def col(self) -> int:
        return parse_well(self.well)[1]

    @property
    def reviewed(self) -> bool:
        return self.review is not None

    def final(self) -> Final:
        auto = self.auto
        a_status = auto.status if auto else Status.NOT_COUNTED
        a_count = auto.raw_count if auto else None
        a_est = auto.estimate if auto else None
        a_pts = list(auto.points) if auto else []
        r = self.review
        if r is None:
            return Final(a_status, a_count, a_est, a_pts, "auto" if auto else "none")
        points = list(r.points) if r.points is not None else a_pts
        if r.count is not None:
            count: Optional[int] = int(r.count)
        elif r.points is not None:
            count = len(r.points)
        else:
            count = a_count
        if r.status is not None:
            status = r.status
        elif r.count is not None or r.points is not None:
            status = Status.EMPTY if count == 0 else Status.OK
        else:
            status = a_status
        return Final(status, count, a_est, points, "review")

    def to_dict(self) -> dict:
        return {
            "well": self.well,
            "auto": self.auto.to_dict() if self.auto else None,
            "review": self.review.to_dict() if self.review else None,
            "qc": list(self.qc),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SpotRecord":
        return cls(
            well=str(d["well"]),
            auto=Detection.from_dict(d["auto"]) if d.get("auto") else None,
            review=Review.from_dict(d["review"]) if d.get("review") else None,
            qc=list(d.get("qc") or []),
        )


@dataclass
class GridSpec:
    """Affine 8x12 grid: centre(r, c) = origin + c * col_vec + r * row_vec."""

    origin: list
    col_vec: list
    row_vec: list
    rows: int = ROWS
    cols: int = COLS
    source: str = "seed"  # seed | refined | manual
    residual_mm: Optional[float] = None
    n_fit: int = 0

    def to_dict(self) -> dict:
        return {
            "origin": [float(v) for v in self.origin],
            "col_vec": [float(v) for v in self.col_vec],
            "row_vec": [float(v) for v in self.row_vec],
            "rows": self.rows,
            "cols": self.cols,
            "source": self.source,
            "residual_mm": self.residual_mm,
            "n_fit": self.n_fit,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GridSpec":
        return cls(
            origin=[float(v) for v in d["origin"]],
            col_vec=[float(v) for v in d["col_vec"]],
            row_vec=[float(v) for v in d["row_vec"]],
            rows=int(d.get("rows", ROWS)),
            cols=int(d.get("cols", COLS)),
            source=str(d.get("source", "seed")),
            residual_mm=None if d.get("residual_mm") is None else float(d["residual_mm"]),
            n_fit=int(d.get("n_fit") or 0),
        )


@dataclass
class Plate:
    id: int
    label: str
    quad: list  # 4 corners [A1 corner, A12 corner, H12 corner, H1 corner]
    angle_deg: float = 0.0
    orientation: str = "landscape"  # landscape | portrait
    a1_corner: str = "top-left"
    a1_source: str = "default"  # default | plates_csv | manual
    grid: Optional[GridSpec] = None
    spots: dict = field(default_factory=dict)  # well -> SpotRecord
    qc: list = field(default_factory=list)
    dilution_plate: str = ""
    excluded: bool = False

    def spot(self, well: str) -> SpotRecord:
        well = well.strip().upper()
        if well not in self.spots:
            self.spots[well] = SpotRecord(well=well)
        return self.spots[well]

    def ordered_spots(self) -> list:
        return sorted(self.spots.values(), key=lambda s: (s.row, s.col))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "quad": [[float(x), float(y)] for x, y in self.quad],
            "angle_deg": float(self.angle_deg),
            "orientation": self.orientation,
            "a1_corner": self.a1_corner,
            "a1_source": self.a1_source,
            "grid": self.grid.to_dict() if self.grid else None,
            "spots": [s.to_dict() for s in self.ordered_spots()],
            "qc": list(self.qc),
            "dilution_plate": self.dilution_plate,
            "excluded": bool(self.excluded),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Plate":
        spots = {}
        for sd in d.get("spots") or []:
            rec = SpotRecord.from_dict(sd)
            spots[rec.well] = rec
        return cls(
            id=int(d["id"]),
            label=str(d.get("label") or d["id"]),
            quad=[[float(x), float(y)] for x, y in d["quad"]],
            angle_deg=float(d.get("angle_deg") or 0.0),
            orientation=str(d.get("orientation") or "landscape"),
            a1_corner=str(d.get("a1_corner") or "top-left"),
            a1_source=str(d.get("a1_source") or "default"),
            grid=GridSpec.from_dict(d["grid"]) if d.get("grid") else None,
            spots=spots,
            qc=list(d.get("qc") or []),
            dilution_plate=str(d.get("dilution_plate") or ""),
            excluded=bool(d.get("excluded", False)),
        )


@dataclass
class ScanInfo:
    path: str  # relative to the session file when saved
    sha256: str = ""
    width: int = 0
    height: int = 0
    dpi: Optional[float] = None
    px_per_mm: Optional[float] = None
    px_per_mm_source: str = ""  # dpi | plate_geometry | config
    plate_px_per_mm: Optional[float] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "ScanInfo":
        return cls(
            path=str(d.get("path", "")),
            sha256=str(d.get("sha256") or ""),
            width=int(d.get("width") or 0),
            height=int(d.get("height") or 0),
            dpi=None if d.get("dpi") in (None, "") else float(d["dpi"]),
            px_per_mm=None if d.get("px_per_mm") in (None, "") else float(d["px_per_mm"]),
            px_per_mm_source=str(d.get("px_per_mm_source") or ""),
            plate_px_per_mm=None if d.get("plate_px_per_mm") in (None, "") else float(d["plate_px_per_mm"]),
        )


@dataclass
class Session:
    scan: ScanInfo
    plates: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    config_hash: str = ""
    engine: str = ""
    engine_version: str = ""
    bacounter_version: str = ""
    created: float = field(default_factory=time.time)
    modified: float = field(default_factory=time.time)
    migrated_from: Optional[int] = None
    schema_version: int = SCHEMA_VERSION

    def plate(self, label: str) -> Plate:
        for p in self.plates:
            if p.label == str(label):
                return p
        raise KeyError(f"No plate labelled {label!r}")

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "scan": self.scan.to_dict(),
            "plates": [p.to_dict() for p in self.plates],
            "config": self.config,
            "config_hash": self.config_hash,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "bacounter_version": self.bacounter_version,
            "created": self.created,
            "modified": self.modified,
            "migrated_from": self.migrated_from,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Session":
        version = int(d.get("schema_version") or 1)
        if version == 1:
            return migrate_v1(d)
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported BaCounter session schema_version {version}")
        return cls(
            scan=ScanInfo.from_dict(d["scan"]),
            plates=[Plate.from_dict(p) for p in d.get("plates") or []],
            config=dict(d.get("config") or {}),
            config_hash=str(d.get("config_hash") or ""),
            engine=str(d.get("engine") or ""),
            engine_version=str(d.get("engine_version") or ""),
            bacounter_version=str(d.get("bacounter_version") or ""),
            created=float(d.get("created") or time.time()),
            modified=float(d.get("modified") or time.time()),
            migrated_from=d.get("migrated_from"),
        )


_V1_STATUS = {"ok": Status.OK, "empty": Status.EMPTY, "tntc": Status.TNTC, "unreadable": Status.UNREADABLE}


def migrate_v1(d: dict) -> Session:
    """Convert a v1 (iteration-1 napari) session.

    v1 stored manual edits over the algorithm result, so a reviewed v1 spot's
    numbers become both the migrated ``auto`` (what was on file) and a
    ``review`` (so a recount can never overwrite them).  Stored ROIs and the
    unused ``low_signal`` field are dropped.
    """
    scan = d.get("scan") or {}
    plates = []
    for pd in d.get("plates") or []:
        grid = None
        g = pd.get("grid")
        if g and g.get("corners"):
            rows, cols = int(g.get("rows", ROWS)), int(g.get("cols", COLS))
            tl, tr, _br, bl = [list(map(float, c)) for c in g["corners"]]
            grid = GridSpec(
                origin=tl,
                col_vec=[(tr[0] - tl[0]) / max(cols - 1, 1), (tr[1] - tl[1]) / max(cols - 1, 1)],
                row_vec=[(bl[0] - tl[0]) / max(rows - 1, 1), (bl[1] - tl[1]) / max(rows - 1, 1)],
                rows=rows,
                cols=cols,
                source="manual",
            )
        spots = {}
        for sd in pd.get("spots") or []:
            well = str(sd.get("label") or well_label(int(sd["row"]), int(sd["col"])))
            res = sd.get("result")
            status = _V1_STATUS.get(str(sd.get("status") or "ok"), Status.OK)
            auto = None
            if res is not None:
                count = int(res.get("count") or 0)
                if status is Status.OK and count == 0:
                    status = Status.EMPTY
                auto = Detection(
                    engine=str(res.get("method") or "v1"),
                    engine_version="v1",
                    status=status,
                    raw_count=count,
                    points=_points(res.get("points")),
                    coverage=float((res.get("area_stats") or {}).get("coverage") or 0.0),
                    params=dict(res.get("params") or {}),
                    metrics={"v1_flags": list(res.get("flags") or [])},
                )
            review = None
            if sd.get("reviewed") or (res is not None and res.get("method") == "manual"):
                review = Review(
                    status=status,
                    count=auto.raw_count if auto else None,
                    points=list(auto.points) if auto else None,
                    note=str(sd.get("notes") or ""),
                    by="v1-migration",
                    auto_raw_count=auto.raw_count if auto else None,
                    auto_engine_version="v1",
                )
            spots[well] = SpotRecord(well=well, auto=auto, review=review)
        quad = pd.get("quad") or [[0, 0], [0, 0], [0, 0], [0, 0]]
        plates.append(
            Plate(
                id=int(pd.get("id", len(plates) + 1)),
                label=str(pd.get("label") or pd.get("id", len(plates) + 1)),
                quad=[[float(x), float(y)] for x, y in quad],
                grid=grid,
                spots=spots,
                a1_source="manual",
            )
        )
    return Session(
        scan=ScanInfo(
            path=str(scan.get("path", "")),
            sha256=str(scan.get("sha256") or ""),
            width=int(scan.get("width") or 0),
            height=int(scan.get("height") or 0),
            dpi=scan.get("dpi"),
        ),
        plates=plates,
        config={"v1_method": d.get("method"), "v1_params": d.get("params") or {}},
        engine=str(d.get("method") or ""),
        engine_version="v1",
        created=float(d.get("created") or time.time()),
        modified=float(d.get("modified") or time.time()),
        migrated_from=1,
    )


def spot_summary(rec: SpotRecord) -> dict[str, Any]:
    """Small dict used by exports and the review UI."""
    fin = rec.final()
    return {
        "well": rec.well,
        "status": fin.status.value,
        "count": fin.count,
        "estimate": fin.estimate,
        "source": fin.source,
        "reviewed": rec.reviewed,
    }
