"""Headless orchestration.

``load -> calibrate px/mm -> detect plates -> seed grid -> background model ->
refine grid -> count every droplet -> estimates + QC``.  Re-running only ever
replaces ``auto`` results: reviews are carried over by plate label and well,
and a manually placed grid is kept unless a regrid is requested.
"""

from __future__ import annotations

import csv
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np

from bacounter import __version__
from bacounter.config import PipelineConfig
from bacounter.counting import get_method
from bacounter.dilutions import DilutionTable
from bacounter.grid import cell_window, refine_grid, seed_grid, spot_center
from bacounter.io import LoadedImage, calibrate, file_sha256, list_images, load_image
from bacounter.model import Detection, GridSpec, Plate, ScanInfo, Session, Status, well_label
from bacounter.plate_detect import detect_plates, plate_quad
from bacounter.qc import plate_colony_area, plate_flags, spot_flags
from bacounter.segment import fit_background, grid_observations, lowres_delta_e, plate_lowres, spot_signal
from bacounter.session import SESSION_NAME, load_session, save_session

PathLike = Union[str, Path]
LogFn = Callable[[str], None]


# --------------------------------------------------------------------- plates.csv

@dataclass
class PlateSpec:
    plate: str  # 1-based detection index (row-major on the scan) or a label
    scan: str = ""  # scan file name/stem; empty = every scan
    label: str = ""
    dilution_plate: str = ""
    a1_corner: str = ""
    exclude: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def load_plate_specs(path: Optional[PathLike]) -> list:
    """``plates.csv`` columns: plate, [scan], [label], [dilution_plate], [a1_corner], [exclude]."""
    if path is None:
        return []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    specs = []
    for i, raw in enumerate(rows, start=2):
        row = {str(k).strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        if not row.get("plate"):
            raise ValueError(f"plates.csv line {i}: 'plate' column is required")
        specs.append(PlateSpec(
            plate=row["plate"],
            scan=row.get("scan", ""),
            label=row.get("label", ""),
            dilution_plate=row.get("dilution_plate", ""),
            a1_corner=row.get("a1_corner", ""),
            exclude=row.get("exclude", "").lower() in ("1", "true", "yes", "y", "x"),
        ))
    return specs


def specs_for_scan(specs: list, scan_path: PathLike) -> dict:
    p = Path(scan_path)
    out = {}
    for s in specs:
        if s.scan and s.scan not in (p.name, p.stem):
            continue
        out[str(s.plate)] = s
    return out


# --------------------------------------------------------------------- per plate

def count_plate(img: np.ndarray, plate: Plate, px_per_mm: float, cfg: PipelineConfig,
                refine: bool = True) -> Plate:
    """(Re)compute ``auto`` and ``qc`` for every spot; ``review`` is never touched."""
    c = cfg.count
    if plate.grid is None or plate.grid.source != "manual":
        plate.grid = seed_grid(plate.quad, c)
    low = plate_lowres(img, plate.quad, px_per_mm, c)
    bg = fit_background(low, plate.grid, px_per_mm, c)
    if refine and c.refine_grid and plate.grid.source != "manual":
        obs = grid_observations(low, lowres_delta_e(low, bg), plate.grid, px_per_mm, c)
        refined = refine_grid(plate.grid, obs, px_per_mm, c)
        if refined is not plate.grid:
            plate.grid = refined
            bg = fit_background(low, plate.grid, px_per_mm, c)
    engine = get_method(cfg.engine)
    grid = plate.grid
    for r in range(grid.rows):
        for col in range(grid.cols):
            rec = plate.spot(well_label(r, col))
            if plate.excluded:
                rec.auto = Detection(engine.name, engine.version, Status.NOT_COUNTED)
                continue
            sig = spot_signal(img, cell_window(grid, r, col, img.shape), spot_center(grid, r, col),
                              bg, px_per_mm, c)
            if sig is None:
                rec.auto = Detection(engine.name, engine.version, Status.UNREADABLE)
            else:
                rec.auto = engine.count(sig, px_per_mm, c)
    ref = plate_colony_area(plate)
    ref_area = ref or float(np.pi * (c.typical_colony_diameter_mm / 2.0) ** 2)
    for rec in plate.spots.values():
        det = rec.auto
        if det is None:
            continue
        fg = det.metrics.get("fg_area_mm2")
        if fg is not None:
            det.estimate = round(float(fg) / ref_area, 1)
            det.metrics["estimate_ref_area_mm2"] = ref_area
            det.metrics["estimate_ref_source"] = "plate" if ref else "config"
        rec.qc = spot_flags(det, c, ref)
    plate.qc = [f for f in plate.qc if f == "plate_scale_mismatch"]
    plate.qc = plate_flags(plate, "plate_scale_mismatch" in plate.qc, c)
    return plate


def regrid_plate(img: np.ndarray, session: Session, label: str, grid: GridSpec,
                 cfg: Optional[PipelineConfig] = None) -> Plate:
    """Apply a manually corrected grid and recount that plate (reviews kept)."""
    cfg = cfg or PipelineConfig.from_dict(session.config.get("pipeline"))
    plate = session.plate(label)
    grid.source = "manual"
    plate.grid = grid
    return count_plate(img, plate, float(session.scan.px_per_mm), cfg, refine=False)


# --------------------------------------------------------------------- per image

def analyse_image(image: LoadedImage, cfg: Optional[PipelineConfig] = None, specs: Optional[dict] = None,
                  previous: Optional[Session] = None, regrid: bool = False,
                  px_per_mm: Optional[float] = None) -> Session:
    cfg = cfg or PipelineConfig()
    specs = specs or {}
    c = cfg.count
    img = image.array
    dpi_ppm = image.dpi / 25.4 if image.dpi else None
    geoms, measured = detect_plates(img, px_per_mm or dpi_ppm, c)
    cal = calibrate(image.dpi, measured, c.scale_mismatch_tol, override_px_per_mm=px_per_mm)
    used = px_per_mm or dpi_ppm
    if used is None or abs(cal.px_per_mm / used - 1.0) > 1e-6:
        geoms, measured2 = detect_plates(img, cal.px_per_mm, c)
        measured = measured or measured2
    ppm = cal.px_per_mm
    engine = get_method(cfg.engine)
    session = Session(
        scan=ScanInfo(path=str(Path(image.path).resolve()), sha256=image.sha256, width=image.width,
                      height=image.height, dpi=image.dpi, px_per_mm=ppm, px_per_mm_source=cal.source,
                      plate_px_per_mm=measured),
        config={"pipeline": cfg.to_dict(), "plates": {k: v.to_dict() for k, v in specs.items()}},
        config_hash=cfg.detection_hash(),
        engine=engine.name,
        engine_version=engine.version,
        bacounter_version=__version__,
    )
    prev_plates = {p.label: p for p in (previous.plates if previous else [])}
    if previous is not None:
        session.created = previous.created
    for i, geom in enumerate(geoms, start=1):
        spec = specs.get(str(i))
        label = (spec.label if spec and spec.label else str(i))
        spec = spec or specs.get(label)
        q = plate_quad(geom, spec.a1_corner if spec and spec.a1_corner else None)
        plate = Plate(id=i, label=label, quad=q["quad"], angle_deg=q["angle_deg"],
                      orientation=q["orientation"], a1_corner=q["a1_corner"],
                      a1_source="plates_csv" if spec and spec.a1_corner else "default",
                      dilution_plate=(spec.dilution_plate if spec else ""),
                      excluded=bool(spec.exclude) if spec else False)
        old = prev_plates.pop(label, None)
        if old is not None and old.grid is not None and old.grid.source == "manual" and not regrid:
            plate.quad, plate.grid = old.quad, old.grid
            plate.a1_corner, plate.a1_source = old.a1_corner, old.a1_source
        if cal.mismatch or geom.footprint_error > 2 * c.scale_mismatch_tol:
            plate.qc = ["plate_scale_mismatch"]
        count_plate(img, plate, ppm, cfg)
        if old is not None:
            for well, rec in old.spots.items():
                if rec.review is not None:
                    plate.spot(well).review = rec.review
        session.plates.append(plate)
    for old in prev_plates.values():  # never drop a plate that holds reviews
        if any(r.review is not None for r in old.spots.values()):
            if "plate_not_redetected" not in old.qc:
                old.qc.append("plate_not_redetected")
            session.plates.append(old)
    return session


# --------------------------------------------------------------------- batch

@dataclass
class ScanResult:
    name: str
    image: str
    out_dir: Path
    session: Session
    status: str  # analysed | unchanged | failed
    error: str = ""


@dataclass
class RunSummary:
    out_root: Path
    scans: list = field(default_factory=list)

    def to_dict(self) -> dict:
        n_plates = sum(len(s.session.plates) for s in self.scans if s.session)
        return {"out_root": str(self.out_root), "n_scans": len(self.scans), "n_plates": n_plates,
                "scans": [{"name": s.name, "status": s.status, "error": s.error} for s in self.scans]}


def _specs_signature(specs: dict) -> str:
    payload = json.dumps({k: v.to_dict() for k, v in sorted(specs.items())}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def scan_names(images: list) -> list:
    names, seen = [], {}
    for p in images:
        stem = Path(p).stem
        n = seen.get(stem, 0)
        seen[stem] = n + 1
        names.append(stem if n == 0 else f"{stem}_{n + 1}")
    return names


def process_scan(image_path: PathLike, out_dir: PathLike, cfg: PipelineConfig, specs: Optional[dict] = None,
                 force: bool = False, regrid: bool = False, log: LogFn = print,
                 px_per_mm: Optional[float] = None) -> tuple:
    """Analyse one scan into ``out_dir/session.json``; returns (session, status, image or None)."""
    out_dir = Path(out_dir)
    session_path = out_dir / SESSION_NAME
    specs = specs or {}
    previous = load_session(session_path) if session_path.is_file() else None
    sha = file_sha256(image_path)
    engine = get_method(cfg.engine)
    if (previous is not None and not force and not regrid and previous.scan.sha256 == sha
            and previous.config_hash == cfg.detection_hash() and previous.engine_version == engine.version
            and previous.config.get("plates_signature") == _specs_signature(specs)):
        log(f"  unchanged: {Path(image_path).name} (use --force to recount; reviews are kept either way)")
        return previous, "unchanged", None
    if previous is not None and previous.scan.sha256 and previous.scan.sha256 != sha:
        log(f"  warning: {Path(image_path).name} changed since the last run; reviews are kept, check them")
    image = load_image(image_path)
    session = analyse_image(image, cfg, specs, previous=previous, regrid=regrid, px_per_mm=px_per_mm)
    session.config["plates_signature"] = _specs_signature(specs)
    save_session(session, session_path)
    session.scan.path = str(Path(image_path).resolve())
    return session, "analysed", image


def run(inputs, out_root: PathLike, cfg: Optional[PipelineConfig] = None, plates_csv: Optional[PathLike] = None,
        dilutions_csv: Optional[PathLike] = None, force: bool = False, regrid: bool = False,
        log: LogFn = print, cancel_event: Optional[threading.Event] = None,
        px_per_mm: Optional[float] = None) -> RunSummary:
    """Batch entry point used by the CLI and the Lab Hub."""
    from bacounter import export, web_review

    cfg = cfg or PipelineConfig()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    images = list_images(inputs)
    if not images:
        raise FileNotFoundError("No scan images found (.tif, .tiff, .png, .jpg, .bmp)")
    specs_all = load_plate_specs(plates_csv)
    dilutions = DilutionTable.load(dilutions_csv) if dilutions_csv else None
    summary = RunSummary(out_root=out_root)
    t0 = time.time()
    for path, name in zip(images, scan_names(images)):
        if cancel_event is not None and cancel_event.is_set():
            log("cancelled")
            break
        log(f"[{len(summary.scans) + 1}/{len(images)}] {path.name}")
        scan_dir = out_root / name
        try:
            session, status, image = process_scan(path, scan_dir, cfg, specs_for_scan(specs_all, path),
                                                  force=force, regrid=regrid, log=log, px_per_mm=px_per_mm)
            export.export_scan(session, scan_dir, name, cfg, dilutions=dilutions, image=image)
            summary.scans.append(ScanResult(name, str(path), scan_dir, session, status))
            for plate in session.plates:
                n_rev = sum(1 for s in plate.spots.values() if s.qc and s.review is None)
                log(f"  plate {plate.label}: {plate.orientation}, grid {plate.grid.source if plate.grid else '-'}"
                    f", {n_rev} spot(s) to review")
        except Exception as exc:  # keep going; report at the end
            log(f"  FAILED: {exc}")
            summary.scans.append(ScanResult(name, str(path), scan_dir, None, "failed", str(exc)))
    export.write_run_outputs(summary, cfg, dilutions=dilutions,
                             inputs={"plates_csv": str(plates_csv or ""), "dilutions_csv": str(dilutions_csv or "")},
                             elapsed_s=time.time() - t0)
    web_review.write_review_page(out_root)
    return summary

