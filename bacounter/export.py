"""Exports: tidy ``counts.csv``, ``counts.xlsx`` (v1 layout), overlays, manifest.

The CSV always carries the raw columns (``status``, ``count``, ``raw_count``,
``estimate``) next to ``value``, the experiment's chosen display value
(:class:`~bacounter.config.ExportConfig`), so no export policy can hide a number.
"""

from __future__ import annotations

import csv
import io as _io
import json
import re
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import numpy as np

from bacounter import COLS, ROWS, __version__
from bacounter.config import ExportConfig, PipelineConfig
from bacounter.dilutions import DilutionTable, cfu_per_ml, inconsistent_keys
from bacounter.model import Final, Plate, Session, Status
from bacounter.qc import ordered
from bacounter.session import atomic_write_text

PathLike = Union[str, Path]

BASE_COLUMNS = [
    "scan", "plate", "well", "row", "col", "status", "count", "raw_count", "estimate", "value",
    "coverage", "flags", "reviewed", "review_by", "review_note", "auto_status", "auto_changed",
    "engine", "engine_version", "px_per_mm", "px_per_mm_source",
]
DILUTION_COLUMNS = ["dilution_plate", "dilution_well", "total_dilution", "cfu_per_mL_factor", "cfu_per_mL"]
STATUS_COLOURS = {  # RGB for overlays / review UI
    "ok": (46, 160, 67), "empty": (150, 150, 150), "dense": (230, 140, 20),
    "tntc": (210, 40, 40), "unreadable": (40, 40, 40), "not_counted": (110, 110, 200),
}


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "plate"


def display_value(fin: Final, xc: ExportConfig):
    s = fin.status
    est = None if fin.estimate is None else int(round(fin.estimate))
    if s is Status.TNTC:
        if xc.tntc_value == "estimate" and est is not None:
            return est
        return "" if xc.tntc_value == "blank" else xc.tntc_label
    if s is Status.DENSE:
        if xc.dense_value == "label":
            return xc.dense_label
        if xc.dense_value == "estimate" and est is not None:
            return est
        return fin.count if fin.count is not None else ""
    if s is Status.UNREADABLE:
        return xc.unreadable_label
    if s is Status.NOT_COUNTED:
        return ""
    return fin.count if fin.count is not None else ""


def cfu_value(fin: Final, xc: ExportConfig) -> Optional[float]:
    if fin.status.value in xc.cfu_statuses:
        return None if fin.count is None else float(fin.count)
    if xc.cfu_from_estimate and fin.status in (Status.DENSE, Status.TNTC) and fin.estimate is not None:
        return float(fin.estimate)
    return None


def spot_rows(session: Session, scan_name: str, cfg: PipelineConfig,
              dilutions: Optional[DilutionTable] = None) -> list:
    """One dict per spot with final values, flags (incl. dilution check) and CFU/mL."""
    xc = cfg.export
    rows, check = [], []
    for plate in session.plates:
        dplate = plate.dilution_plate or (plate.label if dilutions and plate.label in dilutions.plates else "")
        for rec in plate.ordered_spots():
            fin = rec.final()
            auto = rec.auto
            r = rec.review
            row = {
                "scan": scan_name,
                "plate": plate.label,
                "well": rec.well,
                "row": rec.well[0],
                "col": rec.col + 1,
                "status": fin.status.value,
                "count": fin.count,
                "raw_count": auto.raw_count if auto else None,
                "estimate": fin.estimate,
                "value": display_value(fin, xc),
                "coverage": round(auto.coverage, 4) if auto else None,
                "flags": ordered(list(plate.qc) + list(rec.qc)),
                "reviewed": rec.reviewed,
                "review_by": r.by if r else "",
                "review_note": r.note if r else "",
                "auto_status": auto.status.value if auto else "",
                "auto_changed": bool(r is not None and auto is not None and r.auto_raw_count is not None
                                     and (r.auto_raw_count != auto.raw_count
                                          or r.auto_engine_version != auto.engine_version)),
                "engine": auto.engine if auto else "",
                "engine_version": auto.engine_version if auto else "",
                "px_per_mm": round(session.scan.px_per_mm, 4) if session.scan.px_per_mm else None,
                "px_per_mm_source": session.scan.px_per_mm_source,
                "_final": fin,
            }
            if dilutions is not None:
                entry = dilutions.lookup(dplate, rec.well) if dplate else None
                row.update({
                    "dilution_plate": dplate if entry else "",
                    "dilution_well": entry.well if entry else "",
                    "total_dilution": entry.total_dilution if entry else None,
                    "cfu_per_mL_factor": entry.factor if entry else None,
                    "cfu_per_mL": cfu_per_ml(cfu_value(fin, xc), entry),
                })
                for k in dilutions.extra_columns:
                    row[k] = entry.extra.get(k, "") if entry else ""
                if entry is not None:
                    check.append({"key": len(rows), "group": (plate.label, entry.group),
                                  "dilution": entry.total_dilution, "status": fin.status, "count": fin.count})
            rows.append(row)
    if dilutions is not None:
        for i in inconsistent_keys(check, cfg.count):
            rows[i]["flags"] = ordered(rows[i]["flags"] + ["dilution_inconsistent"])
    return rows


def _columns(rows: list) -> list:
    cols = list(BASE_COLUMNS)
    for row in rows:
        for k in row:
            if k not in cols and not k.startswith("_"):
                cols.append(k)
    return cols


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return ";".join(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def write_counts_csv(rows: list, path: PathLike) -> Path:
    cols = _columns(rows)
    buf = _io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in cols})
    return atomic_write_text(path, buf.getvalue())


def write_counts_xlsx(session: Session, rows: list, path: PathLike, cfg: PipelineConfig) -> Path:
    """Grid sheet per plate + ``counts`` + ``metadata`` (the v1 workbook layout)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    bold, center = Font(bold=True), Alignment(horizontal="center")
    fills = {
        "tntc": PatternFill("solid", fgColor="FFE0A0"),
        "dense": PatternFill("solid", fgColor="FFF2CC"),
        "unreadable": PatternFill("solid", fgColor="D0D0D0"),
        "empty": PatternFill("solid", fgColor="F2F2F2"),
    }
    flagged_font = Font(color="C00000", bold=True)
    wb = Workbook()
    wb.remove(wb.active)
    by_plate: dict = {}
    for row in rows:
        by_plate.setdefault(row["plate"], {})[row["well"]] = row
    for plate in session.plates:
        ws = wb.create_sheet(title=re.sub(r"[\[\]:*?/\\]", "_", f"grid_{plate.label}")[:31])
        for c in range(COLS):
            cell = ws.cell(1, c + 2, c + 1)
            cell.font, cell.alignment = bold, center
        spots = by_plate.get(plate.label, {})
        for r in range(ROWS):
            ws.cell(r + 2, 1, chr(ord("A") + r)).font = bold
            for c in range(COLS):
                row = spots.get(f"{chr(ord('A') + r)}{c + 1}")
                cell = ws.cell(r + 2, c + 2, "" if row is None else _cell(row["value"]))
                cell.alignment = center
                if row is not None:
                    if row["status"] in fills:
                        cell.fill = fills[row["status"]]
                    if row["flags"] and not row["reviewed"]:
                        cell.font = flagged_font
        ws.column_dimensions["A"].width = 4
    ws = wb.create_sheet(title="counts")
    legacy = ["plate", "well", "row", "col", "count", "status", "flags", "method", "reviewed", "n_points"]
    cols = legacy + [c for c in _columns(rows) if c not in legacy]
    for j, h in enumerate(cols, start=1):
        ws.cell(1, j, h).font = bold
    for i, row in enumerate(rows, start=2):
        fin = row["_final"]
        vals = dict(row, method=row["engine"], n_points=len(fin.points))
        for j, h in enumerate(cols, start=1):
            ws.cell(i, j, _cell(vals.get(h)))
    ws.freeze_panes = "A2"
    ws = wb.create_sheet(title="metadata")
    meta = [
        ("image", Path(session.scan.path).name),
        ("sha256", session.scan.sha256),
        ("width_px", session.scan.width),
        ("height_px", session.scan.height),
        ("dpi", session.scan.dpi if session.scan.dpi else "unknown"),
        ("px_per_mm", session.scan.px_per_mm),
        ("px_per_mm_source", session.scan.px_per_mm_source),
        ("engine", f"{session.engine} {session.engine_version}"),
        ("config", json.dumps(cfg.to_dict())),
        ("n_plates", len(session.plates)),
        ("exported", datetime.now().isoformat(timespec="seconds")),
        ("bacounter_version", __version__),
    ]
    for plate in session.plates:
        meta.append((f"plate_{plate.label}_flags", ";".join(plate.qc)))
    for r, (k, v) in enumerate(meta, start=1):
        ws.cell(r, 1, k).font = bold
        ws.cell(r, 2, v)
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 60
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    wb.save(str(tmp))
    tmp.replace(path)
    return path


# --------------------------------------------------------------------- images

def plate_view(img: np.ndarray, plate: Plate, px_per_mm: float, xc: ExportConfig):
    """Downsampled plate crop as a PIL image + transform ``(x0, y0, scale)``."""
    from PIL import Image

    q = np.asarray(plate.quad, dtype=float)
    H, W = img.shape[:2]
    pad = 2.0 * px_per_mm
    x0 = int(max(0, np.floor(q[:, 0].min() - pad)))
    y0 = int(max(0, np.floor(q[:, 1].min() - pad)))
    x1 = int(min(W, np.ceil(q[:, 0].max() + pad)))
    y1 = int(min(H, np.ceil(q[:, 1].max() + pad)))
    scale = min(1.0, xc.overlay_px_per_mm / px_per_mm)
    im = Image.fromarray(img[y0:y1, x0:x1])
    size = (max(1, int(round((x1 - x0) * scale))), max(1, int(round((y1 - y0) * scale))))
    if scale < 1.0:
        im = im.resize(size, Image.BOX)
    return im, (x0, y0, scale)


def draw_overlay(base, plate: Plate, transform, px_per_mm: float, drop_diameter_mm: float, rows: list):
    from PIL import ImageDraw

    im = base.copy()
    d = ImageDraw.Draw(im)
    x0, y0, s = transform
    by_well = {r["well"]: r for r in rows if r["plate"] == plate.label}
    rad = drop_diameter_mm / 2.0 * px_per_mm * s
    from bacounter.grid import spot_center

    for rec in plate.ordered_spots():
        if plate.grid is None:
            break
        cx, cy = spot_center(plate.grid, rec.row, rec.col)
        cx, cy = (cx - x0) * s, (cy - y0) * s
        row = by_well.get(rec.well, {})
        colour = STATUS_COLOURS.get(row.get("status", "not_counted"), (0, 0, 0))
        width = 2
        if row.get("flags") and not row.get("reviewed"):
            d.ellipse([cx - rad - 3, cy - rad - 3, cx + rad + 3, cy + rad + 3], outline=(255, 215, 0), width=2)
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=colour, width=width)
        fin = row.get("_final")
        for px, py in (fin.points if fin else []):
            u, v = (px - x0) * s, (py - y0) * s
            d.line([u - 2, v, u + 2, v], fill=(0, 220, 255))
            d.line([u, v - 2, u, v + 2], fill=(0, 220, 255))
        text = str(row.get("value", ""))
        d.text((cx - rad, cy - rad - 11), f"{rec.well} {text}", fill=colour)
    return im


def export_scan(session: Session, scan_dir: PathLike, scan_name: str, cfg: PipelineConfig,
                dilutions: Optional[DilutionTable] = None, image=None, images: bool = True) -> list:
    """Write ``counts.csv``, ``counts.xlsx`` and (if needed) plate images for one scan."""
    scan_dir = Path(scan_dir)
    scan_dir.mkdir(parents=True, exist_ok=True)
    rows = spot_rows(session, scan_name, cfg, dilutions)
    write_counts_csv(rows, scan_dir / "counts.csv")
    try:
        write_counts_xlsx(session, rows, scan_dir / "counts.xlsx", cfg)
    except ImportError:
        warnings.warn("openpyxl is not installed: counts.xlsx skipped (counts.csv has every column)")
    if images:
        write_plate_images(session, scan_dir, cfg, rows, image=image)
    return rows


def write_plate_images(session: Session, scan_dir: Path, cfg: PipelineConfig, rows: list, image=None,
                       force: bool = False) -> None:
    views = {}
    meta_path = scan_dir / "plates.json"
    have = meta_path.is_file() and all((scan_dir / f"plate_{safe_name(p.label)}.jpg").is_file()
                                        for p in session.plates)
    arr = None
    if image is not None:
        arr = image.array
    elif force or not have:
        from bacounter.io import load_image

        if Path(session.scan.path).is_file():
            arr = load_image(session.scan.path).array
    ppm = float(session.scan.px_per_mm or 1.0)
    if arr is not None:
        for plate in session.plates:
            base, tf = plate_view(arr, plate, ppm, cfg.export)
            base.save(scan_dir / f"plate_{safe_name(plate.label)}.jpg", quality=90)
            views[plate.label] = tf
        atomic_write_text(meta_path, json.dumps({k: list(v) for k, v in views.items()}))
    elif have:
        views = {k: tuple(v) for k, v in json.loads(meta_path.read_text(encoding="utf-8")).items()}
    from PIL import Image

    for plate in session.plates:
        jpg = scan_dir / f"plate_{safe_name(plate.label)}.jpg"
        if plate.label not in views or not jpg.is_file():
            continue
        with Image.open(jpg) as base:
            over = draw_overlay(base.convert("RGB"), plate, views[plate.label], ppm,
                                cfg.count.drop_diameter_mm, rows)
        over.save(scan_dir / f"overlay_{safe_name(plate.label)}.png")


# --------------------------------------------------------------------- provenance

def git_info(path: PathLike) -> dict:
    """Branch and commit of the checkout containing ``path`` (pure Python)."""
    cur = Path(path).resolve()
    for cand in (cur, *cur.parents):
        dotgit = cand / ".git"
        if dotgit.is_file():
            text = dotgit.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                dotgit = (cand / text.split(":", 1)[1].strip()).resolve()
        if dotgit.is_dir():
            try:
                head = (dotgit / "HEAD").read_text(encoding="utf-8").strip()
            except OSError:
                return {"branch": "", "commit": ""}
            if not head.startswith("ref:"):
                return {"branch": "", "commit": head}
            ref = head.split(":", 1)[1].strip()
            common = dotgit
            if (dotgit / "commondir").is_file():
                common = (dotgit / (dotgit / "commondir").read_text(encoding="utf-8").strip()).resolve()
            for base in (dotgit, common):
                f = base / ref
                if f.is_file():
                    return {"branch": ref.rsplit("/", 1)[-1], "commit": f.read_text(encoding="utf-8").strip()}
                packed = base / "packed-refs"
                if packed.is_file():
                    for line in packed.read_text(encoding="utf-8").splitlines():
                        if line.endswith(" " + ref):
                            return {"branch": ref.rsplit("/", 1)[-1], "commit": line.split(" ", 1)[0]}
            return {"branch": ref.rsplit("/", 1)[-1], "commit": ""}
    return {"branch": "", "commit": ""}


def write_run_outputs(summary, cfg: PipelineConfig, dilutions: Optional[DilutionTable] = None,
                      inputs: Optional[dict] = None, elapsed_s: float = 0.0) -> None:
    """Root ``counts.csv`` (all scans) and ``manifest.json``."""
    out_root = Path(summary.out_root)
    all_rows = []
    scans = []
    for s in summary.scans:
        entry = {"name": s.name, "image": Path(s.image).name, "status": s.status, "error": s.error}
        if s.session is not None:
            all_rows.extend(spot_rows(s.session, s.name, cfg, dilutions))
            sc = s.session.scan
            entry.update({
                "sha256": sc.sha256, "dpi": sc.dpi, "px_per_mm": sc.px_per_mm,
                "px_per_mm_source": sc.px_per_mm_source, "plate_px_per_mm": sc.plate_px_per_mm,
                "plates": [{"label": p.label, "orientation": p.orientation, "angle_deg": round(p.angle_deg, 3),
                            "a1_corner": p.a1_corner, "a1_source": p.a1_source, "qc": p.qc,
                            "grid_source": p.grid.source if p.grid else None,
                            "grid_residual_mm": p.grid.residual_mm if p.grid else None,
                            "dilution_plate": p.dilution_plate}
                           for p in s.session.plates],
            })
        scans.append(entry)
    write_counts_csv(all_rows, out_root / "counts.csv")
    from bacounter.counting import get_method

    engine = get_method(cfg.engine)
    manifest = {
        "tool": "bacounter",
        "bacounter_version": __version__,
        "engine": engine.name,
        "engine_version": engine.version,
        "code": git_info(Path(__file__).parent),
        "config": cfg.to_dict(),
        "detection_hash": cfg.detection_hash(),
        "inputs": inputs or {},
        "scans": scans,
        "n_spots": len(all_rows),
        "n_flagged_unreviewed": sum(1 for r in all_rows if r["flags"] and not r["reviewed"]),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed_s, 2),
        "generated_at_unix": time.time(),
    }
    atomic_write_text(out_root / "manifest.json", json.dumps(manifest, indent=1, default=str))
