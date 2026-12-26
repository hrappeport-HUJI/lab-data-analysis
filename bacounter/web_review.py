"""Browser review of a BaCounter output folder, standalone or in the Lab Hub.

* ``bacounter review <out>`` starts a small local server (stdlib only, bound to
  127.0.0.1 by default).  The page edits each spot's ``review`` through a JSON
  API; every save rewrites that scan's ``session.json`` atomically and refreshes
  the CSV/XLSX/overlay exports.  ``auto`` results are never modified.
* ``review.html`` is also written next to the results with the data embedded, so
  the Lab Hub (``spotplate`` experiment type) can serve it as a static artifact.
  Without the API the page keeps edits in the browser and offers them as a
  ``reviews.json`` download, which ``bacounter import-reviews`` merges.

The Hub glue (``hub_scan``, ``hub_job_config``, ``hub_run``) is here too, so the
Hub registration in ``microscopy/position_viewer/experiment_types.py`` stays a
few lines.
"""

from __future__ import annotations

import csv
import json
import mimetypes
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional, Union
from urllib.parse import unquote, urlparse

from bacounter import __version__
from bacounter.config import PipelineConfig
from bacounter.dilutions import DilutionTable
from bacounter.grid import spot_center
from bacounter.model import Review, Status
from bacounter.qc import FLAGS
from bacounter.session import SESSION_NAME, atomic_write_text, load_session, save_session

PathLike = Union[str, Path]
TEMPLATE = Path(__file__).with_name("web") / "review.html"
PAYLOAD_MARK = "/*__BACOUNTER_PAYLOAD__*/null"
_LOCK = threading.RLock()
MAX_BODY = 4 << 20


# --------------------------------------------------------------------- payload

def scan_dirs(out_root: PathLike) -> list:
    root = Path(out_root)
    return sorted((p.name, p) for p in root.iterdir() if (p / SESSION_NAME).is_file()) if root.is_dir() else []


def _run_context(out_root: Path) -> tuple:
    cfg, dil = PipelineConfig(), None
    manifest = out_root / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        cfg = PipelineConfig.from_dict(data.get("config"))
        dpath = (data.get("inputs") or {}).get("dilutions_csv")
        if dpath and Path(dpath).is_file():
            dil = DilutionTable.load(dpath)
    return cfg, dil


def build_payload(out_root: PathLike) -> dict:
    from bacounter.export import safe_name, spot_rows

    out_root = Path(out_root)
    cfg, dil = _run_context(out_root)
    scans = []
    for name, sdir in scan_dirs(out_root):
        session = load_session(sdir / SESSION_NAME)
        rows = {(r["plate"], r["well"]): r for r in spot_rows(session, name, cfg, dil)}
        views = {}
        if (sdir / "plates.json").is_file():
            views = json.loads((sdir / "plates.json").read_text(encoding="utf-8"))
        ppm = float(session.scan.px_per_mm or 1.0)
        plates = []
        for plate in session.plates:
            x0, y0, s = views.get(plate.label, (0.0, 0.0, 1.0))

            def tf(p):
                return [round((p[0] - x0) * s, 2), round((p[1] - y0) * s, 2)]

            spots = []
            for rec in plate.ordered_spots():
                row = rows.get((plate.label, rec.well), {})
                fin = row.get("_final")
                center = spot_center(plate.grid, rec.row, rec.col) if plate.grid else (0, 0)
                auto = rec.auto
                spots.append({
                    "well": rec.well,
                    "c": tf(center),
                    "status": row.get("status"),
                    "count": row.get("count"),
                    "estimate": row.get("estimate"),
                    "value": row.get("value"),
                    "flags": row.get("flags", []),
                    "cfu": row.get("cfu_per_mL"),
                    "dilution": row.get("total_dilution"),
                    "auto_changed": row.get("auto_changed", False),
                    "points": [tf(p) for p in (fin.points if fin else [])],
                    "auto": None if auto is None else {
                        "status": auto.status.value, "raw_count": auto.raw_count, "estimate": auto.estimate,
                        "coverage": round(auto.coverage, 3), "points": [tf(p) for p in auto.points],
                    },
                    "review": None if rec.review is None else {
                        "status": rec.review.status.value if rec.review.status else None,
                        "count": rec.review.count,
                        "edited_points": rec.review.points is not None,
                        "accepted": rec.review.accepted,
                        "note": rec.review.note,
                        "by": rec.review.by,
                        "at": rec.review.at,
                    },
                })
            plates.append({
                "label": plate.label,
                "image": f"{name}/plate_{safe_name(plate.label)}.jpg",
                "overlay": f"{name}/overlay_{safe_name(plate.label)}.png",
                "scale": s,
                "drop_r": round(cfg.count.drop_diameter_mm / 2.0 * ppm * s, 2),
                "pitch": round(cfg.count.pitch_mm * ppm * s, 2),
                "orientation": plate.orientation,
                "a1_corner": plate.a1_corner,
                "qc": plate.qc,
                "grid_source": plate.grid.source if plate.grid else None,
                "grid_residual_mm": plate.grid.residual_mm if plate.grid else None,
                "excluded": plate.excluded,
                "spots": spots,
            })
        scans.append({"name": name, "image": Path(session.scan.path).name,
                      "px_per_mm": session.scan.px_per_mm, "px_per_mm_source": session.scan.px_per_mm_source,
                      "plates": plates})
    return {
        "version": __version__,
        "generated": time.time(),
        "statuses": [s.value for s in Status],
        "flags": list(FLAGS),
        "has_dilutions": dil is not None,
        "export": {"tntc_label": cfg.export.tntc_label, "dense_label": cfg.export.dense_label},
        "scans": scans,
    }


def write_review_page(out_root: PathLike) -> Path:
    out_root = Path(out_root)
    payload = json.dumps(build_payload(out_root), separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace(PAYLOAD_MARK, payload)
    return atomic_write_text(out_root / "review.html", html)


# --------------------------------------------------------------------- applying reviews

def _parse_review(data: dict, transform, by: str, auto) -> Review:
    x0, y0, s = transform
    status = data.get("status") or None
    if status is not None:
        status = Status(status)
    count = data.get("count")
    count = None if count in (None, "") else int(count)
    if count is not None and count < 0:
        raise ValueError("count must be >= 0")
    pts = data.get("points")
    if pts is not None:
        pts = [[float(p[0]) / s + x0, float(p[1]) / s + y0] for p in pts]
    return Review(
        status=status,
        count=count,
        points=pts,
        accepted=bool(data.get("accepted", False)),
        note=str(data.get("note") or "")[:2000],
        by=str(data.get("by") or by or "")[:120],
        at=time.time(),
        auto_raw_count=auto.raw_count if auto else None,
        auto_engine_version=auto.engine_version if auto else "",
    )


def apply_review(out_root: PathLike, scan: str, plate: str, well: str, review: Optional[dict],
                 by: str = "", refresh: bool = True) -> None:
    """Set (or clear, with ``review=None``) one spot's review and refresh exports."""
    out_root = Path(out_root)
    with _LOCK:
        sdir = out_root / scan
        if Path(scan).name != scan or not (sdir / SESSION_NAME).is_file():
            raise KeyError(f"Unknown scan {scan!r}")
        session = load_session(sdir / SESSION_NAME)
        p = session.plate(plate)
        well = str(well).strip().upper()
        if well not in p.spots:
            raise KeyError(f"Unknown well {well!r} on plate {plate!r}")
        rec = p.spots[well]
        if review is None:
            rec.review = None
        else:
            views = {}
            if (sdir / "plates.json").is_file():
                views = json.loads((sdir / "plates.json").read_text(encoding="utf-8"))
            rec.review = _parse_review(review, views.get(plate, (0.0, 0.0, 1.0)), by, rec.auto)
        save_session(session, sdir / SESSION_NAME)
        if refresh:
            refresh_exports(out_root, only=scan)


def refresh_exports(out_root: PathLike, only: Optional[str] = None) -> None:
    from bacounter.export import export_scan, spot_rows, write_counts_csv

    out_root = Path(out_root)
    cfg, dil = _run_context(out_root)
    all_rows = []
    for name, sdir in scan_dirs(out_root):
        session = load_session(sdir / SESSION_NAME)
        if only is None or name == only:
            export_scan(session, sdir, name, cfg, dilutions=dil)
        all_rows.extend(spot_rows(session, name, cfg, dil))
    write_counts_csv(all_rows, out_root / "counts.csv")
    write_review_page(out_root)


def import_reviews(out_root: PathLike, reviews_path: PathLike, by: str = "") -> int:
    data = json.loads(Path(reviews_path).read_text(encoding="utf-8"))
    items = data.get("reviews", []) if isinstance(data, dict) else data
    n = 0
    for it in items:
        apply_review(out_root, it["scan"], str(it["plate"]), it["well"], it.get("review"),
                     by=it.get("by") or (data.get("by") if isinstance(data, dict) else "") or by, refresh=False)
        n += 1
    refresh_exports(out_root)
    return n


# --------------------------------------------------------------------- server

class _Handler(BaseHTTPRequestHandler):
    out_root: Path = Path(".")

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"))

    def do_GET(self):  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/review.html"):
            write_review_page(self.out_root)
            return self._send(200, (self.out_root / "review.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/payload":
            return self._json(200, build_payload(self.out_root))
        rel = path.lstrip("/")
        target = (self.out_root / rel).resolve()
        try:
            target.relative_to(self.out_root.resolve())
        except ValueError:
            return self._send(403, b"forbidden", "text/plain")
        if not rel or ".." in Path(rel).parts or not target.is_file() or target.name == SESSION_NAME:
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return self._send(200, target.read_bytes(), ctype)

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/review":
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json(413, {"error": "body too large"})
            body = json.loads(self.rfile.read(n) or b"{}")
            apply_review(self.out_root, str(body["scan"]), str(body["plate"]), str(body["well"]),
                         body.get("review"), by=str(body.get("by") or ""))
        except (KeyError, ValueError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})
        return self._json(200, {"ok": True})


def make_server(out_root: PathLike, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    out_root = Path(out_root).resolve()
    if not scan_dirs(out_root):
        raise FileNotFoundError(f"No BaCounter results in {out_root} (run 'bacounter run' first)")
    handler = type("BaCounterReview", (_Handler,), {"out_root": out_root})
    return ThreadingHTTPServer((host, port), handler)


def serve(out_root: PathLike, host: str = "127.0.0.1", port: int = 0, open_browser: bool = True) -> None:
    httpd = make_server(out_root, host, port)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"BaCounter review: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


# --------------------------------------------------------------------- Lab Hub glue

HUB_COLUMNS = ["scanner", "plate", "label", "dilution_plate", "a1_corner", "exclude"]


def find_dilutions_csv(raw_dir: PathLike) -> Optional[Path]:
    raw = Path(raw_dir)
    for cand in (raw / "dilution_plates.csv", raw.parent / "dilution_plates.csv"):
        if cand.is_file():
            return cand
    return None


def hub_scan(raw_dir: PathLike, **_kwargs) -> dict:
    """Hub scan step: list scans and their plates (fast detection on a thumbnail)."""
    from bacounter.config import CountConfig
    from bacounter.io import list_images, load_image
    from bacounter.pipeline import scan_names
    from bacounter.plate_detect import detect_plates

    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Scan folder not found: {root}")
    images = list_images([root])
    if not images:
        raise FileNotFoundError(f"No scan images (.tif/.png/.jpg) in {root}")
    rows, scans = [], []
    for path, name in zip(images, scan_names(images)):
        n_plates, dpi = 1, None
        try:
            im = load_image(path)
            dpi = im.dpi
            plates, _ = detect_plates(im.array, im.dpi / 25.4 if im.dpi else None, CountConfig())
            n_plates = max(1, len(plates))
        except Exception:
            pass
        scans.append({"name": name, "file": path.name, "dpi": dpi, "n_plates": n_plates})
        for i in range(1, n_plates + 1):
            rows.append({"scanner": name, "plate": str(i), "label": "", "dilution_plate": "",
                         "a1_corner": "", "exclude": False})
    dil = find_dilutions_csv(root)
    return {
        "experiment_type": "spotplate",
        "raw_root": str(root),
        "n_scans": len(scans),
        "n_scanners": len(scans),
        "n_plates": len(rows),
        "total_scans": len(scans),
        "scans": scans,
        "scanners": [{"name": s["name"], "n_scans": 1} for s in scans],
        "plate_rows": rows,
        "map_columns": HUB_COLUMNS,
        "dilutions_csv": str(dil) if dil else "",
        "summary_text": (f"{len(scans)} scan(s), {len(rows)} plate(s) detected"
                         + (f"; using {dil.name} for CFU/mL" if dil else "")),
    }


def _truthy(value) -> bool:
    return value is True or str(value).strip().lower() in ("1", "true", "yes", "y", "x")


def hub_job_config(payload: dict, *, raw_path: PathLike, run_out: PathLike, scan: Optional[dict] = None) -> dict:
    """Turn a Hub wizard submission into a job config (writes ``plates.csv``)."""
    run_out = Path(run_out)
    run_out.mkdir(parents=True, exist_ok=True)
    rows = payload.get("plate_rows") or []
    plates_csv = None
    useful = [r for r in rows if isinstance(r, dict)
              and (any(str(r.get(k) or "").strip() for k in ("label", "dilution_plate", "a1_corner"))
                   or _truthy(r.get("exclude")))]
    if useful:
        plates_csv = run_out / "plates.csv"
        with plates_csv.open("w", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["scan", "plate", "label", "dilution_plate", "a1_corner", "exclude"])
            for r in rows:
                if not isinstance(r, dict):
                    continue
                w.writerow([r.get("scanner", ""), r.get("plate", ""), r.get("label", ""),
                            r.get("dilution_plate", ""), r.get("a1_corner", ""),
                            "true" if _truthy(r.get("exclude")) else ""])
    dil = payload.get("dilutions_csv") or (scan or {}).get("dilutions_csv") or find_dilutions_csv(raw_path)
    return {
        "experiment_type": "spotplate",
        "raw_dir": str(Path(raw_path)),
        "out_dir": str(run_out),
        "presets": list(payload.get("presets") or ["bacounter_count"]),
        "plates_csv": str(plates_csv) if plates_csv else None,
        "dilutions_csv": str(dil) if dil else None,
    }


def hub_presets() -> list:
    return [{
        "name": "bacounter_count",
        "label": "Count spots + review page",
        "description": ("Detects plates, fits the 8x12 grid, counts colonies inside each droplet, flags spots to "
                        "review, exports counts.csv / counts.xlsx (CFU/mL with dilution_plates.csv) and a review page."),
    }]


def hub_run(cfg: dict, *, exp_name: str = "Spot plates", progress_cb: Optional[Callable[[str], None]] = None,
            cancel_event=None, register_proc=None, **_kwargs) -> dict:
    """Run a Hub job in-process and return the Hub summary (artifacts relative to out_dir)."""
    from bacounter.pipeline import run

    out_dir = Path(cfg["out_dir"])
    log_lines = []

    def log(msg: str) -> None:
        log_lines.append(msg)
        if progress_cb is not None:
            progress_cb(msg)

    try:
        summary = run(cfg["raw_dir"], out_dir, plates_csv=cfg.get("plates_csv"),
                      dilutions_csv=cfg.get("dilutions_csv"), log=log, cancel_event=cancel_event)
    finally:
        atomic_write_text(out_dir / "job.log", "\n".join(log_lines) + "\n")
    n_col = n_flag = n_plates = 0
    with (out_dir / "counts.csv").open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["status"] == "ok" and r["count"]:
                n_col += int(float(r["count"]))
            if r["flags"] and r["reviewed"] != "True":
                n_flag += 1
    n_plates = sum(len(s.session.plates) for s in summary.scans if s.session)
    failed = [s for s in summary.scans if s.status == "failed"]
    if failed and len(failed) == len(summary.scans):
        raise RuntimeError("; ".join(f"{s.name}: {s.error}" for s in failed))
    artifacts = {"viewer": "review.html", "counts_csv": "counts.csv", "manifest": "manifest.json",
                 "job_log": "job.log"}
    for s in summary.scans:
        if s.session is None:
            continue
        for p in s.session.plates:
            from bacounter.export import safe_name

            artifacts[f"overlay_{s.name}_{p.label}"] = f"{s.name}/overlay_{safe_name(p.label)}.png"
    return {"n_scanners": len(summary.scans), "n_plates": n_plates, "n_colonies": n_col,
            "n_flagged": n_flag, "artifacts": artifacts}
