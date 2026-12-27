"""Pluggable Experiment Type registry for the NQB Lab Experiment Hub.

Built-in experiment types
-------------------------
- ``microscopy``: Time-lapse 2D TIFF microscopy (Micro-Manager / Position Viewer /
  Omnipose / Founder v2 / Colony Fluorescence).
- ``scanlag``: Flatbed-scanner agar-plate time-lapse (ScanLag Analyser: U-Net /
  classical plate segmentation, density check, QC report, appearance-time &
  growth-rate histograms, and interactive colony viewer).
- ``spotplate``: 96-spot agar plate scans counted by BaCounter (``bacounter/``),
  with a browser review page and optional CFU/mL from ``dilution_plates.csv``.

Future assay types (e.g. plate reader, flow cytometry, time-kill curves) can be
registered via :func:`register_experiment_type`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import html as _html
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from ..gpu_lock import gpu_lock, gpu_lock_disabled
from ..lab_paths import shared_env_python
from ..onboarding import list_presets as list_microscopy_presets
from ._gitinfo import git_head_info

VALID_SCANLAG_DETECTORS = ("unet", "classical", "cellpose")
VALID_SCANLAG_GROWTH = ("both", "radial", "doubling")
VALID_SCANLAG_MERGED = ("exclude", "split")


@dataclass(frozen=True)
class ExperimentType:
    """Metadata and hooks describing an experiment type supported by the Hub."""

    id: str
    label: str
    short_label: str
    icon: str
    description: str
    input_label: str
    input_placeholder: str
    map_kind: str  # "positions" | "plates" | "none"
    viewer_kind: str  # "position_viewer" | "static_artifacts"
    default_presets: tuple[str, ...] = ()
    presets_fn: Callable[[], list[dict[str, Any]]] | None = None
    scan_fn: Callable[..., dict[str, Any]] | None = None
    run_fn: Callable[..., dict[str, Any]] | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)
    # Optional: build the job config for a Hub submission (types other than the
    # built-in microscopy/scanlag branches). Called as
    # ``job_config_fn(payload, raw_path=..., run_out=..., scan=...)``.
    job_config_fn: Callable[..., dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        presets = self.presets_fn() if self.presets_fn is not None else []
        return {
            "id": self.id,
            "label": self.label,
            "short_label": self.short_label,
            "icon": self.icon,
            "description": self.description,
            "input_label": self.input_label,
            "input_placeholder": self.input_placeholder,
            "map_kind": self.map_kind,
            "viewer_kind": self.viewer_kind,
            "default_presets": list(self.default_presets),
            "presets": presets,
            "extra_options": dict(self.extra_options),
        }


EXPERIMENT_TYPES: dict[str, ExperimentType] = {}


def register_experiment_type(spec: ExperimentType) -> ExperimentType:
    if spec.scan_fn is None or spec.run_fn is None:
        raise ValueError(f"ExperimentType {spec.id!r} must define both scan_fn and run_fn")
    EXPERIMENT_TYPES[spec.id] = spec
    return spec


def get_experiment_type(type_id: str | None) -> ExperimentType:
    key = str(type_id or "microscopy").strip().lower() or "microscopy"
    if key not in EXPERIMENT_TYPES:
        available = ", ".join(sorted(EXPERIMENT_TYPES))
        raise ValueError(f"Unknown experiment type {key!r} (available: {available})")
    return EXPERIMENT_TYPES[key]


def list_experiment_types() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in EXPERIMENT_TYPES.values()]


# ---------------- ScanLag helpers ----------------

def scanlag_code_dir() -> Path:
    """Return path to the bundled ``scanlag_analyser`` folder in this repo."""
    env_dir = os.environ.get("SCANLAG_CODE_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    return (Path(__file__).resolve().parents[2] / "scanlag_analyser").resolve()


def find_scanlag_python() -> str:
    """Return the Python executable to run ``scanlag_analyser`` scripts."""
    env_py = os.environ.get("SCANLAG_PYTHON")
    if env_py and Path(env_py).is_file():
        return str(Path(env_py).resolve())
    return shared_env_python("env-scanlag") or sys.executable


def _import_scanlag_scans():
    code_dir = str(scanlag_code_dir())
    if code_dir not in sys.path:
        sys.path.append(code_dir)
    from scanlag.pipeline.scans import find_scanners  # type: ignore[import-not-found]
    return find_scanners


def scan_scanlag_raw(raw_dir: str | Path, *, plates_per_scanner: int = 6, **_kwargs) -> dict[str, Any]:
    """Discover ScanLag scanners, scan intervals, time zero, and default plate rows."""
    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Scan folder not found: {root}")
    n_plates = max(1, min(int(plates_per_scanner or 6), 24))

    find_scanners = _import_scanlag_scans()
    scanners = find_scanners(root)

    scanner_list: list[dict[str, Any]] = []
    plate_rows: list[dict[str, Any]] = []
    total_scans = 0
    for sc in scanners:
        times_min = sc.times_min
        gaps = [b - a for a, b in zip(times_min, times_min[1:]) if b > a]
        interval_min = round(statistics.median(gaps), 1) if gaps else 0.0
        duration_h = round((times_min[-1] - times_min[0]) / 60.0, 2) if len(times_min) >= 2 else 0.0
        total_scans += len(sc.scans)
        scanner_list.append({
            "name": sc.name,
            "label": sc.label,
            "prefix": sc.prefix,
            "directory": str(sc.directory),
            "n_scans": len(sc.scans),
            "n_empty": len(sc.empty),
            "interval_min": interval_min,
            "duration_h": duration_h,
            "time_zero": sc.time_zero,
            "start_iso": sc.start.isoformat(timespec="minutes"),
        })
        for plate_idx in range(1, n_plates + 1):
            plate_rows.append({
                "scanner": sc.name,
                "plate": str(plate_idx),
                "condition": "",
                "strain": "",
                "replicate": "",
                "exclude": False,
            })

    return {
        "experiment_type": "scanlag",
        "raw_root": str(root),
        "n_scanners": len(scanner_list),
        "n_plates_per_scanner": n_plates,
        "n_plates": len(plate_rows),
        "total_scans": total_scans,
        "scanners": scanner_list,
        "plate_rows": plate_rows,
    }


def _compress_plate_numbers(nums: list[int]) -> str:
    ordered = sorted(set(int(n) for n in nums))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for n in ordered[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = n
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def _row_ci_get(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for name in names:
        if name in lower_map:
            return lower_map[name]
    return None


def _is_truthy_exclude(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val or "").strip().lower() in {"1", "true", "yes", "y", "x", "exclude"}


def write_scanlag_conditions_csv(
    plate_rows: list[dict[str, Any]],
    out_csv: Path,
    *,
    fallback_scanners: list[str] | None = None,
    plates_per_scanner: int = 6,
) -> tuple[Path | None, list[str]]:
    """Convert per-plate wizard rows into ScanLag's ``conditions.csv`` and ``--exclude`` specs.

    Returns ``(conditions_csv_path_or_None, exclude_specs)``.
    """
    excluded_by_scanner: dict[str, list[int]] = {}
    grouped: dict[tuple[str, str, tuple[tuple[str, str], ...]], list[int]] = {}
    extra_cols_order: list[str] = []
    reserved = {"scanner", "plate", "plates", "condition", "exclude"}

    for row in plate_rows:
        if not isinstance(row, dict):
            continue
        scanner = str(_row_ci_get(row, "scanner") or "").strip()
        plate_raw = str(_row_ci_get(row, "plate") or "").strip()
        if not scanner or not plate_raw:
            continue
        try:
            plate_num = int(plate_raw)
        except ValueError:
            continue
        if _is_truthy_exclude(_row_ci_get(row, "exclude")):
            excluded_by_scanner.setdefault(scanner, []).append(plate_num)
            continue
        cond = str(_row_ci_get(row, "condition") or "").strip()
        if not cond:
            continue
        extras = []
        for k, v in row.items():
            key_str = str(k).strip()
            if not key_str or key_str.lower() in reserved or key_str.startswith("_"):
                continue
            val = str(v or "").strip()
            if key_str not in extra_cols_order:
                extra_cols_order.append(key_str)
            extras.append((key_str, val))
        key = (cond, scanner, tuple(sorted(extras)))
        grouped.setdefault(key, []).append(plate_num)

    exclude_specs = [
        f"{scanner}:{_compress_plate_numbers(plates)}"
        for scanner, plates in sorted(excluded_by_scanner.items())
        if plates
    ]

    if not grouped and fallback_scanners:
        n_plates = max(1, min(int(plates_per_scanner or 6), 24))
        for sc in fallback_scanners:
            excl = set(excluded_by_scanner.get(sc, ()))
            active = [p for p in range(1, n_plates + 1) if p not in excl]
            if active:
                grouped[(sc, sc, ())] = active

    if not grouped:
        return None, exclude_specs

    # Drop extra columns that are completely empty across all grouped rows
    non_empty_extras = [
        col for col in extra_cols_order
        if any(dict(extra_items).get(col, "") for (_, _, extra_items) in grouped)
    ]
    fieldnames = ["condition", "scanner", "plates", *non_empty_extras]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (cond, scanner, extra_items), plates in grouped.items():
            extra_map = dict(extra_items)
            rec = {
                "condition": cond,
                "scanner": scanner,
                "plates": _compress_plate_numbers(plates),
                **{c: extra_map.get(c, "") for c in non_empty_extras},
            }
            writer.writerow(rec)
    return out_csv, exclude_specs


def _write_density_index_html(out_dir: Path, exp_name: str) -> Path | None:
    density_dir = out_dir / "density"
    csv_path = density_dir / "density.csv"
    if not density_dir.is_dir():
        return None
    pngs = sorted(density_dir.glob("*.png"))
    if not csv_path.is_file() and not pngs:
        return None

    rows_html = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            th = "".join(f"<th>{_html.escape(h)}</th>" for h in headers)
            body_rows = []
            for r in reader:
                verdict = str(r.get("verdict") or "").lower()
                cls = " class='tntc'" if verdict == "tntc" else (" class='dense'" if verdict == "dense" else "")
                tds = "".join(f"<td>{_html.escape(str(r.get(h, '')))}</td>" for h in headers)
                body_rows.append(f"<tr{cls}>{tds}</tr>")
            rows_html.append(f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>")

    from urllib.parse import quote as _url_quote
    imgs_html = "".join(
        f"<figure><figcaption>{_html.escape(p.stem)}</figcaption>"
        f'<img src="{_url_quote(p.name)}" alt="{_html.escape(p.stem, quote=True)}" /></figure>'
        for p in pngs
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ScanLag Density Check — {_html.escape(exp_name)}</title>
<style>
body {{ margin: 0; padding: 20px 24px 48px; background: #10151a; color: #e1e9ed; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
a {{ color: #89decb; text-decoration: none; }}
h1 {{ margin: 0 0 6px; font-size: 20px; }}
.sub {{ color: #9eb0bc; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; max-width: 900px; margin-bottom: 24px; background: #141a1e; border: 1px solid #344049; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid #253038; text-align: left; font-family: ui-monospace, Consolas, monospace; font-size: 12.5px; }}
th {{ background: #1b2228; color: #9eb0bc; }}
tr.tntc td {{ background: rgba(255, 107, 139, 0.14); color: #ffb3c4; }}
tr.dense td {{ background: rgba(240, 198, 138, 0.12); color: #f0c68a; }}
.imgs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
figure {{ margin: 0; background: #141a1e; border: 1px solid #344049; border-radius: 8px; padding: 12px; }}
figcaption {{ font-weight: 600; margin-bottom: 8px; color: #89decb; }}
figure img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
</style>
</head>
<body>
<h1>ScanLag Density Check — {_html.escape(exp_name)}</h1>
<div class="sub">Green = OK · Orange = Dense · Red = TNTC. Inspect handwritten plate labels below.</div>
{"".join(rows_html)}
<div class="imgs">{imgs_html}</div>
</body>
</html>
"""
    index_path = density_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    return index_path


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    step_label: str,
    log_path: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
) -> str:
    """Run a child command non-interactively, streaming output to ``log_path``."""
    tail: list[str] = []
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("a", encoding="utf-8", errors="replace") if log_path is not None else None
    proc: subprocess.Popen | None = None
    try:
        if log_handle is not None:
            log_handle.write(f"\n=== {step_label} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
            log_handle.write(f"$ {' '.join(cmd)}\n")
            log_handle.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if register_proc is not None:
            register_proc(proc)
        last_prog = 0.0
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("Job cancelled")
            if log_handle is not None:
                log_handle.write(line)
                log_handle.flush()
            stripped = line.strip()
            if stripped:
                tail.append(stripped)
                if len(tail) > 25:
                    tail.pop(0)
                now = time.monotonic()
                is_noisy = (
                    "FutureWarning:" in stripped
                    or "DeprecationWarning:" in stripped
                    or "warnings.warn(" in stripped
                )
                is_priority = stripped.startswith("[") or stripped.startswith("Omnipose ") or stripped.startswith("Acquiring GPU")
                if progress_cb is not None and not is_noisy and (is_priority or now - last_prog >= 1.5):
                    last_prog = now
                    progress_cb(f"{step_label} · {stripped[:120]}")
        rc = proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Job cancelled")
        if rc != 0:
            detail = "\n".join(tail[-15:]) or f"Exit code {rc}"
            raise RuntimeError(f"{step_label} failed:\n{detail}")
        return "\n".join(tail)
    finally:
        if register_proc is not None:
            register_proc(None)
        if log_handle is not None:
            log_handle.close()


def _collect_scanlag_summary(out_dir: Path, *, is_density_only: bool = False) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_scanners": 0,
        "n_plates": 0,
        "n_colonies": 0,
        "n_conditions": 0,
        "n_flagged": 0,
        "is_density_only": bool(is_density_only),
        "artifacts": {},
    }
    sum_csv = out_dir / "summary.csv"
    if sum_csv.is_file():
        scanners = set()
        plates = 0
        colonies = 0
        flagged = 0
        with sum_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                plates += 1
                if r.get("scanner"):
                    scanners.add(r["scanner"])
                for col_key in ("n_included", "n_colonies", "n_tracked"):
                    if r.get(col_key) not in (None, ""):
                        try:
                            colonies += int(float(r[col_key]))
                            break
                        except ValueError:
                            pass
                if r.get("n_flags_unreviewed") not in (None, ""):
                    try:
                        flagged += int(float(r["n_flags_unreviewed"]))
                    except ValueError:
                        pass
        summary["n_scanners"] = len(scanners)
        summary["n_plates"] = plates
        summary["n_colonies"] = colonies
        summary["n_flagged"] = flagged
    elif (out_dir / "density" / "density.csv").is_file():
        scanners = set()
        plates = 0
        est_total = 0
        with (out_dir / "density" / "density.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                plates += 1
                if r.get("scanner"):
                    scanners.add(r["scanner"])
                if r.get("est_colonies") not in (None, ""):
                    try:
                        est_total += int(round(float(r["est_colonies"])))
                    except ValueError:
                        pass
        summary["n_scanners"] = len(scanners)
        summary["n_plates"] = plates
        summary["n_colonies"] = est_total

    ana_sum = out_dir / "analysis" / "summary.csv"
    if ana_sum.is_file():
        with ana_sum.open("r", encoding="utf-8-sig", newline="") as handle:
            conds = [r for r in csv.DictReader(handle) if r.get("condition")]
            summary["n_conditions"] = len(conds)

    artifacts: dict[str, str] = {}
    for key, rel in (
        ("viewer", "analysis/viewer.html"),
        ("histograms", "analysis/histograms.html"),
        ("qc", "qc/index.html"),
        ("density", "density/index.html"),
        ("summary_csv", "analysis/summary.csv"),
        ("colonies_csv", "analysis/all_colonies.csv"),
        ("pipeline_summary_csv", "summary.csv"),
        ("job_log", "job.log"),
    ):
        if (out_dir / rel).is_file():
            artifacts[key] = rel
    summary["artifacts"] = artifacts
    return summary


def validate_scanlag_options(
    *,
    detector: str = "unet",
    plates_per_scanner: int = 6,
    growth: str = "both",
    merged_growth: str = "exclude",
) -> tuple[str, int, str, str]:
    det = str(detector or "unet").strip().lower()
    if det not in VALID_SCANLAG_DETECTORS:
        raise ValueError(f"Unsupported ScanLag detector {det!r} (choose from {', '.join(VALID_SCANLAG_DETECTORS)})")
    n_plates = max(1, min(int(plates_per_scanner or 6), 24))
    gr = str(growth or "both").strip().lower()
    if gr not in VALID_SCANLAG_GROWTH:
        raise ValueError(f"Unsupported ScanLag growth option {gr!r} (choose from {', '.join(VALID_SCANLAG_GROWTH)})")
    mg = str(merged_growth or "exclude").strip().lower()
    if mg not in VALID_SCANLAG_MERGED:
        raise ValueError(f"Unsupported ScanLag merged_growth option {mg!r} (choose from {', '.join(VALID_SCANLAG_MERGED)})")
    return det, n_plates, gr, mg


def run_scanlag_job(
    cfg: dict[str, Any],
    *,
    exp_name: str = "ScanLag Experiment",
    progress_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
) -> dict[str, Any]:
    """Execute a ScanLag analysis job via ``scanlag_analyser`` scripts."""
    code_dir = scanlag_code_dir()
    # Only an explicit fork overrides the ScanLag code; main always respects SCANLAG_CODE_DIR.
    if cfg.get("code_root") and str(cfg.get("code_source") or "main") != "main":
        root = Path(cfg["code_root"])
        if (root / "scanlag").is_dir():
            code_dir = root / "scanlag"
        elif (root / "scanlag_analyser").is_dir():
            code_dir = root / "scanlag_analyser"
    if not (code_dir / "scripts" / "scanlag_pipeline.py").is_file():
        raise FileNotFoundError(f"scanlag_analyser scripts not found at {code_dir}")
    provenance = execution_provenance(code_dir)

    py = find_scanlag_python()
    raw_dir = Path(cfg["raw_dir"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "job.log"

    presets = set(cfg.get("presets") or ["scanlag_full"])
    detector, n_plates, growth, merged_growth = validate_scanlag_options(
        detector=cfg.get("detector") or "unet",
        plates_per_scanner=cfg.get("plates_per_scanner") or 6,
        growth=cfg.get("growth") or "both",
        merged_growth=cfg.get("merged_growth") or "exclude",
    )
    exclude_specs: list[str] = list(cfg.get("exclude_specs") or ())
    conditions_csv = Path(cfg["conditions_csv"]) if cfg.get("conditions_csv") else None

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{code_dir}{os.pathsep}{existing_pp}" if existing_pp else str(code_dir)
    env["PYTHONUTF8"] = "1"
    data_viewer_dir = code_dir.parent / "skills" / "data-viewer"
    if data_viewer_dir.is_dir():
        env.setdefault("DATA_VIEWER_DIR", str(data_viewer_dir))

    def _prog(msg: str):
        if progress_cb is not None:
            progress_cb(msg)

    if presets == {"scanlag_density_only"}:
        _prog("Running ScanLag density & TNTC check…")
        cmd = [
            py,
            str(code_dir / "scripts" / "check_density.py"),
            str(raw_dir),
            "--out", str(out_dir),
            "--plates", str(n_plates),
        ]
        _run_subprocess(
            cmd,
            cwd=code_dir,
            env=env,
            step_label="ScanLag density check",
            log_path=log_path,
            progress_cb=_prog,
            cancel_event=cancel_event,
            register_proc=register_proc,
        )
        _write_density_index_html(out_dir, exp_name)
        return dict(_collect_scanlag_summary(out_dir, is_density_only=True), **provenance)

    # Full ScanLag pipeline: density + segment + track + QC + export -> histograms -> interactive viewer
    # Passing --max-colonies 500 with stdin=DEVNULL writes density/ tables + PNGs without blocking on prompts.
    _prog(f"Step 1/3: Density check, segmentation & tracking ({detector})…")
    pipe_cmd = [
        py,
        str(code_dir / "scripts" / "scanlag_pipeline.py"),
        str(raw_dir),
        "--out", str(out_dir),
        "--detector", detector,
        "--plates", str(n_plates),
        "--max-colonies", "500",
        "--no-review",
    ]
    for spec in exclude_specs:
        pipe_cmd.extend(["--exclude", spec])

    def _run_pipeline():
        _run_subprocess(
            pipe_cmd,
            cwd=code_dir,
            env=env,
            step_label="Step 1/3 (ScanLag pipeline)",
            log_path=log_path,
            progress_cb=_prog,
            cancel_event=cancel_event,
            register_proc=register_proc,
        )

    if detector != "classical" and not gpu_lock_disabled():
        with gpu_lock(job=f"ScanLag {exp_name}"):
            _run_pipeline()
    else:
        _run_pipeline()

    _write_density_index_html(out_dir, exp_name)

    if conditions_csv and conditions_csv.is_file():
        _prog("Step 2/3: Computing appearance-time & growth-rate histograms…")
        ana_cmd = [
            py,
            str(code_dir / "scripts" / "scanlag_analysis.py"),
            str(out_dir),
            "--layout", str(conditions_csv),
            "--growth", growth,
            "--merged-growth", merged_growth,
            "--no-open",
        ]
        _run_subprocess(
            ana_cmd,
            cwd=code_dir,
            env=env,
            step_label="Step 2/3 (ScanLag analysis)",
            log_path=log_path,
            progress_cb=_prog,
            cancel_event=cancel_event,
            register_proc=register_proc,
        )

        all_colonies = out_dir / "analysis" / "all_colonies.csv"
        if all_colonies.is_file() and all_colonies.stat().st_size > 0:
            _prog("Step 3/3: Building interactive ScanLag viewer…")
            viewer_cmd = [
                py,
                str(code_dir / "scripts" / "scanlag_viewer.py"),
                str(out_dir),
                "--out", str(out_dir / "analysis" / "viewer.html"),
                "--plotly", "cdn",
            ]
            _run_subprocess(
                viewer_cmd,
                cwd=code_dir,
                env=env,
                step_label="Step 3/3 (ScanLag viewer)",
                log_path=log_path,
                progress_cb=_prog,
                cancel_event=cancel_event,
                register_proc=register_proc,
            )

    return dict(_collect_scanlag_summary(out_dir, is_density_only=False), **provenance)


def _checkout_root(path: str | Path) -> Path | None:
    """Return the nearest folder at or above ``path`` that holds a ``.git`` entry."""
    current = Path(path).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def execution_provenance(code_path: str | Path) -> dict[str, str]:
    """Read the branch and commit of the checkout a job runs from (pure Python, no ``git``)."""
    root = _checkout_root(code_path)
    info = git_head_info(root) if root is not None else {"branch": "", "commit": ""}
    return {
        "executed_code_root": str(root if root is not None else Path(code_path).resolve()),
        "executed_branch": info["branch"],
        "executed_commit": info["commit"],
    }


def _record_provenance(manifest: dict[str, Any], provenance: dict[str, str], manifest_path: Path) -> dict[str, Any]:
    manifest = dict(manifest, **provenance)
    try:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except OSError:
        pass
    return manifest


def _scan_microscopy_raw(
    raw_dir: str | Path,
    *,
    file_pattern: str | None = None,
    structure_channel: str | None = None,
    frame_interval_s: float | None = None,
    **_kwargs,
) -> dict[str, Any]:
    from ..onboarding import discover_raw_experiment

    disc = discover_raw_experiment(
        raw_dir,
        file_pattern=file_pattern or None,
        structure_channel=structure_channel or None,
        frame_interval_s=frame_interval_s,
    )
    pos_summary = []
    for pos in disc["fields"]:
        fi = disc["field_data"][pos]
        pos_summary.append({
            "pos": pos,
            "n_frames": len(fi["frames"]),
            "channels": {ch: len(frs) for ch, frs in fi["channels"].items()},
        })
    return {
        "experiment_type": "microscopy",
        "raw_root": disc["raw_root"],
        "structure_channel": disc["structure_channel"],
        "channels": disc["channels"],
        "n_positions": len(disc["fields"]),
        "positions": pos_summary,
        "used_micromanager_metadata": disc["used_micromanager_metadata"],
    }


def find_gpu_python() -> str | None:
    """Return the GPU Python executable (CUDA PyTorch + Omnipose) when available."""
    env_py = os.environ.get("MICROSCOPY_GPU_PYTHON")
    if env_py and Path(env_py).is_file():
        return str(Path(env_py).resolve())
    return shared_env_python("env-gpu")


def _run_microscopy_job(
    cfg: dict[str, Any],
    *,
    exp_name: str = "Microscopy Experiment",
    progress_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
    **_kwargs,
) -> dict[str, Any]:
    from ..onboarding import run_onboarding, validate_model_options

    model, min_area = validate_model_options(cfg.get("pretrained_model"), cfg.get("min_cell_area_px"))

    presets = list(cfg.get("presets") or ["raw_viewer"])
    use_omnipose = bool(cfg.get("use_omnipose", True))
    allow_fallback = (
        bool(cfg["allow_threshold_fallback"])
        if "allow_threshold_fallback" in cfg
        else not use_omnipose
    )
    needs_gpu_env = "founder_v2" in presets and use_omnipose and not cfg.get("masks_dir")
    has_local_omni = importlib.util.find_spec("cellpose_omni") is not None
    gpu_py = find_gpu_python() if needs_gpu_env else None

    main_root = Path(__file__).resolve().parents[2]
    repo_root = Path(cfg.get("code_root") or main_root).resolve()
    # Record what actually runs; the checkout may have moved since the job was queued.
    provenance = execution_provenance(repo_root)
    use_gpu_worker = needs_gpu_env and gpu_py and (not has_local_omni or os.environ.get("MICROSCOPY_GPU_PYTHON"))
    if repo_root != main_root or use_gpu_worker:
        out_dir = Path(cfg["out_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            gpu_py or sys.executable,
            "-u",
            "-m",
            "microscopy.onboarding",
            "run",
            "--raw-dir",
            str(cfg["raw_dir"]),
            "--out-dir",
            str(out_dir),
            "--quiet-manifest",
        ]
        for preset in presets:
            cmd.extend(["--preset", str(preset)])
        if cfg.get("position_map"):
            cmd.extend(["--position-map", str(cfg["position_map"])])
        if cfg.get("file_pattern"):
            cmd.extend(["--file-pattern", str(cfg["file_pattern"])])
        if cfg.get("structure_channel"):
            cmd.extend(["--structure-channel", str(cfg["structure_channel"])])
        if cfg.get("frame_interval_s") is not None:
            cmd.extend(["--frame-interval-s", str(cfg["frame_interval_s"])])
        if model is not None:
            cmd.extend(["--pretrained-model", model])
        if min_area is not None:
            cmd.extend(["--min-cell-area-px", str(min_area)])
        if cfg.get("masks_dir"):
            cmd.extend(["--masks-dir", str(cfg["masks_dir"])])
        if not use_omnipose:
            cmd.append("--no-omnipose")
        if allow_fallback:
            cmd.append("--allow-threshold-fallback")

        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        worker_label = "Omnipose GPU" if needs_gpu_env and gpu_py else "Microscopy"
        if progress_cb is not None:
            progress_cb(f"Starting {worker_label} worker ({', '.join(presets)})…")
        _run_subprocess(
            cmd,
            cwd=repo_root,
            env=env,
            step_label=worker_label,
            log_path=out_dir / "job.log",
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            register_proc=register_proc,
        )
        manifest_path = out_dir / "onboarding_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"{worker_label} worker finished without writing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return _record_provenance(manifest, provenance, manifest_path)

    if progress_cb is not None:
        progress_cb(f"Running {', '.join(presets)}…")
    manifest = run_onboarding(
        cfg["raw_dir"],
        cfg["out_dir"],
        position_map=cfg.get("position_map"),
        presets=presets,
        file_pattern=cfg.get("file_pattern"),
        structure_channel=cfg.get("structure_channel"),
        frame_interval_s=cfg.get("frame_interval_s"),
        pretrained_model=model,
        min_cell_area_px=min_area,
        masks_dir=cfg.get("masks_dir"),
        use_omnipose=use_omnipose,
        allow_threshold_fallback=allow_fallback,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    return _record_provenance(manifest, provenance, Path(cfg["out_dir"]).resolve() / "onboarding_manifest.json")


def list_scanlag_presets() -> list[dict[str, Any]]:
    return [
        {
            "name": "scanlag_full",
            "label": "Full ScanLag Pipeline + Interactive Viewer",
            "description": (
                "Runs density check, aligns plates, segments & tracks colonies (U-Net GPU or classical), generates QC report, "
                "computes lag & growth histograms per condition, and builds the interactive 1 − CDF colony viewer."
            ),
        },
        {
            "name": "scanlag_density_only",
            "label": "Fast Density & TNTC Check only",
            "description": (
                "Estimates colony counts per plate in seconds from the final scan and generates plate overview "
                "pictures to inspect handwritten labels & spot TNTC plates before running full tracking."
            ),
        },
    ]


# ---------------- Register built-in experiment types ----------------

register_experiment_type(
    ExperimentType(
        id="microscopy",
        label="Time-lapse Microscopy",
        short_label="Microscopy",
        icon="🔬",
        description="Micro-Manager / 2D TIFF fields: Position Viewer, Omnipose founder tracking, colony fluorescence, and review workbench.",
        input_label="Raw microscopy images folder (on this PC or external drive)",
        input_placeholder=r"Click Browse… or paste path (e.g. D:\NQBLabHub\raw\MyExperiment)",
        map_kind="positions",
        viewer_kind="position_viewer",
        default_presets=("founder_v2",),
        presets_fn=list_microscopy_presets,
        scan_fn=_scan_microscopy_raw,
        run_fn=_run_microscopy_job,
    )
)

def _scan_scanlag_dispatch(*args, **kwargs) -> dict[str, Any]:
    return scan_scanlag_raw(*args, **kwargs)


def _run_scanlag_dispatch(*args, **kwargs) -> dict[str, Any]:
    return run_scanlag_job(*args, **kwargs)


register_experiment_type(
    ExperimentType(
        id="scanlag",
        label="ScanLag (Plate Scanner)",
        short_label="ScanLag",
        icon="🧫",
        description="Flatbed-scanner agar plate time-lapse: colony appearance times (lag), radial growth rates, doubling times, QC, and interactive 1 − CDF viewer.",
        input_label="ScanLag raw scans folder (contains <prefix>_<scanner>_<YYYYMMDD>_<HHMM>.tif)",
        input_placeholder=r"Click Browse… or paste path (e.g. F:\ScanLag\2026_05_01_Exp)",
        map_kind="plates",
        viewer_kind="static_artifacts",
        default_presets=("scanlag_full",),
        presets_fn=list_scanlag_presets,
        scan_fn=_scan_scanlag_dispatch,
        run_fn=_run_scanlag_dispatch,
        extra_options={
            "detectors": [
                {"id": "unet", "label": "U-Net v1 (NVIDIA GPU, recommended)"},
                {"id": "classical", "label": "Classical threshold (CPU, MATLAB-style)"},
            ],
            "default_plates_per_scanner": 6,
        },
    )
)


# ---------------- Spot plates (BaCounter) ----------------

def _bacounter_web_review():
    try:
        from bacounter import web_review
    except ImportError:  # repo root not on sys.path (e.g. started from another folder)
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.append(root)
        from bacounter import web_review
    return web_review


def _scan_spotplate_dispatch(*args, **kwargs) -> dict[str, Any]:
    return _bacounter_web_review().hub_scan(*args, **kwargs)


def _run_spotplate_dispatch(cfg: dict[str, Any], **kwargs) -> dict[str, Any]:
    provenance = execution_provenance(Path(__file__).resolve().parents[2] / "bacounter")
    return dict(_bacounter_web_review().hub_run(cfg, **kwargs), **provenance)


def _spotplate_job_config(*args, **kwargs) -> dict[str, Any]:
    return _bacounter_web_review().hub_job_config(*args, **kwargs)


def _spotplate_presets() -> list[dict[str, Any]]:
    return _bacounter_web_review().hub_presets()


register_experiment_type(
    ExperimentType(
        id="spotplate",
        label="Spot plates (BaCounter)",
        short_label="Spot plates",
        icon="🔢",
        description="96-spot agar plate scans: colony counts per droplet, TNTC/dense flags, QC review page, and CFU/mL from dilution_plates.csv.",
        input_label="Folder of spot-plate scans (.tif / .png / .jpg; dilution_plates.csv here or one level up)",
        input_placeholder=r"Click Browse… or paste path (e.g. D:\NQBLabHub\raw\SpotPlates)",
        map_kind="plates",
        viewer_kind="static_artifacts",
        default_presets=("bacounter_count",),
        presets_fn=_spotplate_presets,
        scan_fn=_scan_spotplate_dispatch,
        run_fn=_run_spotplate_dispatch,
        job_config_fn=_spotplate_job_config,
    )
)
