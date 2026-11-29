"""Multi-experiment Lab Microscopy Hub registry, folder browser, and background job queue."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import string
import threading
from typing import Any

from ..onboarding import (
    PRESETS,
    discover_raw_experiment,
    list_presets,
    run_onboarding,
)
from ..review_report import compute_review_report, _collect_from_cache, render_markdown_report
from ..storage import utc
from ._format import natural_key
from .review_store import StandaloneReviewStore


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    return slug[:48] or "experiment"


def _list_windows_drives() -> list[dict[str, Any]]:
    drives = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            root = Path(f"{letter}:\\")
            try:
                if root.exists() and root.is_dir():
                    drives.append({"name": f"{letter}:\\", "path": str(root), "is_drive": True})
            except OSError:
                continue
    else:
        drives.append({"name": "/", "path": "/", "is_drive": True})
    return drives


def browse_directories(path_str: str | None = None) -> dict[str, Any]:
    """Read-only folder browser for selecting a raw acquisition or masks directory."""
    raw = (path_str or "").strip()
    if not raw:
        return {
            "path": "",
            "parent": None,
            "dirs": _list_windows_drives(),
            "tiff_count": 0,
            "pos_dirs": 0,
        }
    target = Path(raw).resolve()
    if not target.exists() or not target.is_dir():
        raise FileNotFoundError(f"Folder not found: {target}")

    dirs = []
    tiff_count = 0
    pos_dirs = 0
    try:
        entries = list(target.iterdir())
    except PermissionError as exc:
        raise PermissionError(f"Cannot read folder: {target}") from exc

    for child in entries:
        try:
            if child.is_dir():
                name = child.name
                if name.startswith(".") or name in {"$RECYCLE.BIN", "System Volume Information"}:
                    continue
                if re.fullmatch(r"Pos\d+", name, flags=re.IGNORECASE):
                    pos_dirs += 1
                dirs.append({"name": name, "path": str(child), "is_drive": False})
            elif child.suffix.lower() in {".tif", ".tiff"}:
                tiff_count += 1
        except OSError:
            continue

    dirs.sort(key=lambda d: (natural_key(d["name"]), d["name"].lower()))
    parent = str(target.parent) if target.parent != target else ""
    return {
        "path": str(target),
        "parent": parent,
        "dirs": dirs[:250],
        "tiff_count": tiff_count,
        "pos_dirs": pos_dirs,
    }


def _count_cache_stats(cache_dirs: list[str], positions_file: str | None, reviews_db: str | None) -> tuple[int, int, int]:
    """Quickly compute (n_positions, n_founders, n_reviewed) without loading pixel stacks."""
    roots = [Path(d) for d in cache_dirs if d]
    if not roots:
        return 0, 0, 0

    pos_entries = None
    pfile = Path(positions_file) if positions_file else (roots[0] / "positions.json")
    if pfile.is_file():
        try:
            pos_entries = json.loads(pfile.read_bytes())
        except Exception:
            pos_entries = None

    if isinstance(pos_entries, list):
        pos_ids = [str(p["pos"]) for p in pos_entries if isinstance(p, dict) and "pos" in p]
    else:
        pos_ids = sorted(
            {d.name for r in roots if r.is_dir() for d in r.iterdir() if d.is_dir() and (d / "tracking.json").is_file()},
            key=lambda p: (natural_key(p), p),
        )

    n_positions = 0
    n_founders = 0
    seen = set()
    for pos in pos_ids:
        if pos in seen:
            continue
        for r in roots:
            tp = r / pos / "tracking.json"
            if tp.is_file():
                seen.add(pos)
                n_positions += 1
                try:
                    data = json.loads(tp.read_bytes())
                    n_founders += len(data.get("records") or ())
                except Exception:
                    pass
                break

    n_reviewed = 0
    if reviews_db and Path(reviews_db).is_file():
        try:
            store = StandaloneReviewStore(reviews_db)
            _, ops = store.snapshot()
            n_reviewed = len(ops)
        except Exception:
            n_reviewed = 0
    return n_positions, n_founders, n_reviewed


class HubManager:
    """SQLite-backed multi-experiment registry and single-worker onboarding queue."""

    def __init__(self, hub_dir: str | Path, *, on_experiment_ready=None):
        self.root = Path(hub_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.experiments_dir = self.root / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "hub.sqlite"
        self._on_experiment_ready = on_experiment_ready
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._init_db()
        self._worker = threading.Thread(
            target=self._worker_loop, name="lab-hub-worker", daemon=True
        )
        self._worker.start()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _init_db(self):
        with self.connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    raw_dir TEXT NOT NULL DEFAULT '',
                    out_dir TEXT NOT NULL DEFAULT '',
                    cache_dirs TEXT NOT NULL DEFAULT '[]',
                    positions_file TEXT,
                    metrics_csv TEXT,
                    reviews_db TEXT,
                    presets TEXT NOT NULL DEFAULT '[]',
                    job_config TEXT NOT NULL DEFAULT '{}',
                    n_positions INTEGER NOT NULL DEFAULT 0,
                    n_founders INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Any job left mid-flight from a prior crash/restart is marked failed cleanly.
            db.execute(
                "UPDATE experiments SET status='failed', error='Server restarted while job was running', updated_at=? WHERE status IN ('running', 'queued')",
                (utc(),),
            )

    def close(self):
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def _row_to_dict(self, row: sqlite3.Row, *, include_live_reviews: bool = True) -> dict[str, Any]:
        cache_dirs = json.loads(row["cache_dirs"] or "[]")
        presets = json.loads(row["presets"] or "[]")
        reviews_db = row["reviews_db"]
        n_pos = int(row["n_positions"] or 0)
        n_founders = int(row["n_founders"] or 0)
        n_reviewed = 0
        if include_live_reviews and row["status"] == "ready":
            if reviews_db and Path(reviews_db).is_file():
                try:
                    _, ops = StandaloneReviewStore(reviews_db).snapshot()
                    n_reviewed = len(ops)
                except Exception:
                    n_reviewed = 0
            if n_pos == 0 and cache_dirs:
                n_pos, n_founders, n_reviewed = _count_cache_stats(
                    cache_dirs, row["positions_file"], reviews_db
                )
        return {
            "id": row["id"],
            "name": row["name"],
            "owner": row["owner"],
            "status": row["status"],
            "progress": row["progress"],
            "error": row["error"],
            "raw_dir": row["raw_dir"],
            "out_dir": row["out_dir"],
            "cache_dirs": cache_dirs,
            "positions_file": row["positions_file"],
            "metrics_csv": row["metrics_csv"],
            "reviews_db": reviews_db,
            "presets": presets,
            "n_positions": n_pos,
            "n_founders": n_founders,
            "n_reviewed": n_reviewed,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "viewer_url": f"/exp/{row['id']}/position" if row["status"] == "ready" else None,
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC, id ASC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM experiments WHERE id=?", (str(exp_id),)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def register_existing(
        self,
        exp_id: str,
        *,
        name: str,
        owner: str = "Lab",
        cache_dirs: list[str | Path],
        positions_file: str | Path | None = None,
        metrics_csv: str | Path | None = None,
        reviews_db: str | Path | None = None,
        presets: list[str] | tuple[str, ...] = ("founder_v2",),
        raw_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Idempotently register an existing pre-built cache into the Hub."""
        slug = _slugify(exp_id)
        dirs_str = [str(Path(d).resolve()) for d in cache_dirs]
        pfile = str(Path(positions_file).resolve()) if positions_file else None
        mcsv = str(Path(metrics_csv).resolve()) if metrics_csv else None
        rdb = str(Path(reviews_db).resolve()) if reviews_db else None
        n_pos, n_founders, _ = _count_cache_stats(dirs_str, pfile, rdb)
        now = utc()
        with self.connect() as db:
            existing = db.execute("SELECT created_at FROM experiments WHERE id=?", (slug,)).fetchone()
            created = existing["created_at"] if existing else now
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    owner=excluded.owner,
                    status='ready',
                    progress='Ready',
                    error='',
                    cache_dirs=excluded.cache_dirs,
                    positions_file=excluded.positions_file,
                    metrics_csv=excluded.metrics_csv,
                    reviews_db=excluded.reviews_db,
                    presets=excluded.presets,
                    n_positions=excluded.n_positions,
                    n_founders=excluded.n_founders,
                    updated_at=excluded.updated_at
                """,
                (
                    slug,
                    name,
                    owner or "Lab",
                    "ready",
                    "Ready",
                    "",
                    str(raw_dir or ""),
                    "",
                    json.dumps(dirs_str),
                    pfile,
                    mcsv,
                    rdb,
                    json.dumps(list(presets)),
                    "{}",
                    n_pos,
                    n_founders,
                    created,
                    now,
                ),
            )
        return self.get_experiment(slug)

    def delete_experiment(self, exp_id: str) -> bool:
        """Unregister an experiment from the Hub (never deletes raw images)."""
        with self.connect() as db:
            cur = db.execute("DELETE FROM experiments WHERE id=?", (str(exp_id),))
            return cur.rowcount > 0

    def scan_raw(
        self,
        raw_dir: str,
        *,
        file_pattern: str | None = None,
        structure_channel: str | None = None,
        frame_interval_s: float | None = None,
    ) -> dict[str, Any]:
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
            "raw_root": disc["raw_root"],
            "structure_channel": disc["structure_channel"],
            "channels": disc["channels"],
            "n_positions": len(disc["fields"]),
            "positions": pos_summary,
            "used_micromanager_metadata": disc["used_micromanager_metadata"],
        }

    def create_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate a Hub submission, save its position map, and enqueue the background job."""
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("Give the experiment a short name")
        owner = str(payload.get("owner") or "").strip()[:64] or "Lab"
        raw_dir = str(payload.get("raw_dir") or "").strip()
        if not raw_dir:
            raise ValueError("Select a raw image folder")
        raw_path = Path(raw_dir).resolve()
        if not raw_path.is_dir():
            raise ValueError(f"Raw folder does not exist: {raw_path}")

        presets = payload.get("presets") or ["raw_viewer"]
        if not isinstance(presets, list) or not presets:
            raise ValueError("Select at least one analysis preset")
        for p in presets:
            if p not in PRESETS:
                raise ValueError(f"Unknown preset: {p!r}")

        # Generate a unique slug
        base_slug = _slugify(name)
        slug = base_slug
        with self.connect() as db:
            idx = 2
            while db.execute("SELECT 1 FROM experiments WHERE id=?", (slug,)).fetchone():
                slug = f"{base_slug}-{idx}"
                idx += 1

        out_dir = self.experiments_dir / slug
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save free-form position map CSV if provided as structured rows or raw CSV text
        pos_map_path = None
        rows = payload.get("position_rows")
        csv_text = payload.get("position_csv")
        if isinstance(rows, list) and rows:
            pos_map_path = out_dir / "position_map.csv"
            fieldnames = list(dict.fromkeys(k for r in rows if isinstance(r, dict) for k in r.keys()))
            with pos_map_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    if isinstance(r, dict):
                        writer.writerow(r)
        elif isinstance(csv_text, str) and csv_text.strip():
            pos_map_path = out_dir / "position_map.csv"
            pos_map_path.write_text(csv_text.strip() + "\n", encoding="utf-8")

        frame_interval_s = payload.get("frame_interval_s")
        if frame_interval_s in ("", None):
            frame_interval_s = None
        else:
            frame_interval_s = float(frame_interval_s)
            if frame_interval_s <= 0:
                raise ValueError("Frame interval must be positive")

        job_cfg = {
            "raw_dir": str(raw_path),
            "out_dir": str(out_dir / "output"),
            "position_map": str(pos_map_path) if pos_map_path else None,
            "presets": list(dict.fromkeys(presets)),
            "file_pattern": (payload.get("file_pattern") or "").strip() or None,
            "structure_channel": (payload.get("structure_channel") or "").strip() or None,
            "frame_interval_s": frame_interval_s,
            "masks_dir": (payload.get("masks_dir") or "").strip() or None,
            "use_omnipose": bool(payload.get("use_omnipose", True)),
            "allow_threshold_fallback": bool(payload.get("allow_threshold_fallback", True)),
        }

        # Validate early before enqueueing so Bob gets immediate feedback on typos!
        self.scan_raw(
            job_cfg["raw_dir"],
            file_pattern=job_cfg["file_pattern"],
            structure_channel=job_cfg["structure_channel"],
            frame_interval_s=job_cfg["frame_interval_s"],
        )

        now = utc()
        with self.connect() as db:
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    slug,
                    name,
                    owner,
                    "queued",
                    "Queued — waiting for worker",
                    "",
                    str(raw_path),
                    job_cfg["out_dir"],
                    "[]",
                    None,
                    None,
                    str(Path(job_cfg["out_dir"]) / "reviews.sqlite"),
                    json.dumps(job_cfg["presets"]),
                    json.dumps(job_cfg),
                    0,
                    0,
                    now,
                    now,
                ),
            )
        self._queue.put(slug)
        return self.get_experiment(slug)

    def _update_status(self, exp_id: str, status: str, progress: str = "", error: str = "", **extra):
        cols = ["status=?", "progress=?", "error=?", "updated_at=?"]
        vals: list[Any] = [status, progress, error, utc()]
        for k, v in extra.items():
            cols.append(f"{k}=?")
            vals.append(v)
        vals.append(exp_id)
        with self.connect() as db:
            db.execute(f"UPDATE experiments SET {', '.join(cols)} WHERE id=?", vals)

    def _worker_loop(self):
        while not self._closed:
            exp_id = self._queue.get()
            if exp_id is None:
                return
            try:
                self._run_job(exp_id)
            except Exception as exc:
                self._update_status(exp_id, "failed", progress="Failed", error=str(exc))
            finally:
                self._queue.task_done()

    def _run_job(self, exp_id: str):
        with self.connect() as db:
            row = db.execute("SELECT job_config, presets FROM experiments WHERE id=?", (exp_id,)).fetchone()
        if row is None:
            return
        cfg = json.loads(row["job_config"] or "{}")
        presets = cfg.get("presets") or ["raw_viewer"]
        self._update_status(exp_id, "running", progress=f"Running {', '.join(presets)}…")

        manifest = run_onboarding(
            cfg["raw_dir"],
            cfg["out_dir"],
            position_map=cfg.get("position_map"),
            presets=presets,
            file_pattern=cfg.get("file_pattern"),
            structure_channel=cfg.get("structure_channel"),
            frame_interval_s=cfg.get("frame_interval_s"),
            masks_dir=cfg.get("masks_dir"),
            use_omnipose=cfg.get("use_omnipose", True),
            allow_threshold_fallback=cfg.get("allow_threshold_fallback", True),
        )
        cache_dir = manifest["primary_cache_dir"]
        reviews_db = manifest["reviews_db"]
        metrics_csv = None
        for res in manifest.get("results", {}).values():
            if isinstance(res, dict) and res.get("metrics_csv"):
                metrics_csv = res["metrics_csv"]
        n_pos, n_founders, _ = _count_cache_stats([cache_dir], None, reviews_db)
        self._update_status(
            exp_id,
            "ready",
            progress=f"Ready ({n_pos} pos, {n_founders} founders)",
            cache_dirs=json.dumps([cache_dir]),
            metrics_csv=metrics_csv,
            reviews_db=reviews_db,
            n_positions=n_pos,
            n_founders=n_founders,
        )
        if self._on_experiment_ready is not None:
            try:
                self._on_experiment_ready(exp_id)
            except Exception:
                pass

    def review_report(self, exp_id: str) -> dict[str, Any]:
        exp = self.get_experiment(exp_id)
        if exp is None:
            raise KeyError(f"Unknown experiment: {exp_id}")
        if exp["status"] != "ready" or not exp["cache_dirs"]:
            raise ValueError("Experiment is not ready yet")
        if not exp["reviews_db"]:
            raise ValueError("This experiment does not have a SQLite review database")
        collected = _collect_from_cache(
            exp["cache_dirs"],
            exp["reviews_db"],
            positions_file=exp["positions_file"],
        )
        report = compute_review_report(collected)
        md = render_markdown_report(report)
        buf = io.StringIO()
        fieldnames = [
            "pos", "condition", "founder_id", "raw_outcome", "human_outcome",
            "decision_changed", "raw_division_frame", "human_division_frame",
            "frame_delta_raw_minus_human", "min_delta_raw_minus_human",
            "doublet_override", "pi_override", "primary_tag", "failure_tags",
            "note", "actor",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["disagreements"]:
            writer.writerow(row)
        return {"report": report, "markdown": md, "csv": buf.getvalue()}

    def presets(self) -> list[dict[str, Any]]:
        return list_presets()
