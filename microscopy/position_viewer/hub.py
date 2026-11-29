"""Multi-experiment NQB Lab Experiment Hub registry, file browser, user folders, and job queue."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import ctypes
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
from .experiment_types import (
    get_experiment_type,
    list_experiment_types,
    run_scanlag_job,
    scan_scanlag_raw,
    write_scanlag_conditions_csv,
)
from .review_store import StandaloneReviewStore

_SCANLAG_FILE_RE = re.compile(r"^(?:.*_)?[^_]+_\d{8}_\d{4}\.tiff?$", re.IGNORECASE)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    return slug[:48] or "experiment"


def _windows_drive_info(root_str: str) -> tuple[str, str]:
    """Return (volume_label, drive_kind) for a Windows drive root like 'C:\\'."""
    label = ""
    kind = "drive"
    if os.name != "nt":
        return label, kind
    try:
        kernel32 = ctypes.windll.kernel32
        dtype = int(kernel32.GetDriveTypeW(root_str))
        # 2=REMOVABLE, 3=FIXED, 4=REMOTE, 5=CDROM, 6=RAMDISK
        kind = {2: "removable", 3: "fixed", 4: "network", 5: "optical", 6: "ramdisk"}.get(dtype, "drive")
        vol_buf = ctypes.create_unicode_buffer(261)
        fs_buf = ctypes.create_unicode_buffer(261)
        ok = kernel32.GetVolumeInformationW(
            root_str, vol_buf, len(vol_buf), None, None, None, fs_buf, len(fs_buf)
        )
        if ok:
            label = vol_buf.value.strip()
    except Exception:
        pass
    return label, kind


def _list_windows_drives() -> list[dict[str, Any]]:
    drives = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            root = Path(f"{letter}:\\")
            root_str = f"{letter}:\\"
            try:
                if root.exists() and root.is_dir():
                    label, kind = _windows_drive_info(root_str)
                    display = f"{label} ({letter}:)" if label else (
                        f"Removable Drive ({letter}:)" if kind == "removable"
                        else f"Network Drive ({letter}:)" if kind == "network"
                        else f"Local Disk ({letter}:)"
                    )
                    drives.append({
                        "name": root_str,
                        "label": display,
                        "path": str(root),
                        "is_drive": True,
                        "kind": kind,
                    })
            except OSError:
                continue
    else:
        drives.append({"name": "/", "label": "Root (/)", "path": "/", "is_drive": True, "kind": "fixed"})
    return drives


def _quick_shortcuts() -> list[dict[str, str]]:
    """Return existing helpful starting folders for the file browser sidebar."""
    candidates: list[tuple[str, Path]] = []
    microscopy_root = Path("E:\\microscopy")
    if microscopy_root.is_dir():
        candidates.append(("Microscopy (E:\\microscopy)", microscopy_root))
    home = Path.home()
    for name in ("Desktop", "Downloads", "Documents"):
        p = home / name
        if p.is_dir():
            candidates.append((name, p))
    seen: set[str] = set()
    out = []
    for label, p in candidates:
        resolved = str(p.resolve())
        if resolved not in seen:
            seen.add(resolved)
            out.append({"label": label, "path": resolved})
    return out


def _build_breadcrumbs(target: Path) -> list[dict[str, str]]:
    crumbs = []
    chain = [target, *target.parents]
    chain.reverse()
    for p in chain:
        name = p.name or str(p)
        crumbs.append({"name": name, "path": str(p)})
    return crumbs


def browse_directories(path_str: str | None = None) -> dict[str, Any]:
    """Read-only file browser for selecting a raw acquisition or masks directory."""
    raw = (path_str or "").strip()
    drives = _list_windows_drives()
    shortcuts = _quick_shortcuts()
    if not raw:
        return {
            "path": "",
            "parent": None,
            "breadcrumbs": [],
            "drives": drives,
            "shortcuts": shortcuts,
            "dirs": drives,
            "files": [],
            "total_dirs": len(drives),
            "total_files": 0,
            "tiff_count": 0,
            "pos_dirs": 0,
            "scanlag_scans": 0,
            "has_metadata": False,
        }
    target = Path(raw).resolve()
    if not target.exists() or not target.is_dir():
        raise FileNotFoundError(f"Folder not found: {target}")

    dirs = []
    files = []
    tiff_count = 0
    pos_dirs = 0
    scanlag_scans = 0
    has_metadata = False
    try:
        entries = list(target.iterdir())
    except PermissionError as exc:
        raise PermissionError(f"Cannot read folder: {target}") from exc

    for child in entries:
        try:
            name = child.name
            if name in {"$RECYCLE.BIN", "System Volume Information", "Recovery"}:
                continue
            if child.is_dir():
                if name.startswith("."):
                    continue
                is_pos = bool(re.fullmatch(r"Pos\d+", name, flags=re.IGNORECASE))
                if is_pos:
                    pos_dirs += 1
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    mtime = 0.0
                dirs.append({
                    "name": name,
                    "path": str(child),
                    "is_drive": False,
                    "is_pos": is_pos,
                    "mtime": mtime,
                })
            elif child.is_file():
                ext = child.suffix.lower()
                if ext in {".tif", ".tiff"}:
                    tiff_count += 1
                    if _SCANLAG_FILE_RE.fullmatch(name):
                        scanlag_scans += 1
                if name.lower() == "metadata.txt":
                    has_metadata = True
                try:
                    st = child.stat()
                    size = int(st.st_size)
                    mtime = st.st_mtime
                except OSError:
                    size = 0
                    mtime = 0.0
                files.append({
                    "name": name,
                    "ext": ext,
                    "size": size,
                    "mtime": mtime,
                })
        except OSError:
            continue

    dirs.sort(key=lambda d: (natural_key(d["name"]), d["name"].lower()))
    files.sort(key=lambda f: (natural_key(f["name"]), f["name"].lower()))
    parent = str(target.parent) if target.parent != target else ""
    return {
        "path": str(target),
        "parent": parent,
        "breadcrumbs": _build_breadcrumbs(target),
        "drives": drives,
        "shortcuts": shortcuts,
        "dirs": dirs[:300],
        "files": files[:150],
        "total_dirs": len(dirs),
        "total_files": len(files),
        "tiff_count": tiff_count,
        "pos_dirs": pos_dirs,
        "scanlag_scans": scanlag_scans,
        "has_metadata": has_metadata,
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
    """SQLite-backed multi-experiment registry, user folders, and single-worker onboarding queue."""

    def __init__(
        self,
        hub_dir: str | Path,
        *,
        on_experiment_ready=None,
        default_users: tuple[str, ...] = ("Hagai",),
    ):
        self.root = Path(hub_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.experiments_dir = self.root / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.users_dir = self.root / "users"
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "hub.sqlite"
        self._on_experiment_ready = on_experiment_ready
        self._default_users = tuple(u.strip() for u in default_users if str(u).strip())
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
        now = utc()
        with self.connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    name TEXT PRIMARY KEY COLLATE NOCASE,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    experiment_type TEXT NOT NULL DEFAULT 'microscopy',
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
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    n_positions INTEGER NOT NULL DEFAULT 0,
                    n_founders INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Safe schema migration for existing hub.sqlite databases
            existing_cols = {
                r["name"] for r in db.execute("PRAGMA table_info(experiments)").fetchall()
            }
            if "experiment_type" not in existing_cols:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN experiment_type TEXT NOT NULL DEFAULT 'microscopy'"
                )
            if "summary_json" not in existing_cols:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN summary_json TEXT NOT NULL DEFAULT '{}'"
                )
            # Ensure default user folders (e.g. Hagai) and any existing experiment owners exist.
            for uname in self._default_users:
                db.execute(
                    "INSERT OR IGNORE INTO users (name, created_at) VALUES (?, ?)",
                    (uname, now),
                )
                (self.users_dir / _slugify(uname)).mkdir(parents=True, exist_ok=True)
            for row in db.execute("SELECT DISTINCT owner FROM experiments WHERE owner != ''").fetchall():
                owner = str(row["owner"]).strip()
                if owner:
                    db.execute(
                        "INSERT OR IGNORE INTO users (name, created_at) VALUES (?, ?)",
                        (owner, now),
                    )
                    (self.users_dir / _slugify(owner)).mkdir(parents=True, exist_ok=True)
            # Any job left mid-flight from a prior crash/restart is marked failed cleanly.
            db.execute(
                "UPDATE experiments SET status='failed', error='Server restarted while job was running', updated_at=? WHERE status IN ('running', 'queued')",
                (now,),
            )

    def close(self):
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def _ensure_user_in_db(self, db: sqlite3.Connection, name: str) -> str:
        clean = str(name or "").strip()[:64]
        if not clean:
            clean = self._default_users[0] if self._default_users else "Hagai"
        existing = db.execute("SELECT name FROM users WHERE name=?", (clean,)).fetchone()
        if existing is not None:
            return str(existing["name"])
        db.execute("INSERT OR IGNORE INTO users (name, created_at) VALUES (?, ?)", (clean, utc()))
        (self.users_dir / _slugify(clean)).mkdir(parents=True, exist_ok=True)
        return clean

    def list_users(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT u.name, u.created_at, COUNT(e.id) AS exp_count
                FROM users u
                LEFT JOIN experiments e ON LOWER(e.owner) = LOWER(u.name)
                GROUP BY u.name
                ORDER BY u.created_at ASC, LOWER(u.name) ASC
                """
            ).fetchall()
        return [
            {
                "name": row["name"],
                "slug": _slugify(row["name"]),
                "experiment_count": int(row["exp_count"] or 0),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def create_user(self, name: str) -> dict[str, Any]:
        clean = str(name or "").strip()[:64]
        if not clean:
            raise ValueError("Enter a folder name (e.g. Bob)")
        if any(ch in clean for ch in ("/", "\\", "\x00")):
            raise ValueError("Folder name cannot contain slashes")
        now = utc()
        with self.connect() as db:
            existing = db.execute("SELECT name FROM users WHERE name=?", (clean,)).fetchone()
            if existing is not None:
                raise ValueError(f"User folder '{existing['name']}' already exists")
            db.execute("INSERT INTO users (name, created_at) VALUES (?, ?)", (clean, now))
        (self.users_dir / _slugify(clean)).mkdir(parents=True, exist_ok=True)
        return {
            "name": clean,
            "slug": _slugify(clean),
            "experiment_count": 0,
            "created_at": now,
        }

    def delete_user(self, name: str) -> bool:
        clean = str(name or "").strip()
        if not clean:
            return False
        with self.connect() as db:
            row = db.execute("SELECT name FROM users WHERE name=?", (clean,)).fetchone()
            if row is None:
                return False
            actual = row["name"]
            count = db.execute(
                "SELECT COUNT(*) FROM experiments WHERE LOWER(owner)=LOWER(?)", (actual,)
            ).fetchone()[0]
            if int(count) > 0:
                raise ValueError(
                    f"Folder '{actual}' still contains {count} experiment(s). Move or remove them first."
                )
            cur = db.execute("DELETE FROM users WHERE name=?", (actual,))
            return cur.rowcount > 0

    def _row_to_dict(self, row: sqlite3.Row, *, include_live_reviews: bool = True) -> dict[str, Any]:
        exp_type = str(row["experiment_type"] or "microscopy")
        try:
            spec = get_experiment_type(exp_type)
            type_info = {
                "id": spec.id,
                "label": spec.label,
                "short_label": spec.short_label,
                "icon": spec.icon,
                "viewer_kind": spec.viewer_kind,
            }
        except ValueError:
            type_info = {
                "id": exp_type,
                "label": exp_type,
                "short_label": exp_type,
                "icon": "🧪",
                "viewer_kind": "static_artifacts",
            }
        cache_dirs = json.loads(row["cache_dirs"] or "[]")
        presets = json.loads(row["presets"] or "[]")
        summary = json.loads(row["summary_json"] or "{}")
        reviews_db = row["reviews_db"]
        n_pos = int(row["n_positions"] or 0)
        n_founders = int(row["n_founders"] or 0)
        n_reviewed = 0
        if include_live_reviews and row["status"] == "ready" and exp_type == "microscopy":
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

        viewer_url = None
        artifact_urls: dict[str, str] = {}
        if row["status"] == "ready":
            if type_info["viewer_kind"] == "position_viewer":
                viewer_url = f"/exp/{row['id']}/position"
            else:
                arts = summary.get("artifacts") if isinstance(summary, dict) else {}
                if isinstance(arts, dict):
                    for k, rel in arts.items():
                        artifact_urls[k] = f"/exp/{row['id']}/files/{rel}"
                # Choose primary viewer URL in priority order
                for pref in ("viewer", "histograms", "qc", "density"):
                    if pref in artifact_urls:
                        viewer_url = artifact_urls[pref]
                        break

        return {
            "id": row["id"],
            "name": row["name"],
            "owner": row["owner"],
            "experiment_type": exp_type,
            "type_info": type_info,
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
            "summary": summary,
            "n_positions": n_pos,
            "n_founders": n_founders,
            "n_reviewed": n_reviewed,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "viewer_url": viewer_url,
            "artifact_urls": artifact_urls,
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

    def update_experiment(
        self,
        exp_id: str,
        *,
        name: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        """Rename an experiment and/or move it into a different user folder."""
        updates: list[str] = []
        vals: list[Any] = []
        with self.connect() as db:
            existing = db.execute("SELECT * FROM experiments WHERE id=?", (str(exp_id),)).fetchone()
            if existing is None:
                raise KeyError(f"Unknown experiment: {exp_id}")
            if name is not None:
                clean_name = str(name).strip()[:120]
                if not clean_name:
                    raise ValueError("Experiment name cannot be empty")
                updates.append("name=?")
                vals.append(clean_name)
            if owner is not None:
                clean_owner = self._ensure_user_in_db(db, owner)
                updates.append("owner=?")
                vals.append(clean_owner)
            if not updates:
                raise ValueError("Provide a new name or user folder")
            updates.append("updated_at=?")
            vals.append(utc())
            vals.append(str(exp_id))
            db.execute(f"UPDATE experiments SET {', '.join(updates)} WHERE id=?", vals)
        return self.get_experiment(exp_id)

    def register_existing(
        self,
        exp_id: str,
        *,
        name: str,
        owner: str = "Hagai",
        cache_dirs: list[str | Path],
        positions_file: str | Path | None = None,
        metrics_csv: str | Path | None = None,
        reviews_db: str | Path | None = None,
        presets: list[str] | tuple[str, ...] = ("founder_v2",),
        raw_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Idempotently register an existing pre-built cache into the Hub.

        Preserves any user-customized ``name`` or ``owner`` across restarts.
        """
        slug = _slugify(exp_id)
        dirs_str = [str(Path(d).resolve()) for d in cache_dirs]
        pfile = str(Path(positions_file).resolve()) if positions_file else None
        mcsv = str(Path(metrics_csv).resolve()) if metrics_csv else None
        rdb = str(Path(reviews_db).resolve()) if reviews_db else None
        n_pos, n_founders, _ = _count_cache_stats(dirs_str, pfile, rdb)
        now = utc()
        with self.connect() as db:
            existing = db.execute("SELECT created_at, name, owner FROM experiments WHERE id=?", (slug,)).fetchone()
            created = existing["created_at"] if existing else now
            final_name = existing["name"] if existing else name
            final_owner = existing["owner"] if existing else self._ensure_user_in_db(db, owner or "Hagai")
            self._ensure_user_in_db(db, final_owner)
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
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
                    final_name,
                    final_owner,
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
        experiment_type: str = "microscopy",
        file_pattern: str | None = None,
        structure_channel: str | None = None,
        frame_interval_s: float | None = None,
        plates_per_scanner: int | None = None,
    ) -> dict[str, Any]:
        spec = get_experiment_type(experiment_type)
        if spec.id == "scanlag":
            return scan_scanlag_raw(raw_dir, plates_per_scanner=plates_per_scanner or 6)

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

    def create_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate a Hub submission, save its layout/map, and enqueue the background job."""
        spec = get_experiment_type(payload.get("experiment_type") or "microscopy")
        name = str(payload.get("name") or "").strip()[:120]
        if not name:
            raise ValueError("Give the experiment a short name")
        raw_owner = str(payload.get("owner") or "").strip()[:64] or (
            self._default_users[0] if self._default_users else "Hagai"
        )
        raw_dir = str(payload.get("raw_dir") or "").strip()
        if not raw_dir:
            raise ValueError("Select a raw data folder")
        raw_path = Path(raw_dir).resolve()
        if not raw_path.is_dir():
            raise ValueError(f"Raw folder does not exist: {raw_path}")

        valid_presets = {p["name"] for p in (spec.presets_fn() if spec.presets_fn else [])}
        presets = payload.get("presets") or list(spec.default_presets)
        if not isinstance(presets, list) or not presets:
            raise ValueError("Select at least one analysis preset")
        for p in presets:
            if valid_presets and p not in valid_presets:
                raise ValueError(f"Unknown {spec.short_label} preset: {p!r}")

        # Generate a unique slug and ensure user folder exists
        base_slug = _slugify(name)
        slug = base_slug
        with self.connect() as db:
            owner = self._ensure_user_in_db(db, raw_owner)
            idx = 2
            while db.execute("SELECT 1 FROM experiments WHERE id=?", (slug,)).fetchone():
                slug = f"{base_slug}-{idx}"
                idx += 1

        out_dir = self.users_dir / _slugify(owner) / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        run_out = out_dir / "output"

        if spec.id == "scanlag":
            plates_per_scanner = int(payload.get("plates_per_scanner") or 6)
            # Validate early before enqueueing
            self.scan_raw(
                str(raw_path),
                experiment_type="scanlag",
                plates_per_scanner=plates_per_scanner,
            )
            plate_rows = payload.get("plate_rows") or []
            conditions_csv, exclude_specs = write_scanlag_conditions_csv(
                plate_rows if isinstance(plate_rows, list) else [],
                run_out / "conditions.csv",
            )
            # Also accept raw exclude_specs if passed directly
            extra_excludes = payload.get("exclude_specs") or []
            if isinstance(extra_excludes, list):
                for item in extra_excludes:
                    text = str(item or "").strip()
                    if text and text not in exclude_specs:
                        exclude_specs.append(text)
            job_cfg = {
                "experiment_type": "scanlag",
                "raw_dir": str(raw_path),
                "out_dir": str(run_out),
                "presets": list(dict.fromkeys(presets)),
                "detector": str(payload.get("detector") or "unet").strip(),
                "plates_per_scanner": plates_per_scanner,
                "growth": str(payload.get("growth") or "both").strip(),
                "merged_growth": str(payload.get("merged_growth") or "exclude").strip(),
                "conditions_csv": str(conditions_csv) if conditions_csv else None,
                "exclude_specs": exclude_specs,
            }
            reviews_db_path = None
        else:
            # Microscopy: save free-form position map CSV if provided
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
                "experiment_type": "microscopy",
                "raw_dir": str(raw_path),
                "out_dir": str(run_out),
                "position_map": str(pos_map_path) if pos_map_path else None,
                "presets": list(dict.fromkeys(presets)),
                "file_pattern": (payload.get("file_pattern") or "").strip() or None,
                "structure_channel": (payload.get("structure_channel") or "").strip() or None,
                "frame_interval_s": frame_interval_s,
                "masks_dir": (payload.get("masks_dir") or "").strip() or None,
                "use_omnipose": bool(payload.get("use_omnipose", True)),
                "allow_threshold_fallback": bool(payload.get("allow_threshold_fallback", True)),
            }

            # Validate early before enqueueing so the user gets immediate feedback on typos!
            self.scan_raw(
                job_cfg["raw_dir"],
                experiment_type="microscopy",
                file_pattern=job_cfg["file_pattern"],
                structure_channel=job_cfg["structure_channel"],
                frame_interval_s=job_cfg["frame_interval_s"],
            )
            reviews_db_path = str(run_out / "reviews.sqlite")

        now = utc()
        with self.connect() as db:
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, experiment_type, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, summary_json, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    slug,
                    name,
                    owner,
                    spec.id,
                    "queued",
                    "Queued — waiting for worker",
                    "",
                    str(raw_path),
                    job_cfg["out_dir"],
                    "[]",
                    None,
                    None,
                    reviews_db_path,
                    json.dumps(job_cfg["presets"]),
                    json.dumps(job_cfg),
                    "{}",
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
            row = db.execute(
                "SELECT name, experiment_type, job_config, presets FROM experiments WHERE id=?",
                (exp_id,),
            ).fetchone()
        if row is None:
            return
        exp_type = str(row["experiment_type"] or "microscopy")
        cfg = json.loads(row["job_config"] or "{}")
        presets = cfg.get("presets") or ["raw_viewer"]

        if exp_type == "scanlag":
            summary = run_scanlag_job(
                cfg,
                exp_name=str(row["name"]),
                progress_cb=lambda msg: self._update_status(exp_id, "running", progress=msg),
            )
            n_plates = int(summary.get("n_plates") or 0)
            n_colonies = int(summary.get("n_colonies") or 0)
            self._update_status(
                exp_id,
                "ready",
                progress=f"Ready ({n_plates} plates, {n_colonies} colonies)",
                summary_json=json.dumps(summary),
                n_positions=n_plates,
                n_founders=n_colonies,
            )
            return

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

    def experiment_types(self) -> list[dict[str, Any]]:
        return list_experiment_types()
