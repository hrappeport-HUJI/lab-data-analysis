"""Multi-experiment NQB Lab Experiment Hub registry, file browser, user folders, and job queue."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import csv
import ctypes
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import queue
import re
import secrets
import sqlite3
import string
import threading
import time
from typing import Any
import unicodedata

from ..lab_paths import lab_root, lab_roots
from ..onboarding import list_presets
from ..review_report import compute_review_report, _collect_from_cache, render_markdown_report
from ..storage import utc
from ._format import natural_key
from ._gitinfo import git_head_info
from .experiment_types import (
    _collect_scanlag_summary,
    get_experiment_type,
    list_experiment_types,
    validate_scanlag_options,
    write_scanlag_conditions_csv,
)
from .review_store import StandaloneReviewStore

_SCANLAG_FILE_RE = re.compile(r"^(?:.*_)?[^_]+_\d{8}_\d{4}\.tiff?$", re.IGNORECASE)
_DRIVES_CACHE_TTL_S = 30.0
_DRIVES_LOCK = threading.Lock()
_DRIVES_CACHE: tuple[float, list[dict[str, Any]]] | None = None


def _slugify(text: str) -> str:
    raw = str(text or "").strip()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", raw.lower()).strip("-")
    if slug:
        return slug[:48]
    if raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        return f"exp-{digest}"
    return "experiment"


_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
ACCESS_CACHE_TTL_S = 2.0


def fold_name(name: str) -> str:
    """Case-fold a folder name like SQLite's NOCASE collation and lower() (ASCII only)."""
    return str(name).translate(_ASCII_FOLD)


def _normalize_user_name(name) -> str:
    """Normalize a folder name and strip zero-width, bidi and control characters.

    Without this, ``"Ha\\u200bgai"`` would look like ``Hagai`` but be a separate, unprotected folder.
    """
    text = unicodedata.normalize("NFKC", str(name or ""))
    kept = (" " if ch.isspace() else ch for ch in text
            if ch.isspace() or unicodedata.category(ch) not in _INVISIBLE_CATEGORIES)
    return " ".join("".join(kept).split())[:64].strip()


def _password_hash(password, salt=None, iterations=240_000):
    if not isinstance(password, str):
        raise ValueError("Password must be text")
    salt = secrets.token_bytes(16) if salt is None else salt
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def _matches(encoded, password):
    if not encoded:
        return password == ""
    _, iterations, salt, _ = encoded.split("$")
    return isinstance(password, str) and hmac.compare_digest(
        encoded, _password_hash(password, bytes.fromhex(salt), int(iterations))
    )


CODE_SOURCE_ROOTS = tuple(str(root) for root in lab_roots())
ALLOWED_CODE_SOURCES_ENV = "MICROSCOPY_ALLOWED_CODE_SOURCES"


def _split_env_list(value):
    return [item.strip() for item in re.split(r"[;,]", value or "") if item.strip()]


def _code_source_id(path):
    # Keep IDs stable across releases: saved job configs refer to them.
    name = path.parent.name if path.name == "lab-data-analysis" else path.name
    return _slugify(name) + "-" + hashlib.sha256(os.fsencode(path)).hexdigest()[:8]


def _code_source_label(path):
    """Label a fork as ``<parent>/<folder>`` so it can never read as production ``main``."""
    return f"{path.parent.name or path.drive or '?'}/{path.name}"


def _code_source_owner_hint(path):
    if path.name == "lab-data-analysis" and path.parent.parent.name == "users":
        return path.parent.name
    if path.parent.name == "worktrees":
        return "shared worktree"
    return path.parent.name


def discover_code_sources(*, roots=CODE_SOURCE_ROOTS):
    """List the production checkout and discovered fork checkouts.

    Branch and commit come from ``.git`` files read in Python. Running ``git`` in a fork would
    execute that fork's ``.git/config`` (for example ``core.fsmonitor``) as the Hub account.
    When ``MICROSCOPY_ALLOWED_CODE_SOURCES`` lists paths or IDs, only those forks are offered.
    """
    main = Path(__file__).resolve().parents[2]
    allowed = _split_env_list(os.environ.get(ALLOWED_CODE_SOURCES_ENV))
    candidates = [main]
    for drive in roots:
        candidates.extend(sorted(Path(drive).glob("users/*/lab-data-analysis")))
        candidates.extend(sorted(Path(drive).glob("worktrees/*")))
    for item in os.environ.get("MICROSCOPY_CODE_ROOTS", "").split(os.pathsep):
        if item.strip():
            root = Path(item.strip())
            candidates.append(root)
            candidates.extend(sorted(root.glob("*")))
            candidates.extend(sorted(root.glob("*/lab-data-analysis")))
    allowed_paths = set()
    for item in allowed:
        path = Path(item)
        if path.is_absolute():
            candidates.append(path)
            try:
                allowed_paths.add(path.resolve())
            except OSError:
                continue
    sources = []
    seen = set()
    for path in candidates:
        try:
            if not (path / "microscopy/position_viewer").is_dir():
                continue
            path = path.resolve()
        except OSError:
            continue
        if path in seen:
            continue
        seen.add(path)
        is_main = path == main
        ident = "main" if is_main else _code_source_id(path)
        if allowed and not is_main and path not in allowed_paths and ident not in allowed:
            continue
        label = "main" if is_main else _code_source_label(path)
        head = git_head_info(path)
        branch, commit = head["branch"], head["commit"]
        sources.append({
            "id": ident,
            "label": label,
            "path": str(path),
            "owner_hint": "" if is_main else _code_source_owner_hint(path),
            "branch": branch,
            "commit": commit,
            "display": f"{label} ({branch or 'unknown branch'} @ {commit or 'unknown commit'}) — {path}",
            "is_default": is_main,
        })
    return sources


def _validate_local_path(raw: str) -> Path:
    """Reject Windows UNC network paths (\\\\host\\share) and resolve a local path."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Path cannot be empty")
    if text.startswith("\\\\") or text.startswith("//"):
        raise ValueError(
            "Network UNC paths (\\\\server\\share) are blocked; use a local folder or mapped drive letter."
        )
    resolved = Path(text).resolve()
    if str(resolved).startswith("\\\\") or str(resolved).startswith("//"):
        raise ValueError(
            "Network UNC paths (\\\\server\\share) are blocked; use a local folder or mapped drive letter."
        )
    return resolved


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


def _list_windows_drives(*, refresh: bool = False) -> list[dict[str, Any]]:
    global _DRIVES_CACHE
    now = time.monotonic()
    with _DRIVES_LOCK:
        if not refresh and _DRIVES_CACHE is not None and (now - _DRIVES_CACHE[0]) < _DRIVES_CACHE_TTL_S:
            return [dict(d) for d in _DRIVES_CACHE[1]]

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

    with _DRIVES_LOCK:
        _DRIVES_CACHE = (time.monotonic(), [dict(d) for d in drives])
    return drives


def _quick_shortcuts() -> list[dict[str, str]]:
    """Return existing helpful starting folders for the file browser sidebar."""
    candidates: list[tuple[str, Path]] = []
    root = lab_root()
    for label, p in (
        (f"Lab SSD ({root})", root),
        (f"Raw Data ({root / 'raw'})", root / "raw"),
        (f"Models ({root / 'models'})", root / "models"),
        ("Old HDD (E:\\microscopy)", Path("E:\\microscopy")),
    ):
        if p.is_dir():
            candidates.append((label, p))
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


def _inside_any(path: Path, roots) -> bool:
    for root in roots:
        try:
            if path == root or path.is_relative_to(root):
                return True
        except (TypeError, ValueError):
            continue
    return False


def browse_directories(
    path_str: str | None = None,
    *,
    refresh: bool = False,
    blocked_roots=(),
    hidden_files=None,
) -> dict[str, Any]:
    """Read-only file browser for selecting a raw acquisition or masks directory.

    ``blocked_roots`` are hidden from listings and refused as browse targets (the Hub passes its
    ``users`` folder and private experiment roots inaccessible to the session).
    ``hidden_files`` maps a folder to file names to leave out of its listing.
    """
    blocked = []
    for root in blocked_roots or ():
        try:
            blocked.append(Path(root).resolve())
        except OSError:
            continue
    hidden = {}
    for folder, names in (hidden_files or {}).items():
        try:
            hidden[Path(folder).resolve()] = {fold_name(n) for n in names}
        except OSError:
            continue
    raw = (path_str or "").strip()
    drives = _list_windows_drives(refresh=refresh)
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
    target = _validate_local_path(raw)
    if _inside_any(target, blocked):
        raise PermissionError("Hub user folders cannot be browsed; open experiments from the Hub instead")
    if not target.exists() or not target.is_dir():
        raise FileNotFoundError(f"Folder not found: {target}")
    hidden_here = hidden.get(target, set())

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
            if fold_name(name) in hidden_here:
                continue
            if child.is_dir():
                if name.startswith("."):
                    continue
                if blocked and _inside_any(child.resolve(), blocked):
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
            n_reviewed = StandaloneReviewStore(reviews_db).count()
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
        auto_recover: bool = True,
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
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._active_lock = threading.Lock()
        self._active_jobs: dict[str, dict[str, Any]] = {}
        self._closed = False
        self._sources = (0, [])
        self._sources_lock = threading.Lock()
        # Image tiles check folder access on every request; cache owners and access briefly.
        self._access_lock = threading.Lock()
        self._access_cache = None
        self._access_generation = 0
        self._init_db()
        if auto_recover:
            self.recover_interrupted_jobs()
        self._worker = threading.Thread(
            target=self._worker_loop, name="lab-hub-worker", daemon=True
        )
        self._worker.start()

    @contextmanager
    def connect(self, *, immediate: bool = False):
        if immediate:
            db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.execute("COMMIT")
            except Exception:
                try:
                    db.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                db.close()
        else:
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
                    origin TEXT NOT NULL DEFAULT 'user',
                    run_id TEXT NOT NULL DEFAULT '',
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
                    review_status TEXT NOT NULL DEFAULT '',
                    n_positions INTEGER NOT NULL DEFAULT 0,
                    n_founders INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    author TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    exp_id TEXT NOT NULL DEFAULT '',
                    exp_name TEXT NOT NULL DEFAULT '',
                    context_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'open'
                )
                """
            )
            columns = {r["name"] for r in db.execute("PRAGMA table_info(users)")}
            if "password_hash" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''")
            if "read_public" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN read_public INTEGER NOT NULL DEFAULT 1")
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
            if "origin" not in existing_cols:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN origin TEXT NOT NULL DEFAULT 'user'"
                )
            if "run_id" not in existing_cols:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN run_id TEXT NOT NULL DEFAULT ''"
                )
            if "review_status" not in existing_cols:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN review_status TEXT NOT NULL DEFAULT ''"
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

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs left mid-flight from a prior crash/restart as failed.

        Called after the HTTP server has successfully bound its port so a failed
        duplicate launch cannot disrupt jobs running on the live server.
        """
        now = utc()
        with self.connect() as db:
            cur = db.execute(
                "UPDATE experiments SET status='failed', error='Server restarted while job was running', updated_at=? WHERE status IN ('running', 'queued')",
                (now,),
            )
            return int(cur.rowcount or 0)

    def close(self):
        self._closed = True
        with self._active_lock:
            entries = list(self._active_jobs.values())
        for entry in entries:
            entry["cancel"].set()
            proc = entry.get("proc")
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def _check_slug_free(self, db: sqlite3.Connection, clean: str) -> None:
        """Refuse names whose folder slug collides with another folder (``Hagai!`` vs ``Hagai``)."""
        slug = _slugify(clean)
        for row in db.execute("SELECT name FROM users").fetchall():
            other = str(row["name"])
            if fold_name(other) != fold_name(clean) and _slugify(other) == slug:
                raise ValueError(
                    f"Folder name '{clean}' is too similar to the existing folder '{other}'; choose another name"
                )

    def _ensure_user_in_db(self, db: sqlite3.Connection, name: str) -> str:
        clean = _normalize_user_name(name)
        if not clean:
            clean = self._default_users[0] if self._default_users else "Hagai"
        if any(ch in clean for ch in ("/", "\\", "\x00")):
            raise ValueError("Folder name cannot contain slashes")
        existing = db.execute("SELECT name FROM users WHERE name=?", (clean,)).fetchone()
        if existing is not None:
            return str(existing["name"])
        self._check_slug_free(db, clean)
        db.execute("INSERT OR IGNORE INTO users (name, created_at) VALUES (?, ?)", (clean, utc()))
        (self.users_dir / _slugify(clean)).mkdir(parents=True, exist_ok=True)
        self.invalidate_access_cache()
        return clean

    def code_sources(self, refresh=False):
        with self._sources_lock:
            if refresh or time.monotonic() >= self._sources[0]:
                sources = discover_code_sources()
                self._sources = (time.monotonic() + 5, sources)
            return self._sources[1]

    def resolve_source(self, ident):
        for source in self.code_sources():
            if source["id"] == ident:
                return source
        raise ValueError("Unknown code source")

    def source_config(self, ident):
        source = self.resolve_source(ident)
        return dict(code_source=source["id"], code_root=source["path"],
                    code_branch=source["branch"], code_commit=source["commit"])

    def owner_name(self, owner):
        return _normalize_user_name(owner) or next(iter(self._default_users), "Hagai")

    # ---------------- Folder access (cached for per-tile permission checks) ----------------
    def invalidate_access_cache(self):
        with self._access_lock:
            self._access_generation += 1
            self._access_cache = None

    def _access_state(self):
        """Return ``(owner_by_exp_id, access_by_folded_name)``, at most ACCESS_CACHE_TTL_S old."""
        with self._access_lock:
            cached = self._access_cache
            if cached is not None and time.monotonic() < cached[0]:
                return cached[1], cached[2]
            generation = self._access_generation
        with self.connect() as db:
            owners = {str(r[0]): str(r[1]) for r in db.execute("SELECT id, owner FROM experiments")}
            users = {
                fold_name(r[0]): {"name": str(r[0]), "password_hash": str(r[1] or ""), "read_public": bool(r[2])}
                for r in db.execute("SELECT name, password_hash, read_public FROM users")
            }
        with self._access_lock:
            # An invalidation during the read means this snapshot may be stale; use it once only.
            if generation == self._access_generation:
                self._access_cache = (time.monotonic() + ACCESS_CACHE_TTL_S, owners, users)
        return owners, users

    def experiment_owner(self, exp_id):
        return self._access_state()[0].get(str(exp_id))

    def get_user_access(self, name):
        name = str(name or "").strip()[:64]
        entry = self._access_state()[1].get(fold_name(name))
        if entry is None:
            raise KeyError(f"Unknown folder: {name}")
        return dict(name=entry["name"], has_password=bool(entry["password_hash"]), read_public=entry["read_public"])

    def password_generations(self, folded_names):
        """Return ``[(folded_name, password_hash)]`` used to bind unlock grants to passwords."""
        users = self._access_state()[1]
        return [(key, users[key]["password_hash"]) for key in sorted(set(folded_names)) if key in users]

    def verify_user_password(self, name, password):
        name = str(name or "").strip()[:64]
        with self.connect() as db:
            row = db.execute("SELECT password_hash FROM users WHERE name=?", (name,)).fetchone()
        return bool(row and _matches(row[0], password))

    def update_user_access(self, name, *, current_password=None, new_password=None, read_public=None,
                           clear_password=False, mutation_lock=None):
        """Change a folder's password and/or public-read flag.

        A password-protected folder always requires its current password, so an unlocked browser
        session alone can never flip a private folder to public or replace its password.
        Password hashing runs before any lock; the write then checks the password did not change.
        """
        name = str(name or "").strip()[:64]
        with self.connect() as db:
            row = db.execute("SELECT name, password_hash, read_public FROM users WHERE name=?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown folder: {name}")
        actual, encoded, public = str(row["name"]), str(row["password_hash"] or ""), bool(row["read_public"])
        if read_public is not None and not isinstance(read_public, bool):
            raise ValueError("Public read must be true or false")
        if new_password is not None and not isinstance(new_password, str):
            raise ValueError("Password must be text")
        if encoded:
            if not isinstance(current_password, str) or current_password == "":
                raise PermissionError(
                    f"Enter the current password of '{actual}' to change its privacy or password"
                )
            if not _matches(encoded, current_password):
                raise PermissionError(f"The current password of '{actual}' is incorrect")
        changing = clear_password or new_password is not None
        new_encoded = encoded
        if changing:
            if not clear_password and not new_password:
                raise ValueError("Enter a new password or select clear password")
            new_encoded = "" if clear_password else _password_hash(new_password)
        new_public = public if read_public is None else read_public
        if not new_public and not new_encoded:
            raise ValueError("A private folder requires a password")
        with mutation_lock if mutation_lock is not None else nullcontext():
            with self.connect(immediate=True) as db:
                current = db.execute("SELECT password_hash FROM users WHERE name=?", (actual,)).fetchone()
                if current is None:
                    raise KeyError(f"Unknown folder: {actual}")
                if str(current[0] or "") != encoded:
                    raise PermissionError("The folder password changed while saving; reload and try again")
                db.execute("UPDATE users SET password_hash=?, read_public=? WHERE name=?",
                           (new_encoded, int(new_public), actual))
        self.invalidate_access_cache()
        return self.get_user_access(actual)

    def list_users(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT u.name, u.created_at, u.password_hash != '' AS protected, u.read_public, COUNT(e.id) AS exp_count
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
                "has_password": bool(row["protected"]),
                "read_public": bool(row["read_public"]),
                "experiment_count": int(row["exp_count"] or 0),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def create_user(self, name: str, password="", read_public=True) -> dict[str, Any]:
        clean = _normalize_user_name(name)
        if not clean:
            raise ValueError("Enter a folder name (e.g. Bob)")
        if any(ch in clean for ch in ("/", "\\", "\x00")):
            raise ValueError("Folder name cannot contain slashes")
        if password is None:
            password = ""
        if not isinstance(password, str):
            raise ValueError("Password must be text")
        if not isinstance(read_public, bool) or (not read_public and not password):
            raise ValueError("A private folder requires a password")
        encoded = _password_hash(password) if password else ""  # Slow; keep outside the transaction.
        now = utc()
        with self.connect(immediate=True) as db:
            existing = db.execute("SELECT name FROM users WHERE name=?", (clean,)).fetchone()
            if existing is not None:
                raise ValueError(f"User folder '{existing['name']}' already exists")
            self._check_slug_free(db, clean)
            db.execute("INSERT INTO users (name, created_at, password_hash, read_public) VALUES (?, ?, ?, ?)",
                       (clean, now, encoded, int(read_public)))
        self.invalidate_access_cache()
        (self.users_dir / _slugify(clean)).mkdir(parents=True, exist_ok=True)
        return {
            "name": clean,
            "has_password": bool(password),
            "read_public": read_public,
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
            deleted = cur.rowcount > 0
        self.invalidate_access_cache()
        return deleted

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
                    n_reviewed = StandaloneReviewStore(reviews_db).count()
                except Exception:
                    n_reviewed = 0
            if n_pos == 0 and cache_dirs:
                n_pos, n_founders, n_reviewed = _count_cache_stats(
                    cache_dirs, row["positions_file"], reviews_db
                )

        viewer_url = None
        artifact_urls: dict[str, str] = {}
        if type_info["viewer_kind"] == "position_viewer":
            if row["status"] == "ready":
                viewer_url = f"/exp/{row['id']}/position"
        elif row["status"] in {"ready", "failed"}:
            arts = summary.get("artifacts") if isinstance(summary, dict) else {}
            if isinstance(arts, dict):
                for k, rel in arts.items():
                    artifact_urls[k] = f"/exp/{row['id']}/files/{rel}"
            if row["status"] == "ready":
                for pref in ("viewer", "histograms", "qc", "density"):
                    if pref in artifact_urls:
                        viewer_url = artifact_urls[pref]
                        break

        return {
            "id": row["id"],
            "name": row["name"],
            "owner": row["owner"],
            "experiment_type": exp_type,
            "code_source": json.loads(row["job_config"] or "{}").get("code_source", "main"),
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
            "review_status": str(row["review_status"] or "") if "review_status" in row.keys() else "",
            "n_positions": n_pos,
            "n_founders": n_founders,
            "n_reviewed": n_reviewed,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "viewer_url": viewer_url,
            "artifact_urls": artifact_urls,
        }

    def list_experiments(self, *, unlocked_folders=None) -> list[dict[str, Any]]:
        sql = "SELECT e.* FROM experiments e"
        params = tuple(unlocked_folders or ())
        if unlocked_folders is not None:
            sql += " JOIN users u ON u.name=e.owner WHERE u.read_public=1 OR u.password_hash=''"
            if params:
                sql += " OR lower(u.name) IN (" + ",".join("?" for _ in params) + ")"
        with self.connect() as db:
            rows = db.execute(sql + " ORDER BY e.created_at DESC, e.id ASC", params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_experiment(self, exp_id: str, *, include_live_reviews: bool = True) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM experiments WHERE id=?", (str(exp_id),)).fetchone()
        return self._row_to_dict(row, include_live_reviews=include_live_reviews) if row is not None else None

    def update_experiment(
        self,
        exp_id: str,
        *,
        name: str | None = None,
        owner: str | None = None,
        review_status: str | None = None,
    ) -> dict[str, Any]:
        """Rename an experiment, move its user folder, and/or toggle review_status."""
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
            if review_status is not None:
                clean_rs = str(review_status).strip().lower()
                if clean_rs not in {"", "done"}:
                    raise ValueError("review_status must be '' or 'done'")
                updates.append("review_status=?")
                vals.append(clean_rs)
            if not updates:
                raise ValueError("Provide a new name, user folder, or review_status")
            updates.append("updated_at=?")
            vals.append(utc())
            vals.append(str(exp_id))
            db.execute(f"UPDATE experiments SET {', '.join(updates)} WHERE id=?", vals)
        self.invalidate_access_cache()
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

        Preserves any user-customized ``name`` or ``owner`` across restarts, and
        never overwrites a user-created or non-microscopy experiment with the same slug.
        """
        base_slug = _slugify(exp_id)
        dirs_str = [str(Path(d).resolve()) for d in cache_dirs]
        pfile = str(Path(positions_file).resolve()) if positions_file else None
        mcsv = str(Path(metrics_csv).resolve()) if metrics_csv else None
        rdb = str(Path(reviews_db).resolve()) if reviews_db else None
        n_pos, n_founders, _ = _count_cache_stats(dirs_str, pfile, rdb)
        now = utc()
        with self.connect(immediate=True) as db:
            slug = base_slug
            existing = db.execute(
                "SELECT id, created_at, name, owner, origin, experiment_type, out_dir, job_config FROM experiments WHERE id=?",
                (slug,),
            ).fetchone()
            if existing is not None:
                is_default_row = (
                    existing["origin"] == "default"
                    or (
                        existing["out_dir"] == ""
                        and existing["experiment_type"] == "microscopy"
                        and existing["job_config"] == "{}"
                    )
                )
                if not is_default_row:
                    # Do not clobber a user-created or ScanLag experiment occupying base_slug
                    existing = None
                    idx = 1
                    while True:
                        cand = f"{base_slug}-default" if idx == 1 else f"{base_slug}-default-{idx}"
                        row = db.execute(
                            "SELECT id, created_at, name, owner, origin, experiment_type, out_dir, job_config FROM experiments WHERE id=?",
                            (cand,),
                        ).fetchone()
                        if row is None:
                            slug = cand
                            break
                        if row["origin"] == "default":
                            slug = cand
                            existing = row
                            break
                        idx += 1

            created = existing["created_at"] if existing else now
            final_name = existing["name"] if existing else name
            final_owner = existing["owner"] if existing else self._ensure_user_in_db(db, owner or "Hagai")
            self._ensure_user_in_db(db, final_owner)
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, experiment_type, origin, run_id, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    origin='default',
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
                    "microscopy",
                    "default",
                    "",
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
        self.invalidate_access_cache()
        return self.get_experiment(slug)

    def delete_experiment(self, exp_id: str) -> bool:
        """Unregister an experiment from the Hub and cancel any active job (never deletes raw images)."""
        key = str(exp_id)
        with self._active_lock:
            active = self._active_jobs.get(key)
        if active is not None:
            active["cancel"].set()
            proc = active.get("proc")
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        with self.connect() as db:
            cur = db.execute("DELETE FROM experiments WHERE id=?", (key,))
            deleted = cur.rowcount > 0
        self.invalidate_access_cache()
        return deleted

    def private_roots(self, readable=()):
        """Return folders of private Hub users not in ``readable``, including their experiment outputs.

        Experiment inputs must not point into these, or a new job would copy another user's
        private data into a folder the submitter can read.
        """
        readable = {fold_name(name) for name in readable}
        _, users = self._access_state()
        private = {key for key, user in users.items() if not user["read_public"] and key not in readable}
        if not private:
            return []
        roots = [self.users_dir / _slugify(users[key]["name"]) for key in sorted(private)]
        with self.connect() as db:
            rows = db.execute("SELECT owner, out_dir, cache_dirs FROM experiments").fetchall()
        for row in rows:
            if fold_name(row["owner"]) not in private:
                continue
            if row["out_dir"]:
                roots.append(Path(row["out_dir"]))
            try:
                roots.extend(Path(d) for d in json.loads(row["cache_dirs"] or "[]") if d)
            except (TypeError, ValueError):
                pass
        resolved = []
        for root in roots:
            try:
                resolved.append(root.resolve())
            except OSError:
                continue
        return resolved

    @staticmethod
    def _check_input_path(path: Path, blocked_roots) -> None:
        if blocked_roots and _inside_any(path, blocked_roots):
            raise PermissionError(
                f"{path} is inside a private Hub folder; unlock that folder before using it as input"
            )

    def scan_raw(
        self,
        raw_dir: str,
        *,
        experiment_type: str = "microscopy",
        file_pattern: str | None = None,
        structure_channel: str | None = None,
        frame_interval_s: float | None = None,
        plates_per_scanner: int | None = None,
        blocked_roots=(),
    ) -> dict[str, Any]:
        raw_path = _validate_local_path(raw_dir)
        self._check_input_path(raw_path, blocked_roots)
        spec = get_experiment_type(experiment_type)
        assert spec.scan_fn is not None
        return spec.scan_fn(
            str(raw_path),
            file_pattern=file_pattern,
            structure_channel=structure_channel,
            frame_interval_s=frame_interval_s,
            plates_per_scanner=plates_per_scanner or 6,
        )

    def create_experiment(self, payload: dict[str, Any], *, blocked_roots=(), authorize=None) -> dict[str, Any]:
        """Validate a Hub submission, atomically reserve its slug/folder, and enqueue the background job.

        ``blocked_roots`` refuses raw/masks folders inside them (other users' private folders).
        ``authorize(owner)`` runs inside the write transaction after the slow folder scan, so a
        permission check and the insert cannot be separated by a concurrent access change.
        """
        source_cfg = self.source_config(payload.get("code_source", "main"))
        spec = get_experiment_type(payload.get("experiment_type") or "microscopy")
        name = str(payload.get("name") or "").strip()[:120]
        if not name:
            raise ValueError("Give the experiment a short name")
        raw_owner = self.owner_name(payload.get("owner"))
        if any(ch in raw_owner for ch in ("/", "\\", "\x00")):
            raise ValueError("Folder name cannot contain slashes")
        raw_dir = str(payload.get("raw_dir") or "").strip()
        if not raw_dir:
            raise ValueError("Select a raw data folder")
        raw_path = _validate_local_path(raw_dir)
        self._check_input_path(raw_path, blocked_roots)
        if not raw_path.is_dir():
            raise ValueError(f"Raw folder does not exist: {raw_path}")

        valid_presets = {p["name"] for p in (spec.presets_fn() if spec.presets_fn else [])}
        presets = payload.get("presets") or list(spec.default_presets)
        if not isinstance(presets, list) or not presets:
            raise ValueError("Select at least one analysis preset")
        presets_clean = list(dict.fromkeys(str(p) for p in presets))
        for p in presets_clean:
            if valid_presets and p not in valid_presets:
                raise ValueError(f"Unknown {spec.short_label} preset: {p!r}")

        # Validate experiment-type inputs early before touching the database or filesystem
        scan_res: dict[str, Any] = {}
        masks_path_str: str | None = None
        frame_interval_s = None
        scanlag_opts: tuple[str, int, str, str] | None = None

        if spec.id == "scanlag":
            scanlag_opts = validate_scanlag_options(
                detector=payload.get("detector") or "unet",
                plates_per_scanner=payload.get("plates_per_scanner") or 6,
                growth=payload.get("growth") or "both",
                merged_growth=payload.get("merged_growth") or "exclude",
            )
            _, n_plates, _, _ = scanlag_opts
            scan_res = self.scan_raw(
                str(raw_path),
                experiment_type="scanlag",
                plates_per_scanner=n_plates,
            )
        elif spec.job_config_fn is not None:
            scan_res = self.scan_raw(str(raw_path), experiment_type=spec.id)
        else:
            from ..onboarding import validate_model_options

            model_input = str(payload.get("pretrained_model") or "").strip()
            area_input = payload.get("min_cell_area_px")
            if isinstance(area_input, str):
                area_input = area_input.strip()
                area_input = int(area_input) if area_input else None
            model, min_area = validate_model_options(
                _validate_local_path(model_input) if model_input else None, area_input
            )
            raw_masks = (payload.get("masks_dir") or "").strip()
            if raw_masks:
                masks_path = _validate_local_path(raw_masks)
                self._check_input_path(masks_path, blocked_roots)
                if not masks_path.is_dir():
                    raise ValueError(f"Masks folder does not exist: {masks_path}")
                masks_path_str = str(masks_path)

            frame_interval_s = payload.get("frame_interval_s")
            if frame_interval_s in ("", None):
                frame_interval_s = None
            else:
                frame_interval_s = float(frame_interval_s)
                if frame_interval_s <= 0:
                    raise ValueError("Frame interval must be positive")

            scan_res = self.scan_raw(
                str(raw_path),
                experiment_type="microscopy",
                file_pattern=(payload.get("file_pattern") or "").strip() or None,
                structure_channel=(payload.get("structure_channel") or "").strip() or None,
                frame_interval_s=frame_interval_s,
            )

        base_slug = _slugify(name)
        run_id = secrets.token_hex(6)
        now = utc()

        # Atomically reserve a unique slug (checking both DB and on-disk folder) and insert row
        with self.connect(immediate=True) as db:
            owner = self._ensure_user_in_db(db, raw_owner)
            if authorize is not None and not authorize(owner):
                raise PermissionError(f"Unlock {owner}'s folder in the Hub")
            owner_root = self.users_dir / _slugify(owner)
            owner_root.mkdir(parents=True, exist_ok=True)
            slug = base_slug
            idx = 2
            while True:
                exists_in_db = db.execute("SELECT 1 FROM experiments WHERE id=?", (slug,)).fetchone() is not None
                out_dir = owner_root / slug
                if not exists_in_db and not out_dir.exists():
                    try:
                        out_dir.mkdir(parents=True, exist_ok=False)
                        break
                    except FileExistsError:
                        pass
                slug = f"{base_slug}-{idx}"
                idx += 1

            if spec.id == "scanlag":
                assert scanlag_opts is not None
                detector, plates_per_scanner, growth, merged_growth = scanlag_opts
                # Name the ScanLag output folder after the experiment slug so viewer titles show it cleanly
                run_out = out_dir / slug
                plate_rows = payload.get("plate_rows") or []
                rows_list = plate_rows if isinstance(plate_rows, list) else []
                conditions_csv, exclude_specs = write_scanlag_conditions_csv(
                    rows_list,
                    run_out / "conditions.csv",
                )
                auto_default_layout = False
                if conditions_csv is None and "scanlag_full" in presets_clean:
                    scanner_names = [
                        str(sc.get("name") or "") for sc in (scan_res.get("scanners") or []) if sc.get("name")
                    ]
                    if scanner_names:
                        conditions_csv, exclude_specs = write_scanlag_conditions_csv(
                            rows_list,
                            run_out / "conditions.csv",
                            fallback_scanners=scanner_names,
                            plates_per_scanner=plates_per_scanner,
                        )
                        auto_default_layout = conditions_csv is not None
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
                    "presets": presets_clean,
                    "detector": detector,
                    "plates_per_scanner": plates_per_scanner,
                    "growth": growth,
                    "merged_growth": merged_growth,
                    "conditions_csv": str(conditions_csv) if conditions_csv else None,
                    "auto_default_layout": auto_default_layout,
                    "exclude_specs": exclude_specs,
                }
                reviews_db_path = None
            elif spec.job_config_fn is not None:
                # Plug-in experiment types (e.g. BaCounter spot plates) build their own job config.
                job_cfg = dict(
                    spec.job_config_fn(payload, raw_path=raw_path, run_out=out_dir / "output", scan=scan_res),
                    experiment_type=spec.id,
                    presets=presets_clean,
                )
                reviews_db_path = None
            else:
                run_out = out_dir / "output"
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

                use_omni = bool(payload.get("use_omnipose", True))
                allow_fb = (
                    bool(payload["allow_threshold_fallback"])
                    if "allow_threshold_fallback" in payload
                    else not use_omni
                )
                job_cfg = {
                    "experiment_type": "microscopy",
                    "raw_dir": str(raw_path),
                    "out_dir": str(run_out),
                    "position_map": str(pos_map_path) if pos_map_path else None,
                    "presets": presets_clean,
                    "file_pattern": (payload.get("file_pattern") or "").strip() or None,
                    "structure_channel": (payload.get("structure_channel") or "").strip() or None,
                    "frame_interval_s": frame_interval_s,
                    "pretrained_model": model,
                    "min_cell_area_px": min_area,
                    "masks_dir": masks_path_str,
                    "use_omnipose": use_omni,
                    "allow_threshold_fallback": allow_fb,
                }
                reviews_db_path = str(run_out / "reviews.sqlite")

            job_cfg.update(source_cfg)
            db.execute(
                """
                INSERT INTO experiments (
                    id, name, owner, experiment_type, origin, run_id, status, progress, error, raw_dir, out_dir,
                    cache_dirs, positions_file, metrics_csv, reviews_db,
                    presets, job_config, summary_json, n_positions, n_founders, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    slug,
                    name,
                    owner,
                    spec.id,
                    "user",
                    run_id,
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
        self.invalidate_access_cache()
        self._queue.put((slug, run_id))
        return self.get_experiment(slug)

    def retry_experiment(self, exp_id: str, code_source: str | None = None) -> dict[str, Any]:
        """Re-enqueue a failed experiment using its saved job configuration.

        Keeps the experiment's original code source unless ``code_source`` names another one.
        """
        key = str(exp_id)
        new_run_id = secrets.token_hex(6)
        now = utc()
        with self.connect(immediate=True) as db:
            row = db.execute(
                "SELECT id, status, job_config FROM experiments WHERE id=?",
                (key,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown experiment: {exp_id}")
            if row["status"] != "failed":
                raise ValueError(f"Only failed experiments can be retried (current status: {row['status']})")
            cfg = json.loads(row["job_config"] or "{}")
            if not cfg or not cfg.get("raw_dir"):
                raise ValueError("This experiment cannot be retried (no saved job configuration)")
            requested = code_source if code_source is not None else cfg.get("code_source") or "main"
            try:
                source_cfg = self.source_config(requested)
            except ValueError:
                if code_source is not None:
                    raise
                raise ValueError(
                    f"The original code source '{requested}' is no longer available; "
                    "choose a code source to retry with"
                ) from None
            cfg.update(source_cfg)
            db.execute(
                "UPDATE experiments SET job_config=?, status='queued', progress='Queued for retry — waiting for worker', error='', run_id=?, updated_at=? WHERE id=?",
                (json.dumps(cfg), new_run_id, now, key),
            )
        self._queue.put((key, new_run_id))
        return self.get_experiment(key)

    def _update_status(
        self,
        exp_id: str,
        status: str,
        progress: str = "",
        error: str = "",
        *,
        expected_run_id: str | None = None,
        **extra,
    ) -> bool:
        cols = ["status=?", "progress=?", "error=?", "updated_at=?"]
        vals: list[Any] = [status, progress, error, utc()]
        for k, v in extra.items():
            cols.append(f"{k}=?")
            vals.append(v)
        where = "id=?"
        vals.append(exp_id)
        if expected_run_id is not None:
            where += " AND run_id=?"
            vals.append(expected_run_id)
        with self.connect() as db:
            cur = db.execute(f"UPDATE experiments SET {', '.join(cols)} WHERE {where}", vals)
            return int(cur.rowcount or 0) > 0

    def _worker_loop(self):
        while not self._closed:
            item = self._queue.get()
            if item is None:
                return
            exp_id, run_id = item
            try:
                self._run_job(exp_id, run_id)
            except Exception as exc:
                self._update_status(
                    exp_id, "failed", progress="Failed", error=str(exc), expected_run_id=run_id
                )
            finally:
                self._queue.task_done()

    def _run_job(self, exp_id: str, run_id: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT name, experiment_type, job_config, presets, run_id FROM experiments WHERE id=?",
                (exp_id,),
            ).fetchone()
        if row is None or str(row["run_id"] or "") != run_id:
            return
        exp_type = str(row["experiment_type"] or "microscopy")
        cfg = json.loads(row["job_config"] or "{}")
        spec = get_experiment_type(exp_type)
        assert spec.run_fn is not None

        cancel_event = threading.Event()
        active_entry: dict[str, Any] = {"run_id": run_id, "cancel": cancel_event, "proc": None}
        with self._active_lock:
            self._active_jobs[exp_id] = active_entry

        def _register_proc(proc):
            with self._active_lock:
                if self._active_jobs.get(exp_id) is active_entry:
                    active_entry["proc"] = proc

        def _prog(msg: str):
            if not cancel_event.is_set():
                self._update_status(exp_id, "running", progress=msg, expected_run_id=run_id)

        try:
            if spec.viewer_kind == "static_artifacts":
                try:
                    summary = spec.run_fn(
                        cfg,
                        exp_name=str(row["name"]),
                        progress_cb=_prog,
                        cancel_event=cancel_event,
                        register_proc=_register_proc,
                    )
                except Exception as exc:
                    if not cancel_event.is_set():
                        partial = {}
                        if spec.id == "scanlag" and cfg.get("out_dir"):
                            try:
                                presets_set = set(cfg.get("presets") or ())
                                partial = _collect_scanlag_summary(
                                    Path(cfg["out_dir"]),
                                    is_density_only=(presets_set == {"scanlag_density_only"}),
                                )
                            except Exception:
                                partial = {}
                        self._update_status(
                            exp_id,
                            "failed",
                            progress="Failed",
                            error=str(exc),
                            summary_json=json.dumps(partial),
                            expected_run_id=run_id,
                        )
                    return

                if cancel_event.is_set():
                    return
                if cfg.get("auto_default_layout"):
                    summary = dict(summary, auto_default_layout=True)
                n_plates = int(summary.get("n_plates") or 0)
                n_colonies = int(summary.get("n_colonies") or 0)
                unit = "est. colonies" if summary.get("is_density_only") else "colonies"
                self._update_status(
                    exp_id,
                    "ready",
                    progress=f"Ready ({n_plates} plates, {n_colonies} {unit})",
                    summary_json=json.dumps(summary),
                    n_positions=n_plates,
                    n_founders=n_colonies,
                    expected_run_id=run_id,
                )
                return

            manifest = spec.run_fn(
                cfg,
                exp_name=str(row["name"]),
                progress_cb=_prog,
                cancel_event=cancel_event,
                register_proc=_register_proc,
            )
            if cancel_event.is_set():
                return
            cache_dir = manifest["primary_cache_dir"]
            reviews_db = manifest["reviews_db"]
            metrics_csv = None
            micro_summary: dict[str, Any] = {
                key: manifest[key]
                for key in ("executed_code_root", "executed_branch", "executed_commit")
                if key in manifest
            }
            for res in manifest.get("results", {}).values():
                if isinstance(res, dict):
                    if res.get("metrics_csv"):
                        metrics_csv = res["metrics_csv"]
                    if "used_threshold_fallback" in res:
                        micro_summary["used_threshold_fallback"] = bool(res["used_threshold_fallback"])
                        micro_summary["segmentation_methods"] = res.get("segmentation_methods") or {}
                        micro_summary["fallback_reasons"] = res.get("fallback_reasons") or {}
            n_pos, n_founders, _ = _count_cache_stats([cache_dir], None, reviews_db)
            updated = self._update_status(
                exp_id,
                "ready",
                progress=f"Ready ({n_pos} pos, {n_founders} founders)",
                cache_dirs=json.dumps([cache_dir]),
                metrics_csv=metrics_csv,
                reviews_db=reviews_db,
                summary_json=json.dumps(micro_summary),
                n_positions=n_pos,
                n_founders=n_founders,
                expected_run_id=run_id,
            )
            if updated and self._on_experiment_ready is not None:
                try:
                    self._on_experiment_ready(exp_id)
                except Exception:
                    pass
        finally:
            with self._active_lock:
                if self._active_jobs.get(exp_id) is active_entry:
                    del self._active_jobs[exp_id]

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

    # ---------------- Lab Feedback & System Suggestions Inbox ----------------
    _VALID_FEEDBACK_CATEGORIES = ("bug", "analysis", "feature", "question", "review_done")

    @staticmethod
    def _feedback_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            ctx = json.loads(row["context_json"] or "{}")
            if not isinstance(ctx, dict):
                ctx = {}
        except Exception:
            ctx = {}
        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "author": row["author"],
            "category": row["category"],
            "message": row["message"],
            "exp_id": row["exp_id"],
            "exp_name": row["exp_name"],
            "context": ctx,
            "status": row["status"],
        }

    def _sync_feedback_markdown(self) -> None:
        """Write an easy-to-read ``feedback.md`` mirror in ``hub_dir`` atomically."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM feedback ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END, id DESC"
            ).fetchall()
        items = [self._feedback_row_to_dict(r) for r in rows]
        open_items = [it for it in items if it["status"] == "open"]
        resolved_items = [it for it in items if it["status"] != "open"]

        lines = [
            "# NQB Lab Experiment Hub — Feedback & Suggestions Inbox",
            "",
            f"- **Open:** {len(open_items)} · **Resolved:** {len(resolved_items)}",
            "",
        ]

        def _fmt_section(title: str, bucket: list[dict[str, Any]]):
            lines.append(f"## {title}")
            lines.append("")
            if not bucket:
                lines.append("_None._")
                lines.append("")
                return
            for it in bucket:
                ctx_parts = []
                if it["exp_name"] or it["exp_id"]:
                    ctx_parts.append(f"Exp: {it['exp_name'] or it['exp_id']}")
                ctx = it["context"] or {}
                if ctx.get("pos") not in (None, ""):
                    ctx_parts.append(f"Pos {ctx['pos']}")
                if ctx.get("frame") not in (None, ""):
                    ctx_parts.append(f"Frame {ctx['frame']}")
                if ctx.get("founder_id") not in (None, ""):
                    ctx_parts.append(f"Founder {ctx['founder_id']}")
                ctx_str = f" ({' · '.join(ctx_parts)})" if ctx_parts else ""
                lines.append(
                    f"- **#{it['id']} [{it['category']}]** by **{it['author']}** · {it['created_at']}{ctx_str}"
                )
                for msg_line in str(it["message"]).splitlines():
                    lines.append(f"  > {msg_line}")
                lines.append("")

        _fmt_section("Open", open_items)
        _fmt_section("Resolved", resolved_items)

        target = self.root / "feedback.md"
        tmp = self.root / f".feedback.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def private_experiment_ids(self, unlocked):
        with self.connect() as db:
            rows = db.execute("SELECT e.id, lower(u.name) FROM experiments e JOIN users u ON u.name=e.owner "
                              "WHERE u.read_public=0")
            return {exp_id for exp_id, name in rows if name not in unlocked}

    def feedback_experiment_id(self, feedback_id):
        with self.connect() as db:
            row = db.execute("SELECT exp_id FROM feedback WHERE id=?", (feedback_id,)).fetchone()
        return row[0] if row else ""

    def list_feedback(self, status: str | None = None) -> dict[str, Any]:
        with self.connect() as db:
            if status in {"open", "resolved"}:
                rows = db.execute(
                    "SELECT * FROM feedback WHERE status=? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM feedback ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END, id DESC"
                ).fetchall()
            open_count = int(
                db.execute("SELECT COUNT(*) FROM feedback WHERE status='open'").fetchone()[0]
            )
            total_count = int(
                db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            )
        return {
            "items": [self._feedback_row_to_dict(r) for r in rows],
            "open_count": open_count,
            "total_count": total_count,
        }

    def create_feedback(
        self,
        *,
        author: str = "",
        category: str = "feature",
        message: str = "",
        exp_id: str = "",
        exp_name: str = "",
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ValueError("Please write a short feedback message")
        clean_msg = clean_msg[:4000]
        clean_author = str(author or "").strip()[:80] or "Lab member"
        clean_cat = str(category or "feature").strip().lower()
        if clean_cat not in self._VALID_FEEDBACK_CATEGORIES:
            raise ValueError(
                f"Invalid feedback category {clean_cat!r} "
                f"(choose from {', '.join(self._VALID_FEEDBACK_CATEGORIES)})"
            )
        clean_exp_id = str(exp_id or "").strip()[:120]
        clean_exp_name = str(exp_name or "").strip()[:160]
        if clean_exp_id and not clean_exp_name:
            exp = self.get_experiment(clean_exp_id, include_live_reviews=False)
            if exp is not None:
                clean_exp_name = str(exp.get("name") or "")
        safe_ctx: dict[str, Any] = {}
        if isinstance(context, dict):
            for k in ("pos", "frame", "founder_id", "page", "url"):
                if k in context and context[k] not in (None, ""):
                    safe_ctx[k] = str(context[k])[:240]
        now = utc()
        with self.connect() as db:
            cur = db.execute(
                """
                INSERT INTO feedback (
                    created_at, updated_at, author, category, message,
                    exp_id, exp_name, context_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open')
                """,
                (
                    now,
                    now,
                    clean_author,
                    clean_cat,
                    clean_msg,
                    clean_exp_id,
                    clean_exp_name,
                    json.dumps(safe_ctx),
                ),
            )
            fid = int(cur.lastrowid)
            row = db.execute("SELECT * FROM feedback WHERE id=?", (fid,)).fetchone()
        self._sync_feedback_markdown()
        return self._feedback_row_to_dict(row)

    def update_feedback(self, feedback_id: int, *, status: str) -> dict[str, Any]:
        clean_status = str(status or "").strip().lower()
        if clean_status not in {"open", "resolved"}:
            raise ValueError("status must be 'open' or 'resolved'")
        now = utc()
        with self.connect() as db:
            cur = db.execute(
                "UPDATE feedback SET status=?, updated_at=? WHERE id=?",
                (clean_status, now, int(feedback_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown feedback item: {feedback_id}")
            row = db.execute("SELECT * FROM feedback WHERE id=?", (int(feedback_id),)).fetchone()
        self._sync_feedback_markdown()
        return self._feedback_row_to_dict(row)

    def delete_feedback(self, feedback_id: int) -> bool:
        with self.connect() as db:
            cur = db.execute("DELETE FROM feedback WHERE id=?", (int(feedback_id),))
            deleted = cur.rowcount > 0
        if deleted:
            self._sync_feedback_markdown()
        return deleted

