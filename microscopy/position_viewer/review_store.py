"""Standalone SQLite review store for Position Viewer caches without a full Project."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import resources
import json
from pathlib import Path
import sqlite3

from ..review import _normalize_event_metadata
from ..storage import Conflict, utc
from ._format import component

CANONICAL_TO_VIEWER_DECISION = {
    "division": "divided",
    "lost": "unresolved",
    "ghost_lysis": "unresolved",
    "exclude": "excluded",
    "no_division": "not_grown",
    "not_assessed": "not_assessed",
}


def cache_fingerprint(cache_dirs, positions_file=None):
    """Identify the effective tracking inputs, independent of their absolute paths.

    Match viewer/report precedence for overlapping roots. Legacy caches without a
    cache ID are identified by their tracking metadata, including the run, manifest,
    frame map and founder records. Ignore presentation labels and derived indexes.
    """
    roots = [Path(d) for d in cache_dirs]
    if not roots:
        raise ValueError("A cache directory is required")
    index = Path(positions_file) if positions_file is not None else roots[0] / "positions.json"
    if positions_file is not None or index.is_file():
        positions = {component(str(p["pos"])) for p in json.loads(index.read_bytes())}
    else:
        positions = {p.name for root in roots if root.is_dir() for p in root.iterdir() if p.is_dir()}
    identity = sha256()
    found = False
    for pos in sorted(positions):
        for root in roots:
            path = root / pos / "tracking.json"
            if not path.is_file():
                continue
            meta = json.loads(path.read_bytes())
            for key in ("condition", "strain", "label"):
                meta.pop(key, None)
            manifest = root / "cache_manifest.json"
            record = (pos, json.loads(manifest.read_bytes()) if manifest.is_file() else None, meta)
            identity.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
            found = True
            break
    if not found:
        raise ValueError("Cannot fingerprint a cache without tracking metadata")
    return "v1:" + identity.hexdigest()


def ensure_proposal_schema(db):
    """Install the optional proposal tables without committing a caller's work."""
    if db.in_transaction:
        raise ValueError("Install the proposal schema outside a transaction")
    if sqlite3.sqlite_version_info < (3, 38):
        raise ValueError("Machine proposals require SQLite 3.38 or newer")
    try:
        db.execute("SELECT json_valid('{}'), json_type('[]'), json_array_length('[]')").fetchone()
    except sqlite3.OperationalError as exc:
        raise ValueError("Machine proposals require SQLite JSON support") from exc
    sql = resources.files(__package__).joinpath("proposal_store_schema.sql").read_text(encoding="utf-8")
    try:
        db.executescript(sql)
    except sqlite3.Error:
        db.rollback()
        raise


class StandaloneReviewStore:
    """Append-only audited SQLite review store keyed by (pos, founder_id).

    Shares the exact operation vocabulary (decisions, failure_tags, primary_tag,
    doublet_override, pi_override, note, exclude_reason, actor, optimistic
    concurrency via integer revisions) with :class:`microscopy.storage.Project`.
    """

    @classmethod
    def for_cache(cls, path, cache_dirs, positions_file=None):
        roots = tuple(Path(d).resolve() for d in cache_dirs)
        index = Path(positions_file).resolve() if positions_file is not None else None
        store = cls(path, cache_fingerprint=cache_fingerprint(roots, index))
        store.cache_sources = (roots, index)
        return store

    def __init__(self, path, *, cache_fingerprint=None):
        """Bind a cache once. A bare path remains usable for history and hub counts."""
        self._proposal_schema_ready = False
        self.cache_sources = None
        self.cache_fingerprint = cache_fingerprint
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            if cache_fingerprint is not None:
                if not isinstance(cache_fingerprint, str) or not cache_fingerprint.strip():
                    raise ValueError("A nonempty cache fingerprint is required")
                # Serialize concurrent first opens, including adoption of an unstamped
                # legacy database. Never change the binding, even after a clear_event.
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS cache_identity ("
                    "singleton INTEGER PRIMARY KEY CHECK (singleton = 1), cache_fingerprint TEXT NOT NULL)"
                )
                db.execute("INSERT OR IGNORE INTO cache_identity VALUES (1, ?)", (cache_fingerprint,))
                stored = db.execute("SELECT cache_fingerprint FROM cache_identity WHERE singleton=1").fetchone()
                if stored[0] != cache_fingerprint:
                    raise ValueError(
                        f"Cache fingerprint mismatch for {self.path}. "
                        "Use the original tracking cache or a separate reviews database for this run."
                    )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS revisions (
                revision INTEGER PRIMARY KEY AUTOINCREMENT,
                pos TEXT NOT NULL,
                founder_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS current_reviews (
                pos TEXT NOT NULL,
                founder_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                revision INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (pos, founder_id)
            )
            """
        )
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def proposal_connection(self):
        if self.cache_sources is None:
            raise ValueError("Machine proposals require StandaloneReviewStore.for_cache")
        with self.connect() as db:
            if not self._proposal_schema_ready:
                ensure_proposal_schema(db)
                self._proposal_schema_ready = True
            db.row_factory = sqlite3.Row
            yield db

    def revision(self):
        with self.connect() as db:
            row = db.execute("SELECT COALESCE(MAX(revision), 0) FROM revisions").fetchone()
        return int(row[0]) if row else 0

    def count(self):
        """Fast count of currently reviewed founders without deserializing payloads."""
        with self.connect() as db:
            row = db.execute("SELECT COUNT(*) FROM current_reviews").fetchone()
        return int(row[0]) if row else 0

    def snapshot(self):
        """Return (revision, {(pos, founder_id): operation_dict}) from one consistent snapshot."""
        with self.connect() as db:
            db.execute("BEGIN")
            rev_row = db.execute("SELECT COALESCE(MAX(revision), 0) FROM revisions").fetchone()
            rev = int(rev_row[0]) if rev_row else 0
            rows = db.execute(
                "SELECT pos, founder_id, operation FROM current_reviews"
            ).fetchall()
        by_key = {(str(pos), str(fid)): json.loads(op) for pos, fid, op in rows}
        return rev, by_key

    def history(self, *, pos=None, founder_id=None):
        """Return chronological list of saved review revisions."""
        clauses, params = [], []
        if pos is not None:
            clauses.append("pos=?")
            params.append(str(pos))
        if founder_id is not None:
            clauses.append("founder_id=?")
            params.append(str(founder_id))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as db:
            rows = db.execute(
                f"SELECT revision, pos, founder_id, operation, created_at FROM revisions{where} ORDER BY revision ASC",
                params,
            ).fetchall()
        return [
            {
                "revision": int(r[0]),
                "pos": str(r[1]),
                "founder_id": str(r[2]),
                "operation": json.loads(r[3]),
                "created_at": r[4],
            }
            for r in rows
        ]

    def save(self, pos, founder_id, operation, expected_revision):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._save_in_transaction(db, pos, founder_id, operation, expected_revision)

    def _save_in_transaction(self, db, pos, founder_id, operation, expected_revision):
        if not db.in_transaction:
            raise ValueError("Saving a review requires an active transaction")
        pos = str(pos)
        founder_id = str(founder_id)
        if not pos or not founder_id:
            raise ValueError("pos and founder_id are required")
        kind = operation.get("type")
        if kind not in {"set_event", "clear_event"}:
            raise ValueError("Standalone review store supports 'set_event' and 'clear_event'")
        if kind == "set_event":
            decision = operation.get("decision")
            if decision not in {"division", "lost", "no_division", "exclude"}:
                raise ValueError(f"Unsupported review decision: {decision!r}")
            if decision == "no_division" and operation.get("full_window_verified") is not True:
                raise ValueError("Confirm identity throughout the recording for a no-division decision")
        clean = _normalize_event_metadata(operation)

        encoded = json.dumps(clean, separators=(",", ":"), allow_nan=False)
        now = utc()
        row = db.execute("SELECT COALESCE(MAX(revision), 0) FROM revisions").fetchone()
        current_rev = int(row[0]) if row else 0
        if type(expected_revision) is not int or expected_revision != current_rev:
            raise Conflict("Reviews changed in another tab. Reload before saving.")
        if kind == "clear_event":
            existing = db.execute(
                "SELECT 1 FROM current_reviews WHERE pos=? AND founder_id=?",
                (pos, founder_id),
            ).fetchone()
            if existing is None:
                raise ValueError("This founder has no saved review to revert")
        cur = db.execute(
            "INSERT INTO revisions (pos, founder_id, operation, created_at) VALUES (?,?,?,?)",
            (pos, founder_id, encoded, now),
        )
        new_rev = int(cur.lastrowid)
        if kind == "clear_event":
            db.execute(
                "DELETE FROM current_reviews WHERE pos=? AND founder_id=?",
                (pos, founder_id),
            )
        else:
            db.execute(
                """
                INSERT INTO current_reviews (pos, founder_id, operation, revision, updated_at)
                VALUES (?,?,?,?,?)
                ON CONFLICT(pos, founder_id) DO UPDATE SET
                    operation=excluded.operation,
                    revision=excluded.revision,
                    updated_at=excluded.updated_at
                """,
                (pos, founder_id, encoded, new_rev, now),
            )
        return new_rev


def apply_standalone_review(rec, op, frames=None, *, n_frames=None):
    """Merge a standalone review operation onto a tracking.json founder record."""
    merged = dict(rec)
    raw_dec = rec.get("decision")
    merged["raw_decision"] = raw_dec
    merged["raw_division_frame"] = rec.get("raw_division_frame", rec.get("division_frame"))
    merged["raw_last_single_frame"] = rec.get("last_single_frame")
    merged["raw_last_valid_frame"] = rec.get("last_valid_frame")
    merged["raw_event_frame"] = rec.get("event_frame")
    merged["raw_is_doublet"] = bool(rec.get("is_doublet"))
    merged["raw_pi_status"] = rec.get("pi_status")

    if op is None:
        merged["reviewed"] = False
        return merged

    frame_to_idx = (
        {int(frame): idx for idx, frame in enumerate(frames)}
        if isinstance(frames, list)
        else None
    )

    def to_idx(frame_val):
        if frame_val is None:
            return None
        if frame_to_idx is None:
            return int(frame_val)
        return frame_to_idx.get(int(frame_val), int(frame_val))

    eff_dec = CANONICAL_TO_VIEWER_DECISION.get(op["decision"], op["decision"])
    merged["decision"] = eff_dec
    merged["reviewed"] = True
    if eff_dec == "divided":
        lo = to_idx(op.get("lower_frame"))
        up = to_idx(op.get("upper_frame"))
        merged["last_single_frame"] = lo
        merged["division_frame"] = up
        merged["event_frame"] = up
    elif eff_dec == "unresolved":
        lo = to_idx(op.get("lower_frame"))
        up = to_idx(op.get("upper_frame"))
        merged["last_single_frame"] = None
        merged["division_frame"] = None
        merged["last_valid_frame"] = lo
        merged["event_frame"] = up if up is not None else lo
    elif eff_dec == "not_grown":
        merged["last_single_frame"] = None
        merged["division_frame"] = None
        count = len(frames) if isinstance(frames, list) else n_frames
        if count and op.get("full_window_verified") is True:
            merged["last_valid_frame"] = count - 1
        merged["event_frame"] = merged.get("last_valid_frame")
    elif eff_dec == "excluded":
        merged["last_single_frame"] = None
        merged["division_frame"] = None
        merged["event_frame"] = merged.get("baseline_frame", 0)

    if op.get("exclude_reason"):
        merged["exclude_reason"] = op["exclude_reason"]
        merged["reason"] = op["exclude_reason"]
    if op.get("note"):
        merged["note"] = op["note"]
    if op.get("confidence"):
        merged["confidence"] = op["confidence"]
    if op.get("doublet_override") is not None:
        merged["is_doublet"] = bool(op["doublet_override"])
    merged["doublet_override"] = op.get("doublet_override")
    if op.get("pi_override") is not None:
        merged["pi_override"] = op["pi_override"]
        merged["pi_status"] = (
            "probably_dead" if op["pi_override"] == "positive" else op["pi_override"]
        )
    merged["failure_tags"] = list(op.get("failure_tags") or [])
    merged["primary_tag"] = op.get("primary_tag")
    merged["review_actor"] = op.get("actor", "")
    merged["review_source"] = op.get("source_viewer", "")
    return merged
