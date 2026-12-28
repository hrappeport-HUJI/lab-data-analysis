"""Portable, versioned project storage. Raw acquisitions are never written."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import sqlite3
import tempfile
import time
import uuid
from contextlib import contextmanager
from .system import physical_ram_bytes


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check_loadable(path, expansion=6, fraction=0.6):
    """Refuse to parse a JSON file whose in-memory size would starve this computer.

    Python objects take several times the JSON size; a 5.9 GB run.json once exhausted a 16 GB Mac.
    """
    size = Path(path).stat().st_size
    ram = physical_ram_bytes()
    if size * expansion > ram * fraction:
        raise MemoryError(
            f"{Path(path).name} is {size / 2**30:.1f} GB; loading it needs about "
            f"{size * expansion / 2**30:.0f} GB of memory and this computer has {ram / 2**30:.0f} GB. "
            "Re-run with the colony event mode (which stores only founder colonies) or compact it."
        )


@contextmanager
def atomic_path(path):
    """Publish a closed sibling file only after its writer succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".write-", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        # On Windows, a concurrent progress reader (or virus scanner) can briefly
        # hold the destination without delete sharing. Preserve atomic publication,
        # but allow that reader to close before treating the write as a failure.
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value, *, indent=2):
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=indent, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


class Conflict(ValueError):
    """Another reviewer saved a newer revision."""


RAW_ROOT_OVERRIDE = "raw_root_override.json"


def locate_image(root, relative):
    """Absolute path of a manifest image under ``root``, on any operating system.

    Projects created on Windows by earlier versions store backslashes. The manifest is protected by its
    digest, so those paths are translated here, on reading, and the file is left as it is.
    """
    root = Path(root).resolve()  # the acquisition folder itself may be a symlink (data moved, link left)
    path = (root / relative).resolve()
    if "\\" in relative and not path.exists():
        path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image path outside acquisition")
    return path


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()
        from .config import validate

        self.config = validate(read_json(self.root / "project.json"))
        if self.config.get("schema_version") != 1:
            raise ValueError("Unsupported project schema")
        self.manifest = read_json(self.root / "manifest.json")
        if digest(self.manifest) != self.config["manifest_digest"]:
            raise ValueError("Image manifest changed; import a new project")
        self.raw = self._raw_root()
        self.frames = {(r["field"], r["frame"], r["channel"]): r for r in self.manifest}

    def _raw_root(self):
        """The recorded override if that folder exists on this computer, else the folder used at import."""
        path = self.root / RAW_ROOT_OVERRIDE
        if path.is_file():
            override = Path(read_json(path)["raw_root"])
            if override.is_dir():
                return override
        return Path(self.config["raw_root"])

    def set_raw_root(self, folder):
        """Record where the raw images are now, for a project moved to another computer or disk.

        project.json and manifest.json stay unchanged. Every image is still checked against its imported
        SHA-256 when it is read, so a wrong folder cannot supply different data. Images may be missing
        (a partial copy); the returned count says how many.
        """
        folder = Path(folder).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Raw folder not found: {folder}")
        if self.root == folder or self.root.is_relative_to(folder):
            raise ValueError("Project outputs must be outside the raw acquisition folder")
        found = [r for r in self.manifest if locate_image(folder, r["path"]).is_file()]
        if not found:
            raise ValueError(f"None of the {len(self.manifest)} images of this project are in {folder}")
        first = locate_image(folder, found[0]["path"])
        if file_digest(first) != found[0]["sha256"]:
            raise ValueError(f"{first} differs from the imported image; this is another acquisition")
        record = {
            "schema_version": 1,
            "raw_root": str(folder),
            "imported_raw_root": self.config["raw_root"],
            "created_at": utc(),
        }
        write_json(self.root / RAW_ROOT_OVERRIDE, record)
        self.raw = folder
        return {**record, "images_found": len(found), "images_missing": len(self.manifest) - len(found)}

    def image_path(self, record):
        path = locate_image(self.raw, record["path"])
        if not path.is_file() and not self.raw.is_dir():
            raise FileNotFoundError(
                f"Raw folder not found: {self.raw}. If the images are elsewhere on this computer, run: "
                "lab-microscopy set-raw-root PROJECT FOLDER"
            )
        return path

    def resolve(self, relative):
        p = (self.root / relative).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Path outside project")
        return p

    def run_path(self, run_id):
        if (
            not isinstance(run_id, str)
            or not run_id
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in run_id)
        ):
            raise ValueError("Invalid run ID")
        return self.root / "runs" / run_id

    def load_run(self, run_id):
        path = self.run_path(run_id) / "run.json"
        check_loadable(path)
        run = read_json(path)
        if run["manifest_digest"] != self.config["manifest_digest"]:
            raise ValueError("Run belongs to another image manifest")
        if run["config"]["structure_channel"] != self.config["structure_channel"]:
            raise ValueError("Structure channel changed; initialize a new project")
        return run

    def latest_run(self):
        return read_json(self.root / "latest_run.json")["run_id"]

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "reviews.sqlite", timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS revisions (run_id TEXT, revision INTEGER, state TEXT NOT NULL, operation TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(run_id,revision))"
        )
        try:
            with db:
                yield db
        finally:
            db.close()

    def review(self, run_id):
        self.load_run(run_id)
        with self.connect() as db:
            row = db.execute(
                "SELECT revision,state FROM revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        return (
            {"revision": row[0], "operations": json.loads(row[1])}
            if row
            else {"revision": 0, "operations": []}
        )

    def save_review(self, run_id, operation, expected_revision, validate):
        # SQLite serializes writers across processes, not merely across threads.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision,state FROM revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            revision, operations = (row[0], json.loads(row[1])) if row else (0, [])
            if type(expected_revision) is not int or expected_revision != revision:
                raise Conflict("Reviews changed in another tab. Reload before saving.")
            if operation.get("type") == "undo":
                if not operations:
                    raise ValueError("Nothing to undo")
                operations = operations[:-1]
            elif operation.get("type") == "import":
                imported = operation["review"]
                if (
                    imported.get("run_id") != run_id
                    or imported.get("manifest_digest") != self.config["manifest_digest"]
                ):
                    raise ValueError(
                        "Review import belongs to another run or acquisition"
                    )
                operations = imported["operations"]
            else:
                operations = operations + [operation]
            validate(operations)
            db.execute(
                "INSERT INTO revisions VALUES (?,?,?,?,?)",
                (
                    run_id,
                    revision + 1,
                    json.dumps(operations, allow_nan=False),
                    json.dumps(operation, allow_nan=False),
                    utc(),
                ),
            )
        return {"revision": revision + 1, "operations": operations}

    def export_review(self, run_id):
        return {
            "schema_version": 1,
            "run_id": run_id,
            "manifest_digest": self.config["manifest_digest"],
            **self.review(run_id),
        }

    def new_id(self, prefix):
        return prefix + "-" + uuid.uuid4().hex[:12]
