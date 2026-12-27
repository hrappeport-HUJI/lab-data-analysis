"""Save / load sessions atomically, with the image path stored relative."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Union

from bacounter.io import file_sha256
from bacounter.model import Session

PathLike = Union[str, Path]
SESSION_NAME = "session.json"


def atomic_write_text(path: PathLike, text: str) -> Path:
    """Write via a temp file in the same folder + ``os.replace`` (no torn files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _relative(image_path: str, session_dir: Path) -> str:
    try:
        rel = os.path.relpath(Path(image_path).resolve(), session_dir.resolve())
    except ValueError:  # different drive on Windows
        return str(Path(image_path).resolve())
    return Path(rel).as_posix()


def save_session(session: Session, path: PathLike) -> Path:
    path = Path(path)
    session.modified = time.time()
    data = session.to_dict()
    scan_path = session.scan.path
    if scan_path and Path(scan_path).is_absolute():
        data["scan"]["path"] = _relative(scan_path, path.parent)
    return atomic_write_text(path, json.dumps(data, indent=1))


def load_session(path: PathLike) -> Session:
    path = Path(path)
    session = Session.from_dict(json.loads(path.read_text(encoding="utf-8")))
    resolved = resolve_image_path(session, path)
    if resolved is not None:
        session.scan.path = str(resolved)
    return session


def resolve_image_path(session: Session, session_path: PathLike) -> Optional[Path]:
    raw = session.scan.path
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (Path(session_path).parent / p).resolve()


def check_image_integrity(session: Session) -> str:
    """``ok`` | ``missing`` | ``changed`` for the session's (resolved) image."""
    p = Path(session.scan.path)
    if not p.is_file():
        return "missing"
    if session.scan.sha256 and file_sha256(p) != session.scan.sha256:
        return "changed"
    return "ok"
