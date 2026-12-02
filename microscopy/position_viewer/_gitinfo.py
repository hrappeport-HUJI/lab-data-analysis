"""Read a checkout's branch and commit from ``.git`` files without running ``git``.

Running ``git`` inside a checkout another account controls executes that checkout's
``.git/config`` hooks (for example ``core.fsmonitor``), so the Hub only reads files.
"""

from __future__ import annotations

from pathlib import Path
import re

_SHA_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_MAX_SMALL_FILE = 64 * 1024
_MAX_PACKED_REFS = 8 * 1024 * 1024


def _read_small(path: Path, limit: int = _MAX_SMALL_FILE) -> str:
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path} is unexpectedly large")
    return data.decode("utf-8", errors="replace")


def git_dir(checkout: str | Path) -> Path | None:
    """Return the git directory of a checkout (``.git/`` or the target of a ``.git`` file)."""
    dot = Path(checkout) / ".git"
    try:
        if dot.is_dir():
            return dot
        if dot.is_file():
            text = _read_small(dot).strip()
            if text.startswith("gitdir:"):
                target = Path(text[len("gitdir:"):].strip())
                if not target.is_absolute():
                    target = dot.parent / target
                return target.resolve() if target.is_dir() else None
    except (OSError, ValueError):
        return None
    return None


def _common_dir(gdir: Path) -> Path:
    """Worktrees keep shared refs in the directory named by ``commondir``."""
    try:
        text = _read_small(gdir / "commondir").strip()
    except (OSError, ValueError):
        return gdir
    if not text:
        return gdir
    common = Path(text)
    if not common.is_absolute():
        common = gdir / common
    return common.resolve() if common.is_dir() else gdir


def _safe_ref(ref: str) -> bool:
    parts = ref.split("/")
    return (
        ref.startswith("refs/")
        and all(part and part not in {".", ".."} for part in parts)
        and not any(ch in ref for ch in "\\:\x00")
    )


def _loose_ref(directory: Path, ref: str) -> str | None:
    try:
        value = _read_small(directory.joinpath(*ref.split("/"))).strip()
    except (OSError, ValueError):
        return None
    return value if _SHA_RE.fullmatch(value) else None


def _packed_ref(directory: Path, ref: str) -> str | None:
    try:
        text = _read_small(directory / "packed-refs", _MAX_PACKED_REFS)
    except (OSError, ValueError):
        return None
    for line in text.splitlines():
        if not line or line[0] in "#^":
            continue
        sha, _, name = line.partition(" ")
        if name.strip() == ref and _SHA_RE.fullmatch(sha):
            return sha
    return None


def resolve_ref(gdir: Path, ref: str) -> str | None:
    """Resolve ``refs/...`` through loose refs (worktree, then common) and packed-refs."""
    if not _safe_ref(ref):
        return None
    common = _common_dir(gdir)
    for directory in dict.fromkeys((gdir, common)):
        sha = _loose_ref(directory, ref)
        if sha:
            return sha
    for directory in dict.fromkeys((common, gdir)):
        sha = _packed_ref(directory, ref)
        if sha:
            return sha
    return None


def git_head_info(checkout: str | Path, *, short: int = 7) -> dict[str, str]:
    """Return ``{"branch": ..., "commit": ...}``; empty strings when unknown.

    A detached HEAD reports ``branch="HEAD"`` like ``git rev-parse --abbrev-ref HEAD``.
    """
    gdir = git_dir(checkout)
    if gdir is None:
        return {"branch": "", "commit": ""}
    try:
        head = _read_small(gdir / "HEAD").strip()
    except (OSError, ValueError):
        return {"branch": "", "commit": ""}
    if head.startswith("ref:"):
        ref = head[len("ref:"):].strip()
        branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        sha = resolve_ref(gdir, ref) or ""
        if not _safe_ref(ref):
            branch = ""
    elif _SHA_RE.fullmatch(head):
        branch, sha = "HEAD", head
    else:
        branch, sha = "", ""
    return {"branch": branch, "commit": sha[:short] if sha else ""}
