"""Where the shared lab PC keeps the Hub, member workspaces and Python environments.

Everything lives under one root on the SSD, ``D:\\NQBLabHub`` (set ``NQB_LAB_ROOT`` to move
it). ``E:\\microscopy`` and ``D:\\microscopy`` are the layouts before 2026-12-05 and are still
searched so old checkouts and saved paths keep working.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

LAB_ROOT_ENV = "NQB_LAB_ROOT"
DEFAULT_LAB_ROOT = Path(r"D:\NQBLabHub")
LEGACY_LAB_ROOTS = (Path(r"D:\microscopy"), Path(r"E:\microscopy"))


def lab_root() -> Path:
    """Return the configured lab root (it may not exist, e.g. on a laptop)."""
    value = os.environ.get(LAB_ROOT_ENV, "").strip()
    return Path(value) if value else DEFAULT_LAB_ROOT


def lab_roots() -> list[Path]:
    """Return the lab root followed by the legacy roots, without duplicates."""
    out: list[Path] = []
    for root in (lab_root(), *LEGACY_LAB_ROOTS):
        if root not in out:
            out.append(root)
    return out


def shared_env_python(env_name: str) -> str | None:
    """Return the interpreter of a shared environment such as ``env-gpu``.

    Prefers the sibling of the running environment, so a Hub started from
    ``<root>\\env`` dispatches to ``<root>\\env-gpu``, then the lab roots in order.
    """
    roots = [Path(sys.prefix).parent, *lab_roots()]
    seen: set[Path] = set()
    for root in roots:
        env_dir = root / env_name
        if env_dir in seen:
            continue
        seen.add(env_dir)
        for cand in (env_dir / "Scripts" / "python.exe", env_dir / "bin" / "python"):
            if cand.is_file():
                return str(cand)
    return None
