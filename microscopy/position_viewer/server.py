"""Serve Position Viewer caches and optional multi-experiment Lab Hub over HTTP/1.1."""

import base64
import binascii
import subprocess
import sys
from html import escape
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import getpass
import hashlib
import hmac
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import threading
import time
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

import numpy as np

from ..events import summarize
from ..review import FAILURE_TAGS, PI_OVERRIDES, materialize
from ..storage import Conflict, Project
from ..system import physical_ram_bytes
from ..workbench.server import access_key, local_addresses
from ._format import (
    LEVELS, NATIVE, PIXEL_DTYPE, box_resize, channel_name, component,
    natural_key, overview_pixels, overview_shape,
)
from .explorer import _position_focus, build_explorer_bundle, export_founders_csv
from .hub import HubManager, _slugify, browse_directories, fold_name
from .proposals import adjudicate_proposal, list_proposals
from .review_store import CANONICAL_TO_VIEWER_DECISION, StandaloneReviewStore, apply_standalone_review

WEB = Path(__file__).parent / "web"
LOOPBACK = {"127.0.0.1", "localhost"}
COOKIE = "rawview_v2"
PLOTLY_CDN = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"
STATIC = {
    "/": ("position.html", "text/html"),
    "/position": ("position.html", "text/html"),
    "/position.js": ("position.js", "application/javascript"),
    "/position.css": ("position.css", "text/css"),
}
DATA_PREFIX = "/position-data/"
DATA_ROUTES = {"list", "meta", "a", "u", "hist", "overview", "zoom", "explorer", "export.csv"}
MAX_REVIEW_BODY_BYTES = 64 * 1024
MAX_HUB_BODY_BYTES = 2 * 1024 * 1024
MAX_MOUNTED_EXPERIMENTS = 4
RAM_PRELOAD_MIN_BYTES = 32 * 2**30
RAM_EAGER_PRELOAD_MAX_BYTES = 32 * 2**20
RAM_PRELOAD_MAX_FILE_BYTES = 2 * 2**30
_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
UNLOCK_COOKIE_TTL_S = 12 * 3600
UNLOCK_COOKIE_VERSION = 2
UNLOCK_MAX_FAILURES = 5
UNLOCK_FAILURE_WINDOW_S = 60.0
EXPLORER_MODES = frozenset({"adjudicated", "raw", "reviewed_only"})
FORK_EXPLORER_TIMEOUT_S = 120
# Each fork Explorer request starts a Python process; bound how many run at once.
_FORK_EXPLORER_SLOTS = threading.BoundedSemaphore(2)

_VIEWER_TO_CANONICAL_DECISION = {
    "division": "division",
    "divided": "division",
    "lost": "lost",
    "loss": "lost",
    "ghost_lysis": "lost",
    "unresolved": "lost",
    "no_division": "no_division",
    "no division": "no_division",
    "not_grown": "no_division",
    "exclude": "exclude",
    "exclusion": "exclude",
    "excluded": "exclude",
}


class _BoundedCache:
    """Thread-safe LRU cache with per-key single-flight loading and optional miss skipping."""

    def __init__(self, maxsize):
        self.maxsize = max(1, int(maxsize))
        self._data = OrderedDict()
        self._guard = threading.Lock()
        self._inflight = {}

    def get_or_load(self, key, loader, *, cache_if=None):
        with self._guard:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            lock = self._inflight.get(key)
            if lock is None:
                lock = threading.Lock()
                self._inflight[key] = lock
        with lock:
            with self._guard:
                if key in self._data:
                    self._data.move_to_end(key)
                    return self._data[key]
            try:
                value = loader()
            finally:
                with self._guard:
                    if self._inflight.get(key) is lock:
                        del self._inflight[key]
            if cache_if is None or cache_if(value):
                with self._guard:
                    self._data[key] = value
                    self._data.move_to_end(key)
                    while len(self._data) > self.maxsize:
                        self._data.popitem(last=False)
            return value

    def set_if_present(self, key, value):
        with self._guard:
            if key in self._data:
                self._data[key] = value
                self._data.move_to_end(key)
                return True
            return False

    def invalidate(self, key=None):
        with self._guard:
            if key is None:
                self._data.clear()
            else:
                self._data.pop(key, None)

    def cache_clear(self):
        self.invalidate()


@lru_cache(maxsize=1)
def _find_plotly_js():
    try:
        import plotly
        bundled = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if bundled.is_file():
            return bundled
    except Exception:
        pass
    cached = Path.home() / ".cache" / "data-viewer" / "plotly-2.27.0.min.js"
    if cached.is_file():
        return cached
    return None


_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
_POP_COUNTS = {
    k: _BITS.reshape(256, 8 // k, k).sum(axis=2, dtype=np.uint8)
    for k in (2, 4)
}


def _overview_mask(bits, height, width, shape):
    if (height, width) == (2048, 2048) and shape in {(512, 512), (1024, 1024)}:
        n = shape[0]
        k = 2048 // n
        count = _POP_COUNTS[k][bits].reshape(n, k, n).sum(axis=1, dtype=np.uint8)
        return (count >= k * k // 2).astype(np.uint8)
    mask = np.unpackbits(bits, axis=-1, count=width)
    if mask.shape == shape:
        return mask
    return (box_resize(mask, shape) >= 0.5).astype(np.uint8)


class PositionDataset:
    """Encapsulates caches, metadata, pixel stacks, and SQLite reviews for one experiment."""

    def __init__(
        self,
        cache_dirs,
        *,
        positions_file=None,
        metrics_csv=None,
        project_dir=None,
        run_id=None,
        reviews_db=None,
        preload_ram=None,
        experiment_name=None,
        hub_enabled=False,
    ):
        if project_dir is not None and reviews_db is not None:
            raise ValueError("Specify either --project-dir or --reviews-db, not both")
        self.cache_roots = tuple(Path(root).resolve() for root in cache_dirs)
        if not any(root.is_dir() for root in self.cache_roots):
            raise ValueError("Provide at least one existing cache directory")
        self.positions_file = Path(positions_file).resolve() if positions_file is not None else None
        self.metrics_csv = self._resolve_metrics_csv(metrics_csv)
        self.reviews_db_path = Path(reviews_db).resolve() if reviews_db is not None else None
        self.experiment_name = experiment_name
        self.hub_enabled = bool(hub_enabled)

        if preload_ram is None:
            self.preload_ram = physical_ram_bytes() >= RAM_PRELOAD_MIN_BYTES
        else:
            self.preload_ram = bool(preload_ram)

        # Thread-safe bounded caches with single-flight loading and no negative caching.
        self._pixel_path_cache = _BoundedCache(2048)
        self._stack_cache = _BoundedCache(16 if self.preload_ram else 128)
        self._position_base_cache = _BoundedCache(32)
        self._position_data_cache = _BoundedCache(32)
        self._overlay_cache = _BoundedCache(1024)
        self._explorer_cache = _BoundedCache(4)

        self._preload_lock = threading.Lock()
        self._preload_pending = set()
        self._preload_hits = set()
        self._preload_closed = False
        self._preload_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="pv-ram-preload")
            if self.preload_ram
            else None
        )

        self.positions = self._load_positions(positions_file)
        self.position_ids = {p["pos"] for p in self.positions}

        self.project = None
        self.run_id = None
        self.review_store = None
        self._review_lock = threading.Lock()
        self._review_state_cache = None  # (revision, payload)
        self._actor = self._default_actor()
        if project_dir is not None:
            self._bind_project(project_dir, run_id)
        elif reviews_db is not None:
            self.review_store = StandaloneReviewStore.for_cache(
                reviews_db, self.cache_roots, self.positions_file
            )

    @staticmethod
    def _default_actor():
        try:
            return getpass.getuser() or "reviewer"
        except Exception:
            return "reviewer"

    def close(self):
        with self._preload_lock:
            self._preload_closed = True
            self._preload_pending.clear()
            self._preload_hits.clear()
        if self._preload_executor is not None:
            self._preload_executor.shutdown(wait=False, cancel_futures=True)
        for cached in (
            self._pixel_path_cache,
            self._stack_cache,
            self._position_base_cache,
            self._position_data_cache,
            self._overlay_cache,
            self._explorer_cache,
        ):
            cached.cache_clear()

    def _bind_project(self, project_dir, run_id):
        project = Project(project_dir)
        resolved_run_id = run_id or project.latest_run()
        run = project.load_run(resolved_run_id)
        expected_digest = project.config["manifest_digest"]
        run_fields = set(run["fields"])
        run_founders_by_field = {}
        for founder in run["founders"]:
            run_founders_by_field.setdefault(str(founder["field"]), set()).add(founder["id"])
        for entry in self.positions:
            pos = entry["pos"]
            tracking_path = self.pixel_path(pos, "tracking.json")
            if tracking_path is None:
                continue
            tracking = json.loads(tracking_path.read_bytes())
            cache_run = tracking.get("run_id")
            if cache_run is not None and cache_run != resolved_run_id:
                raise ValueError(
                    f"Position {pos!r} cache belongs to run {cache_run!r}, expected {resolved_run_id!r}"
                )
            cache_digest = tracking.get("manifest_digest")
            if cache_digest is not None and cache_digest != expected_digest:
                raise ValueError(
                    f"Position {pos!r} cache manifest digest does not match project {project.root}"
                )
            if pos not in run_fields:
                raise ValueError(f"Position {pos!r} is not present in run {resolved_run_id!r}")
            known_ids = run_founders_by_field.get(pos, set())
            for rec in tracking.get("records") or ():
                fid = rec.get("founder_id")
                if fid is not None and known_ids and fid not in known_ids:
                    raise ValueError(
                        f"Position {pos!r} cache founder {fid!r} does not exist in run {resolved_run_id!r}"
                    )
        self.project = project
        self.run_id = resolved_run_id

    @property
    def review_enabled(self):
        return (self.project is not None and self.run_id is not None) or (self.review_store is not None)

    def _current_review_revision(self):
        if self.project is not None and self.run_id is not None:
            with self.project.connect() as db:
                row = db.execute(
                    "SELECT revision FROM revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                    (self.run_id,),
                ).fetchone()
            return int(row[0]) if row else 0
        if self.review_store is not None:
            return self.review_store.revision()
        return 0

    def _review_snapshot(self):
        """Return (revision, review_map) synchronized with SQLite."""
        if not self.review_enabled:
            return 0, {}
        revision = self._current_review_revision()
        with self._review_lock:
            if self._review_state_cache is not None and self._review_state_cache[0] == revision:
                return self._review_state_cache
            if self.project is not None:
                review = self.project.review(self.run_id)
                data = materialize(self.project, self.run_id, review["operations"])
                rows = summarize(self.project, data)
                by_id = {row["id"]: row for row in rows}
                state = (int(review["revision"]), by_id)
            else:
                state = self.review_store.snapshot()
            self._review_state_cache = state
            return state

    def _resolve_metrics_csv(self, metrics_csv):
        if metrics_csv is not None:
            path = Path(metrics_csv).resolve()
            if not path.is_file():
                raise ValueError(f"Metrics CSV not found: {path}")
            return path
        for root in self.cache_roots:
            candidate = root / "explorer_metrics.csv"
            if candidate.is_file():
                return candidate.resolve()
        return None

    def pixel_path(self, pos, filename):
        return self._pixel_path_cache.get_or_load(
            (pos, filename),
            lambda: self._pixel_path(pos, filename),
            cache_if=lambda value: value is not None,
        )

    def _pixel_path(self, pos, filename):
        for root in self.cache_roots:
            folder = root / pos
            path = folder / filename
            if path.is_file():
                resolved = folder.resolve()
                if resolved.is_relative_to(root) and path.resolve().is_relative_to(resolved):
                    return path
        return None

    def stack(self, path):
        path = Path(path)
        arr = self._stack_cache.get_or_load(path, lambda: self._load_stack(path))
        if self.preload_ram and isinstance(arr, np.memmap):
            self._maybe_schedule_ram_preload(path)
        return arr

    def _load_stack(self, path):
        if self.preload_ram:
            try:
                size = path.stat().st_size
            except OSError:
                size = RAM_EAGER_PRELOAD_MAX_BYTES + 1
            if size <= RAM_EAGER_PRELOAD_MAX_BYTES:
                arr = np.load(path, mmap_mode=None, allow_pickle=False)
                arr.setflags(write=False)
                return arr
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def _maybe_schedule_ram_preload(self, path):
        """Promote a memmap stack into RAM on its second access without blocking requests."""
        if self._preload_executor is None:
            return
        with self._preload_lock:
            if self._preload_closed or path in self._preload_pending:
                return
            if path not in self._preload_hits:
                self._preload_hits.add(path)
                return
            try:
                size = path.stat().st_size
            except OSError:
                return
            if size > RAM_PRELOAD_MAX_FILE_BYTES:
                return
            self._preload_pending.add(path)
        try:
            self._preload_executor.submit(self._warm_stack_ram, path)
        except RuntimeError:
            with self._preload_lock:
                self._preload_pending.discard(path)

    def _warm_stack_ram(self, path):
        try:
            with self._preload_lock:
                if self._preload_closed:
                    return
            arr = np.load(path, mmap_mode=None, allow_pickle=False)
            arr.setflags(write=False)
            with self._preload_lock:
                if not self._preload_closed:
                    self._stack_cache.set_if_present(path, arr)
        except Exception:
            pass
        finally:
            with self._preload_lock:
                self._preload_pending.discard(path)

    def overlay(self, pos, kind, frame):
        path = self.pixel_path(pos, f"{kind}-{frame}.json")
        if path is None:
            return b"{}" if kind == "a" else b"[]"
        return self._overlay_cache.get_or_load(path, path.read_bytes)

    def _load_positions(self, positions_file):
        default = self.cache_roots[0] / "positions.json"
        if positions_file is not None or default.is_file():
            path = Path(positions_file) if positions_file is not None else default
            entries = json.loads(path.read_bytes())
            if not isinstance(entries, list):
                raise ValueError("positions.json must contain a list of positions")
            candidates = [(component(str(p["pos"])), p) for p in entries]
        else:
            ids = {p.name for root in self.cache_roots if root.is_dir()
                   for p in root.iterdir() if p.is_dir()}
            candidates = [(pos, {}) for pos in sorted(ids, key=lambda pos: (natural_key(pos), pos))]
        ready = []
        seen = set()
        for pos, entry in candidates:
            tracking = self.pixel_path(pos, "tracking.json")
            if pos in seen or tracking is None or self.pixel_path(pos, "channels.json") is None:
                continue
            seen.add(pos)
            info = json.loads(tracking.read_bytes()) if not entry else {}
            item = {
                **{k: v for k, v in entry.items() if k not in {"pos", "strain", "label"}},
                "pos": pos,
                "strain": entry.get("strain", info.get("condition") or info.get("strain") or ""),
                "label": entry.get("label", info.get("label") or f"Pos {pos}"),
            }
            ready.append(item)
        return ready

    def _position_base(self, pos):
        return self._position_base_cache.get_or_load(pos, lambda: self._load_position_base(pos))

    def _load_position_base(self, pos):
        data = json.loads(self.pixel_path(pos, "tracking.json").read_bytes())
        channels = json.loads(self.pixel_path(pos, "channels.json").read_bytes())
        acquired = {
            channel_name(ch): {frame: i for i, frame in enumerate(frames)}
            for ch, frames in channels.items()
        }
        height, width = data.get("height"), data.get("width")
        if height is None or width is None:
            inferred = (NATIVE, NATIVE)
            for ch in channels:
                path = self.pixel_path(pos, f"{ch}-{NATIVE}.npy")
                if path is not None:
                    inferred = self.stack(path).shape[-2:]
                    break
            height = inferred[0] if height is None else height
            width = inferred[1] if width is None else width
        height, width = int(height), int(width)
        if min(height, width) < 1:
            raise ValueError("Invalid frame dimensions")
        n_frames = len(data["times"])
        anchors = None
        anchors_path = self.pixel_path(pos, "anchors.json")
        if anchors_path is not None:
            try:
                loaded_anchors = json.loads(anchors_path.read_bytes())
                if isinstance(loaded_anchors, list) and len(loaded_anchors) == n_frames:
                    anchors = loaded_anchors
            except Exception:
                anchors = None
        if anchors is None and isinstance(data.get("anchors"), list) and len(data["anchors"]) == n_frames:
            anchors = data["anchors"]
        if anchors is None:
            if n_frames > 16:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    raw_frames = list(pool.map(lambda fr: self.overlay(pos, "a", fr), range(n_frames)))
            else:
                raw_frames = [self.overlay(pos, "a", fr) for fr in range(n_frames)]
            previous = [[record["x"], record["y"]] for record in data["records"]]
            anchors = []
            for raw in raw_frames:
                for i, polys in json.loads(raw).items():
                    if polys and polys[0]:
                        previous[int(i)] = np.mean(polys[0], axis=0).round(1).tolist()
                anchors.append(previous.copy())
        extra_focus = {}
        if "defocused_frames" not in data:
            qc = _position_focus(pos, data, self.cache_roots)
            extra_focus["defocused_frames"] = qc["frames"]
            if "focus_scores" not in data and qc.get("focus_scores") is not None:
                extra_focus["focus_scores"] = qc["focus_scores"]
        return dict(data, anchors=anchors, channels=channels, height=height, width=width, **extra_focus), acquired

    def _apply_review_overlay(self, base_meta, revision, rows_by_id):
        frames = base_meta.get("frames")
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
            return frame_to_idx.get(int(frame_val))

        records = []
        for rec in base_meta["records"]:
            merged = dict(rec)
            fid = rec.get("founder_id")
            row = rows_by_id.get(fid)
            if row is not None:
                raw_dec = CANONICAL_TO_VIEWER_DECISION.get(row["raw_decision"], row["raw_decision"])
                eff_dec = CANONICAL_TO_VIEWER_DECISION.get(row["decision"], row["decision"])
                merged["raw_decision"] = raw_dec
                merged["raw_division_frame"] = rec.get(
                    "raw_division_frame", to_idx(row["raw_upper_frame"]) if raw_dec == "divided" else None
                )
                merged["raw_last_single_frame"] = (
                    to_idx(row["raw_lower_frame"]) if raw_dec == "divided" else None
                )
                merged["raw_last_valid_frame"] = rec.get("last_valid_frame")
                merged["raw_event_frame"] = rec.get("event_frame")
                merged["raw_is_doublet"] = bool(rec.get("is_doublet"))
                merged["raw_pi_status"] = rec.get("pi_status")

                merged["decision"] = eff_dec
                merged["reviewed"] = bool(row["reviewed"])
                # A structure-frame exclusion can invalidate an unreviewed automatic call.
                if row["reviewed"] or ("raw_division_frame" in rec and eff_dec != rec.get("decision")):
                    if eff_dec == "divided":
                        merged["last_single_frame"] = to_idx(row["lower_frame"])
                        merged["division_frame"] = to_idx(row["upper_frame"])
                        merged["event_frame"] = to_idx(row["upper_frame"])
                    elif eff_dec == "unresolved":
                        merged["last_single_frame"] = None
                        merged["division_frame"] = None
                        merged["last_valid_frame"] = to_idx(row["lower_frame"])
                        merged["event_frame"] = to_idx(row["upper_frame"])
                    elif eff_dec == "not_grown":
                        merged["last_single_frame"] = None
                        merged["division_frame"] = None
                        merged["last_valid_frame"] = to_idx(row["upper_frame"])
                        merged["event_frame"] = to_idx(row["upper_frame"])
                    elif eff_dec == "excluded":
                        merged["last_single_frame"] = None
                        merged["division_frame"] = None
                        merged["event_frame"] = merged.get("baseline_frame", 0)
                    if row.get("review_exclude_reason"):
                        merged["exclude_reason"] = row["review_exclude_reason"]
                        merged["reason"] = row["review_exclude_reason"]
                    if row.get("note"):
                        merged["note"] = row["note"]
                    if row.get("review_confidence"):
                        merged["confidence"] = row["review_confidence"]
                    if row.get("doublet_override") is not None:
                        merged["is_doublet"] = bool(row["doublet_override"])
                    merged["doublet_override"] = row.get("doublet_override")
                    if row.get("pi_override") is not None:
                        merged["pi_override"] = row["pi_override"]
                        merged["pi_status"] = (
                            "probably_dead"
                            if row["pi_override"] == "positive"
                            else row["pi_override"]
                        )
                    merged["failure_tags"] = list(row.get("failure_tags") or [])
                    merged["primary_tag"] = row.get("primary_tag")
                    merged["review_actor"] = row.get("review_actor", "")
                    merged["review_source"] = row.get("review_source", "")
            records.append(merged)

        return dict(
            base_meta,
            records=records,
            review_enabled=True,
            review_revision=revision,
            run_id=self.run_id,
            failure_tag_choices=list(FAILURE_TAGS),
            pi_override_choices=list(PI_OVERRIDES),
        )

    def _apply_standalone_overlay(self, pos, base_meta, revision, ops_by_key):
        frames = base_meta.get("frames")
        records = [
            apply_standalone_review(
                rec, ops_by_key.get((str(pos), str(rec.get("founder_id")))),
                frames=frames, n_frames=len(base_meta["times"]),
            )
            for rec in base_meta["records"]
        ]
        return dict(
            base_meta,
            records=records,
            review_enabled=True,
            review_revision=revision,
            run_id=None,
            failure_tag_choices=list(FAILURE_TAGS),
            pi_override_choices=list(PI_OVERRIDES),
        )

    def _attach_hub_meta(self, meta):
        extra = {}
        if self.hub_enabled:
            extra["hub_enabled"] = True
        if self.experiment_name:
            extra["experiment_name"] = self.experiment_name
        return dict(meta, **extra) if extra else meta

    def position_data(self, pos):
        revision = self._current_review_revision() if self.review_enabled else 0
        key = (pos, revision)
        return self._position_data_cache.get_or_load(
            key,
            lambda: self._build_position_data(pos, revision),
        )

    def _build_position_data(self, pos, expected_rev):
        base_meta, acquired = self._position_base(pos)
        if not self.review_enabled:
            return self._attach_hub_meta(base_meta), acquired
        revision, review_map = self._review_snapshot()
        if self.project is not None:
            merged = self._apply_review_overlay(base_meta, revision, review_map)
        else:
            merged = self._apply_standalone_overlay(pos, base_meta, revision, review_map)
        return self._attach_hub_meta(merged), acquired

    def explorer_bundle(self, review_mode="adjudicated"):
        if review_mode not in EXPLORER_MODES:
            raise ValueError("Invalid explorer mode")
        revision = self._current_review_revision() if self.review_enabled else 0
        return self._explorer_cache.get_or_load(
            (review_mode, revision),
            lambda: build_explorer_bundle(**self._explorer_arguments(review_mode, revision)),
        )

    @staticmethod
    def fork_explorer_signature(root):
        """Hash names, sizes and mtimes of a fork's viewer modules (a few stats, ~1 ms)."""
        digest = hashlib.sha256()
        for path in sorted((Path(root) / "microscopy/position_viewer").glob("*.py")):
            try:
                st = path.stat()
            except OSError:
                continue
            digest.update(f"{path.name}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
        return digest.hexdigest()[:16]

    def _tracking_with_focus(self, tracking_by_pos):
        """Add the parent's cached focus QC so a fork process never rescans Phase stacks."""
        out = {}
        for pos, tracking in tracking_by_pos.items():
            if isinstance(tracking, dict) and "defocused_frames" not in tracking:
                qc = _position_focus(pos, tracking, self.cache_roots)
                tracking = dict(tracking, defocused_frames=list(qc["frames"]))
                if "focus_scores" not in tracking and qc.get("focus_scores") is not None:
                    tracking["focus_scores"] = list(qc["focus_scores"])
            out[pos] = tracking
        return out

    def fork_explorer(self, source, mode, *, exp_id=None):
        if mode not in EXPLORER_MODES:
            raise ValueError("Invalid explorer mode")
        root = Path(source["path"])
        if not (root / "microscopy/position_viewer/explorer.py").is_file():
            raise FileNotFoundError(f"Fork has no Explorer module: {root}")
        revision = self._current_review_revision() if self.review_enabled else 0

        def load():
            args = self._explorer_arguments(mode, revision)
            args["tracking_by_pos"] = self._tracking_with_focus(args["tracking_by_pos"])
            # run_path reads source on every cache miss, including edits within the same second.
            program = """import contextlib, json, runpy, sys
with contextlib.redirect_stdout(sys.stderr):
    module = runpy.run_path('microscopy/position_viewer/explorer.py', run_name='microscopy.position_viewer.explorer')
    result = module['build_explorer_bundle'](**json.load(sys.stdin))
json.dump(result, sys.stdout, allow_nan=False)
"""
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
                       PYTHONIOENCODING="utf-8")
            if not _FORK_EXPLORER_SLOTS.acquire(timeout=FORK_EXPLORER_TIMEOUT_S):
                raise RuntimeError("Fork Explorer is busy with other requests; try again shortly")
            try:
                proc = subprocess.run([sys.executable, "-c", program], cwd=root, env=env, input=json.dumps(args),
                                      capture_output=True, encoding="utf-8", errors="replace",
                                      timeout=FORK_EXPLORER_TIMEOUT_S)
            finally:
                _FORK_EXPLORER_SLOTS.release()
            if proc.returncode:
                raise RuntimeError(f"Fork explorer failed in {root}: {proc.stderr[-4000:]}")
            bundle = json.loads(proc.stdout)
            if not isinstance(bundle, dict):
                raise ValueError("Fork explorer returned a non-object bundle")
            return bundle

        key = ("fork", exp_id, mode, revision, source["id"], self.fork_explorer_signature(root))
        return self._explorer_cache.get_or_load(key, load)

    def _collect_tracking_by_pos(self):
        tracking_by_pos = {}
        snap = self._review_snapshot() if self.review_enabled else (0, {})
        for entry in self.positions:
            pos = entry["pos"]
            path = self.pixel_path(pos, "tracking.json")
            if path is None:
                continue
            raw_tracking = json.loads(path.read_bytes())
            if self.project is not None:
                tracking_by_pos[pos] = self._apply_review_overlay(raw_tracking, snap[0], snap[1])
            elif self.review_store is not None:
                tracking_by_pos[pos] = self._apply_standalone_overlay(pos, raw_tracking, snap[0], snap[1])
            else:
                tracking_by_pos[pos] = raw_tracking
        return tracking_by_pos

    def _explorer_arguments(self, review_mode, revision):
        return dict(
            positions=self.positions,
            tracking_by_pos=self._collect_tracking_by_pos(),
            metrics_csv=str(self.metrics_csv) if self.metrics_csv else None,
            cache_dirs=list(map(str, self.cache_roots)),
            title=f"{self.experiment_name} — Founder Data Explorer" if self.experiment_name else None,
            review_mode=review_mode,
            review_meta={
                "review_enabled": self.review_enabled,
                "review_revision": revision,
            },
        )

    def export_founders_csv(self, review_mode="adjudicated"):
        if review_mode not in {"adjudicated", "raw", "reviewed_only"}:
            raise ValueError("Invalid export mode")
        tracking_by_pos = self._collect_tracking_by_pos()
        return export_founders_csv(
            self.positions,
            tracking_by_pos,
            metrics_csv=self.metrics_csv,
            review_mode=review_mode,
        )

    def _validate_review(self, payload, *, actor=None):
        if not self.review_enabled:
            raise PermissionError(
                "This viewer is read-only; start with --reviews-db or --project-dir to persist reviews"
            )
        if not isinstance(payload, dict):
            raise ValueError("Review payload must be a JSON object")
        pos = str(payload.get("pos") or "")
        if pos not in self.position_ids:
            raise ValueError("Unknown position")
        action = payload.get("action") or "set_event"
        if action not in {"set_event", "clear_event"}:
            raise ValueError("Review action must be 'set_event' or 'clear_event'")
        founder_id = payload.get("founder_id")
        if not isinstance(founder_id, str) or not founder_id:
            raise ValueError("Missing founder_id")
        expected_revision = payload.get("expected_revision")
        if type(expected_revision) is not int:
            raise ValueError("expected_revision must be an integer")

        base_meta, _ = self._position_base(pos)
        rec = next((r for r in base_meta["records"] if str(r.get("founder_id")) == founder_id), None)
        if rec is None:
            raise ValueError(f"Unknown founder {founder_id!r} in position {pos!r}")
        frames = base_meta.get("frames")
        n_frames = len(base_meta["times"])
        frames_set = {int(f) for f in frames} if isinstance(frames, list) else None

        def to_manifest_frame(idx_key, raw_key):
            if raw_key in payload and payload[raw_key] is not None:
                raw_val = int(payload[raw_key])
                if frames_set is not None:
                    if raw_val not in frames_set:
                        raise ValueError(f"Frame {raw_val} is not in this movie's frames")
                elif not 0 <= raw_val < n_frames:
                    raise ValueError(f"Frame out of range: {raw_val}")
                return raw_val
            if idx_key in payload and payload[idx_key] is not None:
                idx = int(payload[idx_key])
                if not 0 <= idx < n_frames:
                    raise ValueError(f"Frame index out of range: {idx}")
                if isinstance(frames, list):
                    return int(frames[idx])
                return idx
            return None

        if actor is None:
            actor = str(payload.get("actor") or "").strip()[:64] or self._actor

        if action == "clear_event":
            op = {
                "type": "clear_event",
                "founder_id": founder_id,
                "actor": actor,
                "source_viewer": "position_viewer",
            }
        else:
            raw_dec = str(payload.get("decision") or "").strip().lower()
            decision = _VIEWER_TO_CANONICAL_DECISION.get(raw_dec)
            if decision is None:
                raise ValueError(f"Unsupported review decision: {payload.get('decision')!r}")
            op = {
                "type": "set_event",
                "founder_id": founder_id,
                "decision": decision,
                "actor": actor,
                "source_viewer": "position_viewer",
            }
            if decision in {"division", "lost"}:
                op["lower_frame"] = to_manifest_frame("lower_frame_idx", "lower_frame")
                op["upper_frame"] = to_manifest_frame("upper_frame_idx", "upper_frame")
            elif decision == "no_division":
                if payload.get("full_window_verified") is not True:
                    raise ValueError("Confirm identity throughout the recording for a no-division decision")
                if rec.get("delayed_start") or rec.get("baseline_frame", 0) != 0:
                    raise ValueError("Delayed-start founder cannot establish full-window absence of division")
                op["full_window_verified"] = True
            for opt_key in (
                "failure_tags",
                "primary_tag",
                "doublet_override",
                "pi_override",
                "exclude_reason",
                "note",
                "confidence",
            ):
                if opt_key in payload and payload[opt_key] is not None:
                    op[opt_key] = payload[opt_key]

        if self.project is None and action == "set_event" and op["decision"] in {"division", "lost"}:
            lo, up = op.get("lower_frame"), op.get("upper_frame")
            base_fr = rec.get("baseline_frame", 0)
            if isinstance(frames, list) and isinstance(base_fr, int) and 0 <= base_fr < len(frames):
                min_fr = int(frames[base_fr])
            else:
                min_fr = int(base_fr or 0)
            if type(lo) is not int or type(up) is not int or lo >= up or lo < min_fr:
                raise ValueError("Event needs a valid frame within the movie range")
        return pos, founder_id, op, expected_revision

    def save_review(self, payload):
        pos, founder_id, op, expected_revision = self._validate_review(payload)
        try:
            if self.project is not None:
                saved = self.project.save_review(
                    self.run_id,
                    op,
                    expected_revision,
                    lambda ops: materialize(self.project, self.run_id, ops),
                )
                new_revision = int(saved["revision"])
            else:
                new_revision = self.review_store.save(pos, founder_id, op, expected_revision)
        except Conflict as exc:
            current_rev = self._current_review_revision()
            meta, _ = self.position_data(pos)
            current_rec = next(
                (r for r in meta["records"] if str(r.get("founder_id")) == founder_id),
                None,
            )
            return 409, {
                "error": str(exc),
                "current_revision": current_rev,
                "pos": pos,
                "founder": current_rec,
            }

        self._invalidate_reviews()
        meta, _ = self.position_data(pos)
        updated_rec = next(
            (r for r in meta["records"] if str(r.get("founder_id")) == founder_id),
            None,
        )
        # Explorer refreshes independently on viewer:review-updated.
        return 200, {
            "revision": new_revision,
            "pos": pos,
            "founder": updated_rec,
        }

    def _invalidate_reviews(self):
        with self._review_lock:
            self._review_state_cache = None
        self._position_data_cache.invalidate()
        self._explorer_cache.invalidate()

    def _array(self, pos, filename):
        path = self.pixel_path(pos, filename)
        if path is None:
            raise FileNotFoundError(f"Missing cache file {filename} for position {pos}")
        return self.stack(path)

    def pixels(self, pos, ch, idx, overview, level, shape, x, y, n, native_shape):
        if overview and level != NATIVE:
            path = self.pixel_path(pos, f"{ch}-{level}.npy")
            if path is not None:
                plane = self.stack(path)[idx]
                if plane.shape == shape:
                    return plane
        native = self._array(pos, f"{ch}-{NATIVE}.npy")[idx]
        if native.shape != native_shape:
            raise ValueError(f"Native stack for {ch!r} does not match the frame dimensions")
        if overview:
            return overview_pixels(native, shape)
        return native[y:y + n, x:x + n]

    def mask(self, pos, frame, overview, shape, height, width, x, y, n):
        bits = self._array(pos, "colony.npy")[frame]
        if bits.shape != (height, (width + 7) // 8):
            raise ValueError("Packed colony mask does not match the frame dimensions")
        if overview:
            return _overview_mask(bits, height, width, shape)
        crop = bits[y:y + n, x // 8:(x + n + 7) // 8]
        return np.unpackbits(crop, axis=-1)[:, x % 8:x % 8 + n]


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """Serve Position Viewer caches and/or the multi-experiment NQB Lab Experiment Hub."""

    # On Windows, SO_REUSEADDR allows two processes to bind the same port simultaneously.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 128
    daemon_threads = True

    def __init__(
        self,
        cache_dirs=(),
        *,
        positions_file=None,
        metrics_csv=None,
        project_dir=None,
        run_id=None,
        reviews_db=None,
        preload_ram=None,
        hub_dir=None,
        default_name=None,
        default_owner="Hagai",
        allow_hosts=(),
        host="127.0.0.1",
        port=0,
        allow_clients=(),
        no_auth=False,
    ):
        network = host not in LOOPBACK
        if network and no_auth:
            raise ValueError("--no-auth is available only on loopback")
        if network and not allow_clients:
            raise ValueError("Network mode requires --allow-client")
        self.networks = tuple(ipaddress.ip_network(net, strict=False) for net in allow_clients)
        self._allow_tailscale_magicdns = any(
            net.version == 4 and net.overlaps(_TAILSCALE_NET) for net in self.networks
        )
        self._local_hostname = socket.gethostname().lower()
        self.preload_ram = (
            physical_ram_bytes() >= RAM_PRELOAD_MIN_BYTES
            if preload_ram is None
            else bool(preload_ram)
        )

        cache_list = list(cache_dirs or ())
        if not cache_list and hub_dir is None:
            raise ValueError("Provide at least one existing cache directory or --hub-dir")

        self.default_dataset = None
        if cache_list:
            self.default_dataset = PositionDataset(
                cache_list,
                positions_file=positions_file,
                metrics_csv=metrics_csv,
                project_dir=project_dir,
                run_id=run_id,
                reviews_db=reviews_db,
                preload_ram=self.preload_ram,
                experiment_name=default_name,
                hub_enabled=hub_dir is not None,
            )

        # Short per-folder locks pair a permission check with its DB write; slow work stays outside.
        self._folder_locks = tuple(threading.Lock() for _ in range(64))
        self._unlock_failures_lock = threading.Lock()
        self._unlock_failures = {}
        self._exp_lock = threading.Lock()
        self._exp_datasets: OrderedDict[str, PositionDataset] = OrderedDict()
        self._default_exp_id = None
        self._default_exp_mounted = False
        self.hub = None

        self.key = None if no_auth else access_key()
        self.token = (
            hmac.new(self.key.encode("utf-8"), b"nqb-hub-session-v1", hashlib.sha256).hexdigest()
            if self.key is not None
            else secrets.token_urlsafe(32)
        )
        self.host = host
        names = set(LOOPBACK)
        if network:
            names.update(local_addresses() if host == "0.0.0.0" else {host.lower()})
        for extra in allow_hosts or ():
            cleaned = str(extra).strip().lower()
            if cleaned:
                names.add(cleaned)
        super().__init__((host, port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in names}
        self._hosts_lock = threading.Lock()
        self._hosts_refreshed_at = time.monotonic()
        self._extra_host_literals = {
            h.lower() for h in (allow_hosts or ()) if ":" in str(h)
        }
        self.cookie_name = f"{COOKIE}_{self.server_port}"
        # Browsers share cookies across ports of one host, so name Hub cookies per server port.
        self.unlock_cookie_name = f"hub_unlocked_{self.server_port}"
        self.code_source_cookie_name = f"hub_code_source_{self.server_port}"

        # Initialize HubManager only AFTER the socket has bound so a failed duplicate
        # launch on an occupied port never disrupts jobs running on the live server.
        if hub_dir is not None:
            try:
                self.hub = HubManager(
                    hub_dir,
                    on_experiment_ready=self._invalidate_exp_dataset,
                    auto_recover=False,
                )
                self.session_secret = _session_secret(self.hub.root)
                self.hub.recover_interrupted_jobs()
                if self.default_dataset is not None:
                    reg_name = default_name or self.default_dataset.cache_roots[0].name
                    registered = self.hub.register_existing(
                        _slugify(reg_name),
                        name=reg_name,
                        owner=default_owner or "Hagai",
                        cache_dirs=list(self.default_dataset.cache_roots),
                        positions_file=self.default_dataset.positions_file,
                        metrics_csv=self.default_dataset.metrics_csv,
                        reviews_db=self.default_dataset.reviews_db_path,
                    )
                    if registered:
                        self._default_exp_id = registered["id"]
                        self._default_exp_mounted = True
                        if registered.get("name"):
                            self.default_dataset.experiment_name = registered["name"]
            except Exception:
                super().server_close()
                if self.hub is not None:
                    self.hub.close()
                raise

    # Backwards-compatible delegation to default_dataset
    @property
    def cache_roots(self):
        return self.default_dataset.cache_roots if self.default_dataset is not None else ()

    @property
    def metrics_csv(self):
        return self.default_dataset.metrics_csv if self.default_dataset is not None else None

    @property
    def positions(self):
        return self.default_dataset.positions if self.default_dataset is not None else []

    @property
    def position_ids(self):
        return self.default_dataset.position_ids if self.default_dataset is not None else set()

    @property
    def project(self):
        return self.default_dataset.project if self.default_dataset is not None else None

    @property
    def run_id(self):
        return self.default_dataset.run_id if self.default_dataset is not None else None

    @property
    def review_store(self):
        return self.default_dataset.review_store if self.default_dataset is not None else None

    @property
    def review_enabled(self):
        return self.default_dataset.review_enabled if self.default_dataset is not None else False

    def pixel_path(self, pos, filename):
        return self.default_dataset.pixel_path(pos, filename)

    def stack(self, path):
        return self.default_dataset.stack(path)

    def overlay(self, pos, kind, frame):
        return self.default_dataset.overlay(pos, kind, frame)

    def position_data(self, pos):
        return self.default_dataset.position_data(pos)

    def explorer_bundle(self, review_mode="adjudicated"):
        return self.default_dataset.explorer_bundle(review_mode=review_mode)

    def export_founders_csv(self, review_mode="adjudicated"):
        return self.default_dataset.export_founders_csv(review_mode=review_mode)

    def save_review(self, payload):
        return self.default_dataset.save_review(payload)

    def pixels(self, pos, ch, idx, overview, level, shape, x, y, n, native_shape):
        return self.default_dataset.pixels(pos, ch, idx, overview, level, shape, x, y, n, native_shape)

    def mask(self, pos, frame, overview, shape, height, width, x, y, n):
        return self.default_dataset.mask(pos, frame, overview, shape, height, width, x, y, n)

    @contextmanager
    def folder_lock(self, *names):
        """Hold the locks of the named folders (sorted, so two-folder moves cannot deadlock)."""
        # A fixed pool of striped locks: request-supplied names cannot grow memory.
        slots = sorted({
            int.from_bytes(hashlib.blake2s(fold_name(str(n or "")).encode(), digest_size=4).digest(), "big")
            % len(self._folder_locks)
            for n in names
        })
        with ExitStack() as stack:
            for slot in slots:
                stack.enter_context(self._folder_locks[slot])
            yield

    def unlock_retry_after(self, client, folder):
        """Return seconds until ``client`` may try ``folder`` again, or 0 when allowed."""
        now = time.monotonic()
        with self._unlock_failures_lock:
            attempts = [t for t in self._unlock_failures.get((client, folder), ()) if now - t < UNLOCK_FAILURE_WINDOW_S]
            if attempts:
                self._unlock_failures[(client, folder)] = attempts
            else:
                self._unlock_failures.pop((client, folder), None)
            if len(attempts) < UNLOCK_MAX_FAILURES:
                return 0
            return max(1, int(UNLOCK_FAILURE_WINDOW_S - (now - attempts[0]) + 0.999))

    def record_unlock_failure(self, client, folder):
        now = time.monotonic()
        with self._unlock_failures_lock:
            if len(self._unlock_failures) > 10_000:  # Drop stale keys so memory stays bounded.
                for key in [k for k, v in self._unlock_failures.items() if now - v[-1] >= UNLOCK_FAILURE_WINDOW_S]:
                    del self._unlock_failures[key]
            self._unlock_failures.setdefault((client, folder), []).append(now)

    def clear_unlock_failures(self, client, folder):
        with self._unlock_failures_lock:
            self._unlock_failures.pop((client, folder), None)

    def _invalidate_exp_dataset(self, exp_id):
        key = str(exp_id)
        with self._exp_lock:
            if self._default_exp_id is not None and key == self._default_exp_id:
                self._default_exp_mounted = False
            old = self._exp_datasets.pop(key, None)
        if old is not None:
            old.close()

    def is_mounted_position_dataset(self, exp_id):
        key = str(exp_id)
        with self._exp_lock:
            if self._default_exp_mounted and self._default_exp_id == key and self.default_dataset is not None:
                return True
            return key in self._exp_datasets

    def _sync_exp_dataset_name(self, exp_id, new_name):
        exp_id = str(exp_id)
        if self._default_exp_id == exp_id and self.default_dataset is not None:
            self.default_dataset.experiment_name = new_name
            self.default_dataset._position_data_cache.invalidate()
        with self._exp_lock:
            ds = self._exp_datasets.get(exp_id)
            if ds is not None:
                ds.experiment_name = new_name
                ds._position_data_cache.invalidate()

    def get_dataset(self, exp_id=None):
        if exp_id is None:
            return self.default_dataset
        exp_id = str(exp_id)
        with self._exp_lock:
            if self._default_exp_mounted and self._default_exp_id == exp_id and self.default_dataset is not None:
                return self.default_dataset
            ds = self._exp_datasets.get(exp_id)
            if ds is not None:
                self._exp_datasets.move_to_end(exp_id)
                return ds
        if self.hub is None:
            return None
        exp = self.hub.get_experiment(exp_id, include_live_reviews=False)
        if exp is None or exp["status"] != "ready" or not exp["cache_dirs"]:
            return None
        ds = PositionDataset(
            exp["cache_dirs"],
            positions_file=exp["positions_file"],
            metrics_csv=exp["metrics_csv"],
            reviews_db=exp["reviews_db"],
            preload_ram=self.preload_ram,
            experiment_name=exp["name"],
            hub_enabled=True,
        )
        evicted = None
        with self._exp_lock:
            existing = self._exp_datasets.get(exp_id)
            if existing is not None:
                self._exp_datasets.move_to_end(exp_id)
                evicted = ds
                ds = existing
            else:
                self._exp_datasets[exp_id] = ds
                while len(self._exp_datasets) > MAX_MOUNTED_EXPERIMENTS:
                    _, evicted = self._exp_datasets.popitem(last=False)
        if evicted is not None:
            evicted.close()
        return ds

    def _host_urls(self, path):
        local = "127.0.0.1" if self.host == "0.0.0.0" or self.host in LOOPBACK else self.host
        primary = f"{local}:{self.server_port}"
        hosts = [primary]
        if self.host == "0.0.0.0":
            hosts.extend(sorted(self.hosts - {primary, f"localhost:{self.server_port}"}))
        query = "?" + urlencode({"key": self.key}) if self.key is not None else ""
        return [f"http://{host}{path}{query}" for host in hosts]

    @property
    def links(self):
        default_path = "/position" if self.default_dataset is not None else "/hub"
        return self._host_urls(default_path)

    @property
    def hub_links(self):
        return self._host_urls("/hub") if self.hub is not None else []

    def server_close(self):
        super().server_close()
        if self.default_dataset is not None:
            self.default_dataset.close()
        with self._exp_lock:
            mounted = list(self._exp_datasets.values())
            self._exp_datasets.clear()
        for ds in mounted:
            ds.close()
        if self.hub is not None:
            self.hub.close()


def _session_secret(root):
    path = root / ".hub_session_secret"
    try:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
            secret = secrets.token_bytes(32)
            handle.write(secret)
            return secret
    except FileExistsError:
        try:
            existing = path.read_bytes()
            if len(existing) == 32:
                return existing
        except OSError:
            pass
    except OSError:
        pass
    return secrets.token_bytes(32)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def setup(self):
        super().setup()
        self._headers_sent = False
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, *args):
        pass

    def reply(self, status, mime="text/plain", data=b"", *, headers=None, cache_control="no-store"):
        self.reply_chunks(status, mime, (data,), headers=headers, cache_control=cache_control)

    def reply_chunks(self, status, mime, chunks, *, headers=None, cache_control="no-store"):
        self._headers_sent = True
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(sum(map(len, chunks))))
        self.send_header("Cache-Control", "no-store" if getattr(self, "force_no_store", False) else cache_control)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            for chunk in chunks:
                if chunk:
                    self.wfile.write(chunk)

    def reply_file(self, status, mime, path: Path, *, headers=None, cache_control="private, max-age=300"):
        size = path.stat().st_size
        self._headers_sent = True
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store" if getattr(self, "force_no_store", False) else cache_control)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            with path.open("rb") as handle:
                while True:
                    buf = handle.read(65536)
                    if not buf:
                        break
                    self.wfile.write(buf)

    def json_reply(self, value, status=200, headers=None):
        data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        self.reply(status, "application/json", data, headers=headers)

    def _safe_error(self, status, message, *, as_json=False):
        if self._headers_sent:
            self.close_connection = True
            return
        if as_json:
            self.json_reply({"error": message}, status=status)
        else:
            self.reply(status, data=message.encode("utf-8"))

    def _reset_request_state(self):
        # Keep-alive connections reuse one handler; clear per-request permission state.
        self._headers_sent = False
        self.folder_owner = None
        self.force_no_store = False
        self._unlocked_cache = None

    def do_GET(self):
        self._reset_request_state()
        as_json = self.path.startswith("/hub-api/") or "/api/proposals" in self.path
        try:
            self.dispatch()
        except Conflict as exc:
            self._safe_error(409, str(exc), as_json=True)
        except FileNotFoundError as exc:
            self._safe_error(404 if as_json else 500, str(exc), as_json=as_json)
        except PermissionError as exc:
            self._safe_error(403, str(exc), as_json=as_json)
        except (ValueError, KeyError, IndexError) as exc:
            self._safe_error(400, str(exc) if as_json else f"Invalid request or cache: {exc}", as_json=as_json)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError as exc:
            self._safe_error(500, str(exc) if as_json else "Could not read position cache", as_json=as_json)

    do_HEAD = do_GET

    def do_POST(self):
        self._reset_request_state()
        try:
            self.dispatch_post()
        except FileNotFoundError as exc:
            self._safe_error(404, str(exc), as_json=True)
        except PermissionError as exc:
            self._safe_error(403, str(exc), as_json=True)
        except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            self._safe_error(400, str(exc), as_json=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError as exc:
            self._safe_error(500, str(exc) or "Could not save request", as_json=True)

    def do_PATCH(self):
        self._reset_request_state()
        try:
            self.dispatch_patch()
        except FileNotFoundError as exc:
            self._safe_error(404, str(exc), as_json=True)
        except KeyError as exc:
            self._safe_error(404, str(exc), as_json=True)
        except PermissionError as exc:
            self._safe_error(403, str(exc), as_json=True)
        except (ValueError, IndexError, json.JSONDecodeError) as exc:
            self._safe_error(400, str(exc), as_json=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError as exc:
            self._safe_error(500, str(exc) or "Could not update request", as_json=True)

    def do_DELETE(self):
        self._reset_request_state()
        try:
            self.dispatch_delete()
        except PermissionError as exc:
            self._safe_error(403, str(exc), as_json=True)
        except (ValueError, KeyError) as exc:
            self._safe_error(400, str(exc), as_json=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError as exc:
            self._safe_error(500, str(exc), as_json=True)

    def _cookie(self, name):
        try:
            item = SimpleCookie(self.headers.get("Cookie", "")).get(name)
            return item.value if item else ""
        except CookieError:
            return ""

    def _signature(self, payload, names):
        # Bind grants to password generations, so rotation and folder recreation revoke old cookies.
        generations = self.server.hub.password_generations(names)
        msg = json.dumps([payload, generations]).encode()
        return hmac.digest(self.server.session_secret, msg, "sha256").hex()

    def _unlocked(self):
        """Return folded folder names unlocked by a valid, unexpired grant for this server port."""
        cached = getattr(self, "_unlocked_cache", None)
        if cached is not None and cached[0] == self.headers.get("Cookie", ""):
            return set(cached[1])
        names = set()
        try:
            payload, signature = self._cookie(self.server.unlock_cookie_name).split(".")
            grant = json.loads(base64.urlsafe_b64decode(payload))
            folders = grant.get("folders") if isinstance(grant, dict) else None
            if (
                grant.get("v") == UNLOCK_COOKIE_VERSION
                and grant.get("port") == self.server.server_port
                and isinstance(grant.get("exp"), (int, float))
                and grant["exp"] > time.time()
                and isinstance(folders, list)
                and all(isinstance(n, str) for n in folders)
                and hmac.compare_digest(signature, self._signature(payload, folders))
            ):
                names = set(folders)
        except (ValueError, TypeError, AttributeError, binascii.Error):
            names = set()
        self._unlocked_cache = (self.headers.get("Cookie", ""), frozenset(names))
        return set(names)

    def _grant_reply(self, result, names, status=200):
        names = sorted(names)
        cookie_name = self.server.unlock_cookie_name
        if not names:
            header = f"{cookie_name}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
        else:
            grant = {"v": UNLOCK_COOKIE_VERSION, "exp": int(time.time()) + UNLOCK_COOKIE_TTL_S,
                     "port": self.server.server_port, "folders": names}
            payload = base64.urlsafe_b64encode(json.dumps(grant, separators=(",", ":")).encode()).decode()
            header = (f"{cookie_name}={payload}.{self._signature(payload, names)}; Path=/; HttpOnly; "
                      f"SameSite=Lax; Max-Age={UNLOCK_COOKIE_TTL_S}")
        self._unlocked_cache = None
        return self.json_reply(dict(result, unlocked_folders=names), status, headers={"Set-Cookie": header})

    def _access(self, owner):
        try:
            return self.server.hub.get_user_access(self.server.hub.owner_name(owner))
        except KeyError:
            return None  # Creating or moving into a new folder is supported.

    @staticmethod
    def _grant_name(name):
        # Match the SQLite NOCASE collation used by users.name.
        return fold_name(name)

    def _can_write_folder(self, owner):
        access = self._access(owner)
        return not access or not access["has_password"] or self._grant_name(access["name"]) in self._unlocked()

    def _can_read_folder(self, owner):
        access = self._access(owner)
        return not access or access["read_public"] or self._can_write_folder(owner)

    def _readable_private_folders(self, *extra):
        return self._unlocked() | {self._grant_name(n) for n in extra if n}

    def _denied(self, owner, *, write=False, page=False):
        self.close_connection = True  # A rejected write may still have an unread request body.
        message = f"Unlock {owner}'s folder in the Hub"
        if page:
            return self.reply(403, "text/html; charset=utf-8",
                              f'<h1>Private folder</h1><p>{escape(message)}</p><a href="/hub">Open Hub</a>'.encode())
        return self.json_reply(dict(error=message, owner=owner, code="folder_locked" if write else "folder_private"), 403)

    def _guard_experiment(self, exp_id, *, write=False, page=False):
        if self.server.hub is None or exp_id is None:
            return True
        owner = self.server.hub.experiment_owner(exp_id)
        if owner is None:
            self.json_reply({"error": "Unknown experiment"}, 404)
            return False
        self.folder_owner = owner
        access = self._access(owner)
        # Browsers may cache public tiles; private folders must never leave copies behind.
        self.force_no_store = bool(access and not access["read_public"])
        allowed = self._can_write_folder(owner) if write else self._can_read_folder(owner)
        if allowed:
            return True
        self._denied(owner, write=write, page=page)
        return False

    def _guard_feedback(self, exp_id):
        owner = self.server.hub.experiment_owner(exp_id) if exp_id else None
        if owner and not self._can_read_folder(owner):
            self._denied(owner)
            return False
        return True

    def _source_id(self):
        return self._cookie(self.server.code_source_cookie_name) or "main"

    def _active_source(self):
        hub = self.server.hub
        if hub is None:
            return None
        try:
            return hub.resolve_source(self._source_id())
        except ValueError:
            return hub.resolve_source("main")

    def _viewer_file(self, filename):
        source = self._active_source()
        if source and not source["is_default"]:
            path = Path(source["path"]) / "microscopy/position_viewer/web" / filename
            if path.is_file():
                self.force_no_store = True  # Fork code changes without a version in the URL.
                return path
        return WEB / filename

    def _authorized(self):
        try:
            token = SimpleCookie(self.headers.get("Cookie", "")).get(self.server.cookie_name)
        except CookieError:
            return False
        return token is not None and secrets.compare_digest(
            token.value.encode(), self.server.token.encode()
        )

    def _host_allowed(self, host_hdr, ip):
        s = self.server
        h = host_hdr.lower()
        if h in s.hosts or h in s._extra_host_literals:
            return True
        if s.host == "0.0.0.0":
            now = time.monotonic()
            with s._hosts_lock:
                if now - s._hosts_refreshed_at >= 30.0:
                    for name in local_addresses():
                        s.hosts.add(f"{name}:{s.server_port}")
                    s._hosts_refreshed_at = now
                if h in s.hosts:
                    return True
        if s._allow_tailscale_magicdns and ip.version == 4 and ip in _TAILSCALE_NET:
            # Accept Tailscale MagicDNS <hostname>.<tailnet>.ts.net:<port>
            suffix = f".ts.net:{s.server_port}"
            if h.startswith(s._local_hostname + ".") and h.endswith(suffix):
                mid = h[len(s._local_hostname) + 1 : -len(suffix)]
                if mid and re.fullmatch(r"[a-z0-9-]+", mid):
                    return True
        return False

    def _check_origin_and_client(self, *, require_origin=False):
        s = self.server
        ip = ipaddress.ip_address(self.client_address[0])
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if (
            not (ip.is_loopback or any(ip in net for net in s.networks))
            or len(hosts) != 1
            or not self._host_allowed(hosts[0], ip)
        ):
            return False
        if origins:
            host_l = hosts[0].lower()
            allowed_origins = {f"http://{host_l}", f"https://{host_l}"}
            if any(origin.lower() not in allowed_origins for origin in origins):
                return False
        elif require_origin:
            return False
        return True

    def _read_json_body(self, max_bytes):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > max_bytes:
            raise ValueError("Invalid request payload size")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload

    def _parse_exp_path(self, path):
        """Parse /exp/<exp_id>/<subpath> -> (exp_id, subpath) or None."""
        if not path.startswith("/exp/"):
            return None
        rest = path[len("/exp/"):]
        parts = rest.split("/", 1)
        exp_id = unquote(parts[0]).strip()
        if not exp_id:
            return None
        sub = "/" + parts[1] if len(parts) > 1 else ""
        return exp_id, sub

    def _redirect_target(self, url):
        s = self.server
        path = url.path
        if path == "/" and s.default_dataset is None and s.hub is not None:
            target = "/hub"
        elif path == "/hub" and s.hub is not None:
            target = "/hub"
        elif path.startswith("/exp/"):
            parsed = self._parse_exp_path(path)
            if parsed is not None:
                exp_id, sub = parsed
                target = f"/exp/{exp_id}/position" if sub in {"", "/"} else path
            else:
                target = "/hub" if s.hub is not None else "/position"
        elif path in {"/position", "/data-explorer"}:
            target = path
        else:
            target = "/position" if s.default_dataset is not None else "/hub"
        # Preserve non-key query params (e.g. ?pos=0)
        rest_qs = [
            (k, v)
            for k, vals in parse_qs(url.query, keep_blank_values=True).items()
            if k != "key"
            for v in vals
        ]
        if rest_qs:
            target = target + "?" + urlencode(rest_qs)
        return target

    def _serve_explorer_html(self):
        plotly_src = "/plotly.min.js" if _find_plotly_js() is not None else PLOTLY_CDN
        html = self._viewer_file("explorer.html").read_text(encoding="utf-8").replace(
            "<!--PLOTLY-->",
            f'<script src="{plotly_src}"></script>',
        )
        return self.reply(200, "text/html; charset=utf-8", html.encode("utf-8"))

    def _update_experiment_route(self, exp_id):
        s = self.server
        payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
        current = s.hub.experiment_owner(exp_id)
        new_owner = s.hub.owner_name(payload["owner"]) if payload.get("owner") is not None else None
        with s.folder_lock(current, new_owner):
            if not self._guard_experiment(exp_id, write=True):
                return
            if new_owner is not None and not self._can_write_folder(new_owner):
                return self._denied(new_owner, write=True)
            updated = s.hub.update_experiment(
                exp_id,
                name=payload.get("name"),
                owner=payload.get("owner"),
                review_status=payload.get("review_status") if "review_status" in payload else None,
            )
        s._sync_exp_dataset_name(exp_id, updated["name"])
        return self.json_reply(updated)

    def _update_access_route(self, name):
        s = self.server
        payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
        before = s.hub.get_user_access(name)
        canonical = self._grant_name(before["name"])
        try:
            # Password checks and hashing run first; the folder lock only covers the write.
            updated = s.hub.update_user_access(
                before["name"], current_password=payload.get("current_password"),
                new_password=payload.get("new_password"), clear_password=payload.get("clear_password") is True,
                read_public=payload.get("read_public"), mutation_lock=s.folder_lock(before["name"]),
            )
        except PermissionError as exc:
            missing = not isinstance(payload.get("current_password"), str) or not payload.get("current_password")
            return self.json_reply(dict(
                error=str(exc), owner=before["name"],
                code="current_password_required" if missing else "current_password_invalid",
            ), 403)
        names = self._unlocked()
        if updated["has_password"]:
            names.add(canonical)
        else:
            names.discard(canonical)
        return self._grant_reply(updated, names)

    def _unlock_route(self, name, action):
        s = self.server
        body = self._read_json_body(MAX_REVIEW_BODY_BYTES) if int(self.headers.get("Content-Length", 0)) else {}
        names = self._unlocked()
        if action == "lock" and name == "_all":
            names.clear()
            return self._grant_reply(dict(unlocked=False), names)
        access = s.hub.get_user_access(name)
        canonical = self._grant_name(access["name"])
        if action == "lock":
            names.discard(canonical)
            return self._grant_reply(dict(unlocked=False), names)
        client = self.client_address[0]
        retry_after = s.unlock_retry_after(client, canonical)
        if retry_after:
            return self.json_reply(dict(
                error=f"Too many wrong passwords for {access['name']}; try again in {retry_after} s",
                owner=access["name"], code="too_many_attempts", retry_after=retry_after,
            ), 429, headers={"Retry-After": str(retry_after)})
        password = body.get("password", "")
        if not s.hub.verify_user_password(access["name"], password):
            s.record_unlock_failure(client, canonical)
            return self._denied(access["name"], write=True)
        s.clear_unlock_failures(client, canonical)
        if access["has_password"]:
            names.add(canonical)
        return self._grant_reply(dict(unlocked=True), names)

    def dispatch_patch(self):
        s = self.server
        if not self._check_origin_and_client(require_origin=False):
            return self.reply(403)
        if s.key is not None and not self._authorized():
            return self._safe_error(403, "Open the viewer using the access link printed at startup.", as_json=True)
        if s.hub is None:
            return self.reply(404)
        url = urlsplit(self.path)
        match = re.fullmatch(r"/hub-api/users/([^/]+)/access", url.path)
        if match:
            return self._update_access_route(unquote(match[1]))
        m_exp = re.fullmatch(r"/hub-api/experiments/([^/]+)", url.path)
        if m_exp:
            return self._update_experiment_route(unquote(m_exp.group(1)))
        m_fb = re.fullmatch(r"/hub-api/feedback/(\d+)", url.path)
        if m_fb:
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            if not self._guard_feedback(s.hub.feedback_experiment_id(int(m_fb[1]))):
                return
            updated = s.hub.update_feedback(
                int(m_fb.group(1)),
                status=payload.get("status", ""),
            )
            return self.json_reply(updated)
        return self.reply(404)

    def dispatch_post(self):
        s = self.server
        if not self._check_origin_and_client(require_origin=False):
            return self.reply(403)
        if s.key is not None and not self._authorized():
            return self._safe_error(403, "Open the viewer using the access link printed at startup.", as_json=True)
        url = urlsplit(self.path)

        if s.hub and url.path == "/hub-api/code-sources/select":
            source = s.hub.resolve_source(self._read_json_body(MAX_REVIEW_BODY_BYTES).get("id"))
            return self.json_reply(dict(active=source["id"], source=source), headers={
                "Set-Cookie": f"{s.code_source_cookie_name}={source['id']}; Path=/; HttpOnly; SameSite=Lax"
            })
        match = re.fullmatch(r"/hub-api/users/([^/]+)/(unlock|lock)", url.path)
        if s.hub and match:
            return self._unlock_route(unquote(match[1]), match[2])

        if url.path == "/hub-api/scan":
            if s.hub is None:
                return self.reply(404)
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            result = s.hub.scan_raw(
                payload.get("raw_dir", ""),
                experiment_type=payload.get("experiment_type") or "microscopy",
                file_pattern=payload.get("file_pattern"),
                structure_channel=payload.get("structure_channel"),
                frame_interval_s=payload.get("frame_interval_s"),
                plates_per_scanner=payload.get("plates_per_scanner"),
                blocked_roots=s.hub.private_roots(self._readable_private_folders()),
            )
            return self.json_reply(result)

        if url.path == "/hub-api/users":
            if s.hub is None:
                return self.reply(404)
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            created = s.hub.create_user(payload.get("name", ""), payload.get("password", ""), payload.get("read_public", True))
            return self.json_reply(created, status=201)

        if url.path == "/hub-api/feedback":
            if s.hub is None:
                return self.reply(404)
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            if not isinstance(payload, dict):
                raise ValueError("Feedback payload must be a JSON object")
            if not self._guard_feedback(str(payload.get("exp_id") or "").strip()[:120]):
                return
            created = s.hub.create_feedback(
                author=payload.get("author", ""),
                category=payload.get("category", "feature"),
                message=payload.get("message", ""),
                exp_id=payload.get("exp_id", ""),
                exp_name=payload.get("exp_name", ""),
                context=payload.get("context") if isinstance(payload.get("context"), dict) else None,
            )
            return self.json_reply(created, status=201)

        if url.path == "/hub-api/experiments":
            if s.hub is None:
                return self.reply(404)
            payload = self._read_json_body(MAX_HUB_BODY_BYTES)
            owner = s.hub.owner_name(payload.get("owner"))
            # Fail fast before scanning; the check repeats inside the insert transaction.
            if not self._can_write_folder(owner):
                return self._denied(owner, write=True)
            if "code_source" not in payload:
                payload["code_source"] = self._active_source()["id"]
            created = s.hub.create_experiment(
                payload,
                blocked_roots=s.hub.private_roots(self._readable_private_folders(owner)),
                authorize=self._can_write_folder,
            )
            return self.json_reply(created, status=201)

        m_retry = re.fullmatch(r"/hub-api/experiments/([^/]+)/retry", url.path)
        if m_retry and s.hub is not None:
            exp_id = unquote(m_retry[1])
            body = self._read_json_body(MAX_REVIEW_BODY_BYTES) if int(self.headers.get("Content-Length", 0)) else {}
            # Retry keeps the experiment's original code source unless the request names one.
            code_source = body.get("code_source") if body.get("code_source") else None
            with s.folder_lock(s.hub.experiment_owner(exp_id)):
                if not self._guard_experiment(exp_id, write=True):
                    return
                retried = s.hub.retry_experiment(exp_id, code_source)
            return self.json_reply(retried)

        m_exp = re.fullmatch(r"/hub-api/experiments/([^/]+)", url.path)
        if m_exp and s.hub is not None:
            return self._update_experiment_route(unquote(m_exp.group(1)))

        experiment = self._parse_exp_path(url.path)
        exp_id, sub = experiment or (s._default_exp_id, url.path)
        match = re.fullmatch(r"/api/proposals/([0-9]+)/adjudicate", sub)
        if match:
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            owner = s.hub.experiment_owner(exp_id) if s.hub and exp_id else None
            with s.folder_lock(owner):
                if not self._guard_experiment(exp_id, write=True):
                    return
                ds = s.get_dataset(exp_id if experiment else None)
                if ds is None:
                    return self.reply(404)
                actor = owner if owner and self._grant_name(owner) in self._unlocked() else ds._actor
                try:
                    result = adjudicate_proposal(ds, int(match[1]), payload, actor=actor)
                except Conflict as exc:
                    return self.json_reply(dict(error=str(exc), current_revision=ds._current_review_revision()), 409)
            return self.json_reply(result)

        if url.path == DATA_PREFIX + "review":
            ds = s.get_dataset(None)
            if ds is None:
                return self.reply(404)
            payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
            owner = s.hub.experiment_owner(s._default_exp_id) if s.hub is not None and s._default_exp_id else None
            with s.folder_lock(owner):
                if not self._guard_experiment(s._default_exp_id, write=True):
                    return
                status, body = ds.save_review(payload)
            return self.json_reply(body, status=status)

        parsed = self._parse_exp_path(url.path)
        if parsed is not None:
            exp_id, sub = parsed
            if sub == DATA_PREFIX + "review":
                payload = self._read_json_body(MAX_REVIEW_BODY_BYTES)
                owner = s.hub.experiment_owner(exp_id) if s.hub is not None else None
                with s.folder_lock(owner):
                    if not self._guard_experiment(exp_id, write=True):
                        return
                    ds = s.get_dataset(exp_id)
                    if ds is None:
                        return self.reply(404)
                    status, body = ds.save_review(payload)
                return self.json_reply(body, status=status)

        return self.reply(404)

    def dispatch_delete(self):
        s = self.server
        if not self._check_origin_and_client(require_origin=False):
            return self.reply(403)
        if s.key is not None and not self._authorized():
            return self._safe_error(403, "Open the viewer using the access link printed at startup.", as_json=True)
        if s.hub is None:
            return self.reply(404)
        url = urlsplit(self.path)
        exp_prefix = "/hub-api/experiments/"
        if url.path.startswith(exp_prefix):
            exp_id = unquote(url.path[len(exp_prefix):]).strip("/")
            if exp_id and "/" not in exp_id:
                with s.folder_lock(s.hub.experiment_owner(exp_id)):
                    if not self._guard_experiment(exp_id, write=True):
                        return
                    deleted = s.hub.delete_experiment(exp_id)
                s._invalidate_exp_dataset(exp_id)
                if not deleted:
                    return self._safe_error(404, f"Unknown experiment: {exp_id}", as_json=True)
                return self.json_reply({"deleted": True, "id": exp_id})
        user_prefix = "/hub-api/users/"
        if url.path.startswith(user_prefix):
            uname = unquote(url.path[len(user_prefix):]).strip("/")
            if uname and "/" not in uname:
                with s.folder_lock(uname):
                    if not self._can_write_folder(uname):
                        return self._denied(uname, write=True)
                    deleted = s.hub.delete_user(uname)
                if not deleted:
                    return self._safe_error(404, f"Unknown user folder: {uname}", as_json=True)
                return self.json_reply({"deleted": True, "name": uname})
        m_fb = re.fullmatch(r"/hub-api/feedback/(\d+)", url.path)
        if m_fb:
            fid = int(m_fb.group(1))
            if not self._guard_feedback(s.hub.feedback_experiment_id(fid)):
                return
            deleted = s.hub.delete_feedback(fid)
            if not deleted:
                return self._safe_error(404, f"Unknown feedback item: {fid}", as_json=True)
            return self.json_reply({"deleted": True, "id": fid})
        return self.reply(404)

    def _reply_unlock_page(self, url, *, bad_key=False):
        import html as _html
        target_path = _html.escape(url.path or "/hub", quote=True)
        err_html = (
            '<div style="color:#ff6b8b;font-size:12.5px;margin-bottom:10px;">Invalid access key. Please check the link or paste the Hub key below.</div>'
            if bad_key
            else ""
        )
        page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NQB Lab Experiment Hub — Unlock</title>
<style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#10151a;color:#e1e9ed;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:20px}}
.box{{width:min(420px,100%);background:#141a1e;border:1px solid #344049;border-radius:10px;padding:24px;box-shadow:0 18px 48px rgba(0,0,0,.45)}}
h1{{margin:0 0 6px;font-size:18px}}
p{{margin:0 0 14px;color:#9eb0bc;font-size:13px}}
input{{width:100%;box-sizing:border-box;padding:9px 11px;border-radius:6px;border:1px solid #45535e;background:#202a31;color:#e1e9ed;font:13px ui-monospace,Consolas,monospace;margin-bottom:12px}}
button{{width:100%;padding:9px 12px;border-radius:6px;border:1px solid #89decb;background:rgba(137,222,203,.16);color:#89decb;font:600 13.5px inherit;cursor:pointer}}
button:hover{{background:rgba(137,222,203,.26)}}
</style></head><body><form class="box" method="GET" action="{target_path}">
<h1>NQB Lab Experiment Hub</h1>
<p>Enter the lab access key once — this browser will stay unlocked automatically, even across server restarts.</p>
{err_html}<input name="key" type="password" placeholder="Paste access key…" autofocus required>
<button type="submit">Unlock Hub →</button></form></body></html>"""
        return self.reply(403, "text/html; charset=utf-8", page.encode("utf-8"))

    def dispatch(self):
        s = self.server
        if not self._check_origin_and_client():
            return self.reply(403)
        url = urlsplit(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        if s.key is not None:
            if "key" in query and secrets.compare_digest(query["key"].encode(), s.key.encode()):
                return self.reply(303, headers={
                    "Location": self._redirect_target(url),
                    "Set-Cookie": f"{s.cookie_name}={s.token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000",
                })
            if not self._authorized():
                accept = self.headers.get("Accept", "")
                if (
                    "text/html" in accept
                    and not url.path.startswith("/hub-api/")
                    and DATA_PREFIX not in url.path
                ):
                    return self._reply_unlock_page(url, bad_key=("key" in query))
                return self.reply(403, data=b"Open the viewer using the access link printed at startup.")

        # Lab Hub routes
        if url.path == "/hub" or (url.path == "/" and s.default_dataset is None and s.hub is not None):
            if s.hub is None:
                return self.reply(404)
            return self.reply(200, "text/html; charset=utf-8", (WEB / "hub.html").read_bytes())

        if url.path.startswith("/hub-api/"):
            if s.hub is None:
                return self.reply(404)
            return self._dispatch_hub_api(url.path, query)

        # Mounted per-experiment routes: /exp/<id>/...
        parsed = self._parse_exp_path(url.path)
        exp_id, sub = parsed or (s._default_exp_id, url.path)
        if sub == "/api/proposals":
            if not self._guard_experiment(exp_id):
                return
            ds = s.get_dataset(exp_id if parsed else None)
            if ds is None:
                return self.reply(404)
            return self.json_reply(list_proposals(ds))

        if parsed is not None:
            exp_id, sub = parsed
            if not self._guard_experiment(exp_id, page=sub in {"", "/", "/position", "/data-explorer"}):
                return
            # Mounted datasets only need the access lookup above.
            if not s.is_mounted_position_dataset(exp_id):
                exp = s.hub.get_experiment(exp_id, include_live_reviews=False) if s.hub is not None else None
                if exp is not None and exp.get("type_info", {}).get("viewer_kind") == "static_artifacts":
                    if exp["status"] not in {"ready", "failed"}:
                        return self.reply(404, data=b"Experiment is not ready yet")
                    if sub in {"", "/"}:
                        if exp["status"] == "ready" and exp.get("viewer_url"):
                            return self.reply(303, headers={"Location": exp["viewer_url"]})
                        return self.reply(404, data=b"No viewer generated for this experiment")
                    if sub.startswith(("/files/", "/artifacts/")):
                        return self._serve_experiment_artifact(exp, unquote(sub.split("/", 2)[2]))
                    return self.reply(404)

            ds = s.get_dataset(exp_id)
            if ds is None:
                return self.reply(404, data=b"Experiment not found or not ready")
            if sub in {"", "/"}:
                return self.reply(303, headers={"Location": f"/exp/{exp_id}/position"})
            if sub in STATIC:
                name, mime = STATIC[sub]
                return self.reply(200, mime + "; charset=utf-8", self._viewer_file(name).read_bytes())
            if sub == "/data-explorer":
                return self._serve_explorer_html()
            if sub.startswith(DATA_PREFIX):
                route = sub[len(DATA_PREFIX):]
                if route in DATA_ROUTES:
                    return self.position(ds, route, query, exp_id=exp_id)
            return self.reply(404)

        if url.path in {"/", "/position", "/data-explorer"} or url.path.startswith(DATA_PREFIX):
            if not self._guard_experiment(s._default_exp_id, page=not url.path.startswith(DATA_PREFIX)):
                return
        # Static assets and default dataset routes
        if url.path in STATIC:
            if url.path in {"/", "/position"} and s.default_dataset is None:
                return self.reply(404)
            name, mime = STATIC[url.path]
            return self.reply(200, mime + "; charset=utf-8", self._viewer_file(name).read_bytes())
        if url.path == "/data-explorer":
            if s.default_dataset is None:
                return self.reply(404)
            return self._serve_explorer_html()
        if url.path == "/plotly.min.js":
            plotly_path = _find_plotly_js()
            if plotly_path is None:
                return self.reply(404)
            return self.reply(
                200,
                "application/javascript; charset=utf-8",
                plotly_path.read_bytes(),
                cache_control="private, max-age=86400",
            )
        if url.path.startswith(DATA_PREFIX):
            ds = s.get_dataset(None)
            if ds is None:
                return self.reply(404)
            route = url.path[len(DATA_PREFIX):]
            if route in DATA_ROUTES:
                return self.position(ds, route, query, exp_id=s._default_exp_id)
        self.reply(404)

    def _serve_experiment_artifact(self, exp, rel_path):
        """Safely serve a static report/viewer file inside an experiment's output directory."""
        out_root = Path(exp.get("out_dir") or "").resolve()
        if not out_root.is_dir():
            return self.reply(404, data=b"Experiment output folder not found")
        clean_rel = str(rel_path or "").lstrip("/")
        if not clean_rel or ".." in Path(clean_rel).parts:
            return self.reply(403, data=b"Invalid artifact path")
        target = (out_root / clean_rel).resolve()
        try:
            target.relative_to(out_root)
        except ValueError:
            return self.reply(403, data=b"Forbidden path")
        if not target.is_file():
            return self.reply(404, data=b"Artifact not found")

        ext = target.suffix.lower()
        mime_map = {
            ".html": "text/html; charset=utf-8",
            ".htm": "text/html; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".svg": "image/svg+xml",
            ".csv": "text/csv; charset=utf-8",
            ".tsv": "text/tab-separated-values; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".log": "text/plain; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
        }
        mime = mime_map.get(ext, "application/octet-stream")
        if ext in {".html", ".htm"}:
            raw_bytes = target.read_bytes()
            has_script = bool(re.search(rb"<script\b", raw_bytes, flags=re.IGNORECASE))
            # Interactive reports (Plotly viewer/histograms) run in an opaque sandbox so scripts
            # cannot access Hub API cookies. Static image-only reports (QC/density) disable JS
            # outright while preserving SameSite=Strict cookies for relative <img> assets.
            csp = (
                "sandbox allow-scripts allow-popups allow-downloads allow-top-navigation-by-user-activation"
                if has_script
                else "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'none'; object-src 'none'; base-uri 'none'"
            )
            import html as _html
            owner = str(exp.get("owner") or "")
            owner_hash = f"#folder={quote(owner, safe='')}" if owner else ""
            bar = (
                f'<div style="position:sticky;top:0;z-index:9999;display:flex;align-items:center;gap:10px;'
                f'padding:6px 14px;background:#141a1e;border-bottom:1px solid #344049;'
                f'font:12.5px/1.3 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;color:#e1e9ed;">'
                f'<a href="/hub{owner_hash}" target="_top" style="color:#89decb;text-decoration:none;font-weight:600;">'
                f'← NQB Lab Experiment Hub</a>'
                f'<span style="color:#6c7d89;">/</span>'
                f'<span>{_html.escape(str(exp.get("type_info", {}).get("icon", "")))} {_html.escape(str(exp.get("name", "")))}</span>'
                f'</div>'
            ).encode("utf-8")
            m_body = re.search(rb"<body[^>]*>", raw_bytes, flags=re.IGNORECASE)
            if m_body:
                idx = m_body.end()
                raw_bytes = raw_bytes[:idx] + bar + raw_bytes[idx:]
            else:
                raw_bytes = bar + raw_bytes
            return self.reply(
                200,
                mime,
                raw_bytes,
                headers={"Content-Security-Policy": csp},
                cache_control="no-store",
            )
        extra_headers = {"Content-Security-Policy": "sandbox"} if ext == ".svg" else None
        return self.reply_file(
            200,
            mime,
            target,
            headers=extra_headers,
            cache_control="no-store" if ext == ".log" else "private, max-age=300",
        )

    def _dispatch_hub_api(self, path, query):
        s = self.server
        if path == "/hub-api/experiments":
            names = self._unlocked()
            return self.json_reply({"experiments": s.hub.list_experiments(unlocked_folders=names),
                                    "unlocked_folders": sorted(names)})
        if path == "/hub-api/users":
            users, names = s.hub.list_users(), self._unlocked()
            for user in users:
                user["unlocked"] = self._grant_name(user["name"]) in names
                user["is_locked_private"] = not user["read_public"] and not user["unlocked"]
                if user["is_locked_private"]:
                    user["experiment_count"] = 0
            return self.json_reply(dict(users=users, unlocked_folders=sorted(names)))
        if path == "/hub-api/code-sources":
            sources = s.hub.code_sources(refresh=query.get("refresh") == "1")
            return self.json_reply(dict(sources=sources, active=self._active_source()["id"]))
        if path == "/hub-api/types":
            return self.json_reply({"types": s.hub.experiment_types()})
        if path == "/hub-api/presets":
            return self.json_reply({"presets": s.hub.presets()})
        if path == "/hub-api/browse":
            refresh = str(query.get("refresh") or "").strip().lower() in {"1", "true", "yes"}
            hub_root = s.hub.root
            return self.json_reply(browse_directories(
                query.get("path"), refresh=refresh,
                blocked_roots=[s.hub.users_dir, *s.hub.private_roots(self._readable_private_folders())],
                hidden_files={hub_root: {"hub.sqlite", "hub.sqlite-wal", "hub.sqlite-shm", "hub.sqlite-journal",
                                         ".hub_session_secret"}},
            ))
        if path == "/hub-api/feedback":
            status_filter = (query.get("status") or "").strip().lower() or None
            hidden = s.hub.private_experiment_ids(self._unlocked())
            if not hidden:
                return self.json_reply(s.hub.list_feedback(status=status_filter))
            visible = [item for item in s.hub.list_feedback()["items"] if item["exp_id"] not in hidden]
            return self.json_reply({
                "items": [item for item in visible if status_filter not in {"open", "resolved"}
                          or item["status"] == status_filter],
                "open_count": sum(item["status"] == "open" for item in visible),
                "total_count": len(visible),
            })
        m = re.fullmatch(r"/hub-api/experiments/([^/]+)/report", path)
        if m:
            exp_id = unquote(m.group(1))
            if not self._guard_experiment(exp_id):
                return
            data = s.hub.review_report(exp_id)
            fmt = (query.get("format") or "json").lower()
            if fmt == "md":
                return self.reply(
                    200,
                    "text/markdown; charset=utf-8",
                    data["markdown"].encode("utf-8"),
                    headers={"Content-Disposition": f'attachment; filename="{exp_id}_review_report.md"'},
                )
            if fmt == "csv":
                return self.reply(
                    200,
                    "text/csv; charset=utf-8",
                    data["csv"].encode("utf-8"),
                    headers={"Content-Disposition": f'attachment; filename="{exp_id}_disagreements.csv"'},
                )
            return self.json_reply({"report": data["report"], "markdown": data["markdown"]})
        m_exp = re.fullmatch(r"/hub-api/experiments/([^/]+)", path)
        if m_exp:
            exp_id = unquote(m_exp.group(1))
            if not self._guard_experiment(exp_id):
                return
            exp = s.hub.get_experiment(exp_id)
            if exp is None:
                return self._safe_error(404, f"Unknown experiment: {exp_id}", as_json=True)
            return self.json_reply(exp)
        return self.reply(404)

    def position(self, ds, route, query, exp_id=None):
        if route == "list":
            return self.json_reply(ds.positions)
        if route == "explorer":
            mode = query.get("mode", "adjudicated")
            if mode not in EXPLORER_MODES:  # Before any fork process starts.
                raise ValueError("Invalid explorer mode")
            source = self._active_source()
            if source and not source["is_default"]:
                try:
                    bundle = ds.fork_explorer(source, mode, exp_id=exp_id)
                except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
                    return self.json_reply({"error": str(exc)}, 500)
                return self.json_reply(dict(bundle, code_source=source))
            return self.json_reply(ds.explorer_bundle(review_mode=mode))
        if route == "export.csv":
            mode = query.get("mode", "adjudicated")
            csv_text = ds.export_founders_csv(review_mode=mode)
            slug = _slugify(ds.experiment_name or "experiment")
            suffix = "" if mode == "adjudicated" else f"_{mode}"
            fname = f"{slug}_founders{suffix}.csv"
            return self.reply(
                200,
                "text/csv; charset=utf-8",
                csv_text.encode("utf-8-sig"),
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        pos = query["pos"]
        if pos not in ds.position_ids:
            raise ValueError("Unknown position")
        meta, acquired = ds.position_data(pos)
        if route == "meta":
            meta = dict(meta)
            owner = getattr(self, "folder_owner", None)
            if owner and not self._can_write_folder(owner):
                meta.update(review_enabled=False, review_locked_owner=owner,
                            review_locked_reason=f"Unlock {owner}'s folder in the Hub to save reviews")
            source = self._active_source()
            if source and not source["is_default"]:
                meta["code_source"] = source
            return self.json_reply(meta)
        frame = int(query["f"])
        if not 0 <= frame < len(meta["times"]):
            raise ValueError("Frame out of range")
        if route in {"a", "u"}:
            return self.reply(200, "application/json", ds.overlay(pos, route, frame),
                              cache_control="private, max-age=300")
        if route == "hist":
            ch = query["ch"]
            if frame not in acquired.get(ch, ()):
                return self.json_reply(None)
            path = ds.pixel_path(pos, f"{ch}-{frame}-hist.json")
            if path is None:
                raise FileNotFoundError("Missing histogram")
            return self.reply(200, "application/json", path.read_bytes(),
                              cache_control="private, max-age=86400")
        self.image(ds, route, query, pos, frame, meta, acquired)

    def image(self, ds, route, query, pos, frame, meta, acquired):
        height, width = meta["height"], meta["width"]
        overview = route == "overview"
        if overview:
            level = int(query.get("s", 1024))
            if level not in LEVELS:
                raise ValueError("Invalid overview size")
            shape = overview_shape(height, width, level)
            x = y = n = 0
        else:
            x, y, n = (int(query[k]) for k in ("x", "y", "n"))
            if min(x, y) < 0 or not 1 <= n <= 1024 or x + n > width or y + n > height:
                raise ValueError("Invalid zoom window")
            level, shape = NATIVE, (n, n)
        requested = query["ch"].split(",") if "ch" in query else acquired
        chunks = []
        for ch in requested:
            idx = acquired.get(ch, {}).get(frame)
            if idx is not None:
                plane = ds.pixels(pos, ch, idx, overview, level, shape, x, y, n, (height, width))
                chunks.append(memoryview(np.ascontiguousarray(plane, dtype=PIXEL_DTYPE)).cast("B"))
        if query.get("mask") == "1":
            mask = ds.mask(pos, frame, overview, shape, height, width, x, y, n)
            chunks.append(memoryview(np.ascontiguousarray(mask)).cast("B"))
        # Legacy clients omit ch and use channel order from the metadata.
        self.reply_chunks(200, "application/octet-stream", chunks, cache_control="private, max-age=86400")
