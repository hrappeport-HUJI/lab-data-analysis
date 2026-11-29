"""Serve Position Viewer caches over HTTP/1.1."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import getpass
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import threading
from urllib.parse import parse_qs, urlencode, urlsplit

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
from .explorer import build_explorer_bundle
from .review_store import StandaloneReviewStore, apply_standalone_review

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
DATA_ROUTES = {"list", "meta", "a", "u", "hist", "overview", "zoom", "explorer"}
MAX_REVIEW_BODY_BYTES = 64 * 1024
RAM_PRELOAD_MIN_BYTES = 32 * 2**30
RAM_EAGER_PRELOAD_MAX_BYTES = 32 * 2**20
RAM_PRELOAD_MAX_FILE_BYTES = 2 * 2**30

_CANONICAL_TO_VIEWER_DECISION = {
    "division": "divided",
    "lost": "unresolved",
    "exclude": "excluded",
    "no_division": "not_grown",
    "not_assessed": "not_assessed",
}
_VIEWER_TO_CANONICAL_DECISION = {
    "division": "division",
    "divided": "division",
    "lost": "lost",
    "loss": "lost",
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


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """Serve an ordered set of read-only cache roots, with optional SQLite review persistence."""

    # On Windows, SO_REUSEADDR allows two processes to bind the same port simultaneously.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, cache_dirs, *, positions_file=None, metrics_csv=None,
                 project_dir=None, run_id=None, reviews_db=None, preload_ram=None,
                 host="127.0.0.1", port=0, allow_clients=(), no_auth=False):
        network = host not in LOOPBACK
        if network and no_auth:
            raise ValueError("--no-auth is available only on loopback")
        if network and not allow_clients:
            raise ValueError("Network mode requires --allow-client")
        if project_dir is not None and reviews_db is not None:
            raise ValueError("Specify either --project-dir or --reviews-db, not both")
        self.networks = tuple(ipaddress.ip_network(net, strict=False) for net in allow_clients)
        self.cache_roots = tuple(Path(root).resolve() for root in cache_dirs)
        if not any(root.is_dir() for root in self.cache_roots):
            raise ValueError("Provide at least one existing cache directory")
        self.metrics_csv = self._resolve_metrics_csv(metrics_csv)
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
            self.review_store = StandaloneReviewStore(reviews_db)

        self.key = None if no_auth else access_key()
        self.token = secrets.token_urlsafe(32)
        self.host = host
        names = set(LOOPBACK)
        if network:
            names.update(local_addresses() if host == "0.0.0.0" else {host.lower()})
        super().__init__((host, port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in names}

    @staticmethod
    def _default_actor():
        try:
            return getpass.getuser() or "reviewer"
        except Exception:
            return "reviewer"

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

    @property
    def links(self):
        local = "127.0.0.1" if self.host == "0.0.0.0" or self.host in LOOPBACK else self.host
        primary = f"{local}:{self.server_port}"
        hosts = [primary]
        if self.host == "0.0.0.0":
            hosts.extend(sorted(self.hosts - {primary, f"localhost:{self.server_port}"}))
        query = "?" + urlencode({"key": self.key}) if self.key is not None else ""
        return [f"http://{host}/position{query}" for host in hosts]

    def server_close(self):
        with self._preload_lock:
            self._preload_closed = True
            self._preload_pending.clear()
            self._preload_hits.clear()
        if self._preload_executor is not None:
            self._preload_executor.shutdown(wait=False, cancel_futures=True)
        super().server_close()
        for cached in (
            self._pixel_path_cache,
            self._stack_cache,
            self._position_base_cache,
            self._position_data_cache,
            self._overlay_cache,
            self._explorer_cache,
        ):
            cached.cache_clear()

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
            # First hit serves via instant mmap_mode="r" with zero disk contention;
            # second hit (e.g. prefetch / scrubbing / playback) warms RAM in background.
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
            # Read per-frame overlays concurrently when anchors.json is absent.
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
        return dict(data, anchors=anchors, channels=channels, height=height, width=width), acquired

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
                raw_dec = _CANONICAL_TO_VIEWER_DECISION.get(row["raw_decision"], row["raw_decision"])
                eff_dec = _CANONICAL_TO_VIEWER_DECISION.get(row["decision"], row["decision"])
                merged["raw_decision"] = raw_dec
                merged["raw_division_frame"] = (
                    to_idx(row["raw_upper_frame"]) if raw_dec == "divided" else None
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
                if row["reviewed"]:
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
            apply_standalone_review(rec, ops_by_key.get((str(pos), str(rec.get("founder_id")))), frames=frames)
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
            return base_meta, acquired
        revision, review_map = self._review_snapshot()
        if self.project is not None:
            return self._apply_review_overlay(base_meta, revision, review_map), acquired
        return self._apply_standalone_overlay(pos, base_meta, revision, review_map), acquired

    def explorer_bundle(self, review_mode="adjudicated"):
        if review_mode not in {"adjudicated", "raw", "reviewed_only"}:
            raise ValueError("Invalid explorer mode")
        revision = self._current_review_revision() if self.review_enabled else 0
        return self._explorer_cache.get_or_load(
            (review_mode, revision),
            lambda: self._build_explorer_bundle(review_mode, revision),
        )

    def _build_explorer_bundle(self, review_mode, revision):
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
        return build_explorer_bundle(
            self.positions,
            tracking_by_pos,
            metrics_csv=self.metrics_csv,
            review_mode=review_mode,
            review_meta={
                "review_enabled": self.review_enabled,
                "review_revision": revision,
            },
        )

    def save_review(self, payload):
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
        frames = base_meta.get("frames")
        n_frames = len(base_meta["times"])

        def to_manifest_frame(idx_key, raw_key):
            if raw_key in payload and payload[raw_key] is not None:
                return int(payload[raw_key])
            if idx_key in payload and payload[idx_key] is not None:
                idx = int(payload[idx_key])
                if not 0 <= idx < n_frames:
                    raise ValueError(f"Frame index out of range: {idx}")
                if isinstance(frames, list):
                    return int(frames[idx])
                return idx
            return None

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
                op["full_window_verified"] = bool(payload.get("full_window_verified", True))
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
                rec = next(
                    (r for r in base_meta["records"] if str(r.get("founder_id")) == founder_id),
                    None,
                )
                if rec is None:
                    raise ValueError(f"Unknown founder {founder_id!r} in position {pos!r}")
                if action == "set_event" and op["decision"] in {"division", "lost"}:
                    lo, up = op.get("lower_frame"), op.get("upper_frame")
                    base_fr = rec.get("baseline_frame", 0)
                    if isinstance(frames, list) and isinstance(base_fr, int) and 0 <= base_fr < len(frames):
                        min_fr = int(frames[base_fr])
                    else:
                        min_fr = int(base_fr or 0)
                    if type(lo) is not int or type(up) is not int or lo >= up or lo < min_fr:
                        raise ValueError("Event needs a valid frame within the movie range")
                new_revision = self.review_store.save(pos, founder_id, op, expected_revision)
        except Conflict as exc:
            current_rev = self._current_review_revision()
            meta, _ = self.position_data(pos)
            current_rec = next(
                (r for r in meta["records"] if r.get("founder_id") == founder_id),
                None,
            )
            return 409, {
                "error": str(exc),
                "current_revision": current_rev,
                "pos": pos,
                "founder": current_rec,
            }

        with self._review_lock:
            self._review_state_cache = None
        self._position_data_cache.invalidate()
        self._explorer_cache.invalidate()

        meta, _ = self.position_data(pos)
        updated_rec = next(
            (r for r in meta["records"] if r.get("founder_id") == founder_id),
            None,
        )
        bundle = self.explorer_bundle("adjudicated")
        return 200, {
            "revision": new_revision,
            "pos": pos,
            "founder": updated_rec,
            "review_summary": bundle.get("review_summary"),
        }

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
        self.send_header("Cache-Control", cache_control)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            for chunk in chunks:
                if chunk:
                    self.wfile.write(chunk)

    def json_reply(self, value, status=200):
        data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        self.reply(status, "application/json", data)

    def _safe_error(self, status, message, *, as_json=False):
        if self._headers_sent:
            self.close_connection = True
            return
        if as_json:
            self.json_reply({"error": message}, status=status)
        else:
            self.reply(status, data=message.encode("utf-8"))

    def do_GET(self):
        self._headers_sent = False
        try:
            self.dispatch()
        except (ValueError, KeyError, IndexError) as exc:
            self._safe_error(400, f"Invalid request or cache: {exc}")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError:
            self._safe_error(500, "Could not read position cache")

    do_HEAD = do_GET

    def do_POST(self):
        self._headers_sent = False
        try:
            self.dispatch_post()
        except PermissionError as exc:
            self._safe_error(403, str(exc), as_json=True)
        except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            self._safe_error(400, str(exc), as_json=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True
        except OSError:
            self._safe_error(500, "Could not save review", as_json=True)

    def _authorized(self):
        try:
            token = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        except CookieError:
            return False
        return token is not None and secrets.compare_digest(
            token.value.encode(), self.server.token.encode()
        )

    def _check_origin_and_client(self, *, require_origin=False):
        s = self.server
        ip = ipaddress.ip_address(self.client_address[0])
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if (
            not (ip.is_loopback or any(ip in net for net in s.networks))
            or len(hosts) != 1 or hosts[0].lower() not in s.hosts
            or (origins and [origin.lower() for origin in origins] != ["http://" + hosts[0].lower()])
            or (require_origin and not origins)
        ):
            return False
        return True

    def dispatch_post(self):
        s = self.server
        if not self._check_origin_and_client(require_origin=False):
            return self.reply(403)
        if s.key is not None and not self._authorized():
            return self._safe_error(403, "Open the viewer using the access link printed at startup.", as_json=True)
        url = urlsplit(self.path)
        if url.path != DATA_PREFIX + "review":
            return self.reply(404)
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REVIEW_BODY_BYTES:
            raise ValueError("Invalid review payload size")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        status, body = s.save_review(payload)
        self.json_reply(body, status=status)

    def dispatch(self):
        s = self.server
        if not self._check_origin_and_client():
            return self.reply(403)
        url = urlsplit(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        if s.key is not None:
            if "key" in query and secrets.compare_digest(query["key"].encode(), s.key.encode()):
                return self.reply(303, headers={
                    "Location": "/position",
                    "Set-Cookie": f"{COOKIE}={s.token}; HttpOnly; SameSite=Strict; Path=/",
                })
            if not self._authorized():
                return self.reply(403, data=b"Open the viewer using the access link printed at startup.")
        if url.path in STATIC:
            name, mime = STATIC[url.path]
            return self.reply(200, mime + "; charset=utf-8", (WEB / name).read_bytes())
        if url.path == "/data-explorer":
            plotly_src = "/plotly.min.js" if _find_plotly_js() is not None else PLOTLY_CDN
            html = (WEB / "explorer.html").read_text(encoding="utf-8").replace(
                "<!--PLOTLY-->",
                f'<script src="{plotly_src}"></script>',
            )
            return self.reply(200, "text/html; charset=utf-8", html.encode("utf-8"))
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
            route = url.path[len(DATA_PREFIX):]
            if route in DATA_ROUTES:
                return self.position(route, query)
        self.reply(404)

    def position(self, route, query):
        s = self.server
        if route == "list":
            return self.json_reply(s.positions)
        if route == "explorer":
            mode = query.get("mode", "adjudicated")
            return self.json_reply(s.explorer_bundle(review_mode=mode))
        pos = query["pos"]
        if pos not in s.position_ids:
            raise ValueError("Unknown position")
        meta, acquired = s.position_data(pos)
        if route == "meta":
            return self.json_reply(meta)
        frame = int(query["f"])
        if not 0 <= frame < len(meta["times"]):
            raise ValueError("Frame out of range")
        if route in {"a", "u"}:
            return self.reply(200, "application/json", s.overlay(pos, route, frame),
                              cache_control="private, max-age=300")
        if route == "hist":
            ch = query["ch"]
            if frame not in acquired.get(ch, ()):
                return self.json_reply(None)
            path = s.pixel_path(pos, f"{ch}-{frame}-hist.json")
            if path is None:
                raise FileNotFoundError("Missing histogram")
            return self.reply(200, "application/json", path.read_bytes(),
                              cache_control="private, max-age=86400")
        self.image(route, query, pos, frame, meta, acquired)

    def image(self, route, query, pos, frame, meta, acquired):
        s = self.server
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
                plane = s.pixels(pos, ch, idx, overview, level, shape, x, y, n, (height, width))
                chunks.append(memoryview(np.ascontiguousarray(plane, dtype=PIXEL_DTYPE)).cast("B"))
        if query.get("mask") == "1":
            mask = s.mask(pos, frame, overview, shape, height, width, x, y, n)
            chunks.append(memoryview(np.ascontiguousarray(mask)).cast("B"))
        # Legacy clients omit ch and use channel order from the metadata.
        self.reply_chunks(200, "application/octet-stream", chunks, cache_control="private, max-age=86400")
