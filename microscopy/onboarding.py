"""Zero-agent onboarding & extensible analysis preset runner.

Lets any lab member (or an AI agent) drop a folder of raw 2D TIFFs plus a
free-form position→condition map (CSV or JSON with arbitrary user columns),
pick one or more analysis presets, and produce a ready-to-serve Position
Viewer cache + persistent SQLite review store.

Built-in presets
----------------
- ``raw_viewer``: Build a fast Position Viewer cache directly from raw TIFFs
  and position metadata (no segmentation required).
- ``colony_fluorescence``: Segment colonies per frame (from an optional mask
  directory or contrast thresholding), export per-frame colony area and
  background-subtracted fluorescence across all fluorescence channels
  (``colony_fluorescence.csv``, with a ``mask_status`` per frame), and populate the viewer's colony mask layer.
- ``founder_v2``: Run ``FieldTracker`` + ``group_frame0_founders`` (using
  either ``--masks-dir`` or Omnipose) to call division lag times, PI-positive
  deaths, losses, doublets, and exclusions, writing full founder overlays,
  ``explorer_metrics.csv``, and an initialized ``reviews.sqlite``.

- ``unified``: Track registered founders from paired or single masks supplied
  with ``--masks-dir``. Without masks, segment full fields with Omnipose.
  Use ``--expected-frame-step`` for non-unit structure frame numbering.

Agents and scripts can add custom analyses with :func:`register_preset`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
import tifffile

from . import micromanager
from .adapters.mask_source import load_mask_stack as _load_mask_stack
from .founder_tracker import (
    FieldTracker, FocusMonitor, TrackerConfig, group_frame0_founders, merge_small_labels, pick_pi_channel,
)
from .position_viewer._format import component, natural_key
from .position_viewer.cache import _label_polygons, _new_cache, _write_json, _write_position
from .position_viewer.review_store import StandaloneReviewStore

_DEFAULT_PATTERNS = (
    # Pos0/img_000000000_Phase_000.tif (Micro-Manager flat per-position layout)
    re.compile(r"(?:Pos|pos|Field|field|P)?(?P<field>[A-Za-z0-9_-]+)/img_(?P<frame>\d+)_(?P<channel>[A-Za-z0-9_-]+?)(?:_\d+)?\.tiff?$", re.IGNORECASE),
    # Pos0/Phase/img_000000000_Phase_000.tif  OR  Pos0/Phase/img_000.tif (forbid Pos* as channel)
    re.compile(r"(?:Pos|pos|Field|field|P)?(?P<field>[A-Za-z0-9_-]+)/(?!Pos\d+/)(?P<channel>[^/]+)/[^/]*?(?P<frame>\d+)[^/]*\.tiff?$", re.IGNORECASE),
)
_POS_KEY_CANDIDATES = ("pos", "position", "field", "well", "site")
_COND_KEY_CANDIDATES = ("condition", "strain", "treatment", "group", "sample")
_POS_DIR_RE = re.compile(r"^Pos\d+$", re.IGNORECASE)


def _dir_has_tiffs(folder: Path) -> bool:
    try:
        for child in folder.iterdir():
            if child.is_file() and child.suffix.lower() in {".tif", ".tiff"}:
                return True
            if child.is_dir() and not child.name.startswith("."):
                for sub in child.iterdir():
                    if sub.is_file() and sub.suffix.lower() in {".tif", ".tiff"}:
                        return True
    except OSError:
        return False
    return False


def _has_direct_positions(folder: Path) -> bool:
    """Return True if ``folder`` directly contains Micro-Manager ``Pos*`` directories."""
    try:
        for child in folder.iterdir():
            if child.is_dir() and _POS_DIR_RE.fullmatch(child.name):
                if (child / "metadata.txt").is_file() or _dir_has_tiffs(child):
                    return True
    except OSError:
        return False
    return False


def _resolve_acquisition_root(root: Path) -> Path:
    """If ``root`` is an outer experiment folder wrapping a single acquisition folder
    (e.g. ``ExpFolder/Acq_1/Pos0/...``), unwrap automatically to ``Acq_1``.
    """
    if _has_direct_positions(root):
        return root

    # Check 1 level deep first, then 2 levels deep
    for depth in (1, 2):
        candidates: list[Path] = []
        if depth == 1:
            try:
                subdirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
            except OSError:
                subdirs = []
        else:
            subdirs = []
            try:
                for d1 in root.iterdir():
                    if d1.is_dir() and not d1.name.startswith("."):
                        for d2 in d1.iterdir():
                            if d2.is_dir() and not d2.name.startswith("."):
                                subdirs.append(d2)
            except OSError:
                pass
        for sub in sorted(subdirs, key=lambda p: (natural_key(p.name), p.name.lower())):
            if _has_direct_positions(sub):
                candidates.append(sub)
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            names = ", ".join(str(c.relative_to(root)) for c in candidates[:8])
            raise ValueError(
                f"Found multiple acquisition folders inside {root}: {names}. "
                "Please select the specific acquisition subfolder containing Pos0, Pos1, …"
            )
    return root


def _pick_structure_channel(all_channels: list[str]) -> str:
    exact = {"phase", "bf", "brightfield", "trans", "dic", "ph"}
    for ch in all_channels:
        if ch.lower() in exact:
            return ch
    for ch in all_channels:
        low = ch.lower()
        if "phase" in low or "bright" in low or "dic" in low or low.startswith("bf") or low.startswith("trans"):
            return ch
    return all_channels[0]


def _normalize_pos_id(raw: Any) -> str:
    text = str(raw).strip()
    m = re.fullmatch(r"(?:pos|position|field)\s*[-_]?(\d+)", text, flags=re.IGNORECASE)
    if m:
        text = m.group(1)
    return component(text)


def load_position_map(path: str | Path) -> list[dict[str, Any]]:
    """Load a free-form position→condition map from CSV, TSV, or JSON.

    Every extra column supplied by the user (e.g. ``antibiotic``,
    ``concentration``, ``replicate``, ``media``, ``clone``) is preserved
    verbatim into ``positions.json`` and surfaced automatically as interactive
    filters/axes in the Data Explorer.
    """
    map_path = Path(path).resolve()
    if not map_path.is_file():
        raise FileNotFoundError(f"Position map not found: {map_path}")

    suffix = map_path.suffix.lower()
    raw_rows: list[dict[str, Any]] = []
    if suffix == ".json":
        payload = json.loads(map_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError("JSON list position map must contain objects")
                raw_rows.append(dict(item))
        elif isinstance(payload, dict):
            for key, val in payload.items():
                if isinstance(val, dict):
                    raw_rows.append({"pos": key, **val})
                else:
                    raw_rows.append({"pos": key, "condition": str(val)})
        else:
            raise ValueError("JSON position map must be a list of objects or a {pos: condition} dict")
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        with map_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if not reader.fieldnames:
                raise ValueError(f"Empty position map: {map_path}")
            for row in reader:
                if any((v or "").strip() for v in row.values()):
                    raw_rows.append({k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k})

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw_rows:
        lower_map = {k.lower(): k for k in row}
        pos_key = next((lower_map[c] for c in _POS_KEY_CANDIDATES if c in lower_map), None)
        if pos_key is None or not str(row[pos_key]).strip():
            raise ValueError(
                f"Position map row is missing a position column ({', '.join(_POS_KEY_CANDIDATES)}): {row}"
            )
        pos = _normalize_pos_id(row[pos_key])
        if pos in seen:
            raise ValueError(f"Duplicate position {pos!r} in position map {map_path}")
        seen.add(pos)

        cond_key = next((lower_map[c] for c in _COND_KEY_CANDIDATES if c in lower_map), None)
        condition = str(row[cond_key]).strip() if cond_key is not None and row[cond_key] is not None else ""
        label_key = lower_map.get("label")
        label = str(row[label_key]).strip() if label_key and row[label_key] else (
            f"Pos {pos} · {condition}" if condition else f"Pos {pos}"
        )

        extras = {}
        skip_keys = {pos_key, label_key} - {None}
        actual_strain = ""
        for k, v in row.items():
            if k in skip_keys or v is None or v == "":
                continue
            if k.lower() == "strain":
                actual_strain = str(v).strip()
                continue
            if k == cond_key and k.lower() == "condition":
                continue
            extras[k] = v

        entry = {
            "pos": pos,
            "condition": condition,
            "strain": actual_strain or condition,
            "label": label,
            **extras,
        }
        entries.append(entry)

    entries.sort(key=lambda e: (natural_key(e["pos"]), e["pos"]))
    return entries


def discover_raw_experiment(
    raw_root: str | Path,
    *,
    file_pattern: str | None = None,
    structure_channel: str | None = None,
    frame_interval_s: float | None = None,
    frame_origin: int | None = None,
    z_slice: int | None = None,
) -> dict[str, Any]:
    """Discover positions, channels, frames, and timestamps under ``raw_root``.

    Supports Micro-Manager ``Pos*/metadata.txt`` (using exact ``ElapsedTime-ms``),
    outer folders wrapping a single Micro-Manager acquisition subfolder
    (``Outer/Acq_1/Pos0/...``), standard ``Pos<N>/<Channel>/img_<T>.tif`` trees,
    flat ``Pos<N>/img_<T>_<Channel>_*.tif``, or an explicit regex ``file_pattern``
    with named ``field``, ``frame``, and ``channel`` groups.
    """
    requested_root = Path(raw_root).resolve()
    if not requested_root.is_dir():
        raise FileNotFoundError(f"Raw folder not found: {requested_root}")

    root = requested_root if file_pattern else _resolve_acquisition_root(requested_root)

    patterns = [re.compile(file_pattern)] if file_pattern else list(_DEFAULT_PATTERNS)
    if file_pattern:
        if not {"field", "frame", "channel"} <= patterns[0].groupindex.keys():
            raise ValueError("file_pattern must define named (?P<field>...), (?P<frame>...), and (?P<channel>...) groups")

    # 1. Read Micro-Manager metadata.txt files when present (authoritative paths + ElapsedTime-ms)
    mm_files = sorted(root.glob("Pos*/metadata.txt"), key=lambda p: natural_key(p.parent.name))
    by_field: dict[str, dict[str, dict[int, Path]]] = defaultdict(lambda: defaultdict(dict))
    times_by_field_ch: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    used_mm = False

    if mm_files and not file_pattern:
        for mf in mm_files:
            rows = micromanager.read_position(mf, z_slice=z_slice)
            for r in rows:
                img_path = root / r["file"]
                if img_path.is_file():
                    pos = _normalize_pos_id(r["field"])
                    if r["frame"] in by_field[pos][r["channel"]]:
                        raise ValueError(f"Duplicate normalized position {pos} for {r['file']}")
                    by_field[pos][r["channel"]][int(r["frame"])] = img_path
                    times_by_field_ch[pos][r["channel"]][int(r["frame"])] = float(r["time_s"])
                    used_mm = True

    if z_slice is not None and (not mm_files or file_pattern):
        raise ValueError("z_slice requires Micro-Manager metadata discovery")
    if not by_field and z_slice is None:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
                continue
            rel = path.relative_to(root).as_posix()
            match = None
            for pat in patterns:
                match = pat.fullmatch(rel)
                if match:
                    break
            if not match:
                continue
            pos = _normalize_pos_id(match["field"])
            ch = match["channel"].strip()
            frame = int(match["frame"])
            if frame in by_field[pos][ch]:
                raise ValueError(f"Duplicate frame {frame} for Pos {pos} channel {ch!r}: {rel}")
            by_field[pos][ch][frame] = path

    if not by_field:
        raise ValueError(
            f"No 2D TIFFs matched in {root}. Provide --file-pattern with (?P<field>...), (?P<frame>...), (?P<channel>...)."
        )

    all_channels = sorted({ch for ch_map in by_field.values() for ch in ch_map})
    if structure_channel is None:
        structure = _pick_structure_channel(all_channels)
    else:
        if structure_channel not in all_channels:
            raise ValueError(f"Structure channel {structure_channel!r} not found (discovered: {all_channels})")
        structure = structure_channel

    fields_sorted = sorted(by_field.keys(), key=lambda p: (natural_key(p), p))
    field_summaries = {}
    for pos in fields_sorted:
        ch_map = by_field[pos]
        frames = sorted({fr for fr_map in ch_map.values() for fr in fr_map})
        origin = frames[0] if frame_origin is None else frame_origin
        t_list: list[float | None] = []
        for fr in frames:
            t_val = None
            if used_mm:
                t_val = times_by_field_ch[pos].get(structure, {}).get(fr)
                if t_val is None:
                    for ch in ch_map:
                        t_val = times_by_field_ch[pos].get(ch, {}).get(fr)
                        if t_val is not None:
                            break
            elif frame_interval_s is not None:
                t_val = float((fr - origin) * frame_interval_s)
            t_list.append(t_val)
        field_summaries[pos] = {
            "frames": frames,
            "times": t_list,
            "channels": {ch: sorted(fr_map.keys()) for ch, fr_map in ch_map.items()},
            "paths": {ch: dict(fr_map) for ch, fr_map in ch_map.items()},
        }

    return {
        "raw_root": str(root),
        "structure_channel": structure,
        "channels": all_channels,
        "fields": fields_sorted,
        "field_data": field_summaries,
        "used_micromanager_metadata": used_mm,
    }


def _threshold_colony_mask(plane: np.ndarray, *, dark_cells: bool = True) -> np.ndarray:
    """Fast background-subtracted colony mask for phase-contrast frames."""
    arr = np.asarray(plane, dtype=np.float32)
    bg = ndimage.gaussian_filter(arr, sigma=12.0)
    diff = (bg - arr) if dark_cells else (arr - bg)
    mad = float(np.median(np.abs(diff - np.median(diff)))) * 1.4826
    thresh = max(float(np.median(diff)) + 3.5 * max(mad, 1.0), 1e-3)
    mask = diff > thresh
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=1)
    return mask


MASK_STATUS_WARNINGS = {
    "ring_unresolved": "a colony has a hole that looks like agar or a bright centre; the hole is not measured",
    "background_unreliable": "too little colony-free area to find the background; colonies may be missed or measured as rings",
}


def _colony_mask(plane: np.ndarray) -> tuple[np.ndarray, str]:
    """Colony mask for fluorescence, with large colonies measured whole instead of as a rim.

    ``_threshold_colony_mask`` compares each pixel with its sigma=12 px surroundings, so the centre of
    a colony wider than that is its own background and drops out. Here the background is a smooth
    surface fitted to the pixels outside the colonies. An object is replaced only if it is larger than
    a 30 px radius disc and the threshold mask covers under 90% of it; others keep that mask exactly.
    A colony too faint to have any pixel in the threshold mask is still missed.

    The status is ``ok``, ``hollow_corrected`` (at least one colony replaced), ``ring_unresolved`` (a
    large object still encloses a hole, which is left empty) or ``background_unreliable`` (too little
    colony-free area, or so many colonies that the threshold mask misses them).

    Founder detection must keep ``_threshold_colony_mask``: filling would join neighbouring cells.
    """
    arr = np.asarray(plane, dtype=np.float32)
    rim_mask = _threshold_colony_mask(arr)
    outside = ~ndimage.maximum_filter(ndimage.binary_fill_holes(rim_mask), 17)
    if outside.mean() < 0.2:
        return rim_mask, "background_unreliable"

    height, width = arr.shape
    step = min(8, max(1, min(height, width) // 32))
    smooth = ndimage.uniform_filter(arr, 5)
    grid_y = np.arange(0, height, step, dtype=np.float32)[:, None] / height - 0.5
    grid_x = np.arange(0, width, step, dtype=np.float32)[None, :] / width - 0.5
    y, x = np.broadcast_arrays(grid_y, grid_x)
    terms = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1)
    values, candidates = smooth[::step, ::step], outside[::step, ::step]

    def fit(keep, n_terms=6):
        c = np.linalg.lstsq(terms[keep][:, :n_terms], values[keep], rcond=None)[0]
        residual = values - terms[..., :n_terms] @ c
        centred = residual[keep] - np.median(residual[keep])
        return c, residual, 1.4826 * float(np.median(np.abs(centred))) + 1e-6

    # Leave out colonies that the threshold mask missed: first against a plane, because a curved surface
    # can bend into a faint colony, then against the full surface.
    for n_terms in (3, 6):
        candidates = candidates & ~_separate_dark_class(fit(candidates, n_terms)[1], candidates)
    keep = candidates
    for _ in range(4):
        if keep.sum() < 4 * terms.shape[-1]:
            return rim_mask, "background_unreliable"
        coefficients, residual, noise = fit(keep)
        keep = candidates & (np.abs(residual) < 4 * noise)

    c0, cx, cy, cxx, cyy, cxy = coefficients.astype(np.float32)
    full_y = np.arange(height, dtype=np.float32)[:, None] / height - 0.5
    full_x = np.arange(width, dtype=np.float32)[None, :] / width - 0.5
    darkness = (c0 + cy * full_y + cyy * full_y ** 2) + (cx + cxy * full_y) * full_x + cxx * full_x ** 2 - smooth

    # Within each dark region, a colony is every pixel at least half as dark as that region's rim.
    regions, n_regions = ndimage.label((darkness > 4 * noise) | rim_mask)
    region_area = np.bincount(regions.ravel(), minlength=n_regions + 1)
    minimum_area = np.pi * 30 ** 2
    mask, status = rim_mask.copy(), "ok"
    for region_id, box in enumerate(ndimage.find_objects(regions), start=1):
        if region_area[region_id] <= minimum_area:
            continue
        region, rim = regions[box] == region_id, rim_mask[box]
        rim_pixels = region & rim
        if not rim_pixels.any():
            continue
        half_dark = max(0.5 * float(np.median(darkness[box][rim_pixels])), 4 * noise)
        objects, n_objects = ndimage.label(rim_pixels | (region & (darkness[box] > half_dark)))
        area = np.bincount(objects.ravel(), minlength=n_objects + 1)
        rim_area = np.bincount(objects[rim_pixels], minlength=n_objects + 1)
        for object_id in np.flatnonzero(area > minimum_area):
            if object_id == 0 or rim_area[object_id] == 0:
                continue
            whole = objects == object_id
            if rim_area[object_id] < 0.9 * area[object_id]:
                mask[box] |= whole
                status = "hollow_corrected" if status == "ok" else status
            if ndimage.binary_fill_holes(whole).sum() > 1.1 * area[object_id]:
                status = "ring_unresolved"

    unmasked = ~mask[::step, ::step]
    if (_separate_dark_class(residual, unmasked)).mean() > 0.1:
        return rim_mask, "background_unreliable"
    return mask, status


def _separate_dark_class(residual: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Pixels in ``where`` forming a dark class clearly separate from the rest; empty if there is none.

    The best split of noise or of a smooth gradient separates two halves by under 3.5 times their
    spread. Colonies have sharp edges and separate by far more.
    """
    values = residual[where]
    if values.size < 2 or np.ptp(values) <= 1e-6 * max(1.0, float(np.abs(values).max())):
        return np.zeros_like(where)
    dark = residual <= threshold_otsu(values)
    low, high = residual[where & dark], residual[where & ~dark]
    if not low.size or not high.size:
        return np.zeros_like(where)
    spread = np.sqrt((low.var() * low.size + high.var() * high.size) / values.size)
    return where & dark if high.mean() - low.mean() > 5 * spread else np.zeros_like(where)


def _build_sources(field_info: dict[str, Any], structure: str):
    frames = field_info["frames"]
    frame_to_idx = {fr: idx for idx, fr in enumerate(frames)}
    channels_ordered = list(dict.fromkeys([structure, *field_info["channels"].keys()]))
    sources = {}
    for ch in channels_ordered:
        if ch not in field_info["paths"]:
            continue
        fr_paths = field_info["paths"][ch]
        acquired_idx = sorted(frame_to_idx[fr] for fr in fr_paths)
        idx_to_path = {frame_to_idx[fr]: p for fr, p in fr_paths.items()}
        sources[ch] = (acquired_idx, lambda idx, m=idx_to_path: tifffile.imread(m[idx]))
    return sources


@dataclass(frozen=True)
class PresetSpec:
    name: str
    description: str
    runner: Callable[..., dict[str, Any]]
    requires_masks: bool = False


PRESETS: dict[str, PresetSpec] = {}


def register_preset(
    name: str,
    runner: Callable[..., dict[str, Any]],
    *,
    description: str,
    requires_masks: bool = False,
) -> PresetSpec:
    """Register a built-in or custom (agent-supplied) onboarding analysis preset."""
    spec = PresetSpec(name=name, description=description, runner=runner, requires_masks=requires_masks)
    PRESETS[name] = spec
    return spec


def list_presets() -> list[dict[str, Any]]:
    return [
        {"name": p.name, "description": p.description, "requires_masks": p.requires_masks}
        for p in PRESETS.values()
    ]


def _emit_progress(ctx: dict[str, Any], message: str) -> None:
    cb = ctx.get("progress_cb")
    if cb is not None:
        try:
            cb(message)
        except Exception:
            pass
    if ctx.get("log_progress"):
        print(message, file=sys.stderr, flush=True)


def _check_cancelled(ctx: dict[str, Any]) -> None:
    ev = ctx.get("cancel_event")
    if ev is not None and ev.is_set():
        raise RuntimeError("Job cancelled")


def _cache_focus_metadata(sources, structure, n_frames, monitor):
    """Score remaining frames in acquisition order as the cache reads each plane."""
    scores = [None] * n_frames
    statuses = [None] * n_frames  # "scored", or "not_assessable" without enough cells to judge focus
    defocused = []
    if structure in sources:
        indices, read = sources[structure]
        ordinals = {idx: ordinal for ordinal, idx in enumerate(indices)}
        for ordinal, ratio in monitor.focus_scores.items():
            scores[indices[ordinal]] = round(ratio, 3)
        for ordinal, status in monitor.focus_status.items():
            statuses[indices[ordinal]] = status
        defocused.extend(indices[i] for i in monitor.defocused_frames)

        def read_with_focus(idx):
            plane = read(idx)
            ordinal = ordinals[idx]
            if ordinal > monitor.last_frame:
                if not monitor.check_focus(ordinal, plane):
                    defocused.append(idx)
                if ordinal in monitor.focus_scores:
                    scores[idx] = round(monitor.focus_scores[ordinal], 3)
                statuses[idx] = monitor.focus_status.get(ordinal)
            return plane

        sources[structure] = (indices, read_with_focus)
    return {"focus_scores": scores, "focus_status": statuses, "defocused_frames": defocused}


def effective_min_cell_area(
    requested: int | None, masks_dir: str | Path | None, default: int = TrackerConfig.min_cell_area_px,
) -> tuple[int, str]:
    """Return ``(cutoff_px, source)`` for small-fragment merging.

    User-supplied masks are used as given unless a cutoff was requested explicitly; ``0`` disables
    merging. ``source`` is ``"explicit"``, ``"default"`` or ``"disabled_for_masks_dir"``.
    """
    if requested is not None:
        return int(requested), "explicit"
    if masks_dir:
        return 0, "disabled_for_masks_dir"
    return int(default), "default"


def validate_model_options(
    pretrained_model: str | Path | None, min_cell_area_px: int | None,
) -> tuple[str | None, int | None]:
    model = Path(pretrained_model).resolve() if pretrained_model else None
    if model is not None and not model.is_file():
        raise ValueError(f"Pretrained model file does not exist: {model}")
    if min_cell_area_px is not None:
        if type(min_cell_area_px) is not int or min_cell_area_px <= 0:
            raise ValueError("min_cell_area_px must be a positive integer")
    return str(model) if model else None, min_cell_area_px


def _run_raw_viewer(ctx: dict[str, Any]) -> dict[str, Any]:
    """Preset: build a raw Position Viewer cache with zero segmentation."""
    out_dir = Path(ctx["cache_dir"])
    structure = ctx["discovery"]["structure_channel"]
    entries = ctx["entries"]
    n_pos = len(entries)
    entries_out = []
    with _new_cache(out_dir) as root:
        for pos_idx, entry in enumerate(entries, start=1):
            _check_cancelled(ctx)
            pos = entry["pos"]
            finfo = ctx["discovery"]["field_data"][pos]
            _emit_progress(ctx, f"[{pos_idx}/{n_pos}] Pos {pos}: building raw viewer cache ({len(finfo['frames'])} frames)…")
            sources = _build_sources(finfo, structure)
            _write_position(
                root,
                entry,
                finfo["times"],
                [],
                sources,
                lambda _frame: ({}, [], None),
                tracking={
                    "frames": finfo["frames"],
                    "structure_channel": structure,
                    "preset": "raw_viewer",
                    "pretrained_model": ctx.get("pretrained_model"),
                    "min_cell_area_px": ctx.get("min_cell_area_px_effective", ctx.get("min_cell_area_px")),
                    **_cache_focus_metadata(sources, structure, len(finfo["frames"]), FocusMonitor(TrackerConfig())),
                },
            )
            entries_out.append(entry)
        _write_json(root / "positions.json", entries_out)
    return {"preset": "raw_viewer", "cache_dir": str(out_dir), "positions": len(entries_out)}


def _run_colony_fluorescence(ctx: dict[str, Any]) -> dict[str, Any]:
    """Preset: segment colonies per frame, export fluorescence CSV + colony mask overlays."""
    out_dir = Path(ctx["cache_dir"])
    metrics_out = Path(ctx["out_dir"]) / "colony_fluorescence.csv"
    structure = ctx["discovery"]["structure_channel"]
    masks_dir = ctx.get("masks_dir")
    entries = ctx["entries"]
    n_pos = len(entries)
    entries_out = []
    csv_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    fluor_channels = [ch for ch in ctx["discovery"]["channels"] if ch != structure]

    with _new_cache(out_dir) as root:
        for pos_idx, entry in enumerate(entries, start=1):
            _check_cancelled(ctx)
            pos = entry["pos"]
            finfo = ctx["discovery"]["field_data"][pos]
            frames = finfo["frames"]
            times = finfo["times"]
            _emit_progress(ctx, f"[{pos_idx}/{n_pos}] Pos {pos}: measuring colony area & fluorescence ({len(frames)} frames)…")
            sources = _build_sources(finfo, structure)
            structure_frames = finfo["channels"].get(structure, [])
            indices = sources.get(structure, ([], None))[0]
            pre_masks = _load_mask_stack(masks_dir, pos, structure_frames, ctx["mask_numbering"], ctx["mask_frame_pattern"])
            colony_stack = {}
            mask_statuses: dict[str, int] = {}

            for ordinal, (idx, fr) in enumerate(zip(indices, structure_frames)):
                _check_cancelled(ctx)
                if pre_masks is not None:
                    mask, mask_status = pre_masks[ordinal] > 0, "precomputed"
                else:
                    phase_path = finfo["paths"][structure][fr]
                    mask, mask_status = _colony_mask(tifffile.imread(phase_path))
                mask_statuses[mask_status] = mask_statuses.get(mask_status, 0) + 1
                colony_stack[idx] = mask
                area_px = int(mask.sum())
                bg_mask = ~ndimage.binary_dilation(mask, iterations=4)
                row: dict[str, Any] = {
                    "pos": pos,
                    "condition": entry.get("condition") or entry.get("strain", ""),
                    "strain": entry.get("strain", ""),
                    "frame_idx": idx,
                    "frame": fr,
                    "time_s": times[idx] if times[idx] is not None else "",
                    "colony_area_px": area_px,
                    "mask_status": mask_status,
                }
                for ch in fluor_channels:
                    path = finfo["paths"].get(ch, {}).get(fr)
                    if path is None:
                        continue
                    img = tifffile.imread(path).astype(np.float64)
                    background = float(np.median(img[bg_mask])) if bg_mask.any() else None
                    status = "ok"
                    if not area_px:
                        status = "empty_mask"
                    elif background is None:
                        status = "background_unavailable"
                    row[f"{ch}_status"] = status
                    row[f"{ch}_bg_median"] = round(background, 3) if background is not None else None
                    net = img[mask] - background if status == "ok" else None
                    row[f"{ch}_mean_net"] = round(float(net.mean()), 3) if net is not None else None
                    row[f"{ch}_sum_net"] = round(float(net.sum()), 3) if net is not None else None
                csv_rows.append(row)

            for status, meaning in MASK_STATUS_WARNINGS.items():
                if status in mask_statuses:
                    warnings.append(f"Pos {pos}: {status} in {mask_statuses[status]} of {len(indices)} frames: {meaning}")
                    _emit_progress(ctx, f"[{pos_idx}/{n_pos}] WARNING {warnings[-1]}")

            _write_position(
                root,
                entry,
                times,
                [],
                sources,
                lambda _frame: ({}, [], None),
                colony_masks=lambda idx, st=colony_stack: st.get(idx),
                tracking={
                    "frames": frames,
                    "structure_channel": structure,
                    "preset": "colony_fluorescence",
                    "mask_status": mask_statuses,
                },
            )
            entries_out.append(entry)
        _write_json(root / "positions.json", entries_out)

    if csv_rows:
        fieldnames = list(dict.fromkeys(k for r in csv_rows for k in r.keys()))
        with metrics_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    return {
        "preset": "colony_fluorescence",
        "cache_dir": str(out_dir),
        "positions": len(entries_out),
        "colony_fluorescence_csv": str(metrics_out),
        "n_rows": len(csv_rows),
        "warnings": warnings,
    }


_F0_SCORE_COLUMNS = (
    ("length_px", "f0_length_px"),
    ("solidity0", "f0_solidity0"),
    ("notch_ratio", "f0_notch_ratio"),
    ("refractility0", "f0_refractility0"),
    ("baseline_yfp_net", "f0_baseline_yfp_net"),
    ("doublet_score", "f0_doublet_score"),
)


def _run_founder_v2(ctx: dict[str, Any], *, pretrained_model: str | Path | None = None,
                    min_cell_area_px: int | None = None) -> dict[str, Any]:
    """Preset: FieldTracker founder tracking, lag times, overlays, and Explorer metrics CSV.

    When ``masks_dir`` is omitted and ``use_omnipose=True``, loads ``bact_phase_omni``
    once via :class:`~microscopy.fast_omnipose.FastOmniposeRunner` inside a shared
    GPU lock session and runs stop-on-event packed active-ROI mosaic segmentation
    frame by frame, retiring completed founders immediately.
    """
    out_dir = Path(ctx["cache_dir"])
    metrics_out = Path(ctx["out_dir"]) / "explorer_metrics.csv"
    structure = ctx["discovery"]["structure_channel"]
    masks_dir = ctx.get("masks_dir")
    tcfg = ctx.get("tracker_config") or TrackerConfig()
    pretrained_model, min_cell_area_px = validate_model_options(
        pretrained_model if pretrained_model is not None else ctx.get("pretrained_model"),
        min_cell_area_px if min_cell_area_px is not None else ctx.get("min_cell_area_px"),
    )
    effective_area, area_source = effective_min_cell_area(min_cell_area_px, masks_dir, tcfg.min_cell_area_px)
    tcfg = replace(tcfg, min_cell_area_px=effective_area)
    use_omnipose = bool(ctx.get("use_omnipose", True))
    allow_fallback = bool(ctx.get("allow_threshold_fallback", False))

    fluor_channels = [ch for ch in ctx["discovery"]["channels"] if ch != structure]
    yfp_ch = next((ch for ch in fluor_channels if any(k in ch.lower() for k in ("yfp", "gfp", "cfp"))), None)

    entries = ctx["entries"]
    n_pos = len(entries)
    entries_out = []
    metric_rows: list[dict[str, Any]] = []
    segmentation_methods: dict[str, str] = {}
    fallback_reasons: dict[str, str] = {}
    total_founders = 0

    omni_runner = None
    omni_helpers: dict[str, Any] | None = None
    omni_init_error: str | None = None

    with ExitStack() as stack:
        root = stack.enter_context(_new_cache(out_dir))

        def _ensure_omnipose_runner():
            nonlocal omni_runner, omni_helpers, omni_init_error
            if omni_runner is not None:
                return omni_runner, omni_helpers
            if omni_init_error is not None:
                raise RuntimeError(omni_init_error)
            try:
                from . import fast_omnipose as _fo

                runner = _fo.FastOmniposeRunner(
                    model_type="bact_phase_omni", gpu=True, cfg=tcfg, pretrained_model=pretrained_model
                )
                _emit_progress(ctx, f"Acquiring GPU lock and loading Omnipose ({pretrained_model or 'bact_phase_omni'})…")
                stack.enter_context(runner.gpu_session("founder_v2"))
                t_load = runner.load_model()
                _emit_progress(ctx, f"Omnipose ready ({t_load:.1f}s) — starting {n_pos} position(s)…")
                omni_runner = runner
                omni_helpers = {
                    "normalize_frame_quantiles": _fo.normalize_frame_quantiles,
                    "normalize_array": _fo.normalize_array,
                    "pack_active_rois": _fo.pack_active_rois,
                    "unpack_mosaic_labels": _fo.unpack_mosaic_labels,
                }
                return omni_runner, omni_helpers
            except Exception as exc:
                omni_init_error = str(exc)
                raise

        try:
            for pos_idx, entry in enumerate(entries, start=1):
                _check_cancelled(ctx)
                pos = entry["pos"]
                finfo = ctx["discovery"]["field_data"][pos]
                pi_ch = pick_pi_channel([ch for ch in fluor_channels if ch in finfo["channels"]])
                frames = finfo["channels"].get(structure, [])
                times = finfo["times"]
                n_frames = len(frames)
                sources = _build_sources(finfo, structure)
                indices = sources.get(structure, ([], None))[0]
                ordinal_by_idx = {idx: i for i, idx in enumerate(indices)}
                pos_t0 = time.perf_counter()

                if n_frames == 0:
                    _write_position(
                        root,
                        entry,
                        times,
                        [],
                        sources,
                        lambda _frame: ({}, [], None),
                        tracking={
                            "frames": finfo["frames"],
                            "structure_channel": structure,
                            "preset": "founder_v2",
                            "pi_channel": pi_ch,
                            "pretrained_model": pretrained_model,
                            "min_cell_area_px": tcfg.min_cell_area_px,
                            "min_cell_area_px_source": area_source,
                            "focus_scores": [None] * len(times),
                            "defocused_frames": [],
                            "segmentation_method": "none",
                        },
                    )
                    entries_out.append(entry)
                    continue

                def _read_phase(idx: int, _fi=finfo, _frs=frames, _st=structure) -> np.ndarray:
                    return tifffile.imread(_fi["paths"][_st][_frs[idx]])

                def _read_pi(idx: int, _fi=finfo, _frs=frames, _pch=pi_ch) -> np.ndarray | None:
                    if not _pch or _pch not in _fi["paths"]:
                        return None
                    p = _fi["paths"][_pch].get(_frs[idx])
                    return tifffile.imread(p) if p is not None else None

                yfp0 = None
                if yfp_ch and yfp_ch in finfo["paths"] and frames[0] in finfo["paths"][yfp_ch]:
                    yfp0 = tifffile.imread(finfo["paths"][yfp_ch][frames[0]])

                frame_polys: list[list[tuple[int, list[Any]]] | None] = [None] * n_frames
                frame_fg_masks: list[np.ndarray | None] = [None] * n_frames

                pre_masks = _load_mask_stack(masks_dir, pos, frames, ctx["mask_numbering"], ctx["mask_frame_pattern"])
                use_fast_omni = False
                if pre_masks is not None:
                    seg_method = "precomputed_masks"
                    _emit_progress(ctx, f"[{pos_idx}/{n_pos}] Pos {pos}: tracking {n_frames} frames (precomputed masks)…")
                elif use_omnipose:
                    try:
                        runner, helpers = _ensure_omnipose_runner()
                        use_fast_omni = True
                        seg_method = "omnipose"
                        _emit_progress(
                            ctx,
                            f"[{pos_idx}/{n_pos}] Pos {pos}: segmenting & tracking up to {n_frames} frames (Omnipose GPU)…",
                        )
                    except Exception as exc:
                        if not allow_fallback:
                            raise RuntimeError(
                                f"founder_v2 requires --masks-dir or Omnipose GPU for Pos {pos}: {exc}"
                            ) from exc
                        fallback_reasons[pos] = str(exc)
                        seg_method = "threshold_fallback"
                        _emit_progress(
                            ctx,
                            f"[{pos_idx}/{n_pos}] Pos {pos}: Omnipose unavailable, using threshold fallback ({n_frames} frames)…",
                        )
                else:
                    seg_method = "threshold_fallback"
                    _emit_progress(
                        ctx,
                        f"[{pos_idx}/{n_pos}] Pos {pos}: tracking {n_frames} frames (CPU threshold)…",
                    )

                segmentation_methods[pos] = seg_method

                ph0 = _read_phase(0)
                pi0 = _read_pi(0)
                H, W = ph0.shape[:2]

                if use_fast_omni:
                    assert omni_runner is not None and omni_helpers is not None
                    lo0, hi0, _ = omni_helpers["normalize_frame_quantiles"](ph0)
                    norm0 = omni_helpers["normalize_array"](ph0, lo0, hi0)
                    l0, _, _ = omni_runner.segment_normalized_fp32(norm0)
                    l0 = np.asarray(l0, dtype=np.int32)
                elif pre_masks is not None:
                    l0 = np.asarray(pre_masks[0], dtype=np.int32)
                else:
                    l0 = ndimage.label(_threshold_colony_mask(ph0))[0].astype(np.int32)

                if not use_fast_omni:
                    l0 = merge_small_labels(l0, tcfg.min_cell_area_px)
                frame_polys[0] = list(_label_polygons(l0))
                frame_fg_masks[0] = l0 > 0

                tracked_items, excluded_items = group_frame0_founders(
                    l0,
                    phase0=ph0,
                    dark_ratio_max=tcfg.dark_ratio_max,
                )
                included_map = {}
                tracked_with_ids = []
                s_num = 0
                d_num = 0
                for item in tracked_items:
                    if item.get("is_doublet"):
                        d_num += 1
                        fid = f"D{d_num}"
                    else:
                        s_num += 1
                        fid = f"F{s_num}"
                    included_map[fid] = item["seeds"]
                    tracked_with_ids.append((fid, item))

                tracker = FieldTracker(
                    l0,
                    included_map,
                    phase0=ph0,
                    pi0=pi0,
                    yfp0=yfp0,
                    cfg=tcfg,
                )
                del l0, ph0, pi0

                frames_segmented = 1
                min_roi_size = int(getattr(omni_runner, "min_roi_size", 160)) if use_fast_omni else 160
                context_pad = int(getattr(omni_runner, "context_pad", 16)) if use_fast_omni else 16

                for f_idx in range(1, n_frames):
                    _check_cancelled(ctx)
                    n_active = len(tracker.active_ids())
                    if n_active == 0:
                        break
                    ph_f = _read_phase(f_idx)
                    pi_f = _read_pi(f_idx)

                    if use_fast_omni:
                        assert omni_runner is not None and omni_helpers is not None
                        is_focused, dy, dx = tracker.check_focus_and_shift(f_idx, ph_f)
                        if not is_focused:
                            tracker.pause_defocused(f_idx)
                            continue
                        bboxes = tracker.active_bboxes(next_dy=dy, next_dx=dx, pad=tcfg.pad)
                        if not bboxes:
                            break
                        lo_f, hi_f, bg_f = omni_helpers["normalize_frame_quantiles"](ph_f)
                        canvas, placements, _ = omni_helpers["pack_active_rois"](
                            ph_f,
                            bboxes,
                            lo=lo_f,
                            hi=hi_f,
                            bg_median=bg_f,
                            min_roi_size=min_roi_size,
                            context_pad=context_pad,
                        )
                        m_canvas, _, _ = omni_runner.segment_normalized_fp32(canvas)
                        lbl_f = omni_helpers["unpack_mosaic_labels"](
                            m_canvas,
                            placements,
                            (H, W),
                            phase_image=ph_f,
                            dark_ratio_max=tcfg.dark_ratio_max,
                            min_cell_area_px=tcfg.min_cell_area_px,
                        )
                        tracker.step(
                            f_idx,
                            lbl_f,
                            phase_image=ph_f,
                            pi_image=pi_f,
                            shift_override=(dy, dx),
                            dark_filter_applied=True,
                            force_focused=True,
                        )
                        frames_segmented += 1
                    else:
                        if pre_masks is not None:
                            lbl_f = np.asarray(pre_masks[f_idx], dtype=np.int32)
                        else:
                            lbl_f = ndimage.label(_threshold_colony_mask(ph_f))[0].astype(np.int32)
                        lbl_f = merge_small_labels(lbl_f, tcfg.min_cell_area_px)
                        tracker.step(
                            f_idx,
                            lbl_f,
                            phase_image=ph_f,
                            pi_image=pi_f,
                        )
                        frames_segmented += 1

                    frame_polys[f_idx] = list(_label_polygons(lbl_f))
                    frame_fg_masks[f_idx] = lbl_f > 0

                    if f_idx % 25 == 0:
                        _emit_progress(
                            ctx,
                            f"[{pos_idx}/{n_pos}] Pos {pos}: frame {f_idx}/{n_frames - 1} ({len(tracker.active_ids())} active)",
                        )

                results = tracker.finish(recording_last_frame=n_frames - 1)
                assigned_labels_by_frame: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(n_frames)]
                records: list[dict[str, Any]] = []

                def viewer_index(ordinal):
                    return indices[ordinal] if ordinal is not None and ordinal >= 0 else ordinal

                dec_map = {
                    "division": "divided",
                    "lost": "unresolved",
                    "no_division": "not_grown",
                    "pi_positive_death": "pi_positive_death",
                    "ghost_lysis": "unresolved",
                }
                for fid, item in tracked_with_ids:
                    res = results[fid]
                    rec_idx = len(records)
                    vdec = dec_map.get(res.decision, res.decision)
                    rec: dict[str, Any] = {
                        "founder_id": fid,
                        "x": round(float(item["x"]), 1),
                        "y": round(float(item["y"]), 1),
                        "decision": vdec,
                        "reviewed": False,
                        "is_doublet": bool(item.get("is_doublet")),
                        "initial_count": int(item.get("initial_count", 1)),
                        "baseline_frame": indices[0],
                        "last_single_frame": viewer_index(res.lower_frame) if vdec == "divided" else None,
                        "division_frame": viewer_index(res.upper_frame) if vdec == "divided" else None,
                        "last_valid_frame": viewer_index(res.last_identity_frame),
                        "event_frame": viewer_index(res.event_frame),
                        "tracking_end_reason": res.tracking_end_reason,
                        "pi_status": res.pi_status,
                        "pi_0": res.pi_0,
                        "pi_max": res.pi_max,
                        "pi_last": res.pi_last,
                        "pi_surge_max": res.pi_surge_max,
                        "pi_surge_frame": viewer_index(res.pi_surge_frame),
                        "pi_high_frame": viewer_index(res.pi_high_frame),
                        "area0": res.area0,
                        "max_area": res.max_area,
                        "last_area": res.last_area,
                        "growth_ratio": res.growth_ratio,
                        "elongation_ratio": res.elongation_ratio,
                        "r_0": res.r_0,
                        "r_last": res.r_last,
                        "r_post": res.r_post,
                        "delta_r": res.delta_r,
                        "flags": list(res.flags),
                    }
                    f0_scores = res.frame0_scores or {}
                    for src_key, dst_key in _F0_SCORE_COLUMNS:
                        val = f0_scores.get(src_key)
                        if val is not None:
                            rec[dst_key] = val
                    records.append(rec)
                    for lbl in item.get("label_ids", ()):
                        assigned_labels_by_frame[0][int(lbl)].append(rec_idx)
                    for f_idx, lbls in (res.frame_labels or {}).items():
                        if 0 <= int(f_idx) < n_frames:
                            for lbl in lbls:
                                assigned_labels_by_frame[int(f_idx)][int(lbl)].append(rec_idx)
                    mrow: dict[str, Any] = {
                        "pos": pos,
                        "condition": entry.get("condition") or entry.get("strain", ""),
                        "strain": entry.get("strain", ""),
                        "founder_id": fid,
                        "decision": res.decision,
                        "event_frame": viewer_index(res.event_frame),
                        "area0": res.area0,
                        "max_area": res.max_area,
                        "last_area": res.last_area,
                        "growth_ratio": res.growth_ratio,
                        "elongation_ratio": res.elongation_ratio,
                        "pi_0": res.pi_0,
                        "pi_max": res.pi_max,
                        "pi_last": res.pi_last,
                        "pi_surge_max": res.pi_surge_max,
                        "r_0": res.r_0,
                        "r_last": res.r_last,
                        "r_post": res.r_post,
                        "delta_r": res.delta_r,
                        "flags": " ".join(res.flags),
                        "segmentation_method": seg_method,
                    }
                    for src_key, dst_key in _F0_SCORE_COLUMNS:
                        val = f0_scores.get(src_key)
                        if val is not None:
                            mrow[dst_key] = val
                    metric_rows.append(mrow)

                for ex_idx, ex in enumerate(excluded_items, start=1):
                    rec_idx = len(records)
                    records.append({
                        "founder_id": f"E{ex_idx}",
                        "x": round(float(ex["x"]), 1),
                        "y": round(float(ex["y"]), 1),
                        "decision": "excluded",
                        "reviewed": False,
                        "is_doublet": False,
                        "baseline_frame": indices[0],
                        "event_frame": indices[0],
                        "excluded_reason": ex.get("reason", "excluded"),
                    })
                    for lbl in ex.get("label_ids", ()):
                        assigned_labels_by_frame[0][int(lbl)].append(rec_idx)

                total_founders += len(records)
                seg_dt = time.perf_counter() - pos_t0
                _emit_progress(
                    ctx,
                    f"[{pos_idx}/{n_pos}] Pos {pos}: {len(tracked_with_ids)} tracked + {len(excluded_items)} excl "
                    f"({frames_segmented}/{n_frames} frames in {seg_dt:.1f}s) — writing viewer cache…",
                )

                def overlays(idx, polys_by_frame=frame_polys, fg_by_frame=frame_fg_masks, own=assigned_labels_by_frame):
                    if idx not in ordinal_by_idx:
                        return {}, [], None
                    idx = ordinal_by_idx[idx]
                    polys_list = polys_by_frame[idx]
                    fg_mask = fg_by_frame[idx]
                    if polys_list is None:
                        return {}, [], fg_mask
                    owners = own[idx]
                    assigned = defaultdict(list)
                    unassigned = []
                    for lbl, polys in polys_list:
                        if lbl in owners:
                            for r_idx in owners[lbl]:
                                assigned[r_idx].extend(polys)
                        else:
                            unassigned.extend(polys)
                    return dict(assigned), unassigned, fg_mask

                _write_position(
                    root,
                    entry,
                    times,
                    records,
                    sources,
                    overlays,
                    tracking={
                        "frames": finfo["frames"],
                        "structure_channel": structure,
                        "preset": "founder_v2",
                        "pi_channel": pi_ch,
                        "pretrained_model": pretrained_model,
                        "min_cell_area_px": tcfg.min_cell_area_px,
                        "min_cell_area_px_source": area_source,
                        **_cache_focus_metadata(sources, structure, len(times), tracker.focus),
                        "segmentation_method": seg_method,
                    },
                )
                entries_out.append(entry)
            _write_json(root / "positions.json", entries_out)
        finally:
            if omni_runner is not None:
                omni_runner = None
                try:
                    import torch  # type: ignore[import-not-found]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    if metric_rows:
        fieldnames = list(dict.fromkeys(k for r in metric_rows for k in r.keys()))
        with metrics_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metric_rows)

    return {
        "preset": "founder_v2",
        "cache_dir": str(out_dir),
        "positions": len(entries_out),
        "total_founders": total_founders,
        "metrics_csv": str(metrics_out) if metric_rows else None,
        "segmentation_methods": segmentation_methods,
        "used_threshold_fallback": any(m == "threshold_fallback" for m in segmentation_methods.values()),
        "fallback_reasons": fallback_reasons,
        "min_cell_area_px": tcfg.min_cell_area_px,
        "min_cell_area_px_source": area_source,
    }


def _live_pair(runner, image, ctx):
    """Segment the full field under the runner's shared GPU session."""
    from .adapters.mask_source import MaskPair

    options = {"rescale": ctx["rescale"]} if ctx["rescale"] is not None else {}
    masks = runner._model.eval(image, channels=[0, 0], omni=True, min_size=1, **options)[0]
    raw = MaskPair.from_planes(masks, image.shape).labels_filtered
    filtered = merge_small_labels(raw.copy(), ctx["min_cell_area_px_effective"])
    return MaskPair.from_planes(filtered, image.shape, raw)


def _run_unified(ctx):
    """Track and publish the same canonical observations as a Project run."""
    from hashlib import sha256
    from tempfile import TemporaryDirectory

    from .adapters.mask_source import FrameMasks
    from .engine.bridge import UnifiedEvents, engine_digest
    from .engine.contract import ENGINE_SCHEMA, EVENT_FIELDS, write_filament_tracks
    from .pipeline import _baseline_founders, _extract_nodes
    from .position_viewer.cache import _assigned_polygons, _records_and_assignments
    from .storage import atomic_path, digest, file_digest

    discovery = ctx["discovery"]
    structure = discovery["structure_channel"]
    entries = ctx["entries"]
    field_index = {p: i for i, p in enumerate(sorted(e["pos"] for e in entries))}
    step = ctx["expected_frame_step"]
    options = {key: ctx[key] for key in ("control_median_division_length", "edge_margin_px")
               if ctx.get(key) is not None}
    engine_hash = engine_digest({"step": step, **options})
    metrics, tracks = [], []
    manifest, sources_by_pos, mask_hashes = [], {}, {}
    # Check every requested pair before opening the staging cache or starting tracking.
    for entry in entries:
        pos = entry["pos"]
        info = discovery["field_data"][pos]
        frames = info["channels"].get(structure, [])
        timestamps = dict(zip(info["frames"], info["times"]))
        for channel, paths in info["paths"].items():
            for frame, path in sorted(paths.items()):
                _check_cancelled(ctx)
                manifest.append((pos, channel, frame, timestamps[frame], file_digest(path)))
        if ctx["masks_dir"] and frames:
            masks = FrameMasks(ctx["masks_dir"], pos, frames, ctx["mask_numbering"], ctx["mask_frame_pattern"])
            sources_by_pos[pos] = masks
            mask_hashes[pos] = {}
            for frame in frames:
                _check_cancelled(ctx)
                with tifffile.TiffFile(info["paths"][structure][frame]) as tif:
                    shape = tif.series[0].shape
                masks.read(frame, shape)
                if masks.legacy is None:
                    hashes = [file_digest(p) for p in masks.paths[frame]]
                    value = hashes[0] if len(hashes) == 1 else hashes
                else:
                    value = sha256(masks.legacy[frame].tobytes()).hexdigest()
                mask_hashes[pos][str(frame)] = value
    manifest_hash = digest(sorted(manifest))
    methods = {}
    with ExitStack() as stack:
        root = stack.enter_context(_new_cache(ctx["cache_dir"]))
        if not ctx["masks_dir"]:
            if not ctx["use_omnipose"]:
                raise ValueError("unified requires --masks-dir or live Omnipose segmentation")
            from .fast_omnipose import FastOmniposeRunner

            runner = FastOmniposeRunner(pretrained_model=ctx["pretrained_model"])
            stack.enter_context(runner.gpu_session("Unified full-field segmentation"))
            runner.load_model()
        for entry in entries:
            _check_cancelled(ctx)
            pos = entry["pos"]
            fi = field_index[pos]
            info = discovery["field_data"][pos]
            timeline = {f: i for i, f in enumerate(info["frames"])}
            frames = info["channels"].get(structure, [])
            channels = _build_sources(info, structure)
            masks = sources_by_pos.get(pos)
            methods[pos] = masks.layout if masks else "omnipose" if frames else "none"
            tracker = UnifiedEvents(pos, fi, frames, expected_frame_step=step, **options)
            nodes, founders = {}, []
            monitor = FocusMonitor(TrackerConfig())
            with TemporaryDirectory(dir=root) as tmp:
                for ordinal, frame in enumerate(frames):
                    _check_cancelled(ctx)
                    _emit_progress(ctx, f"Pos {pos}: unified tracking {ordinal+1}/{len(frames)}")
                    idx = timeline[frame]
                    image = channels[structure][1](idx)
                    if masks is not None:
                        pair = masks.read(frame, image.shape)
                    else:
                        pair = _live_pair(runner, image, ctx)
                        mask_hashes.setdefault(pos, {})[str(frame)] = [
                            sha256(a.tobytes()).hexdigest() for a in (pair.labels_raw, pair.labels_filtered)
                        ]
                    labels = pair.labels_filtered
                    time_s = info["times"][idx]
                    current = _extract_nodes(labels, fi, pos, frame, time_s, f"{frame}.npz")
                    if not ordinal:
                        monitor = FocusMonitor(TrackerConfig(), image, labels)
                        founders = _baseline_founders({"tracking": {"events": "unified"}}, pos, frame,
                                                      frame, labels, current)
                        derived, current, _ = tracker.start(frame, pair, image, current, founders)
                    else:
                        derived, current, _ = tracker.update(frame, pair, image, current, time_s=time_s)
                    nodes.update((n["id"], n) for n in current if not ordinal or n["id"] in tracker.accepted)
                    np.savez_compressed(Path(tmp) / f"{frame}.npz", labels=labels if derived is None else derived)
                events = tracker.finish(frames[-1]) if frames else {}
                rows = []
                for founder in founders:
                    node = nodes[founder["observation_id"]]
                    event = events[founder["id"]]
                    rows.append({**founder, **event, "initial_x": node["x"], "initial_y": node["y"],
                                 "observation_ids": list(dict.fromkeys([node["id"], *event["observation_ids"]]))})
                records, assignments = _records_and_assignments(rows, events, timeline, nodes)

                def overlays(idx):
                    _check_cancelled(ctx)
                    frame = info["frames"][idx]
                    if frame not in frames:
                        return {}, [], None
                    with np.load(Path(tmp) / f"{frame}.npz", allow_pickle=False) as archive:
                        return _assigned_polygons(archive["labels"], assignments.get(frame, {}))

                _write_position(root, entry, info["times"], records, channels, overlays, tracking={
                    "preset": "unified", "structure_channel": structure, "frames": info["frames"],
                    "engine_schema": ENGINE_SCHEMA,
                    "manifest_digest": manifest_hash, "engine_digest": engine_hash,
                    "mask_digest": digest(mask_hashes if masks else mask_hashes.get(pos, {})),
                    "segmentation_method": methods[pos], "rescale": ctx["rescale"] if not masks else None,
                    "expected_frame_step": step, "pretrained_model": ctx["pretrained_model"] if not masks else None,
                    **_cache_focus_metadata(channels, structure, len(timeline), monitor),
                })
                _write_json(root / pos / "evidence.json", tracker.evidence())
                tracks.extend(tracker.filament_tracks())
                for rec in records:
                    metrics.append({"pos": pos, "founder_id": rec["founder_id"], "decision": rec["decision"],
                                    "event_frame": rec["event_frame"], "segmentation_method": methods[pos],
                                    **{k: rec.get(k) for k in EVENT_FIELDS},
                                    **{k: rec.get(k) for k in ("area0", "max_area", "last_area", "growth_ratio")}})
        _check_cancelled(ctx)
        _write_json(root / "positions.json", entries)
    tracks_path = ctx["out_dir"] / "filament_tracks.csv"
    write_filament_tracks(tracks_path, tracks)
    output = ctx["out_dir"] / "unified_metrics.csv"
    if metrics:
        with atomic_path(output) as tmp, tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)
    return {"preset": "unified", "cache_dir": str(ctx["cache_dir"]), "positions": len(entries),
            "metrics_csv": str(output) if metrics else None, "total_founders": len(metrics),
            "filament_tracks_csv": str(tracks_path),
            "segmentation_methods": methods, "used_threshold_fallback": False}


register_preset(
    "raw_viewer",
    _run_raw_viewer,
    description="Build an instant Position Viewer cache directly from raw TIFFs + position map (no ML).",
)
register_preset(
    "colony_fluorescence",
    _run_colony_fluorescence,
    description="Segment colonies per frame, export colony_fluorescence.csv, and overlay colony masks.",
)
register_preset(
    "founder_v2",
    _run_founder_v2,
    description="Run FieldTracker founder lag-time & fate calling with full viewer overlays + Explorer metrics.",
    requires_masks=True,
)
register_preset(
    "unified",
    _run_unified,
    description="Registered founder tracking with paired masks or full-frame live segmentation.",
    requires_masks=True,
)


def validate_onboarding(
    raw_dir: str | Path,
    position_map: str | Path | None = None,
    *,
    file_pattern: str | None = None,
    structure_channel: str | None = None,
    frame_interval_s: float | None = None,
    frame_origin: int | None = None,
    z_slice: int | None = None,
) -> dict[str, Any]:
    """Validate raw TIFFs against an optional position map before running presets."""
    discovery = discover_raw_experiment(
        raw_dir,
        file_pattern=file_pattern,
        structure_channel=structure_channel,
        frame_interval_s=frame_interval_s,
        frame_origin=frame_origin,
        z_slice=z_slice,
    )
    discovered_set = set(discovery["fields"])
    if position_map is not None:
        mapped = load_position_map(position_map)
        mapped_set = {e["pos"] for e in mapped}
        missing_in_raw = sorted(mapped_set - discovered_set, key=natural_key)
        unmapped_in_raw = sorted(discovered_set - mapped_set, key=natural_key)
        entries = [e for e in mapped if e["pos"] in discovered_set]
    else:
        entries = [
            {"pos": pos, "strain": "", "label": f"Pos {pos}"}
            for pos in discovery["fields"]
        ]
        missing_in_raw = []
        unmapped_in_raw = []

    return {
        "ok": len(entries) > 0 and not missing_in_raw,
        "raw_root": discovery["raw_root"],
        "structure_channel": discovery["structure_channel"],
        "channels": discovery["channels"],
        "discovered_positions": discovery["fields"],
        "selected_entries": entries,
        "missing_in_raw": missing_in_raw,
        "unmapped_in_raw": unmapped_in_raw,
        "used_micromanager_metadata": discovery["used_micromanager_metadata"],
        "discovery": discovery,
    }


def run_onboarding(
    raw_dir: str | Path,
    out_dir: str | Path,
    *,
    position_map: str | Path | None = None,
    presets: list[str] | tuple[str, ...] = ("raw_viewer",),
    file_pattern: str | None = None,
    structure_channel: str | None = None,
    frame_interval_s: float | None = None,
    frame_origin: int | None = None,
    z_slice: int | None = None,
    masks_dir: str | Path | None = None,
    rescale: float | None = None,
    expected_frame_step: int = 1,
    control_median_division_length: float | None = None,
    edge_margin_px: float | None = None,
    mask_numbering: str = "auto",
    mask_frame_pattern: str | None = None,
    pretrained_model: str | Path | None = None,
    min_cell_area_px: int | None = None,
    use_omnipose: bool = True,
    allow_threshold_fallback: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    cancel_event: Any = None,
    log_progress: bool = False,
) -> dict[str, Any]:
    """Validate inputs, run chosen analysis preset(s), and initialize reviews.sqlite."""
    raw_root = Path(raw_dir).resolve()
    pretrained_model, min_cell_area_px = validate_model_options(pretrained_model, min_cell_area_px)
    if rescale is not None and (not np.isfinite(rescale) or rescale <= 0):
        raise ValueError("rescale must be positive and finite")
    if type(expected_frame_step) is not int or expected_frame_step < 1:
        raise ValueError("expected_frame_step must be a positive integer")
    # Keep the request separate: user-supplied masks skip merging unless a cutoff was requested.
    effective_area, area_source = effective_min_cell_area(min_cell_area_px, masks_dir)
    dest = Path(out_dir).resolve()
    if dest == raw_root or dest.is_relative_to(raw_root):
        raise ValueError("Output directory must be outside the raw acquisition folder")

    preset_list = list(dict.fromkeys(presets))
    if not preset_list:
        raise ValueError("Select at least one preset")
    for name in preset_list:
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(PRESETS)}")

    check = validate_onboarding(
        raw_root,
        position_map=position_map,
        file_pattern=file_pattern,
        structure_channel=structure_channel,
        frame_interval_s=frame_interval_s,
        frame_origin=frame_origin,
        z_slice=z_slice,
    )
    if check["missing_in_raw"]:
        raise ValueError(
            f"Position map references positions not found in raw folder: {check['missing_in_raw']}"
        )
    if not check["selected_entries"]:
        raise ValueError("No matching positions to process")

    dest.mkdir(parents=True, exist_ok=True)
    reviews_db = dest / "reviews.sqlite"

    results = {}
    primary_cache_dir = None
    primary_metrics_csv = None
    for name in preset_list:
        cache_dir = dest / ("cache" if len(preset_list) == 1 else f"cache_{name}")
        ctx = {
            "raw_dir": raw_root,
            "out_dir": dest,
            "cache_dir": cache_dir,
            "entries": check["selected_entries"],
            "discovery": check["discovery"],
            "mask_numbering": mask_numbering,
            "expected_frame_step": expected_frame_step,
            "control_median_division_length": control_median_division_length,
            "edge_margin_px": edge_margin_px,
            "rescale": rescale,
            "mask_frame_pattern": mask_frame_pattern,
            "masks_dir": Path(masks_dir).resolve() if masks_dir else None,
            "pretrained_model": pretrained_model,
            "min_cell_area_px": min_cell_area_px,
            "min_cell_area_px_effective": effective_area,
            "use_omnipose": use_omnipose,
            "allow_threshold_fallback": allow_threshold_fallback,
            "progress_cb": progress_cb,
            "cancel_event": cancel_event,
            "log_progress": log_progress,
        }
        res = PRESETS[name].runner(ctx)
        results[name] = res
        primary_cache_dir = res.get("cache_dir") or primary_cache_dir
        if res.get("metrics_csv"):
            primary_metrics_csv = res["metrics_csv"]

    if primary_cache_dir:
        StandaloneReviewStore.for_cache(reviews_db, [primary_cache_dir])

    serve_cmd = [
        sys.executable, "-m", "microscopy.position_viewer", "serve",
        "--cache-dir", str(primary_cache_dir),
        "--reviews-db", str(reviews_db),
    ]
    if primary_metrics_csv:
        serve_cmd.extend(["--metrics-csv", str(primary_metrics_csv)])

    manifest = {
        "pretrained_model": pretrained_model,
        "min_cell_area_px": effective_area,
        "min_cell_area_px_requested": min_cell_area_px,
        "min_cell_area_px_source": area_source,
        "raw_root": str(raw_root),
        "out_dir": str(dest),
        "position_map": str(Path(position_map).resolve()) if position_map else None,
        "presets": preset_list,
        "structure_channel": check["structure_channel"],
        "z_slice": z_slice,
        "frame_interval_s": frame_interval_s,
        "frame_origin": frame_origin,
        "mask_frame_pattern": mask_frame_pattern,
        "mask_numbering": mask_numbering,
        "channels": check["channels"],
        "positions": [e["pos"] for e in check["selected_entries"]],
        "unmapped_in_raw": check["unmapped_in_raw"],
        "reviews_db": str(reviews_db),
        "primary_cache_dir": primary_cache_dir,
        "results": results,
        "serve_command": serve_cmd,
    }
    _write_json(dest / "onboarding_manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="List available analysis presets")

    val = sub.add_parser("validate", help="Validate a raw TIFF folder and optional position map")
    val.add_argument("--raw-dir", type=Path, required=True)
    val.add_argument("--position-map", type=Path)
    val.add_argument("--file-pattern")
    val.add_argument("--structure-channel")
    val.add_argument("--frame-interval-s", type=float)

    run = sub.add_parser("run", help="Ingest raw TIFFs + position map and build viewer cache(s)")
    run.add_argument("--raw-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--position-map", type=Path, help="Free-form CSV, TSV, or JSON position→condition map")
    run.add_argument("--preset", action="append", dest="presets",
                     help="Analysis preset to run (repeatable; default: raw_viewer)")
    run.add_argument("--file-pattern")
    run.add_argument("--structure-channel")
    run.add_argument("--frame-interval-s", type=float)
    run.add_argument("--masks-dir", type=Path, help="Optional folder of precomputed label masks")
    run.add_argument("--rescale", type=float, help="Rescale for live unified Omnipose segmentation")
    run.add_argument("--expected-frame-step", type=int, default=1, help="Unified structure frame cadence")
    run.add_argument("--control-median-division-length", type=float,
                     help="Independent control median division length in pixels for unified tracking")
    run.add_argument("--edge-margin-px", type=float, help="Unified centroid review margin (default 10 px)")
    run.add_argument("--no-omnipose", action="store_false", dest="use_omnipose", default=True,
                     help="Disable Omnipose GPU segmentation and use CPU phase thresholding")
    run.add_argument("--allow-threshold-fallback", action="store_true",
                     help="Allow simple phase thresholding if Omnipose is unavailable for founder_v2")
    run.add_argument("--pretrained-model", type=Path)
    run.add_argument("--min-cell-area-px", type=int)
    run.add_argument("--quiet-manifest", action="store_true",
                     help="Write onboarding_manifest.json without echoing the full JSON to stdout")

    for command in (val, run):
        command.add_argument("--frame-origin", type=int)
        command.add_argument("--z-slice", type=int)
    run.add_argument("--mask-frame-pattern", help="Full filename-stem regex with a named frame group")
    run.add_argument("--mask-numbering", choices=("auto", "acquisition", "index"), default="auto")
    args = parser.parse_args(argv)
    if args.command == "presets":
        for p in list_presets():
            print(f"{p['name']:22s}  {p['description']}")
        return
    if args.command == "validate":
        res = validate_onboarding(
            args.raw_dir,
            position_map=args.position_map,
            file_pattern=args.file_pattern,
            structure_channel=args.structure_channel,
            frame_interval_s=args.frame_interval_s, frame_origin=args.frame_origin, z_slice=args.z_slice,
        )
        printable = {k: v for k, v in res.items() if k != "discovery"}
        print(json.dumps(printable, indent=2))
        if not res["ok"]:
            sys.exit(2)
        return
    manifest = run_onboarding(
        args.raw_dir,
        args.out_dir,
        position_map=args.position_map,
        presets=args.presets or ["raw_viewer"],
        file_pattern=args.file_pattern,
        structure_channel=args.structure_channel,
        frame_interval_s=args.frame_interval_s, frame_origin=args.frame_origin, z_slice=args.z_slice,
        expected_frame_step=args.expected_frame_step, rescale=args.rescale,
        control_median_division_length=args.control_median_division_length, edge_margin_px=args.edge_margin_px,
        masks_dir=args.masks_dir, mask_numbering=args.mask_numbering, mask_frame_pattern=args.mask_frame_pattern,
        pretrained_model=args.pretrained_model,
        min_cell_area_px=args.min_cell_area_px,
        use_omnipose=args.use_omnipose,
        allow_threshold_fallback=args.allow_threshold_fallback,
        log_progress=True,
    )
    if not args.quiet_manifest:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
