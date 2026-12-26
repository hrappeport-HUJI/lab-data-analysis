"""Measure bacterial cell length, width and growth rate from tracked masks or outlines.

Rod-shaped cells keep a nearly fixed width while they elongate, and long ones bend. Ellipse major
axes therefore under-measure curved filaments. Two independent estimates are made per outline:

  length_px      area / width + width * (1 - pi/4): a spherocylinder of the founder's fixed width.
                 Area is robust to bending and to ragged edges, so this is the primary measure.
  centerline_px  longest path through the outline skeleton, extended along its end directions to
                 the poles and smoothed. Disagreement with length_px marks branching, merged
                 neighbours or broken outlines rather than biology.

The founder width is the median, over its first ``width_frames`` clean outlines (one piece, two
skeleton ends), of the width that makes a spherocylinder match both the outline area and its
centerline length. That estimate does not depend on orientation or bending, unlike the distance
transform (kept as ``local_width_px`` for constriction and as a fallback).

Each admitted founder is followed from its baseline frame to its last single frame (dividers) or
its last valid frame (everything else). Outlines in several pieces, and single-frame jumps of more
than ``glitch`` (fraction) from the founder's 5-frame running median, are kept in lengths.csv but
left out of the summary. A running median cannot test the first and last frames, so those are compared
with a log-linear fit to the nearest interior frames; a cell that merely stops growing is not a glitch
(see ``glitch_mask``). Growth rate is the Theil-Sen slope of ln(length) against time. Founders
with fewer than ``min_frames`` usable outlines get no flags. Flags compare each founder with the
other founders of the same condition:

  filament           maximum length > ``filament_factor`` x the median length at division
                     (or x the median birth length when nothing divided)
  long_no_division   did not divide and grew > ``no_division_growth`` x its first length
  slow_growth / fast_growth   growth rate beyond ``rate_z`` robust z-scores (median, MAD) of the
                     founders that divided (all founders when fewer than ``min_reference`` divided)
  growth_arrest      rate over the last third < ``arrest_fraction`` x the founder's overall rate
  width_change       last third of clean outlines wider or narrower than the first ones by > ``width_change``
  branched           > 2 skeleton ends in at least ``branch_fraction`` of measured frames
  constricted_no_division   narrowest interior width < ``constriction`` x width at the last
                     frame but no division was recorded (possible missed division)
  shape_disagreement median |centerline / length - 1| > ``disagreement`` (outline QC)

Usage::

    python -m microscopy.cell_length <viewer cache> [--positions 0 3] [--out DIR] [--um-per-px 0.065]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.stats import theilslopes
from skimage.draw import polygon as draw_polygon
from skimage.morphology import skeletonize

CAP = 1 - math.pi / 4
QC_FLAGS = ("shape_disagreement", "branched", "constricted_no_division")


@dataclass
class Settings:
    width_frames: int = 5
    min_frames: int = 4
    filament_factor: float = 2.0
    no_division_growth: float = 2.5
    rate_z: float = 3.0
    arrest_fraction: float = 0.25
    width_change: float = 0.25
    branch_fraction: float = 0.3
    constriction: float = 0.5
    disagreement: float = 0.2
    glitch: float = 0.3
    min_reference: int = 10


def rasterize(polygons, pad: int = 3):
    """Fill outline polygons ([[x, y], ...]) into a cropped mask; inner contours cut holes."""
    unique = list({tuple(map(tuple, p)): p for p in polygons if len(p) >= 3}.values())
    if not unique:
        return None, (0, 0)
    pts = np.concatenate([np.asarray(p, float) for p in unique])
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), bool)
    for p in unique:
        p = np.asarray(p, float)
        rr, cc = draw_polygon(p[:, 1] - y0, p[:, 0] - x0, mask.shape)
        part = np.zeros_like(mask)
        part[rr, cc] = True
        mask ^= part
    return mask, (x0, y0)


def longest_skeleton_path(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Longest geodesic path along a binary mask's skeleton and count of degree-1 endpoints."""
    pts = np.argwhere(skeletonize(mask))
    if len(pts) < 2:
        return pts.astype(float), int(len(pts) == 1) * 2
    pairs = cKDTree(pts).query_pairs(1.5, output_type="ndarray")
    if not len(pairs):
        return pts[:1].astype(float), 2
    n = len(pts)
    w = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    graph = csr_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    graph = graph + graph.T
    degree = np.diff(graph.indptr)
    # Corners of an 8-connected line also touch diagonally; count true ends by neighbour count.
    ends = int(np.sum(degree == 1))
    d0 = dijkstra(graph, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(graph, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return pts[path].astype(float), ends


def _extend_to_pole(path, maskf):
    k = min(5, len(path) - 1)
    v = path[0] - path[k]
    norm = np.linalg.norm(v)
    if norm == 0:
        return path
    v /= norm
    steps = np.arange(0.0, maskf.shape[0] + maskf.shape[1], 0.25)
    ray = path[0] + steps[:, None] * v
    inside = ndimage.map_coordinates(maskf, ray.T, order=1, mode="constant") >= 0.5
    out = np.flatnonzero(~inside)
    stop = ray[out[0]] if len(out) else ray[-1]
    return np.vstack([stop, path])


def spherocylinder_width(area, length):
    """Width w with w * length - (1 - pi/4) * w**2 == area, or None when no such w exists."""
    disc = length * length - 4 * CAP * area
    if disc < 0 or length <= 0:
        return None
    return (length - math.sqrt(disc)) / (2 * CAP)


def area_length(area, width):
    return area / width + width * CAP


def measure_mask(mask: np.ndarray) -> dict | None:
    """Area, centerline length, local width, skeleton ends and narrowest interior width (pixels)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return None
    # Pad by 1 px so distance transform and pole rays always see background outside a cropped mask.
    mask = np.pad(mask, 1, mode="constant", constant_values=False)
    labels, n_parts = ndimage.label(mask, structure=np.ones((3, 3)))
    area = int(mask.sum())
    if n_parts > 1:
        sizes = ndimage.sum(mask, labels, range(1, n_parts + 1))
        mask = labels == (1 + int(np.argmax(sizes)))
    dt = ndimage.distance_transform_edt(mask)
    path, ends = longest_skeleton_path(mask)
    if len(path) == 0:
        return None
    radius = dt[tuple(path.astype(int).T)]
    if len(path) < 3:
        width = max(2 * float(radius.max()), 1.0)
        centerline = width
        min_width = width
    else:
        maskf = mask.astype(float)
        full = _extend_to_pole(_extend_to_pole(path, maskf)[::-1], maskf)
        seg = np.linalg.norm(np.diff(full, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        q = np.column_stack([np.interp(np.linspace(0, s[-1], max(3, round(s[-1]) + 1)), s, c) for c in full.T])
        if len(q) > 6:
            smooth = ndimage.gaussian_filter1d(q, 1.5, axis=0, mode="nearest")
            smooth[[0, -1]] = q[[0, -1]]
            q = smooth
        centerline = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        lo, hi = len(radius) // 5, max(len(radius) * 4 // 5, len(radius) // 5 + 1)
        width = max(2 * float(np.median(radius[lo:hi])), 1.0)
        min_width = 2 * float(radius[lo:hi].min())
    fit_width = spherocylinder_width(area, centerline) if n_parts == 1 else None
    return dict(
        area_px=area,
        n_parts=int(n_parts),
        centerline_px=round(centerline, 2),
        fit_width_px=None if fit_width is None else round(fit_width, 2),
        local_width_px=round(width, 2),
        constriction=round(min_width / width, 3),
        skeleton_ends=ends,
    )


def measure_outline(polygons) -> dict | None:
    """Measure a cell represented by Position Viewer outline polygons ([[x, y], ...])."""
    mask, _ = rasterize(polygons)
    if mask is None:
        return None
    return measure_mask(mask)


def _end_frame(record):
    if record.get("decision") == "divided" and record.get("last_single_frame") is not None:
        return record["last_single_frame"]
    return record.get("last_valid_frame")


def position_lengths(folder: Path) -> list[dict]:
    """Per-frame outline measurements for every admitted founder of one cached position."""
    tracking = json.loads((folder / "tracking.json").read_bytes())
    times = tracking.get("times") or []
    condition = tracking.get("condition") or ""
    t0 = next((t for t in times if t is not None), 0) or 0
    outlines: dict[int, dict] = {}
    rows = []
    for idx, rec in enumerate(tracking.get("records", [])):
        if rec.get("decision") == "excluded":
            continue
        start, end = rec.get("baseline_frame") or 0, _end_frame(rec)
        if end is None or end < start:
            continue
        for frame in range(start, end + 1):
            if frame not in outlines:
                path = folder / f"a-{frame}.json"
                outlines[frame] = json.loads(path.read_bytes()) if path.exists() else {}
            polys = outlines[frame].get(str(idx))
            if not polys or frame >= len(times) or times[frame] is None:
                continue
            m = measure_outline(polys)
            if m is None:
                continue
            rows.append(
                dict(
                    position=folder.name,
                    condition=condition,
                    record=idx,
                    founder_id=rec.get("founder_id", str(idx)),
                    decision=rec.get("decision"),
                    end_reason=rec.get("tracking_end_reason") or "",
                    frame=frame,
                    time_h=round((times[frame] - t0) / 3600, 4),
                    n_outlines=len(polys),
                    **m,
                )
            )
    return rows


def _late_width(obs, n):
    """Median distance-transform width over the last third of outlines relative to the first ``n``."""
    third = max(len(obs) // 3, 3)
    early = np.median([r["local_width_px"] for r in obs[: min(n, third)]])
    return float(np.median([r["local_width_px"] for r in obs[-third:]]) / early)


def _robust_z(values, reference):
    v, ref = np.asarray(values, float), np.asarray(reference, float)
    med = np.nanmedian(ref)
    mad = 1.4826 * np.nanmedian(np.abs(ref - med))
    return (v - med) / mad if mad > 0 else np.zeros_like(v), med


def _endpoint_glitch(t, log_length, end, usable, limit, neighbours=4):
    """Expected ln(length) of endpoint ``end`` when that frame is a glitch, else None.

    A log-linear (Theil-Sen) fit to the nearest usable interior frames predicts the endpoint. Lengths
    anywhere between the nearest interior length (growth paused) and the prediction (growth continued)
    are plausible; only values more than ``limit`` (fraction) outside that range are glitches.
    """
    near = usable[np.argsort(np.abs(usable - end), kind="stable")[:neighbours]]
    if len(near) < 2:
        return None  # too short to separate a bad endpoint from growth
    x = t[near] if np.ptp(t[near]) > 0 else near.astype(float)
    x_end = t[end] if np.ptp(t[near]) > 0 else float(end)
    slope = theilslopes(log_length[near], x)[0]
    expected = float(np.median(log_length[near] + slope * (x_end - x)))
    low, high = sorted((expected, float(log_length[near[0]])))
    value = log_length[end]
    if value > high + math.log1p(limit) or value < low + math.log1p(-min(limit, 0.99)):
        return expected
    return None


def glitch_mask(lengths, times, limit: float) -> np.ndarray:
    """Single-frame segmentation errors (slivers, merged neighbours) in one founder's length trace.

    Interior frames are compared with the 5-frame running median. With edge padding that median always
    equals the endpoint itself, so the first and last frames are tested by ``_endpoint_glitch`` instead.
    """
    L, t = np.asarray(lengths, float), np.asarray(times, float)
    n = len(L)

    def off_trend(values):
        trend = ndimage.median_filter(values, size=min(5, n // 2 * 2 + 1), mode="nearest")
        return np.abs(L / trend - 1) > limit

    bad = off_trend(L)
    if n < 4:
        return bad
    log_length = np.log(L)
    interior = np.arange(1, n - 1)
    usable = interior[~bad[1:-1]]
    if len(usable) < 2:
        usable = interior
    repaired, ends = L.copy(), {}
    for end in (0, n - 1):
        expected = _endpoint_glitch(t, log_length, end, usable, limit)
        ends[end] = expected is not None
        if expected is not None:
            repaired[end] = math.exp(expected)
    # A bad endpoint also distorts the running median of its neighbours: test them again without it.
    bad = off_trend(repaired)
    for end, is_bad in ends.items():
        bad[end] = is_bad
    return bad


def summarize(rows: list[dict], settings: Settings | None = None) -> tuple[list[dict], list[dict]]:
    """Add founder-width lengths to ``rows`` and return (rows, per-founder summary with flags)."""
    cfg = settings or Settings()
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["position"], r["record"]), []).append(r)
    founders = []
    for (pos, rec), obs in groups.items():
        obs.sort(key=lambda r: r["frame"])
        single = [r for r in obs if r["n_parts"] == 1]
        if not single:
            continue
        clean = [r["fit_width_px"] for r in single if r["skeleton_ends"] == 2 and r["fit_width_px"]]
        early = clean[: cfg.width_frames] or [r["local_width_px"] for r in single[: cfg.width_frames]]
        width = float(np.median(early))
        for r in obs:
            r["width_px"] = round(width, 2)
            r["length_px"] = round(area_length(r["area_px"], width), 2)
        # One-frame segmentation errors (slivers, merged neighbours) leave the length trend.
        bad = glitch_mask([r["length_px"] for r in single], [r["time_h"] for r in single], cfg.glitch)
        for r, is_bad in zip(single, bad):
            r["glitch"] = bool(is_bad)
        good = [r for r in single if not r["glitch"]] or single
        shape = [r for r in good if r["skeleton_ends"] == 2] or good
        t = np.array([r["time_h"] for r in good])
        L = np.array([r["length_px"] for r in good])
        f = dict(
            position=pos,
            condition=obs[0]["condition"],
            record=rec,
            founder_id=obs[0]["founder_id"],
            decision=obs[0]["decision"],
            end_reason=obs[0]["end_reason"],
            frames=len(good),
            glitch_frames=len(single) - len(good),
            first_frame=good[0]["frame"],
            last_frame=good[-1]["frame"],
            width_px=round(width, 2),
            first_length_px=L[0],
            last_length_px=L[-1],
            max_length_px=float(L.max()),
            growth_rate_per_h=None,
            doubling_time_h=None,
            late_rate_per_h=None,
            late_width_ratio=round(_late_width(shape, cfg.width_frames), 3),
            branched_fraction=round(float(np.mean([r["skeleton_ends"] > 2 for r in good])), 3),
            shape_disagreement=round(
                float(np.median([abs(r["centerline_px"] / r["length_px"] - 1) for r in shape])), 3
            ),
            last_constriction=good[-1]["constriction"],
        )
        if len(good) >= cfg.min_frames and np.ptp(t) > 0:
            k = theilslopes(np.log(L), t)[0]
            f["growth_rate_per_h"] = round(float(k), 4)
            f["doubling_time_h"] = round(math.log(2) / k, 3) if k > 0 else None
            tail = len(good) - max(len(good) // 3, 3)
            if tail >= 0 and len(good) >= 6 and np.ptp(t[tail:]) > 0:
                f["late_rate_per_h"] = round(float(theilslopes(np.log(L[tail:]), t[tail:])[0]), 4)
        founders.append(f)
    for cond in {f["condition"] for f in founders}:
        group = [f for f in founders if f["condition"] == cond]
        div = [f["last_length_px"] for f in group if f["decision"] == "divided"]
        if div:
            limit = cfg.filament_factor * float(np.median(div))
        else:
            limit = cfg.filament_factor * 2 * float(np.median([f["first_length_px"] for f in group]))
        rated = [f for f in group if f["growth_rate_per_h"] is not None]
        # Founders that divided set the normal rate; lost tracks often shrink as outlines fail.
        ref = [f["growth_rate_per_h"] for f in rated if f["decision"] == "divided"]
        ref = ref if len(ref) >= cfg.min_reference else [f["growth_rate_per_h"] for f in rated]
        z, _ = _robust_z([f["growth_rate_per_h"] for f in rated], ref) if rated else ([], None)
        zmap = {id(f): zi for f, zi in zip(rated, z)}
        for f in group:
            flags = []
            f["filament_limit_px"] = round(limit, 2)
            zi = zmap.get(id(f))
            f["growth_rate_z"] = None if zi is None else round(float(zi), 2)
            if f["frames"] < cfg.min_frames:
                f["flags"] = ""
                continue
            if f["max_length_px"] > limit:
                flags.append("filament")
            if f["decision"] != "divided" and f["last_length_px"] > cfg.no_division_growth * f["first_length_px"]:
                flags.append("long_no_division")
            if zi is not None and zi < -cfg.rate_z:
                flags.append("slow_growth")
            if zi is not None and zi > cfg.rate_z:
                flags.append("fast_growth")
            k, late = f["growth_rate_per_h"], f["late_rate_per_h"]
            if k is not None and late is not None and k > 0 and late < cfg.arrest_fraction * k:
                flags.append("growth_arrest")
            if abs(f["late_width_ratio"] - 1) > cfg.width_change:
                flags.append("width_change")
            if f["branched_fraction"] >= cfg.branch_fraction:
                flags.append("branched")
            if f["decision"] != "divided" and f["last_constriction"] < cfg.constriction:
                flags.append("constricted_no_division")
            if f["shape_disagreement"] > cfg.disagreement:
                flags.append("shape_disagreement")
            f["flags"] = " ".join(flags)
    return rows, founders


def _write_csv(path: Path, rows: list[dict], scale: float | None):
    if not rows:
        path.write_text("")
        return
    out = []
    for r in rows:
        r = dict(r)
        if scale:
            for k in list(r):
                if k.endswith("_px") and isinstance(r[k], (int, float)) and k != "area_px":
                    r[k.replace("_px", "_um")] = round(r[k] * scale, 3)
        out.append(r)
    cols = list(dict.fromkeys(k for r in out for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(out)


def plot(rows, founders, path: Path, scale: float | None = None):
    """Length traces: dividers aligned to their last single frame, and founders that did not divide."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = {(f["position"], f["record"]): f for f in founders}
    k = scale or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    by = {}
    for r in rows:
        if r["n_parts"] == 1 and not r.get("glitch"):
            by.setdefault((r["position"], r["record"]), []).append(r)
    counts = [0, 0, 0, 0]
    for key, obs in by.items():
        f = info.get(key)
        if f is None or f["frames"] < 2:
            continue
        divided = f["decision"] == "divided"
        t = np.array([r["time_h"] for r in obs])
        if divided:
            t = t - t[-1]
        bio = [x for x in f["flags"].split() if x not in QC_FLAGS]
        counts[2 * (not divided) + bool(bio)] += 1
        axes[0 if divided else 1].plot(
            t,
            [r["length_px"] * k for r in obs],
            color="#c0392b" if bio else "0.55",
            lw=1.0 if bio else 0.5,
            alpha=0.9 if bio else 0.45,
            zorder=3 if bio else 2,
        )
    axes[0].set_title(f"Divided ({counts[0] + counts[1]}, {counts[1]} flagged)", fontsize=10)
    axes[1].set_title(f"Did not divide ({counts[2] + counts[3]}, {counts[3]} flagged)", fontsize=10)
    axes[0].set_xlabel("hours before last single frame")
    axes[1].set_xlabel("time (h)")
    axes[0].set_ylabel("cell length (um)" if scale else "cell length (px)")
    for ax in axes:
        ax.set_yscale("log")
    fig.suptitle("Founder length from area / fixed width (red: growth flag other than outline QC)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cache", type=Path, help="position-viewer cache folder (holds one folder per position)")
    ap.add_argument("--positions", nargs="*", help="positions to measure (default: all)")
    ap.add_argument("--out", type=Path, help="output folder (default: <cache>/cell_length)")
    ap.add_argument("--um-per-px", type=float, help="add micrometre columns using this pixel size")
    ap.add_argument("--no-plot", action="store_true")
    for f in fields(Settings):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args(argv)
    cfg = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    folders = (
        [args.cache / p for p in args.positions]
        if args.positions
        else sorted(
            (p for p in args.cache.iterdir() if (p / "tracking.json").exists()),
            key=lambda p: (len(p.name), p.name),
        )
    )
    rows = [r for folder in folders for r in position_lengths(folder)]
    rows, founders = summarize(rows, cfg)
    out = args.out or args.cache / "cell_length"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "lengths.csv", rows, args.um_per_px)
    _write_csv(out / "founders.csv", founders, args.um_per_px)
    if not args.no_plot and rows:
        plot(rows, founders, out / "length_traces.png", args.um_per_px)
    n_flag = sum(bool(f["flags"]) for f in founders)
    print(f"{len(founders)} founders, {len(rows)} outlines measured, {n_flag} flagged -> {out}")


if __name__ == "__main__":
    main()
