"""Build the per-image metadata table from a Micro-Manager acquisition's metadata.txt files.

Each position folder (``Pos*/``) holds a ``metadata.txt`` JSON with one ``FrameKey-<frame>-<channel>-<slice>``
entry per image. The table this writes is what ``metadata_csv`` in a project configuration expects:
``field,frame,channel,time_s,exposure_ms,file`` plus the wall-clock time, pixel size and every
light-source level that was recorded (columns ``light_<name>``), so excitation changes are visible.

``time_s`` is Micro-Manager's ``ElapsedTime-ms`` / 1000: one clock for the whole acquisition, shared by
all positions, starting when the acquisition started. Nothing is inferred from file modification times.
"""
import csv
import json
import re
from pathlib import Path

BASE_COLUMNS = ["field", "frame", "channel", "time_s", "exposure_ms", "file", "wall_time", "pixel_size_um"]
LEVEL_KEY = re.compile(r"^(?P<device>[A-Za-z0-9]+)-(?P<name>[A-Za-z0-9]+)_Level$")


def read_position(metadata_path, *, z_slice=None):
    """Rows for one position folder's metadata.txt."""
    metadata_path = Path(metadata_path)
    field = re.fullmatch(r"Pos(\d+)", metadata_path.parent.name)
    if not field:
        raise ValueError(f"Expected a Pos<N> folder: {metadata_path.parent}")
    data = json.loads(metadata_path.read_text())
    rows = []
    seen = set()
    slices = set()
    for key, entry in data.items():
        if not key.startswith("FrameKey-"):
            continue
        plane = int(key.rsplit("-", 1)[1])
        slices.add(plane)
        if z_slice is not None and plane != z_slice:
            continue
        image_key = (field.group(1), int(entry["Frame"]), entry["Channel"])
        if image_key in seen:
            raise ValueError(f"Duplicate metadata record {image_key}. Select a single --z-slice.")
        seen.add(image_key)
        row = {
            "field": field.group(1),
            "frame": int(entry["Frame"]),
            "channel": entry["Channel"],
            "time_s": float(entry["ElapsedTime-ms"]) / 1000.0,
            "exposure_ms": float(entry["Exposure-ms"]),
            "file": f"{metadata_path.parent.name}/{entry['FileName']}",
            "wall_time": entry.get("Time", ""),
            "pixel_size_um": entry.get("PixelSizeUm", ""),
        }
        for key_src, col_dst in (("XPositionUm", "x_um"), ("YPositionUm", "y_um")):
            val = entry.get(key_src)
            if val is not None and val != "":
                try:
                    row[col_dst] = float(val)
                except (TypeError, ValueError):
                    pass
        for name, value in entry.items():
            m = LEVEL_KEY.match(name)
            if m:
                row[f"light_{m['device']}_{m['name']}".lower()] = value
        rows.append(row)
    if len(slices) > 1 and z_slice is None:
        raise ValueError(f"Multiple Z slices in {metadata_path}. Select --z-slice.")
    if z_slice is not None and z_slice not in slices:
        raise ValueError(f"Requested Z slice {z_slice} missing in {metadata_path}")
    return rows


def _overlapping_positions(rows, min_separation_um=100.0):
    """Find distinct positions whose stage coordinates are closer than ``min_separation_um``."""
    coords = {}
    for r in rows:
        x, y = r.get("x_um"), r.get("y_um")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            coords.setdefault(r["field"], []).append((float(x), float(y)))
    medians = []
    for field, pts in sorted(coords.items(), key=lambda kv: int(kv[0])):
        xs = sorted(p[0] for p in pts)
        ys = sorted(p[1] for p in pts)
        medians.append((field, xs[len(xs) // 2], ys[len(ys) // 2]))
    overlaps = []
    for i, (f1, x1, y1) in enumerate(medians):
        for f2, x2, y2 in medians[i + 1 :]:
            dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
            if dist < min_separation_um:
                overlaps.append({"a": f1, "b": f2, "distance_um": round(dist, 1)})
    overlaps.sort(key=lambda o: o["distance_um"])
    return overlaps


def build_table(acquisition, output, *, z_slice=None):
    """Write the metadata table for every Pos*/metadata.txt under ``acquisition``. Returns a summary."""
    acquisition, output = Path(acquisition), Path(output)
    if output.exists():
        raise ValueError(f"{output} exists; choose a new file")
    if acquisition.resolve() in output.resolve().parents:
        raise ValueError("Write the table outside the raw acquisition folder")
    files = sorted(acquisition.glob("Pos*/metadata.txt"), key=lambda p: int(p.parent.name[3:]))
    if not files:
        raise FileNotFoundError(f"No Pos*/metadata.txt under {acquisition}")
    rows = [r for f in files for r in read_position(f, z_slice=z_slice)]
    for r in rows:
        if not (acquisition / r["file"]).is_file():
            raise FileNotFoundError(f"metadata.txt lists a missing image: {r['file']}")
    rows.sort(key=lambda r: (int(r["field"]), r["frame"], r["channel"]))
    extra = sorted({k for r in rows for k in r} - set(BASE_COLUMNS))
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BASE_COLUMNS + extra)
        writer.writeheader()
        writer.writerows(rows)
    channels = sorted({r["channel"] for r in rows})
    return {
        "output": str(output),
        "positions": len(files),
        "images": len(rows),
        "channels": {c: sum(r["channel"] == c for r in rows) for c in channels},
        "frames_per_position": max(r["frame"] for r in rows) + 1,
        "exposure_ms": sorted({r["exposure_ms"] for r in rows}),
        "overlapping_positions": _overlapping_positions(rows),
    }
