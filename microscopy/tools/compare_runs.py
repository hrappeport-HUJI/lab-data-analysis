"""Compare immutable runs, including every base/derived label pixel and scientific JSON value."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

SCIENTIFIC = [
    "schema_version", "package_version", "manifest_digest", "fields", "observations",
    "edges", "founders", "quality", "founder_events", "field_thresholds", "label_planes",
    "graph_scope", "segmenter_class", "tracker_class", "dependencies", "python_version",
    "engine_schema", "engine_digest", "mask_digest",
]


def _normalize_rel(rel_path):
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        return None
    return p.as_posix()


def _collect_archives(run_dir: Path, run_data: dict):
    """Return (present_map, referenced_set, missing_list, invalid_list) relative to run_dir."""
    root = run_dir.resolve()
    present = {}
    labels_dir = run_dir / "labels"
    if labels_dir.is_dir():
        for path in sorted(labels_dir.glob("*.npz")):
            present[f"labels/{path.name}"] = path

    raw_refs = []
    label_planes = run_data.get("label_planes")
    if isinstance(label_planes, dict):
        raw_refs.extend(label_planes.values())
    for obs in run_data.get("observations") or []:
        if isinstance(obs, dict) and obs.get("labels_file"):
            raw_refs.append(obs["labels_file"])

    referenced = set()
    missing = []
    invalid = []
    for raw in sorted({str(r) for r in raw_refs}):
        norm = _normalize_rel(raw)
        if norm is None:
            invalid.append(raw)
            continue
        referenced.add(norm)
        target = (run_dir / norm).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            invalid.append(raw)
            continue
        if target.is_file():
            present[norm] = target
        else:
            missing.append(norm)

    return present, referenced, sorted(set(missing)), sorted(set(invalid))


def _run_meta(run_dir: Path, run_data: dict):
    return {
        "path": str(run_dir),
        "run_id": run_data.get("run_id"),
        "package_version": run_data.get("package_version"),
        "resume_from": run_data.get("resume_from") or (run_data.get("config") or {}).get("resume_from"),
    }


def compare(reference, candidate, *, json_only=False):
    reference, candidate = Path(reference), Path(candidate)
    diag = sys.stderr if json_only else sys.stdout

    def log(msg):
        print(msg, file=diag, flush=True)

    a, b = [json.loads((p / "run.json").read_text()) for p in (reference, candidate)]
    differences = 0

    def diff(left, right, path):
        nonlocal differences
        if type(left) is not type(right):
            log(f"DIFF {path}: type {type(left).__name__} != {type(right).__name__}")
            differences += 1
        elif isinstance(left, dict):
            for k in sorted(left.keys() | right.keys()):
                if k not in left or k not in right:
                    log(f"DIFF {path}/{k}: missing key")
                    differences += 1
                else:
                    diff(left[k], right[k], f"{path}/{k}")
        elif isinstance(left, list):
            if len(left) != len(right):
                log(f"DIFF {path}: lengths {len(left)} != {len(right)}")
                differences += 1
            for i, (x, y) in enumerate(zip(left, right)):
                diff(x, y, f"{path}/{i}")
        elif left != right:
            log(f"DIFF {path}: {left!r} != {right!r}")
            differences += 1

    for key in SCIENTIFIC:
        diff(a.get(key), b.get(key), key)

    ca, cb = [json.loads(json.dumps(r.get("config", {}))) for r in (a, b)]
    for cfg in (ca, cb):
        cfg.pop("frame_workers", None)
        cfg.pop("field_workers", None)
        cfg.pop("worker_nice", None)
        cfg.get("segmentation", {}).pop("workers", None)
    diff(ca, cb, "semantic_config")

    pa, refs_a, missing_a, invalid_a = _collect_archives(reference, a)
    pb, refs_b, missing_b, invalid_b = _collect_archives(candidate, b)

    for side, miss in (("reference", missing_a), ("candidate", missing_b)):
        for rel in miss:
            log(f"MISSING {side}: {rel}")
    for side, inv in (("reference", invalid_a), ("candidate", invalid_b)):
        for rel in inv:
            log(f"INVALID {side}: {rel}")

    incomplete = bool(missing_a or missing_b or invalid_a or invalid_b)

    diff(sorted(pa), sorted(pb), "label_files")
    common = sorted(pa.keys() & pb.keys())
    for number, rel in enumerate(common, 1):
        with np.load(pa[rel], allow_pickle=False) as x, np.load(pb[rel], allow_pickle=False) as y:
            diff(sorted(x.files), sorted(y.files), f"{rel}/arrays")
            for key in sorted(set(x.files) & set(y.files)):
                left, right = x[key], y[key]
                if left.dtype != right.dtype or left.shape != right.shape or not np.array_equal(left, right):
                    log(f"DIFF {rel}/{key}: arrays {left.shape}/{left.dtype} != {right.shape}/{right.dtype}")
                    differences += 1
        if number % 64 == 0:
            log(f"Compared {number}/{len(common)} label planes")

    base_count = sum(1 for rel in common if rel.startswith("labels/"))
    derived_count = sum(1 for rel in common if rel.startswith("derived/"))
    other_count = len(common) - base_count - derived_count

    excluded_scope = ["filament_tracks.csv", "prepared/*", "runtime_timing", "biological_accuracy"]
    summary = {
        "equivalent": (differences == 0) and (not incomplete),
        "incomplete": incomplete,
        "differences": differences,
        "missing_files": {"reference": missing_a, "candidate": missing_b},
        "invalid_paths": {"reference": invalid_a, "candidate": invalid_b},
        "reference": _run_meta(reference, a),
        "candidate": _run_meta(candidate, b),
        "fields": a.get("fields"),
        "excluded_structure_frames": {
            "reference": (a.get("config") or {}).get("quality", {}).get("excluded_structure_frames", {}),
            "candidate": (b.get("config") or {}).get("quality", {}).get("excluded_structure_frames", {}),
        },
        "label_planes": len(common),
        "base_label_planes": base_count,
        "derived_label_planes": derived_count,
        "other_label_planes": other_count,
        "referenced_label_planes": {"reference": len(refs_a), "candidate": len(refs_b)},
        "observations": len(a.get("observations", [])),
        "edges": len(a.get("edges", [])),
        "founders": len(a.get("founders", [])),
        "founder_events": len(a.get("founder_events", {})),
        "excluded_from_verdict": excluded_scope,
        "filament_tracks_present": {
            "reference": (reference / "filament_tracks.csv").is_file(),
            "candidate": (candidate / "filament_tracks.csv").is_file(),
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


def exit_code(summary: dict) -> int:
    if summary.get("incomplete"):
        return 2
    return 0 if summary.get("equivalent") else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact scientific-output comparison across run.json, base labels/, and referenced derived/ masks; ignores only run provenance and scheduling settings."
    )
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit only the JSON summary on stdout and send DIFF/MISSING/progress diagnostics to stderr.",
    )
    args = parser.parse_args(argv)
    summary = compare(args.reference, args.candidate, json_only=args.json)
    return exit_code(summary)


if __name__ == "__main__":
    raise SystemExit(main())
