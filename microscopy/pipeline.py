"""Algorithm runs are immutable; later corrections are independent review revisions."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from collections import deque
from functools import partial
import tempfile
import time
import multiprocessing
import inspect
import json
import subprocess
import zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage
from . import __version__
from .adapters import get_adapter, mask_source
from .colony import ColonyEvents
from .founder_tracker import FounderV2Events
from .images import read_frame, quality
from .storage import Project, atomic_path, utc, write_json, digest, file_digest
from .system import lower_priority
from importlib.metadata import version, PackageNotFoundError
import platform
import shutil
import os


STATELESS_SEGMENTERS = {"ThresholdSegmenter", "WatershedSegmenter", "PrecomputedSegmenter"}

# Resource guards: a run must never fill the disk or starve the machine.
MIN_FREE_DISK_GB = 3.0  # a running job stops (resumably) below this
LABEL_PLANE_MB = 1.2  # per-frame budget for compressed labels, nodes and atomic temporary files
WORKER_NICE = 10  # field worker processes run at lower priority so the computer stays usable


def free_disk_gb(path):
    return shutil.disk_usage(path).free / 2**30


def check_disk(path, need_gb=0.0):
    free = free_disk_gb(path)
    if free < MIN_FREE_DISK_GB + need_gb:
        raise RuntimeError(
            f"Not enough free disk: {free:.1f} GB free, this needs about {need_gb:.1f} GB plus a "
            f"{MIN_FREE_DISK_GB:.0f} GB safety margin. Free space, then resume with resume_from."
        )


def validate_labels(labels, shape):
    labels = np.asarray(labels)
    if (
        labels.shape != tuple(shape)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 0)
    ):
        raise ValueError(
            "Segmenter must return nonnegative integer labels matching Y,X shape"
        )
    if labels.max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError("Label IDs exceed supported range")
    return labels.astype(np.int32)


def validate_graph(observations, edges):
    byid = {r["id"]: r for r in observations}
    if len(byid) != len(observations):
        raise ValueError("Observation IDs must be unique")
    parents, children = {}, {}
    seen = set()
    for a, b in edges:
        if (a, b) in seen or a not in byid or b not in byid:
            raise ValueError("Invalid or duplicate tracking link")
        seen.add((a, b))
        if byid[a]["field"] != byid[b]["field"] or byid[a]["frame"] >= byid[b]["frame"]:
            raise ValueError("Tracking links must move forward within one field")
        parents.setdefault(b, []).append(a)
        children.setdefault(a, []).append(b)
    if any(len(p) > 1 for p in parents.values()) or any(
        len(c) > 2 for c in children.values()
    ):
        raise ValueError(
            "Merges or >2 daughters are ambiguous, not supported lineage links"
        )
    return byid, parents, children


def _structure_records(p, cfg, baseline_only, field):
    structural = cfg["structure_channel"]
    records = sorted(
        (
            r
            for r in p.manifest
            if r["field"] == field and r["channel"] == structural
        ),
        key=lambda r: r["frame"],
    )
    return records[:1] if baseline_only else records


def _field_plan(p, cfg, baseline_only, field):
    sp = cfg.get("segmentation", {})
    structural = cfg["structure_channel"]
    records = _structure_records(p, cfg, baseline_only, field)
    fsp = sp
    threshold_used = None
    if sp.get("threshold_from_first_frame") and field not in sp.get("threshold_by_field", {}):
        # One threshold per field, fixed at the first frame: an automatic threshold that rises
        # as colonies fill the field drops faint, non-growing cells late in the recording.
        from .adapters.watershed import auto_threshold

        first = read_frame(p, field, records[0]["frame"], structural)
        threshold_used = auto_threshold(first, float(sp.get("background_sigma_px", 8)))
        fsp = {**sp, "threshold_by_field": {**sp.get("threshold_by_field", {}), field: threshold_used}}
    return {"field": field, "records": records, "parameters": fsp,
            "threshold_used": threshold_used}


_WORKER = None
_NATIVE_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                       "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def _initialize_worker(project_root, cfg, segmenter, directory):
    global _WORKER
    # Also retain the inherited caps for libraries imported lazily in a worker.
    for name in _NATIVE_THREAD_VARS:
        os.environ[name] = "1"
    lower_priority(cfg.get("worker_nice", WORKER_NICE))
    _WORKER = Project(project_root), cfg, segmenter, Path(directory)


def _bounded_results(pool, function, jobs, limit):
    """Consume completions, keeping at most limit jobs (and their metadata) outstanding."""
    source = iter(jobs)
    pending = set()
    def fill():
        while len(pending) < limit:
            job = next(source, None)
            if job is None:
                break
            pending.add(pool.submit(function, job))
    fill()
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()
        fill()


def _frame_jobs(plans, reuse, interleave=True):
    """Frame tasks. Interleaved across fields for the parallel pool; field by field (the original order,
    which stateful custom segmenters rely on) for the serial path."""
    if not interleave:
        for fi, plan in enumerate(plans):
            for record in plan["records"]:
                yield fi, plan["field"], record, plan["parameters"], reuse.get(plan["field"])
        return
    queues = deque((fi, plan, iter(plan["records"])) for fi, plan in enumerate(plans))
    while queues:
        fi, plan, records = queues.popleft()
        record = next(records, None)
        if record is not None:
            yield fi, plan["field"], record, plan["parameters"], reuse.get(plan["field"])
            queues.append((fi, plan, records))


def _sidecar(directory, fi, frame):
    return directory / "prepared" / f"{fi:04}_{frame:09}.json"


def _save_labels_npz(stream, labels, **extra):
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in {"labels": labels, **extra}.items():
            if array.max(initial=0) < 65536:
                array = array.astype(np.uint16)
            with archive.open(name + ".npy", "w") as entry:
                np.lib.format.write_array(entry, array, allow_pickle=False)


def _extract_nodes(labels, fi, field, frame, time_s, label_file):
    regions = ndimage.find_objects(labels)
    if not regions:
        return []
    flat = labels.ravel()
    nz = np.flatnonzero(flat)
    if not nz.size:
        return []
    v = flat[nz]
    areas = np.bincount(v)
    y, x = np.divmod(nz, labels.shape[1])
    ysum = np.bincount(v, weights=y)
    xsum = np.bincount(v, weights=x)
    current = []
    for label, region in enumerate(regions, 1):
        if region is None:
            continue
        area = int(areas[label])
        ys, xs = region
        current.append({
            "id": f"f{fi}-t{frame}-o{label}",
            "field": field,
            "frame": frame,
            "time_s": time_s,
            "label": int(label),
            "labels_file": label_file,
            "x": float(xsum[label] / area),
            "y": float(ysum[label] / area),
            "area_px": area,
            "bbox": [int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)],
        })
    return current


def _prepare_frame(job, *, state=None):
    p, cfg, segmenter, directory = state if state is not None else _WORKER
    fi, field, record, fsp, reuse = job
    structural = cfg["structure_channel"]
    frame = record["frame"]
    q = {"field": field, "frame": frame, "channel": structural}
    if frame in cfg.get("quality", {}).get(
        "excluded_structure_frames", {}
    ).get(field, []):
        q.update(usable=False, reason="explicit_image_exclusion")
        write_json(_sidecar(directory, fi, frame),
                   {"schema_version": 1, "quality": q, "shape": None, "nodes": []})
        return fi, frame
    image = read_frame(p, field, frame, structural)
    q.update(quality(image))
    minimum = cfg.get("quality", {}).get("min_focus_score")
    q["usable"] = minimum is None or q["focus_score"] >= minimum
    q["reason"] = "" if q["usable"] else "focus_below_configured_threshold"
    saved = reuse / f"{frame:09}.npz" if reuse is not None else None
    paired = fsp.get("layout") in {"paired", "phoenix"}
    pair = None
    if q["usable"]:
        if saved is not None and saved.exists():
            with np.load(saved, allow_pickle=False) as stored:
                pair = mask_source.MaskPair.restore(stored, image.shape, paired)
        elif paired:
            pair = segmenter.segment_pair(image, context=record, parameters=fsp)
        else:
            labels = segmenter.segment(image, context=record, parameters=fsp)
            pair = mask_source.MaskPair(validate_labels(labels, image.shape))

    label_file = f"labels/{fi:04}_{frame:09}.npz"
    current = []
    if pair is not None:
        labels = pair.labels_filtered
        check_disk(directory)
        fd, temporary = tempfile.mkstemp(prefix=".labels-", suffix=".npz", dir=directory / "labels")
        try:
            with os.fdopen(fd, "wb") as stream:
                _save_labels_npz(stream, labels, **pair.arrays())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, directory / label_file)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        current = _extract_nodes(labels, fi, field, frame, record["time_s"], label_file)
        if paired:
            for node in current:
                node.update(source="filtered", original_label=int(pair.filtered_ids[node["label"]]))
    # These sidecars are produced afresh for this run, never trusted across resumes.
    # A completion marker is published only after its atomic label-plane replacement.
    write_json(_sidecar(directory, fi, frame),
               {"schema_version": 1, "quality": q, "shape": list(image.shape), "nodes": current})
    return fi, frame


def _baseline_founders(cfg, field, frame, first_frame, labels, current):
    founders = []
    # Unified tracks carry centroid and size review flags from the baseline plane.
    unified = cfg.get("tracking", {}).get("events") == "unified"
    margin = 0 if unified else cfg.get("founders", {}).get("edge_margin_px", 3)
    radius = cfg.get("founders", {}).get("isolation_px", 0)
    for node in current:
        x0, y0, x1, y1 = node["bbox"]
        reason = (
            "edge"
            if min(x0, y0, labels.shape[1] - x1, labels.shape[0] - y1)
            < margin
            else ""
        )
        if radius > 0:
            mask = labels == node["label"]
            nearby = ndimage.binary_dilation(
                mask, iterations=int(radius)
            )
            if np.any(nearby & (labels > 0) & ~mask):
                reason = "not_isolated"
        founders.append(
            {
                "id": node["id"],
                "observation_id": node["id"],
                "field": field,
                "baseline_frame": frame,
                "delayed_start": frame != first_frame,
                "excluded_reason": reason,
            }
        )
    return founders


def _follow_field(job):
    if len(job) == 7:
        cfg, tracker, directory, n_selected, fi, plan, project_root = job
    else:
        cfg, tracker, directory, n_selected, fi, plan = job
        project_root = directory.parent.parent
    field, records = plan["field"], plan["records"]
    tp = cfg.get("tracking", {})
    observations, edges, founders, qc = [], [], [], []
    previous, previous_labels, last_frame = [], None, None
    if hasattr(tracker, "reset"):
        tracker.reset()
    baseline = None
    threshold_used = plan["threshold_used"]
    events_mode = tp.get("events")
    unified = events_mode == "unified"
    planes = {}
    if unified:
        from .engine.bridge import UnifiedEvents

        project = Project(project_root)
        colony = UnifiedEvents(field, fi, [r["frame"] for r in records],
                               expected_frame_step=int(cfg.get("expected_frame_step", 1)),
                               baseline_only=cfg.get("analysis_scope") == "baseline_only",
                               **tp.get("unified", {}))
    elif events_mode == "colony":
        colony = ColonyEvents(tp.get("colony"), expected_frame_step=cfg.get("expected_frame_step", 1))
    elif events_mode == "founder_v2":
        colony = FounderV2Events(tp.get("founder_v2"), project_root=project_root, field=field, cfg=cfg)
    else:
        colony = None
    colony_started = False
    default_skip = events_mode in {"founder_v2", "unified"}
    skip_links = colony is not None and bool(tp.get("skip_pairwise_links", default_skip))

    for record in records:
        frame = record["frame"]
        check_disk(directory)  # stop resumably if free space runs low while replaying
        prepared = json.loads(_sidecar(directory, fi, frame).read_text())
        if prepared["schema_version"] != 1:
            raise ValueError("Unknown prepared-frame schema")
        q, current = prepared["quality"], prepared["nodes"]
        qc.append(q)
        if not q["usable"]:
            if type(tracker).__name__ != "CellLineageTracker":
                previous, previous_labels, last_frame = [], None, frame
            if colony_started:
                colony.skip(frame)
            continue
        paired = cfg.get("segmentation", {}).get("layout") in {"paired", "phoenix"}
        with np.load(directory / f"labels/{fi:04}_{frame:09}.npz", allow_pickle=False) as stored:
            pair = mask_source.MaskPair.restore(stored, prepared["shape"], paired)
        labels = pair.labels_filtered
        can_start = frame == records[0]["frame"] or cfg.get("founders", {}).get(
            "allow_delayed_start", False
        )
        if baseline is None and can_start:
            baseline = frame
            founders = _baseline_founders(cfg, field, frame, records[0]["frame"], labels, current)
        if unified and (colony_started or baseline == frame):
            image = read_frame(project, field, frame, cfg["structure_channel"])
            if colony_started:
                derived, current, optical = colony.update(frame, pair, image, current, time_s=record["time_s"])
            else:
                derived, current, optical = colony.start(frame, pair, image, current, founders)
                colony_started = True
            q["optical"] = optical
            if derived is not None:
                with atomic_path(directory / current[0]["labels_file"]) as temp, temp.open("wb") as stream:
                    _save_labels_npz(stream, derived)
                labels = derived
        elif colony is not None:
            if colony_started:
                colony.update(frame, labels, current)
            elif baseline == frame:
                colony.start(frame, labels, current, founders)
                colony_started = True
        step = int(cfg.get("expected_frame_step", 1))
        if not skip_links:
            if (previous or type(tracker).__name__ == "CellLineageTracker") and last_frame is not None and (frame == last_frame + step or
                    (type(tracker).__name__ == "CellLineageTracker" and frame == last_frame + 2 * step)):
                edges.extend(
                    tracker.link(
                        previous,
                        current,
                        previous_labels=previous_labels,
                        current_labels=labels,
                        parameters=tp,
                    )
                )
            elif type(tracker).__name__ == "CellLineageTracker":
                tracker.reset()
        if unified:
            planes[f"{field}|{frame}"] = (current[0]["labels_file"] if current
                                           else f"labels/{fi:04}_{frame:09}.npz")
        if unified and colony_started and frame != baseline:
            observations.extend(n for n in current if n["id"] in colony.accepted)
        else:
            observations.extend(current)
        # Heartbeat: lets a person or agent see that a long run is progressing (or has stalled).
        write_json(directory / "progress" / f"{fi:04}.json",
                   {"field": field, "frame": frame, "done": len(qc), "total": len(records), "updated": utc()})
        previous, previous_labels, last_frame = current, labels, frame
    # Publish a final replay count even when the last (or every) frame was excluded.
    write_json(directory / "progress" / f"{fi:04}.json",
               {"field": field, "frame": records[-1]["frame"], "done": len(qc),
                "total": len(records), "updated": utc()})
    print(f"Processed field {field} ({fi+1}/{n_selected})", flush=True)
    events = colony.finish(records[-1]["frame"]) if colony_started else {}
    if unified:
        # Keep the worker return tuple small and avoid rereading full observation histories.
        write_json(directory / "prepared" / f"{fi:04}_filaments.json",
                   list(colony.filament_tracks()))
    if colony_started:
        # Keep only what the founder events refer to (plus every baseline object). Storing every
        # object of every frame made one 24-field run.json 5.9 GB, too large to load in 16 GB RAM.
        # Label planes stay on disk and are listed so measurements still see all cells.
        planes.update({f"{o['field']}|{o['frame']}": o["labels_file"] for o in observations})
        if unified:
            write_json(directory / "prepared" / f"{fi:04}_evidence.json",
                       colony.evidence(), indent=None)
        keep = {f["observation_id"] for f in founders}
        for event in events.values():
            keep.update(event["observation_ids"])
        observations = [o for o in observations if o["id"] in keep]
        edges = [e for e in edges if e[0] in keep and e[1] in keep]
    return fi, (observations, edges, founders, qc, events, threshold_used, planes)


def _code_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _named_files(value, name):
    """(name, path) of every existing file named by a string or Path inside a nested setting."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _named_files(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _named_files(item, f"{name}.{index}")
    elif isinstance(value, (str, Path)) and str(value):
        try:
            if Path(value).is_file():
                yield name, Path(value)
        except (OSError, ValueError):  # not a possible path, e.g. a long description
            pass


def _segmentation_inputs(cfg, segmenter, records_by_field):
    """Fingerprint of what the label planes depend on besides the images and the settings.

    ``files``: model weights and other files named by the segmentation settings or held by the segmenter.
    ``frames``: per field, one or more files per frame for file-backed segmenters (null if missing).
    ``code``: source of the segmenter's classes, as whole modules except for a class defined in the
    launching script, which is itself edited to add ``resume_from``. ``code_commit`` is recorded for information only,
    so that a run which failed in tracking can be resumed after a fix that leaves segmentation alone.
    """
    sp = cfg.get("segmentation", {})
    found = [*_named_files(sp, "segmentation"), *_named_files(getattr(segmenter, "__dict__", {}), "segmenter")]
    files = {name: file_digest(path) for name, path in found}
    frames = {}
    input_path = getattr(segmenter, "input_path", None)
    input_paths = getattr(segmenter, "input_paths", None)
    code = {}
    if input_paths is not None:
        code[mask_source.__name__] = file_digest(mask_source.__file__)
    if input_paths is not None or input_path is not None:
        for field, records in records_by_field.items():
            frames[field] = {}
            for record in records:
                paths = input_paths(record, sp) if input_paths else [Path(input_path(record, sp))]
                hashes = [file_digest(path) if path.is_file() else None for path in paths]
                frames[field][str(record["frame"])] = hashes[0] if len(hashes) == 1 else hashes
    for cls in type(segmenter).__mro__[:-1]:
        name = f"{cls.__module__}.{cls.__qualname__}"
        try:
            code[name] = (digest(inspect.getsource(cls)) if cls.__module__ == "__main__"
                          else file_digest(inspect.getsourcefile(cls)))
        except (OSError, TypeError):  # defined interactively: there is no source to compare
            code[name] = None
    return {"schema_version": 1, "package_version": __version__, "code_commit": _code_commit(),
            "files": files, "frames": frames, "code": code}


def _changed_inputs(earlier, current, reuse):
    """What changed since the earlier run, counting only frames whose saved label plane would be reused."""
    changed = []
    if earlier["package_version"] != current["package_version"]:
        changed.append(f"package version {earlier['package_version']} -> {current['package_version']}")
    for kind, title in [("files", "file"), ("code", "segmenter code")]:
        a, b = earlier[kind], current[kind]
        changed += [f"{title} {name}" for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)]
    for field, now in current["frames"].items():
        before = earlier["frames"].get(field, {})
        frames = [
            int(frame) for frame, value in now.items()
            if field in reuse and (reuse[field] / f"{int(frame):09}.npz").exists()
            and (value is None or before.get(frame) != value)
        ]
        if frames:
            changed.append(f"labels of field {field}, {len(frames)} frame(s) from frame {min(frames)}")
    return changed


def _reusable_labels(p, resume_from, cfg, segmenter, selected, inputs):
    """Map field -> labels path prefix in an earlier run with identical segmentation settings and inputs."""
    started = p.run_path(resume_from) / "started.json"
    if not started.exists():
        raise ValueError(f"Run {resume_from} has no started.json; it cannot be resumed")
    earlier = json.loads(started.read_text())

    def settings(c):
        seg = {k: v for k, v in c.get("segmentation", {}).items() if k not in {"workers"}}
        return seg, c["structure_channel"], c.get("quality", {}), c.get("manifest_digest")

    if settings(earlier["config"]) != settings(cfg) or earlier["segmenter_class"] != _class(segmenter):
        raise ValueError(f"Run {resume_from} used different segmentation settings; start a fresh run")
    labels = p.run_path(resume_from) / "labels"
    index = {field: i for i, field in enumerate(earlier["fields"])}
    reuse = {f: _Prefix(labels, index[f]) for f in selected if f in index}
    recorded = earlier.get("segmentation_inputs")
    if recorded is None:
        raise ValueError(f"Run {resume_from} did not record its segmentation inputs (older version), so "
                         "its saved labels cannot be checked; start a fresh run")
    changed = _changed_inputs(recorded, inputs, reuse)
    if changed:
        raise ValueError(f"Segmentation inputs changed since run {resume_from}: {'; '.join(changed)}. "
                         "Its saved labels are out of date; start a fresh run")
    return reuse


class _Prefix:
    """labels/<fi>_<frame>.npz of an earlier run, addressable as prefix / f"{frame:09}.npz"."""

    def __init__(self, folder, fi):
        self.folder, self.fi = Path(folder), fi

    def __truediv__(self, name):
        return self.folder / f"{self.fi:04}_{name}"


def _class(obj):
    return type(obj).__module__ + "." + type(obj).__qualname__


def run(project, *, segmenter=None, tracker=None, fields=None, baseline_only=False, resume_from=None):
    """Run segmentation and tracking. ``resume_from``: id of an earlier run (usually one that failed
    part-way) whose saved label planes are reused. Refused if the segmentation settings, precomputed
    labels, model weights, segmenter code or package version changed since."""
    p = project if isinstance(project, Project) else Project(project)
    cfg = json.loads(json.dumps(p.config))
    cfg["analysis_scope"] = "baseline_only" if baseline_only else "time_series"
    sp, tp = cfg.get("segmentation", {}), cfg.get("tracking", {})
    segmenter = segmenter or get_adapter("segmenter", sp.get("adapter", "threshold"))
    tracker = tracker or get_adapter("tracker", tp.get("adapter", "overlap"))
    run_id = p.new_id("run")
    directory = p.run_path(run_id)
    directory.mkdir(parents=True)
    observations, edges, founders, qc = [], [], [], []
    structural = cfg["structure_channel"]
    selected = sorted({r["field"] for r in p.manifest if r["channel"] == structural})
    if fields is not None:
        unknown = set(fields) - set(selected)
        if unknown:
            raise ValueError(f"Unknown pilot fields: {unknown}")
        selected = [f for f in selected if f in fields]
    try:
        inputs = _segmentation_inputs(
            cfg, segmenter, {field: _structure_records(p, cfg, baseline_only, field) for field in selected})
        reuse = _reusable_labels(p, resume_from, cfg, segmenter, selected, inputs) if resume_from else {}
        n_frames = sum(1 for r in p.manifest if r["channel"] == structural and r["field"] in selected)
        check_disk(directory, need_gb=n_frames * LABEL_PLANE_MB / 1024)
        write_json(directory / "started.json", {
            "config": cfg, "fields": selected, "segmenter_class": _class(segmenter),
            "resumed_from": resume_from, "created_at": utc(),
            "raw_root_used": str(p.raw), "segmentation_inputs": inputs})
        field_workers = int(cfg.get("field_workers", 1))
        if not 1 <= field_workers <= 8:
            raise ValueError("field_workers must be 1-8")
        if field_workers > 1 and (
            type(segmenter).__name__ not in STATELESS_SEGMENTERS
            or type(tracker).__name__ not in {"OverlapTracker", "CentroidTracker", "CellLineageTracker"}
        ):
            raise ValueError(
                "Parallel fields currently require stateless reference adapters"
            )
        frame_workers = int(cfg.get("frame_workers", max(field_workers, int(sp.get("workers", 1)))))
        if not 1 <= frame_workers <= 8 or not 1 <= int(sp.get("workers", 1)) <= 8:
            raise ValueError("Segmentation workers must be 1–8")
        workers = frame_workers
        if workers > 1 and (type(segmenter).__name__ not in STATELESS_SEGMENTERS
                            or type(tracker).__name__ not in {"OverlapTracker", "CentroidTracker", "CellLineageTracker"}):
            raise ValueError("Parallel segmentation requires stateless reference adapters")
        plans = [_field_plan(p, cfg, baseline_only, field) for field in selected]
        if hasattr(segmenter, "preflight"):
            for plan in plans:
                segmenter.preflight(plan["records"], plan["parameters"])
        write_json(directory / "field_plan.json", plans)
        for folder in ("progress", "labels", "prepared"):
            (directory / folder).mkdir(exist_ok=True)
        write_json(directory / "status.json", {"state": "running", "phase": "segmentation",
                   "pid": os.getpid(), "workers": workers, "started": utc()})
        # A single pool, with a phase barrier. The serial path keeps custom adapters usable.
        Pool = ProcessPoolExecutor if workers > 1 else ThreadPoolExecutor
        kwargs = dict(max_workers=workers)
        if workers > 1:
            kwargs.update(initializer=_initialize_worker, initargs=(str(p.root), cfg, segmenter, directory),
                          mp_context=multiprocessing.get_context("spawn"))
        # Windows spawn inherits these before importing NumPy/SciPy in the child.
        saved_environment = {name: os.environ.get(name) for name in _NATIVE_THREAD_VARS}
        for name in _NATIVE_THREAD_VARS:
            os.environ[name] = "1"
        field_pool = Pool(**kwargs)
        failed = True
        phase_start = time.perf_counter()
        try:
            prepare = (_prepare_frame if workers > 1 else
                       partial(_prepare_frame, state=(p, cfg, segmenter, directory)))
            counts = [0] * len(plans)
            for fi, frame in _bounded_results(field_pool, prepare,
                                              _frame_jobs(plans, reuse, interleave=workers > 1), 2 * frame_workers):
                counts[fi] += 1
                write_json(directory / "progress" / f"segmented-{fi:04}.json",
                           {"field": selected[fi], "frame": frame, "segmented": counts[fi],
                            "total": len(plans[fi]["records"]), "updated": utc()})
            segmentation_s = time.perf_counter() - phase_start
            write_json(directory / "status.json", {"state": "running", "phase": "replay",
                       "pid": os.getpid(), "workers": workers, "updated": utc()})
            phase_start = time.perf_counter()
            jobs = [(cfg, tracker, directory, len(selected), fi, plan, str(p.root))
                    for fi, plan in enumerate(plans)]
            results = dict(_bounded_results(field_pool, _follow_field, jobs, min(field_workers, workers)))
            replay_s = time.perf_counter() - phase_start
            founder_events, field_thresholds, label_planes = {}, {}, {}
            for fi, field in enumerate(selected):
                obs, links, roots, checks, events, used, planes = results.pop(fi)
                founder_events.update(events)
                label_planes.update(planes)
                if used is not None:
                    field_thresholds[field] = used
                observations.extend(obs)
                edges.extend(links)
                founders.extend(roots)
                qc.extend(checks)
            failed = False
        except BrokenProcessPool as e:
            raise RuntimeError(
                'A field worker process died. Put the call inside `if __name__ == "__main__":` '
                '(worker processes re-import the script), or set worker counts to 1.'
            ) from e
        finally:
            field_pool.shutdown(wait=not failed, cancel_futures=failed)
            for name, value in saved_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        write_json(directory / "timing.json", {"segmentation_s": segmentation_s,
                   "replay_s": replay_s, "workers": workers, "field_workers": field_workers})
        validate_graph(observations, edges)
        check_disk(directory)  # room for run.json before publishing it
        dependencies = {}
        for name in ["numpy", "scipy", "pandas", "tifffile", "Pillow", "matplotlib", "scikit-image"]:
            try:
                dependencies[name] = version(name)
            except PackageNotFoundError:
                dependencies[name] = None
        source_hashes = {
            str(path.relative_to(Path(__file__).parent)): file_digest(path)
            for path in Path(__file__).parent.rglob("*.py")
            if "tests" not in path.parts
        }
        result = {
            "python_version": platform.python_version(),
            "dependencies": dependencies,
            "source_sha256": source_hashes,
            "schema_version": 1,
            "run_id": run_id,
            "manifest_digest": cfg["manifest_digest"],
            "created_at": utc(),
            "package_version": __version__,
            "code_commit": inputs["code_commit"],
            "raw_root_used": str(p.raw),
            "config": cfg,
            "segmenter_class": type(segmenter).__module__
            + "."
            + type(segmenter).__qualname__,
            "tracker_class": type(tracker).__module__
            + "."
            + type(tracker).__qualname__,
            "fields": selected,
            "observations": observations,
            "edges": [list(e) for e in edges],
            "founders": founders,
            "quality": qc,
        }
        if tp.get("events") in {"colony", "founder_v2", "unified"}:
            result["founder_events"] = founder_events
            result["label_planes"] = label_planes
            result["graph_scope"] = "founder_colonies" if tp["events"] == "colony" else tp["events"]
            if tp["events"] == "unified":
                from .engine.bridge import engine_digest
                from .engine.contract import ENGINE_SCHEMA, write_filament_tracks

                result["engine_schema"] = ENGINE_SCHEMA
                write_filament_tracks(directory / "filament_tracks.csv", (
                    row for fi in range(len(selected))
                    for row in json.loads((directory / "prepared" / f"{fi:04}_filaments.json").read_bytes())
                ))
                result["engine_digest"] = engine_digest({"step": int(cfg.get("expected_frame_step", 1)),
                                                         **tp.get("unified", {})})
                result["mask_digest"] = digest(inputs["frames"] or {
                    path.name: file_digest(path) for path in (directory / "labels").glob("*.npz")
                })
        if field_thresholds:
            result["field_thresholds"] = field_thresholds
        if resume_from:
            result["resumed_from"] = resume_from
        write_json(directory / "run.json", result)
        write_json(directory / "status.json", {"state": "complete", "ended": utc()})
        write_json(p.root / "latest_run.json", {"run_id": run_id})
        return result
    except Exception as e:
        write_json(directory / "failed.json", {"error": str(e), "created_at": utc()})
        write_json(directory / "status.json", {"state": "failed", "error": str(e)[:500], "ended": utc()})
        raise
