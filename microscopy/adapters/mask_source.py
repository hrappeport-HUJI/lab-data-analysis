"""Frame-numbered mask sources. Each plane has its own source ID namespace."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import tifffile


def _validated(value, shape):
    from ..pipeline import validate_labels

    if value.ndim != 2 or value.shape != tuple(shape):
        raise ValueError(f"Mask labels {value.shape} do not match the image {shape}")
    return validate_labels(value, shape)


def _dense(value, shape, min_area=1):
    labels = _validated(value, shape)
    ids, counts = np.unique(labels, return_counts=True)
    source = np.r_[np.int32(0), ids[(ids > 0) & (counts >= min_area)]]
    # Avoid allocating a lookup table indexed by the largest external ID.
    dense = np.searchsorted(source, labels).astype(np.int32)
    if len(source) - 1 < np.count_nonzero(ids):
        dense[source[dense.clip(max=len(source)-1)] != labels] = 0
    return dense, source


@dataclass(frozen=True)
class MaskPair:
    labels_filtered: np.ndarray
    labels_raw: np.ndarray | None = None
    filtered_ids: np.ndarray | None = None
    raw_ids: np.ndarray | None = None

    @classmethod
    def from_planes(cls, filtered, shape, raw=None, *, min_area=1):
        labels, ids = _dense(filtered, shape, min_area if raw is None else 1)
        if raw is None:
            return cls(labels, filtered_ids=ids)
        original, raw_ids = _dense(raw, shape)
        return cls(labels, original, ids, raw_ids)

    @classmethod
    def restore(cls, archive, shape, paired):
        """Validate both planes and their reversible maps before reuse."""
        if archive.files.count("labels") != 1:
            raise ValueError("Missing or ambiguous saved labels")
        labels = _validated(archive["labels"], shape)
        if not paired:
            return cls(labels)
        required = {"labels_raw", "filtered_ids", "raw_ids"}
        if any(archive.files.count(key) != 1 for key in required):
            raise ValueError("Incomplete saved mask pair")
        raw = _validated(archive["labels_raw"], shape)
        maps = []
        for plane, key in [(labels, "filtered_ids"), (raw, "raw_ids")]:
            ids = archive[key]
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or ids[0] != 0
                    or np.any(ids[1:] <= ids[:-1]) or ids[-1] > np.iinfo(np.int32).max
                    or int(plane.max(initial=0)) + 1 != len(ids)
                    or not np.bincount(plane.ravel())[1:].all()):
                raise ValueError(f"Invalid saved mask map {key}")
            maps.append(ids.astype(np.int32))
        return cls(labels, raw, *maps)

    def arrays(self):
        if self.labels_raw is None:
            return {}
        return dict(labels_raw=self.labels_raw, filtered_ids=self.filtered_ids, raw_ids=self.raw_ids)


def input_paths(root, field, frame, layout):
    folder = Path(root) / f"Pos{field}"
    name = f"{int(frame):09d}.npz"
    if layout == "phoenix":
        return tuple(Path(root) / half / folder.name / ("img_" + name)
                     for half in ("labels_raw", "labels_filtered"))
    if layout == "paired":
        choices = [folder / name, folder / ("img_" + name)]
        found = [p for p in choices if p.is_file()]
        if len(found) > 1:
            raise ValueError(f"Ambiguous mask files for Pos{field} frame {frame}")
        return (found[0] if found else choices[0],)
    if layout == "legacy":
        return (folder / name,)
    raise ValueError(f"Unknown mask layout {layout!r}")


def _arrays(path, *keys):
    with np.load(path, allow_pickle=False) as archive:
        if any(archive.files.count(key) != 1 for key in keys):
            raise ValueError(f"Missing or ambiguous mask keys {keys} in {path}")
        return tuple(archive[key] for key in keys)


def read_pair(paths, shape, layout, min_area=1):
    if layout == "phoenix":
        raw, = _arrays(paths[0], "labels")
        filtered, = _arrays(paths[1], "labels")
    elif layout == "paired":
        raw, filtered = _arrays(paths[0], "labels_raw", "labels_filtered")
    else:
        filtered, = _arrays(paths[0], "labels")
        raw = None
    return MaskPair.from_planes(filtered, shape, raw, min_area=min_area)


def _legacy_plane(value):
    # Older stack writers used floating-point or boolean arrays for binary masks.
    if value.dtype.kind in "bf" and np.all((value >= 0) & (value <= np.iinfo(np.int32).max)
                                         & (value == np.floor(value))):
        value = value.astype(np.int64)
    return _validated(value, value.shape)


def load_mask_stack(masks_dir: Path | None, pos: str, frames: list[int],
                     numbering: str = "auto", frame_pattern: str | None = None) -> list[np.ndarray] | None:
    """Resolve the entire position before reading any per-frame masks."""
    if masks_dir is None or not frames:
        return None
    root = Path(masks_dir)
    sources = []
    for stem in (f"Pos{pos}", pos):
        folder = root / stem
        if folder.is_dir():
            sources.append(folder)
        sources.extend(path for ext in (".npz", ".npy") if (path := root / (stem + ext)).is_file())
    if len(sources) != 1:
        raise ValueError(f"Expected one mask source for Pos{pos}, found {sources}")
    source = sources[0]
    if source.is_file():
        plane_frames = None
        if source.suffix == ".npz":
            with np.load(source, allow_pickle=False) as archive:
                stack = archive["labels"]
                if "frames" in archive:
                    plane_frames = archive["frames"]
        else:
            stack = np.load(source, allow_pickle=False)
        if stack.ndim != 3:
            raise ValueError(f"Expected a stack of 2-D masks in {source}, got shape {stack.shape}")
        if plane_frames is None:
            if len(stack) != len(frames):
                raise ValueError(
                    f"Expected exactly {len(frames)} masks in structure-frame order in {source}, "
                    f"got {len(stack)}. For indexed stacks supply NPZ arrays 'labels' and 'frames'."
                )
            indices = range(len(stack))
        else:
            if plane_frames.shape != (len(stack),) or not np.issubdtype(plane_frames.dtype, np.integer):
                raise ValueError(f"Expected one integer acquisition frame per mask in {source}")
            by_frame = {int(frame): i for i, frame in enumerate(plane_frames)}
            if len(by_frame) != len(stack):
                raise ValueError(f"Duplicate mask frame numbers in {source}")
            missing = sorted(set(frames) - by_frame.keys())
            if missing:
                raise ValueError(f"Missing masks for acquisition frames {missing} in {source}")
            indices = [by_frame[frame] for frame in frames]
        return [_legacy_plane(stack[i]) for i in indices]

    by_number = defaultdict(list)
    pattern = re.compile(frame_pattern) if frame_pattern else None
    if pattern and "frame" not in pattern.groupindex:
        raise ValueError("Mask frame pattern requires a named group (?P<frame>...)")
    for path in source.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".npy", ".tif", ".tiff"}:
            continue
        if pattern:
            match = pattern.fullmatch(path.stem)
            if match:
                by_number[int(match["frame"])].append(path)
            continue
        # Micro-Manager filenames include both a frame number and a slice.
        mm = re.fullmatch(r"img_(\d+)_.+_\d+(?:_.*)?", path.stem)
        numbers = [mm[1]] if mm else re.findall(r"\d+", path.stem)
        if len(numbers) > 1:
            raise ValueError(f"Ambiguous mask filename {path.name}. Set --mask-frame-pattern.")
        if numbers:
            by_number[int(numbers[0])].append(path)
    conventions = {"acquisition": frames, "index": range(len(frames))}
    if numbering not in ("auto", *conventions):
        raise ValueError(f"Unknown mask numbering {numbering!r}")
    choices = conventions if numbering == "auto" else {numbering: conventions[numbering]}
    matches = set()
    problems = []
    for name, numbers in choices.items():
        hits = [by_number[n] for n in numbers]
        invalid = [fr for fr, paths in zip(frames, hits) if len(paths) != 1]
        if invalid:
            problems.append(f"{name}: missing or ambiguous at frames {invalid}")
            continue
        paths = tuple(group[0] for group in hits)
        if len(set(paths)) == len(paths):
            matches.add(paths)
        else:
            problems.append(f"{name}: multiple frames match the same mask")
    if len(matches) > 1:
        problems.append("both acquisition and index numbering give complete but different mappings")
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous mask mapping for Pos{pos}: {problems}. "
                         "Use --mask-numbering to select a complete convention.")
    planes = []
    for path in matches.pop():
        data = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else tifffile.imread(path)
        planes.append(_legacy_plane(data))
    return planes


class FrameMasks:
    """Resolve onboarding inputs once, without loading a whole paired movie into RAM."""

    def __init__(self, root, field, frames, numbering="auto", frame_pattern=None):
        self.paths = {}
        self.legacy = None
        root = Path(root)
        halves = [root / name / f"Pos{field}" for name in ("labels_raw", "labels_filtered")]
        folder = root / f"Pos{field}"
        remote = any(path.is_dir() for path in halves)
        archives = folder.is_dir() and any(folder.glob("*.npz"))
        if remote or archives:
            other = [root / field, *(root / (stem + ext) for stem in (field, folder.name)
                                    for ext in (".npy", ".npz"))]
            if (any(p.exists() for p in other) or (remote and folder.exists())
                    or (archives and any(p.suffix.lower() in {".npy", ".tif", ".tiff"} for p in folder.iterdir()))):
                raise ValueError(f"Ambiguous mask sources for Pos{field}")
            self.layout = "phoenix" if remote else "paired"
            for frame in frames:
                paths = input_paths(root, field, frame, self.layout)
                for path in paths:
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing mask for Pos{field} frame {frame}: {path}")
                self.paths[frame] = paths
            if archives:
                with np.load(self.paths[frames[0]][0], allow_pickle=False) as archive:
                    if not {"labels_filtered", "labels_raw"}.intersection(archive.files):
                        self.layout = "legacy"
        else:
            self.layout = "legacy"
            stack = load_mask_stack(root, field, frames, numbering, frame_pattern)
            self.legacy = dict(zip(frames, stack))

    def read(self, frame, shape):
        if self.legacy is not None:
            return MaskPair.from_planes(self.legacy[frame], shape)
        return read_pair(self.paths[frame], shape, self.layout)
