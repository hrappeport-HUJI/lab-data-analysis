import numpy as np
import pytest

from microscopy.adapters import get_adapter
from microscopy.demo import create
from microscopy.pipeline import run


def _write(folder, field, frame, labels):
    path = folder / f"Pos{field}" / f"{frame:09d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=labels)


def test_reads_filters_and_renumbers(tmp_path):
    labels = np.zeros((20, 20), np.uint16)
    labels[1:6, 1:6] = 7      # 25 px
    labels[10:12, 10:12] = 9  # 4 px: below min_area
    labels[14:19, 14:19] = 3
    _write(tmp_path, "4", 2, labels)
    seg = get_adapter("segmenter", "precomputed")
    out = seg.segment(np.zeros((20, 20)), context={"field": "4", "frame": 2},
                      parameters={"labels_dir": str(tmp_path), "min_area_px": 10})
    assert out.dtype == np.int32 and set(np.unique(out)) == {0, 1, 2}
    assert (out[1:6, 1:6] == 2).all() and (out[14:19, 14:19] == 1).all() and out[10, 10] == 0
    with pytest.raises(FileNotFoundError):
        seg.segment(np.zeros((20, 20)), context={"field": "4", "frame": 3}, parameters={"labels_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="do not match"):
        seg.segment(np.zeros((10, 10)), context={"field": "4", "frame": 2}, parameters={"labels_dir": str(tmp_path)})


def test_pipeline_with_precomputed_equals_the_source_segmentation(tmp_path):
    p = create(tmp_path / "demo")
    first = run(p, fields=["1"])
    folder = tmp_path / "labels"
    for plane in sorted(p.run_path(first["run_id"]).glob("labels/*.npz")):
        fi, frame = plane.stem.split("_")
        with np.load(plane) as stored:
            _write(folder, "1", int(frame), stored["labels"])
    p.config["segmentation"] = {"adapter": "precomputed", "labels_dir": str(folder), "min_area_px": 0}
    p.config["frame_workers"] = 2
    second = run(p, fields=["1"])
    assert second["founders"] == first["founders"]
    assert [o["area_px"] if "area_px" in o else o.get("area") for o in second["observations"]] == \
           [o["area_px"] if "area_px" in o else o.get("area") for o in first["observations"]]


def _precomputed_project(tmp_path, fields=("1",)):
    """Demo project that reads its label planes from files, plus one finished run."""
    p = create(tmp_path / "demo")
    first = run(p, fields=list(fields))
    folder = tmp_path / "labels"
    for plane in sorted(p.run_path(first["run_id"]).glob("labels/*.npz")):
        fi, frame = plane.stem.split("_")
        with np.load(plane) as stored:
            _write(folder, fields[int(fi)], int(frame), stored["labels"])
    p.config["segmentation"] = {"adapter": "precomputed", "labels_dir": str(folder), "min_area_px": 0}
    return p, folder, run(p, fields=list(fields))


def test_resume_refuses_replaced_or_removed_precomputed_labels(tmp_path):
    p, folder, done = _precomputed_project(tmp_path, ("1", "2"))
    rid = done["run_id"]
    assert run(p, fields=["1", "2"], resume_from=rid)["founders"] == done["founders"]

    path = folder / "Pos1" / f"{5:09d}.npz"
    original = path.read_bytes()
    with np.load(path) as stored:
        labels = stored["labels"].copy()
    labels[labels == labels.max()] = 0
    _write(folder, "1", 5, labels)
    with pytest.raises(ValueError, match=r"inputs changed.*field 1, 1 frame\(s\) from frame 5"):
        run(p, fields=["1", "2"], resume_from=rid)
    assert run(p, fields=["2"], resume_from=rid)["resumed_from"] == rid  # field 2 is unaffected

    path.unlink()
    with pytest.raises(ValueError, match="inputs changed"):
        run(p, fields=["1"], resume_from=rid)
    path.write_bytes(original)
    assert run(p, fields=["1"], resume_from=rid)["resumed_from"] == rid


def test_resume_continues_after_missing_labels_were_added(tmp_path):
    p, folder, done = _precomputed_project(tmp_path)
    path = folder / "Pos1" / f"{4:09d}.npz"
    later = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        run(p, fields=["1"])
    (failed,) = [d for d in (p.root / "runs").iterdir() if (d / "failed.json").exists()]
    path.write_bytes(later)
    assert run(p, fields=["1"], resume_from=failed.name)["founders"] == done["founders"]


class _WeightedSegmenter:
    """Stands in for a model whose weights are one file."""

    def __init__(self, weights):
        self.pretrained_model = weights

    def segment(self, image, *, context, parameters):
        return get_adapter("segmenter", "threshold").segment(image, context=context, parameters=parameters)


@pytest.mark.parametrize("where", ["setting", "attribute"])
def test_resume_refuses_replaced_model_weights(tmp_path, where):
    p = create(tmp_path / "demo")
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"first")
    if where == "setting":
        p.config["segmentation"]["model"] = {"weights": str(weights)}
    segmenter = _WeightedSegmenter(weights if where == "attribute" else None)
    rid = run(p, segmenter=segmenter, fields=["1"])["run_id"]
    assert run(p, segmenter=segmenter, fields=["1"], resume_from=rid)["resumed_from"] == rid
    weights.write_bytes(b"other")
    with pytest.raises(ValueError, match="inputs changed.*(model|weights)"):
        run(p, segmenter=segmenter, fields=["1"], resume_from=rid)


def test_resume_refuses_other_code_version_or_missing_fingerprint(tmp_path):
    from microscopy.storage import read_json, write_json

    p = create(tmp_path / "demo")
    rid = p.latest_run()
    path = p.run_path(rid) / "started.json"
    started = read_json(path)
    inputs = started["segmentation_inputs"]
    assert inputs["package_version"] and list(inputs["code"].values()) != [None]
    name = next(iter(inputs["code"]))
    for changed, message in [
        ({**inputs, "package_version": "0"}, "package version 0"),
        ({**inputs, "code": {name: "0"}}, "segmenter code"),
        (None, "did not record"),
    ]:
        write_json(path, {**started, "segmentation_inputs": changed})
        with pytest.raises(ValueError, match=message):
            run(p, fields=["1"], resume_from=rid)
    # The commit is information only: a tracking fix must not throw away hours of segmentation.
    write_json(path, {**started, "segmentation_inputs": {**inputs, "code_commit": "0"}})
    assert run(p, fields=["1"], resume_from=rid)["resumed_from"] == rid
