"""Projects created on Windows, or whose raw images moved, open elsewhere without editing the manifest."""

import json
import shutil

import pytest

from microscopy.cli import main
from microscopy.demo import create
from microscopy.images import read_frame
from microscopy.importing import inspect
from microscopy.pipeline import run
from microscopy.storage import RAW_ROOT_OVERRIDE, Project, digest, read_json, write_json
from microscopy.workbench.adapter import RunReviewModel


@pytest.fixture
def windows_project(tmp_path):
    """A project as an earlier Windows version wrote it, with its raw images copied somewhere else."""
    project = create(tmp_path / "demo")
    run_id = project.latest_run()
    manifest = [{**r, "path": r["path"].replace("/", "\\")} for r in project.manifest]
    config = {**read_json(project.root / "project.json"), "raw_root": "Q:\\synthetic\\raw",
              "manifest_digest": digest(manifest)}
    write_json(project.root / "manifest.json", manifest)
    write_json(project.root / "project.json", config)
    path = project.run_path(run_id) / "run.json"
    write_json(path, {**read_json(path), "manifest_digest": config["manifest_digest"]})
    raw = tmp_path / "copied"
    shutil.move(str(tmp_path / "demo" / "raw"), raw)
    return project.root, raw


def test_new_projects_store_forward_slashes(tmp_path):
    project = create(tmp_path / "demo")
    assert all("\\" not in r["path"] and "/" in r["path"] for r in project.manifest)
    assert all("/" in e["path"] for e in inspect(project.raw)["examples"])


def test_windows_project_opens_after_recording_the_raw_folder(windows_project, capsys):
    root, raw = windows_project
    before = {name: (root / name).read_bytes() for name in ("manifest.json", "project.json")}
    project = Project(root)
    key = next(iter(project.frames))
    with pytest.raises(FileNotFoundError, match="set-raw-root"):
        read_frame(project, *key)

    main(["set-raw-root", str(root), str(raw)])
    printed = json.loads(capsys.readouterr().out)
    assert printed["images_missing"] == 0 and printed["imported_raw_root"] == "Q:\\synthetic\\raw"
    assert before == {name: (root / name).read_bytes() for name in before}

    project = Project(root)
    for key, record in project.frames.items():
        assert list(read_frame(project, *key).shape) == record["shape"]
    project.config["frame_workers"] = 2  # worker processes open the project again from disk
    result = run(project, fields=["1"])
    assert result["raw_root_used"] == str(raw.resolve())
    assert read_json(project.run_path(result["run_id"]) / "started.json")["raw_root_used"] == str(raw.resolve())
    assert result["config"]["raw_root"] == "Q:\\synthetic\\raw"
    model = RunReviewModel(root, result["run_id"])
    assert model.render(model.all_effective()[0], 0)[0]


def test_backslash_paths_cannot_leave_the_raw_folder(windows_project):
    root, raw = windows_project
    project = Project(root)
    project.set_raw_root(raw)
    (raw.parent / "outside.tif").write_bytes(b"x")
    key, record = next(iter(project.frames.items()))
    record["path"] = "..\\outside.tif"
    with pytest.raises(ValueError, match="outside acquisition"):
        read_frame(project, *key)


def test_raw_folder_override_is_checked_and_local_to_a_computer(tmp_path):
    project = create(tmp_path / "demo")
    imported = project.raw
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="None of the"):
        project.set_raw_root(empty)
    with pytest.raises(FileNotFoundError):
        project.set_raw_root(tmp_path / "absent")
    with pytest.raises(ValueError, match="outside the raw"):
        project.set_raw_root(tmp_path / "demo")
    copy = tmp_path / "copy"
    shutil.copytree(imported, copy)
    first = copy / project.manifest[0]["path"]
    original = first.read_bytes()
    first.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="another acquisition"):
        project.set_raw_root(copy)
    assert not (project.root / RAW_ROOT_OVERRIDE).exists() and project.raw == imported

    first.write_bytes(original)
    (copy / project.manifest[-1]["path"]).unlink()  # a partial copy is allowed, and reported
    assert project.set_raw_root(copy)["images_missing"] == 1
    assert Project(project.root).raw == copy.resolve()
    shutil.rmtree(copy)  # e.g. the same project opened again on the computer that imported it
    assert Project(project.root).raw == imported
