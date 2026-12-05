import sys
from pathlib import Path

from microscopy import lab_paths


def test_lab_root_defaults_to_ssd_and_honours_env(monkeypatch, tmp_path):
    monkeypatch.delenv(lab_paths.LAB_ROOT_ENV, raising=False)
    assert lab_paths.lab_root() == lab_paths.DEFAULT_LAB_ROOT
    roots = lab_paths.lab_roots()
    assert roots[0] == lab_paths.DEFAULT_LAB_ROOT
    assert set(lab_paths.LEGACY_LAB_ROOTS) <= set(roots)

    monkeypatch.setenv(lab_paths.LAB_ROOT_ENV, str(tmp_path))
    assert lab_paths.lab_roots()[0] == tmp_path


def _fake_env(root: Path, name: str) -> Path:
    exe = root / name / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    return exe


def test_shared_env_prefers_sibling_of_running_env(monkeypatch, tmp_path):
    sibling_root = tmp_path / "sibling"
    lab_root = tmp_path / "lab"
    monkeypatch.setattr(sys, "prefix", str(sibling_root / "env"))
    monkeypatch.setenv(lab_paths.LAB_ROOT_ENV, str(lab_root))

    lab_exe = _fake_env(lab_root, "env-gpu")
    assert lab_paths.shared_env_python("env-gpu") == str(lab_exe)

    sibling_exe = _fake_env(sibling_root, "env-gpu")
    assert lab_paths.shared_env_python("env-gpu") == str(sibling_exe)
    assert lab_paths.shared_env_python("env-missing") is None
