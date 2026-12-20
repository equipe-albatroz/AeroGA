"""Tests for PyInstaller-safe path resolution utilities."""

from __future__ import annotations

import sys
from pathlib import Path

from AeroGA.Utilities import paths


def test_dev_mode_finds_bundled_resources():
    assert not paths.is_frozen()
    assert paths.get_resource_path("assets/White_Albatroz.png").exists()
    assert paths.get_resource_path("fitness.py").exists()
    assert paths.get_resource_path("README.md").exists()


def test_frozen_mode_uses_meipass(monkeypatch, tmp_path: Path):
    bundle_dir = tmp_path / "meipass_bundle"
    (bundle_dir / "assets").mkdir(parents=True)
    fake_logo = bundle_dir / "assets" / "White_Albatroz.png"
    fake_logo.write_bytes(b"png")

    exe_dir = tmp_path / "dist_app"
    exe_dir.mkdir()
    fake_exe = exe_dir / "AeroGA_Hub.exe"
    fake_exe.write_bytes(b"exe")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert paths.is_frozen()
    assert paths.get_resource_root() == bundle_dir
    assert paths.get_resource_path("assets/White_Albatroz.png") == fake_logo
    assert paths.get_app_base_dir() == exe_dir

    out_dir = paths.get_output_dir("Results_AeroGA")
    assert out_dir == exe_dir / "Results_AeroGA"
    assert out_dir.exists()
