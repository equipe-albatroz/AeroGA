"""PyInstaller-safe path resolution utilities for AeroGA."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller-frozen executable."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_resource_root() -> Path:
    """Return the root directory where bundled read-only resources live.

    In a PyInstaller bundle this is ``sys._MEIPASS``; in normal Python execution
    this resolves to the repository root (containing ``assets/White_Albatroz.png``
    and ``fitness.py``).
    """
    if is_frozen():
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]

    # This file lives at <repo>/src/AeroGA/Utilities/paths.py -> go up 4 levels
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "assets" / "White_Albatroz.png").exists() or (candidate / "pyproject.toml").exists():
        return candidate

    # Fallback when installed non-editably in site-packages
    pkg_root = Path(__file__).resolve().parents[1]
    if (pkg_root / "assets" / "White_Albatroz.png").exists():
        return pkg_root

    return Path.cwd()


def get_resource_path(relative_path: str | os.PathLike[str]) -> Path:
    """Resolve a bundled resource path in both development and PyInstaller modes."""
    rel = Path(relative_path)
    if rel.is_absolute():
        return rel

    primary = get_resource_root() / rel
    if primary.exists():
        return primary

    # Secondary fallback: next to executable (for --onedir external assets) or CWD
    if is_frozen():
        exe_sibling = Path(sys.executable).resolve().parent / rel
        if exe_sibling.exists():
            return exe_sibling

    cwd_candidate = Path.cwd() / rel
    if cwd_candidate.exists():
        return cwd_candidate

    return primary


def get_app_base_dir() -> Path:
    """Return the writable base directory for application outputs (Logs, Results, Profiles).

    In PyInstaller mode, prefers the directory containing the executable; if that
    directory is not writable (e.g. ``Program Files``), falls back to
    ``%LOCALAPPDATA%/AeroGA`` (or ``~/.aeroga`` on non-Windows).
    In development mode, uses the repository root (or current working directory).
    """
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        if _is_dir_writable(exe_dir):
            return exe_dir
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            fallback = Path(local_app_data) / "AeroGA"
        else:
            fallback = Path.home() / ".aeroga"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    return get_resource_root()


def get_output_dir(subdir: str = "Results_AeroGA", base_dir: Path | str | None = None) -> Path:
    """Return (and ensure creation of) a writable output subdirectory."""
    root = Path(base_dir) if base_dir is not None else get_app_base_dir()
    target = root / subdir if subdir else root
    try:
        target.mkdir(parents=True, exist_ok=True)
        return target
    except OSError:
        local_app_data = os.environ.get("LOCALAPPDATA")
        fallback_root = Path(local_app_data) / "AeroGA" if local_app_data else Path.home() / ".aeroga"
        fallback = fallback_root / subdir if subdir else fallback_root
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _is_dir_writable(path: Path) -> bool:
    """Safely check whether a directory is writable without leaving stray files."""
    if not path.exists() or not path.is_dir():
        return False
    probe = path / f".aeroga_write_test_{os.getpid()}"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False
