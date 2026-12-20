"""Top-level entry point for running AeroGA Hub via Python or PyInstaller executable."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path


def _bootstrap_src_path() -> None:
    """Ensure ``src/`` is on ``sys.path`` when invoked directly from the repo root."""
    if getattr(sys, "frozen", False):
        return
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _bootstrap_src_path()

    from AeroGA.GUI.app import main

    raise SystemExit(main())
