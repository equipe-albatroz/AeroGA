"""Shared pytest configuration for AeroGA test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Run Qt tests cleanly in headless/CI environments as well as desktop
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
