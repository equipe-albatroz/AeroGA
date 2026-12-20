# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for AeroGA Optimization Hub (Equipe Albatroz)."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

block_cipher = None

ROOT = Path(SPECPATH).resolve()
SRC = ROOT / "src"
ONEFILE = os.environ.get("AEROGA_ONEFILE", "0") == "1"

datas = [
    (str(ROOT / "assets" / "White_Albatroz.png"), "assets"),
    (str(ROOT / "fitness.py"), "."),
    (str(ROOT / "README.md"), "."),
]
ico_path = ROOT / "assets" / "albatroz.ico"
if ico_path.exists():
    datas.append((str(ico_path), "assets"))

hiddenimports = (
    collect_submodules("AeroGA")
    + collect_submodules("pyqtgraph.exporters")
    + [
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
        "PyQt6.QtSvg",
        "pyqtgraph",
        "numpy",
        "pandas",
        "scipy.stats",
        "scipy.special",
        "scipy.interpolate",
        "openpyxl",
        "colorlog",
        "joblib",
    ]
)

a = Analysis(
    [str(ROOT / "run_gui.py")],
    pathex=[str(ROOT), str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "PyQt5",
        "PySide6",
        "PySide2",
        "matplotlib",
        "plotly",
        "jinja2",
        "loguru",
        "IPython",
        "jupyter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="AeroGA_Hub",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=str(ico_path) if ico_path.exists() else None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="AeroGA_Hub",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=str(ico_path) if ico_path.exists() else None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=True,
        upx_exclude=[],
        name="AeroGA_Hub",
    )
