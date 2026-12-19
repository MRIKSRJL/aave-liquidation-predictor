# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Windows desktop executable."""

import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICON = os.path.join(ROOT, "assets", "app.ico")

datas = [(ICON, "assets")]
binaries = []
hiddenimports = [
    "sklearn.utils._cython_blas",
    "sklearn.neighbors._partition_nodes",
    "xgboost.sklearn",
    "matplotlib.backends.backend_tkagg",
]
def _keep_runtime_module(name: str) -> bool:
    blocked = (".tests", ".testing", ".conftest")
    return not any(token in name for token in blocked)


for package in ("xgboost", "sklearn", "scipy", "matplotlib"):
    collected = collect_all(package, filter_submodules=_keep_runtime_module)
    datas += collected[0]
    binaries += collected[1]
    hiddenimports += collected[2]
hiddenimports += collect_submodules("sklearn", filter=_keep_runtime_module)

a = Analysis(
    [os.path.join(ROOT, "desktop_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["streamlit", "pytest", "ruff"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="AaveLiquidationPredictor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
)
