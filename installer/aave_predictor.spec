# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Windows desktop executable."""

from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [("assets/app.ico", "assets")]
binaries = []
hiddenimports = [
    "sklearn.utils._cython_blas",
    "sklearn.neighbors._partition_nodes",
    "xgboost.sklearn",
    "matplotlib.backends.backend_tkagg",
]
for package in ("xgboost", "sklearn", "matplotlib"):
    collected = collect_all(package)
    datas += collected[0]
    binaries += collected[1]
    hiddenimports += collected[2]
hiddenimports += collect_submodules("sklearn")

a = Analysis(
    ["desktop_app.py"],
    pathex=["."],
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
    icon="assets/app.ico",
)
