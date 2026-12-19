"""Helpers for launching the desktop app and installing a Windows shortcut."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Aave Liquidation Predictor"
EXE_NAME = "AaveLiquidationPredictor.exe"
SHORTCUT_NAME = "Aave Liquidation Predictor.lnk"
ICON_RELATIVE_PATH = Path("assets") / "app.ico"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    """Return the install directory for sources or a frozen executable."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_path(*parts: str) -> Path:
    """Resolve a bundled resource from source or a PyInstaller extract dir."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS)
        candidate = base.joinpath(*parts)
        if candidate.exists():
            return candidate
    return app_root().joinpath(*parts)


def icon_path() -> Path:
    return resource_path("assets", "app.ico")


def default_artifacts_dir() -> Path:
    return app_root() / "artifacts"


def find_desktop_dir() -> Path:
    home = Path.home()
    for candidate in (
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "Bureau",
        Path(os.path.expandvars(r"%USERPROFILE%\Desktop")),
    ):
        if candidate.exists():
            return candidate
    return home / "Desktop"


def shortcut_target() -> tuple[Path, str]:
    """Return the executable/script and arguments used by the Desktop shortcut."""
    root = app_root()
    frozen_exe = root / EXE_NAME
    if frozen_exe.exists():
        return frozen_exe, ""
    desktop_entry = root / "desktop_app.py"
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    interpreter = pythonw if pythonw.exists() else Path(sys.executable)
    return interpreter, f'"{desktop_entry}"'


def shortcut_working_directory() -> Path:
    return app_root()


def smoke_requested(argv: list[str] | None = None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    return "--smoke" in args
