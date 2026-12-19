"""Create a simple application icon for the desktop shortcut and executable."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ICON_PATH = ROOT / "assets" / "app.ico"


def build_icon(path: Path = ICON_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (256, 256), (91, 75, 138, 255))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((28, 28, 228, 228), radius=36, fill=(248, 250, 252, 255))
    draw.polygon([(128, 58), (198, 188), (58, 188)], fill=(91, 75, 138, 255))
    draw.rectangle((118, 108, 138, 150), fill=(248, 250, 252, 255))
    draw.ellipse((116, 160, 140, 184), fill=(248, 250, 252, 255))
    image.save(path, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
    return path


if __name__ == "__main__":
    print(build_icon())
