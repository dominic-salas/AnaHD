"""Save AnaHD's logo, which the app draws itself (src/anahd/app/look.py), as files.

    uv run python scripts/logo.py

writes docs/logo: anahd.png (512 pixels), anahd.ico (every size Windows uses) and anahd.svg.
Run it after changing the drawing; tests/test_logo.py fails until the files match. The
installer build takes its icon and the setup's pictures from here too.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QPoint
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication

from anahd.app.look import SIZES, TILE_CORNER, DotTitle, icon_bars, icon_pixmap
from anahd.app.theme import DARK

FOLDER = Path(__file__).resolve().parent.parent / "docs" / "logo"
PNG_SIZE = 512
# Inno Setup's picture sizes, by screen scaling in per cent.
WIZARD_SMALL = {100: (55, 55), 150: (83, 83), 200: (110, 110)}
WIZARD_LARGE = {100: (164, 314), 150: (246, 459), 200: (328, 604)}


def png_bytes(size: int) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    icon_pixmap(size).save(buffer, "PNG")
    return bytes(buffer.data().data())


def write_ico(path: Path) -> None:
    """A multi-size .ico with PNG images (Windows Vista and later)."""
    images = [(size, png_bytes(size)) for size in SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = len(header) + 16 * len(images)
    entries, blobs = b"", b""
    for size, png in images:
        side = 0 if size >= 256 else size  # 0 means 256 in the ICO format
        entries += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(png), offset)
        blobs += png
        offset += len(png)
    path.write_bytes(header + entries + blobs)


def svg(size: int = PNG_SIZE) -> str:
    bars = "".join(
        f'  <rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{colour}"/>\n'
        for x, y, width, height, colour in icon_bars(size)
    )
    corner = f"{TILE_CORNER * size:g}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">\n'
        "  <title>AnaHD</title>\n"
        f'  <rect width="{size}" height="{size}" rx="{corner}" fill="{DARK.bg}"/>\n'
        f"{bars}</svg>\n"
    )


def write_wizard(folder: Path) -> None:
    """The setup's pictures as 24-bit BMP: the logo for the corner of each page, and the
    logo with the name for the tall one on the last page."""
    for scale, (width, height) in WIZARD_SMALL.items():
        image = QImage(width, height, QImage.Format.Format_RGB888)
        image.fill(QColor("white"))
        painter = QPainter(image)
        painter.drawPixmap(0, 0, icon_pixmap(width))
        painter.end()
        _save(image, folder / f"wizard-small-{scale}.bmp")
    for scale, (width, height) in WIZARD_LARGE.items():
        image = QImage(width, height, QImage.Format.Format_RGB888)
        image.fill(QColor(DARK.bg))
        logo = icon_pixmap(round(0.6 * width))
        name = DotTitle("anahd", cell=max(1, round(0.7 * width / 29)), accent="hd")
        painter = QPainter(image)
        painter.drawPixmap((width - logo.width()) // 2, round(0.26 * height), logo)
        at = QPoint((width - name.width()) // 2, round(0.26 * height) + logo.height())
        name.render(painter, at, QRegion(), DotTitle.RenderFlag.DrawChildren)
        painter.end()
        _save(image, folder / f"wizard-large-{scale}.bmp")


def _save(image: QImage, path: Path) -> None:
    if not image.save(str(path), "BMP"):
        raise SystemExit(f"could not write {path}")


def main() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "anahd.png").write_bytes(png_bytes(PNG_SIZE))
    write_ico(FOLDER / "anahd.ico")
    (FOLDER / "anahd.svg").write_text(svg(), encoding="utf-8", newline="\n")
    print(f"Wrote the logo to {FOLDER}")
    return 0


# Drawing needs a Qt application, for the build script and the tests as well.
_app = QApplication.instance() or QApplication([])

if __name__ == "__main__":
    raise SystemExit(main())
