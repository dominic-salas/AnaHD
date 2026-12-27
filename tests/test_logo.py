"""The logo: sharp at small sizes, saved as files, and in the program's Windows details."""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QWidget

from anahd.app import taskbar
from anahd.app.look import SIZES, Brand, icon_bars, icon_pixmap
from anahd.app.theme import DARK

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def _script(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("size", SIZES)
def test_the_icon_is_sharp_at_every_size(qapp: QApplication, size: int) -> None:
    """Inside the tile every pixel is one of the logo's colours: no smeared bar edges."""
    image = icon_pixmap(size).toImage()
    inset = max(1, round(0.05 * size))
    middle = range(inset, size - inset)
    seen = {image.pixelColor(x, y).name() for x in middle for y in range(size // 5, 4 * size // 5)}
    assert seen == {c.lower() for c in (DARK.bg, DARK.muted, DARK.heading, DARK.accent)}
    assert image.pixelColor(0, 0).alpha() < 128  # rounded corner


@pytest.mark.parametrize("size", SIZES)
def test_the_bars_stay_in_the_tile_and_centred(size: int) -> None:
    bars = icon_bars(size)
    assert min(x for x, *_ in bars) >= 1 and max(x + w for x, _, w, _, _ in bars) < size
    top, bottom = bars[0][1], size - (bars[-1][1] + bars[-1][3])
    assert abs(top - bottom) <= 1


def test_the_saved_files_match_the_drawing(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    logo = _script("logo", monkeypatch)
    saved = QImage(str(logo.FOLDER / "anahd.png"))
    drawn = icon_pixmap(logo.PNG_SIZE).toImage()
    assert saved.size() == drawn.size()
    for at in range(0, logo.PNG_SIZE, 3):
        for x, y in ((at, 256), (256, at), (at, at), (400, at), (150, at)):
            a, b = saved.pixelColor(x, y), drawn.pixelColor(x, y)
            assert abs(a.red() - b.red()) <= 2 and abs(a.alpha() - b.alpha()) <= 2, (x, y)
    assert (logo.FOLDER / "anahd.svg").read_text(encoding="utf-8") == logo.svg()
    data = (logo.FOLDER / "anahd.ico").read_bytes()
    assert struct.unpack("<HHH", data[:6]) == (0, 1, len(SIZES))
    assert tuple(data[6 + 16 * i] or 256 for i in range(len(SIZES))) == SIZES


def test_the_setup_pictures(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logo = _script("logo", monkeypatch)
    logo.write_wizard(tmp_path)
    script = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    pictures = sorted(tmp_path.glob("*.bmp"))
    assert len(pictures) == 6
    for picture in pictures:
        assert picture.name in script
        assert struct.unpack("<H", picture.read_bytes()[28:30]) == (24,)  # bits per pixel
        image = QImage(str(picture))
        reds = sum(
            image.pixelColor(x, y) == QColor(DARK.accent)
            for x in range(0, image.width(), 2)
            for y in range(0, image.height(), 2)
        )
        assert reds > 20


def test_the_version_details_name_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _script("build_windows", monkeypatch)
    text = build.write_version(
        tmp_path / "v.txt", "anahd-cli", "AnaHD command line", "0.2.2"
    ).read_text(encoding="utf-8")
    compile(text, "v.txt", "eval")
    assert "filevers=(0, 2, 2, 0)" in text
    assert "StringStruct('FileDescription', 'AnaHD command line')" in text
    assert "StringStruct('OriginalFilename', 'anahd-cli.exe')" in text


def test_the_top_bar_brand_has_a_name_for_screen_readers(qapp: QApplication) -> None:
    assert Brand().accessibleName() == "AnaHD"


def test_taskbar_progress(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    window = QWidget()
    progress = taskbar.Progress(window)
    real = sys.platform == "win32" and qapp.platformName() == "windows"
    assert progress.show(0.5) is real
    progress.clear()
    monkeypatch.setenv("ANAHD_EMBEDDED", "1")  # the button is the host's
    assert taskbar.Progress(window).show(0.5) is False


def test_the_installed_app_keeps_the_identity_windows_gives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert taskbar.set_identity() is False
