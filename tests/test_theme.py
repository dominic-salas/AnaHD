"""The look: bundled fonts load, colours keep their jobs, the keyboard outline."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QRect, QSettings, Qt
from PySide6.QtGui import QColor, QFocusEvent, QImage, QPainter, QPalette, QStandardItemModel
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPushButton,
    QStyleOptionViewItem,
    QWidget,
)
from shiboken6 import delete

from anahd.app import focusring, theme
from anahd.app.cliplist import PATH, PROBLEM, STATUS, ClipCard
from anahd.app.cutedit import CutEditor
from anahd.app.look import CheckBox
from anahd.app.timeline import Timeline
from anahd.app.window import MainWindow


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    app.setQuitOnLastWindowClosed(False)
    return app


def contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        parts = [getattr(QColor(colour), f"{c}F")() for c in ("red", "green", "blue")]
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parts)
        return float(0.2126 * r + 0.7152 * g + 0.0722 * b)

    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


def colours(image: QImage) -> set[str]:
    return {
        image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())
    }


def test_the_bundled_fonts_are_the_ones_used(qapp: QApplication) -> None:
    fonts = theme.load_fonts()
    assert fonts == theme.Fonts("Sofia Sans", "Sofia Sans Condensed", "Martian Mono")


@pytest.mark.parametrize("p", theme.THEMES.values(), ids=lambda p: p.name)
def test_text_and_meaning_colours_are_readable(p: theme.Palette) -> None:
    for ink in (p.heading, p.text, p.muted, p.warning, p.error):
        for ground in (p.bg, p.surface, p.surface_2):
            assert contrast(ink, ground) >= 4.5, (ink, ground)
    assert contrast(p.on_accent, p.accent) >= 4.5
    assert len({p.accent, p.warning, p.error}) == 3


@pytest.mark.parametrize("p", theme.THEMES.values(), ids=lambda p: p.name)
def test_controls_are_neutral_not_red(qapp: QApplication, p: theme.Palette) -> None:
    theme.apply(qapp, p, theme.load_fonts())
    assert qapp.palette().color(QPalette.ColorRole.Highlight) == QColor(p.heading)
    rules = theme.stylesheet(p, theme.load_fonts()).split("}")
    assert [r.split("{")[0].strip() for r in rules if p.accent in r] == ["QProgressBar::chunk"]


@pytest.mark.parametrize("p", theme.THEMES.values(), ids=lambda p: p.name)
def test_a_card_colours_warnings_and_failures_apart(qapp: QApplication, p: theme.Palette) -> None:
    card = ClipCard(qapp)
    card.set_theme(p, theme.load_fonts())
    seen = {}
    for problem in ("", "warning", "error"):
        model = QStandardItemModel(1, 1)
        index = model.index(0, 0)
        for role, value in ((PATH, "a.mp4"), (STATUS, "IIIIII"), (PROBLEM, problem)):
            model.setData(index, value, role)
        image = QImage(800, 168, QImage.Format.Format_RGB32)
        image.fill(QColor(p.bg))  # a new image holds whatever was in memory
        image.setDevicePixelRatio(2)
        painter = QPainter(image)
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, 400, 84)  # type: ignore[attr-defined, unused-ignore]
        card.paint(painter, option, index)
        painter.end()
        seen[problem] = colours(image)
    assert p.warning in seen["warning"] and p.error not in seen["warning"]
    assert p.error in seen["error"] and p.warning not in seen["error"]
    assert not {p.warning, p.error, p.accent} & seen[""]


def test_cuts_keep_their_own_colour(qapp: QApplication) -> None:
    timeline = Timeline()
    timeline.resize(400, 54)
    timeline.load(10.0, [(2.0, 5.0)], True)
    hues = {QColor(c).hue() for c in colours(timeline.grab().toImage())}
    assert any(abs(h - QColor(theme.DARK.cut).hue()) <= 4 for h in hues)
    assert not any(abs(h - QColor(theme.DARK.accent).hue()) <= 4 for h in hues if h >= 0)


def test_a_bad_cut_time_is_said_in_words_and_clears(qapp: QApplication) -> None:
    editor = CutEditor(lambda: 0.0)
    editor.show_cut(0, 1, (1.0, 2.0), 60.0)
    editor.start.setText("abc")
    editor._typed()
    assert editor.start.property("invalid") is True
    assert editor.title.text() == "Check the time" and editor.title.property("role") == "error"
    editor.start.setText("0:01.000")  # back to what it was
    editor._typed()
    assert editor.start.property("invalid") is False
    assert editor.title.text() == "Cut 1 of 1" and editor.title.property("role") == "caption"


def test_the_outline_shows_for_the_keyboard_only(qapp: QApplication) -> None:
    focusring.install(qapp, theme.DARK.heading)
    watcher = qapp.findChild(focusring._Watcher)
    assert watcher is not None
    holder = QWidget()
    row = QHBoxLayout(holder)
    first, second = QPushButton("One"), QPushButton("Two")
    row.addWidget(first)
    row.addWidget(second)
    holder.show()
    holder.activateWindow()
    QTest.qWaitForWindowActive(holder)
    QTest.mouseClick(first, Qt.MouseButton.LeftButton)
    assert first.hasFocus() and watcher.ring.widget() is None
    QTest.keyClick(first, Qt.Key.Key_Tab)
    assert second.hasFocus() and watcher.ring.widget() is second and watcher.ring.isVisible()
    QTest.mouseClick(first, Qt.MouseButton.LeftButton)
    assert watcher.ring.widget() is None and not watcher.ring.isVisible()
    first.setEnabled(False)  # Qt hands the focus on, as if Tab had been pressed
    assert second.hasFocus() and watcher.ring.widget() is None
    holder.close()


def test_the_outline_survives_the_window_it_was_in(qapp: QApplication) -> None:
    focusring.install(qapp, theme.DARK.heading)
    watcher = qapp.findChild(focusring._Watcher)
    assert watcher is not None
    for _ in range(2):  # the second window needs an outline after the first is gone
        holder = QWidget()
        button = QPushButton("One", holder)
        holder.show()
        QTest.keyClick(button, Qt.Key.Key_Shift)  # the keyboard is in use
        button.setFocus(Qt.FocusReason.TabFocusReason)
        qapp.sendEvent(button, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
        assert watcher.ring.widget() is button
        delete(holder)
        assert watcher.ring.widget() is None


@pytest.mark.parametrize("p", theme.THEMES.values(), ids=lambda p: p.name)
@pytest.mark.parametrize("on", [False, True])
def test_the_box_of_a_checkbox_can_be_seen(qapp: QApplication, p: theme.Palette, on: bool) -> None:
    theme.apply(qapp, p, theme.load_fonts())
    box = CheckBox("")
    box.setChecked(on)
    assert p.field in colours(box.grab().toImage())
    assert contrast(p.field, p.bg) >= 3


def test_the_window_fits_a_full_hd_screen_at_125_percent(
    qapp: QApplication, tmp_path: Path
) -> None:
    win = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    win._apply_theme("light")
    win._apply_theme("dark")
    win._editor.show_cut(0, 2, (12.4, 15.2), 60.0)
    assert win.minimumSizeHint().width() <= 1920 / 1.25
    win._quit_now()
