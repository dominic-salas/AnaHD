"""Things drawn in code, so no image or font file has to ship: the app icon, the
dot-matrix title and the status dot (after FPV Editor's), in dvsalas.com's colours.
Red is the HD half: what AnaHD makes of a recording."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QStyle,
    QStyleOptionButton,
    QWidget,
)

from anahd.app.theme import DARK

# 20, 40: the small and taskbar icons at 125% scaling.
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
TILE_CORNER = 0.14  # of the side


def icon_bars(size: int) -> list[tuple[int, int, int, int, str]]:
    """The icon's bars as (x, y, width, height, colour) on whole pixels, so they stay sharp
    at the sizes the taskbar, Task Manager and the title bar use. Fewer lines when small."""
    lines = 4 if size < 20 else 5 if size < 48 else 7
    step = max(2, round(0.62 * size / (lines - 0.5)))
    height = (step + 1) // 2
    top = (size - (lines - 1) * step - height) // 2
    middle, gap = round(0.5 * size), max(1, round(0.02 * size))
    right = round(0.86 * size)
    bars = []
    for i in range(lines):
        y = top + i * step
        left = round((0.14 + (0.06, 0.0, 0.13, -0.03, 0.07, 0.11, -0.01)[i]) * size)
        bars.append((left, y, middle - left, height, DARK.muted if i % 2 else DARK.heading))
        bars.append((middle + gap, y, right - middle - gap, height, DARK.accent))
    return bars


def icon_pixmap(size: int) -> QPixmap:
    """The logo, a tile: broken grey analog scan lines on the left turn into a clean picture,
    in red, on the right. ``scripts/logo.py`` saves it to docs/logo."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(DARK.bg))
    painter.drawRoundedRect(QRectF(0, 0, size, size), TILE_CORNER * size, TILE_CORNER * size)
    for x, y, width, height, colour in icon_bars(size):
        painter.fillRect(x, y, width, height, QColor(colour))
    painter.end()
    return pixmap


def app_icon() -> QIcon:
    icon = QIcon()
    for size in SIZES:
        icon.addPixmap(icon_pixmap(size))
    return icon


# A 5-dot-wide dot-matrix face for the title (FPV Editor's). Rows 0-1 hold ascenders,
# rows 2-6 the x-height and rows 7-8 descenders. Letters not listed are left blank.
ROWS = 9
GLYPHS: dict[str, tuple[str, ...]] = {
    "a": (".....", ".....", ".###.", "....#", ".####", "#...#", ".####", ".....", "....."),
    "d": ("....#", "....#", ".####", "#...#", "#...#", "#...#", ".####", ".....", "....."),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".###.", ".....", "....."),
    "h": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "#...#", ".....", "....."),
    "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#", ".....", "....."),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###.", ".....", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", ".....", "..#..", ".....", "....."),
}


class DotTitle(QWidget):
    """Large lowercase text drawn as a grid of dots; ``accent`` letters in the accent."""

    def __init__(self, text: str, cell: int = 7, accent: str = "") -> None:
        super().__init__()
        self._text = text.lower()
        self._accent_letters = accent
        self._cell = cell
        self._colour = QColor(DARK.heading)
        self._accent = QColor(DARK.accent)
        self.setFixedSize((6 * len(self._text) - 1) * cell, ROWS * cell)

    def set_colours(self, colour: str, accent: str) -> None:
        self._colour, self._accent = QColor(colour), QColor(accent)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        radius = self._cell * (0.36 if self._cell > 4 else 0.46)  # small: bolder, to read
        for index, letter in enumerate(self._text):
            rows = GLYPHS.get(letter)
            if rows is None:
                continue
            painter.setBrush(self._accent if letter in self._accent_letters else self._colour)
            for y, row in enumerate(rows):
                for x, bit in enumerate(row):
                    if bit == "#":
                        centre = QPointF((index * 6 + x + 0.5) * self._cell, (y + 0.5) * self._cell)
                        painter.drawEllipse(centre, radius, radius)
        painter.end()


class LogoTile(QWidget):
    """The logo, drawn for the screen's own pixels so it stays sharp at any scaling."""

    def __init__(self, side: int) -> None:
        super().__init__()
        self.setFixedSize(side, side)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), icon_pixmap(round(self.width() * self.devicePixelRatioF())))
        painter.end()


class Brand(QWidget):
    """The logo and the dot-matrix name, for the top bar."""

    CELL = 3

    def __init__(self) -> None:
        super().__init__()
        self.name = DotTitle("anahd", cell=self.CELL, accent="hd")
        row = QHBoxLayout(self)
        # The name has no descenders: down by half their height, so it looks centred.
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(LogoTile(28))
        name = QHBoxLayout()
        name.setContentsMargins(0, 2 * self.CELL, 0, 0)
        name.addWidget(self.name)
        row.addLayout(name)
        self.setAccessibleName("AnaHD")


class CheckBox(QCheckBox):
    """A checkbox whose box is outlined like the text fields: the style's own outline can
    hardly be seen on the app's background. (A style sheet rule would need an image file
    for the tick.)"""

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        box = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = QPainter(self)
        painter.setPen(QPen(self.palette().mid().color(), 1))
        painter.drawRect(box.adjusted(0, 0, -1, -1))
        painter.end()


class Arrow(QWidget):
    """The small triangle of a button that opens a menu. Drawn, because the font's own is a
    few lopsided pixels at 100% scaling."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(9, 9)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        role = QPalette.ColorRole.PlaceholderText if self.isEnabled() else QPalette.ColorRole.Mid
        painter.setBrush(QApplication.palette().color(role))
        painter.drawPolygon([QPointF(0.5, 2.5), QPointF(8.5, 2.5), QPointF(4.5, 7)])
        painter.end()


class StatusDot(QWidget):
    """A small dot: still and grey when idle, pulsing in the accent colour while busy."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(10, 10)
        self._idle = QColor(DARK.muted)
        self._accent = QColor(DARK.accent)
        self._busy = False
        self._phase = 0
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)

    def set_colours(self, idle: str, accent: str) -> None:
        self._idle, self._accent = QColor(idle), QColor(accent)
        self.update()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 1) % 30
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        colour = QColor(self._accent if self._busy else self._idle)
        if self._busy:
            colour.setAlphaF(0.35 + 0.65 * abs(15 - self._phase) / 15)
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(5, 5), 3.5, 3.5)
        painter.end()


class Spinner(QWidget):
    """A small turning arc, shown while a preview frame renders."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(16, 16)  # as high as the text beside it, so nothing below moves
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._angle = 0
        self._colour = QColor(DARK.accent)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.hide()

    def set_colour(self, colour: str) -> None:
        self._colour = QColor(colour)
        self.update()

    def spin(self, on: bool) -> None:
        if on:
            self._timer.start()
            self.show()
            self.raise_()
        else:
            self._timer.stop()
            self.hide()

    def _tick(self) -> None:
        self._angle = (self._angle + 24) % 360
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(0, 0, 0, 140))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(0, 0, 16, 16))
        pen = QPen(self._colour, 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(QRectF(3.5, 3.5, 9, 9), -self._angle * 16, 270 * 16)
        painter.end()
