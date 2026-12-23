"""A 2px outline around the control the keyboard is on, as dvsalas.com draws it.

It shows only when the focus came from the keyboard (Tab, Shift+Tab, a shortcut), so a
mouse click leaves no outline behind.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QRectF, Qt
from PySide6.QtGui import QColor, QFocusEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QFocusFrame, QWidget
from shiboken6 import isValid

KEYBOARD = (
    Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason,
    Qt.FocusReason.ShortcutFocusReason,
)
WIDTH = 2.0


class FocusRing(QFocusFrame):
    def __init__(self) -> None:
        super().__init__()
        self.colour = ""

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(self.colour), WIDTH))
        inset = WIDTH / 2
        painter.drawRoundedRect(
            QRectF(self.rect()).adjusted(inset, inset, -inset, -inset), WIDTH, WIDTH
        )
        painter.end()


class _Watcher(QObject):
    """Moves the ring to whatever the keyboard focuses, for every window of the app."""

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self.colour = ""
        self._ring = FocusRing()
        app.installEventFilter(self)

    @property
    def ring(self) -> FocusRing:
        """The outline. Qt puts it inside the window it is shown in, so it is deleted
        with a closed dialog; then a new one takes over."""
        if not isValid(self._ring):
            self._ring = FocusRing()
        self._ring.colour = self.colour
        return self._ring

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if isinstance(event, QFocusEvent) and isinstance(watched, QWidget):
            if event.type() == QEvent.Type.FocusIn and event.reason() in KEYBOARD:
                self.ring.setWidget(watched)
            elif self.ring.widget() is watched or event.type() == QEvent.Type.FocusIn:
                self.ring.setWidget(None)  # type: ignore[arg-type]
        return False


def install(app: QApplication, colour: str) -> None:
    """Draw the outline in ``colour`` from now on (again after a theme change)."""
    watcher = app.findChild(_Watcher) or _Watcher(app)
    watcher.colour = colour
    watcher.ring.update()
