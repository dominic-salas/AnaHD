"""A label that shortens its text to the room it has. A plain label asks for the room its
text needs, so one long path or error would make the whole window wider."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QFontMetrics, QResizeEvent
from PySide6.QtWidgets import QLabel


class ElidedLabel(QLabel):
    """One line of text, cut with an ellipsis (its tooltip then has all of it). ``text()``
    is always the full text."""

    MIN_WIDTH = 40

    def __init__(
        self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight
    ) -> None:
        super().__init__()
        self._full = ""
        self._mode = mode
        self.setText(text)

    def text(self) -> str:
        return self._full

    def setText(self, text: str) -> None:
        self._full = text
        self._fit()
        self.updateGeometry()

    def shown(self) -> str:
        """What is on screen: the full text, or the shortened one."""
        return super().text()

    def _fit(self) -> None:
        line = " ".join(self._full.split("\n"))
        metrics = QFontMetrics(self.font())
        fits = metrics.horizontalAdvance(line) <= self.width()
        super().setText(line if fits else metrics.elidedText(line, self._mode, self.width()))
        self.setToolTip("" if fits else self._full)

    def sizeHint(self) -> QSize:
        metrics = QFontMetrics(self.font())
        line = " ".join(self._full.split("\n"))
        return QSize(metrics.horizontalAdvance(line) + 2, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        hint = self.sizeHint()
        return QSize(min(hint.width(), self.MIN_WIDTH), hint.height())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit()
            self.updateGeometry()
