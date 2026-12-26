"""A choice in the footer: what it is about over what is chosen now, all of it one button
that opens a menu with the present choice ticked."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy, QVBoxLayout

from anahd.app.elide import ElidedLabel


class Choice(QPushButton):
    PADDING = 10

    def __init__(self, caption: str, open_menu: Callable[[], object]) -> None:
        super().__init__()
        self._caption = caption
        self.setProperty("flat", True)
        self.setProperty("role", "choice")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(48)
        title = QLabel(caption)
        title.setProperty("role", "caption")
        self._value = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self._value.setProperty("role", "value")
        arrow = QLabel("▾")
        arrow.setProperty("role", "caption")
        line = QHBoxLayout()
        line.setSpacing(6)
        line.addWidget(self._value, 1)
        line.addWidget(arrow)
        column = QVBoxLayout(self)
        column.setContentsMargins(self.PADDING, 4, self.PADDING, 4)
        column.setSpacing(0)
        column.addWidget(title)
        column.addLayout(line)
        for label in (title, self._value, arrow):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.clicked.connect(open_menu)

    def value(self) -> str:
        return self._value.text()

    def set_value(self, text: str) -> None:
        self._value.setText(text)
        self.setToolTip(text)
        self.setAccessibleName(f"{self._caption}: {text}")
        self.updateGeometry()

    def choose(self, options: Sequence[tuple[str, Callable[[], object]]], current: int) -> None:
        """Open the menu: (text, what picking it does) for each option."""
        menu = QMenu(self)
        for i, (text, act) in enumerate(options):
            action = menu.addAction(text)
            action.setCheckable(i == current)
            action.setChecked(i == current)
            action.triggered.connect(lambda _on=False, act=act: act())
        menu.exec(self.mapToGlobal(self.rect().bottomLeft()))

    def sizeHint(self) -> QSize:
        layout = self.layout()
        return super().sizeHint() if layout is None else layout.sizeHint()

    def minimumSizeHint(self) -> QSize:
        layout = self.layout()
        return super().minimumSizeHint() if layout is None else layout.minimumSize()
