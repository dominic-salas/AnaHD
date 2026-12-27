"""A strip under the header for something the user should know: no usable graphics card, or
a drop with nothing in it that AnaHD can clean. One at a time; it can be hidden."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy

from anahd.app import theme

MARGIN = 32  # the pages' own left margin, so the strip's text lines up with them


class Notice(QFrame):
    changed = Signal()  # shown or hidden

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "header")
        self.lasting = False
        self.setVisible(False)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.action = QPushButton()
        self.action.setProperty("link", True)
        self._act: Callable[[], object] = lambda: None
        self.action.clicked.connect(lambda: self._act())
        self.close_button = QPushButton("Hide")
        self.close_button.clicked.connect(self._hide)
        row = QHBoxLayout(self)
        row.setContentsMargins(MARGIN, 4, 16, 4)
        row.addWidget(self.text, 1)
        for item in (self.action, self.close_button):
            item.setProperty("flat", True)
            row.addWidget(item)

    def say(
        self,
        text: str,
        action: str = "",
        act: Callable[[], object] | None = None,
        *,
        role: str,
        lasting: bool = False,
    ) -> None:
        """Show ``text`` (``role``: "problem" or "caption"), with a button for ``act``. A
        ``lasting`` one stays until the user hides it; adding clips takes others away."""
        self.lasting = lasting
        self.text.setText(text)
        theme.restyle(self.text, "role", role)
        self.action.setText(action)
        self.action.setVisible(bool(action))
        self._act = act or (lambda: None)
        self.setVisible(True)
        self.changed.emit()

    def settle(self) -> None:
        """Clips were added: what was said about the last try is over."""
        if not self.lasting:
            self._hide()

    def _hide(self) -> None:
        self.setVisible(False)
        self.changed.emit()
