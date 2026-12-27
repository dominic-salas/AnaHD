"""Before/after preview: the same frame as a plain upscale and as AnaHD's output, split
by a line that can be dragged across the picture, with a slider to pick the moment."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QStyle, QVBoxLayout, QWidget

from anahd.app import theme


class Wipe(QWidget):
    """Before on the left of the line, after on the right; drag to move the line."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(320, 160)
        self.setMouseTracking(True)
        self._before: QPixmap | None = None
        self._after: QPixmap | None = None
        self.split = 0.5
        self._message = "Pick a clip to compare"
        self.palette_ = theme.DARK
        self.fonts = theme.Fonts()
        self.backdrop = True  # a panel behind the picture; without it only the picture shows

    def show_pair(self, before: QPixmap | None, after: QPixmap | None, message: str = "") -> None:
        self._before, self._after, self._message = before, after, message
        self.update()

    def _picture(self) -> QRect:
        """Where the frames are drawn: as large as fits, in their own shape."""
        ref = self._before or self._after
        if ref is None or ref.isNull():
            return self.rect()
        size = ref.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(
            (self.width() - size.width()) // 2,
            (self.height() - size.height()) // 2,
            size.width(),
            size.height(),
        )

    def _move(self, x: float) -> None:
        box = self._picture()
        self.split = min(max((x - box.left()) / max(box.width(), 1), 0.0), 1.0)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._move(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._move(event.position().x())
        box = self._picture()
        near = abs(event.position().x() - (box.left() + self.split * box.width())) < 12
        self.setCursor(Qt.CursorShape.SplitHCursor if near else Qt.CursorShape.ArrowCursor)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = self.palette_
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(p.surface if self.backdrop else p.bg))
        box = self._picture()
        painter.setFont(theme.text_font(self.fonts.sans, 10))
        if self._before is None and self._after is None:
            painter.setPen(QColor(p.muted))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
            painter.end()
            return
        cut = box.left() + round(self.split * box.width())
        if self._before is not None:
            painter.save()
            painter.setClipRect(QRect(box.left(), box.top(), cut - box.left(), box.height()))
            painter.drawPixmap(box, self._before)
            painter.restore()
        right = QRect(cut, box.top(), box.right() - cut + 1, box.height())
        if self._after is not None:
            painter.save()
            painter.setClipRect(right)
            painter.drawPixmap(box, self._after)
            painter.restore()
        else:
            painter.fillRect(right, QColor(p.surface_2))
            painter.setPen(QColor(p.muted))
            painter.drawText(
                right, Qt.AlignmentFlag.AlignCenter, self._message or "Not cleaned yet"
            )
        # A filled strip: a line's square ends would stick out of the picture.
        painter.fillRect(QRect(cut - 1, box.top(), 2, box.height()), QColor("#ffffff"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(cut, box.center().y()), 6, 6)

        painter.setFont(theme.text_font(self.fonts.sans, 9.5, 600))

        def tag(text: str, left: bool, fill: QColor, ink: QColor) -> None:
            width = painter.fontMetrics().horizontalAdvance(text) + 16
            x = box.left() + 12 if left else box.right() - width - 12
            r = QRectF(x, box.top() + 12, width, 24)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(r, theme.MEDIA, theme.MEDIA)
            painter.setPen(ink)
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

        tag("Before · plain upscale", True, QColor(0, 0, 0, 166), QColor("#ffffff"))
        if self._after is not None:
            tag("After · AnaHD", False, QColor(p.accent), QColor(p.on_accent))
        painter.end()


class JumpSlider(QSlider):
    """A slider that jumps to where it is clicked (Qt's own steps a page at a time), and
    can be dragged from there."""

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            groove = (
                self.width() if self.orientation() == Qt.Orientation.Horizontal else self.height()
            )
            pos = (
                event.position().x()
                if self.orientation() == Qt.Orientation.Horizontal
                else event.position().y()
            )
            handle = self.style().pixelMetric(QStyle.PixelMetric.PM_SliderLength, None, self)
            value = QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), round(pos - handle / 2), max(groove - handle, 1)
            )
            self.setValue(value)
        super().mousePressEvent(event)


class Preview(QWidget):
    """The wipe, a time slider under it and a caption."""

    moment = Signal(float)  # share of the clip, 0..1, when the slider is let go

    def __init__(self) -> None:
        super().__init__()
        self.wipe = Wipe()
        self.slider = JumpSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(300)
        self.slider.sliderReleased.connect(self._released)
        self.slider.valueChanged.connect(self._changed)
        self.time = QLabel()
        self.time.setProperty("role", "data")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 1)
        row.addWidget(self.time)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self.wipe, 1)
        column.addLayout(row)
        self.duration = 0.0

    @property
    def share(self) -> float:
        return self.slider.value() / 1000

    def set_duration(self, seconds: float) -> None:
        self.duration = seconds
        self._changed(self.slider.value())

    def _changed(self, value: int) -> None:
        t = value / 1000 * self.duration
        self.time.setText(f"{int(t // 60)}:{int(t % 60):02d}")
        if not self.slider.isSliderDown():
            self.moment.emit(value / 1000)

    def _released(self) -> None:
        self.moment.emit(self.share)
