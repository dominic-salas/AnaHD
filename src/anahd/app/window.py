"""The main window, in two steps.

1 CLIPS: the recordings on the left; on the right a player to check the selected one and
its timeline, where CUT markers leave stretches out (a cut at the start or end trims it).
CLEAN cleans them one after another in a worker process, each with its own progress.
2 RESULTS (once clips are cleaned): each output against its recording, before/after,
with Open output and Show in folder.

Closing the window while clips are being cleaned hides it to the notification area (the
tray): the work goes on, and clicking the AnaHD icon there brings the window back.
Closing it with nothing being cleaned quits completely. AnaHD never quits by itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
import webbrowser
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import cast

from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QLocale,
    QObject,
    QRect,
    QSettings,
    Qt,
    QTime,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QSplitter,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from anahd import __version__, bundle
from anahd.app import problems, taskbar, theme, windowchrome
from anahd.app.cliplist import (
    DETAILS,
    PATH,
    PROBLEM,
    SHARE,
    STATUS,
    THUMB,
    THUMB_SIZE,
    ClipList,
    fit_cards,
    pixmap_from_png,
)
from anahd.app.cutedit import CutEditor
from anahd.app.dropframe import DropFrame
from anahd.app.elide import ElidedLabel
from anahd.app.eta import Eta, spent
from anahd.app.footer import Choice
from anahd.app.framepreview import FramePreviewer, Request, Shown
from anahd.app.frames import FrameReader, Pair, Probed, Still
from anahd.app.gpucheck import GpuCheck
from anahd.app.look import Brand, DotTitle, Spinner, StatusDot, app_icon
from anahd.app.notice import MARGIN, Notice
from anahd.app.player import PlayThread, Screen
from anahd.app.preview import Preview, Wipe
from anahd.app.remaster_panel import RemasterPanel
from anahd.app.speed import calibrate, costs, estimate
from anahd.app.theme import restyle
from anahd.app.timeline import Timeline, kept_seconds
from anahd.app.trtnotice import TensorRTNotice
from anahd.app.worker import Runner
from anahd.cli import default_output, is_output, latest_take, next_take, part_outputs, take_output
from anahd.cuts import Cut, Span, keep_spans, output_to_source
from anahd.media import Crop
from anahd.origin import HDZERO_NOTE, Origin
from anahd.remaster import RemasterParams

VIDEO = {".mp4", ".ts", ".mov", ".avi", ".mkv", ".m2ts", ".mts"}
VIDEO_NAMES = ".mp4 .ts .mov .avi .mkv .m2ts .mts"  # in the order people meet them
SD_CARD_DEPTH = 2  # DCIM\\100MEDIA: how far below a dropped folder recordings are looked for
SMOOTHNESS_ON = "smoothness_on_by_default"  # settings key: the old saved 0 was looked at
SAMPLE = Path(__file__).parent / "sample"  # one frame of a real flight, before and after
INTRO_WIDTH = 488  # px: the same short lines in a window of any width
SAMPLE_PART = QRect(8, 12, 944, 708)  # of 960x720: without the recording's own dark edge

DROP_PAGE, CLIPS_PAGE, RESULTS_PAGE = 0, 1, 2
WAITING, QUEUED, CLEANING, DONE, FAILED = "waiting", "queued", "cleaning", "done", "failed"
PAUSED_HEADING = "Preview · drag the line to compare"
LIVE_HEADING = "Cleaning · live: drag the line to compare"
BUSY_HEADING = "Preview · before / after paused while cleaning"
START_S = 9.0  # a queued clip's start-up (measuring, loading the models)


SHRINKS = QSizePolicy.Policy.Maximum  # as wide as asked for, or less when room is short

CLEANED = "cleaned"  # settings group: how each output was made (cuts, picture area)
SPEED_RATIOS = "speed_ratio"  # settings group: this machine's measured speed ratios


@dataclass
class Clip:
    path: Path
    item: QListWidgetItem
    state: str = WAITING
    duration: float = 0.0
    output: Path | None = None  # set once it is known (when cleaning starts or it exists)
    fps: float = 60.0
    size: tuple[int, int] = (0, 0)
    cuts: list[Cut] = field(default_factory=list)  # stretches to leave out
    cleaned_cuts: list[Cut] = field(default_factory=list)  # the cuts its output was made with
    outputs: list[Path] = field(default_factory=list)  # every file it was cleaned into
    skip: bool = False  # looks digital: left out of CLEAN unless included
    origin: Origin | None = None
    hint: str = ""  # a quiet suggestion about the cleaning mode for this recording
    as_analog: bool = False  # an HDZero-looking clip the user chose to clean as analog
    params: RemasterParams | None = None  # the settings it was cleaned with
    learned: bool = True  # cleaned with the learned engine (else the classic one)
    unreadable: bool = False  # not a video FFmpeg can open: nothing to clean
    take: int = 1  # which cleaning of the recording: 2 writes "AnaHD_<name> (2).mp4", ...

    @property
    def editable(self) -> bool:
        """Cuts can change until the clip is being cleaned (then they are what it gets)."""
        return self.state in (WAITING, FAILED)

    @property
    def output_seconds(self) -> float:
        return kept_seconds(self.cleaned_cuts, self.duration)

    def spans(self, cuts: list[Cut] | None = None) -> list[Span]:
        frames = round(self.duration * self.fps)
        return keep_spans(self.cleaned_cuts if cuts is None else cuts, frames, self.fps)

    def out_to_src(self, seconds: float, part: int | None = None) -> float:
        """The moment of the recording that a moment of an output shows (``part``: the
        file of that kept part, when each part is its own file)."""
        spans = self.spans()
        if not spans:
            return 0.0
        if part is not None:
            return spans[part].start / self.fps + seconds
        return output_to_source(seconds, spans, self.fps)

    def output_length(self, part: int | None) -> float:
        if part is None:
            return self.output_seconds
        spans = self.spans()
        return spans[part].frames / self.fps if part < len(spans) else 0.0


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "heading")
    return label


def eyebrow(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "eyebrow")
    return label


def data(text: str = "") -> QLabel:
    """A label for figures: times, counts, paths."""
    label = QLabel(text)
    label.setProperty("role", "data")
    return label


def note(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "caption")
    return label


def button(text: str, slot: Callable[[], object], *, primary: bool = False) -> QPushButton:
    widget = QPushButton(text)
    if primary:
        widget.setProperty("primary", True)
    widget.clicked.connect(slot)
    return widget


class Page(QWidget):
    """A plain page on the window's background."""


def videos_in(paths: Sequence[Path]) -> list[Path]:
    """Recordings among ``paths``; folders stand for the recordings inside them.
    AnaHD's own outputs are left out."""
    found: list[Path] = []
    for path in paths:
        found += _in_folder(path) if path.is_dir() else _recordings([path])
    return found


def _recordings(files: Iterable[Path]) -> list[Path]:
    return [f for f in files if f.suffix.lower() in VIDEO and not is_output(f) and f.is_file()]


def _in_folder(folder: Path, depth: int = SD_CARD_DEPTH) -> list[Path]:
    """The recordings directly in ``folder``; without any, those in the folders below it (an
    SD card keeps them in DCIM\\100MEDIA). A folder Windows won't open counts as empty."""
    try:
        inside = sorted(folder.iterdir())
        found = _recordings(inside)
        below = [p for p in inside if p.is_dir() and not p.name.startswith((".", "$"))]
    except OSError:
        return []
    if found or depth == 0:
        return found
    return [f for sub in below for f in _in_folder(sub, depth - 1)]


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def file_size(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    return QLocale().formattedDataSize(size, 1, QLocale.DataSizeFormat.DataSizeTraditionalFormat)


def output_details(clip: Clip, out: Path, part: int | None) -> str:
    """A cleaned file's own length and size on disk (not its recording's)."""
    size = file_size(out)
    if not size:
        return "File moved or deleted"
    return f"{clock(clip.output_length(part))}   {size}" if clip.duration > 0 else size


def split_page(left: QWidget, right: QWidget, stretch: tuple[int, int]) -> Page:
    split = QSplitter(Qt.Orientation.Horizontal)
    split.addWidget(left)
    split.addWidget(right)
    split.setStretchFactor(0, stretch[0])
    split.setStretchFactor(1, stretch[1])
    split.setSizes([stretch[0] * 1000, stretch[1] * 1000])  # start in this proportion
    page = Page()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(32, 24, 32, 16)
    layout.addWidget(split)
    return page


def column(*parts: QWidget | QHBoxLayout, stretch: QWidget | None = None) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    for part in parts:
        if isinstance(part, QHBoxLayout):
            layout.addLayout(part)
        else:
            layout.addWidget(part, 1 if part is stretch else 0)
    return holder


def row(*parts: QWidget | int) -> QHBoxLayout:
    """Widgets side by side; an int is a stretch."""
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for part in parts:
        if isinstance(part, int):
            layout.addStretch(part)
        else:
            layout.addWidget(part)
    return layout


def embedded() -> bool:
    """Whether another app (okFPV) shows this window inside its own."""
    return os.environ.get("ANAHD_EMBEDDED") == "1"


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings) -> None:
        super().__init__()
        self.setWindowTitle(f"AnaHD {__version__}")
        self.setWindowIcon(app_icon())
        room = self.screen().availableGeometry()  # a laptop's can be smaller than this
        self.resize(min(1500, room.width()), min(820, room.height()))
        self.setAcceptDrops(True)
        self._settings = settings
        self._fonts = theme.load_fonts()
        self._clips: dict[Path, Clip] = {}
        self._current: Clip | None = None
        self._began = 0.0
        self._batch: list[Clip] = []
        self._quitting = False
        self._told_tray = False
        self._page = CLIPS_PAGE
        self._playing = False
        self._etas: dict[Path, Eta] = {}
        self._left: tuple[float, float, float] | None = None  # time left, fps, when
        self._previewer = FramePreviewer(self)
        self._previewer.ready.connect(self._preview_ready)
        self._previewer.failed.connect(self._preview_failed)
        self._previewer.no_gpu.connect(self._no_gpu)
        self._last_shown: Shown | None = None
        self._loaded: Path | None = None  # the clip whose picture the player shows
        self._last_problem = ""  # for a report

        self._runner = Runner(self)
        self._runner.progress.connect(self._progress)
        self._runner.stage.connect(self._stage_reported)
        self._runner.frame.connect(self._live_picture)
        self._runner.finished.connect(self._finished)
        self._runner.failed.connect(self._failed)
        self._reader = FrameReader(self)
        self._reader.probed.connect(self._probed)
        self._reader.failed.connect(self._unreadable)
        self._reader.pair.connect(self._pair)
        self._reader.still.connect(self._still)
        self._reader.checked.connect(self._checked)
        self._reader.hinted.connect(self._hinted)
        self._reader.start()
        self._player = PlayThread(self)
        self._player.frame.connect(self._played)
        self._player.ended.connect(self._play_ended)

        self._taskbar = taskbar.Progress(self)
        self._build()
        self._build_tray()
        self._apply_theme(str(settings.value("theme", "dark")))
        geometry = settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)  # type: ignore[arg-type, unused-ignore]
        self._refresh()
        self._update_speed()
        self._gpu_check = GpuCheck()
        self._gpu_check.unusable.connect(self._no_gpu)
        self._gpu_check.start()

    # ----- layout -----

    def _build(self) -> None:
        logo = self._logo = Brand()
        self._step_clips = QPushButton("1  Clips")
        self._step_results = QPushButton("2  Results")
        self._step_clips.clicked.connect(lambda: self._go(CLIPS_PAGE))
        self._step_results.clicked.connect(lambda: self._go(RESULTS_PAGE))
        for step in (self._step_clips, self._step_results):
            step.setProperty("role", "step")
        self._dot = StatusDot()
        self._header_status = ElidedLabel()
        self._header_status.setProperty("role", "data")
        self._help_button = QPushButton("Help")
        self._help_button.setProperty("flat", True)
        self._help_button.clicked.connect(self._show_help)
        self._theme_button = QPushButton()
        self._theme_button.setProperty("flat", True)
        self._theme_button.clicked.connect(self._toggle_theme)
        quit_button = button("Quit", self._quit)
        quit_button.setProperty("flat", True)
        quit_button.setToolTip("Close AnaHD completely")
        header = QFrame()
        header.setProperty("role", "header")
        header.setFixedHeight(56)
        # The steps sit in the middle of the window whatever the status beside them says:
        # both sides get the same share of the rest.
        top = QHBoxLayout(header)
        top.setContentsMargins(MARGIN, 0, 16, 0)
        top.setSpacing(0)
        top.addLayout(row(logo, 1), 1)
        top.addLayout(row(self._step_clips, eyebrow("——"), self._step_results))
        status = row(self._dot, self._header_status)
        status.insertStretch(0, 1)
        status.insertSpacing(0, 16)
        status.addSpacing(8)
        for flat in (self._help_button, self._theme_button, quit_button):
            status.addWidget(flat)
        status.setSpacing(4)
        top.addLayout(status, 1)
        if embedded():  # the host window has the name, the theme and the window buttons
            for item in (logo, self._theme_button, quit_button):
                item.hide()
        elif windowchrome.attach(self, header) is not None:
            # As much on the left as the window's buttons take on the right (if it fits).
            top.insertItem(1, QSpacerItem(3 * windowchrome.BUTTON_WIDTH, 0, SHRINKS))

        # Empty: one big drop target that says what to do.
        self._drop_zone = Page()
        self._title = DotTitle("anahd", cell=12, accent="hd")
        intro = QLabel(
            "Drop analog FPV DVR recordings (or a whole folder) anywhere on this window. "
            "AnaHD repairs breakup, cleans the noise and upscales each one to HD 60 fps "
            "on your graphics card. Your recordings are never changed."
        )
        intro.setProperty("role", "hero")
        intro.setWordWrap(True)
        intro.setMaximumWidth(INTRO_WIDTH)
        zone = QVBoxLayout()
        zone.setSpacing(0)
        zone.addStretch(2)
        zone.addWidget(eyebrow("Runs on this PC. Nothing is uploaded."))
        zone.addSpacing(16)
        zone.addWidget(self._title)
        zone.addSpacing(24)
        zone.addWidget(intro)
        zone.addSpacing(24)
        zone.addLayout(
            row(
                button("Add clips", self._choose_clips, primary=True),
                button("Add folder", self._choose_folder),
                1,
            )
        )
        zone.addSpacing(16)
        zone.addWidget(note(f"Reads {VIDEO_NAMES}"))
        zone.addStretch(2)
        # Beside it, what AnaHD does: one frame of a real flight, to drag the line across.
        self._sample = Wipe()
        self._sample.setMinimumSize(320, 160)
        self._sample.backdrop = False
        self._sample.split = 0.52  # clear of the posts and the OSD's figures
        before, after = (QPixmap(str(SAMPLE / f"{name}.jpg")) for name in ("before", "after"))
        self._sample.show_pair(before.copy(SAMPLE_PART), after.copy(SAMPLE_PART))
        start = QHBoxLayout(self._drop_zone)
        start.setContentsMargins(64, 32, 64, 32)
        start.setSpacing(64)
        start.addLayout(zone, 4)
        start.addWidget(self._sample, 5)

        # 1 CLIPS: the list, and a player with the cut timeline.
        self._list = ClipList()
        self._list.itemSelectionChanged.connect(self._selection_changed)
        self._remove = button("Remove", self._remove_selected)
        left = column(
            eyebrow("Step 1 · Clips"),
            heading("Your recordings"),
            self._list,
            row(
                button("Add clips", self._choose_clips),
                button("Add folder", self._choose_folder),
                self._remove,
                1,
            ),
            stretch=self._list,
        )
        self._screen = Screen()
        self._timeline = Timeline()
        self._timeline.seeked.connect(self._seek)
        self._timeline.cuts_changed.connect(self._cuts_changed)
        self._play = button("Play", self._toggle_play)
        self._time = data()
        self._cut = button("✂  Cut", self._add_cut)
        self._cut.setToolTip(
            "Leave a stretch out: drops a cut at the playhead; drag its edges to size it. "
            "A cut at the start or end trims the clip."
        )
        self._keeps = note()
        self._include = button("Include anyway", self._include_clip)
        self._include.setToolTip("Clean this clip although it looks digital")
        self._again = button("Clean again", self._clean_again)
        self._as_analog = button("Clean as analog", self._clean_as_analog)
        self._as_analog.setToolTip(
            "Clean this HDZero recording with the analog repair and cleaning instead"
        )
        self._editor = CutEditor(lambda: self._timeline.playhead)
        self._editor.changed.connect(self._timeline.set_cut)
        self._editor.deleted.connect(self._delete_cut)
        self._timeline.selection_changed.connect(self._cut_selected)
        # Paused: the playhead's frame remastered with the panel's settings, before/after.
        # Playing: the recording as it plays.
        self._frame_wipe = Wipe()
        self._stage = QStackedWidget()
        self._stage.addWidget(self._screen)
        self._stage.addWidget(self._frame_wipe)
        self._spinner = Spinner()
        self._preview_state = note()
        self._previewer.busy.connect(self._spinner.spin)
        self._previewer.busy.connect(self._preview_busy)
        self._preview_heading = eyebrow(PAUSED_HEADING)
        heading_row = row(self._preview_heading, 1, self._preview_state, self._spinner)
        # While a clip is cleaning: its latest before/after, where it is, and a Stop at hand.
        self._live_caption = data()
        self._live_stop = button("Stop", self._stop_all)
        self._live_row = QWidget()
        live_layout = QHBoxLayout(self._live_row)
        live_layout.setContentsMargins(0, 0, 0, 0)
        live_layout.addWidget(self._live_caption, 1)
        live_layout.addWidget(self._live_stop)
        self._live_row.setVisible(False)
        self._hint = note()
        self._hint.setWordWrap(True)
        self._hint.setVisible(False)
        self._live: dict[Path, tuple[bytes, bytes, int, int]] = {}  # latest picture per clip
        right = QWidget()
        rcol = QVBoxLayout(right)
        rcol.setContentsMargins(0, 0, 0, 0)
        rcol.setSpacing(8)
        rcol.addLayout(heading_row)
        rcol.addWidget(self._stage, 1)
        rcol.addWidget(self._live_row)
        rcol.addWidget(self._hint)
        rcol.addWidget(self._timeline)
        rcol.addWidget(self._editor)
        rcol.addLayout(
            row(
                self._play,
                self._time,
                1,
                self._keeps,
                self._include,
                self._as_analog,
                self._again,
                self._cut,
            )
        )
        self._panel = RemasterPanel()
        self._panel.set_params(self._saved_params())
        self._panel.changed.connect(self._params_changed)
        self._panel.reset_button.clicked.connect(self._forget_speed)
        # Reset and the estimate stay in sight however far the settings are scrolled.
        self._panel.reset_button.setProperty("flat", True)
        self._panel.reset_button.setProperty("tight", True)
        settings_col = column(
            row(eyebrow("Remaster settings"), 1, self._panel.reset_button),
            self._panel,
            self._panel.speed,
            stretch=self._panel,
        )
        middle = split_page(right, settings_col, (8, 3))
        middle_layout = middle.layout()
        if middle_layout is not None:
            middle_layout.setContentsMargins(0, 0, 0, 0)
        self._list_page = split_page(left, middle, (2, 7))

        # 2 RESULTS: each cleaned clip against its recording.
        self._results = QListWidget()
        self._results.setItemDelegate(self._list.card)
        self._results.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        fit_cards(self._results)
        self._results.itemSelectionChanged.connect(self._result_changed)
        self._preview = Preview()
        self._preview.moment.connect(lambda _share: self._request_preview())
        self._open = button("Open output", self._open_output)
        self._show = button("Show in folder", self._show_output)
        self._result_again = button("Clean again", self._clean_result_again)
        for again in (self._again, self._result_again):
            again.setToolTip(
                "Clean this recording once more with other settings or cuts. "
                "It gets a new file; the one you have is kept."
            )
        self._preview_caption = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self._preview_caption.setProperty("role", "data")
        rleft = column(
            eyebrow("Step 2 · Results"),
            heading("Cleaned clips"),
            self._results,
            stretch=self._results,
        )
        rright = column(
            eyebrow("Before / after · drag the line to compare"),
            self._preview,
            row(self._preview_caption, self._result_again, self._show, self._open),
            stretch=self._preview,
        )
        self._results_page = split_page(rleft, rright, (5, 7))

        self._pages = QStackedWidget()
        self._pages.addWidget(self._drop_zone)
        self._pages.addWidget(self._list_page)
        self._pages.addWidget(self._results_page)

        # Footer: where outputs go, overall progress, CLEAN / STOP.
        self._out_button = Choice("Save to", self._choose_out_dir)
        self._engine_button = Choice("Cleaning", self._choose_engine)
        self._export_button = Choice("Export", self._choose_export)
        self._overall = QProgressBar()
        self._overall.setRange(0, 1000)
        self._overall.setTextVisible(False)
        self._overall.setMinimumWidth(80)
        self._overall.setMaximumWidth(220)
        self._start = button("Clean all  →", self._start_all, primary=True)
        self._stop = button("Stop", self._stop_all)
        footer = QFrame()
        footer.setProperty("role", "footer")
        footer.setFixedHeight(68)
        bottom = QHBoxLayout(footer)
        bottom.setContentsMargins(MARGIN - Choice.PADDING, 0, MARGIN, 0)
        bottom.setSpacing(8)
        for choice in (self._out_button, self._engine_button, self._export_button):
            bottom.addWidget(choice)
        bottom.addStretch(1)
        bottom.addWidget(self._overall)
        bottom.addSpacing(12)
        bottom.addWidget(self._stop)
        bottom.addWidget(self._start)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        self._notice = Notice()
        self._notice.changed.connect(self._offer_tensorrt)
        self._tensorrt = TensorRTNotice(self._settings)
        layout.addWidget(self._notice)
        layout.addWidget(self._tensorrt)
        layout.addWidget(self._pages, 1)
        layout.addWidget(footer)
        self.setCentralWidget(central)
        self._drop_frame = DropFrame(central)

    def _build_tray(self) -> None:
        self._tray = QSystemTrayIcon(app_icon(), self)
        self._tray.setToolTip("AnaHD")
        menu = QMenu(self)
        open_action = QAction("Open AnaHD", self)
        open_action.triggered.connect(self.bring_back)
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit)
        menu.addAction(open_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._tray_clicked)
        self._tray.messageClicked.connect(self.bring_back)
        if not embedded():
            self._tray.show()

    def _apply_theme(self, name: str) -> None:
        palette = theme.THEMES.get(name, theme.DARK)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            theme.apply(app, palette, self._fonts)
        self._list.card.set_theme(palette, self._fonts)
        self._preview.wipe.palette_ = palette
        self._preview.wipe.fonts = self._fonts
        self._screen.palette_ = palette
        self._frame_wipe.palette_ = palette
        self._frame_wipe.fonts = self._fonts
        self._timeline.palette_ = palette
        self._sample.palette_ = palette
        self._sample.fonts = self._fonts
        self._title.set_colours(palette.heading, palette.accent)
        self._logo.name.set_colours(palette.heading, palette.accent)
        self._dot.set_colours(palette.muted, palette.accent)
        self._spinner.set_colour(palette.accent)
        self._theme_button.setText("Light" if palette.name == "dark" else "Dark")
        self._settings.setValue("theme", palette.name)
        self.update()

    def _toggle_theme(self) -> None:
        self._apply_theme("light" if self._settings.value("theme") == "dark" else "dark")

    # ----- clips -----

    def add_paths(self, paths: Sequence[Path]) -> None:
        found = videos_in([Path(p) for p in paths])
        if found:
            self._notice.settle()
        elif paths:
            self._nothing_in([Path(p) for p in paths])
        for path in found:
            key = path.resolve()
            if key in self._clips:
                continue
            item = QListWidgetItem()
            item.setData(PATH, str(key))
            item.setToolTip(str(key))
            self._list.addItem(item)
            clip = Clip(key, item)
            clip.take = latest_take(key, self._out_dir())
            self._clips[key] = clip
            clip.cuts, crop = self._recall(clip)
            if crop is not None:
                self._reader.set_crop(key, crop)
            self._mark_existing(clip)
            self._reader.probe(key)
        if self._list.count() and not self._list.selectedItems():
            self._list.setCurrentRow(0)
        self._refresh()

    def _offer_tensorrt(self) -> None:
        """One strip at a time, and only once there are clips: a problem comes first."""
        self._tensorrt.offer(bool(self._clips) and self._notice.isHidden())

    def _nothing_in(self, paths: Sequence[Path]) -> None:
        """Say why adding ``paths`` changed nothing."""
        what = paths[0].name or str(paths[0]) if len(paths) == 1 else "what you added"
        if any(is_output(p) for p in paths):
            text = f"{what} was made by AnaHD already. Add the original recording instead."
        else:
            text = f"No recordings found in {what}. AnaHD reads {VIDEO_NAMES} files."
        self._notice.say(text, role="problem")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._drop_frame.cover()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drop_frame.hide()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drop_frame.hide()
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.add_paths([Path(url.toLocalFile()) for url in event.mimeData().urls()])

    # ----- help -----

    def _show_help(self) -> None:
        menu = QMenu(self)
        for text, act in (
            ("How to use AnaHD", lambda: webbrowser.open(problems.GUIDE_URL)),
            ("Look for a newer version", lambda: webbrowser.open(problems.updates_url())),
            ("Report a problem", self._report),
            ("Copy details for a report", self._copy_details),
            ("Suggest an idea", lambda: webbrowser.open(problems.IDEA_URL)),
        ):
            menu.addAction(text, act)
        menu.addSeparator()
        menu.addAction(f"AnaHD {__version__}").setEnabled(False)
        corner = self._help_button.rect().bottomLeft()
        menu.exec(self._help_button.mapToGlobal(corner))

    def _details(self) -> str:
        cleaning = "Learned" if self._learned() else "Classic"
        return problems.details(cleaning, self._last_problem)

    def _report(self) -> None:
        """Opens the browser on a filled-in issue; the user reads it and submits it, or not."""
        webbrowser.open(problems.report_url(self._details()))

    def _copy_details(self) -> None:
        QApplication.clipboard().setText(self._details())
        self._notice.say(
            "Copied: the version, Windows, graphics card and the last error.", role="caption"
        )

    def _no_gpu(self, why: str) -> None:
        self._last_problem = why
        self._notice.say(
            problems.sentence(why),
            "Get NVIDIA's driver" if "driver" in why else "",  # no use for a card too old
            lambda: webbrowser.open(problems.DRIVER_URL),
            role="problem",
            lasting=True,
        )

    def _out_dir(self) -> Path | None:
        value = self._settings.value("out_dir")
        return Path(str(value)) if value else None

    def _target(self, clip: Clip) -> Path:
        return take_output(default_output(clip.path, self._out_dir()), clip.take)

    def _learned(self) -> bool:
        return self._settings.value("engine", "learned") != "classic"

    def _choose_engine(self) -> None:
        if self._runner.busy:
            return
        self._engine_button.choose(
            [
                (
                    "Learned (v6): trained on one pilot's camera and DVR; the best look there",
                    lambda: self._set_engine("learned"),
                ),
                (
                    "Classic: hand-made steps, the same on any analog recording",
                    lambda: self._set_engine("classic"),
                ),
            ],
            current=0 if self._learned() else 1,
        )

    def _set_engine(self, engine: str) -> None:
        self._settings.setValue("engine", engine)
        self._refresh()
        self._update_speed()
        self._request_frame()

    def _parts(self) -> bool:
        return self._settings.value("export", "one") == "parts"

    def _targets(self, clip: Clip) -> list[Path]:
        """Every file cleaning ``clip`` now would write."""
        out = self._target(clip)
        if self._parts() and clip.cuts and clip.duration > 0:
            return part_outputs(out, len(clip.spans(clip.cuts)))
        return [out]

    def _mark_existing(self, clip: Clip) -> None:
        """A clip whose outputs are all there counts as done (they are never
        overwritten)."""
        if clip.state in (QUEUED, CLEANING):
            return
        targets = self._targets(clip)
        if all(t.is_file() for t in targets):
            clip.state, clip.output, clip.outputs = DONE, targets[0], targets
            clip.cleaned_cuts = list(clip.cuts) if len(targets) > 1 else self._recall(clip)[0]
            self._set_status(clip, "Done  (output exists)")
        elif clip.state == DONE:
            clip.state, clip.output, clip.outputs = WAITING, None, []
            self._set_status(clip, "")

    def _remember(self, clip: Clip, crop: Crop) -> None:
        """Keep how ``clip`` was cleaned, so its comparison lines up after a restart too."""
        record = {
            "files": [str(p) for p in clip.outputs],
            "cuts": clip.cleaned_cuts,
            "crop": [crop.x, crop.y, crop.width, crop.height],
        }
        self._settings.setValue(self._record_key(clip), json.dumps(record))

    def _record_key(self, clip: Clip) -> str:
        name = str(self._target(clip)).replace("/", "|").replace("\\", "|")
        return f"{CLEANED}/{name}"

    def _recall(self, clip: Clip) -> tuple[list[Cut], Crop | None]:
        """The cuts and picture area ``clip``'s present output was made with ([] and None
        when unknown, or when its files are gone)."""
        try:
            record = json.loads(str(self._settings.value(self._record_key(clip), "")))
            if not all(Path(f).is_file() for f in record["files"]):
                return [], None
            cuts = [(float(a), float(b)) for a, b in record["cuts"]]
            x, y, w, h = (int(v) for v in record["crop"])
        except (ValueError, TypeError, KeyError):
            return [], None  # nothing kept, or a broken value
        return cuts, Crop(x, y, w, h)

    def _set_status(
        self, clip: Clip, text: str, share: float | None = None, problem: str = ""
    ) -> None:
        clip.item.setData(STATUS, text)
        clip.item.setData(SHARE, share)
        clip.item.setData(PROBLEM, problem)

    def _probed(self, info: Probed, thumb: bytes) -> None:
        clip = self._clips.get(info.path)
        if clip is None:
            return
        clip.duration, clip.fps, clip.size = info.duration, info.fps, info.size
        clip.item.setData(DETAILS, info.details)
        pixmap = pixmap_from_png(thumb)
        if pixmap is not None:
            clip.item.setData(THUMB, pixmap)
        if clip.state == WAITING and clip.cuts:
            self._mark_existing(clip)  # the parts it has files for need its length
        if self._selected() is clip:
            self._load_clip(clip)
        picked = self._result()
        if picked is not None and picked[0] is clip:  # its length was unknown when listed
            self._result_changed()
        self._refresh()

    def _unreadable(self, path: Path, why: str) -> None:
        clip = self._clips.get(path)
        if clip is not None and clip.state == WAITING:
            clip.state, clip.unreadable = FAILED, True
            clip.item.setData(DETAILS, file_size(path) or "File moved or deleted")
            self._set_status(clip, "Can't be read", problem="error")
            clip.item.setToolTip(why)
            self._note_problem(why)
            if self._selected() is clip:
                self._load_clip(clip)
            self._refresh()

    def _note_problem(self, why: str) -> None:
        self._last_problem = problems.public(why, self._clips)
        problems.remember(problems.private(why))

    def _selected(self) -> Clip | None:
        items = self._list.selectedItems()
        return self._clips.get(Path(str(items[0].data(PATH)))) if items else None

    def _remove_selected(self) -> None:
        for item in self._list.selectedItems():
            clip = self._clips.get(Path(str(item.data(PATH))))
            if clip is None or clip.state in (QUEUED, CLEANING):
                continue  # stop first
            del self._clips[clip.path]
            self._list.takeItem(self._list.row(item))
        self._refresh()

    def _choose_clips(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add recordings", "", "Video (*.mp4 *.ts *.mov *.avi *.mkv *.m2ts *.mts)"
        )
        self.add_paths([Path(f) for f in files])

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of recordings")
        if folder:
            self.add_paths([Path(folder)])

    def _choose_out_dir(self) -> None:
        if self._runner.busy:
            return
        folder = self._out_dir()
        self._out_button.choose(
            [
                ("Next to each recording", lambda: self._set_out_dir(None)),
                (f"{folder}" if folder else "Choose a folder...", self._pick_out_dir),
                *([("Choose another folder...", self._pick_out_dir)] if folder else []),
            ],
            current=1 if folder else 0,
        )

    def _choose_export(self) -> None:
        if self._runner.busy:
            return
        self._export_button.choose(
            [
                ("One file per clip, cut parts removed", lambda: self._set_export("one")),
                (
                    "Each kept part as its own file (_part1, _part2, ...)",
                    lambda: self._set_export("parts"),
                ),
            ],
            current=1 if self._parts() else 0,
        )

    def _set_export(self, mode: str) -> None:
        self._settings.setValue("export", mode)
        for clip in self._clips.values():
            self._mark_existing(clip)
        self._refresh()

    def _pick_out_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save cleaned clips in")
        if folder:
            self._set_out_dir(Path(folder))

    def _set_out_dir(self, folder: Path | None) -> None:
        self._settings.setValue("out_dir", str(folder) if folder else "")
        for clip in self._clips.values():
            if clip.state == DONE:  # one waiting to be cleaned again keeps its number
                clip.take = latest_take(clip.path, folder)
            self._mark_existing(clip)
        self._refresh()

    # ----- clips page: preview player and cut markers -----

    def _selection_changed(self) -> None:
        self._stop_playing()
        clip = self._selected()
        if clip is not None:
            self._load_clip(clip)
        self._refresh()

    def _load_clip(self, clip: Clip) -> None:
        self._timeline.load(clip.duration, clip.cuts, clip.editable)
        if clip.unreadable:
            self._screen.message = "No picture: this file can't be read"
        else:
            self._screen.message = "Reading the clip..." if clip.duration <= 0 else ""
        if self._loaded != clip.path:  # never the last clip's picture under this one's name
            thumb = clip.item.data(THUMB)  # stands in for the moment the frame takes
            self._screen.show_image(thumb if isinstance(thumb, QPixmap) else None)
            self._loaded = clip.path
        self._preview_state.setText("")
        self._preview_state.setToolTip("")
        self._last_shown = None
        self._stage.setCurrentWidget(self._screen)
        self._show_still(self._timeline.playhead)
        self._show_live()
        self._update_cut_controls()

    # ----- the live view: the clip being cleaned, as it is cleaned -----

    def _stage_reported(self, path: Path, text: str) -> None:
        clip = self._clips.get(path)
        if clip is not None and clip.state == CLEANING and not clip.item.data(SHARE):
            self._set_status(clip, text if text.endswith(")") else f"{text}...", 0.0)
            self._refresh()

    def _live_picture(self, path: Path, before: bytes, after: bytes, n: int, total: int) -> None:
        clip = self._clips.get(path)
        if clip is None or clip.state != CLEANING:
            return  # a late picture of a clip that has ended
        self._live[path] = (before, after, n, total)
        self._show_live()

    def _show_live(self) -> None:
        """The selected clip's latest live picture, if it is the one being cleaned."""
        clip = self._selected()
        live = self._live.get(clip.path) if clip is not None else None
        on = clip is not None and clip.state == CLEANING and live is not None
        self._live_row.setVisible(on)
        if not on or clip is None or live is None or self._playing:
            self._update_heading()
            return
        before, after, n, total = live
        self._frame_wipe.show_pair(pixmap_from_png(before), pixmap_from_png(after), "")
        self._stage.setCurrentWidget(self._frame_wipe)
        of = f" of {total:,}" if total else ""
        at = clock(n / clip.fps) if clip.fps > 0 else ""
        self._live_caption.setText(
            f"Frame {n:,}{of}" + (f"  ·  {at} into the cleaned clip" if at else "")
        )
        self._update_heading()

    def _update_heading(self) -> None:
        clip = self._selected()
        if not self._live_row.isHidden():
            self._preview_heading.setText(LIVE_HEADING)
        elif self._runner.busy and clip is not None:
            self._preview_heading.setText(BUSY_HEADING)
        else:
            self._preview_heading.setText(PAUSED_HEADING)

    def _show_still(self, seconds: float) -> None:
        clip = self._selected()
        if clip is not None and clip.duration > 0:
            self._reader.frame_at(clip.path, seconds)  # quick, until the preview is ready
            self._request_frame()
        self._time.setText(f"{clock(seconds)} / {clock(clip.duration if clip else 0)}")

    # ----- the one-frame preview -----

    def _saved_params(self) -> RemasterParams:
        looked_at = self._settings.value(SMOOTHNESS_ON, False, type=bool)
        self._settings.setValue(SMOOTHNESS_ON, True)
        try:
            params = RemasterParams.from_json(str(self._settings.value("remaster", "{}")))
        except (ValueError, TypeError):
            return RemasterParams()  # a broken saved value: the defaults
        # Before 0.2.3 Smoothness was off by default, and any change saved every setting: a 0
        # from then was most likely never chosen. Once, it becomes the new default.
        if not looked_at and params.stabilisation == 0:
            params = params.with_(stabilisation=RemasterParams().stabilisation)
            self._settings.setValue("remaster", params.to_json())
        return params

    def _params_changed(self, params: RemasterParams) -> None:
        self._settings.setValue("remaster", params.to_json())
        self._update_speed()
        self._request_frame()

    def _speed_key(self, gpu: str, learned: bool) -> str:
        name = gpu.replace("/", " ").replace("\\", " ")
        return f"{SPEED_RATIOS}/{name} {__version__} {'learned' if learned else 'classic'}"

    def _speed_ratio(self, learned: bool) -> float | None:
        """This machine's speed over the estimate's, as measured on the last GPU used."""
        gpu = str(self._settings.value("gpu", "") or "")
        if not gpu:
            return None
        value = self._settings.value(self._speed_key(gpu, learned))
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    def _learn_speed(self, clip: Clip, gpu: str, frames: int, seconds: float) -> None:
        """After a completed run: the estimate learns this machine's speed (per GPU, app
        version and engine; a stopped, failed or short run teaches nothing, and neither does
        HDZero, which is cleaned another way)."""
        if not gpu or clip.params is None or self._hdzero(clip):
            return
        self._settings.setValue("gpu", gpu)
        key = self._speed_key(gpu, clip.learned)
        old = self._speed_ratio(clip.learned)
        ratio = calibrate(old, frames, seconds, clip.params, clip.learned)
        if ratio is not None and ratio != old:
            self._settings.setValue(key, ratio)
            self._update_speed()

    def _forget_speed(self) -> None:
        self._settings.remove(SPEED_RATIOS)
        self._update_speed()

    def _update_speed(self) -> None:
        params, learned = self._panel.params(), self._learned()
        self._panel.set_costs(costs(params, learned))
        ratio = self._speed_ratio(learned)
        fps, warning = estimate(params, learned, ratio or 1.0)
        where = (
            f"measured on this PC's {self._settings.value('gpu')}"
            if ratio is not None
            else "on an RTX 4070 Ti; yours is measured on the first clean"
        )
        text = f"Estimated speed: about {fps:.0f} fps ({where})"
        self._panel.speed.setText(text + (f"\n{warning}" if warning else ""))
        restyle(self._panel.speed, "role", "warning" if warning else "caption")

    def _preview_request(self) -> Request | None:
        clip = self._selected()
        if clip is None or clip.duration <= 0 or self._playing:
            return None
        return Request(
            clip.path,
            self._timeline.playhead,
            self._panel.params(),
            self._learned(),
            self._digital(clip),
        )

    def _request_frame(self) -> None:
        if self._runner.busy:
            return  # the GPU is cleaning; the plain frame shows meanwhile
        req = self._preview_request()
        if req is not None:
            self._previewer.request(req)

    def _preview_ready(self, shown: Shown) -> None:
        clip = self._selected()
        if clip is None or clip.path != shown.request.path or self._playing:
            return
        if self._runner.busy:
            return  # asked for before Clean: the live view or the plain frame stays
        self._last_shown = shown
        self._frame_wipe.show_pair(
            QPixmap.fromImage(shown.before), QPixmap.fromImage(shown.after), ""
        )
        self._stage.setCurrentWidget(self._frame_wipe)

    def _preview_busy(self, on: bool) -> None:
        restyle(self._preview_state, "role", "caption")
        self._preview_state.setText("Rendering preview..." if on else "")

    def _preview_failed(self, req: Request, why: str) -> None:
        clip = self._selected()
        if clip is not None and clip.path == req.path:
            restyle(self._preview_state, "role", "error")
            self._preview_state.setText("No preview")
            self._preview_state.setToolTip(problems.explain(why))
            self._note_problem(why)
            if not self._notice.lasting:  # the strip above already says it for every clip
                self._notice.say(f"No preview: {problems.explain(why)}", role="problem")

    def _still(self, still: Still) -> None:
        clip = self._selected()
        if clip is not None and clip.path == still.path and not self._playing:
            self._screen.show_image(pixmap_from_png(still.png) if still.png else None)
            if self._last_shown is None and self._live_row.isHidden():
                self._stage.setCurrentWidget(self._screen)  # no preview yet: the frame

    def _seek(self, seconds: float) -> None:
        if self._playing:
            self._start_playing(seconds)
        else:
            self._show_still(seconds)

    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_playing()
        else:
            self._start_playing(self._timeline.playhead)

    def _start_playing(self, seconds: float) -> None:
        clip = self._selected()
        if clip is None or clip.duration <= 0:
            return
        if seconds >= clip.duration - 0.05:
            seconds = 0.0  # from the end: start over
        self._playing = True
        self._play.setText("Pause")
        self._stage.setCurrentWidget(self._screen)
        self._player.play(clip.path, seconds, clip.duration, clip.size, clip.cuts)

    def _stop_playing(self) -> None:
        was = self._playing
        if self._playing:
            self._player.halt()
        self._playing = False
        self._play.setText("Play")
        if was:
            self._request_frame()  # paused: the preview of where it stopped

    def _played(self, image: QImage, seconds: float) -> None:
        if self._playing:
            self._screen.show_image(image)
            self._timeline.set_playhead(seconds)
            clip = self._selected()
            self._time.setText(f"{clock(seconds)} / {clock(clip.duration if clip else 0)}")

    def _play_ended(self) -> None:
        self._playing = False
        self._play.setText("Play")
        self._request_frame()

    def _add_cut(self) -> None:
        self._timeline.add_cut_at_playhead()

    def _delete_cut(self, index: int) -> None:
        self._timeline.select(index)
        self._timeline.remove_selected()

    def _cut_selected(self, index: int | None) -> None:
        clip = self._selected()
        cuts = self._timeline.cuts
        if index is None or clip is None or not clip.editable or index >= len(cuts):
            self._editor.show_cut(None, len(cuts), (0.0, 0.0), 60.0)
            if clip is None or not clip.editable or clip.duration <= 0:
                self._editor.hint.setText("")  # nothing to cut now
        else:
            self._editor.show_cut(index, len(cuts), cuts[index], clip.fps)

    def _include_clip(self) -> None:
        clip = self._selected()
        if clip is not None and clip.skip:
            clip.skip = False
            self._set_status(clip, "Included (looks digital)")
            self._refresh()

    def _clean_as_analog(self) -> None:
        clip = self._selected()
        if clip is not None and clip.editable and self._hdzero(clip):
            clip.as_analog = True
            self._set_status(clip, "Will be cleaned as analog")
            clip.item.setToolTip("")
            self._refresh()

    def _clean_again(self) -> None:
        """Put the selected cleaned clip back in line, to be written to a new file."""
        clip = self._selected()
        if clip is None or clip.state != DONE or self._runner.busy:
            return
        clip.take = next_take(clip.path, self._out_dir())
        clip.state, clip.output, clip.outputs = WAITING, None, []
        clip.item.setToolTip("")
        self._set_status(clip, "To be cleaned again")
        self._load_clip(clip)
        self._refresh()

    def _clean_result_again(self) -> None:
        picked = self._result()
        if picked is None or self._runner.busy:
            return
        self._go(CLIPS_PAGE)
        self._select(picked[0])
        self._clean_again()

    @staticmethod
    def _digital(clip: Clip) -> bool | None:
        """An HDZero verdict sends the clip down the digital path (the user may override it);
        None: the render decides from the recording itself."""
        if clip.origin is None or not clip.origin.hdzero:
            return None
        return not clip.as_analog

    @staticmethod
    def _hdzero(clip: Clip) -> bool:
        """Looks like HDZero and is not (yet) set to be cleaned as analog."""
        return clip.origin is not None and clip.origin.hdzero and not clip.as_analog

    def _checked(self, path: Path, origin: Origin) -> None:
        clip = self._clips.get(path)
        if clip is None:
            return
        clip.origin = origin
        if origin.hdzero and clip.state == WAITING:
            self._set_status(clip, HDZERO_NOTE)
            clip.item.setToolTip(
                "The frame rate, picture size or detail matches an HDZero digital recording. "
                "Its breakup sparkles are removed (the HDZero settings), then it is upscaled and "
                "given the look, without the analog repair and cleaning. Press Clean as analog "
                "to clean it like an analog recording instead."
            )
        elif origin.digital and clip.state == WAITING:
            clip.skip = True
            self._set_status(clip, f"Looks digital ({origin.reasons}): left out", problem="warning")
            clip.item.setToolTip(
                "No OSD was found in this recording: analog goggle recordings have "
                "the OSD burned in, digital ones don't. AnaHD is made for analog video, "
                "so it is left out of Clean. Select it and press Include anyway to clean "
                "it too."
            )
        self._refresh()

    def _hinted(self, path: Path, hint: str) -> None:
        clip = self._clips.get(path)
        if clip is not None:
            clip.hint = hint
            self._show_hint()

    def _show_hint(self) -> None:
        """Why the selected clip failed; else its suggestion, only while the Learned
        cleaning is chosen."""
        clip = self._selected()
        text = clip.hint if clip is not None and self._learned() else ""
        failed = clip is not None and clip.state == FAILED
        if clip is not None and failed:
            text = problems.explain(clip.item.toolTip())
        restyle(self._hint, "role", "problem" if failed else "caption")
        self._hint.setText(text)
        self._hint.setVisible(bool(text))

    def _cuts_changed(self, cuts: list[Cut]) -> None:
        clip = self._selected()
        if clip is not None and clip.editable:
            clip.cuts = list(cuts)
            if self._playing:
                self._player.cuts = list(cuts)  # playback skips the new cuts at once
            self._mark_existing(clip)  # the files it would write depend on the cuts
        self._cut_selected(self._timeline.selected)
        self._update_cut_controls()

    def _update_cut_controls(self) -> None:
        clip = self._selected()
        ready = clip is not None and clip.duration > 0
        editable = ready and clip is not None and clip.editable
        self._cut.setEnabled(editable)
        self._include.setVisible(clip is not None and clip.skip)
        self._again.setVisible(clip is not None and clip.state == DONE)
        self._again.setEnabled(not self._runner.busy)
        self._as_analog.setVisible(clip is not None and clip.editable and self._hdzero(clip))
        self._play.setEnabled(ready)
        if clip is None or not ready:
            self._keeps.setText("")
        elif not clip.editable:
            self._keeps.setText(
                "Already cleaned" if clip.state == DONE else "Cuts locked while cleaning"
            )
        elif clip.cuts:
            keeps = kept_seconds(clip.cuts, clip.duration)
            self._keeps.setText(f"Keeps {clock(keeps)} of {clock(clip.duration)}")
        else:
            self._keeps.setText("No cuts")

    # ----- cleaning -----

    def _start_all(self) -> None:
        self._stop_playing()
        self._batch = [c for c in self._ordered() if self._to_do(c)]
        for clip in self._batch:
            clip.state = QUEUED
            clip.item.setToolTip(str(clip.path))
            self._set_status(clip, "Queued")
        self._began = time.monotonic()
        self._next()  # the GPU is busy from here: no preview is asked for below
        if self._current is not None:
            self._select(self._current)  # pressing Clean is asking to watch it
        else:
            selected = self._selected()
            if selected is not None:
                self._load_clip(selected)

    @staticmethod
    def _to_do(clip: Clip) -> bool:
        """Whether Clean cleans it: a file that can't be read would only fail again."""
        return clip.state in (WAITING, FAILED) and not clip.skip and not clip.unreadable

    def _ordered(self) -> list[Clip]:
        rows = (self._list.item(i) for i in range(self._list.count()))
        return [self._clips[Path(str(item.data(PATH)))] for item in rows]

    def _select(self, clip: Clip) -> None:
        if self._selected() is clip:
            self._load_clip(clip)  # its cuts are locked now
        else:
            flags = QItemSelectionModel.SelectionFlag.ClearAndSelect
            self._list.setCurrentItem(clip.item, flags)  # loads it

    def _next(self) -> None:
        ended = self._current
        self._left = None
        clip = next((c for c in self._ordered() if c.state == QUEUED), None)
        if clip is None:
            self._current = None
            self._batch_done()
            return
        targets = self._targets(clip)
        if all(t.exists() for t in targets):
            clip.state, clip.output, clip.outputs = DONE, targets[0], targets
            self._set_status(clip, "Done  (output exists)")
            self._next()
            return
        self._current = clip
        clip.state, clip.output, clip.outputs = CLEANING, targets[0], targets
        clip.cleaned_cuts = list(clip.cuts)
        self._etas.pop(clip.path, None)
        self._set_status(clip, "Starting...", 0.0)
        clip.params, clip.learned = self._panel.params(), self._learned()
        digital = self._digital(clip)
        route = () if digital is None else (digital,)
        self._runner.start(
            clip.path,
            self._target(clip),
            clip.cuts,
            len(targets) > 1,
            self._learned(),
            clip.params.to_dict(),
            *route,
        )
        if ended is not None and self._selected() is ended:
            self._select(clip)  # the user was watching: follow the batch
        self._refresh()

    def _progress(self, path: Path, done: int, total: int, when: float) -> None:
        clip = self._clips.get(path)
        if clip is None:
            return
        eta = self._etas.setdefault(path, Eta())
        fps, left = eta.update(done, total, when)
        share = min(done / total, 1.0) if total else 0.0
        speed = f"{fps:.1f} fps" if fps else ""
        self._left = (left, fps, time.monotonic()) if left is not None else None
        when_done = f"{clock(left)} left" if left is not None else "Estimating..."
        text = f"{share:.0%}   {speed}   {when_done}" if total else f"{done} frames   {speed}"
        self._set_status(clip, text, share)
        self._refresh()

    def _finished(self, path: Path, info: tuple[object, ...]) -> None:
        done = cast(tuple[int, float, tuple[int, int, int, int], str], info[:4])
        frames, took, crop, notes = done
        gpu = str(info[4]) if len(info) > 4 else ""  # older workers send no GPU name
        clip = self._clips.get(path)
        if clip is not None:
            self._learn_speed(clip, gpu, int(frames), float(took))
            clip.state = DONE
            self._show_cleaned_thumb(clip)
            self._set_status(clip, f"Done   {clock(took)}   {frames / max(took, 1e-6):.1f} fps")
            clip.item.setToolTip(notes)
            self._reader.set_crop(path, Crop(*crop))
            self._remember(clip, Crop(*crop))
        self._live.pop(path, None)
        self._next()
        if clip is not None and self._selected() is clip:
            self._load_clip(clip)

    def _show_cleaned_thumb(self, clip: Clip) -> None:
        """A cleaned clip's card shows its last live "after" picture (none received: the
        thumbnail stays as it was)."""
        live = self._live.get(clip.path)
        after = pixmap_from_png(live[1]) if live is not None else None
        if after is not None:
            size = THUMB_SIZE * 2  # sharp on a high-DPI screen
            clip.item.setData(
                THUMB,
                after.scaled(
                    size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ),
            )

    def _failed(self, path: Path, message: str) -> None:
        clip = self._clips.get(path)
        if clip is not None:
            clip.state = FAILED
            self._set_status(clip, "Failed", problem="error")
            clip.item.setToolTip(message)
            self._note_problem(message)
        self._live.pop(path, None)
        self._next()
        if clip is not None and self._selected() is clip:
            self._load_clip(clip)  # its cuts can be changed again; a preview once idle

    def _stop_all(self) -> None:
        self._runner.stop()
        for clip in self._clips.values():
            if clip.state in (QUEUED, CLEANING):
                clip.state = WAITING
                self._set_status(clip, "Stopped" if clip is self._current else "")
        self._current = None
        self._batch = []
        self._live.clear()
        self._left = None
        selected = self._selected()
        if selected is not None:
            self._load_clip(selected)
        self._refresh()

    def _batch_done(self) -> None:
        batch, self._batch = self._batch, []
        if any(c.state == DONE for c in batch):
            self._go(RESULTS_PAGE)  # cleaning is over: on to the results
        self._refresh()
        if not batch:
            return
        QApplication.alert(self)  # flashes the taskbar button until the window is looked at
        failed = [c for c in batch if c.state == FAILED]
        took = spent(time.monotonic() - self._began)
        # AnaHD never quits by itself. Closed to the tray, it waits there with the results
        # until the window is opened (tray icon or this notification); closing the window
        # then, with nothing rendering, quits completely.
        after = "\nClick to see the results." if not self.isVisible() else ""
        if failed:
            names = ", ".join(c.path.name for c in failed)
            self._tray.showMessage(
                "AnaHD: some clips failed",
                f"{len(failed)} of {len(batch)} failed: {names}{after}",
                QSystemTrayIcon.MessageIcon.Warning,
            )
        else:
            self._tray.showMessage(
                "AnaHD finished",
                f"{len(batch)} clip{'s' if len(batch) > 1 else ''} cleaned in {took}{after}",
                app_icon(),
            )

    # ----- results page: before/after -----

    def _go(self, page: int) -> None:
        if page == RESULTS_PAGE and not self._done_clips():
            return
        if page != CLIPS_PAGE:
            self._stop_playing()
        self._page = page
        self._refresh()

    def _done_clips(self) -> list[Clip]:
        return [c for c in self._ordered() if c.state == DONE and c.output is not None]

    def _result_files(self) -> list[tuple[Clip, Path, int | None]]:
        """(clip, output file, part) for every cleaned file; part is None for a whole clip."""
        files: list[tuple[Clip, Path, int | None]] = []
        for c in self._done_clips():
            outs = c.outputs or ([c.output] if c.output else [])
            for i, out in enumerate(outs):
                files.append((c, out, i if len(outs) > 1 else None))
        return files

    def _sync_results(self) -> None:
        """The results list mirrors the cleaned files, keeping the selection."""
        files = self._result_files()
        shown = [str(self._results.item(i).data(PATH)) for i in range(self._results.count())]
        if shown == [str(out) for _, out, _ in files]:
            for i, (c, out, part) in enumerate(files):
                self._results.item(i).setData(DETAILS, output_details(c, out, part))
                self._results.item(i).setData(THUMB, c.item.data(THUMB))
            return
        selected = self._result()
        self._results.blockSignals(True)
        self._results.clear()
        for c, out, part in files:
            item = QListWidgetItem()
            item.setData(PATH, str(out))
            item.setData(DETAILS, output_details(c, out, part))
            item.setData(THUMB, c.item.data(THUMB))
            item.setData(STATUS, f"Part {part + 1}" if part is not None else "")
            self._results.addItem(item)
        keys = [str(out) for _, out, _ in files]
        row_ = keys.index(str(selected[1])) if selected and str(selected[1]) in keys else 0
        self._results.setCurrentRow(row_ if files else -1)
        self._results.blockSignals(False)
        self._result_changed()

    def _result(self) -> tuple[Clip, Path, int | None] | None:
        items = self._results.selectedItems()
        if not items:
            return None
        key = str(items[0].data(PATH))
        return next((f for f in self._result_files() if str(f[1]) == key), None)

    def _result_changed(self) -> None:
        picked = self._result()
        if picked is not None:
            clip, _, part = picked
            self._preview.set_duration(clip.output_length(part))
            self._preview.wipe.show_pair(None, None, "Reading the clip...")
        self._request_preview()
        self._refresh_result_buttons()

    def _request_preview(self) -> None:
        picked = self._result()
        if picked is None:
            self._preview.wipe.show_pair(None, None, "Pick a cleaned clip to compare")
            return
        clip, out, part = picked
        if clip.duration > 0:
            out_t = self._preview.share * clip.output_length(part)
            self._reader.preview(clip.path, out, out_t, clip.out_to_src(out_t, part))

    def _pair(self, pair: Pair) -> None:
        picked = self._result()
        if picked is None or picked[0].path != pair.path:
            return
        before = pixmap_from_png(pair.before) if pair.before else None
        after = pixmap_from_png(pair.after) if pair.after else None
        self._preview.wipe.show_pair(before, after, "" if after else "No output")

    def _refresh_result_buttons(self) -> None:
        picked = self._result()
        ready = picked is not None and picked[1].is_file()
        self._open.setEnabled(ready)
        self._show.setEnabled(ready)
        self._result_again.setEnabled(picked is not None and not self._runner.busy)
        self._preview_caption.setText(str(picked[1]) if picked is not None and ready else "")
        self._preview_caption.setToolTip(str(picked[1]) if picked is not None else "")

    def _open_output(self) -> None:
        picked = self._result()
        if picked is not None and picked[1].is_file():
            if sys.platform == "win32":
                os.startfile(picked[1])  # noqa: S606 - the user's own player
            else:
                subprocess.Popen(["xdg-open", str(picked[1])])

    def _show_output(self) -> None:
        picked = self._result()
        if picked is not None and picked[1].is_file():
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", str(picked[1])])
            else:
                subprocess.Popen(["xdg-open", str(picked[1].parent)])

    # ----- state shown -----

    def _refresh(self) -> None:
        busy = self._runner.busy
        self._sync_results()
        if self._page == RESULTS_PAGE and not self._done_clips():
            self._page = CLIPS_PAGE
        self._pages.setCurrentIndex(self._page if self._clips else DROP_PAGE)
        restyle(self._step_clips, "state", "on" if self._page == CLIPS_PAGE else "off")
        restyle(self._step_results, "state", "on" if self._page == RESULTS_PAGE else "off")
        self._step_results.setEnabled(bool(self._done_clips()))
        todo = [c for c in self._clips.values() if self._to_do(c)]
        self._start.setEnabled(bool(todo) and not busy)
        self._start.setText(
            f"Clean {len(todo)} clip{'s' if len(todo) != 1 else ''}  →" if todo else "Clean  →"
        )
        self._stop.setVisible(busy)
        self._out_button.setEnabled(not busy)
        self._export_button.setEnabled(not busy)
        self._engine_button.setEnabled(not busy)
        self._panel.setEnabled(not busy)  # what a clip gets is fixed when CLEAN starts
        self._engine_button.set_value("Learned" if self._learned() else "Classic")
        self._export_button.set_value("Each kept part" if self._parts() else "One file per clip")
        self._out_button.set_value(str(self._out_dir() or "Next to each recording"))
        self._offer_tensorrt()
        self._refresh_result_buttons()
        self._update_cut_controls()
        self._show_hint()
        self._remove.setEnabled(
            any(c.state not in (QUEUED, CLEANING) for c in self._selected_clips())
        )
        self._dot.set_busy(busy)
        # Overall progress over the batch, counting the clip being cleaned by its share.
        if busy and self._batch:
            parts = [
                1.0
                if c.state in (DONE, FAILED)
                else float(c.item.data(SHARE) or 0.0)
                if c.state == CLEANING
                else 0.0
                for c in self._batch
            ]
            share = sum(parts) / len(parts)
            index = next((i for i, c in enumerate(self._batch) if c.state == CLEANING), 0)
            text = f"Cleaning {index + 1} of {len(self._batch)}  {share:.0%}"
            finish = self._finish_time()
            if finish:
                text += f"  done at ~{finish}"
            self._overall.setValue(round(share * 1000))
            self._overall.setVisible(True)
            self._header_status.setText(text)
            self._tray.setToolTip(f"AnaHD: {text.lower()}")
            self._taskbar.show(share)
        else:
            self._overall.setVisible(False)
            done = sum(c.state == DONE for c in self._clips.values())
            self._header_status.setText(
                f"{done} of {len(self._clips)} cleaned" if self._clips else ""
            )
            self._tray.setToolTip("AnaHD")
            self._taskbar.clear()
            self._live_row.setVisible(False)  # nothing is being cleaned
        self._dot.setVisible(bool(self._clips))  # with no status beside it, it says nothing
        self._update_heading()
        self._list.viewport().update()

    def _finish_time(self) -> str:
        """When the batch should be done, once the running clip's time left has settled:
        that, plus each queued clip's kept length at the speed measured on this machine
        (the estimate's speed times estimated / measured is the measured speed), plus its
        start-up. Empty while estimating."""
        if self._left is None:
            return ""
        left, fps, at = self._left
        if fps <= 0:
            return ""
        seconds = max(left - (time.monotonic() - at), 0.0)
        for c in self._batch:
            if c.state == QUEUED and c.duration > 0:
                frames = kept_seconds(c.cuts, c.duration) * (c.fps or 60.0)
                seconds += frames / fps + START_S
        done = QTime.currentTime().addSecs(round(seconds))
        return QLocale().toString(done, QLocale.FormatType.ShortFormat)

    def _selected_clips(self) -> list[Clip]:
        return [
            self._clips[Path(str(i.data(PATH)))]
            for i in self._list.selectedItems()
            if Path(str(i.data(PATH))) in self._clips
        ]

    # ----- window and tray -----

    def bring_back(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _tray_clicked(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self.isVisible() and not self.isMinimized():
                self.hide()
            else:
                self.bring_back()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._settings.setValue("geometry", self.saveGeometry())
        if self._runner.busy and not self._quitting and embedded():
            event.ignore()  # the host is closing: ask, and there is no tray to hide in
            if self._may_stop():
                self._quit_now()
            return
        if self._runner.busy and not self._quitting:
            # Keep cleaning in the background; the tray icon brings the window back.
            event.ignore()
            self._stop_playing()
            self.hide()
            if not self._told_tray:
                self._told_tray = True
                self._tray.showMessage(
                    "AnaHD keeps cleaning",
                    "Click the AnaHD icon in the notification area to open the window.",
                    app_icon(),
                )
            return
        event.accept()
        self._quit_now()

    def _quit(self) -> None:
        """The Quit button and the tray's Quit: ask first if a clip is being cleaned."""
        if self._may_stop():
            self._quit_now()

    def _may_stop(self) -> bool:
        if self._runner.busy:
            self.bring_back()
            answer = QMessageBox.question(
                self,
                "Stop cleaning?",
                "A clip is still being cleaned. Stop it and quit? The unfinished output is "
                "removed; your recordings are not touched.",
            )
            return bool(answer == QMessageBox.StandardButton.Yes)
        return True

    def _quit_now(self) -> None:
        """The only way out of the app, reached from a user action only (X with nothing
        being cleaned, the Quit button, the tray's Quit). AnaHD never quits by itself:
        tests/test_app.py fails if any other code path calls this or quits the app."""
        self._quitting = True
        self._settings.setValue("geometry", self.saveGeometry())
        self.hide()  # at once: the threads may need a moment to stop
        self._shutdown()
        QApplication.quit()

    def _shutdown(self) -> None:
        self._previewer.stop()
        self._gpu_check.wait()
        self._stop_playing()
        self._runner.stop()
        self._reader.stop()
        self._tray.hide()


class SideButtons(QObject):
    """Makes a mouse's side buttons step between the pages: Back goes from Results to Clips,
    Forward from Clips to Results (when there is something to show).

    It sees every event in the app, so it works the same standalone and embedded in a host.
    Some mouse drivers send the buttons as Key_Back / Key_Forward instead of mouse buttons;
    a key arriving right after a side-button press is the same click and is ignored."""

    SAME_CLICK_S = 0.05

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self._window = window
        self._pressed_at = -1.0

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.MouseButtonRelease,
        ) and isinstance(event, QMouseEvent):
            button = event.button()
            if button not in (Qt.MouseButton.BackButton, Qt.MouseButton.ForwardButton):
                return False
            if not self._mine(watched):
                return False
            if kind != QEvent.Type.MouseButtonRelease:
                self._pressed_at = time.monotonic()
                self._step(-1 if button == Qt.MouseButton.BackButton else 1)
            return True  # the release is swallowed too, so no widget sees half a click
        if kind == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            key = event.key()
            if key not in (Qt.Key.Key_Back, Qt.Key.Key_Forward) or not self._mine(watched):
                return False
            if not event.isAutoRepeat() and (
                time.monotonic() - self._pressed_at >= self.SAME_CLICK_S
            ):
                self._step(-1 if key == Qt.Key.Key_Back else 1)
            return True
        return False

    def _mine(self, watched: QObject) -> bool:
        return isinstance(watched, QWidget) and watched.window() is self._window

    def _step(self, direction: int) -> None:
        shown = self._window._pages.currentIndex()
        if direction < 0 and shown == RESULTS_PAGE:
            self._window._go(CLIPS_PAGE)
        elif direction > 0 and shown == CLIPS_PAGE:
            self._window._go(RESULTS_PAGE)  # stays put unless a clip is done


def _log_crash(kind: type[BaseException], exc: BaseException, trace: TracebackType | None) -> None:
    """The installed app has no console: an unexpected error goes to the log instead."""
    problems.remember("".join(traceback.format_exception(kind, exc, trace)))
    if sys.stderr is not None:
        sys.__excepthook__(kind, exc, trace)


def run(argv: Sequence[str]) -> int:
    bundle.setup()
    taskbar.set_identity()
    sys.excepthook = _log_crash
    app = QApplication(list(argv))
    app.setApplicationName("AnaHD")
    app.setApplicationDisplayName("AnaHD")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    app.setQuitOnLastWindowClosed(False)  # hiding to the tray must not end the app
    settings = QSettings("AnaHD", "AnaHD")
    window = MainWindow(settings)
    app.installEventFilter(SideButtons(window))
    # Recordings dropped on the shortcut open on the clips page, to be checked and cut
    # before CLEAN (they are not cleaned straight away).
    window.add_paths([Path(arg) for arg in argv[1:]])
    if embedded():
        window.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        window.move(-32000, -32000)  # off the desktop until the host takes it in
        window._apply_theme(os.environ.get("ANAHD_THEME", "dark"))
    window.show()
    return app.exec()
