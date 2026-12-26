"""What someone new to AnaHD runs into: dropping files, small screens, files and PCs that
don't work, and reporting a problem. Offscreen; skipped without PySide6."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.parse
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QMimeData, QPoint, QPointF, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from anahd import bundle
from anahd.app import gpucheck, problems
from anahd.app.cliplist import DETAILS, STATUS
from anahd.app.elide import ElidedLabel
from anahd.app.trtnotice import TensorRTNotice
from anahd.app.window import DROP_PAGE, FAILED, MainWindow, videos_in
from anahd.errors import MediaError
from anahd.gpu import trt
from anahd.media import ffmpeg_words, probe

FULL_HD_AT_150 = 1920 / 1.5


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.fixture
def window(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MainWindow]:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(gpucheck, "why_not", lambda: "")
    win = MainWindow(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    yield win
    win._quitting = True
    win._shutdown()


def wait(ms: int = 50) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_for(done: Any, seconds: float = 20) -> None:
    for _ in range(int(seconds * 20)):
        if done():
            return
        wait()
    raise AssertionError("it did not happen in time")


def drop(qapp: QApplication, win: MainWindow, at: QPoint, *paths: Path) -> bool:
    """Drag files in and let go at a point, as Qt does it: offered to the widget there, then
    to its parents, until one accepts. Whether any did."""
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    actions, buttons = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
    keys = Qt.KeyboardModifier.NoModifier
    widget: QWidget | None = win.childAt(at) or win
    while widget is not None:
        if widget.acceptDrops():
            enter = QDragEnterEvent(at, actions, mime, buttons, keys)
            enter.ignore()
            qapp.sendEvent(widget, enter)
            if enter.isAccepted():
                qapp.sendEvent(widget, QDropEvent(QPointF(at), actions, mime, buttons, keys))
                return True
        widget = None if widget.isWindow() else widget.parentWidget()
    return False


def test_recordings_can_be_dropped_anywhere_on_the_window(
    qapp: QApplication, window: MainWindow, tmp_path: Path
) -> None:
    window.show()
    wait()
    spots = (QPoint(300, 300), QPoint(1100, 400), QPoint(60, window.height() - 20))
    assert window._pages.currentIndex() == DROP_PAGE
    for i, spot in enumerate(spots):  # the first on the start screen, the rest on Clips
        clip = tmp_path / f"flight{i}.mp4"
        clip.write_bytes(b"x")
        assert drop(qapp, window, spot, clip), spot
        assert window._list.count() == i + 1
        assert window._drop_frame.isHidden()


def test_a_drop_with_nothing_in_it_says_so(
    qapp: QApplication, window: MainWindow, tmp_path: Path
) -> None:
    window.show()
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"x")
    drop(qapp, window, QPoint(300, 300), notes)
    assert not window._notice.isHidden()
    assert "notes.txt" in window._notice.text.text() and ".mp4" in window._notice.text.text()
    made = tmp_path / "AnaHD_flight.mp4"
    made.write_bytes(b"x")
    window.add_paths([made])
    assert "original recording" in window._notice.text.text()
    flight = tmp_path / "flight.mp4"
    flight.write_bytes(b"x")
    window.add_paths([flight])
    assert window._notice.isHidden()  # over once there is a clip


def test_an_sd_card_is_looked_through(tmp_path: Path) -> None:
    deep = tmp_path / "DCIM" / "100MEDIA"
    deep.mkdir(parents=True)
    (deep / "PICT0001.AVI").write_bytes(b"x")
    hidden = tmp_path / ".Trashes"
    hidden.mkdir()
    (hidden / "old.mp4").write_bytes(b"x")
    assert videos_in([tmp_path]) == [deep / "PICT0001.AVI"]
    (tmp_path / "flight.mp4").write_bytes(b"x")  # recordings of its own: only those
    assert videos_in([tmp_path]) == [tmp_path / "flight.mp4"]


def test_a_folder_that_cannot_be_opened_is_no_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path) -> Iterator[Path]:
        raise PermissionError("Access is denied")

    monkeypatch.setattr(Path, "iterdir", refuse)
    assert videos_in([tmp_path]) == []


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_the_window_fits_full_hd_at_150_percent(
    qapp: QApplication, window: MainWindow, tmp_path: Path, theme_name: str
) -> None:
    window._apply_theme(theme_name)
    flight = tmp_path / "flight.mp4"
    flight.write_bytes(b"x")
    window.add_paths([flight])
    window._set_out_dir(tmp_path / ("a long folder name " * 12))  # must not widen it
    window._preview_caption.setText("D:/" + "a long folder name/" * 20)
    window.resize(round(FULL_HD_AT_150), 672)
    window.show()
    wait_for(lambda: window._clips[flight.resolve()].state == FAILED)  # read, so it stays put
    window._editor.show_cut(0, 2, (12.4, 15.2), 60.0)
    wait()
    assert window.width() <= FULL_HD_AT_150 and window.height() <= 672
    assert window.minimumSizeHint().width() <= FULL_HD_AT_150
    editor = window._editor
    for part in (editor.start, editor.end, editor.delete):  # folded, nothing is cut off
        corner = part.mapTo(editor, part.rect().bottomRight())
        assert editor.rect().contains(corner)


def test_selecting_a_cut_leaves_the_columns_where_they_were(
    qapp: QApplication, window: MainWindow, tmp_path: Path
) -> None:
    flight = tmp_path / "flight.mp4"
    flight.write_bytes(b"x")
    window.add_paths([flight])
    window.resize(1500, 820)
    window.show()
    wait_for(lambda: window._clips[flight.resolve()].state == FAILED)
    wait()
    before = window._list.width(), window._stage.size()
    window._editor.show_cut(0, 2, (12.4, 15.2), 60.0)
    wait()
    assert (window._list.width(), window._stage.size()) == before


def test_the_steps_stay_in_the_middle_whatever_the_status(
    qapp: QApplication, window: MainWindow
) -> None:
    window.resize(1500, 820)
    window.show()

    def middle() -> float:
        wait()
        left = window._step_clips.mapTo(window, QPoint(0, 0)).x()
        right = window._step_results.mapTo(window, window._step_results.rect().topRight()).x()
        return (left + right) / 2

    window._header_status.setText("")
    empty = middle()
    window._header_status.setText("Cleaning 1 of 5  6%  done at ~08:01")
    assert abs(middle() - empty) <= 1 and abs(empty - 750) <= 12


def test_an_elided_label_keeps_its_text_and_explains_itself(qapp: QApplication) -> None:
    label = ElidedLabel("a rather long line of text that will not fit")
    label.resize(80, 20)
    label.show()  # a hidden widget is told of its size once it is shown
    wait()
    assert label.text() == "a rather long line of text that will not fit"
    assert label.shown() != label.text() and label.toolTip() == label.text()
    label.resize(2000, 20)
    wait()
    assert label.shown() == label.text() and label.toolTip() == ""


# ----- files that don't work -----


def test_an_unreadable_file_says_why_and_is_left_out(window: MainWindow, tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"\x00\x01garbage" * 500)
    red = QPixmap(8, 8)
    red.fill(QColor("red"))
    window._screen.show_image(red)  # what the clip looked at before left behind
    window.add_paths([broken])
    clip = window._clips[broken.resolve()]
    wait_for(lambda: clip.state == FAILED)
    assert clip.item.data(STATUS) == "Can't be read"
    assert clip.item.data(DETAILS) not in (None, "", "Reading...")
    assert "may be damaged" in window._hint.text() and str(tmp_path) not in window._hint.text()
    assert "0x" not in window._hint.text()  # no memory addresses
    assert window._screen._pixmap is None
    assert not window._start.isEnabled()


def test_one_odd_file_does_not_end_the_reading_of_the_others(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anahd.app import frames

    real = probe

    def odd(path: Path) -> Any:
        if path.name == "a.mp4":
            raise KeyError("width")
        return real(path)

    monkeypatch.setattr(frames, "probe", odd)
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"x")
    window.add_paths([tmp_path / "a.mp4", tmp_path / "b.mp4"])
    clips = list(window._clips.values())
    wait_for(lambda: all(c.state == FAILED for c in clips))
    assert "KeyError" in problems.log_path().read_text(encoding="utf-8")


def test_ffmpeg_words_are_short() -> None:
    path = Path("D:/DVR/flight.mp4")
    said = f"[mov,mp4 @ 0x55cfd2d6c3c0] moov atom not found\n{path}: Invalid data found\n"
    assert ffmpeg_words(said, path) == "moov atom not found; Invalid data found"
    assert ffmpeg_words("", path) == "nothing"


def test_a_file_name_in_any_script_can_be_reported(tmp_path: Path) -> None:
    odd = tmp_path / "полёт 飛行.mp4"
    odd.write_bytes(b"x")
    with pytest.raises(MediaError, match="полёт 飛行"):
        probe(odd)


# ----- PCs that don't work -----


def test_no_graphics_card_is_said_once_for_every_clip(window: MainWindow, tmp_path: Path) -> None:
    flight = tmp_path / "flight.mp4"
    flight.write_bytes(b"x")
    window._no_gpu(
        "no NVIDIA graphics card found: install a driver, or use the command line's --cpu (slow)"
    )
    window.add_paths([flight])
    assert not window._notice.isHidden()  # adding clips does not take it away
    assert window._notice.text.text() == "No NVIDIA graphics card found: install a driver"
    assert "driver" in window._notice.action.text()
    assert window._tensorrt.isHidden()  # no use offering it on this PC
    window._no_gpu(gpucheck.OLD_CARD.format(name="GTX 1080"))
    assert window._notice.action.isHidden()  # a driver would not help


def test_a_pc_without_a_driver_is_told_at_the_start(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpucheck, "why_not", lambda: gpucheck.NO_CARD)
    win = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    win._gpu_check.wait()
    wait()
    assert win._notice.text.text() == gpucheck.NO_CARD and not win._notice.isHidden()
    win._quit_now()


class Driver:
    """NVIDIA's driver library as gpucheck uses it."""

    def __init__(self, version: int, card: tuple[int, int] = (8, 9), init: int = 0) -> None:
        self.version, self.card, self.init = version, card, init

    def cuDriverGetVersion(self, out: Any) -> int:
        out._obj.value = self.version
        return 0

    def cuInit(self, _flags: int) -> int:
        return self.init

    def cuDeviceGet(self, out: Any, _number: int) -> int:
        out._obj.value = 0
        return 0

    def cuDeviceGetAttribute(self, out: Any, attribute: int, _device: Any) -> int:
        out._obj.value = self.card[attribute - 75]
        return 0

    def cuDeviceGetName(self, out: Any, _size: int, _device: Any) -> int:
        out.value = b"NVIDIA GeForce GTX 1080"
        return 0


@pytest.mark.parametrize(
    ("driver", "said"),
    [
        (Driver(12_080), ""),
        (Driver(12_060, (7, 5)), ""),  # the GTX 1660 with driver 560.94 that is known to work
        (Driver(13_000, (12, 0)), ""),  # RTX 50 series
        (Driver(12_080, (6, 1)), "GTX 1080 is too old"),
        (Driver(11_080), "driver on this PC is too old"),
        (Driver(12_080, init=100), "this PC has none"),
        (Driver(12_080, init=999), "CUDA error 999"),
    ],
)
def test_a_card_or_driver_that_is_too_old_is_told_at_the_start(
    driver: Driver, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpucheck, "_driver", lambda: driver)
    why = gpucheck.why_not()
    assert said in why and bool(said) == bool(why)


def test_a_missing_driver_is_no_card(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> Any:
        raise OSError("nvcuda.dll")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpucheck, "_driver", missing)
    assert gpucheck.why_not() == gpucheck.NO_CARD


@pytest.mark.gpu
def test_a_card_that_cleans_gets_no_warning() -> None:
    device = pytest.importorskip("anahd.gpu.device")
    if not device.torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    device.cuda_device()
    assert gpucheck.why_not() == ""


def test_tensorrt_is_not_the_first_thing_offered(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(window._tensorrt, "_missing", True)
    window._refresh()
    assert window._tensorrt.isHidden()
    (tmp_path / "flight.mp4").write_bytes(b"x")
    window.add_paths([tmp_path / "flight.mp4"])
    assert not window._tensorrt.isHidden()
    window._tensorrt._dismiss()
    window._refresh()
    assert window._tensorrt.isHidden()


# ----- a report -----


def test_known_troubles_get_plain_words_first() -> None:
    for said, plain in (
        ("ffmpeg failed: No space left on device", "disk is full"),
        ("x.partial.mp4: Permission denied", "can't write"),
        ("OutOfMemoryError: CUDA out of memory. Tried to", "graphics card ran out"),
    ):
        first, rest = problems.explain(said).split("\n")
        assert plain in first and said.split(":")[-1].strip() in rest
    assert problems.explain("something else") == "Something else"
    assert problems.sentence("flight.mp4 can't be read") == "flight.mp4 can't be read"


def test_a_report_is_filled_in_without_the_users_name(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "Users" / "firstname"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(problems, "graphics_card", lambda: "RTX 4070 Ti, driver 591.44")
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    window._note_problem(f"{home / 'Videos' / 'a.mp4'}: failed")
    window._report()
    link = urllib.parse.urlparse(opened[0])
    assert (link.netloc, link.path) == ("github.com", "/dominic-salas/AnaHD/issues/new")
    fields = urllib.parse.parse_qs(link.query)
    body = fields["details"][0]
    assert "RTX 4070 Ti, driver 591.44" in body and "[file].mp4: failed" in body
    assert "firstname" not in body and "Videos" not in body
    forms = Path(__file__).parents[1] / ".github" / "ISSUE_TEMPLATE"
    form = (forms / fields["template"][0]).read_text(encoding="utf-8")
    assert "id: details" in form
    assert (forms / problems.IDEA_URL.split("template=")[1]).is_file()
    assert "firstname" not in problems.log_path().read_text(encoding="utf-8")


def test_a_report_names_no_folders_or_recordings() -> None:
    clip = Path("/videos/Sam at home.mp4")
    said = "Sam at home.mp4 can't be read; AnaHD_Sam at home.mp4 was not written"
    assert "Sam" not in problems.public(said, [clip])
    for text, shown in (
        ("cannot open D:\\Sam\\my clips\\a b.mp4: denied", "cannot open [file].mp4: denied"),
        ("could not count D:/Sam/a.ts because", "could not count [file].ts because"),
        ("[Errno 13] denied: 'D:\\\\Sam\\\\a b'", "[Errno 13] denied: [file]"),
        ("not found: \\\\nas\\Sam's flights", "not found: [file]"),
        ("/mnt/sam/a.partial.mp4: full", "[file].mp4: full"),
        ('File "C:\\x y\\anahd\\media.py", line 3', "File media.py, line 3"),
        ("24/60 fps, see https://ffmpeg.org/doc", "24/60 fps, see https://ffmpeg.org/doc"),
    ):
        assert problems.public(text) == shown


def test_a_very_long_error_still_makes_a_link_browsers_take() -> None:
    link = problems.report_url("Error text: " + "é\n" * 20_000)
    assert len(link) <= problems.URL_LIMIT and "cut+short" in link


def test_the_log_stays_small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    for _ in range(5):
        problems.remember("x" * 100_000)
    assert problems.log_path().stat().st_size < problems.LOG_LIMIT + 110_000


def test_no_card_is_named_when_nvidias_tool_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_args: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert problems.graphics_card() == "no NVIDIA driver found"


def test_the_store_copy_is_updated_by_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(problems, "graphics_card", lambda: "RTX 4070 Ti")
    assert problems.updates_url() == problems.RELEASES_URL
    assert "Store" not in problems.details("Learned")
    package = Path("/Program Files/WindowsApps/AnaHD_0.2.3.0_x64__abc")
    monkeypatch.setattr(bundle, "root", lambda: package)
    assert problems.updates_url() == problems.STORE_UPDATES_URL
    assert "(Microsoft Store)" in problems.details("Learned")


def test_the_store_copy_offers_no_tensorrt_download(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trt, "available", lambda: False)
    settings = QSettings(str(tmp_path / "t.ini"), QSettings.Format.IniFormat)
    assert TensorRTNotice(settings)._missing
    monkeypatch.setattr(bundle, "from_store", lambda: True)
    assert not TensorRTNotice(settings)._missing
