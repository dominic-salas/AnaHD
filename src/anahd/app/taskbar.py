"""AnaHD's button on the Windows taskbar: its own identity and the progress shown on it.

Anywhere but Windows, and when okFPV shows AnaHD inside its own window (the button is
okFPV's then), nothing here does anything.
"""

from __future__ import annotations

import ctypes
import os
import sys
import uuid

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

APP_ID = "AnaHD.App"
_CLSID_TASKBAR_LIST = "{56FDF344-FD6D-11D0-958A-006097C9A090}"
_IID_TASKBAR_LIST_3 = "{EA1AFB91-9E28-4B86-90E9-9E9F8A5EEFAF}"
_CLSCTX_INPROC_SERVER = 1
# Places in ITaskbarList3's method table.
_HR_INIT, _SET_PROGRESS_VALUE, _SET_PROGRESS_STATE = 3, 9, 10
_NO_PROGRESS, _NORMAL = 0, 2
STEPS = 1000


def set_identity() -> bool:
    """Run from source, the program is Python: without its own identity the taskbar groups
    the window with other Python programs, under Python's icon. Call before the QApplication
    exists. The installed AnaHD.exe needs none: Windows knows it by its own file, and a new
    identity would no longer match a button pinned from an earlier version."""
    if sys.platform != "win32" or getattr(sys, "frozen", False):
        return False
    try:
        shell32 = ctypes.WinDLL("shell32")  # type: ignore[attr-defined,unused-ignore]
        shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
        return int(shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)) == 0
    except (AttributeError, OSError):
        return False


def _guid(text: str) -> ctypes.Array[ctypes.c_char]:
    return ctypes.create_string_buffer(uuid.UUID(text).bytes_le, 16)


class Progress:
    """How far the cleaning is, as the green fill of the window's taskbar button."""

    def __init__(self, window: QWidget) -> None:
        self._window = window
        self._list: ctypes.c_void_p | None = None
        # Any other Qt platform (offscreen, in the tests) has no window Windows knows.
        real = sys.platform == "win32" and QGuiApplication.platformName() == "windows"
        self._off = not real or os.environ.get("ANAHD_EMBEDDED") == "1"
        self._shown = False

    def show(self, share: float) -> bool:
        """Fill the button to ``share`` (0 to 1). Sent every time: Windows makes a new,
        empty button when the window comes back from the notification area."""
        value = round(min(max(share, 0.0), 1.0) * STEPS)
        done = self._call(
            _SET_PROGRESS_VALUE,
            (ctypes.c_ulonglong, ctypes.c_ulonglong),
            (value, STEPS),
        ) and self._call(_SET_PROGRESS_STATE, (ctypes.c_int,), (_NORMAL,))
        self._shown = self._shown or done
        return done

    def clear(self) -> None:
        if self._shown:
            self._shown = False
            self._call(_SET_PROGRESS_STATE, (ctypes.c_int,), (_NO_PROGRESS,))

    def _call(self, method: int, types: tuple[type, ...], values: tuple[int, ...]) -> bool:
        if self._off:
            return False
        try:
            if self._list is None:
                self._list = self._connect()
            handle = ctypes.c_void_p(int(self._window.winId()))
            call = self._method(self._list, method, ctypes.c_void_p, *types)
            return int(call(self._list, handle, *values)) == 0
        except (AttributeError, OSError, RuntimeError, ValueError):
            self._off = True  # a taskbar without progress; the window shows it anyway
            return False

    def _connect(self) -> ctypes.c_void_p:
        """The shell's taskbar object. Qt has already set COM up on this thread."""
        ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined,unused-ignore]
        found = ctypes.c_void_p()
        result = ole32.CoCreateInstance(
            _guid(_CLSID_TASKBAR_LIST),
            None,
            _CLSCTX_INPROC_SERVER,
            _guid(_IID_TASKBAR_LIST_3),
            ctypes.byref(found),
        )
        if result != 0 or not found.value:
            raise OSError(f"no taskbar list ({result & 0xFFFFFFFF:#x})")
        if int(self._method(found, _HR_INIT)(found)) != 0:
            raise OSError("the taskbar list did not start")
        return found

    @staticmethod
    def _method(obj: ctypes.c_void_p, index: int, *types: type) -> ctypes._FuncPointer:
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        prototype = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined,unused-ignore]
            ctypes.c_long, ctypes.c_void_p, *types
        )
        method: ctypes._FuncPointer = prototype(table[index])
        return method
