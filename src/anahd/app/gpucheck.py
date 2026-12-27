"""Whether this PC can clean at all, found out while the window opens.

Asks NVIDIA's driver itself (nvcuda.dll): PyTorch would need seconds and most of a gigabyte
of memory for the same answer. It only warns, and stays silent when in doubt: the check that
decides is ``anahd.gpu.device.cuda_device``.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

from PySide6.QtCore import QThread, Signal

NEEDS = "AnaHD needs an NVIDIA graphics card (GTX 16 or RTX 20 series, or newer)"
LOOK_AROUND = "You can look around, but clips can't be cleaned."
NO_CARD = f"{NEEDS}, and this PC has none or its driver isn't installed. {LOOK_AROUND}"
OLD_CARD = f"{NEEDS}. This PC's {{name}} is too old. {LOOK_AROUND}"
OLD_DRIVER = "NVIDIA's driver on this PC is too old for AnaHD. Install the newest one."
BROKEN_DRIVER = (
    "NVIDIA's driver did not start (CUDA error {code}). Restart the PC, or install the newest one."
)

OLDEST_CARD = (7, 5)  # compute capability: Turing, the GTX 16 and RTX 20 series
# PyTorch's CUDA 12.8 build also runs on earlier 12.x drivers: a GTX 1660 cleaned with
# driver 560.94, which is CUDA 12.6.
OLDEST_DRIVER = 12_000
_NO_DEVICE = 100  # CUDA_ERROR_NO_DEVICE
_MAJOR, _MINOR = 75, 76  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR


def _driver() -> Any:
    return ctypes.WinDLL("nvcuda.dll")  # type: ignore[attr-defined,unused-ignore]


def why_not() -> str:
    """Why clips can't be cleaned here, or "" (also when that can't be told)."""
    if sys.platform != "win32":
        return ""
    try:
        cuda = _driver()
    except OSError:
        return NO_CARD
    number, device = ctypes.c_int(), ctypes.c_int()
    if cuda.cuDriverGetVersion(ctypes.byref(number)) == 0 and number.value < OLDEST_DRIVER:
        return OLD_DRIVER
    code = cuda.cuInit(0)
    if code == _NO_DEVICE:
        return NO_CARD
    if code != 0:
        return BROKEN_DRIVER.format(code=code)
    # The first card, which is the one PyTorch cleans on.
    if cuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
        return ""
    capability = []
    for attribute in (_MAJOR, _MINOR):
        if cuda.cuDeviceGetAttribute(ctypes.byref(number), attribute, device) != 0:
            return ""
        capability.append(number.value)
    if tuple(capability) >= OLDEST_CARD:
        return ""
    name = ctypes.create_string_buffer(100)
    named = cuda.cuDeviceGetName(name, len(name), device) == 0
    return OLD_CARD.format(name=name.value.decode("utf-8", "replace") if named else "card")


class GpuCheck(QThread):
    """Waking a sleeping laptop card can take a second: not on the window's own thread."""

    unusable = Signal(str)

    def run(self) -> None:
        try:
            why = why_not()
        except Exception:  # an odd driver: the preview finds out
            return
        if why:
            self.unusable.emit(why)
