"""What went wrong, in words a pilot can act on, and what a report to the project needs.

``explain`` puts a plain sentence in front of the messages FFmpeg, CUDA and Windows give for
common troubles; the original words follow, because a report needs them. ``remember`` keeps
problems in a small log on this PC. Nothing is ever sent: ``report_url`` only opens a filled-in
GitHub issue in the browser, for the user to read, change and submit (or not).
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Iterable
from pathlib import Path

from anahd import __version__, bundle
from anahd.media import NO_WINDOW

REPO = "https://github.com/dominic-salas/AnaHD"
IDEA_URL = f"{REPO}/issues/new?template=feature_request.yml"
GUIDE_URL = f"{REPO}#use"
RELEASES_URL = f"{REPO}/releases/latest"
STORE_UPDATES_URL = "ms-windows-store://downloadsandupdates"
DRIVER_URL = "https://www.nvidia.com/en-us/drivers/"
LOG_LIMIT = 200_000  # bytes; the oldest half goes when it grows past this
URL_LIMIT = 6000  # characters of a link that browsers and GitHub both take

NO_CARD = (
    "AnaHD needs an NVIDIA graphics card (GTX 16 or RTX 20 series, or newer), and this PC "
    "has none or its driver isn't installed. You can look around, but clips can't be cleaned."
)

# (what the message contains, what to tell the user), first match wins.
_KNOWN = (
    (
        r"No space left on device|not enough space|ENOSPC|WinError 112",
        "The disk is full. Free some space, or choose another folder under Save to.",
    ),
    (
        r"Permission denied|Access is denied|PermissionError|WinError 5\b",
        "AnaHD can't write to that folder. Choose another one under Save to.",
    ),
    (
        r"CUDA out of memory|OutOfMemoryError|CUDA error: out of memory",
        "The graphics card ran out of memory. Close games and other programs that use it, "
        "then press Clean again.",
    ),
    (
        r"worker stopped unexpectedly",
        "The cleaning stopped without saying why. Press Clean to try once more; if it happens "
        "again, use Help, Report a problem.",
    ),
)


def sentence(text: str) -> str:
    """An error text as the app shows it: they are written for the command line, so they
    start in lower case (a file name comes first there) and may name its --cpu option."""
    text = text.strip().replace(", or use the command line's --cpu (slow)", "")
    first = text.split(" ", 1)[0]
    return text[:1].upper() + text[1:] if first.isalpha() and first.islower() else text


def explain(message: str) -> str:
    """``message`` as shown in the app: a plain sentence first when the trouble is known."""
    for pattern, plain in _KNOWN:
        if re.search(pattern, message, re.IGNORECASE):
            return f"{plain}\n{sentence(message)}"
    return sentence(message)


def updates_url() -> str:
    """Where a newer version comes from: the Store updates its own copy."""
    return STORE_UPDATES_URL if bundle.from_store() else RELEASES_URL


def driver_missing() -> bool:
    """Whether Windows has no NVIDIA driver at all (so no usable card either). Quick: loads
    no PyTorch. False elsewhere, where the preview finds out."""
    if sys.platform != "win32":
        return False
    try:
        ctypes.WinDLL("nvcuda.dll")  # type: ignore[attr-defined,unused-ignore]
    except OSError:
        return True
    return False


# ----- the log -----


def log_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
    return base / "AnaHD" / "anahd.log"


def remember(what: str) -> None:
    """Add a problem to the log. Never raises: it is called while handling one."""
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > LOG_LIMIT:
            path.write_bytes(path.read_bytes()[-LOG_LIMIT // 2 :])
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as log:
            log.write(f"{stamp}  AnaHD {__version__}  {what.rstrip()}\n")
    except OSError:
        pass


# ----- a report -----

# A path starts at a drive, a network share, the home folder or a root folder. It ends at its
# quote, at the first known file type, or else at the end of the line or a colon.
_START = r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|~[\\/]|(?<![\w:/.~\]])/(?=\w))"
_TYPES = r"\.(?:mp4|ts|mov|avi|mkv|m2ts|mts|partial|py|pyd|dll|exe|pt|json|ini|log|txt|mcm|png|jpg)"
_PATH = re.compile(
    rf"""(['"]){_START}[^\n]*?\1|{_START}[^\n:"]*?{_TYPES}(?:{_TYPES})*\b|{_START}[^\n:"]*""",
    re.IGNORECASE,
)


def private(text: str) -> str:
    """``text`` without the user's name: their home folder becomes "~"."""
    home = str(Path.home())
    if len(home) < 4:  # "/" or a bare drive: nothing personal, and it would match everywhere
        return text
    forms = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    pattern = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    return re.sub(rf"(?:{pattern})(?![\w.-])", "~", text, flags=re.IGNORECASE)


def _file(found: re.Match[str]) -> str:
    """What stays of a path in a report: the name of a program file, or only the type."""
    path = found.group(0).strip("'\"")
    name = re.split(r"[\\/]", path)[-1]
    if re.search(r"\.(?:py|dll|pyd|exe)$", name, re.IGNORECASE):
        return name
    kind = re.search(r"\.\w{1,5}$", name)
    return "[file]" + (kind.group(0) if kind else "")


def public(text: str, recordings: Iterable[Path] = ()) -> str:
    """``text`` for a public page: no folders, and no names of ``recordings`` or of other
    files outside the program. Where a path ends is a guess, so it rather takes too much."""
    for path in sorted(recordings, key=lambda p: len(str(p)), reverse=True):
        for form in (str(path), path.name, f"AnaHD_{path.stem}"):
            text = re.sub(re.escape(form), lambda _: "[recording]", text, flags=re.IGNORECASE)
    return _PATH.sub(_file, private(text))


def graphics_card() -> str:
    """The card and its driver, as NVIDIA's own tool names them."""
    cmd = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        run = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "no NVIDIA driver found"
    lines = [line.strip() for line in run.stdout.splitlines() if line.strip()]
    if run.returncode != 0 or not lines:
        return "no NVIDIA card found"
    return "; ".join(line.replace(", ", ", driver ", 1) for line in lines)


def details(cleaning: str, problem: str = "") -> str:
    """The facts a report needs, as plain text."""
    lines = [
        f"AnaHD version: {__version__}{' (Microsoft Store)' if bundle.from_store() else ''}",
        f"Windows: {platform.platform()}",
        f"Graphics card: {graphics_card()}",
        f"Cleaning: {cleaning}",
    ]
    if problem:
        lines.append(f"Error text: {public(problem)}")
    return "\n".join(lines)


def report_url(facts: str) -> str:
    """The project's problem form (.github/ISSUE_TEMPLATE) with ``facts`` filled in."""

    def url(text: str) -> str:
        fields = {"template": "bug_report.yml", "details": text}
        return f"{REPO}/issues/new?{urllib.parse.urlencode(fields)}"

    link, kept = url(facts), len(facts)
    while len(link) > URL_LIMIT and kept > 1:
        kept = kept * 3 // 4  # escaped characters take three: measured, not worked out
        link = url(f"{facts[:kept]}\n(cut short)")
    return link
