"""Crop detection: the picture's own area, found from the frames that hold a picture."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anahd.media import Crop
from anahd.picture import detect_crop

H, W = 360, 640
PIC_X, PIC_W = 80, 480  # a 4:3 picture between black bars


def _scene(rng: np.random.Generator, width: int) -> np.ndarray:
    smooth = cv2.GaussianBlur(rng.uniform(30, 220, (H, width)).astype(np.float32), (0, 0), 6)
    return np.clip(smooth, 8, 255).astype(np.uint8)


def _picture(rng: np.random.Generator) -> np.ndarray:
    frame = np.zeros((H, W), np.uint8)
    frame[:, PIC_X : PIC_X + PIC_W] = _scene(rng, PIC_W)
    return frame


def _static(rng: np.random.Generator) -> np.ndarray:
    """A full-frame screen with no picture: grey noise over every column."""
    return np.clip(rng.normal(127, 12, (H, W)), 0, 255).astype(np.uint8)


def _black() -> np.ndarray:
    return np.ones((H, W), np.uint8)


def test_a_recording_mostly_static_still_finds_its_picture() -> None:
    rng = np.random.default_rng(1)
    frames = [_picture(rng) for _ in range(30)]
    frames += [_static(rng) for _ in range(50)] + [_black() for _ in range(10)]
    crop = detect_crop(frames)
    assert abs(crop.x - PIC_X) <= 4 and abs(crop.width - PIC_W) <= 8
    assert (crop.y, crop.height) == (0, H)


def test_a_full_frame_picture_stays_full_frame() -> None:
    rng = np.random.default_rng(2)
    crop = detect_crop([_scene(rng, W) for _ in range(20)])
    assert (crop.x, crop.width, crop.y, crop.height) == (0, W, 0, H)


def test_all_static_falls_back_to_the_whole_frame() -> None:
    rng = np.random.default_rng(3)
    crop = detect_crop([_static(rng) for _ in range(20)])
    assert (crop.x, crop.width, crop.height) == (0, W, H)


# ----- a recording of the goggles' own 1920x1080 screen, with goggles text in the bars -----


def _screen(rng: np.random.Generator, w: int, h: int, *, text: bool = True) -> np.ndarray:
    noise = rng.uniform(0, 255, (135, 240)).astype(np.float32)
    small = np.asarray(cv2.GaussianBlur(noise, (0, 0), 2), np.float32)
    small = 20 + 200 * (small - np.min(small)) / np.ptp(small)
    x, y = (1920 - w) // 2, (1080 - h) // 2
    frame = np.zeros((1080, 1920), np.uint8)
    frame[y : y + h, x : x + w] = cv2.resize(small, (w, h)).astype(np.uint8)
    if text:
        for row, line in enumerate(("R8 5917", "-62 dB", "87%", "1 2 3 4")):
            cv2.putText(frame, line, (x + w + 20, 80 + 60 * row), 0, 1.1, 230, 3)
        cv2.putText(frame, f"{rng.integers(60):02d}:10", (x + w + 20, 1000), 0, 1.1, 230, 3)
        cv2.putText(frame, "REC", (20, 1000), 0, 1.1, 230, 3)
    return frame


def _near(crop: Crop, w: int, h: int) -> bool:
    x, y = (1920 - w) // 2, (1080 - h) // 2
    return max(abs(crop.x - x), abs(crop.y - y), abs(crop.width - w), abs(crop.height - h)) <= 8


@pytest.mark.parametrize(("w", "h"), [(1440, 1080), (1280, 960)])
@pytest.mark.parametrize("text", [True, False])
def test_goggles_text_in_the_bars_is_not_picture(w: int, h: int, text: bool) -> None:
    rng = np.random.default_rng(4)
    crop = detect_crop([_screen(rng, w, h, text=text) for _ in range(20)])
    assert _near(crop, w, h), crop


def test_a_menu_opened_over_the_bars_for_a_moment_changes_nothing() -> None:
    rng = np.random.default_rng(5)
    frames = [_screen(rng, 1440, 1080) for _ in range(40)]
    frames[7][:] = np.maximum(frames[7], 90)
    assert _near(detect_crop(frames), 1440, 1080)


def test_a_16_9_picture_on_the_screen_stays_whole_even_under_a_black_sky() -> None:
    rng = np.random.default_rng(6)
    day = [_screen(rng, 1920, 1080, text=False) for _ in range(20)]
    assert _near(detect_crop(day), 1920, 1080)
    for f in day:
        f[:500] = 0
    night = detect_crop(day)
    assert (night.x, night.width) == (0, 1920), night
