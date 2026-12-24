"""The OSD mask: the OSD's own strokes and outline, never a box, and never still scenery."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anahd.picture import OSD_FEATHER, OSD_GROW, detect_osd, osd_alpha

H, W = 240, 320
TEXT = "1      1"  # two elements on one line, a wide gap between them


def _scene(n: int, seed: int = 0) -> list[np.ndarray]:
    """A moving, textured scene: smooth noise drifting a few pixels per frame."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.uniform(40, 140, (H + 80, W + 80)).astype(np.float32), (0, 0), 3)
    return [big[3 * i % 60 : 3 * i % 60 + H, 2 * i % 60 : 2 * i % 60 + W].copy() for i in range(n)]


def _glyphs(frame: np.ndarray) -> np.ndarray:
    """Outlined OSD text drawn at a fixed place: dark outline, bright strokes."""
    out = np.clip(frame, 0, 255).astype(np.uint8)
    for colour, thick in ((10, 5), (235, 2)):
        cv2.putText(out, TEXT, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, thick)
    return np.asarray(out)


def _strokes() -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cv2.putText(m, TEXT, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1, 2)
    return m > 0


def _u8(frames: list[np.ndarray]) -> list[np.ndarray]:
    return [np.clip(f, 0, 255).astype(np.uint8) for f in frames]


def test_still_scenery_with_edges_and_no_glyphs_is_not_osd() -> None:
    """A drone sitting on a desk: a still, detailed picture holds no OSD by itself."""
    still = _scene(1)[0]
    still[100:130, 150:210] = np.where((np.arange(60) // 6) % 2, 40, 140)  # hard edges
    assert not detect_osd(_u8([still + 0.0 for _ in range(12)])).any()


def test_a_glyph_is_its_strokes_and_outline_not_its_box() -> None:
    mask = detect_osd(_u8([_glyphs(f) for f in _scene(12)]))
    strokes = _strokes()
    assert mask[strokes].all(), "a stroke pixel is not in the mask"
    near = cv2.dilate(strokes.astype(np.uint8), np.ones((2 * OSD_GROW + 5,) * 2)) > 0
    assert not (mask & ~near).any(), "the mask reaches beyond the strokes' outline"
    ys, xs = np.nonzero(strokes)
    gap = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1][:, 40:-40]
    assert not gap.any(), "the space between elements on a line was filled"


def test_a_glyph_over_still_scenery_keeps_only_the_element() -> None:
    """Text over a still desk: the desk's edges away from the text are not OSD."""
    still = _scene(1)[0]
    still[120:200, 20:300] = np.where((np.arange(280) // 6) % 2, 40, 140)
    mask = detect_osd(_u8([_glyphs(still) for _ in range(12)]))
    assert mask[_strokes()].all()
    assert not mask[130:200, :].any(), "still scenery below the text became OSD"


def test_alpha_is_one_on_the_mask_and_fades_out_within_the_feather() -> None:
    osd = np.zeros((40, 40), bool)
    osd[15:25, 15:25] = True
    a = osd_alpha(osd)
    assert (a[osd] == 1.0).all()
    assert 0.0 < a[20, 25] < 1.0 and a[20, 25] > a[20, 27]  # just outside: partly kept
    assert a[20, 24 + OSD_FEATHER] > 0.0
    assert (a[20, 25 + OSD_FEATHER :] == 0.0).all()
    assert not osd_alpha(np.zeros((8, 8), bool)).any()


def _digit(frame: np.ndarray, x: int, y: int) -> None:
    frame[y : y + 22, x : x + 18] = 10
    frame[y + 3 : y + 19, x + 3 : x + 15] = 220
    frame[y + 8 : y + 14, x + 7 : x + 11] = 10


def _row(frame: np.ndarray, y: int, xs: range) -> None:
    for x in xs:
        _digit(frame, x, y)


def _big_scene(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    return [np.full((720, 1196), 90.0) + rng.normal(0, 4, (720, 1196)) for _ in range(n)]


def test_rows_of_readouts_close_together_are_all_kept() -> None:
    """Joined, they are larger than one element may be (a real flight's link readouts)."""
    frames = _big_scene(12)
    rows = (230, 256, 282, 308)
    for f in frames:
        for y in rows:
            _row(f, y, range(40, 440, 24))
    mask = detect_osd(_u8(frames))
    for y in rows:
        assert mask[y + 5, 45:435:24].all(), f"the row at {y} is not in the mask"


def test_a_bright_picture_edge_does_not_hide_the_text_beside_it() -> None:
    """Edge and text join into one area larger than an element may be."""
    frames = _big_scene(12)
    for f in frames:
        f[8:14] = 10
        f[10:12] = 230
        _row(f, 14, range(500, 700, 28))
    mask = detect_osd(_u8(frames))
    assert mask[19, 505:700:28].all()
    assert not mask[10, :400].any(), "the picture's edge became OSD"


def test_a_decimal_point_between_digits_is_kept_and_a_speck_elsewhere_is_not() -> None:
    frames = _big_scene(12)
    for f in frames:
        _digit(f, 900, 230)
        _digit(f, 980, 230)
        for y, x in ((244, 944), (244, 1030), (500, 400)):
            f[y - 3 : y + 6, x - 3 : x + 11] = 10
            f[y : y + 3, x : x + 8] = 220
    mask = detect_osd(_u8(frames))
    assert mask[244:247, 944:952].all(), "the decimal point is not in the mask"
    assert not mask[235:255, 1020:1045].any(), "a speck beside the digits became OSD"
    assert not mask[490:512, 390:415].any(), "a lone speck became OSD"


def test_close_set_text_and_a_horizon_bar_are_kept() -> None:
    """Long unbroken lines of strokes are OSD too when they are no larger than an element."""
    frames = _big_scene(12)
    for f in frames:
        _row(f, 230, range(40, 200, 20))
        f[397:407, 497:627] = 10
        f[400:404, 500:624] = 220
    mask = detect_osd(_u8(frames))
    assert mask[235, 45:200:20].all()
    assert mask[401:403, 500:624].all()


def _still_scene(n: int, height: int = 300, width: int = 600) -> list[np.ndarray]:
    """A still, high-contrast pattern: bright patches on dark, evenly spread."""
    still = np.full((720, 1196), 40.0)
    for y in range(340, 340 + height, 13):
        for x in range(300, 300 + width, 20):
            still[y : y + 4, x : x + 10] = 220
    rng = np.random.default_rng(5)
    return [still + rng.normal(0, 2, still.shape) for _ in range(n)]


@pytest.mark.parametrize(("height", "width"), [(300, 600), (180, 280)])
def test_large_still_bright_scenery_is_not_osd(height: int, width: int) -> None:
    assert not detect_osd(_u8(_still_scene(12, height, width))).any()


def test_osd_over_large_still_bright_scenery_is_kept_without_the_scenery() -> None:
    frames = _still_scene(12)
    for f in frames:
        _row(f, 230, range(40, 320, 28))
    mask = detect_osd(_u8(frames))
    assert mask[235, 45:320:28].all()
    assert not mask[330:650, 280:920].any(), "scenery became OSD"
