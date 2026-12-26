"""Where the picture is: the 4:3 area inside the DVR's black bars, and the burned-in OSD.

Adapted from FPVEdit's ``picture.py`` (same author, MIT). Both are estimated from frames
spread over the recording. The OSD mask covers each OSD element's strokes (every stroke
seen in any sample, so digits that change are covered too) and their outline, not its box.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from anahd.media import Crop, Plane

BoolMask = NDArray[np.bool_]

MIN_FRAMES = 6
SCREEN_LINES = 1080  # a recording of the goggles' own screen, not of the analog signal
# Where such a screen shows a 4:3 picture, as shares of its height: full height, or
# 1280x960 on 1920x1080 (Tinkerglass's "Native 2x").
SCREEN_PICTURES = (1.0, 960 / 1080)
BAR_LIT = 12  # a pixel brighter than this shows something, not a black bar
BAR_FRAMES = 0.05  # a bar's pixel may be lit in this share of the frames (a menu opened)
MIN_BAR_ROWS = 0.25  # of the rows are black in the bar beside a lit picture
BESIDE = 64  # px: how much of the picture beside a bar is looked at
FILLED = 0.97  # of the picture's place holds picture
OSD_GROW = 4  # px around the OSD's strokes: their dark outline and halo
OSD_FEATHER = 4  # px outside the OSD over which cleaning fades in
POINT_GAP = 45  # px between a decimal point and the digits beside it
MIN_POINT = 6  # px: a decimal point's strokes
LONG_LINE = 61  # px: longer than any glyph's straight stroke
EDGE = 16  # px from the border where the picture's bright edge can be
ROWS_LIMIT = 2  # rows of readouts close together: at most this many times an element's limit
TEXT_ROW = (10, 45)  # px: the height of a line of OSD strokes
TEXT_SHARE = 0.7  # of a block's strokes are in such lines
OSD_SHOWN_REACH = 24  # px: a stroke shown this close counts its whole element as shown


@dataclass(frozen=True)
class PictureConfig:
    # A column/row belongs to the picture if, in most frames, it is clearly brighter than
    # the bars or carries noise (analog video is never perfectly flat).
    level_above_black: float = 8.0
    noise_std: float = 2.0
    min_active_fraction: float = 0.5
    edge_inset_fraction: float = 0.0  # keep the whole picture; bars are snapped below
    # OSD glyphs: bright strokes with a dark outline, present in many sampled frames.
    # Tuned on the BoxPro+ DVR test set (2026-10-17): catches whole OSD lines, not fragments.
    glyph_level: int = 160
    glyph_outline: int = 70
    glyph_presence: float = 0.08
    # Other burned-in overlays (logos, crosshair): unchanging and detailed.
    static_stability: float = 0.8
    static_change: int = 10
    static_edge: int = 25
    max_overlay_box: float = 0.03  # larger static regions are scenery (props, frame arms)
    min_overlay_pixels: int = 30
    # A frame with no picture in it (a black frame, rolling grey noise, a static screen)
    # says nothing about where the picture is: its coarse brightness barely varies, while
    # a real picture, even with bars, varies a lot.
    picture_spread: float = 12.0


def detect_crop(frames: list[Plane], config: PictureConfig | None = None) -> Crop:
    """Bounding box of the picture inside black bars (even offsets); the whole frame if unsure."""
    config = config or PictureConfig()
    height, width = frames[0].shape
    whole = Crop(0, 0, width, height)
    if len(frames) < 2:
        return whole
    frames = picture_frames(frames, config)
    screen = _screen_picture(frames, config)
    return screen or _lit_area(frames, config) or whole


def _lit_area(frames: list[Plane], config: PictureConfig) -> Crop | None:
    """The box around everything that is not a black bar; None if unsure."""
    height, width = frames[0].shape
    stack = np.stack(frames).astype(np.float32)
    columns = _active_profile(stack, axis=1, config=config)
    rows = _active_profile(stack, axis=2, config=config)
    xs, ys = np.flatnonzero(columns), np.flatnonzero(rows)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = _inset(int(xs[0]), int(xs[-1]) + 1, width, config)
    y0, y1 = _inset(int(ys[0]), int(ys[-1]) + 1, height, config)
    if (
        x1 - x0 < config.min_active_fraction * width
        or y1 - y0 < config.min_active_fraction * height
    ):
        return None
    return Crop(x0, y0, x1 - x0, y1 - y0)


def _screen_picture(frames: list[Plane], config: PictureConfig) -> Crop | None:
    """The 4:3 picture in a 1080-line recording of the goggles' screen, whose black side
    bars can hold the goggles' own text (recording time, channel, battery): text would
    count as picture in :func:`_lit_area`. None when the picture is not 4:3 between bars."""
    height, width = frames[0].shape
    if (width, height) != (SCREEN_LINES * 16 // 9, SCREEN_LINES):
        return None
    lit = np.mean([f > BAR_LIT for f in frames], axis=0, dtype=np.float32)
    for share in SCREEN_PICTURES:
        h = round(height * share)
        w = h * 4 // 3
        x, y = (width - w) // 2, (height - h) // 2
        # Text leaves most of a bar's rows black right beside a lit picture. A picture that
        # goes on past 4:3 does not, not even one with a black sky: that is dark on both sides.
        if not all(
            ((bar <= BAR_FRAMES).all(axis=1) & (beside.mean(axis=1) > 0.5)).mean() >= MIN_BAR_ROWS
            for bar, beside in (
                (lit[:, : x - EDGE], lit[:, x + EDGE : x + EDGE + BESIDE]),
                (lit[:, x + w + EDGE :], lit[:, x + w - EDGE - BESIDE : x + w - EDGE]),
            )
        ):
            continue
        inside = _lit_area([f[y : y + h, x : x + w] for f in frames], config)
        if inside and inside.width >= FILLED * w and inside.height >= FILLED * h:
            return Crop(x + inside.x, y + inside.y, inside.width, inside.height)
    return None


def picture_frames(frames: list[Plane], config: PictureConfig | None = None) -> list[Plane]:
    """The frames that hold a picture: not black, not static or noise screens. Those would
    outvote the picture when a recording spends most of its time in breakup. If fewer than
    two remain, every frame is returned (nothing reliable to go on)."""
    config = config or PictureConfig()
    kept = [
        f
        for f in frames
        if cv2.resize(f, (40, 22), interpolation=cv2.INTER_AREA).std() >= config.picture_spread
    ]
    return kept if len(kept) >= 2 else frames


def _active_profile(stack: NDArray[np.float32], *, axis: int, config: PictureConfig) -> BoolMask:
    means = stack.mean(axis=axis)
    noise = stack.std(axis=axis)
    black = float(np.median(np.percentile(means, 1, axis=1)))
    lit = (means > black + config.level_above_black) | (noise > config.noise_std)
    return np.asarray(lit.mean(axis=0) >= 0.5)


def _inset(start: int, end: int, size: int, config: PictureConfig) -> tuple[int, int]:
    """Skip the soft edge next to a bar; keep offsets and sizes even for 4:2:0."""
    inset = max(1, round(config.edge_inset_fraction * size))
    if start > 0:
        start += inset
    if end < size:
        end -= inset
    start += start % 2
    end -= (end - start) % 2
    return start, max(start + 2, end)


def _osd_elements(glyphs: BoolMask, config: PictureConfig) -> BoolMask:
    """The areas of the OSD elements in ``glyphs`` (pixels that often are OSD strokes): each
    element's strokes joined. Large areas are scenery, tiny ones chance."""
    limit = config.max_overlay_box
    found, large = _join(glyphs, (25, 15), limit, config)
    # Text can be joined to the picture's bright edge: judge such an area without the edge.
    rest = glyphs & large & ~_edge_lines(glyphs & large)
    more, large = _join(rest, (25, 15), limit, config)
    found |= more
    # Rows of readouts close together are a little over the limit: judge those row by row, if
    # they are rows of text. Anything larger is scenery, whatever its rows look like.
    rows, _ = _join(rest & large, (25, 15), ROWS_LIMIT * limit, config)
    more, _ = _join(rest & rows, (25, 3), limit, config)
    found |= more & _text_blocks(rest & rows, rows, more)
    return found | _points(glyphs & ~found, found, config)


def _text_blocks(glyphs: BoolMask, blocks: BoolMask, rows: BoolMask) -> BoolMask:
    """The ``blocks`` whose strokes are mostly in ``rows`` as tall as a line of text."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(rows.astype(np.uint8), connectivity=8)
    height = stats[:, cv2.CC_STAT_HEIGHT]
    tall = (height >= TEXT_ROW[0]) & (height <= TEXT_ROW[1])
    tall[0] = False
    count, block, _, _ = cv2.connectedComponentsWithStats(blocks.astype(np.uint8), connectivity=8)
    strokes = np.bincount(block[glyphs].astype(np.intp), minlength=count)
    text = np.bincount(block[glyphs & tall[labels]].astype(np.intp), minlength=count)
    is_text = text >= TEXT_SHARE * np.maximum(strokes, 1)
    is_text[0] = False
    return np.asarray(is_text[block], dtype=bool)


def _points(glyphs: BoolMask, found: BoolMask, config: PictureConfig) -> BoolMask:
    """Decimal points: too small to count by themselves, but they stand between two digits."""
    count, labels, _, _ = cv2.connectedComponentsWithStats(
        _joined(glyphs, (5, 3)).astype(np.uint8), connectivity=8
    )
    row = np.ones((1, POINT_GAP + 1), np.uint8)
    solid = found.astype(np.uint8)
    between = (cv2.dilate(solid, row, anchor=(0, 0)) > 0) & (
        cv2.dilate(solid, row, anchor=(POINT_GAP, 0)) > 0
    )
    strokes = np.bincount(labels[glyphs].astype(np.intp), minlength=count)
    inside = np.bincount(labels[glyphs & between].astype(np.intp), minlength=count)
    point = (strokes >= MIN_POINT) & (strokes < config.min_overlay_pixels) & (inside == strokes)
    point[0] = False
    return np.asarray(point[labels], dtype=bool)


def _edge_lines(glyphs: BoolMask) -> BoolMask:
    """The picture's bright edge: straight lines at the border, longer than a glyph's stroke."""
    mask = glyphs.astype(np.uint8)
    lines: Plane = np.zeros_like(mask)
    for size, gap in (((LONG_LINE, 1), (9, 1)), ((1, LONG_LINE), (1, 9))):
        # Closed first, for a line with gaps. Nothing outside the picture counts as line.
        closed = _joined(glyphs, gap).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
        line = cv2.morphologyEx(
            closed, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        lines = np.maximum(lines, line)
    lines[EDGE:-EDGE, EDGE:-EDGE] = 0
    return np.asarray(lines, dtype=bool)


def _joined(glyphs: BoolMask, gap: tuple[int, int]) -> BoolMask:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, gap)
    return np.asarray(cv2.morphologyEx(glyphs.astype(np.uint8), cv2.MORPH_CLOSE, kernel), bool)


def _join(
    glyphs: BoolMask, gap: tuple[int, int], limit: float, config: PictureConfig
) -> tuple[BoolMask, BoolMask]:
    """The areas strokes form when joined over ``gap``: those whose box is at most ``limit``
    of the picture, and the larger ones."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        _joined(glyphs, gap).astype(np.uint8), connectivity=8
    )
    strokes = np.bincount(labels[glyphs].astype(np.intp), minlength=count)
    boxes = stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT]
    enough = strokes >= config.min_overlay_pixels
    fits = boxes <= limit * glyphs.size
    enough[0] = False
    return (enough & fits)[labels], (enough & ~fits)[labels]


def detect_osd(frames: list[Plane], config: PictureConfig | None = None) -> BoolMask:
    """Mask of burned-in overlay pixels at the frames' size (all False if unsure)."""
    config = config or PictureConfig()
    shape = frames[0].shape
    if len(frames) < MIN_FRAMES:
        return np.zeros(shape, dtype=bool)
    stack = np.stack(frames)
    kernel = np.ones((3, 3), np.uint8)
    glyphs = np.zeros(shape, dtype=np.float64)
    for frame in stack:
        darkest_nearby = np.asarray(cv2.erode(frame, np.ones((5, 5), np.uint8)), dtype=np.int16)
        bright = frame >= config.glyph_level
        outlined = darkest_nearby < frame.astype(np.int16) - config.glyph_outline
        glyphs += bright & outlined
    glyph_mask = glyphs / len(stack) >= config.glyph_presence

    changes = np.abs(np.diff(stack.astype(np.int16), axis=0))
    stable = (changes < config.static_change).mean(axis=0) >= config.static_stability
    median = np.median(stack, axis=0).astype(np.uint8)
    edges = np.asarray(cv2.morphologyEx(median, cv2.MORPH_GRADIENT, kernel)) > config.static_edge

    # An OSD element is where glyphs are: the OSD font draws every element (digits, icons,
    # crosshair, horizon) as bright strokes with a dark outline.
    element = _osd_elements(glyph_mask, config)
    # Only the element's own pixels, never its box: a box of untouched noise in a cleaned
    # picture shows. A stroke seen in any sample counts (digits change), and so does what
    # holds still with an edge in the element (outlines, icons); grown to take in
    # the outline and halo.
    mask = ((glyphs > 0) | (stable & edges)) & element
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OSD_GROW + 1, 2 * OSD_GROW + 1))
    return np.asarray(cv2.dilate(mask.astype(np.uint8), grow), dtype=bool)


def detect_osd_regions(frames: list[Plane], config: PictureConfig | None = None) -> BoolMask:
    """Where burned-in overlays may be, at the frames' size (all False if unsure): each
    element's whole box, and still detailed areas (which may be scenery). What the cleaning
    leaves out when judging the picture (breakup, motion, levels), never what it leaves
    uncleaned: that is ``detect_osd``."""
    config = config or PictureConfig()
    shape = frames[0].shape
    if len(frames) < MIN_FRAMES:
        return np.zeros(shape, dtype=bool)
    stack = np.stack(frames)
    kernel = np.ones((3, 3), np.uint8)
    glyphs = np.zeros(shape, dtype=np.float64)
    for frame in stack:
        darkest_nearby = np.asarray(cv2.erode(frame, np.ones((5, 5), np.uint8)), dtype=np.int16)
        bright = frame >= config.glyph_level
        outlined = darkest_nearby < frame.astype(np.int16) - config.glyph_outline
        glyphs += bright & outlined
    glyph_mask = glyphs / len(stack) >= config.glyph_presence

    changes = np.abs(np.diff(stack.astype(np.int16), axis=0))
    stable = (changes < config.static_change).mean(axis=0) >= config.static_stability
    median = np.median(stack, axis=0).astype(np.uint8)
    edges = np.asarray(cv2.morphologyEx(median, cv2.MORPH_GRADIENT, kernel)) > config.static_edge
    mask = (glyph_mask | (stable & edges)).astype(np.uint8)

    # Join each element's strokes and cover its whole box; large static regions are scenery.
    mask = np.asarray(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15)))
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filled = np.zeros_like(mask)
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if w * h <= config.max_overlay_box * mask.size and area >= config.min_overlay_pixels:
            filled[y : y + h, x : x + w] = 1
    grown = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return np.asarray(grown, dtype=bool)


def osd_boxes(osd: BoolMask) -> BoolMask:
    """Each OSD element's whole box (its strokes joined, a margin around them): what to
    leave out when judging the picture itself, never what to leave uncleaned (a box of
    untouched noise shows)."""
    joined = np.asarray(
        cv2.morphologyEx(
            osd.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15)),
        )
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = np.zeros_like(joined)
    for x, y, w, h, _ in stats[1:]:
        boxes[y : y + h, x : x + w] = 1
    grown = cv2.dilate(boxes, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return np.asarray(grown, dtype=bool)


def osd_alpha(osd: BoolMask) -> NDArray[np.float32]:
    """How much of each pixel is OSD: 1 on the mask, falling to 0 over ``OSD_FEATHER`` px
    outside it, so the switch between the untouched OSD and the cleaned picture is soft and
    no OSD pixel is ever partly cleaned."""
    if not osd.any():
        return np.zeros(osd.shape, np.float32)
    outside = cv2.distanceTransform((~osd).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(1.0 - outside / (OSD_FEATHER + 1), 0.0, 1.0).astype(np.float32)


STANDARD_ASPECTS = (4 / 3, 16 / 9)
ASPECT_SNAP = 0.03  # a detected picture within 3 % of a standard shape is that shape


SD_SIZES = ((720, 480), (704, 480), (720, 576), (704, 576))  # analog SD storage


WIDE_BLANKING = 0.9  # a 16:9 DVR frame's picture is at least this share of its width


def _is_wide_dvr_frame(crop: Crop, sar: float, frame: tuple[int, int] | None) -> bool:
    """A 16:9 DVR frame whose picture is cropped a little at the sides: the DVR samples the
    analog line's blanking (about 40 px each side of 1280), but the camera's picture fills
    the active line and the goggles show it as 16:9."""
    if frame is None or sar != 1.0:
        return False
    fw, fh = frame
    return (
        abs(fw / fh / (16 / 9) - 1.0) <= ASPECT_SNAP
        and crop.height == fh
        and crop.width >= WIDE_BLANKING * fw
    )


def output_size(
    crop: Crop, height: int = 1440, sar: float = 1.0, frame: tuple[int, int] | None = None
) -> tuple[int, int]:
    """The picture's own shape at ``height`` lines: 4:3 -> 1920x1440, 16:9 -> 2560x1440.

    The shape is the one shown, not the one stored: ``sar`` is the file's pixel shape. SD
    DVRs store a 4:3 picture in 720x480 (NTSC) or 720x576 (PAL) and do not always say so;
    a ``frame`` of such a size with square pixels is taken as 4:3.
    """
    aspect = crop.width * sar / crop.height
    if sar == 1.0 and frame in SD_SIZES:
        aspect *= (4 / 3) / (frame[0] / frame[1])
    if _is_wide_dvr_frame(crop, sar, frame):
        aspect = 16 / 9
    for standard in STANDARD_ASPECTS:
        if abs(aspect / standard - 1.0) <= ASPECT_SNAP:
            aspect = standard
    width = round(height * aspect / 2) * 2
    return width, height
