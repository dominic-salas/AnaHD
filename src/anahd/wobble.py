"""Take the wobble ("jello") and small shakes out, from the video alone.

The camera reads a picture line by line, so while the quad vibrates each line is taken from
a slightly different place: straight walls bend, and bend differently in the next frame. One
shift and roll per frame (``anahd.steady``) cannot undo that. Here the motion between frames
is measured per row: tracked scene features, away from the OSD and anything fixed to the
quad, are fitted with a shift, a slope and a curve along the row (a wide lens moves the sides of
a picture differently from its middle) at each of ``KNOTS`` heights. Each row's path over
time is smoothed over a few frames and the row is moved onto the smooth path.

Only fast shaking is taken out. What decides whether a frame is a trick is its motion with
the shaking averaged away, so vibration does not switch the correction off, and a flip, a
roll or a hard turn still fades it to zero. The picture is not zoomed: its border is held.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from anahd.media import Plane
from anahd.steady import BoolMask, _ramp, _smooth, _window_min

F64 = NDArray[np.float64]
KNOTS = 40  # heights the motion is measured at; vibration bends a picture 2-3 times over
TERMS = 3  # along a row, with s from -1 (left edge) to 1: constant, s, s*s - 1/3
CONTRAST = 3.0  # how far local contrast may be raised before features are looked for
FIXED_OUTLINE = 0.55  # share of samples' outlines that agree (scene 0.2-0.3, a duct 0.8+)
FADE_SIGMA = 1.5  # frames: how softly the correction fades out and in around a trick
BORDER_MOST = 0.03  # of the height or width: a black border is no wider than this
BORDER_BLACK = 64  # of 255: a border is no brighter
BORDER_FLAT = 12  # of 255: nor does it vary more, along it or towards its edge
BORDER_STEP = 3  # source pixels from black to picture
BORDER_EASE = 0.05  # of the width: from no correction at the border to all of it


@dataclass(frozen=True)
class WobbleConfig:
    features: int = 1000
    max_round_trip: float = 0.4  # px at the measuring size: tracked there and back
    min_features: int = 60
    # How strongly neighbouring rows are held together, for each of the TERMS. With fewer
    # than ``plenty`` features (breakup, flat ground) they are held much more strongly.
    hold: tuple[float, float, float] = (0.02, 0.1, 1.0)
    plenty: int = 700
    smooth_sigma: float = 2.0  # frames
    max_shift: float = 0.02  # of the picture width, for any pixel
    max_turn: float = 0.45  # degrees the picture as a whole may be turned, whatever it does
    # Motion with the shaking averaged away. Full correction below calm, none above busy.
    average_sigma: float = 2.0
    calm_shift: float = 0.03  # of the width per frame
    busy_shift: float = 0.07
    calm_angle: float = 2.0  # degrees per frame (120 deg/s at 60 fps)
    busy_angle: float = 3.0
    reach: int = 3  # frames around a trick that are left alone too


@dataclass(frozen=True)
class RowSteps:
    """Motion from the previous frame to each one, in source pixels. ``move[i, k, a, t]`` at
    knot ``k``: axis ``a`` (0 right, 1 down), term ``t`` along the row (see ``TERMS``)."""

    move: F64  # (N, KNOTS, 2, TERMS)
    ok: BoolMask  # (N,) measured; the first frame has no predecessor


@dataclass(frozen=True)
class RowPlan:
    """Per-frame correction in the units of :class:`RowSteps`."""

    move: F64  # (N, KNOTS, 2, TERMS)
    strength: F64  # 0..1 per frame, for reports

    def part(self, frames: slice) -> RowPlan:
        return RowPlan(self.move[frames], self.strength[frames])


def knot_heights(height: int) -> F64:
    """Row (pixel centres at +0.5) of each knot."""
    return (np.arange(KNOTS) + 0.5) * height / KNOTS


def _track(prev: Plane, cur: Plane, mask: Plane, cfg: WobbleConfig) -> tuple[F64, F64] | None:
    pts = cv2.goodFeaturesToTrack(
        prev, maxCorners=cfg.features, qualityLevel=0.005, minDistance=5, mask=mask
    )
    if pts is None or len(pts) < cfg.min_features:
        return None
    win = (15, 15)
    there, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=win)  # type: ignore[call-overload]
    back, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, there, None, winSize=win)  # type: ignore[call-overload]
    off = np.abs(back - pts).reshape(-1, 2).max(axis=1)
    good = (s1.ravel() == 1) & (s2.ravel() == 1) & (off < cfg.max_round_trip)
    if int(good.sum()) < cfg.min_features:
        return None
    a = pts[good].reshape(-1, 2).astype(np.float64)
    return a, there[good].reshape(-1, 2).astype(np.float64) - a


def fit_rows(at: F64, moved: F64, size: tuple[int, int], cfg: WobbleConfig) -> F64:
    """Shift, slope and curve at each knot, (KNOTS, 2, TERMS), from features ``at`` (x, y)
    that ``moved`` by (dx, dy).
    Robust to features that go their own way; rows without features follow their
    neighbours."""
    w, h = size
    n = len(at)
    pos = np.clip(at[:, 1] / h * KNOTS - 0.5, 0, KNOTS - 1.001)
    k = pos.astype(int)
    frac = pos - k
    hat = np.zeros((n, KNOTS))
    hat[np.arange(n), k] = 1 - frac
    hat[np.arange(n), k + 1] = frac
    side = (at[:, 0] - w / 2) / (w / 2)
    basis = np.hstack([hat, hat * side[:, None], hat * (side * side - 1 / 3)[:, None]])
    scale = 0.5 * n / KNOTS * max(1.0, cfg.plenty / n) ** 4
    hold = 1e-6 * np.eye(TERMS * KNOTS)
    for t, order in enumerate((2, 1, 1)):  # the shift may lean, the others stay alike
        differ = np.diff(np.eye(KNOTS), order, axis=0)
        part = slice(t * KNOTS, (t + 1) * KNOTS)
        hold[part, part] += scale * cfg.hold[t] * differ.T @ differ
    out = np.zeros((KNOTS, 2, TERMS))
    for axis in (0, 1):
        z = moved[:, axis]
        weight = (np.abs(z - np.median(z)) < 0.12 * w).astype(np.float64)
        fit = np.zeros(TERMS * KNOTS)
        for _ in range(5):
            fit = np.linalg.solve(
                basis.T @ (weight[:, None] * basis) + hold, basis.T @ (weight * z)
            )
            left = np.abs(z - basis @ fit)
            spread = max(1.48 * float(np.median(left)), 0.5)
            weight = 1.0 / (1.0 + (left / (2 * spread)) ** 4)
        out[:, axis] = fit.reshape(TERMS, KNOTS).T
    return out


def measure(
    frames: Iterable[Plane], ignore: BoolMask, cfg: WobbleConfig | None = None, scale: float = 0.5
) -> RowSteps:
    """Row motion between consecutive frames."""
    return _steps(list(follow(frames, ignore, cfg, scale)))


def _steps(moves: list[F64 | None]) -> RowSteps:
    none = np.zeros((KNOTS, 2, TERMS))
    move = np.array([none if m is None else m for m in moves]).reshape(-1, KNOTS, 2, TERMS)
    return RowSteps(move, np.array([m is not None for m in moves], dtype=bool))


def follow(
    frames: Iterable[Plane], ignore: BoolMask, cfg: WobbleConfig | None = None, scale: float = 0.5
) -> Iterator[F64 | None]:
    """Each frame's row motion since the one before (None: not measured), as the frames
    come in; pairs are measured side by side."""
    cfg = cfg or WobbleConfig()
    h, w = ignore.shape
    size = (round(w * scale), round(h * scale))
    small = cv2.resize(ignore.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    grown = cv2.dilate(small, np.ones((5, 5), np.uint8))
    mask = np.asarray((grown == 0).astype(np.uint8) * 255, dtype=np.uint8)

    def shrink(y: Plane) -> Plane:
        out = cv2.resize(y, size, interpolation=cv2.INTER_AREA) if scale != 1 else y
        # Local contrast evened out, so plain grass gives as much to follow as a building.
        out = cv2.createCLAHE(CONTRAST, (12, 9)).apply(out)
        return np.asarray(cv2.GaussianBlur(out, (0, 0), 0.8), dtype=np.uint8)

    def pair(a: Future[Plane], b: Future[Plane]) -> F64 | None:
        found = _track(a.result(), b.result(), mask, cfg)
        if found is None:
            return None
        return np.asarray(fit_rows(found[0], found[1], size, cfg) / scale, dtype=np.float64)

    workers = max(2, min(8, (os.cpu_count() or 4) // 2))
    # Two pools: a pair waits for its frames, so it must not hold the threads they need.
    with ThreadPoolExecutor(2) as shrinkers, ThreadPoolExecutor(workers) as pool:
        waiting: deque[Future[F64 | None]] = deque()

        def landed(keep: int) -> Iterator[F64 | None]:
            while len(waiting) > keep:
                yield waiting.popleft().result()

        prev: Future[Plane] | None = None
        for y in frames:
            cur = shrinkers.submit(shrink, y)
            if prev is None:
                yield None
            else:
                waiting.append(pool.submit(pair, prev, cur))
                yield from landed(3 * workers)
            prev = cur
        yield from landed(0)


def plan(steps: RowSteps, width: int, cfg: WobbleConfig | None = None) -> RowPlan:
    """Corrections that move every row onto its smoothed path, faded out for tricks."""
    cfg = cfg or WobbleConfig()
    n = len(steps.move)
    if n == 0:
        return RowPlan(np.zeros((0, KNOTS, 2, TERMS)), np.zeros(0))
    ok = steps.ok.astype(np.float64)
    ok[0] = 1.0  # the path's origin
    mean = steps.move.mean(axis=1)  # over the rows
    slow = _over_time(
        np.stack([mean[:, 0, 0], mean[:, 1, 0], mean[:, 1, 1]], axis=1), cfg.average_sigma
    )
    shift = np.hypot(slow[:, 0], slow[:, 1]) / width
    angle = np.degrees(np.abs(slow[:, 2])) / (width / 2)
    calm = np.minimum(
        _ramp(shift, cfg.calm_shift, cfg.busy_shift), _ramp(angle, cfg.calm_angle, cfg.busy_angle)
    )
    trusted = _window_min(calm * ok, cfg.reach)
    strength = np.minimum(np.clip(_smooth(trusted, FADE_SIGMA), 0.0, 1.0), trusted)

    path = np.cumsum(steps.move, axis=0)
    # Smoothing twice over (2S - SS) follows a real turn's start and end closely: a plain
    # average would cut those corners.
    once = _over_time(path, cfg.smooth_sigma)
    move = 2 * once - _over_time(once, cfg.smooth_sigma) - path
    move *= strength[:, None, None, None]
    # No pixel moves further than max_shift, and the picture never turns more than max_turn.
    limit = cfg.max_shift * width
    furthest = np.abs(move).sum(axis=3, keepdims=True)
    move *= np.minimum(1.0, limit / np.maximum(furthest, 1e-9))
    turn = move[:, :, 1, 1].mean(axis=1)
    most = np.radians(cfg.max_turn) * width / 2
    move[:, :, 1, 1] += (np.clip(turn, -most, most) - turn)[:, None]
    return RowPlan(move, strength)


def plan_ahead(
    moves: Iterable[F64 | None], width: int, cfg: WobbleConfig | None = None, block: int = 32
) -> Iterator[RowPlan]:
    """:func:`plan` in blocks of frames while the motion is still being measured, so a clip
    can be cleaned meanwhile. A frame's correction depends only on the ``reach`` frames either
    side of it, so the blocks together are the whole clip's plan."""
    cfg = cfg or WobbleConfig()
    path = 2 * round(3 * cfg.smooth_sigma)
    fade = round(3 * cfg.average_sigma) + cfg.reach + round(3 * FADE_SIGMA)
    reach = max(path, fade) + 1
    held: list[F64 | None] = []  # from ``reach`` frames before the next one to plan
    before = 0  # how many of them are planned already

    def take(count: int) -> RowPlan:
        nonlocal held, before
        part = plan(_steps(held), width, cfg).part(slice(before, before + count))
        drop = max(0, before + count - reach)
        held, before = held[drop:], before + count - drop
        return part

    for m in moves:
        held.append(m)
        if len(held) - before == block + reach:
            yield take(block)
    if len(held) > before:
        yield take(len(held) - before)


def _over_time(x: F64, sigma: float) -> F64:
    """Every column of ``x`` (frames first) smoothed over the frames."""
    flat = x.reshape(len(x), -1)
    out = np.stack([_smooth(c, sigma) for c in flat.T], axis=1)
    return np.asarray(out.reshape(x.shape), dtype=np.float64)


def loose_picture(samples: list[Plane], osd: BoolMask) -> NDArray[np.float32]:
    """0..1: how far each pixel may follow its row's correction. 0 at the picture's border and
    on a black border the recording has inside it, so no edge ever shows, and on parts of the
    quad in view (prop guards, frame arms), which shake with the camera and so stand still in
    the recording; 1 on the scene. In between the correction eases off, so nothing is drawn
    twice.

    A fixed part's outline points the same way in every sample whatever the light does; the
    scene's outlines come and go."""
    h, w = osd.shape
    small = (max(8, w // 4), max(8, h // 4))
    along = np.zeros((small[1], small[0], 2), np.float32)
    for y in samples:
        s = cv2.resize(y, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        s = np.asarray(cv2.GaussianBlur(s, (0, 0), 1.5), dtype=np.float32)
        gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
        along += np.dstack([gx, gy]) / (np.hypot(gx, gy) + 2.0)[..., None]
    same = np.hypot(along[..., 0], along[..., 1]) / max(1, len(samples))
    text = cv2.resize(osd.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
    same[cv2.dilate(text, np.ones((7, 7), np.uint8)) > 0] = 0.0  # the OSD is kept apart
    outline = (same > FIXED_OUTLINE).astype(np.uint8)
    # The border is held below in any case; without it the parts stand on their own.
    rim = max(2, round(small[1] / 60))
    inside = np.zeros_like(outline)
    inside[rim:-rim, rim:-rim] = outline[rim:-rim, rim:-rim]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inside)
    keep = np.zeros(count, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] > 0.0005 * small[0] * small[1]
    grown = cv2.dilate(keep[labels], np.ones((5, 5), np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(grown, (0, 0), 0.012 * small[0])
    held = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
    ease = BORDER_EASE * w
    top, bottom, left, right = black_border(samples, osd)
    xs = np.minimum(np.arange(w) - left, np.arange(w)[::-1] - right) / ease
    ys = np.minimum(np.arange(h) - top, np.arange(h)[::-1] - bottom) / ease
    border = np.minimum(_ease(xs)[None, :], _ease(ys)[:, None])
    return np.asarray(np.clip(1.0 - 1.3 * held, 0.0, 1.0) * border, dtype=np.float32)


def black_border(samples: list[Plane], osd: BoolMask) -> tuple[int, int, int, int]:
    """Rows at the top and bottom and columns at the left and right that stay black, with the
    soft step to the picture; 0 where the picture reaches the edge. At most BORDER_MOST."""
    if not samples:
        return 0, 0, 0, 0
    some = np.stack(samples).astype(np.float32)
    seen = np.where(osd, np.nan, some)

    def lines(edge: NDArray[np.float32]) -> int:
        """``edge``: (samples, lines from the edge inwards, pixels). Middle values over the
        samples, so torn frames do not count; black itself is lifted in many recordings."""
        edge = edge[:, : round(BORDER_MOST * edge.shape[1])]
        low, mid, high = np.median(np.nanpercentile(edge, (10, 50, 90), axis=2), axis=1)
        if mid[0] > BORDER_BLACK or high[0] - low[0] > BORDER_FLAT:
            return 0
        picture = (np.abs(mid - mid[0]) > BORDER_FLAT) | (high - low > BORDER_FLAT)
        return (int(np.argmax(picture)) if picture.any() else len(picture)) + BORDER_STEP

    down, across = seen, seen.transpose(0, 2, 1)
    return lines(down), lines(down[:, ::-1]), lines(across), lines(across[:, ::-1])


def _ease(x: F64) -> F64:
    x = np.clip(x, 0.0, 1.0)
    return np.asarray(x * x * (3.0 - 2.0 * x), dtype=np.float64)
