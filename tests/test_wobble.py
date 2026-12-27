"""The wobble fix: bent and shaking rows are straightened, tricks and the OSD are left alone."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
import pytest

from anahd.steady import _smooth
from anahd.wobble import (
    BORDER_STEP,
    KNOTS,
    TERMS,
    RowPlan,
    RowSteps,
    WobbleConfig,
    _steps,
    agreement,
    black_border,
    fit_rows,
    fixed_parts,
    knot_heights,
    loose_picture,
    measure,
    not_scene,
    plan,
    plan_ahead,
)

W, H = 480, 360


def _scene(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene = np.full((H + 80, W + 80), 110, np.uint8)
    for _ in range(420):
        x, y = int(rng.integers(0, W + 80)), int(rng.integers(0, H + 80))
        size = (int(rng.integers(6, 26)), int(rng.integers(6, 26)))
        cv2.rectangle(scene, (x, y), (x + size[0], y + size[1]), int(rng.integers(20, 235)), -1)
    return np.asarray(cv2.GaussianBlur(scene, (0, 0), 1.0), dtype=np.uint8)


def _shake(i: int, rows: np.ndarray) -> np.ndarray:
    """Sideways place of each row in frame ``i``: a 110 Hz vibration seen by a camera that
    reads its lines one after the other over a 60th of a second."""
    return np.asarray(3.0 * np.sin(2 * np.pi * 110.0 * (i + rows / H) / 60.0), dtype=np.float64)


def _frame(scene: np.ndarray, i: int, pan: float = 1.5) -> np.ndarray:
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = _shake(i, np.arange(H)).astype(np.float32)[:, None]
    x = xs + 40 - dx + pan * (i - 20)
    out = cv2.remap(scene, x, ys + 40, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.asarray(out, dtype=np.uint8)


def test_vibration_that_bends_the_picture_is_measured_and_taken_out() -> None:
    n = 40
    scene = _scene()
    steps = measure((_frame(scene, i) for i in range(n)), np.zeros((H, W), bool), scale=1.0)
    p = plan(steps, W)
    knots = knot_heights(H)
    shaking = np.array([_shake(i, knots) for i in range(n)])
    inner, rows = slice(10, -10), slice(2, -2)  # full windows, away from the picture's ends
    # What is left over a slow drift, before and after, as a viewer sees it.
    fast = shaking - np.stack([_smooth(c, 2.0) for c in shaking.T], axis=1)
    before = float(np.std(fast[inner, rows]))
    after = float(np.std((fast + p.move[..., 0, 0])[inner, rows]))
    assert np.min(p.strength[inner]) == 1.0
    assert after < 0.35 * before, f"{before:.2f} px of wobble became {after:.2f} px"


def _roll(rate: float, n: int = 120) -> RowSteps:
    """A roll that takes 8 frames to reach ``rate`` degrees per second and holds it."""
    v = np.zeros(n)
    v[40:48], v[48:68], v[68:76] = np.linspace(0, 1, 8), 1.0, np.linspace(1, 0, 8)
    move = np.zeros((n, KNOTS, 2, TERMS))
    move[:, :, 1, 1] = (np.radians(v * rate / 60) * W / 2)[:, None]
    return RowSteps(move, np.arange(n) > 0)


@pytest.mark.parametrize("rate", [60.0, 120.0, 180.0, 300.0, 720.0])
def test_rolls_and_flips_are_not_damped(rate: float) -> None:
    p = plan(_roll(rate), W)
    off = np.degrees(np.abs(p.move[..., 1, 1]) / (W / 2))
    assert off.max() <= 0.5  # degrees, anywhere: the same limit the finished video is held to
    if rate >= 180:
        assert np.all(p.move[50:66] == 0.0)  # nothing at all once the trick is under way


def test_shaking_does_not_pass_for_a_trick() -> None:
    n = 80
    move = np.zeros((n, KNOTS, 2, TERMS))
    move[:, :, 1, 1] = (np.radians(2.0) * W / 2) * (-1.0) ** np.arange(n)[:, None]  # +-2 deg/frame
    p = plan(RowSteps(move, np.arange(n) > 0), W)
    assert np.min(p.strength[10:-10]) == 1.0


def test_unmeasured_frames_and_far_shifts_are_held_back() -> None:
    n = 60
    move = np.zeros((n, KNOTS, 2, TERMS))
    move[:, :, 0, 0] = 40.0 * (-1.0) ** np.arange(n)[:, None]
    ok = np.arange(n) != 30
    p = plan(RowSteps(move, ok), W)
    assert np.all(p.move[30] == 0.0)
    assert np.abs(p.move).max() <= WobbleConfig().max_shift * W + 1e-9


def test_nothing_to_measure_gives_no_correction() -> None:
    grey = np.full((H, W), 90, np.uint8)
    steps = measure([grey] * 5, np.zeros((H, W), bool))
    assert not steps.ok.any()
    assert np.all(plan(steps, W).move == 0.0)
    assert plan(measure([], np.zeros((H, W), bool)), W).move.shape == (0, KNOTS, 2, TERMS)


def test_the_border_and_the_quads_own_parts_are_held() -> None:
    samples = []
    for i in range(30):
        y = _scene(i)[:H, :W].copy()
        light = 200 - 3 * i  # the guard changes with the light, its outline does not move
        cv2.ellipse(y, (90, H + 10), (130, 70), 0, 0, 360, light, -1)
        samples.append(y)
    free = loose_picture(samples, np.zeros((H, W), bool))
    assert all(np.max(edge) == 0.0 for edge in (free[0], free[-1], free[:, 0], free[:, -1]))
    assert free[H + 10 - 70, 90] < 0.2  # the top of the guard's outline
    assert np.min(free[60:200, 60:-60]) > 0.95  # the scene is free to move


def test_a_guard_is_whole_also_behind_the_osd_and_never_followed() -> None:
    samples, osd = [], np.zeros((H, W), bool)
    osd[H - 62 : H - 48, 70:110] = True  # digits over the top of the guard
    for i in range(30):
        y = _scene(i)[:H, :W].copy()
        cv2.ellipse(y, (90, H + 10), (130, 70), 0, 0, 360, 200 - 3 * i, -1)
        y[osd] = 255
        samples.append(y)
    guard = np.zeros((H, W), np.uint8)
    cv2.ellipse(guard, (90, H + 10), (120, 60), 0, 0, 360, 1, -1)
    out = not_scene(samples, osd)
    assert out[guard > 0].mean() > 0.97
    assert out[60:180, 40:-40].mean() < 0.05  # the scene is followed
    assert loose_picture(samples, osd)[H - 40, 90] < 0.2


def test_a_roof_long_in_view_is_scene_but_a_faint_name_is_not() -> None:
    """Both look half fixed. High in the picture only what is surely fixed is held, and
    anything the shape of a line of text."""
    samples = []
    for i in range(100):
        y = _scene(i)[:H, :W].copy()
        if i % 50 < 29:  # in view for most of the clip, in the same place
            cv2.rectangle(y, (200, 85), (290, 140), 40, -1)
        if i % 50 < 30:
            y[50:58, 60:130] = 230  # a patch as flat and wide as text
        if i % 50 < 32:  # breakup takes it away at times
            y[50:58, 200:270] = 230
        samples.append(y)
    held = fixed_parts(samples, np.zeros((H, W), bool))
    assert not held[18:40, 45:78].any()
    assert not held[11:16, 13:34].any()
    assert held[11:16, 48:69].any(axis=0).mean() > 0.5


def test_where_the_scene_is_lost_near_a_guard_nothing_jumps() -> None:
    """Fast forward tilt with next to no scene low down, where only fixed things are left to
    follow: the correction must not add a jump there."""
    rng = np.random.default_rng(5)
    size, cfg = (W, H), WobbleConfig()
    moves: list[tuple[np.ndarray, np.ndarray] | None] = [None]
    for i in range(1, 60):
        at = np.column_stack([rng.uniform(0, W, 500), rng.uniform(0, 0.75 * H, 500)])
        moved = np.array([0.0, 8.0]) + rng.normal(0, 0.2, at.shape)
        few = 4 if i % 7 else 40  # now and then features on the guard, which stands still
        low = np.column_stack([rng.uniform(0, W, few), rng.uniform(0.85 * H, H, few)])
        at, moved = np.vstack([at, low]), np.vstack([moved, np.zeros((few, 2))])
        fit = fit_rows(at, moved, size, cfg)
        moves.append((fit, agreement(at, moved, fit, size, cfg)))
    p = plan(_steps(moves), W)
    added = np.abs(np.diff(p.move[14:-14, ..., 0], axis=0)).max(axis=(0, 2))  # not the ends
    assert added.max() < 0.5, added


def test_the_picture_never_folds() -> None:
    torch = pytest.importorskip("torch")
    from anahd.remaster.stage import RowWarp

    move = np.zeros((1, KNOTS, 2, TERMS))
    move[0, ::2, 1, 0] = 20.0  # far steeper than rows may differ
    warp = RowWarp.from_plan(
        RowPlan(move, np.ones(1)), np.ones((H, W), np.float32), 1.0, (W, H), (W, H),
        torch.device("cpu"),
    )  # fmt: skip
    ramp = torch.linspace(0, 1, H)[None, :, None].expand(3, H, W)
    out = warp.warp(ramp, torch.zeros(H, W), 0)[0]
    assert float(out.diff(dim=0)[30:-30].min()) > 0.0  # rows keep their order


def test_a_black_border_is_found_and_held() -> None:
    samples = []
    for i in range(20):
        y = _scene(i)[:H, :W].copy()
        y[:7] = 46  # black is lifted in many recordings
        y[:, -4:] = 40
        if i % 6 == 0:  # torn frames
            y[:7] = _scene(i)[50:57, :W]
        samples.append(y)
    none = np.zeros((H, W), bool)
    assert black_border(samples, none) == (7 + BORDER_STEP, 0, 0, 4 + BORDER_STEP)
    free = loose_picture(samples, none)
    assert np.max(free[: 7 + BORDER_STEP]) == np.max(free[:, -4 - BORDER_STEP :]) == 0.0
    assert np.min(free[60:200, 60:-60]) > 0.95
    assert black_border([_scene(i)[:H, :W] for i in range(9)], none) == (0, 0, 0, 0)
    assert black_border([], none) == (0, 0, 0, 0)


def test_the_osd_stays_and_is_not_drawn_twice() -> None:
    torch = pytest.importorskip("torch")
    from anahd.remaster.stage import RowWarp
    from anahd.wobble import RowPlan

    osd = torch.zeros(H, W)
    osd[150:170, 200:206] = 1.0
    rgb = torch.full((3, H, W), 0.3)
    rgb[:, osd > 0] = 1.0
    move = np.zeros((1, KNOTS, 2, TERMS))
    move[..., 0, 0] = 10.0
    warp = RowWarp.from_plan(
        RowPlan(move, np.ones(1)), np.ones((H, W), np.float32), 1.0, (W, H), (W, H),
        torch.device("cpu"),
    )  # fmt: skip
    out = warp.warp(rgb, osd, 0)
    assert torch.equal(out[:, osd > 0], rgb[:, osd > 0])
    assert float((out[:, osd == 0] - 0.3).abs().max()) < 0.02


def test_rows_move_by_their_own_shift() -> None:
    torch = pytest.importorskip("torch")
    from anahd.remaster.stage import RowWarp

    n = 30
    scene = _scene()
    frames = [_frame(scene, i) for i in range(n)]
    p = plan(measure(frames, np.zeros((H, W), bool), scale=1.0), W)
    free = np.ones((H, W), np.float32)
    warp = RowWarp.from_plan(p, free, 1.0, (W, H), (W, H), torch.device("cpu"))
    i, none = 15, torch.zeros(H, W)
    grey = torch.from_numpy(frames[i]).float()[None].expand(3, -1, -1) / 255
    got = warp.warp(grey, none, i)[0].numpy() * 255
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    straight = cv2.remap(scene, xs + 40 + 1.5 * (i - 20), ys + 40, cv2.INTER_LINEAR)
    part = (slice(40, -40), slice(40, -40))
    assert (
        np.abs(got - straight)[part].mean()
        < 0.5 * np.abs(frames[i] - straight.astype(float))[part].mean()
    )


def test_a_filmed_roll_and_flip_keep_their_angle() -> None:
    """From pictures to corrections: a 180 deg/s roll, then a 720 deg/s flip."""
    import synthetic as syn

    size = (640, 480)
    frames = [
        cv2.cvtColor(cv2.resize(syn.roll_truth(i), size), cv2.COLOR_BGR2GRAY).astype(np.uint8)
        for i in range(100)
    ]
    p = plan(measure(frames, np.zeros((size[1], size[0]), bool)), size[0])
    turned = np.degrees(np.abs(p.move[..., 1, 1]) / (size[0] / 2))
    assert turned.max() <= 0.5, f"{turned.max():.2f} degrees"


def test_a_frame_with_few_features_is_fitted_stiffly() -> None:
    """Breakup leaves few features: rows must not each follow a stray one."""
    rng = np.random.default_rng(1)
    bends = {}
    for n in (1000, 150):
        at = np.column_stack([rng.uniform(0, W, n), rng.uniform(0, H, n)])
        moved = np.array([2.0, -1.0]) + rng.normal(0, 1.0, (n, 2))
        fit = fit_rows(at, moved, (W, H), WobbleConfig())
        assert np.allclose(fit[..., 0].mean(axis=0), [2.0, -1.0], atol=0.4)
        bends[n] = float(np.max(fit[..., 0].std(axis=0)))
    assert bends[150] < bends[1000]


def test_the_sides_may_move_differently_from_the_middle() -> None:
    ys, xs = np.mgrid[5:H:12, 5:W:12]
    at = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    s = (at[:, 0] - W / 2) / (W / 2)
    moved = np.column_stack([1.0 + 2.0 * s, 0.5 - 1.5 * s + 3.0 * (s * s - 1 / 3)])
    fit = fit_rows(at, moved, (W, H), WobbleConfig())
    assert np.allclose(fit, [[1.0, 2.0, 0.0], [0.5, -1.5, 3.0]], atol=0.05)


@pytest.mark.parametrize("way", [0, 1])
@pytest.mark.parametrize(
    ("sky", "line"), [(0.92, 200), (0.92, 52), (0.92, 46), (0.92, 43), (0.6, 200), (0.1, 200)]
)
def test_the_osds_black_outline_stays_and_leaves_no_shadow(sky: float, line: int, way: int) -> None:
    """On a bright, middle and dark picture, and near the recording's black top border."""
    torch = pytest.importorskip("torch")
    from anahd.picture import osd_alpha
    from anahd.remaster import NO_LOOK
    from anahd.remaster.stage import Remaster, RowWarp
    from anahd.wobble import RowPlan

    strokes = np.zeros((H, W), np.uint8)
    cv2.putText(strokes, "3.73", (150, line), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 3)
    edge = (cv2.dilate(strokes, np.ones((5, 5), np.uint8)) > 0) & (strokes == 0)
    shown = np.full((H, W), sky, np.float32)
    shown[:5] = 0.0
    shown[edge], shown[strokes > 0] = 0.0, 1.0
    y = torch.from_numpy(shown)
    alpha = torch.from_numpy(osd_alpha(strokes > 0))
    stage = Remaster((W, H), alpha, NO_LOOK, torch.device("cpu"))
    move = np.zeros((1, KNOTS, 2, TERMS))
    move[..., way, 0] = 8.0 if way == 0 else -6.0  # to the right, or up into the border
    free = np.ones((H, W), np.float32)
    free[:5] = 0.0  # as loose_picture has it for a black border
    warp = RowWarp.from_plan(
        RowPlan(move, np.ones(1)), free, 1.0, (W, H), (W, H), torch.device("cpu")
    )
    out = warp.warp(y[None].repeat(3, 1, 1), stage._with_outline(alpha, y), 0)[0].numpy()
    assert out[edge].mean() < 0.03  # still black
    rest = ~edge & (strokes == 0)
    rest[:8] = False
    assert out[:4].max() < 0.02  # nothing painted into the border
    assert np.abs(out - sky)[rest].max() < 0.05  # no second copy, no shadow


@pytest.mark.parametrize("n", [0, 1, 13, 32, 45, 46, 200])
def test_planning_while_measuring_gives_the_whole_clips_plan(n: int) -> None:
    """Block by block, with a flip, shaking and unmeasured frames on the way."""
    rng = np.random.default_rng(n)
    move = rng.normal(0, 2.0, (n, KNOTS, 2, TERMS))
    move[60:80, :, 1, 1] += np.radians(8.0) * W / 2
    move[120:140, :, 1, 1] += np.radians(2.4) * W / 2  # half faded
    agree = np.clip(rng.normal(0.3, 0.3, (n, KNOTS)), 0.0, 1.0)
    moves = [
        None if i in (0, 31, 100, 101) else m for i, m in enumerate(zip(move, agree, strict=True))
    ]
    ok = np.array([m is not None for m in moves], dtype=bool)
    known = np.where(ok[:, None, None, None], move, 0.0)
    whole = plan(RowSteps(known, ok, np.where(ok[:, None], agree, 0.0)), W)
    blocks = list(plan_ahead(iter(moves), W))
    assert sum(len(b.move) for b in blocks) == n
    if n:
        assert np.allclose(np.concatenate([b.move for b in blocks]), whole.move, atol=1e-9)
        assert np.allclose(np.concatenate([b.strength for b in blocks]), whole.strength)


def test_a_plan_is_ready_before_the_clip_is_read() -> None:
    read = 0

    def moves() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        nonlocal read
        for _ in range(1000):
            read += 1
            yield np.zeros((KNOTS, 2, TERMS)), np.ones(KNOTS)

    assert len(next(plan_ahead(moves(), W)).move) == 32
    assert read < 60


def test_a_failed_reading_is_reported_not_skipped() -> None:
    torch = pytest.importorskip("torch")
    from anahd.gpu.pipeline import background
    from anahd.remaster.stage import RowWarp

    def moves() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for _ in range(60):
            yield np.zeros((KNOTS, 2, TERMS)), np.ones(KNOTS)
        raise OSError("the recording could not be read")

    warp = RowWarp.from_plans(
        background(plan_ahead(moves(), W)), np.ones((H, W), np.float32), 1.0, (W, H), (W, H),
        torch.device("cpu"),
    )  # fmt: skip
    grey, none = torch.full((3, H, W), 0.5), torch.zeros(H, W)
    warp.warp(grey, none, 0)
    with pytest.raises(OSError):
        warp.warp(grey, none, 40)
