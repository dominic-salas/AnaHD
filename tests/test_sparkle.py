"""HDZero breakup repair, with the motion known: a drifting picture, noise in blocks of the
camera's grid. Runs without a GPU; the motion search itself is covered by test_digital."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anahd.gpu import sparkle as sp  # noqa: E402

Tensor = Any
W, H = 320, 240
STEP = (3, 1)  # pixels the picture drifts per frame


def _scene() -> np.ndarray:
    rng = np.random.default_rng(1)
    big = np.zeros((H + 80, W + 160), np.float32)
    for size, gain in ((4, 12.0), (16, 40.0), (48, 60.0)):
        n = rng.random((big.shape[0] // size + 2, big.shape[1] // size + 2), np.float32)
        big += gain * np.kron(n, np.ones((size, size), np.float32))[: big.shape[0], : big.shape[1]]
    t = torch.from_numpy(big)[None, None]
    smooth: np.ndarray = torch.nn.functional.avg_pool2d(t, 3, 1, 1)[0, 0].numpy()
    return smooth + 40.0


def _clean(n: int) -> list[np.ndarray]:
    big = _scene()
    dx, dy = STEP
    return [big[10 + i * dy : 10 + i * dy + H, i * dx : i * dx + W].copy() for i in range(n)]


def _flow(index: dict[int, int]) -> sp.FlowFn:
    """The true motion between two frames: neighbour n shows a centre pixel (n - c) steps
    back. Frames made while repairing are looked up by the time they carry."""

    def follow(centre: sp.Frame, others: list[sp.Frame]) -> Tensor:
        now = _time(centre, index)
        out = []
        for f in others:
            d = now - _time(f, index)
            field = torch.tensor([d * STEP[0], d * STEP[1]], dtype=torch.float32)
            out.append(field[:, None, None].expand(2, H, W))
        return torch.stack(out)

    return follow


def _time(f: sp.Frame, index: dict[int, int]) -> int:
    if id(f) in index:
        return index[id(f)]
    clean = _clean(len(index))  # a repaired copy: the frame it is closest to
    return int(np.argmin([np.median(np.abs(f.y.numpy() - c)) for c in clean]))


def _run(
    frames: list[np.ndarray], osd: np.ndarray | None = None
) -> tuple[list[sp.Frame], list[sp.Frame], sp.SparkleRepair]:
    keep = torch.ones(H, W) if osd is None else torch.from_numpy(1.0 - osd.astype(np.float32))
    grey = torch.full((H // 2, W // 2), 128.0)
    given = [sp.Frame(torch.from_numpy(y), grey, grey) for y in frames]
    index = {id(f): i for i, f in enumerate(given)}
    repair = sp.SparkleRepair(
        sp.Blocks(W, H, 8.0, keep), sp.load_net(torch.device("cpu")), _flow(index)
    )
    with torch.inference_mode():
        out = [g for f in given for g in repair.push(f)]
        out += list(repair.flush())
    return given, out, repair


def _sparkle(y: np.ndarray, share: float, seed: int) -> np.ndarray:
    """``y`` gets noise in this share of its blocks. Returns where."""
    rng = np.random.default_rng(seed)
    bad = rng.random((H // 8, W // 8)) < share
    mask = np.kron(bad, np.ones((8, 8), bool))
    y[mask] = rng.integers(0, 256, int(mask.sum()))
    return mask


def test_the_block_grid_follows_the_recording() -> None:
    assert sp.block_size(720, 90.0) == pytest.approx(32 / 3)  # 540 lines stretched to 720
    assert sp.block_size(720, 60.0) == 8.0
    b = sp.Blocks(960, 720, sp.block_size(720, 90.0), torch.ones(720, 960))
    assert (b.ny, b.nx) == (68, 90)  # no empty last column from rounding
    flat = b.mean(torch.full((720, 960), 7.0))
    assert torch.allclose(flat, torch.full_like(flat, 7.0))


def test_a_clean_recording_comes_out_bit_for_bit() -> None:
    given, out, repair = _run(_clean(7))
    assert repair.stats.frames == 7 and repair.stats.touched == 0
    assert all(a is b for a, b in zip(given, out, strict=True))


def test_sparkles_are_rebuilt_and_the_rest_is_left_alone() -> None:
    frames = _clean(9)
    truth = [f.copy() for f in frames]
    masks = [_sparkle(f, 0.05, i) for i, f in enumerate(frames)]
    _, out, repair = _run(frames)
    assert len(out) == 9 and repair.stats.touched == 9
    for i in range(2, 7):  # the ends have fewer neighbours
        before = np.abs(frames[i] - truth[i])[masks[i]].mean()
        after = np.abs(out[i].y.numpy() - truth[i])[masks[i]].mean()
        assert before > 40 and after < 4, (i, before, after)
        # Away from any bad block nothing changed at all.
        far = torch.nn.functional.max_pool2d(
            torch.from_numpy(masks[i].astype(np.float32))[None, None], 21, 1, 10
        )[0, 0].numpy()
        kept = out[i].y.numpy()[far == 0] == frames[i][far == 0]
        assert kept.size and kept.all()


def test_a_frame_lost_whole_is_bridged() -> None:
    frames = _clean(9)
    truth = frames[4].copy()
    _sparkle(frames[4], 0.97, 1)
    _, out, repair = _run(frames)
    assert repair.stats.lost == 1 and repair.stats.longest == 1
    assert np.abs(out[4].y.numpy() - truth).mean() < 4


def test_osd_drawn_over_the_damage_is_kept() -> None:
    frames = _clean(9)
    osd = np.zeros((H, W), bool)
    osd[100:104, 60:120] = True
    for i, f in enumerate(frames):
        _sparkle(f, 0.1, i)
        f[osd] = 250.0
    _, out, _ = _run(frames, osd)
    for i in range(2, 7):
        assert np.abs(out[i].y.numpy()[osd] - 250.0).mean() < 2, i
