"""Hue twists undone per row, and lost colour taken from neighbours showing the same thing.
Runs without a GPU."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torch import Tensor  # noqa: E402

from anahd.gpu.breakup import BreakupConfig, untwist  # noqa: E402
from anahd.gpu.pipeline import Aligned, Cleaner  # noqa: E402

CFG = BreakupConfig()
H, W = 60, 120
POLE = slice(100, 110)  # an object the flow lost: no weight there


def _picture() -> tuple[Tensor, Tensor]:
    """Chroma with green trees, a red one, blue bars and a blue pole on a grey ground."""
    u, v = torch.full((H, W), 128.0), torch.full((H, W), 128.0)
    for x, (du, dv) in {10: (-14, -12), 30: (-8, 30), 50: (30, -14), 70: (-25, 8)}.items():
        u[:, x : x + 12] += du
        v[:, x : x + 12] += dv
    u[:, POLE] += 32
    v[:, POLE] -= 14
    noise = torch.Generator().manual_seed(1)
    return (
        u + torch.randn((H, W), generator=noise),
        v + torch.randn((H, W), generator=noise),
    )


def _weight() -> Tensor:
    w: Tensor = torch.ones(H, W)
    w[:, POLE] = 0.0
    return w


def _twisted(u: Tensor, v: Tensor, degrees: float, rows: slice) -> tuple[Tensor, Tensor]:
    a = math.radians(degrees)
    du, dv = u - 128, v - 128
    tu, tv = u.clone(), v.clone()
    tu[rows] = (128 + math.cos(a) * du - math.sin(a) * dv)[rows]
    tv[rows] = (128 + math.sin(a) * du + math.cos(a) * dv)[rows]
    return tu, tv


def _error(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor]) -> Tensor:
    return (a[0] - b[0]).abs() + (a[1] - b[1]).abs()


@pytest.mark.parametrize("degrees", [-150.0, -60.0, 45.0, 90.0, 180.0])
def test_a_twist_is_undone_over_the_whole_row(degrees: float) -> None:
    true = _picture()
    bad = _twisted(*true, degrees, slice(20, 40))
    out = untwist(*bad, *true, _weight(), CFG)
    inner = slice(24, 36)
    assert _error(bad, true)[inner, POLE].mean() > 20
    # The pole had no weight, so this is the row's twist reaching it, not a copy.
    assert _error(out, true)[inner, POLE].mean() < 4
    assert _error(out, true)[inner].mean() < 3


def test_true_colours_are_left_alone() -> None:
    true = _picture()
    out = untwist(*true, *true, _weight(), CFG)
    assert _error(out, true).max() < 1e-3


def test_a_green_tree_replacing_a_red_one_keeps_its_colour() -> None:
    """One object really changing colour is not a twist of the row."""
    now, before = _picture(), _picture()
    before[0][:, 30:42] += -6
    before[1][:, 30:42] += -42
    out = untwist(*now, *before, _weight(), CFG)
    assert _error(out, now)[:, 30:42].mean() < 1


def test_too_little_to_go_on_changes_nothing() -> None:
    true = _picture()
    bad = _twisted(*true, 90.0, slice(20, 40))
    few = torch.zeros(H, W)
    few[:, :10] = 1.0
    assert _error(untwist(*bad, *true, few, CFG), bad).max() == 0
    grey = (torch.full((H, W), 128.0), torch.full((H, W), 128.0))
    assert _error(untwist(*bad, *grey, _weight(), CFG), bad).max() == 0


def test_lost_colour_comes_from_the_neighbour_showing_the_same_thing() -> None:
    """A thin bright bar: two neighbours slipped onto the ground, one is right."""
    h, w = 40, 40
    cy = torch.full((h, w), 90.0)
    cy[:, 16:24] = 200.0
    ys = torch.stack([cy, torch.full((h, w), 90.0), torch.full((h, w), 90.0)])
    us = torch.full((3, h // 2, w // 2), 135.0)
    us[0, :, 8:12] = 80.0  # yellow
    vs = torch.full((3, h // 2, w // 2), 128.0)
    a = Aligned(
        torch.zeros(3, 2, h, w), ys, us, vs, torch.ones(3, h, w), [-1, 1, 2],
        torch.ones(3, 1, 1), ys, us, vs,
    )  # fmt: skip
    me: Any = SimpleNamespace(
        cfg=SimpleNamespace(match_sigma=7.0),
        keep_half=torch.ones(h // 2, w // 2),
        _distinct=lambda _a: torch.ones(3),
    )
    grey = torch.full((h // 2, w // 2), 128.0)
    u, _ = Cleaner._restore_colour(me, cy, grey, grey, a, torch.ones(3, dtype=torch.bool))
    assert u[:, 9:11].mean() < 85
    assert abs(float(u[:, :6].mean()) - 135) < 1
