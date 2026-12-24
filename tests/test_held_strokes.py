"""OSD strokes the recording's mask missed are found in the frames themselves (runs without
a GPU: plain tensor maths)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anahd.gpu.pipeline import held_strokes, stroke_pixels  # noqa: E402
from anahd.picture import OSD_FEATHER, OSD_GROW, PictureConfig  # noqa: E402

H, W = 60, 80
CFG = PictureConfig()


def _maps(frames: list[np.ndarray]) -> list[Any]:
    return [
        stroke_pixels(torch.from_numpy(f).float(), CFG.held_level, CFG.held_outline) for f in frames
    ]


def _dot(frame: np.ndarray, x: int = 40, bright: int = 235) -> np.ndarray:
    """A decimal point: 3x3 bright, dark around it."""
    out = frame.copy()
    out[26:33, x - 3 : x + 4] = 30
    out[28:31, x - 1 : x + 2] = bright
    return out


def _grey(n: int) -> list[np.ndarray]:
    return [np.full((H, W), 90, np.uint8) for _ in range(n)]


@pytest.mark.parametrize("bright", [235, 130])  # crisp and washed out
def test_a_point_that_holds_still_is_kept_whole(bright: int) -> None:
    centre, *others = _maps([_dot(f, bright=bright) for f in _grey(7)])
    held = held_strokes(centre, others)
    assert float(held[26:33, 37:44].min()) == pytest.approx(1.0)  # with its outline
    far = 1 + OSD_GROW + 2 * OSD_FEATHER + 1
    assert float(held[29, 40 + far]) == pytest.approx(0.0, abs=1e-5)  # and no box around it


def test_snow_and_moving_scenery_are_not_kept() -> None:
    rng = np.random.default_rng(3)
    snow = [np.where(rng.random((H, W)) < 0.03, 235, 60).astype(np.uint8) for _ in range(7)]
    centre, *others = _maps(snow)
    assert float((held_strokes(centre, others) > 0.5).float().mean()) < 0.05
    moving = [_dot(f, x=20 + 5 * i) for i, f in enumerate(_grey(7))]
    centre, *others = _maps(moving)
    assert float(held_strokes(centre, others).max()) == 0.0


def test_a_readout_that_just_changed_is_not_taken_from_its_neighbours() -> None:
    """The old digit's strokes are in the neighbours but not in the centre: not kept."""
    centre, *others = _maps([_grey(1)[0], *(_dot(f) for f in _grey(6))])
    assert float(held_strokes(centre, others).max()) == 0.0


def test_the_first_frames_have_fewer_neighbours() -> None:
    centre, *others = _maps([_dot(f) for f in _grey(2)])
    assert float(held_strokes(centre, others)[29, 40]) == pytest.approx(1.0)
