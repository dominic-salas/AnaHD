"""The speed shown under the settings: it reproduces the measured renders and warns below
the 12-minute rule (15 fps over a 3-minute flight at 1440 lines)."""

from __future__ import annotations

import pytest

from anahd.app.speed import RULE_FPS, estimate, frame_ms
from anahd.remaster import NO_LOOK, RemasterParams

PLAIN = RemasterParams(stabilisation=0)  # the look without effects
ALL_FOUR = RemasterParams(motion_blur=39, stabilisation=50, superview="stretch", sharpen=50)


def test_reproduces_the_measured_renders() -> None:
    """tools/remaster_speed.py, 2026-10-21: the parts, added up, give the measured speed
    of the combination they were not measured on."""
    assert 1000 / frame_ms(PLAIN, True) == pytest.approx(20.9, rel=0.01)
    assert 1000 / frame_ms(NO_LOOK, True) == pytest.approx(23.6, rel=0.01)
    assert 1000 / frame_ms(ALL_FOUR, True) == pytest.approx(18.9, rel=0.05)  # measured
    assert 1000 / frame_ms(ALL_FOUR, False) == pytest.approx(20.2, rel=0.05)


def test_warns_below_the_12_minute_rule_and_not_at_the_defaults() -> None:
    fps, warning = estimate(RemasterParams(), True)
    assert fps > RULE_FPS and warning is None
    assert estimate(RemasterParams(), False)[1] is None  # nor for Classic
    three = ALL_FOUR.with_(stabilisation=0)
    assert estimate(three, True)[1] is None  # about 16.9 fps at 1440 lines
    # Smoothness follows every row of the picture first; with all four on that is too slow
    assert estimate(ALL_FOUR, True)[1] is not None
    fps, warning = estimate(ALL_FOUR, True, ratio=0.8)  # a slower card
    assert fps < RULE_FPS and warning is not None and "more than 12" in warning
    assert float(warning.split("about ")[1].split()[0]) > 12, warning  # it agrees with itself


def test_each_effect_costs_time() -> None:
    base = estimate(PLAIN, True)[0]
    for change in (
        {"motion_blur": 39.0},
        {"stabilisation": 50.0},
        {"superview": "stretch"},
        {"sharpen": 50.0},
        {"osd_redraw": True},
    ):
        assert estimate(PLAIN.with_(**change), True)[0] < base, change


def test_costs_are_each_effects_share_of_the_speed() -> None:
    from anahd.app.speed import costs

    shares = costs(RemasterParams(), True)
    assert set(shares) == {"motion_blur", "stabilisation", "superview", "sharpen", "osd_redraw"}
    smooth = shares["stabilisation"]  # its pass over the recording is the dearest part
    assert 15 < smooth < 25, shares
    assert all(0 < v < 15 for k, v in shares.items() if k != "stabilisation"), shares
    on = RemasterParams(motion_blur=39)
    expected = 100 * (1 - estimate(on, True)[0] / estimate(RemasterParams(), True)[0])
    assert shares["motion_blur"] == pytest.approx(expected)
    # an effect that is on shows what it costs as chosen, the same number
    assert costs(on, True)["motion_blur"] == pytest.approx(expected)
