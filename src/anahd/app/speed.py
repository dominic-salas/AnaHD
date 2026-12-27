"""Estimated render speed for the remaster settings, shown under the settings panel.

Built from measurements (``tools/remaster_speed.py``, RTX 4070 Ti, a 10 s 1280x720 DVR
recording, 2026-10-21, best of two runs for Learned): the time per frame of the cleaning
with no look, plus what each remaster part adds, plus the fixed start-up and the
stabilisation's pass over the recording, spread over a 3-minute flight. So the number is
the speed of a whole 3-minute flight, the one the 13-minute rule is about.

Measured steady speeds (fps), Learned / Classic: look off 23.6 / 24.8; the look alone 20.9 /
21.7; + motion blur 19.7 / 20.6; + stabilisation 20.5 / 21.2; + SuperView 20.5 / 20.6;
+ sharpening 20.7 / 22.3; all four 18.9 / 20.2. The parts added up predict all four at
18.7 / 19.9 fps.
"""

from __future__ import annotations

from anahd.remaster import RemasterParams

RULE_MINUTES = 13  # Smoothness is on by default since 0.2.3; it was 12 without it
RULE_FPS = 184 * 60 / (RULE_MINUTES * 60)  # a 3-minute flight in that time (14.2 fps)
# The parts were measured at 1080 lines. At 1440 lines the default 4:3 clean measured
# 17.9 to 18.9 fps over a 30 s clip (2026-11-16) against 20.9 here, so every estimate is
# scaled by this until the parts are measured again at 1440.
OUTPUT_1440 = 18.4 / 20.9
FLIGHT_FRAMES = 180 * 60

# ms per frame, from the measurements above
BASE_MS = {True: 1000 / 23.6, False: 1000 / 24.8}  # cleaning only (Learned, Classic)
LOOK_MS = {True: 1000 / 20.9 - 1000 / 23.6, False: 1000 / 21.7 - 1000 / 24.8}
EFFECT_MS = {  # what each effect adds to the look alone
    "motion_blur": {True: 1000 / 19.7 - 1000 / 20.9, False: 1000 / 20.6 - 1000 / 21.7},
    "stabilisation": {True: 1000 / 20.5 - 1000 / 20.9, False: 1000 / 21.2 - 1000 / 21.7},
    "superview": {True: 1000 / 20.5 - 1000 / 20.9, False: 1000 / 20.6 - 1000 / 21.7},
    "sharpen": {True: 1000 / 20.7 - 1000 / 20.9, False: 0.0},  # within noise for Classic
    "osd_redraw": {True: 3.2, False: 3.2},  # engine measurement
}
START_S = 9.0  # measuring the clip, loading models, the first frames
# Stabilisation's pass over the recording, per frame of the clip: 13 ms on four cloud cores
# (2026-12-26), not yet timed on the PC the other numbers come from, so a cautious figure.
STEADY_PASS_MS = 13.0


def _on(params: RemasterParams) -> dict[str, bool]:
    return {
        "motion_blur": params.motion_blur > 0,
        "stabilisation": params.stabilisation > 0,
        "superview": params.superview != "off",
        "sharpen": params.sharpen > 0,
        "osd_redraw": params.osd_redraw,
    }


def frame_ms(params: RemasterParams, learned: bool) -> float:
    """Steady time per frame."""
    ms = BASE_MS[learned]
    if params.look_on:
        ms += LOOK_MS[learned]
    for name, on in _on(params).items():
        if on:
            ms += EFFECT_MS[name][learned]
    return ms


def _flight(params: RemasterParams, learned: bool, ratio: float = 1.0) -> tuple[float, float]:
    """Frames per second and seconds for a 3-minute flight; ``ratio``: this machine's speed
    over the measured one (``calibrate``)."""
    per_frame = frame_ms(params, learned) / (ratio * OUTPUT_1440)
    if params.stabilisation > 0:
        per_frame += STEADY_PASS_MS
    seconds = START_S + FLIGHT_FRAMES * per_frame / 1000
    return FLIGHT_FRAMES / seconds, seconds


# the model counts each effect as on or off; these values switch it
_OFF: dict[str, object] = {
    "motion_blur": 0,
    "stabilisation": 0,
    "superview": "off",
    "sharpen": 0,
    "osd_redraw": False,
}
_ON: dict[str, object] = {
    "motion_blur": 39,
    "stabilisation": 50,
    "superview": "stretch",
    "sharpen": 50,
    "osd_redraw": True,
}


def costs(params: RemasterParams, learned: bool) -> dict[str, float]:
    """Each effect's speed cost in %: how much lower the speed is with it on than off,
    the other settings as chosen."""
    chosen = _on(params)
    out = {}
    for name, off in _OFF.items():
        with_it = params if chosen[name] else params.with_(**{name: _ON[name]})
        on_fps, _ = _flight(with_it, learned)
        off_fps, _ = _flight(params.with_(**{name: off}), learned)
        out[name] = 100 * (1 - on_fps / off_fps)
    return out


def estimate(params: RemasterParams, learned: bool, ratio: float = 1.0) -> tuple[float, str | None]:
    """Frames per second over a 3-minute flight, and a warning below the 13-minute rule."""
    fps, seconds = _flight(params, learned, ratio)
    if fps >= RULE_FPS:
        return fps, None
    minutes = seconds / 60
    return fps, (
        f"Below {RULE_FPS:.0f} fps: a 3-minute flight takes about {minutes:.1f} minutes "
        f"with these effects (more than {RULE_MINUTES})"
    )


MIN_CALIBRATION_FRAMES = 600  # shorter runs are mostly start-up
RATIO_RANGE = (0.5, 2.0)


def calibrate(
    old: float | None, frames: int, seconds: float, params: RemasterParams, learned: bool
) -> float | None:
    """This machine's speed over the measured one after a completed run of ``frames`` in
    ``seconds``: the run's steady speed (start-up taken off) over the estimate's, averaged
    half and half with the ``old`` ratio and kept within ``RATIO_RANGE``. None (keep the old
    one) for a run too short to tell."""
    if frames < MIN_CALIBRATION_FRAMES or seconds <= START_S:
        return old
    estimated_ms = frame_ms(params, learned) + (STEADY_PASS_MS if params.stabilisation > 0 else 0)
    measured_ms = (seconds - START_S) * 1000 / frames
    ratio = estimated_ms / measured_ms
    if old is not None:
        ratio = (old + ratio) / 2
    return min(max(ratio, RATIO_RANGE[0]), RATIO_RANGE[1])
