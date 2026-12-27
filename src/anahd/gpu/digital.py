"""The digital path: an HDZero recording is upscaled without any analog cleaning.

A digital FPV link has none of the analog damage AnaHD repairs: no snow, no line tearing,
no colour bleed, no sync loss. The damage when the link breaks up is made of coded blocks
("sparkles"), which the analog repair would misread; :mod:`anahd.gpu.sparkle` rebuilds them.
Everything else stays as recorded: no destriping or derainbowing, no blending with the
neighbours; what is left is the upscale and the look.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from anahd.gpu import ops
from anahd.gpu.flow import Flow
from anahd.gpu.sparkle import Blocks, Frame, SparkleRepair, block_size, load_net
from anahd.media import Crop, VideoInfo
from anahd.picture import BoolMask
from anahd.pipeline import Measured
from anahd.remaster.params import RemasterParams

if TYPE_CHECKING:
    from anahd.gpu.pipeline import Cleaner, GpuConfig, Prepared


def config(gcfg: GpuConfig) -> GpuConfig:
    """The GPU settings for the digital path: no repair, no restorer (it is trained on
    analog damage), the SPAN upscaler for the 2x."""
    return replace(gcfg, digital=True, repair=False, learned=None, ai=True)


def _corner(crop: Crop, info: VideoInfo) -> tuple[float, float]:
    """Where the crop starts in the camera's own frame, in the crop's pixels. The goggles
    record a 4:3 camera in the middle of a 16:9 frame."""
    w = crop.src_width or crop.width
    four_three = info.height * 4 // 3
    left = (info.width - four_three) // 2 if w <= four_three else 0
    scale = crop.width / w
    return (crop.x - left) * scale, crop.y * scale


def strokes(meas: Measured) -> BoolMask:
    """The OSD's own strokes, which the sparkle repair works around. ``meas.osd`` takes in
    the ground between them (analog noise there would show); here that ground is judged and
    repaired like the rest, and no block may disappear under the mask. Where there is an OSD
    at all, elements the finder left out (icons, in a recording full of noise) count too."""
    if not meas.osd.any() or len(meas.samples) < 2:
        return meas.osd
    stack = np.stack(meas.samples)
    median = np.median(stack, axis=0).astype(np.uint8)
    still = (np.abs(stack.astype(np.int16) - median) < 14).mean(axis=0) > 0.6
    edge = cv2.morphologyEx(median, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 50
    square = np.ones((5, 5), np.uint8)
    outlined = np.zeros(median.shape, np.float32)
    for y in meas.samples:  # bright with a dark outline, as the OSD fonts are drawn
        outlined += (y >= 200) & (np.asarray(cv2.erode(y, square)) < 60)
    mask = (still & edge) | (outlined / len(stack) > 0.15)
    return np.asarray(cv2.dilate(mask.astype(np.uint8), square), dtype=bool)


def sparkle_repair(cleaner: Cleaner, crop: Crop, osd: np.ndarray, fps: float) -> SparkleRepair:
    """The breakup repair for one recording, following motion as the analog path does.
    ``osd``: its strokes (:func:`strokes`)."""
    dev, w, h = cleaner.dev, crop.width, crop.height
    keep = torch.from_numpy(1.0 - np.ascontiguousarray(osd).astype(np.float32)).to(dev)
    size = block_size(cleaner.info.height, fps) * h / (crop.src_height or h)
    blocks = Blocks(w, h, size, keep, at=_corner(crop, cleaner.info))
    flow = Flow(cleaner.small, len(SparkleRepair.WINDOW), cleaner.gcfg.flow_iters, dev)

    def prepare(f: Frame) -> None:
        y = blocks.plain(f.y)
        small = F.interpolate(y[None, None], size=cleaner.small[::-1], mode="area")[0, 0]
        f.motion = flow.encode(small), ops.gaussian(y, 1.0) / 255.0

    def follow(centre: Frame, others: list[Frame]) -> Tensor:
        for f in (centre, *others):
            if f.motion is None:
                prepare(f)
        flows = flow.flows(centre.motion[0], [f.motion[0] for f in others])[: len(others)]
        full = F.interpolate(flows, size=(h, w), mode="bilinear", align_corners=False)
        full = full / cleaner.cfg.flow_scale
        return cleaner.refine(centre.motion[1], torch.stack([f.motion[1] for f in others]), full)

    return SparkleRepair(blocks, load_net(dev), follow)


def repaired(frames: Iterator[Prepared], repair: SparkleRepair) -> Iterator[Prepared]:
    """``frames`` with their breakup rebuilt; a frame without any is handed on as it is."""
    waiting: list[Prepared] = []

    def out(done: Iterator[Frame]) -> Iterator[Prepared]:
        for f in done:
            p = waiting.pop(0)
            yield p if f.y is p.y else replace(p, y=f.y, u=f.u, v=f.v)

    for p in frames:
        waiting.append(p)
        yield from out(repair.push(Frame(p.y, p.u, p.v)))
    yield from out(repair.flush())


def restore(y: Tensor, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The planes as recorded (full range 0..255, chroma at half size)."""
    return y, u, v


def without_overlay(meas: Measured) -> Measured:
    """A digital recording carries no OSD; what the finder reported on a still scene is
    scenery, so nothing is protected from the upscale."""
    none = np.zeros_like(meas.osd)
    regions = None if meas.osd_regions is None else np.zeros_like(meas.osd_regions)
    return replace(meas, osd=none, osd_regions=regions)


def params_for(params: RemasterParams) -> RemasterParams:
    """The remaster settings without what only analog video needs: no OSD redraw, and none of
    the analog colour corrections (the C03 lens fix, colour noise, purple shadows). Smoothness
    is on by default and has not been tried on digital recordings, so it is left out too."""
    return params.with_(
        osd_redraw=False,
        osd_redraw_live=False,
        lens_colour_fix=0,  # the C03's lens, not this camera's
        colour_cleanup=0,  # analog colour noise
        shadows=0,  # the analog purple cast
        stabilisation=0,
    )
