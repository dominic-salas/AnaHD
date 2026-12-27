"""HDZero breakup: find the sparkles and rebuild what is under them.

HDZero sends every frame on its own, as 8x8 blocks with no reference to other frames. When
the link weakens, single blocks decode to noise ("sparkles"), then whole bands, then most of
the frame. So a bad block sits exactly on the camera's block grid, and the next frame, 1/90
or 1/60 s later, is damaged somewhere else: what a sparkle hides is nearly always intact in
a neighbour.

Each frame's neighbours are warped onto it (:mod:`anahd.gpu.flow`). :class:`Blocks` measures,
for every block, how far it is from each of them and whether the difference has edges on the
block grid; :class:`SparkleNet`, a very small network, turns that into "bad" or "good"; bad
blocks are replaced by the neighbours' good ones. The goggles draw the OSD after decoding, so
OSD strokes are never damaged and are kept.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from anahd.gpu import ops

WEIGHTS = Path(__file__).with_name("sparkle.pt")
BLOCK = 8  # the codec's block, in the camera's own pixels
# px: the outermost lines of a recording are dark and do not move with the picture; in the
# HDZero goggles' files that is the last six rows and a column or so at the sides.
RIM, RIM_BELOW = 2, 7


def block_size(height: int, fps: float) -> float:
    """The block size in the recording's pixels. The 90 fps mode sends 540 lines, which the
    goggles stretch to the recording's 720; the other modes are recorded 1:1."""
    return BLOCK * height / 540 if fps > 75 else float(BLOCK)


def _cover(n: int, size: float, cut: float = 0.0) -> Tensor:
    """(cells, n): each cell's share of every pixel, rows summing to 1. The first cell
    starts ``cut`` pixels before the picture."""
    cells = math.ceil((n + cut) / size - 1e-3)
    lo = torch.arange(cells)[:, None] * size - cut
    px = torch.arange(n)[None]
    c = (torch.minimum(lo + size, px + 1.0) - torch.maximum(lo, px.float())).clamp_min(0.0)
    return c / c.sum(1, keepdim=True).clamp_min(1e-6)


class Blocks:
    """The block grid of one picture size, and per-block measurements on it."""

    FEATURES = 30

    def __init__(
        self, w: int, h: int, size: float, keep: Tensor, at: tuple[float, float] = (0.0, 0.0)
    ) -> None:
        """``keep``: (h, w) 1 on the picture, 0 on OSD strokes. ``at``: where the picture's
        top left corner is in the camera's whole frame."""
        cut_x, cut_y = at[0] % (2 * size), at[1] % size  # chroma blocks are two wide
        dev = keep.device
        self.w, self.h, self.size = w, h, size
        self.rows, self.cols = _cover(h, size, cut_y).to(dev), _cover(w, size, cut_x).to(dev)
        self.ny, self.nx = self.rows.shape[0], self.cols.shape[0]
        # Chroma is sent at half width: one chroma block is two luma blocks wide.
        self.rows_c = _cover(h // 2, size / 2, cut_y / 2).to(dev)
        self.cols_c = _cover(w // 2, size, cut_x / 2).to(dev)
        self.keep = keep
        self.rim = torch.ones_like(keep)
        self.rim[RIM:-RIM_BELOW, RIM:-RIM] = 0.0
        self.osd_near = ops.dilate(1.0 - keep, 3)
        # The moving picture alone, for following motion: no OSD, no rim, both of which
        # stand still and would hold the motion around them back.
        self.plain = ops.Filler(torch.maximum(self.osd_near, self.rim) > 0)
        self.keep_c = F.avg_pool2d(keep[None, None], 2)[0, 0]
        self.share = self.mean(keep)
        self.share_c = self.mean(self.keep_c)
        at_y = (torch.arange(self.ny + 1) * size - cut_y).round().long()
        at_x = (torch.arange(self.nx + 1) * size - cut_x).round().long()
        self.up, self.down = (at_y - 2).clamp(0, h - 1).to(dev), (at_y + 1).clamp(0, h - 1).to(dev)
        self.left, self.right = (
            (at_x - 2).clamp(0, w - 1).to(dev),
            (at_x + 1).clamp(0, w - 1).to(dev),
        )
        # Which block each pixel is in, for painting a block map back onto the picture.
        self.of_y = ((torch.arange(h) + cut_y) / size + 1e-4).long().clamp_max(self.ny - 1).to(dev)
        self.of_x = ((torch.arange(w) + cut_x) / size + 1e-4).long().clamp_max(self.nx - 1).to(dev)

    def mean(self, x: Tensor) -> Tensor:
        """Mean of each block of a luma-size or chroma-size plane, on the luma block grid."""
        if x.shape[-1] == self.w:
            return self.rows @ x @ self.cols.T
        m = self.rows_c @ x @ self.cols_c.T
        return m.repeat_interleave(2, -1)[..., : self.nx]

    def paint(self, blocks: Tensor) -> Tensor:
        """A (..., ny, nx) block map as a (..., h, w) picture."""
        return blocks[..., self.of_y, :][..., self.of_x]

    def grid_edges(self, r: Tensor) -> Tensor:
        """How sharply ``r`` (h, w) jumps at each block's border: the mean over its sides,
        the weakest left out (a run of bad blocks has soft sides within it)."""
        jump_x = self.rows @ (r[:, self.right] - r[:, self.left]).abs()
        jump_y = (r[self.down] - r[self.up]).abs() @ self.cols.T
        s = torch.stack((jump_x[:, :-1], jump_x[:, 1:], jump_y[:-1], jump_y[1:]))
        return (s.sum(0) - s.amin(0)) / 3

    def measure(
        self, y: Tensor, u: Tensor, v: Tensor, wy: Tensor, wu: Tensor, wv: Tensor, seen: Tensor
    ) -> Tensor:
        """(FEATURES, ny, nx) from the frame (planes in 0..255), its neighbours warped onto
        it (S, ...) and where each shows picture at all (S, h, w)."""
        out = []
        seen_b = self.mean(seen)
        for c, wc in ((y, wy), (u, wu), (v, wv)):
            luma = c.shape[-1] == self.w
            keep, share = (self.keep, self.share) if luma else (self.keep_c, self.share_c)
            gain = 1.0 if luma else 2.0
            share = share.clamp_min(0.05)
            s = wc.sort(0).values
            mid = s[1:-1].mean(0) if len(s) > 2 else s.mean(0)
            r = (c - mid) * keep
            d = self.mean((c - wc).abs() * keep) / share
            d = d + 64.0 * (1.0 - seen_b)  # a neighbour that shows nothing there says nothing
            out += list(gain * d.sort(0).values[[0, 1, -1]])
            out.append(gain * (self.mean(r) / share).abs())
            out.append(gain * self.mean((s[-2] - s[1]).abs() * keep) / share)
            if luma:
                out.append(self.grid_edges(r))
                out.append(self.grid_edges(c * keep))
                out.append(self.grid_edges(mid * keep))
                for p in (c, mid):
                    out.append(
                        (self.mean((p * p) * keep) / share - (self.mean(p * keep) / share) ** 2)
                        .clamp_min(0)
                        .sqrt()
                    )
                    across = (p[:, 1:] - p[:, :-1]).abs() * (keep[:, 1:] * keep[:, :-1])
                    down = (p[1:] - p[:-1]).abs() * (keep[1:] * keep[:-1])
                    busy = F.pad(across, (0, 1)) + F.pad(down, (0, 0, 0, 1))
                    out.append(self.mean(busy) / share)
                out.append(self.mean(c))
            else:
                for p in (r, c * keep):
                    full = F.interpolate(p[None, None], size=(self.h, self.w), mode="nearest")
                    out.append(gain * self.grid_edges(full[0, 0]))
        x = torch.log1p(torch.stack(out)) / 3.0
        return torch.cat((x, self.share[None], seen_b.mean(0)[None], seen_b.amax(0)[None]))


class SparkleNet(nn.Module):
    """Block measurements in, one "this block is bad" logit per block out."""

    def __init__(self, width: int = 56) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(Blocks.FEATURES, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.body(x)[:, 0]
        return out


def load_net(device: torch.device) -> SparkleNet:
    """The trained detector, shipped with the program. It learned from good stretches of 18
    HDZero recordings with real noise blocks, cut out of a lost frame, put into them."""
    net = SparkleNet()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.to(device).eval()


@dataclass(frozen=True)
class SparkleConfig:
    bad: float = 0.25  # a block at least this likely to be bad is rebuilt
    near: float = 0.08  # ... and this likely next to one (damage comes in runs)
    certain: float = 0.8  # in an all but clean stretch, what it takes to rebuild a block ...
    cleared: float = 0.05  # ... and what a second look must still see in it
    wary: float = 0.4  # both limits times this in a badly damaged frame, where a missed
    #   block is the greater harm; reached at the share of bad blocks below
    wary_from: float = 0.1
    again: float = 0.03  # share of bad blocks from which motion is followed a second time
    lost: float = 0.45  # share from which the frame's own motion is not trusted at all
    amidst: float = 0.4  # ... and in it, of the blocks around one from which it is bad too
    swamped: float = 0.75  # share from which nothing in a frame is trusted
    torn: float = 1.6  # so many times the line to line jumps it should have: woven lines
    echo: float = 0.9  # likeness from which a band of rows is one row of blocks repeated
    around: int = 6  # how far to either side a badly damaged frame looks for its sources
    reach: int = 45  # how far ahead a good frame is looked for when frames are lost
    still: float = 0.08  # px: a neighbour with less motion than this may be a repeat
    moving: float = 0.4  # px per frame: ... if the others move at least this much
    same: float = 6.0  # a block this close to the one before it in time may be left over
    repeat: float = 0.4  # ... and a frame with this share of such blocks is a repeat
    match_sigma: float = 10.0  # difference from the sources' consensus halving a weight
    second_hand: float = 0.02  # weight of a rebuilt block as a source, next to a recorded one
    stray: float = 8.0  # px: motion this far off the camera's own is halved towards it
    window: int = 11  # px at half size: what a motion has to fit around each spot
    noise: float = 60.0  # a pixel further off than this counts as this much: it is noise
    stay: float = 0.5  # what a motion from nearby has to fit better by
    beyond: float = 4.0  # a block this far, on average, outside all its neighbours is bad
    tint: float = 1.0  # colour this far outside all the neighbours' is noise
    fringe: float = 0.1  # ... plus this much of the colour contrast around it
    shade: float = 6.0  # ... after a drift of the whole picture's colour of up to this much
    again_there: float = 0.35  # a neighbour shows a block's surroundings too if they differ
    #   by less than this share of their contrast ...
    own: float = 10.0  # ... and the block itself by less than this on average
    text: float = 12.0  # OSD changes less than this from one frame to the next
    stands_out: float = 70.0  # ... and has at least this much contrast within 4 px
    overlay: float = 20.0  # a pixel this close to its neighbours, unmoved, is OSD: kept


@dataclass
class Frame:
    """One frame's planes, full range 0..255, chroma at half size."""

    y: Tensor
    u: Tensor
    v: Tensor
    motion: Any = None  # what the flow keeps of this frame
    text: Tensor | None = None  # (h, w) 1 where OSD is drawn in this very frame


@dataclass
class SparkleStats:
    frames: int = 0
    touched: int = 0  # frames with any block rebuilt
    blocks: int = 0  # blocks rebuilt
    lost: int = 0  # frames too damaged to follow their own motion
    longest: int = 0  # the longest run of lost frames
    shares: list[float] = field(default_factory=list)  # share of bad blocks, frame by frame


@dataclass
class _Held:
    raw: Frame
    n: int
    echo: Tensor  # (ny, 1) bool: rows that are one row of blocks, repeated
    bad: Tensor | None = None  # (ny, nx) bool, once judged
    chance: Tensor | None = None  # (ny, nx) each block's chance of being bad, at first sight
    share: float = 0.0
    offsets: list[int] = field(default_factory=list)
    flow: Tensor | None = None
    stale: Tensor | None = None  # (ny, nx) bool: blocks as they were in the frame before
    tidy: Frame | None = None  # with a first repair, to follow motion on
    colour: list[tuple[Tensor, Tensor]] = field(default_factory=list)  # least and most its
    #   neighbours show of u and of v, around each spot


Planes = tuple[Tensor, Tensor, Tensor]
# (centre, neighbours) -> (S, 2, h, w): where each centre pixel is in each neighbour.
FlowFn = Callable[[Frame, list[Frame]], Tensor]


class SparkleRepair:
    """Streaming repair: ``push`` each frame, get the finished ones back in order."""

    WINDOW = (-2, -1, 1, 2)

    def __init__(
        self, blocks: Blocks, net: SparkleNet, flow: FlowFn, cfg: SparkleConfig | None = None
    ) -> None:
        self.b, self.net, self.flow = blocks, net, flow
        self.cfg = cfg or SparkleConfig()
        dev = blocks.keep.device
        self.stats = SparkleStats()
        self.held: dict[int, _Held] = {}
        self.count = 0  # frames taken in
        self.judged = 0  # frames below this have been judged
        self.next = 0  # the next frame to hand out
        self.done: dict[int, tuple[Frame, Tensor]] = {}  # the last ones out; rebuilt blocks
        self._run = 0
        self.osd_near, self.rim = blocks.osd_near, blocks.rim
        # The rim is rebuilt unmoved, which proves nothing about a moving picture there.
        self.rim_blocks = blocks.mean(blocks.rim) > 0
        self.still: Frame | None = None  # the rim as last seen undamaged
        h, w = blocks.h, blocks.w
        self.grid = _grid(w, h, dev)
        self.grid_c = _grid(w // 2, h // 2, dev)

    # --- streaming ---

    def push(self, f: Frame) -> Iterator[Frame]:
        self.held[self.count] = _Held(f, self.count, self._echo(f))
        if self.count:
            last = self.held[self.count - 1].raw
            stale = self._unchanged(f, last)
            self.held[self.count].stale = stale
            if float(stale.float().mean()) < self.cfg.repeat:  # else noise would pass for text
                self._note_text(last, f)
        self.count += 1
        yield from self._advance(end=False)

    def flush(self) -> Iterator[Frame]:
        yield from self._advance(end=True)

    def _advance(self, end: bool) -> Iterator[Frame]:
        last = self.count - 1
        while self.judged <= last and (end or self.judged + 2 <= last):
            self._judge(self.held[self.judged])
            self.judged += 1
        while self.next <= last and self._ready(self.next, end):
            t = self.next
            out, bad = self._rebuild(self.held[t])
            self.done[t] = out, bad
            self.next += 1
            self.done.pop(t - self.cfg.around, None)
            self.held.pop(t - self.cfg.around, None)
            yield out

    def _ready(self, t: int, end: bool) -> bool:
        if t >= self.judged:
            return False
        if end and self.judged == self.count:
            return True
        if self.judged <= t + 2:
            return False
        if self.held[t].share <= self.cfg.again:
            return True
        if self.judged <= t + self.cfg.around:
            return False
        return self._after(t) is not None or self.judged > t + self.cfg.reach

    def _best(self, t: int) -> list[int]:
        """The frames around ``t`` to rebuild it from, as offsets: the least damaged near
        ones, on both sides if there are any."""
        reach = range(1, self.cfg.around + 1)

        def cost(d: int) -> float:
            return self.held[t + d].share + 0.04 * abs(d)

        old = sorted((-d for d in reach if t - d in self.held), key=cost)
        new = sorted((d for d in reach if t + d < self.judged), key=cost)
        half = len(self.WINDOW) // 2
        pick = old[:half] + new[:half]
        rest = sorted(old[half:] + new[half:], key=cost)
        return sorted(pick + rest[: len(self.WINDOW) - len(pick)])

    def _after(self, t: int) -> int | None:
        """The next judged frame that is not lost."""
        for n in range(t + 1, min(self.judged, t + self.cfg.reach + 1)):
            if self.held[n].share < self.cfg.lost:
                return n
        return None

    # --- which blocks are bad ---

    def _around(self, t: int) -> list[int]:
        return [t + d for d in self.WINDOW if 0 <= t + d < self.count]

    def _judge(self, h: _Held) -> None:
        near = self._around(h.n)
        self.stats.frames += 1
        if not near:
            return
        frames = [self.held[n].raw for n in near]
        flow = self.flow(h.raw, [self._look(n) for n in near])
        p, near, flow, frames = self._score(h.raw, near, flow, frames, h.n)
        bad = self._mark(p) | h.echo
        share = float(bad.float().mean())
        if share > self.cfg.again:
            # Many bad blocks mislead the motion: follow it again on a first repair.
            warped = self._warp(flow, frames)
            y, u, v = (self._middle(x) for x in warped[:3])
            tidy = self._paste(h.raw, bad, y, u, v)
            frames = [self.held[n].raw for n in near]
            flow = self.flow(tidy, [self._look(n) for n in near])
            p, near, flow, _ = self._score(h.raw, near, flow, frames, h.n)
            h.tidy = tidy
            bad = self._mark(p) | h.echo
            share = float(bad.float().mean())
        h.bad, h.share, h.offsets, h.flow = bad, share, [n - h.n for n in near], flow
        h.chance = p
        self.stats.shares.append(share)

    def _look(self, n: int) -> Frame:
        """Frame ``n`` as motion is best followed on it: with the least damage."""
        if n in self.done:
            return self.done[n][0]
        o = self.held[n]
        return o.raw if o.tidy is None else o.tidy

    def _score(
        self, raw: Frame, near: list[int], flow: Tensor, frames: list[Frame], t: int
    ) -> tuple[Tensor, list[int], Tensor, list[Frame]]:
        """Each block's chance of being bad, and the neighbours that had a say: when the
        link drops a frame the goggles show the last one again, sparkles and all, and such a
        repeat must not vouch for them."""
        pick = self._moving(near, flow, t)
        if len(pick) < len(near):
            near, frames = [near[i] for i in pick], [frames[i] for i in pick]
            flow = flow[pick]
        warped = self._warp(flow, frames)
        for i, n in enumerate(near):
            stale = self._leftover(t, n)
            others = [j for j, m in enumerate(near) if abs(m - t) > 1]
            if stale is not None and others:
                j = min(others, key=lambda j: abs(near[j] - n))
                m = self.b.paint(stale)
                mc = m[::2, ::2]
                for w, at in zip(warped, (m, mc, mc, m), strict=True):
                    w[i] = torch.where(at, w[j], w[i])
        idx = [min(i, len(near) - 1) for i in range(len(self.WINDOW))]
        x = self.b.measure(raw.y, raw.u, raw.v, *(w[idx] for w in warped))
        return torch.sigmoid(self.net(x[None]))[0], near, flow, frames

    def _note_text(self, last: Frame, f: Frame) -> None:
        """Where OSD is drawn in two frames that follow each other: what of the places where
        the recording ever shows any is the same in both. Elsewhere the scene shows through,
        and a frame can lend it to others."""
        same = ((f.y - last.y).abs() < self.cfg.text).float() * self.osd_near
        # Text stands out from what is around it; plain grass that barely moved does not.
        same = same * (ops.dilate(f.y, 4) + ops.dilate(-f.y, 4) > self.cfg.stands_out).float()
        text = ops.dilate((ops.box_mean(same, 3) > 0.5).float(), 2) * self.osd_near
        last.text = text if last.text is None else torch.maximum(last.text, text)
        f.text = text

    def _echo(self, f: Frame) -> Tensor:
        """Rows of blocks that are no picture but one such row, repeated downwards: now and
        then the goggles fill the rest of a frame that way. Many of its blocks are plain and
        dark and could pass for picture. The pattern comes back every second row; no scene
        does so across its whole width."""
        lag = round(6 * self.b.size)  # a whole number of pixels for both block sizes
        run = round(1.5 * self.b.size) | 1  # rows in one go it takes
        if self.b.h < lag + run:
            return torch.zeros(self.b.ny, 1, dtype=torch.bool, device=f.y.device)
        mean = F.avg_pool2d(f.y[None, None], (1, 33), 1, (0, 16), count_include_pad=False)[0, 0]
        x = (f.y - mean) * (1.0 - self.osd_near)
        a, b = x[:-lag], x[lag:]
        w = (1.0 - self.osd_near[:-lag]) * (1.0 - self.osd_near[lag:])
        aa, bb, ab = ((p * w).sum(1) for p in (a * a, b * b, a * b))
        busy = torch.minimum(aa, bb) > 36.0 * w.sum(1).clamp_min(1)
        like = (ab > self.cfg.echo * (aa * bb).sqrt()) & busy
        solid = F.avg_pool1d(like[None, None].float(), run, 1, run // 2)
        solid = (solid > 0.8).float()  # holds nearly all along
        first = F.pad(F.max_pool1d(solid, run, 1, run // 2), (lag, lag))
        rows = F.max_pool1d(first, lag + 1, 1)[0, 0]  # each such row, and up to its repeat
        return (self.b.rows @ rows[:, None]) > 0.5

    def _unchanged(self, f: Frame, last: Frame) -> Tensor:
        """Blocks that show what they showed one frame earlier. What does not arrive in time
        the goggles leave as it was, sparkles and all, so there the two frames are one and
        the same witness. (On a scene that stands still this is all of it: no harm, the
        frames one further away are asked instead.)"""
        b = self.b
        k, kc = b.share.clamp_min(0.05), b.share_c.clamp_min(0.05)
        d = b.mean((f.y - last.y).abs() * b.keep) / k
        for p, q in ((f.u, last.u), (f.v, last.v)):
            d = torch.maximum(d, b.mean((p - q).abs() * b.keep_c) / kc)
        return d < self.cfg.same

    def _leftover(self, t: int, n: int) -> Tensor | None:
        """Where frames ``t`` and ``n`` next to it are the same witness."""
        if abs(n - t) != 1 or max(n, t) not in self.held:
            return None
        return self.held[max(n, t)].stale

    def _stayed(self, t: int, n: int) -> Tensor | None:
        """Where nothing changed all the way from frame ``t`` to frame ``n``."""
        step = 1 if n > t else -1
        out: Tensor | None = None
        for m in range(t, n, step):
            stale = self._leftover(m, m + step)
            if stale is None:
                return None
            out = stale if out is None else out & stale
        return out

    def _moving(self, near: list[int], flow: Tensor, t: int) -> list[int]:
        """Which of the frames ``near`` are not a repeat of frame ``t``."""
        step = torch.tensor([abs(n - t) for n in near], device=flow.device)
        move = flow.square().sum(1).sqrt()[:, ::8, ::8].flatten(1).median(1).values
        rate = (move / step).amax()
        ok = ((move > self.cfg.still) | (rate < self.cfg.moving)).tolist()
        return [i for i, good in enumerate(ok) if good] or list(range(len(near)))

    def _mark(self, p: Tensor, wary: bool = True) -> Tensor:
        # A block all but covered by OSD cannot be judged: it goes with the ones around it.
        known = (self.b.share > 0.2).float()
        damage = ((p > self.cfg.bad).float() * known).mean() / self.cfg.wary_from
        k = 1.0 - (1.0 - self.cfg.wary) * damage.clamp(max=1.0) if wary else 1.0
        sure = (p > self.cfg.bad * k).float() * known
        around = ops.box_mean(sure, 3) / ops.box_mean(known, 3).clamp_min(1e-3)
        near = (ops.dilate3(sure) > 0) & (p > self.cfg.near * k) & (known > 0)
        return (sure > 0) | near | ((known == 0) & (around > 0.3))

    # --- rebuilding ---

    def _rebuild(self, h: _Held) -> tuple[Frame, Tensor]:
        none = torch.zeros(self.b.ny, self.b.nx, dtype=torch.bool, device=h.raw.y.device)
        if h.bad is None or h.flow is None:
            self._run = 0
            return h.raw, none
        lost = False
        if h.share > self.cfg.again:
            est, lost = self._rebuild_much(h)
        elif h.share == 0:
            est = None  # a clean frame
        else:
            est, h.bad = self._rebuild_little(h, h.bad, h.flow)
        self._run = self._run + 1 if lost else 0
        self.stats.lost += lost
        self.stats.longest = max(self.stats.longest, self._run)
        last = self.held.get(h.n - 1)
        self._see_rim(h.raw, h.bad, None if last is None else last.raw)
        n = int(h.bad.sum())
        if n == 0 or est is None:
            return h.raw, none  # nothing found: the recording, bit for bit
        self.stats.touched += 1
        self.stats.blocks += n
        out = self._paste(h.raw, h.bad, *est, overlay=self._overlay(h))
        return self._recoloured(out, h, est), h.bad

    def _rebuild_little(self, h: _Held, bad: Tensor, flow: Tensor) -> tuple[Planes, Tensor]:
        """An all but clean frame: what it should show, and its bad blocks. On fine edges in
        a shaking picture either look alone doubts good blocks too, so here a block must not
        be cleared by the second look and, unless there was damage just before or after, be
        close to certain, or doubted and next to one that is."""
        flow = self._fill_flow(flow, bad)
        flow = self._settled(h.raw, flow, [self._look(h.n + d) for d in h.offsets])
        est, found, again = self._estimate(h, flow, wary=False)
        if h.chance is None:
            return est, bad
        held = again > self.cfg.cleared
        rough = any(o.share > self.cfg.again for o in self.held.values())
        limit = self.cfg.bad if rough else self.cfg.certain
        sure = ops.dilate3((held & (h.chance > limit)).float()) > 0
        known = self.b.share > 0.2  # the others are all but covered by OSD
        doubted = bad & (~known | (held & (h.chance > self.cfg.bad)))
        bad = (doubted | found) & sure
        return est, (bad & ~self._elsewhere(h, bad)) | h.echo

    def _elsewhere(self, h: _Held, bad: Tensor) -> Tensor:
        """Which of the ``bad`` blocks show something real after all: the frame before or
        after has it too, not far away. A thin pole against the sky stands out as much as
        noise does, and is as hard to follow, but noise is never seen twice."""
        cfg, at = self.cfg, bad.nonzero()
        out = torch.zeros_like(bad)
        others = [n for n in (h.n - 1, h.n + 1, h.n - 2, h.n + 2) if n in self.held]
        if len(at) == 0 or not others:
            return out
        r = round(self.b.size * 0.75)  # at half size: what is looked for is 3 blocks across
        c, far = max(1, round(self.b.size * 0.28)), round(self.b.size * 1.9)
        edge = r + far

        def cut(p: Tensor, reach: int) -> Tensor:
            p = F.pad(p[None], (edge,) * 4, mode="replicate")[0]
            line = torch.arange(-reach, reach, device=p.device)
            y, x = (((at[:, i] + 0.5) * self.b.size / 2).long() + edge for i in (0, 1))
            y = y.clamp(max=p.shape[1] - edge)[:, None] + line
            x = x.clamp(max=p.shape[2] - edge)[:, None] + line
            return p[:, y[:, :, None], x[:, None, :]].transpose(0, 1)  # (k, 3, 2 reach, ..)

        def half(f: Frame) -> Tensor:
            return torch.stack((ops.area_half(f.y), f.u, f.v))

        k = len(at)
        here = cut(half(h.raw), r)
        mean = here.mean((2, 3), keepdim=True)
        here = here - mean
        contrast = here.square().mean((2, 3)).amax(1).sqrt()
        least = torch.full_like(contrast, torch.inf)
        core = torch.full_like(contrast, torch.inf)
        size = here[0].numel()
        for n in others:
            wide = cut(half(self.held[n].raw), r + far) - mean
            flat = wide.reshape(1, k * 3, *wide.shape[2:])
            same = F.conv2d(flat, here, groups=k)[0]
            power = F.avg_pool2d(wide.square().sum(1, keepdim=True), 2 * r, 1)[:, 0] * (4 * r * r)
            off = (power - 2.0 * same).flatten(1)
            best, i = off.min(1)
            miss = ((best + here.square().sum((1, 2, 3))) / size).clamp_min(0.0).sqrt()
            dy, dx = i // same.shape[-1], i % same.shape[-1]
            line = torch.arange(2 * r, device=i.device)
            rows, cols = dy[:, None] + line, dx[:, None] + line
            every = torch.arange(k, device=i.device)[:, None, None]
            seen = wide.transpose(0, 1)[:, every, rows[:, :, None], cols[:, None, :]]
            mid = slice(r - c, r + c)
            own = (seen.transpose(0, 1) - here)[:, :, mid, mid].abs().mean((2, 3)).amax(1)
            stale = self._stayed(h.n, n)
            if stale is not None:  # noise can stay from one frame to the next, and on
                miss = torch.where(stale[at[:, 0], at[:, 1]], torch.inf, miss)
            core = torch.where(miss < least, own, core)
            least = torch.minimum(miss, least)
        out[at[:, 0], at[:, 1]] = (least < (cfg.again_there * contrast).clamp_min(cfg.own)) & (
            core < cfg.own
        )
        return out

    def _rebuild_much(self, h: _Held) -> tuple[Planes | None, bool]:
        """A badly damaged frame: what it should show, and whether nothing of it was left to
        go by. Its first judgement was made next to frames that may be damaged as badly, and
        its motion followed through the damage. So start from a picture filled in from the
        frames before and after, and follow and judge again on the best frames around."""
        srcs = self._bridge(h, self._after(h.n))
        if not srcs or h.bad is None:
            return None, True
        y, u, v = self._blend(srcs)[:3]
        whole: Planes = y, u, v
        overlay = self._overlay(h)
        first, est = h.bad, whole
        near = [h.n + d for d in self._best(h.n)]
        for last in (False, True):
            rough = self._paste(h.raw, h.bad, *est, overlay=overlay)
            flow = self.flow(rough, [self._look(n) for n in near])
            pick = self._moving(near, flow, h.n)
            near, flow = [near[i] for i in pick], flow[pick]
            there = self.b.paint(ops.dilate3(h.bad.float())) > 0
            flow = torch.where(there, self._even(flow), flow)
            flow = self._settled(h.raw, flow, [self._look(n) for n in near])
            h.offsets = [n - h.n for n in near]
            est, bad, _ = self._estimate(h, flow, wary=True)
            h.bad = bad | (first & self.rim_blocks) | h.echo
            h.share = float(h.bad.float().mean())
            if h.share >= self.cfg.lost and not last:
                h.share = max(h.share, float(first.float().mean()))
                h.bad = self._grown(first | h.bad)
                if self._torn(h.raw, whole, h.bad):
                    h.bad = torch.ones_like(h.bad)
                return whole, True
        if self._torn(h.raw, whole, h.bad):
            h.bad, h.share = torch.ones_like(h.bad), 1.0
            return whole, True
        if h.share >= self.cfg.lost:
            h.bad = self._grown(h.bad)
        return est, False

    def _grown(self, bad: Tensor) -> Tensor:
        """What looks fine in the midst of the damage is not to be trusted either: noise that
        slips through here is carried on into the frames bridged from this one."""
        if float(bad.float().mean()) >= self.cfg.swamped:
            return torch.ones_like(bad)
        for _ in range(4):
            bad = bad | (ops.box_mean(bad.float(), 5) > self.cfg.amidst)
        return bad

    def _torn(self, f: Frame, whole: Planes, bad: Tensor) -> bool:
        """Whether what is left of a frame is no picture either: now and then the goggles
        weave lines of two frames together. Then it jumps up and down every half block, all
        over, where the frames before and after do not."""
        k = round(self.b.size / 2)

        def comb(y: Tensor) -> Tensor:
            s = F.avg_pool2d(y[None, None], (3, 15), 1, (1, 7))[0, 0]
            d = torch.zeros_like(y)
            d[k:-k] = (s[k:-k] - (s[2 * k :] + s[: -2 * k]) / 2).abs()
            return self.b.mean(d * self.b.keep)

        a, b = comb(f.y), comb(whole[0])
        seen = ~bad & (a + b > 2.0)
        if int(seen.sum()) < 50:
            return False
        return float((a[seen] / b[seen].clamp_min(0.5)).median()) > self.cfg.torn

    def _see_rim(self, f: Frame, bad: Tensor, last: Frame | None) -> None:
        if self.still is None:
            self.still = Frame(f.y.clone(), f.u.clone(), f.v.clone())
        ok = (self._soft(bad) == 0) & (self.rim > 0)
        if last is not None:  # noise missed in the rim is gone a frame later
            step = (f.u - last.u).abs() + (f.v - last.v).abs()
            step = (f.y - last.y).abs() + F.interpolate(step[None, None], scale_factor=2)[0, 0]
            ok = ok & (step < self.cfg.overlay)
        half = F.max_pool2d(1.0 - ok[None, None].float(), 2)[0, 0] == 0
        s = self.still
        s.y = torch.where(ok, f.y, s.y)
        s.u, s.v = torch.where(half, f.u, s.u), torch.where(half, f.v, s.v)

    def _estimate(self, h: _Held, flow: Tensor, wary: bool) -> tuple[Planes, Tensor, Tensor]:
        """The picture as the neighbours have it, the blocks that are bad next to it (next to
        neighbours whose own bad blocks are known by now and filled in), and each one's
        chance of being bad."""
        srcs = [self._source(h, h.n + d, f) for d, f in zip(h.offsets, flow, strict=True)]
        y, u, v, wy, wu, wv, good = self._blend(srcs)
        gc = ops.area_half(good)
        tidy = (y + (wy - y) * good, u + (wu - u) * gc, v + (wv - v) * gc)
        idx = [min(i, len(srcs) - 1) for i in range(len(self.WINDOW))]
        seen = good.amax(0, keepdim=True).expand_as(good)[idx]
        ty, tu, tv = (w[idx] for w in tidy)
        x = self.b.measure(h.raw.y, h.raw.u, h.raw.v, ty, tu, tv, seen)
        p = torch.sigmoid(self.net(x[None]))[0]
        bad = self._mark(p, wary)
        # Parts of the quad itself do not move with the picture: what the neighbours show
        # right there, unmoved, is no noise either.
        hide = ops.area_half(torch.stack([self._soft(b) for _, b, _, _ in srcs])) > 0
        h.colour = [
            _span(torch.cat((t, torch.where(hide, t, torch.stack(o)))))
            for t, o in zip(tidy[1:], ([s[0].u for s in srcs], [s[0].v for s in srcs]), strict=True)
        ]
        if wary:  # faint noise blocks: not much out of place, but nowhere in the others
            bare = self.b.keep if h.raw.text is None else 1.0 - h.raw.text  # no OSD now
            beyond = self.b.mean(_outside(h.raw.y, *_span(tidy[0])) * bare)
            bad = bad | (beyond > self.cfg.beyond * self.b.mean(bare).clamp_min(0.2))
        return (y, u, v), bad & ~self.rim_blocks, p

    def _recoloured(self, f: Frame, h: _Held, est: Planes) -> Frame:
        """``f`` without the faint patches of colour that are left: noise often spares a
        block's brightness. Colour is soft, so what the neighbours show of it can stand in
        without a trace, and a small deviation from all of them is enough to go by."""
        if not h.colour:
            return f
        cfg, tint = self.cfg, []
        off = torch.zeros_like(f.u)
        for p, q, (lo, hi) in zip((f.u, f.v), est[1:], h.colour, strict=True):
            d = (p - q).clamp(-cfg.shade, cfg.shade)  # the whole picture's colour may drift
            drift = ops.gaussian(d, 16.0)
            # At the edge of something colourful a small shift alone makes a difference.
            edge = ops.dilate(hi, 2) + ops.dilate(-lo, 2)
            far = ops.box_mean(_outside(p - drift, lo, hi), 3) - cfg.fringe * edge
            off = torch.maximum(off, far)
            tint.append(q + drift)
        osd = 1.0 - self.b.keep if f.text is None else f.text
        clear = (F.max_pool2d(osd[None, None], 2)[0, 0] == 0) & (self.rim[::2, ::2] == 0)
        if h.bad is not None and h.share <= cfg.again:  # all but clean: only next to damage
            clear &= ops.area_half(self.b.paint(ops.dilate3(h.bad.float()))) > 0
        m = ops.box_mean(ops.dilate(((off > cfg.tint) & clear).float(), 3), 3) * clear
        return Frame(f.y, f.u + (tint[0] - f.u) * m, f.v + (tint[1] - f.v) * m, text=f.text)

    def _source(self, h: _Held, n: int, flow: Tensor) -> tuple[Frame, Tensor, Tensor, float]:
        """Frame ``n`` to rebuild frame ``h`` from: finished if it is, else as recorded."""
        if n in self.done:
            f, bad = self.done[n]
        else:
            o = self.held[n]
            f = o.raw
            bad = torch.zeros_like(self.b.share, dtype=torch.bool) if o.bad is None else o.bad
        stale = self._leftover(h.n, n)
        return f, bad if stale is None else bad | stale, flow, 1.0 / abs(n - h.n)

    def _overlay(self, h: _Held) -> tuple[Tensor, Planes, Tensor] | None:
        """The OSD over the damage: the goggles draw it after decoding, so it is never damaged
        itself. It is where the recorded frames before and after show the same without
        following the motion. Returned: where, what it looks like (taken from those frames,
        where its colour is not mixed with the damage's), and where that colour is known."""
        # On both sides: a repeated frame shows the same damage, but only on one.
        before = [self.held[n] for n in (h.n - 1, h.n - 2) if n in self.held]
        after = [self.held[n] for n in (h.n + 1, h.n + 2) if n in self.held]
        if not before or not after:
            return None
        near = before + after
        ys = torch.stack([o.raw.y for o in near])
        same = ((ys - h.raw.y).abs() < self.cfg.overlay).float()
        still = (same[: len(before)].amax(0) * same[len(before) :].amax(0)) * self.osd_near
        still = still * (same.sum(0) >= min(3, len(near)))  # noise can match one or two
        # A stroke is more than a pixel; a chance match in the noise is not.
        where = (ops.box_mean(still, 3) > 0.4).float() * still
        y = (ys * same).sum(0) / same.sum(0).clamp_min(1.0)
        good = [torch.ones_like(self.b.share) if o.bad is None else ~o.bad for o in near]
        good_c = self.b.paint(torch.stack([g.float() for g in good]))[:, ::2, ::2]
        total = good_c.sum(0)
        u, v = (
            (torch.stack(p) * good_c).sum(0) / total.clamp_min(1.0)
            for p in ([o.raw.u for o in near], [o.raw.v for o in near])
        )
        return where, (y, u, v), total > 0

    def _bridge(self, h: _Held, b: int | None) -> list[tuple[Frame, Tensor, Tensor, float]]:
        """Sources for a frame that cannot be trusted: the last finished frame and frame
        ``b`` after it, with the motion between those two spread evenly over the gap."""
        t, a = h.n, h.n - 1
        zero = torch.zeros_like(self.grid)
        before = self.done.get(a)
        after = None if b is None else self.held.get(b)
        if before is None and after is None:
            return []
        if after is None or after.bad is None:
            return [] if before is None else [(*before, zero, 1.0)]
        if before is None:
            return [(after.raw, after.bad, zero, 1.0)]
        old = before[0]
        whole = self._look(after.n)
        if after.share > 0 and after.tidy is None:
            whole = self._paste(whole, after.bad, old.y, old.u, old.v)
        # Where the later frame is damaged the motion found is a guess: go by what is around.
        fwd = self._steady(self.flow(old, [whole]), after.bad)[0]
        back = self._steady(self.flow(whole, [old]), after.bad)[0]
        k = 1.0 / ((b or t + 1) - a)
        to_before = -(1 - k) * k * fwd + k * k * back
        to_after = (1 - k) ** 2 * fwd - k * (1 - k) * back
        # The finished frame counts as whole here: a lost one has nothing better.
        fine = torch.zeros_like(after.bad)
        return [(old, fine, to_before, 1.0 - k), (after.raw, after.bad, to_after, k)]

    def _even(self, flow: Tensor) -> Tensor:
        """The motion without its smallest wrinkles (each block's median among the ones
        around it), so that what is rebuilt has no torn edges."""
        s, (h, w) = len(flow), flow.shape[-2:]
        small = F.interpolate(flow, size=(h // 8, w // 8), mode="area")
        near = F.unfold(F.pad(small, (1, 1, 1, 1), mode="replicate"), 3)
        small = near.view(s, 2, 9, h // 8, w // 8).median(2).values
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)

    def _settled(self, f: Frame, flow: Tensor, frames: list[Frame]) -> Tensor:
        """The motion, with each spot free to move as one nearby does if that fits the
        recording around it better. Something close, such as a pole in front of grass, moves
        on its own: motion evened out across its edge would bend it. Noise fits no motion, so
        it has no say."""
        cfg, step = self.cfg, round(self.b.size / 2)  # a block, at half size
        half = [ops.area_half(f.y), f.u, f.v]
        there = [
            torch.stack(p)[:, None]
            for p in zip(*((ops.area_half(o.y), o.u, o.v) for o in frames), strict=True)
        ]
        keep = ops.area_half(1.0 - self.osd_near)
        den = ops.box_mean(keep, cfg.window).clamp_min(0.02)
        flow = ops.area_half(flow)

        def misfit(m: Tensor) -> Tensor:
            at = _norm(self.grid_c + m * 0.5)
            off = torch.zeros_like(m[:, 0])
            for p, q in zip(half, there, strict=True):
                w = F.grid_sample(q, at, padding_mode="border", align_corners=True)[:, 0]
                off += (w - p).abs()
            return ops.box_mean(off.clamp(max=cfg.noise) * keep, cfg.window) / den

        least = misfit(flow)
        for reach in (8, 4, 2, 1, 3):  # blocks
            start = flow
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                m = _shifted(start, dy * reach * step, dx * reach * step)
                off = misfit(m) + cfg.stay
                better = off < least
                flow = torch.where(better[:, None], m, flow)
                least = torch.where(better, off, least)
        return flow.repeat_interleave(2, -2).repeat_interleave(2, -1)

    def _steady(self, flow: Tensor, bad: Tensor) -> Tensor:
        """The motion of a whole picture, smooth and led by its good blocks: a camera's
        motion is, and a picture carried over a gap must not come out torn."""
        good = 1.0 - bad.float()
        small = torch.stack([torch.stack([self.b.mean(c) for c in f]) for f in self._even(flow)])
        out = (small * good).sum((-2, -1), keepdim=True) / good.sum().clamp_min(1e-6)
        out = out.expand_as(small)
        for sigma in (12.0, 5.0, 2.0):  # the nearest good blocks have the last word
            den = ops.gaussian(good, sigma)
            est = ops.gaussian((small * good).flatten(0, 1), sigma).view_as(small)
            sure = (den / 0.3).clamp(max=1.0)
            out = out + (est / den.clamp_min(1e-6) - out) * sure
        # Motion followed across damage can go wild: far from what the camera as a whole
        # did, the whole has the say.
        whole = self._camera(small, good)
        off = (out - whole).square().sum(1, keepdim=True).sqrt()
        out = whole + (out - whole) / (1.0 + (off / self.cfg.stray) ** 2)
        return F.interpolate(out, size=flow.shape[-2:], mode="bilinear", align_corners=False)

    def _camera(self, cells: Tensor, good: Tensor) -> Tensor:
        """The one smooth motion (a quadratic in x and y) most good cells agree on."""
        ny, nx = good.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, ny, device=good.device),
            torch.linspace(-1, 1, nx, device=good.device),
            indexing="ij",
        )
        a = torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y], -1).view(1, -1, 6)
        v = cells.flatten(2).transpose(1, 2)  # (S, cells, 2)
        w = good.reshape(1, -1, 1).expand(len(cells), -1, 1)
        eye = 1e-3 * torch.eye(6, device=good.device)
        fit = v
        for _ in range(6):
            left = (a * w).transpose(1, 2) @ a + eye
            fit = a @ torch.linalg.solve(left, (a * w).transpose(1, 2) @ v)
            miss = (v - fit).square().sum(-1, keepdim=True)
            w = good.reshape(1, -1, 1) / (1.0 + miss / 2.0)
        return fit.transpose(1, 2).view_as(cells)

    def _fill_flow(self, flow: Tensor, bad: Tensor) -> Tensor:
        """The motion under bad blocks, from the good ones around them."""
        good = 1.0 - ops.dilate3(bad.float())
        small = torch.stack([torch.stack([self.b.mean(c) for c in f]) for f in flow])
        need = good < 0.5
        mean = (small * good).sum((-2, -1), keepdim=True) / good.sum().clamp_min(1e-6)
        out = torch.where(need, mean, small)
        for sigma in (1.0, 3.0, 8.0):
            den = ops.gaussian(good, sigma)
            est = ops.gaussian((small * good).flatten(0, 1), sigma).view_as(small)
            use = need & (den > 0.02)
            out = torch.where(use, est / den.clamp_min(1e-6), out)
            need = need & ~use
        full = F.interpolate(out, size=flow.shape[-2:], mode="bilinear", align_corners=False)
        return torch.where(self.b.paint(good) > 0.5, flow, full)

    def _warp(
        self, flow: Tensor, frames: list[Frame], keep: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``frames`` moved onto the centre frame, and where each shows picture (``keep``)."""
        s, (h, w) = len(frames), (self.b.h, self.b.w)
        e = float(RIM_BELOW)
        g = _norm(_indoors(self.grid + flow, e))
        gc = _norm(_indoors(self.grid_c + ops.area_half(flow) * 0.5, e / 2))
        area = self.b.keep if keep is None else keep

        def take(p: list[Tensor], at: Tensor, mode: str) -> Tensor:
            return F.grid_sample(
                torch.stack(p)[:, None], at, mode=mode, padding_mode="border", align_corners=True
            )[:, 0]

        seen = F.grid_sample(
            area.expand(s, 1, h, w),
            _norm(self.grid + flow),
            padding_mode="zeros",
            align_corners=True,
        )[:, 0]
        return (
            take([f.y for f in frames], g, "bicubic"),
            take([f.u for f in frames], gc, "bilinear"),
            take([f.v for f in frames], gc, "bilinear"),
            seen.clamp(0.0, 1.0),
        )

    @staticmethod
    def _middle(x: Tensor) -> Tensor:
        s = x.sort(0).values
        return s[1:-1].mean(0) if len(s) > 2 else s.mean(0)

    def _blend(self, srcs: list[tuple[Frame, Tensor, Tensor, float]]) -> tuple[Tensor, ...]:
        """The sources' good blocks, warped and averaged; one that disagrees with the rest
        counts less, and a finished frame's rebuilt blocks count only where no recorded one
        is good. Returns the planes, the warped sources and where each is good."""
        flow = torch.stack([f for _, _, f, _ in srcs]) * (1.0 - self.rim)
        text = torch.stack([self.osd_near if f.text is None else f.text for f, _, _, _ in srcs])
        shown = (1.0 - text) * (1.0 - self.rim)
        wy, wu, wv, seen = self._warp(flow, [f for f, _, _, _ in srcs], shown[:, None])
        seen = torch.where(self.rim > 0, 1.0 - text, seen)
        bad = F.grid_sample(
            torch.stack([self._soft(b) for _, b, _, _ in srcs])[:, None],
            _norm(self.grid + flow),
            padding_mode="border",
            align_corners=True,
        )[:, 0]
        good = ((seen > 0.98) & (bad < 0.02)).float()
        k = torch.tensor([x for _, _, _, x in srcs], device=wy.device)[:, None, None]
        # Finished frames hold no bad blocks, so they may stand in anywhere, if need be.
        done = [any(f is d for d, _ in self.done.values()) for f, _, _, _ in srcs]
        safe = torch.tensor(done, device=wy.device, dtype=torch.float32)[:, None, None]
        w = torch.maximum(good, self.cfg.second_hand * safe * (seen > 0.98)) * k
        hole = w.sum(0) < 1e-3
        off = torch.zeros_like(w)
        for p in (wy, wu, wv):
            q = ops.gaussian(p, 1.2 if p is wy else 0.8)
            wq = w if p is wy else ops.area_half(w)
            if len(srcs) == 2:  # a gap bridged: the first, a finished frame, is the sure one
                mean = q[0]
            else:  # the middle one of those that show it: one missed sparkle has no say
                usable = torch.where(wq > 1e-4, q, torch.full_like(q, torch.nan))
                mean = usable.nanmedian(0).values.nan_to_num(0.0)
            d = (q - mean).abs()
            off += d if p is wy else F.interpolate(d[:, None], scale_factor=2)[:, 0]
        w = w / (1.0 + (off / self.cfg.match_sigma) ** 2)
        w = w + 1e-9
        wc = ops.area_half(w)
        y, u, v = ((a * p).sum(0) / a.sum(0) for a, p in ((w, wy), (wc, wu), (wc, wv)))
        # Where no frame shows the picture (behind the OSD, past the border): what is around.
        y = self._fill(y, hole)
        hole = F.max_pool2d(hole[None, None].float(), 2)[0, 0] > 0
        return (
            y,
            self._fill(u, hole),
            self._fill(v, hole),
            wy,
            wu,
            wv,
            good,
        )

    @staticmethod
    def _fill(x: Tensor, hole: Tensor) -> Tensor:
        known = 1.0 - hole.float()
        out = x
        # Small holes from next to them, what is left from ever farther away.
        planes = torch.stack((x * known, known))[None]
        size = x.shape
        for _ in range(6):
            planes = F.avg_pool2d(planes, 3, 2, 1, count_include_pad=False)
            up = F.interpolate(planes, size=size, mode="bilinear", align_corners=False)[0]
            use = hole & (up[1] > 0.02)
            out = torch.where(use, up[0] / up[1].clamp_min(1e-6), out)
            hole = hole & ~use
        return out

    def _soft(self, bad: Tensor) -> Tensor:
        """A block map as a picture, reaching just past each block (the recording's own
        scaling and compression smear a sparkle by a pixel or two)."""
        return ops.box_mean(ops.dilate(self.b.paint(bad.float()), 2), 3)

    def _paste(
        self,
        f: Frame,
        bad: Tensor,
        y: Tensor,
        u: Tensor,
        v: Tensor,
        overlay: tuple[Tensor, Planes, Tensor] | None = None,
    ) -> Frame:
        m = self._soft(bad)
        mc = F.max_pool2d(m[None, None], 2)[0, 0]
        if self.still is not None:
            rim, rim_c = self.rim > 0, self.rim[::2, ::2] > 0
            y = torch.where(rim, self.still.y, y)
            u, v = torch.where(rim_c, self.still.u, u), torch.where(rim_c, self.still.v, v)
        if overlay is None:
            m = m * self.b.keep
        else:
            where, (osd_y, osd_u, osd_v), known = overlay
            y = y + (osd_y - y) * where
            # Chroma under OSD strokes: theirs, unless less of the spot is OSD.
            theirs = (ops.area_half(where) >= 0.75) & known
            u, v = torch.where(theirs, osd_u, u), torch.where(theirs, osd_v, v)
        return Frame(
            (f.y + (y - f.y) * m).clamp(0, 255),
            (f.u + (u - f.u) * mc).clamp(0, 255),
            (f.v + (v - f.v) * mc).clamp(0, 255),
            text=f.text,
        )


def _span(x: Tensor) -> tuple[Tensor, Tensor]:
    """The least and the most (S, h, w) shows within a pixel of each spot."""
    return -ops.dilate((-x).amax(0), 1), ops.dilate(x.amax(0), 1)


def _outside(x: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    return (x - hi).clamp_min(0.0) + (lo - x).clamp_min(0.0)


def _shifted(x: Tensor, dy: int, dx: int) -> Tensor:
    """``x`` as it is ``dy`` rows down and ``dx`` columns to the right, held at the border."""
    h, w = x.shape[-2:]
    row = (torch.arange(h, device=x.device) + dy).clamp(0, h - 1)
    col = (torch.arange(w, device=x.device) + dx).clamp(0, w - 1)
    return x[..., row, :][..., col]


def _grid(w: int, h: int, device: torch.device) -> Tensor:
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([x, y])


def _indoors(pos: Tensor, edge: float) -> Tensor:
    """Positions outside the picture brought in to ``edge`` pixels from its border."""
    size = torch.tensor(pos.shape[-1:-3:-1], device=pos.device, dtype=pos.dtype)[:, None, None]
    pos = torch.where(pos < 0, torch.full_like(pos, edge), pos)
    return torch.where(pos > size - 1, size - 1 - edge, pos)


def _norm(pos: Tensor) -> Tensor:
    """(S, 2, h, w) pixel positions -> grid_sample's (S, h, w, 2), align_corners=True."""
    h, w = pos.shape[-2:]
    return torch.stack((pos[:, 0] * (2.0 / (w - 1)) - 1.0, pos[:, 1] * (2.0 / (h - 1)) - 1.0), -1)
