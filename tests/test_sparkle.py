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
    return np.asarray(smooth + 40.0, np.float32)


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
        # Away from any bad block next to nothing changed.
        far = torch.nn.functional.max_pool2d(
            torch.from_numpy(masks[i].astype(np.float32))[None, None], 21, 1, 10
        )[0, 0].numpy()
        kept = out[i].y.numpy()[far == 0] == frames[i][far == 0]
        assert kept.mean() > 0.98, i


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


def test_a_frame_woven_from_two_is_told_from_a_whole_one() -> None:
    """Seen in a recording: every other half block line from an older frame."""
    clean = _clean(5)
    woven = clean[4].copy()
    lines = np.arange(H) // 4 % 2 == 1
    woven[lines] = np.roll(clean[0], 14, axis=1)[lines]
    _, _, repair = _run(clean)
    grey = torch.full((H // 2, W // 2), 128.0)
    none = torch.zeros(repair.b.ny, repair.b.nx, dtype=torch.bool)

    def torn(y: np.ndarray) -> bool:
        whole = torch.from_numpy(clean[4]), grey, grey
        return repair._torn(sp.Frame(torch.from_numpy(y), grey, grey), whole, none)

    assert torn(woven) and not torn(clean[4]) and not torn(clean[3])


def test_a_row_of_blocks_repeated_downwards_is_found() -> None:
    frames = _clean(9)
    size, truth = 8, frames[4].copy()
    top = 15 * size
    lines = np.arange(top, H)
    # Two rows of blocks, over and over: dark, with something in them here and there.
    band = np.full((2 * size, W), 45.0, np.float32)
    band[:, 100:140] = 60 + 90 * np.random.default_rng(5).random((len(band), 40), np.float32)
    frames[4][top:] = band[(lines - top) % (2 * size)]
    _, out, repair = _run(frames)
    for i in (0, 3, 4):
        grey = torch.full((H // 2, W // 2), 128.0)
        echo = repair._echo(sp.Frame(torch.from_numpy(frames[i]), grey, grey))[:, 0]
        assert echo.any() == (i == 4)
    assert echo[15:28].all() and not echo[:14].any()
    assert np.abs(out[4].y.numpy() - truth)[top + 4 : H - 12, 8:-8].mean() < 8


def test_an_island_in_a_frame_of_noise_is_not_trusted() -> None:
    _, _, repair = _run(_clean(9))
    bad = torch.ones(repair.b.ny, repair.b.nx, dtype=torch.bool)
    bad[8:16, 10:13] = False  # noise that passed for picture, three blocks wide
    assert repair._grown(bad).all()
    half = torch.zeros_like(bad)
    half[:, : repair.b.nx // 2] = True
    assert not repair._grown(half)[:, repair.b.nx // 2 + 2 :].any()


def test_a_mere_doubt_in_a_clean_frame_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    given, _, repair = _run(_clean(5))
    shape = (repair.b.ny, repair.b.nx)
    first, second = torch.zeros(shape), torch.zeros(shape)
    first[4, 4] = 0.6  # a doubt on its own: a fine edge that shook
    first[4, 9], first[4, 10], first[4, 11] = 0.95, 0.5, 0.01  # noise, and what is next to it
    first[9, 4] = 0.95  # cleared by the second look
    second[4, 4] = second[4, 9] = second[4, 10] = second[9, 12] = 0.9
    planes = (given[2].y, given[2].u, given[2].v)
    monkeypatch.setattr(repair, "_estimate", lambda *a, **k: (planes, second > 0.25, second))
    h = sp._Held(given[2], 2, torch.zeros(repair.b.ny, 1, dtype=torch.bool))
    monkeypatch.setattr(repair, "_settled", lambda f, flow, frames: flow)
    monkeypatch.setattr(repair, "_elsewhere", lambda h, bad: torch.zeros_like(bad))
    h.chance, flow = first, torch.zeros(4, 2, H, W)
    _, bad = repair._rebuild_little(h, first > 0.25, flow)
    assert bad.nonzero().tolist() == [[4, 9], [4, 10]]
    repair.held[max(repair.held)].share = 0.2  # with damage close by a doubt is enough
    _, bad = repair._rebuild_little(h, first > 0.25, flow)
    assert bad.nonzero().tolist() == [[4, 4], [4, 9], [4, 10]]


def test_where_text_flashes_the_picture_is_not_smeared() -> None:
    """The mask covers wherever OSD is ever drawn; while none is, the scene is lent there."""
    frames = _clean(9)
    truth = [f.copy() for f in frames]
    masks = [_sparkle(f, 0.1, i) for i, f in enumerate(frames)]
    osd = np.zeros((H, W), bool)
    for x in range(60, 200, 12):
        osd[96:120, x : x + 5] = True
    _, out, _ = _run(frames, osd)
    for i in range(2, 7):
        hit = masks[i] & osd
        assert np.abs(out[i].y.numpy() - truth[i])[hit].mean() < 8, i


def test_the_ground_between_osd_strokes_is_not_masked() -> None:
    pytest.importorskip("cv2")
    from types import SimpleNamespace

    from anahd.gpu.digital import strokes

    rng = np.random.default_rng(3)
    samples = [rng.integers(60, 180, (H, W)).astype(np.uint8) for _ in range(20)]
    for s in samples:
        s[96:124, 56:144] = 20
        for x in (60, 90, 120):
            s[100:120, x : x + 4] = 250
    wide = np.zeros((H, W), bool)
    wide[90:130, 50:150] = True  # as the OSD finder draws it: strokes and ground
    got = strokes(SimpleNamespace(osd=wide, samples=samples))  # type: ignore[arg-type]
    assert got[100:120, 60:64].all() and got[100:120, 120:124].all()
    assert not got[104:116, 72:84].any()  # between two strokes
    none = strokes(SimpleNamespace(osd=np.zeros((H, W), bool), samples=samples))  # type: ignore[arg-type]
    assert not none.any()


def test_something_close_keeps_its_own_motion() -> None:
    """A pole in front of grass moves on its own. Where the motion found misses that, it is
    taken over from the part of the pole where it does not."""
    _, _, repair = _run(_clean(3))
    grass, grey = _clean(2), torch.full((H // 2, W // 2), 128.0)
    pole = 6  # pixels to the right, where the grass goes 3 to the left and 1 up
    for i, y in enumerate(grass):
        y[:, 150 + pole * i : 174 + pole * i] = 200.0
        _sparkle(y, 0.1, i)
    now, then = (sp.Frame(torch.from_numpy(y), grey, grey) for y in grass)
    flow = torch.tensor([-3.0, -1.0])[None, :, None, None].repeat(1, 1, H, W)
    flow[0, 0, 160:, 146:178] = pole  # found along its lower part only
    with torch.inference_mode():
        out = repair._settled(now, flow, [then])[0, 0]
    right = (out - pole).abs() < 0.5
    assert float(right[20:150, 152:172].float().mean()) > 0.8  # the rest is flat: no matter
    assert float(right[20:150, 20:120].float().mean()) < 0.05


def test_a_faint_patch_of_colour_goes() -> None:
    """Noise often spares a block's brightness and only tints it."""
    frames = _clean(9)
    for i, f in enumerate(frames):
        _sparkle(f, 0.06, i)
    grey = torch.full((H // 2, W // 2), 128.0)
    given = [sp.Frame(torch.from_numpy(y), grey.clone(), grey.clone()) for y in frames]
    given[4].u[40:44, 80:88] += 10.0
    index = {id(f): i for i, f in enumerate(given)}
    blocks = sp.Blocks(W, H, 8.0, torch.ones(H, W))
    repair = sp.SparkleRepair(blocks, sp.load_net(torch.device("cpu")), _flow(index))
    with torch.inference_mode():
        out = [g for f in given for g in repair.push(f)] + list(repair.flush())
    assert float((out[4].u[40:44, 80:88] - 128.0).abs().max()) < 1.5


def test_what_the_next_frame_shows_nearby_is_no_noise() -> None:
    """A thin pole that jumps between frames looks out of place; noise is never seen twice."""
    clean = [np.full((H, W), 180.0, np.float32) for _ in range(3)]
    for i, f in enumerate(clean):
        f[:, 100 + 6 * i : 104 + 6 * i] = 10.0  # against the sky
    clean[1][80:88, 200:208] = np.random.default_rng(3).uniform(0, 255, (8, 8))
    grey = torch.full((H // 2, W // 2), 128.0)
    given = [sp.Frame(torch.from_numpy(y), grey, grey) for y in clean]
    repair = sp.SparkleRepair(
        sp.Blocks(W, H, 8.0, torch.ones(H, W)), sp.load_net(torch.device("cpu")), _flow({})
    )
    none = torch.zeros(repair.b.ny, 1, dtype=torch.bool)
    for n, frame in enumerate(given):
        repair.held[n] = sp._Held(frame, n, none)
    bad = torch.zeros(repair.b.ny, repair.b.nx, dtype=torch.bool)
    bad[10, 13] = bad[10, 25] = bad[0, 13] = True  # the pole, the noise, the pole at the top
    assert repair._elsewhere(repair.held[1], bad).nonzero().tolist() == [[0, 13], [10, 13]]
    repair.held[1].stale = repair.held[2].stale = bad  # but not if it may be a leftover
    assert not repair._elsewhere(repair.held[1], bad).any()


def test_noise_that_stays_for_three_frames_is_still_noise() -> None:
    """What does not arrive the goggles leave as it was: the frame two away shows it too."""
    frames = _clean(12)
    truth = [f.copy() for f in frames]
    rng = np.random.default_rng(7)
    spots = [
        (slice(8 * r, 8 * r + 8), slice(8 * c, 8 * c + 8)) for r, c in rng.integers(3, 26, (6, 2))
    ]
    for at in spots:
        noise = rng.uniform(0, 256, (8, 8))
        for f in frames[5:8]:
            f[at] = noise
    _, out, _ = _run(frames)
    for i in (5, 6, 7):
        for at in spots:
            assert np.abs(out[i].y.numpy()[at] - truth[i][at]).mean() < 20, (i, at)
