"""Cards whose half-precision convolutions return NaN (GeForce GTX 16 and its siblings) run in
full precision. The GPU tests stand in for such a card: its name, and convolutions that turn
every half-precision result into NaN. A real GTX 16 has not run them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from anahd.gpu import device, ops  # noqa: E402
from anahd.gpu.pipeline import GpuConfig, enhance  # noqa: E402
from anahd.model.infer import LearnedRestorer  # noqa: E402
from anahd.model.net import build  # noqa: E402
from anahd.pipeline import Options  # noqa: E402

GTX, RTX = "NVIDIA GeForce GTX 1660", "NVIDIA GeForce RTX 4070 Ti"
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


def _name(mp: pytest.MonkeyPatch, name: str) -> None:
    mp.setattr(torch.cuda, "get_device_name", lambda *_a: name)


@pytest.fixture
def nan_convs(monkeypatch: pytest.MonkeyPatch) -> None:
    real = F.conv2d

    def conv2d(*args: Any, **kw: Any) -> Any:
        out = real(*args, **kw)
        return out * float("nan") if out.dtype == torch.float16 else out

    monkeypatch.setattr(F, "conv2d", conv2d)


@pytest.fixture
def ckpt(tmp_path: Path) -> Path:
    """Half-precision weights, as shipped; untrained, so the output is the upscaled centre."""
    net = build("m2").half()
    torch.save({"net": net.state_dict(), "size": "m2"}, tmp_path / "net.pt")
    return tmp_path / "net.pt"


@pytest.mark.parametrize(
    ("name", "half"),
    [
        (GTX, False),
        ("NVIDIA GeForce GTX 1660 SUPER", False),
        ("NVIDIA GeForce GTX 1650 Ti with Max-Q Design", False),
        ("NVIDIA GeForce GTX 1630", False),
        ("NVIDIA GeForce MX450", False),
        ("NVIDIA T600 Laptop GPU", False),
        ("Quadro T2000 with Max-Q Design", False),
        ("NVIDIA GeForce RTX 2060", True),  # the same compute capability, 7.5
        ("NVIDIA GeForce RTX 3050", True),
        (RTX, True),
        ("NVIDIA RTX 2000 Ada Generation", True),
        ("Tesla T4", True),
    ],
)
def test_only_the_cards_that_need_it_lose_half_precision(
    monkeypatch: pytest.MonkeyPatch, name: str, half: bool
) -> None:
    _name(monkeypatch, name)
    want = torch.float16 if half else torch.float32
    assert device.net_dtype(torch.device("cuda")) == want


def test_a_full_precision_engine_has_its_own_cache_name() -> None:
    assert device.engine_tag(torch.float16) == ""  # engines built before stay valid
    assert device.engine_tag(torch.float32) != ""


def test_nan_in_the_picture_is_the_reported_crash() -> None:
    """clamp keeps NaN, and as an index into the tone curve it is out of bounds."""
    y = torch.full((4, 4), float("nan")).clamp(0.0, 1.0) * 255.0
    with pytest.raises(IndexError, match="out of bounds"):
        ops.apply_curve(y, torch.linspace(0, 255, 256))


@pytest.mark.gpu
@needs_gpu
def test_the_restorer_survives_nan_convolutions(
    monkeypatch: pytest.MonkeyPatch, nan_convs: None, ckpt: Path
) -> None:
    dev = torch.device("cuda")
    stack = torch.rand(5, 3, 64, 96, device=dev)
    _name(monkeypatch, RTX)
    assert LearnedRestorer(ckpt, dev)(stack).isnan().any()  # the stand-in does break half
    _name(monkeypatch, GTX)
    out = LearnedRestorer(ckpt, dev)(stack)
    want = F.interpolate(stack[2:3], scale_factor=2, mode="bicubic", align_corners=False)
    assert (out - want[0].clamp(0, 1)).abs().max() < 1e-4


@pytest.mark.gpu
@needs_gpu
def test_the_flow_survives_nan_convolutions(
    monkeypatch: pytest.MonkeyPatch, nan_convs: None
) -> None:
    """The learned path feeds on the flow, so its network must not give NaN either."""
    from anahd.gpu.flow import Flow

    _name(monkeypatch, GTX)
    w, h = 480, 360  # half of a 4:3 DVR picture; RAFT itself gives NaN on much smaller ones
    flow = Flow((w, h), 2, 6, torch.device("cuda"))
    a, b = (flow.encode(torch.rand(h, w, device="cuda") * 255) for _ in range(2))
    assert flow.flows(a, [b, b]).isfinite().all()


@pytest.mark.gpu
@pytest.mark.slow
@needs_gpu
@pytest.mark.parametrize("learned", [True, False], ids=["learned", "classic"])
def test_a_clip_cleans_the_same_on_such_a_card(
    tmp_path: Path, ckpt: Path, request: pytest.FixtureRequest, learned: bool
) -> None:
    """The whole clean finishes, no half-precision convolution has a say in the picture (it
    is the same with and without the NaN), and it is close to a half-precision card's."""
    import synthetic as syn
    from anahd.gpu import upscale

    clip = syn.write(tmp_path / "dvr.mp4", 30)
    gcfg = GpuConfig(repair=True, learned=ckpt if learned else None)
    mp: pytest.MonkeyPatch = request.getfixturevalue("monkeypatch")
    mp.setattr(upscale, "build_engine", lambda *_a: None)  # no TensorRT, as in the report

    def run(name: str) -> np.ndarray:
        out = tmp_path / f"{name}.mp4"
        enhance(clip.path, out, Options(), gcfg=gcfg)
        return np.stack(list(syn.read_bgr(out, (480, 360)))).astype(np.float32)

    half = run("half")
    _name(mp, GTX)
    full = run("full")
    request.getfixturevalue("nan_convs")
    broken = run("broken")
    assert len(half) == len(full) == len(broken) == 30
    assert np.array_equal(broken, full)
    # Rounding differs through the whole chain: 0.9 levels of 255 measured (RTX 4070 Ti).
    assert np.abs(half - full).mean() < 2.0
