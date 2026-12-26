"""The CUDA device, checked against the GPU generations this PyTorch build has code for, and
the precision the learned restorer runs in."""

from __future__ import annotations

import re

import torch

from anahd.errors import NoGpuError

OLDEST = "a GeForce GTX 16 or RTX 20 series card or newer"


# The small Turing chips (TU116, TU117): half-precision convolutions can return NaN on them,
# with newer cuDNN versions too (pytorch/pytorch#58123). They report the same compute
# capability (7.5) as the RTX 20 series, which is fine, so only the name tells them apart.
HALF_BROKEN = re.compile(
    r"GTX 16\d\d|\bMX(450|550)\b|\bT(400|500|550|600|1000|1200|2000)\b|\bCMP 30HX\b"
)


def runs_on(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Whether a build compiled for ``arch_list`` (``sm_75``, ``compute_90``, ...) runs on a
    card of this compute capability: same-major binaries run on later minors, PTX
    (``compute_``) on any later card."""
    for arch in arch_list:
        kind, _, digits = arch.partition("_")
        built = (int(digits[:-1]), int(digits[-1]))
        if kind == "sm" and built[0] == capability[0] and built[1] <= capability[1]:
            return True
        if kind == "compute" and built <= capability:
            return True
    return False


def net_dtype(device: torch.device) -> torch.dtype:
    """What the learned restorer runs in: half precision, or full precision on the CPU and on
    cards where half can give NaN. The optical flow and the SPAN upscaler stay in half: on a
    GTX 1660 the classic path, which runs both, was reported to work, and full precision
    makes it half as slow again and takes 3.4 GB of graphics memory instead of 2.0."""
    if device.type != "cuda" or HALF_BROKEN.search(torch.cuda.get_device_name(device)):
        return torch.float32
    return torch.float16


def engine_tag(dtype: torch.dtype) -> str:
    """Goes into a cached TensorRT engine's name, so a full-precision engine is never
    mistaken for a half-precision one (whose names stay as they were)."""
    return "" if dtype == torch.float16 else "_fp32"


def cuda_device() -> torch.device:
    """The GPU to clean on, or a plain explanation of why there is none."""
    if not torch.cuda.is_available():
        raise NoGpuError(
            "no NVIDIA graphics card found, or its driver is too old (CUDA 12.8 or newer "
            "is needed): install NVIDIA's newest driver, or use the command line's --cpu (slow)"
        )
    capability = torch.cuda.get_device_capability()
    if not runs_on(capability, torch.cuda.get_arch_list()):
        name = torch.cuda.get_device_name()
        raise NoGpuError(
            f"{name} is older than AnaHD supports (compute {capability[0]}.{capability[1]}); "
            f"it needs {OLDEST}, or use the command line's --cpu (slow)"
        )
    return torch.device("cuda")
