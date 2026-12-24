"""On a CPU without oneDNN a convolution takes all channels at once."""

from typing import Any

import pytest
import torch
from torch.nn import functional
from torch.overrides import TorchFunctionMode

from asr.inference.convolution import CpuEncoder, convolved
from tests import tiny


@pytest.mark.parametrize(
    ("frames", "kernel"), [(1, 5), (2, 31), (75, 31), (300, 15), (40, 1)]
)
def test_it_gives_the_numbers_of_pytorchs_convolution(frames, kernel):
    random = torch.Generator().manual_seed(0)
    x = torch.randn(3, 64, frames, dtype=torch.float64, generator=random)
    weight = torch.randn(64, 1, kernel, dtype=torch.float64, generator=random)
    bias = torch.randn(64, dtype=torch.float64, generator=random)
    asked = {"padding": kernel // 2, "groups": 64}

    found = convolved(x, weight, bias, **asked)

    expected = functional.conv1d(x, weight, bias, **asked)
    torch.testing.assert_close(found, expected, rtol=0, atol=1e-12)


def test_only_a_kernel_for_each_channel_is_taken():
    with pytest.raises(ValueError, match="share"):
        convolved(
            torch.zeros(1, 4, 9),
            torch.zeros(4, 2, 3),
            torch.zeros(4),
            padding=1,
            groups=2,
        )


class Names(TorchFunctionMode):
    """What runs inside asks of PyTorch."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.asked.append(getattr(func, "__name__", ""))
        return func(*args, **(kwargs or {}))


@torch.inference_mode()
def test_the_encoder_gives_gigaams_numbers_without_pytorchs_convolution():
    model = tiny.asr()
    sound = torch.from_numpy(tiny.speech(1.3))
    batch = torch.stack([sound, sound]), torch.tensor([20_800, 9_000]), ["ru", "kk"]
    with Names() as gigaams:
        expected, frames = model.forward(*batch)

    with Names() as ours:
        found, lengths = CpuEncoder(model)(*batch, padded=True)

    torch.testing.assert_close(found, expected, rtol=0, atol=1e-5)
    assert torch.equal(lengths, frames)
    assert "conv1d" in gigaams.asked
    assert "conv1d" not in ours.asked
