"""gigaam's encoder on a CPU where PyTorch convolves channel by channel, as on a Mac.

Every channel of a Zapformer has a kernel of its own. oneDNN takes the channels
together, but PyTorch is not built with it everywhere: without it a convolution is 512
calls, up to half the time of a short piece. Here it is oneDNN's sum, one step of the
kernel after another. The last bit may be another one, so a close choice is left to
gigaam's own steps (engine.py, ADR 0024).
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional
from torch.overrides import TorchFunctionMode


class CpuEncoder:
    """The forward pass of a gigaam model on a CPU."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def __call__(
        self, waves: Tensor, lengths: Tensor, languages: Sequence[str], *, padded: bool
    ) -> tuple[Tensor, Tensor]:
        """As model.forward(waves, lengths, languages)."""
        with _Together():
            encoded, lengths = self._model.forward(waves, lengths, languages)
        return encoded, lengths


class _Together(TorchFunctionMode):
    """What runs inside convolves all channels at once."""

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        run = convolved if func is torch.conv1d else func
        return run(*args, **(kwargs or {}))


def convolved(
    x: Tensor, weight: Tensor, bias: Tensor, *, padding: int, groups: int
) -> Tensor:
    """conv1d of (pieces, channels, frames) with a kernel for each channel."""
    channels, _, kernel = weight.shape
    if groups != channels:
        raise ValueError("the channels share their kernels")
    size = x.shape[-1] + 2 * padding - kernel + 1
    x = functional.pad(x, (padding, padding))
    out = bias[:, None].expand(len(x), -1, size).clone()
    for step in range(kernel):
        out.addcmul_(x[..., step : step + size], weight[..., step])
    return out
