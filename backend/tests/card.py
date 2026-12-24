"""A card played by the processor: kernels.cu built as C++, and the arithmetic of CUDA.

CI has no card. The commands are plain loops over numbers, so a C++ compiler builds them
for the processor too, and gigaam's encoder runs in float16 with the casts that autocast
makes on a card. What the two give is compared bit by bit.
"""

import ctypes
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

import asr.inference.kernels
from asr.inference.kernels import COLUMNS, SOURCE, KernelsUnusable, Send, packed

HALF = torch.float16
KERNELS = Path(asr.inference.kernels.__file__).with_name(SOURCE)
NAMES = (
    "activate",
    "activate_maps",
    "enter",
    "join",
    "normalize",
    "rotate",
    "gate",
    "part",
    "finish",
    "settle",
    "leave",
    "look",
    "choose",
    "say",
)
# The commands whose threads work together: one call is a whole block.
TOGETHER = ("choose",)
# What the compiler of the card knows by itself, and a loop in place of the blocks.
PROCESSOR = """
#include <math.h>
#include <string.h>

#define KERNEL(name) static void name
#define DEVICE static inline
#define SHARED
#define THREADS for (int thread = 0; thread < 256; ++thread)

typedef unsigned short half;
static int ROW, COLUMN;

static float wide(half bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static half narrow(float value) {
    _Float16 rounded = value;
    half bits;
    memcpy(&bits, &rounded, sizeof bits);
    return bits;
}

static float rsqrtf(float value) { return 1.0f / sqrtf(value); }

#include "kernels.cu"

template <auto kernel, int step> struct Loop;
template <typename... Values, void (*kernel)(Values...), int step>
struct Loop<kernel, step> {
    static void run(int rows, int columns, Values... values) {
        for (ROW = 0; ROW < rows; ++ROW)
            for (COLUMN = 0; COLUMN < columns; COLUMN += step) kernel(values...);
    }
};
"""


class Processor:
    """Sends the commands to the processor (kernels.Send)."""

    def __init__(self, folder: Path) -> None:
        compiler = shutil.which("c++")
        if compiler is None:
            # Not a skip: without these tests nobody knows that the bits are the same.
            pytest.fail("the commands of the card need a C++ compiler to be tested")
        steps = {name: COLUMNS if name in TOGETHER else 1 for name in NAMES}
        loops = "".join(
            f'extern "C" void* const at_{name} = (void*)Loop<{name}, {step}>::run;\n'
            for name, step in steps.items()
        )
        source, library = folder / "processor.cpp", folder / "processor.so"
        source.write_text(PROCESSOR + loops, encoding="utf-8")
        options = ["-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC"]
        subprocess.run(  # noqa: S603 - our own source
            [compiler, *options, f"-I{KERNELS.parent}", "-o", library, source],
            check=True,
            timeout=60,
        )
        self._library = ctypes.CDLL(str(library))
        self.sent: list[str] = []

    def __call__(
        self, name: str, rows: int, columns: int, *values: Tensor | float | None
    ) -> None:
        self.sent.append(name)
        plain, types = packed(values)
        address = ctypes.c_void_p.in_dll(self._library, f"at_{name}").value
        assert address is not None
        run = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, *types)(address)
        # A card runs whole blocks: the last ones have threads without a column.
        run(rows, -(-columns // COLUMNS) * COLUMNS, *plain)


def spoiled(send: Send, broken: str | None, place: int) -> Send:
    """The same card, but one command leaves zeros in one of its tensors."""

    def sent(
        name: str, rows: int, columns: int, *values: Tensor | float | None
    ) -> None:
        send(name, rows, columns, *values)
        out = values[place] if name == broken else None
        if isinstance(out, Tensor):
            out.zero_()

    return sent


def refusing(name: str, rows: int, columns: int, *_: Tensor | float | None) -> None:
    """A card that takes no command."""
    raise KernelsUnusable(f"{name} was not sent")


class CudaArithmetic(TorchFunctionMode):
    """Products in float16 as a card has them. The bias of a linear layer is added
    before the sum is rounded, but after it if the numbers of the input do not lie in
    order; that of a convolution always after it. casts: the inputs too are what
    autocast makes of them there.

    They are computed in float64: the libraries of a processor round the last bit by
    the place of the numbers in memory, and the same product would differ from itself.
    """

    def __init__(self, *, casts: bool) -> None:
        super().__init__()
        self.casts = casts

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        if name == "rsqrt" and self.casts:
            return func(args[0].float())
        if name in ("matmul", "__matmul__") and (self.casts or args[0].dtype == HALF):
            return self._product(func, args)
        if name == "scaled_dot_product_attention":
            mask = kwargs.pop("attn_mask")
            if mask.dtype != torch.bool:
                mask = mask.double()
            return self._product(func, args, attn_mask=mask, **kwargs)
        if name not in ("linear", "conv1d", "conv2d") or args[1].dtype != HALF:
            return func(*args, **kwargs)
        x, weight, *rest = args
        bias = rest.pop(0) if rest else kwargs.pop("bias", None)
        if name == "linear" and bias is not None and x.is_contiguous():
            return self._product(func, (x, weight, bias))
        out = self._product(
            func, (x, weight), *([None, *rest] if rest else []), **kwargs
        )
        if bias is None:
            return out
        return out + bias.view([-1] + [1] * (0 if name == "linear" else x.dim() - 2))

    def _product(
        self,
        func: Callable[..., Any],
        values: tuple[Any, ...],
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        if self.casts:
            values = tuple(value.to(HALF) for value in values)
        out: Tensor = func(*(value.double() for value in values), *args, **kwargs)
        return out.to(HALF)


@contextmanager
def autocast(encoder: Any) -> Iterator[None]:
    """gigaam's encoder runs inside as under autocast on a card."""
    forward = encoder.forward

    def cast(*args: Any, **kwargs: Any) -> Any:
        with CudaArithmetic(casts=True):
            return forward(*args, **kwargs)

    encoder.forward = cast
    try:
        yield
    finally:
        del encoder.forward
