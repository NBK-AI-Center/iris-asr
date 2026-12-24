"""The commands of kernels.cu: built for this card at the start, then sent one by one.

They are built by NVRTC, the compiler PyTorch brings with it, in memory: no file is
written. A command goes to the stream of the thread that sends it, after what that
thread sent before.
"""

import ctypes
from importlib.resources import files
from typing import Any, Protocol

import structlog
import torch
from torch import Tensor

log = structlog.stdlib.get_logger("kernels")

SOURCE = "kernels.cu"
# Columns a block of the card takes.
COLUMNS = 256


class Send(Protocol):
    """Sends one command: a block for every row and every 256 columns of it."""

    def __call__(
        self, name: str, rows: int, columns: int, *values: Tensor | float | None
    ) -> None: ...


class KernelsUnusable(RuntimeError):
    """This card or this system does not take the commands."""


def open_card(device: torch.device) -> Card | None:
    """The commands on this device. None if it does not take them: then PyTorch's own
    run, slower and with the same texts."""
    if device.type != "cuda":
        return None
    try:
        return Card(device)
    # RuntimeError: ours, or NVIDIA's bindings found no library or an older one.
    except (ImportError, RuntimeError) as error:
        log.warning("the model runs by PyTorch's own commands", reason=str(error))
        return None


class Card:
    """Sends to a card."""

    def __init__(self, device: torch.device) -> None:
        # Installed on Linux only, with PyTorch.
        from cuda.bindings import driver

        self._driver, self._device = driver, device
        # The driver works in the context of the thread: this makes PyTorch set it.
        torch.cuda.synchronize(device)
        major, minor = torch.cuda.get_device_capability(device)
        module = _checked(driver.cuModuleLoadData(compiled(f"sm_{major}{minor}")))
        self._module = module
        self._found: dict[str, Any] = {}

    def __call__(
        self, name: str, rows: int, columns: int, *values: Tensor | float | None
    ) -> None:
        kernel = self._found.get(name)
        if kernel is None:
            found = self._driver.cuModuleGetFunction(self._module, name.encode())
            kernel = self._found[name] = _checked(found)
        blocks = -(-columns // COLUMNS)
        stream = torch.cuda.current_stream(self._device).cuda_stream
        grid = rows, blocks, 1, COLUMNS, 1, 1
        _checked(
            self._driver.cuLaunchKernel(kernel, *grid, 0, stream, packed(values), 0)
        )


def packed(
    values: tuple[Tensor | float | None, ...],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """The values of a command and their types in C: a tensor is where it lies, and none
    is a null pointer."""
    plain: list[Any] = []
    types: list[Any] = []
    for value in values:
        if isinstance(value, Tensor):
            plain.append(value.data_ptr())
            types.append(ctypes.c_void_p)
        elif value is None:
            plain.append(0)
            types.append(ctypes.c_void_p)
        else:
            plain.append(value)
            types.append(ctypes.c_float if isinstance(value, float) else ctypes.c_int)
    return tuple(plain), tuple(types)


def compiled(architecture: str) -> bytes:
    """kernels.cu for this kind of card, such as sm_90."""
    from cuda.bindings import nvrtc

    source = files(__package__).joinpath(SOURCE).read_bytes()
    options = [f"--gpu-architecture={architecture}".encode(), b"--fmad=false"]
    program = _checked(nvrtc.nvrtcCreateProgram(source, SOURCE.encode(), 0, [], []))
    try:
        _checked(nvrtc.nvrtcCompileProgram(program, len(options), options))
        binary = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        nvrtc.nvrtcDestroyProgram(program)
    return bytes(binary)


def _checked(answer: tuple[Any, ...]) -> Any:
    """What a call of the driver or the compiler gave besides its error code."""
    error, *values = answer
    if error.value:
        raise KernelsUnusable(str(error))
    return values[0] if values else None
