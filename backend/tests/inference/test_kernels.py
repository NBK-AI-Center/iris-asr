"""How a command gets to a card, on a driver that only writes down what it is told."""

import ctypes
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from asr.inference.kernels import (
    Card,
    KernelsUnusable,
    compiled,
    open_card,
    packed,
)

GOOD, BAD = SimpleNamespace(value=0), SimpleNamespace(value=6)
STREAM = 0x5550


class Driver:
    """cuda.bindings.driver and nvrtc of a card that takes what `trouble` lets it."""

    def __init__(self, trouble: str = "") -> None:
        self.trouble = trouble
        self.options: list[bytes] = []
        self.launched: list[tuple[Any, ...]] = []
        self.destroyed = 0

    def _answer(self, call: str, *values: Any) -> tuple[Any, ...]:
        return (BAD if call == self.trouble else GOOD), *values

    def nvrtcCreateProgram(self, source: bytes, *_: Any) -> Any:  # noqa: N802
        assert b"KERNEL(join)" in source
        return self._answer("create", "program")

    def nvrtcCompileProgram(self, _: Any, count: int, options: list[bytes]) -> Any:  # noqa: N802
        assert count == len(options)
        self.options = options
        return self._answer("compile")

    def nvrtcGetCUBINSize(self, _: Any) -> Any:  # noqa: N802
        return self._answer("size", 8)

    def nvrtcGetCUBIN(self, _: Any, binary: bytearray) -> Any:  # noqa: N802
        binary[:] = b"compiled"
        return self._answer("binary")

    def nvrtcDestroyProgram(self, _: Any) -> Any:  # noqa: N802
        self.destroyed += 1
        return self._answer("destroy")

    def cuModuleLoadData(self, binary: bytes) -> Any:  # noqa: N802
        assert binary == b"compiled"
        return self._answer("load", "module")

    def cuModuleGetFunction(self, module: str, name: bytes) -> Any:  # noqa: N802
        return self._answer("find", (module, name))

    def cuLaunchKernel(self, *command: Any) -> Any:  # noqa: N802
        self.launched.append(command)
        return self._answer("launch")


@pytest.fixture
def driver(monkeypatch, request) -> Driver:
    driver = Driver(getattr(request, "param", ""))
    bindings = SimpleNamespace(driver=driver, nvrtc=driver)
    monkeypatch.setitem(sys.modules, "cuda", SimpleNamespace(bindings=bindings))
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    stream = SimpleNamespace(cuda_stream=STREAM)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    return driver


def test_values_go_as_the_kernels_take_them():
    x = torch.zeros(3)

    values, types = packed((x[1:], None, 7, 0.5))

    assert values == (x.data_ptr() + 4, 0, 7, 0.5)
    assert types == (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float)


def test_a_command_gets_a_block_for_every_row_and_256_columns(driver):
    card = Card(torch.device("cuda"))

    card("join", 750, 1025, 7)
    card("join", 1, 256, 7)

    kernel = ("module", b"join")
    value = ((7,), (ctypes.c_int,))
    assert driver.launched == [
        (kernel, 750, 5, 1, 256, 1, 1, 0, STREAM, value, 0),
        (kernel, 1, 1, 1, 256, 1, 1, 0, STREAM, value, 0),
    ]


def test_the_compiler_may_not_merge_a_product_with_a_sum(driver):
    """Merged, they are rounded once instead of twice: other bits than gigaam's."""
    Card(torch.device("cuda"))

    assert driver.options == [b"--gpu-architecture=sm_90", b"--fmad=false"]
    assert driver.destroyed == 1


def test_only_a_card_takes_them(driver):
    assert open_card(torch.device("cpu")) is None
    assert isinstance(open_card(torch.device("cuda")), Card)


@pytest.mark.parametrize("driver", ["compile", "load"], indirect=True)
def test_a_card_that_does_not_take_them_runs_pytorchs_own(driver):
    assert open_card(torch.device("cuda")) is None


def test_without_nvidias_bindings_pytorchs_own_run(driver, monkeypatch):
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)

    assert open_card(torch.device("cuda")) is None


@pytest.mark.parametrize("driver", ["launch"], indirect=True)
def test_a_command_that_was_not_sent_is_an_error(driver):
    card = Card(torch.device("cuda"))

    with pytest.raises(KernelsUnusable):
        card("join", 1, 1)


@pytest.mark.parametrize(
    "architecture", ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"]
)
def test_nvidias_compiler_takes_them(architecture):
    """It needs no card, but comes with PyTorch for Linux only."""
    pytest.importorskip("cuda.bindings.nvrtc")

    assert compiled(architecture).startswith(b"\x7fELF")
