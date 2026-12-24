"""The encoder of the card gives the bits of gigaam's own steps, with fewer commands."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from asr.inference.encoder import Encoder, card_encoder
from tests import tiny
from tests.card import CudaArithmetic, Processor, autocast, refusing, spoiled

type Piece = tuple[float, str]


@pytest.fixture(scope="module")
def processor(tmp_path_factory) -> Processor:
    return Processor(tmp_path_factory.mktemp("kernels"))


@pytest.fixture(scope="module")
def model() -> Any:
    """Stacks of two and three layers: the first layer of a stack computes in float16
    and the next ones in float32. A language changes every second layer."""
    model = tiny.asr(layers="2,3,2", film_every=2)
    model.encoder.half()
    return model


def batch(pieces: Sequence[Piece]) -> tuple[Tensor, Tensor, list[str]]:
    sounds = [tiny.speech(seconds, seed=i) for i, (seconds, _) in enumerate(pieces)]
    waves = torch.zeros(len(pieces), max(sound.size for sound in sounds))
    for row, sound in zip(waves, sounds, strict=True):
        row[: sound.size] = torch.from_numpy(sound)
    lengths = torch.tensor([sound.size for sound in sounds])
    return waves, lengths, [language for _, language in pieces]


@pytest.mark.parametrize(
    "pieces",
    [
        # One piece: an even number of frames after the frontend, an odd one, the
        # shortest the service takes.
        [(1.0, "ru")],
        [(1.03, "kk")],
        [(0.025, "auto")],
        # Silence after the shorter pieces.
        [(1.3, "ru"), (0.5, "kk"), (2.71, "auto"), (4.1, "ru-kk")],
        # Pieces of one length.
        [(0.9, "en"), (0.9, "kz")],
    ],
)
@torch.inference_mode()
def test_a_batch_gets_the_bits_of_gigaams_own_steps(processor, model, pieces):
    waves, lengths, languages = batch(pieces)
    padded = len({seconds for seconds, _ in pieces}) > 1

    with autocast(model.encoder):
        expected, frames = model.forward(waves, lengths, languages)
    with CudaArithmetic(casts=False):
        found = Encoder(model, processor)(waves, lengths, languages, padded=padded)

    assert expected.isfinite().all()
    assert expected.abs().max() > 0
    assert torch.equal(found[0], expected)
    assert found[0].dtype == expected.dtype
    assert torch.equal(found[1], frames)


@torch.inference_mode()
def test_the_encoder_never_reads_what_the_card_computes(model):
    """Its thread sends the next batch meanwhile (ADR 0020). The tensors here hold no
    data, so whoever reads one fails."""
    encoder = Encoder(model, lambda *command: None)

    with FakeTensorMode(allow_non_fake_inputs=True):
        encoder(*batch([(1.0, "ru"), (0.4, "kk")]), padded=True)


class Products(TorchFunctionMode):
    """What a run asks of the libraries of a card. Which of their programs answers, and
    so the last bit, follows from the shapes, from the order of the numbers in memory
    and from whether a linear layer adds its bias itself."""

    NAMES = "linear", "conv2d", "matmul", "mean"
    # PyTorch puts their numbers in order by itself.
    ANY_ORDER = "conv1d", "scaled_dot_product_attention"

    def __init__(self) -> None:
        super().__init__()
        self.asked: Counter[Any] = Counter()

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        name = getattr(func, "__name__", "").strip("_")
        tensors = [arg for arg in args if isinstance(arg, Tensor)]
        if name in self.NAMES:
            self.asked[name, *((x.shape, steps(x)) for x in tensors)] += 1
        elif name in self.ANY_ORDER:
            self.asked[name, *(x.shape for x in tensors)] += 1
        return func(*args, **(kwargs or {}))


def steps(x: Tensor) -> tuple[int, ...]:
    """How far apart neighbours lie, where there is more than one."""
    return tuple(
        step for size, step in zip(x.shape, x.stride(), strict=True) if size > 1
    )


@pytest.mark.parametrize("seconds", [(1.0,), (0.9, 0.4), (0.025,)])
@torch.inference_mode()
def test_a_card_is_asked_for_the_products_of_gigaam(processor, model, seconds):
    waves, lengths, languages = batch([(one, "ru") for one in seconds])

    encoder = Encoder(model, processor)

    with Products() as gigaams, autocast(model.encoder):
        model.forward(waves, lengths, languages)
    with Products() as ours, CudaArithmetic(casts=False):
        encoder(waves, lengths, languages, padded=len(seconds) > 1)

    assert ours.asked == gigaams.asked


class Commands(TorchDispatchMode):
    """Counts what goes to a card: neither a view nor new memory does."""

    NOT_SENT = (
        *("view", "reshape", "transpose", "expand", "slice", "select", "chunk"),
        *("split", "unsqueeze", "squeeze", "empty", "detach", "permute", "alias"),
        *("flatten", "dropout", "device", "numpy_T"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        name = func._schema.name.removeprefix("aten::")
        self.count += not any(word in name for word in self.NOT_SENT)
        return func(*args, **(kwargs or {}))


@torch.inference_mode()
def test_it_sends_a_third_of_the_commands(model):
    waves, lengths, languages = batch([(1.0, "ru")])
    sent: list[str] = []
    encoder = Encoder(model, lambda name, *_: sent.append(name))

    with autocast(model.encoder), Commands() as gigaams:
        model.forward(waves, lengths, languages)
    with Commands() as ours:
        encoder(waves, lengths, languages, padded=False)

    assert ours.count + len(sent) < 0.45 * gigaams.count


@pytest.mark.parametrize(
    ("broken", "place"), [(None, 0), ("join", 3), ("finish", 8), ("leave", 0)]
)
def test_a_card_proves_its_encoder_at_the_start(processor, model, broken, place):
    """With other bits gigaam's own steps run."""
    send = spoiled(processor, broken, place)

    with CudaArithmetic(casts=False), autocast(model.encoder):
        encoder = card_encoder(model, send)

    assert (encoder is None) == (broken is not None)


def test_a_card_that_takes_no_command_runs_gigaams_steps(model):
    with autocast(model.encoder):
        assert card_encoder(model, refusing) is None
