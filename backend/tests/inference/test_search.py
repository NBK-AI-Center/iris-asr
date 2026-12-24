"""The search of the card finds what decoding.Walk finds, in a ninth of the commands."""

from typing import Any

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from asr.inference.decoding import STEPS, Walk, _doubts, greedy, project
from asr.inference.search import CardWalk, same_search, weights
from tests import tiny
from tests.card import Processor, spoiled
from tests.scripts import NOISE, PIECES, Script, random_script

SEEDS = range(24)


@pytest.fixture(scope="module")
def processor(tmp_path_factory) -> Processor:
    return Processor(tmp_path_factory.mktemp("kernels"))


def walks(head: Any, max_symbols: int, frames: Tensor, send: Any) -> tuple[Walk, Walk]:
    """PyTorch's walk and the card's, each in a room of its own."""
    count, size, width = frames.shape
    plain, card = (frames.new_zeros(count * size, width) for _ in range(2))
    return (
        Walk(head, max_symbols, count, plain),
        CardWalk(head, max_symbols, count, card, weights(head), send),
    )


@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_the_labels_frames_and_doubts_are_the_same(processor, seed):
    script = random_script(seed)
    frames = project(script.head, script.encoded)
    plain, card = walks(script.head, script.symbols, frames, processor)

    expected, found = (
        walk.run(frames, script.lengths, NOISE) for walk in (plain, card)
    )

    for field in ("position", "ahead", "found", "token", "full"):
        assert torch.equal(getattr(found, field), getattr(expected, field)), field
    torch.testing.assert_close(found.best, expected.best)
    blank = script.head.decoder.blank_id
    doubts = [
        _doubts(steps, script.lengths, blank, NOISE) for steps in (found, expected)
    ]
    assert torch.equal(*doubts)
    said = _greedy(script, frames, card)
    assert [(piece.labels, piece.frames) for piece in said] == script.gigaams_frames()


def _greedy(script: Script, frames: Tensor, walk: Walk) -> list[Any]:
    return greedy(
        script.head,
        frames,
        script.lengths,
        script.symbols,
        NOISE,
        timed=True,
        recorded=[walk],
    )


@torch.inference_mode()
def test_the_scores_are_those_of_pytorchs_lstm(processor):
    """The scripts above only open and shut its gates; here the weights are random."""
    head = tiny.asr().heads["e2e"]
    frames = torch.randn(6, 40, 16, generator=torch.Generator().manual_seed(0)) * 3
    lengths = torch.tensor([40, 1, 17, 0, 39, 25])
    plain, card = walks(head, 3, frames, processor)

    expected, found = (walk.run(frames, lengths, 1e-3) for walk in (plain, card))

    assert expected.found.sum() > 40
    assert torch.equal(found.token, expected.token)
    torch.testing.assert_close(found.best, expected.best, rtol=0, atol=1e-4)
    # The three best of all labels, whatever thread of the card has read them.
    assert torch.equal(found.label, expected.label)


@torch.inference_mode()
def test_the_steps_read_nothing_back_from_the_card():
    """A card records them once. The tensors here hold no data, so whoever reads one is
    caught."""
    script = random_script(4)
    sent: list[str] = []
    _, card = walks(
        script.head,
        script.symbols,
        project(script.head, script.encoded),
        lambda name, *_: sent.append(name),
    )

    with FakeTensorMode(allow_non_fake_inputs=True):
        steps, going = card.advance()

    assert sent == ["look", "choose", "say"] * STEPS
    assert steps.token.shape == (STEPS, PIECES)
    assert going.shape == ()


@pytest.mark.parametrize(
    ("broken", "place"), [(None, 0), ("look", 6), ("choose", 3), ("say", 10)]
)
@torch.inference_mode()
def test_a_card_proves_its_search_at_the_start(processor, broken, place):
    head = tiny.asr().heads["e2e"]
    send = spoiled(processor, broken, place)
    plain, card = walks(head, 3, torch.zeros(8, 40, 16), send)

    assert same_search(card, plain, 1e-3) == (broken is None)


@torch.inference_mode()
def test_a_card_that_finds_the_labels_by_other_leads_is_not_trusted(processor):
    """Every choice would look sure, and no close one would be computed again."""

    def send(name: str, rows: int, columns: int, *values: Any) -> None:
        processor(name, rows, columns, *values)
        if name == "choose":
            values[2][..., 1:] -= 1

    plain, card = walks(tiny.asr().heads["e2e"], 3, torch.zeros(8, 40, 16), send)

    assert not same_search(card, plain, 1e-3)


@torch.inference_mode()
def test_an_lstm_that_cudnn_rounds_coarser_is_no_reason_for_distrust(
    processor, monkeypatch
):
    """On the H200 it does so for two to five pieces and for 32 and more."""
    head = tiny.asr().heads["e2e"]
    exact = head.decoder.lstm.forward

    def coarser(*values: Any) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        output, (hidden, cell) = exact(*values)
        size = 1 + 0.01 * torch.backends.cudnn.enabled
        return output * size, (hidden * size, cell * size)

    monkeypatch.setattr(head.decoder.lstm, "forward", coarser)
    plain, card = walks(head, 3, torch.zeros(8, 40, 16), processor)

    assert same_search(card, plain, 1e-3)
