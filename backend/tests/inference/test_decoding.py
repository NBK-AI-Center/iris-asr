"""The batched search: gigaam's labels and their frames, and "sure" only when noise
changes nothing."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from gigaam.decoder import RNNTHead
from gigaam.decoding import RNNTGreedyDecoding
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from asr.inference.decoding import (
    STEPS,
    WINDOW,
    Hypothesis,
    Walk,
    greedy,
    project,
)

# The labels; the last one is blank: nothing is said. As the last label it means that
# nothing has been said yet.
LABELS = "abc-"
BLANK = LABELS.index("-")
# A lead below NOISE is a tie. In the tables it is TIE or CLEAR, nothing between.
NOISE, TIE, CLEAR = 1.0, 0.5, 3.0
PIECES, FRAMES = 32, 12
SEEDS = range(48)


@pytest.fixture(autouse=True)
def doubles() -> Iterator[None]:
    """float64: the only noise here is the one the tests speak of."""
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


class Script:
    """Pieces and a real head that says in them what a table tells it.

    table[piece, frame, last label] holds the scores of the labels there. Random weights
    would meet the rare coincidences of ties once in thousands of pieces.
    """

    def __init__(self, table: Tensor, lengths: Tensor, symbols: int) -> None:
        self.table, self.lengths, self.symbols = table, lengths, symbols
        pieces, frames = table.shape[:2]
        self.encoded = torch.eye(pieces * frames).view(pieces, frames, -1).mT
        self.head = _head(table.flatten(0, 1))

    @torch.inference_mode()
    def ours(self, noise: float = NOISE, *, timed: bool = True) -> list[Hypothesis]:
        frames = project(self.head, self.encoded)
        return greedy(self.head, frames, self.lengths, self.symbols, noise, timed=timed)

    @torch.inference_mode()
    def gigaams(self) -> list[list[int]]:
        return [labels for labels, _ in self.gigaams_frames()]

    @torch.inference_mode()
    def gigaams_frames(self) -> list[tuple[list[int], list[int]]]:
        """gigaam's labels of each piece, and the frame it said each one in."""
        search = RNNTGreedyDecoding(list(LABELS[:BLANK]), None, self.symbols)
        decoded = search.decode(self.head, self.encoded, self.lengths)
        return [(labels, frames) for _, labels, frames in decoded]

    def one_text_only(self, piece: int) -> bool:
        """Whether every path gives the same labels when a tie may go either way: all
        of them are walked, as the search itself cannot afford."""
        paths: list[tuple[int, tuple[int, ...], int]] = [(0, (), 0)]
        seen = set(paths)
        ends: set[tuple[int, ...]] = set()
        while paths and len(ends) < 2:
            frame, labels, said = paths.pop()
            if frame == self.lengths[piece]:
                ends.add(labels)
                continue
            scores = self.table[piece, frame, labels[-1] if labels else BLANK]
            for label in (scores > scores.max() - NOISE).nonzero()[:, 0].tolist():
                if label == BLANK:
                    step = frame + 1, labels, 0
                elif said + 1 == self.symbols:
                    step = frame + 1, (*labels, label), 0
                else:
                    step = frame, (*labels, label), said + 1
                if step not in seen:
                    seen.add(step)
                    paths.append(step)
        return len(ends) == 1


def _head(lines: Tensor) -> Any:
    """Each hidden unit of the joint stands for a line of the table and a last label,
    and is 1 only when both are met: their halves add up in the ReLU."""
    count, labels = len(lines), len(LABELS)
    units = count * labels
    sizes = {"num_classes": labels, "pred_hidden": labels}
    head: Any = RNNTHead(
        {**sizes, "pred_rnn_layers": 1},
        {**sizes, "enc_hidden": count, "joint_hidden": units},
    )
    lstm, joint = head.decoder.lstm, head.joint
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        # The LSTM keeps the last label: its gates write the new one over the old.
        head.decoder.embed.weight.copy_(torch.eye(labels))
        write, forget, _, show = lstm.bias_ih_l0.view(4, labels)
        write += 50
        forget -= 50
        show += 50
        lstm.weight_ih_l0[2 * labels : 3 * labels] = 50 * torch.eye(labels)
        # A unit is open while its label is the last one; that of blank, while no other.
        opens = torch.eye(labels) / torch.tanh(torch.ones(()))
        opens[BLANK] = -opens.sum(0)
        opens[BLANK, BLANK] = 0
        shut = torch.full((labels,), -1.0)
        shut[BLANK] = 0
        joint.pred.weight.copy_(opens.repeat(count, 1))
        joint.pred.bias.copy_(shut.repeat(count))
        joint.enc.weight.copy_(torch.eye(count).repeat_interleave(labels, dim=0))
        joint.joint_net[1].weight.copy_(lines.reshape(units, labels).T)
    return head


def random_script(seed: int) -> Script:
    """Tables where the same label competes in neighbouring frames, as in speech."""
    random = torch.Generator().manual_seed(seed)
    labels = len(LABELS)
    table = torch.empty(PIECES, FRAMES, labels, labels)
    heard = 0
    for scores in table.flatten(0, 1):
        if torch.rand((), generator=random) < 0.3:
            heard = int(torch.randint(BLANK, (), generator=random))
        for last in range(labels):
            silent, tie, third = torch.rand(3, generator=random).tolist()
            first = [BLANK, heard] if silent < 0.6 else [heard, BLANK]
            order = [*first, *(i for i in range(labels) if i not in first)]
            lead = TIE if tie < 0.25 else CLEAR
            near = max(lead, 0.8 if third < 0.2 else CLEAR)
            for label, below in zip(order, [0, lead, near, CLEAR + 1], strict=True):
                scores[last, label] = -below
    lengths = torch.randint(0, FRAMES + 1, (PIECES,), generator=random)
    return Script(table, lengths, symbols=1 + seed % 4)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_labels_are_gigaams(seed):
    script = random_script(seed)

    assert [hypothesis.labels for hypothesis in script.ours()] == script.gigaams()


@pytest.mark.parametrize("seed", SEEDS)
def test_each_label_is_said_in_gigaams_frame(seed):
    """The words are timed by these frames."""
    script = random_script(seed)

    ours = [(hypothesis.labels, hypothesis.frames) for hypothesis in script.ours()]

    assert ours == script.gigaams_frames()


@pytest.mark.parametrize("seed", SEEDS)
def test_without_word_times_the_search_keeps_no_frames(seed):
    """Only a request for word times pays for them: the labels and doubts stay."""
    script = random_script(seed)

    plain, timed = script.ours(timed=False), script.ours()

    assert [(h.labels, h.sure) for h in plain] == [(h.labels, h.sure) for h in timed]
    assert all(hypothesis.frames == [] for hypothesis in plain)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_batch_changes_nothing_in_the_next_one(seed):
    """A card repeats one recording for every batch, over what the last one left."""
    script = random_script(seed)
    alone, theirs = script.ours(), script.gigaams_frames()
    with torch.inference_mode():
        frames = project(script.head, script.encoded)
        room = frames.new_zeros(frames.shape[0] * frames.shape[1], frames.shape[2])
        kept = Walk(script.head, script.symbols, PIECES + 3, room)

        for part in (slice(0, 20), slice(20, PIECES), slice(0, PIECES), slice(7, 8)):
            found = greedy(
                script.head,
                frames[part],
                script.lengths[part],
                script.symbols,
                NOISE,
                timed=True,
                recorded=[kept],
            )

            assert found == alone[part]
            assert [(piece.labels, piece.frames) for piece in found] == theirs[part]


def test_the_steps_read_nothing_back_from_the_card():
    """A card records them once: what the CPU read then would hold for every batch. The
    tensors here hold no data, so whoever reads one is caught."""
    script = random_script(4)

    with FakeTensorMode(allow_non_fake_inputs=True):
        room = project(script.head, script.encoded).flatten(0, 1)
        steps, going = Walk(script.head, script.symbols, PIECES, room).advance()

    assert steps.token.shape == (STEPS, PIECES)
    assert going.shape == ()


def test_the_steps_never_call_topk():
    """Recorded with topk, the search of 32 pieces and more broke the card within
    seconds, and only beside other work: no test on a CPU can see that."""

    class Commands(TorchDispatchMode):
        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            names.add(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    names: set[str] = set()
    script = random_script(4)
    with torch.inference_mode(), Commands():
        room = project(script.head, script.encoded).flatten(0, 1)
        Walk(script.head, script.symbols, PIECES, room).advance()

    assert "amax" in names
    assert not names & {"topk", "sort", "kthvalue"}


def test_a_batch_goes_to_the_smallest_walk_it_fits(monkeypatch):
    """A row without a piece costs the card as much as one with it. A batch that fits in
    none gets a walk of its own size."""
    script = random_script(3)
    kept: list[Walk] = []
    taken: list[int | None] = []
    run = Walk.run

    def seen(walk: Walk, *batch: Any) -> Any:
        taken.append(kept.index(walk) if walk in kept else None)
        return run(walk, *batch)

    monkeypatch.setattr(Walk, "run", seen)
    with torch.inference_mode():
        frames = project(script.head, script.encoded)
        half = FRAMES // 2
        room = frames.new_zeros(PIECES * half, frames.shape[2])
        kept += [Walk(script.head, script.symbols, rows, room) for rows in (8, 16, 32)]
        for part in (frames[:8], frames[:9], frames, frames[:, :half]):
            lengths = script.lengths[: len(part)].clamp_max(part.shape[1])
            greedy(
                script.head,
                part,
                lengths,
                script.symbols,
                NOISE,
                timed=False,
                recorded=kept,
            )

    assert taken == [0, 1, None, 2]


def test_sure_means_no_other_text_is_possible():
    certain = sure = 0
    for seed in SEEDS:
        script = random_script(seed)
        for piece, hypothesis in enumerate(script.ours()):
            alone = script.one_text_only(piece)
            certain += alone
            sure += hypothesis.sure
            assert alone or not hypothesis.sure, f"seed {seed}, piece {piece}"

    assert certain > 300
    assert sure > 0.95 * certain


def example(*said: tuple[int, str, str], frames: int = 9, symbols: int = 3) -> Script:
    """One piece, silent but for what is said: (frame, last label, scores).

    The scores read from the best: "a=-" is a tie where a leads, "-" is clear silence,
    "-=ab" has b within the noise too.
    """
    table = torch.full((1, frames, len(LABELS), len(LABELS)), -CLEAR - 1)
    table[..., BLANK] = 0
    for frame, last, scores in said:
        row = table[0, frame, LABELS.index(last)]
        row[:] = -CLEAR - 1
        best, _, close = scores.partition("=")
        row[LABELS.index(best)] = 0
        for below, label in zip((TIE, 0.8), close, strict=False):
            row[LABELS.index(label)] = -below
    return Script(table, torch.tensor([frames]), symbols)


@pytest.mark.parametrize("frame", range(2 * WINDOW + 2))
@pytest.mark.parametrize("scores", ["-=a", "a=-"])
def test_a_label_a_frame_earlier_or_later_is_the_same_text(frame, scores):
    """Wherever the window of the search ends."""
    script = example((frame, "-", scores), (frame + 1, "-", "a"), frames=20)

    (found,) = script.ours()

    assert found.labels == [0]
    assert [(found.labels, found.frames)] == script.gigaams_frames()
    assert found.sure
    assert script.one_text_only(0)


@pytest.mark.parametrize(
    ("said", "symbols"),
    [
        pytest.param([(4, "-", "a=b"), (5, "-", "a")], 3, id="two labels compete"),
        pytest.param([(4, "-", "a=-")], 3, id="a label or silence"),
        pytest.param([(8, "-", "a=-")], 3, id="a label or silence in the last frame"),
        pytest.param([(4, "-", "a=-"), (5, "-", "a=-")], 3, id="later it is a tie too"),
        pytest.param([(4, "-", "-=ab"), (5, "-", "a")], 3, id="a third label earlier"),
        pytest.param([(4, "-", "a=-b"), (5, "-", "a")], 3, id="a third label later"),
        pytest.param(
            [(4, "-", "-=a"), (4, "a", "b"), (5, "-", "a")],
            3,
            id="said earlier, it is followed by one more",
        ),
        pytest.param(
            [(4, "-", "a=-"), (4, "a", "b"), (5, "-", "a")],
            5,
            id="said later, it is not followed by one more",
        ),
        pytest.param(
            [(4, "-", "a=-"), (5, "-", "a"), (5, "a", "b"), (5, "b", "c")],
            2,
            id="said later, it leaves no room in its frame",
        ),
    ],
)
def test_a_tie_that_may_change_the_text_is_not_sure(said, symbols):
    script = example(*said, symbols=symbols)

    (found,) = script.ours()

    assert [found.labels] == script.gigaams()
    assert not found.sure
    assert not script.one_text_only(0)


def test_without_noise_every_text_is_sure():
    assert all(hypothesis.sure for hypothesis in random_script(1).ours(noise=0.0))


def test_pieces_without_a_frame_have_no_labels():
    script = random_script(2)
    script.lengths *= 0

    assert script.ours() == [Hypothesis([], [], sure=True)] * PIECES
