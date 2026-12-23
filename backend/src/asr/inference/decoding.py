"""Greedy RNN-T decoding of a whole batch on the card, and which texts are sure.

The search is gigaam's own (decoding.RNNTGreedyDecoding): score a window of frames, take
the first one that is not blank, move the prediction network on. There each piece goes
through Python lists; here all pieces move together in tensors, and the CPU looks at the
card once in STEPS steps. For word times each label keeps the frame that said it, as
gigaam's token frames do; a batch nobody asked them for skips that copy.

A step is a few dozen small commands, and the CPU takes longer to send each than the
card to run it. So a card records STEPS steps once, when the process starts, and repeats
them with one command (ADR 0022). A step does only what the next one needs and keeps
what it scored; whether a text is sure is judged once at the end, for all of them.

Batches of other shapes round the last bit differently, so every score carries a little
noise. A label that leads by more than the noise wins in any batch. A closer lead is a
tie, and one kind of tie is harmless: the same label said one frame (40 ms) earlier or
later, after which both ways meet again. A piece with any other tie is not sure, and
engine.py computes it the way gigaam does (ADR 0012).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch import Tensor

# Frames scored at once, as in gigaam: most of them are blank.
WINDOW = 8
# Steps between two looks at the card: each look makes the CPU wait for it. Steps after
# the last frame change nothing.
STEPS = 8
# Runs before the recording: in the first ones cuDNN and PyTorch get ready.
WARM_UPS = 3
NOTHING = -1


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """The labels of one piece, and whether they stay the same in any batch."""

    labels: list[int]
    # The frame each label was said in; empty if the words are not timed. Where the
    # label might have come a frame earlier or later, that frame may differ from
    # another batch's by one.
    frames: list[int]
    sure: bool


class Steps(NamedTuple):
    """What the steps scored and chose, step by step, for each piece."""

    # Where the window started.
    position: Tensor
    # In each column (the frame before the window, the window, the frame after it) the
    # three best scores, and the labels of the first two.
    best: Tensor
    label: Tensor
    # Frames passed; whether a label was found, and which (blank if none).
    ahead: Tensor
    found: Tensor
    token: Tensor
    # max_symbols labels in one frame: the search left it.
    full: Tensor


class _State(NamedTuple):
    """Where the search stands in each piece."""

    position: Tensor
    # Labels said in this frame so far.
    repeats: Tensor
    # What the prediction network remembers, and what the joint reads of it.
    hidden: Tensor
    cell: Tensor
    predicted: Tensor

    def move(self, state: _State) -> None:
        """Stands where that state does; the tensors stay the same."""
        for ours, theirs in zip(self, state, strict=True):
            ours.copy_(theirs)


class Walk:
    """The steps of the search over a batch of up to `rows` pieces.

    What the steps read and write stays in its place: so a card can record them once and
    repeat them for any batch that fits. A batch writes over the one before, so a walk
    belongs to one thread.
    """

    def __init__(self, head: Any, max_symbols: int, rows: int, room: Tensor) -> None:
        self.head, self.max_symbols, self.rows = head, max_symbols, rows
        # The frames of the batch (frames, width), one piece after another. The walks of
        # one thread may share this room.
        self.room = room
        numbers = torch.arange(rows, device=room.device)
        self._numbers = numbers
        # Where each piece begins in the room, its last place there, its own frames.
        self._first = torch.zeros_like(numbers)
        self._last = numbers.new_zeros(())
        self._lengths = torch.zeros_like(numbers)
        self._noise = room.new_zeros(())
        # The window, and a frame on each side: a tie at its edge is judged by both.
        self._offsets = torch.arange(-1, WINDOW + 1, device=room.device)
        output, (hidden, cell) = head.decoder.predict(None, None, batch_size=rows)
        nothing = torch.zeros_like(numbers)
        self._start = _State(nothing, nothing, hidden, cell, head.joint.pred(output))
        self._state = _State(*(tensor.clone() for tensor in self._start))
        # The recorded steps, and where they leave what they gave.
        self._recorded: tuple[torch.cuda.CUDAGraph, Steps, Tensor] | None = None

    def fits(self, frames: Tensor) -> bool:
        count, size, _ = frames.shape
        return count <= self.rows and count * size <= len(self.room)

    def record(self, memory: Any) -> None:
        """From now on the card repeats the steps by one command. While it records them,
        nothing else may run on it. memory: what the walks of one thread share, as they
        never run at once (torch.cuda.graph_pool_handle)."""
        for _ in range(WARM_UPS):
            self.advance()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, memory, torch.cuda.current_stream()):
            steps, going = self.advance()
        self._recorded = graph, steps, going

    def run(self, frames: Tensor, lengths: Tensor, noise: float) -> Steps:
        """The search over one batch (pieces, frames, width), from the start."""
        count, size, _ = frames.shape
        self.room[: count * size] = frames.flatten(0, 1)
        # A row without a piece has no frames of its own: it says nothing, whatever it
        # reads.
        self._first.copy_((self._numbers * size).clamp_max(len(self.room) - size))
        self._last.fill_(size - 1)
        self._lengths.zero_()
        self._lengths[:count] = lengths
        self._noise.fill_(noise)
        self._state.move(self._start)
        taken: list[Steps] = []
        more = True
        while more:
            if self._recorded is None:
                steps, going = self.advance()
            else:
                graph, steps, going = self._recorded
                graph.replay()
            # Copies: the next steps leave theirs in the same place.
            taken.append(Steps(*(tensor[:, :count].clone() for tensor in steps)))
            more = bool(going)
        return Steps(*(torch.cat(parts) for parts in zip(*taken, strict=True)))

    def advance(self) -> tuple[Steps, Tensor]:
        """STEPS steps, and whether any piece has frames after them. This is what a card
        records: nothing here may read a tensor or depend on the batch."""
        state = self._state
        taken: list[Steps] = []
        for _ in range(STEPS):
            state, step = self._step(state)
            taken.append(step)
        # Before the state moves on: the first step points into it.
        steps = Steps(*(torch.stack(parts) for parts in zip(*taken, strict=True)))
        self._state.move(state)
        return steps, (state.position < self._lengths).any()

    def _step(self, state: _State) -> tuple[_State, Steps]:
        joint, predictor = self.head.joint, self.head.decoder
        blank = predictor.blank_id
        frame = state.position[:, None] + self._offsets
        index = self._first[:, None] + frame.clamp_min(0).minimum(self._last)
        best, label = _three_best(joint.joint_net(self.room[index] + state.predicted))
        top = label[..., 0]
        inside = frame < self._lengths[:, None]
        speaks = ((top != blank) & inside)[:, 1:-1]
        found = speaks.any(1)
        # A tie in the last frame waits: the next window shows what comes after it.
        tie = (best[:, -2, 0] - best[:, -2, 1] < self._noise) & inside[:, -2]
        ahead = torch.where(
            found, speaks.int().argmax(1), torch.where(tie, WINDOW - 1, WINDOW)
        )
        token = torch.where(found, top[:, 1:].gather(1, ahead[:, None])[:, 0], blank)
        output, (hidden, cell) = predictor.predict(
            token[:, None], (state.hidden, state.cell), batch_size=self.rows
        )
        repeats = torch.where(found, torch.where(ahead > 0, 1, state.repeats + 1), 0)
        full = repeats >= self.max_symbols
        after = _State(
            state.position + ahead + full,
            repeats.masked_fill(full, 0),
            torch.where(found[None, :, None], hidden, state.hidden),
            torch.where(found[None, :, None], cell, state.cell),
            torch.where(found[:, None, None], joint.pred(output), state.predicted),
        )
        return after, Steps(state.position, best, label, ahead, found, token, full)


def project(head: Any, encoded: Tensor) -> Tensor:
    """The encoder's output (pieces, width, frames) as the joint reads it."""
    layer = head.joint.enc
    frames: Tensor = layer(encoded.transpose(1, 2).to(layer.weight.dtype))
    return frames


def greedy(
    head: Any,
    frames: Tensor,
    lengths: Tensor,
    max_symbols: int,
    noise: float,
    *,
    timed: bool,
    recorded: Iterable[Walk] = (),
) -> list[Hypothesis]:
    """What gigaam's greedy search finds in each row of frames (pieces, frames, width),
    the encoder's output after project().

    noise: how far rounding may move the lead of one label over another. timed: each
    label keeps the frame it was said in. recorded: the walks this thread has recorded,
    from small to large; a batch that fits in none of them gets a walk of its own size.
    """
    count, size, width = frames.shape
    if not size:
        return [Hypothesis([], [], sure=True)] * count
    walk = next((walk for walk in recorded if walk.fits(frames)), None)
    if walk is None:
        walk = Walk(head, max_symbols, count, frames.new_empty(count * size, width))
    steps = walk.run(frames, lengths, noise)
    found = torch.where(steps.found, steps.token, NOTHING)
    if not timed:
        said = found.T.tolist()
        unsure = _doubts(steps, lengths, head.decoder.blank_id, noise).tolist()
        return [
            Hypothesis([label for label in row if label != NOTHING], [], sure=not doubt)
            for row, doubt in zip(said, unsure, strict=True)
        ]
    # One copy from the card: the label of each step and the frame it was said in.
    moved = steps.position + steps.ahead
    said, when = torch.stack((found, moved)).transpose(1, 2).tolist()
    unsure = _doubts(steps, lengths, head.decoder.blank_id, noise).tolist()
    return [
        Hypothesis(
            [label for label in row if label != NOTHING],
            [at for label, at in zip(row, places, strict=True) if label != NOTHING],
            sure=not doubt,
        )
        for row, places, doubt in zip(said, when, unsure, strict=True)
    ]


def _three_best(scores: Tensor) -> tuple[Tensor, Tensor]:
    """The three best scores of each row, and the labels of the first two.

    Not topk: on many rows torch 2.15 computes it with other kernels. Once a card has
    recorded those, they may reach outside their memory, and the process loses its card
    (ADR 0022).
    """
    first, top = scores.max(-1, keepdim=True)
    others = scores.scatter(-1, top, -torch.inf)
    second, runner_up = others.max(-1, keepdim=True)
    third = others.scatter_(-1, runner_up, -torch.inf).amax(-1, keepdim=True)
    return torch.cat((first, second, third), -1), torch.cat((top, runner_up), -1)


def _doubts(steps: Steps, lengths: Tensor, blank: int, noise: float) -> Tensor:
    """Whether a tie could have changed the labels of each piece: every step at once,
    (steps, pieces, columns)."""
    offsets = torch.arange(-1, WINDOW + 1, device=lengths.device)
    frame = steps.position[..., None] + offsets
    inside = (frame >= 0) & (frame < lengths[:, None])
    top, second = steps.label[..., 0], steps.label[..., 1]
    clear = steps.best[..., 0] - steps.best[..., 1] >= noise
    no_third = steps.best[..., 0] - steps.best[..., 2] >= noise
    speaks = (top != blank) & inside
    column = steps.ahead + 1

    made = (offsets >= 0) & (offsets < (steps.ahead + steps.found)[..., None])
    ties = inside & ~clear & made
    early = steps.found & _pick(ties, column - 1)
    late = steps.found & _pick(ties, column)
    # Earlier: that frame could say this label only. Later: this frame could only stay
    # silent, and then the next one surely says the label.
    same = steps.token[..., None]
    before = _pick(no_third & (second == same), column - 1)
    after = _pick(no_third & (second == blank), column) & _pick(
        speaks & clear & (top == same), column + 1
    )
    other = ties.sum(-1) > early.int() + late.int()
    unsure = other | (early & ~before) | (late & ~after)

    # The last label might have come a frame earlier or later: both ways meet only if
    # nothing else is said after it, there and here.
    silent = (top == blank) & clear
    unsure |= (_before(early) & ~silent[..., 0]) | (_before(late) & ~silent[..., 1])

    # max_symbols labels in one frame: the search leaves it. A harmless tie moves one
    # label to the next frame, so near it the other way would leave the frame a label
    # sooner or later.
    moved = steps.position + steps.ahead
    number = torch.arange(len(moved), device=moved.device)[:, None]
    last = torch.where(early | late, number, -1).cummax(0).values
    tied = torch.where(last >= 0, moved.gather(0, last.clamp_min(0)), -2)
    unsure |= steps.full & (moved - tied <= 1)
    return unsure.any(0)


def _pick(facts: Tensor, column: Tensor) -> Tensor:
    """One column of facts (..., columns) for each row."""
    index = column.clamp_max(facts.shape[-1] - 1)[..., None]
    return facts.gather(-1, index)[..., 0]


def _before(facts: Tensor) -> Tensor:
    """The facts of the step before; nothing before the first one."""
    return torch.cat((torch.zeros_like(facts[:1]), facts[:-1]))
