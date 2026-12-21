"""Greedy RNN-T decoding of a whole batch on the card, and which texts are sure.

The search is gigaam's own (decoding.RNNTGreedyDecoding): score a window of frames, take
the first one that is not blank, move the prediction network on. There each piece goes
through Python lists; here all pieces move together in tensors, and the CPU looks at the
card once in STEPS steps. For word times each label keeps the frame that said it, as
gigaam's token frames do; a batch nobody asked them for skips that copy.

A step is a few dozen small commands, and the CPU takes longer to send each than the
card to run it. So a step sends only what the next one needs and keeps what it scored;
whether a text is sure is judged once at the end, for all steps together.

Batches of other shapes round the last bit differently, so every score carries a little
noise. A label that leads by more than the noise wins in any batch. A closer lead is a
tie, and one kind of tie is harmless: the same label said one frame (40 ms) earlier or
later, after which both ways meet again. A piece with any other tie is not sure, and
engine.py computes it the way gigaam does (ADR 0012).
"""

from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import Tensor

# Frames scored at once, as in gigaam: most of them are blank.
WINDOW = 8
# Steps between two looks at the card: each look makes the CPU wait for it. Steps after
# the last frame change nothing.
STEPS = 8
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


@dataclass(frozen=True, slots=True)
class Steps:
    """What the steps scored and chose, step by step, for each piece."""

    # Where the window started.
    position: Tensor
    # The three best scores and their labels in each column: the frame before the
    # window, the window, the frame after it.
    best: Tensor
    label: Tensor
    # Frames passed; whether a label was found, and which (blank if none).
    ahead: Tensor
    found: Tensor
    token: Tensor
    # max_symbols labels in one frame: the search left it.
    full: Tensor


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
) -> list[Hypothesis]:
    """What gigaam's greedy search finds in each row of frames (pieces, frames, width),
    the encoder's output after project().

    noise: how far rounding may move the lead of one label over another. timed: each
    label keeps the frame it was said in.
    """
    steps = _walk(head, frames, lengths, max_symbols, noise)
    if steps is None:
        return [Hypothesis([], [], sure=True)] * len(frames)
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


def _walk(
    head: Any, frames: Tensor, lengths: Tensor, max_symbols: int, noise: float
) -> Steps | None:
    """The search itself; None if no piece has a frame."""
    joint, predictor = head.joint, head.decoder
    blank = predictor.blank_id
    count, size, width = frames.shape
    # The window, and a frame on each side: a tie at its edge is judged by both.
    offsets = torch.arange(-1, WINDOW + 1, device=frames.device)
    position = torch.zeros(count, dtype=torch.long, device=frames.device)
    repeats = torch.zeros_like(position)
    output, (hidden, cell) = predictor.predict(None, None, batch_size=count)
    predicted = joint.pred(output)
    taken: list[Steps] = []
    while bool((position < lengths).any()):
        for _ in range(STEPS):
            frame = position[:, None] + offsets
            index = frame.clamp(0, size - 1)[..., None].expand(-1, -1, width)
            best, label = joint.joint_net(frames.gather(1, index) + predicted).topk(3)
            top = label[..., 0]
            inside = frame < lengths[:, None]
            speaks = ((top != blank) & inside)[:, 1:-1]
            found = speaks.any(1)
            # A tie in the last frame waits: the next window shows what comes after it.
            tie = (best[:, -2, 0] - best[:, -2, 1] < noise) & inside[:, -2]
            ahead = torch.where(
                found,
                speaks.int().argmax(1),
                torch.where(tie, WINDOW - 1, WINDOW),
            )
            token = torch.where(
                found, top[:, 1:].gather(1, ahead[:, None])[:, 0], blank
            )
            output, (new_hidden, new_cell) = predictor.predict(
                token[:, None], (hidden, cell), batch_size=count
            )
            hidden = torch.where(found[None, :, None], new_hidden, hidden)
            cell = torch.where(found[None, :, None], new_cell, cell)
            predicted = torch.where(found[:, None, None], joint.pred(output), predicted)
            repeats = torch.where(found, torch.where(ahead > 0, 1, repeats + 1), 0)
            full = repeats >= max_symbols
            repeats = repeats.masked_fill(full, 0)
            taken.append(Steps(position, best, label, ahead, found, token, full))
            position = position + ahead + full
    if not taken:
        return None
    return Steps(
        *(
            torch.stack([getattr(step, field.name) for step in taken])
            for field in fields(Steps)
        )
    )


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
