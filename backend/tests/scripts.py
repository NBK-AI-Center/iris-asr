"""Pieces that say what a table tells them, on a real head, and every text a tie allows.

The tests of the search compare it with gigaam's own on them.
"""

from typing import Any

import torch
from gigaam.decoder import RNNTHead
from gigaam.decoding import RNNTGreedyDecoding
from torch import Tensor

from asr.inference.decoding import Hypothesis, greedy, project

# The labels; the last one is blank: nothing is said. As the last label it means that
# nothing has been said yet.
LABELS = "abc-"
BLANK = LABELS.index("-")
# A lead below NOISE is a tie. In the tables it is TIE or CLEAR, nothing between.
NOISE, TIE, CLEAR = 1.0, 0.5, 3.0
PIECES, FRAMES = 32, 12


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
