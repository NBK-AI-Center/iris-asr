"""The steps of the search for a card: five commands each, where PyTorch sends 44.

The search is that of decoding.Walk. Here everything between the two matrix products of
a step is one of three commands (kernels.cu), and the LSTM of the head goes by its
formula in float32. cuDNN may round it coarser: that moves a lead of one label over
another by less than HEAD_NOISE (engine.py), and a closer choice is made by gigaam's own
search (ADR 0023).
"""

from dataclasses import dataclass
from typing import Any

import structlog
import torch
from torch import Tensor

from asr.inference.decoding import STEPS, WINDOW, Steps, Walk, greedy
from asr.inference.kernels import Send

# The window, and a frame on each side.
COLUMNS = WINDOW + 2
# The frames of a proof: how many, and how far above speech the last of them are.
PROOF_FRAMES = 24
PROOF_LOUDNESS = 100.0

log = structlog.stdlib.get_logger("search")


@dataclass(frozen=True, slots=True)
class Weights:
    """The weights of a head as the commands read them; walks share them."""

    # What each label gives to the gates of the LSTM, with their biases.
    entries: Tensor
    # What the state of the LSTM gives to the joint network, then to the gates.
    after: Tensor


@torch.inference_mode()
def weights(head: Any) -> Weights:
    lstm = head.decoder.lstm
    entries = head.decoder.embed.weight @ lstm.weight_ih_l0.T
    made = Weights(
        entries + lstm.bias_ih_l0 + lstm.bias_hh_l0,
        torch.cat((head.joint.pred.weight, lstm.weight_hh_l0)).T.contiguous(),
    )
    if entries.is_cuda:
        # The threads of the search read them on streams of their own.
        torch.cuda.synchronize(entries.device)
    return made


class CardWalk(Walk):
    """decoding.Walk in the commands of a card."""

    def __init__(
        self,
        head: Any,
        max_symbols: int,
        rows: int,
        room: Tensor,
        weights: Weights,
        send: Send,
    ) -> None:
        super().__init__(head, max_symbols, rows, room)
        self._weights, self._send = weights, send
        # The joint reads its part without the bias, the gates read the rest.
        start = self._start._replace(predicted=self._start.hidden[0] @ weights.after)
        self._start = start
        self._state = start._replace(
            **{name: tensor.clone() for name, tensor in start._asdict().items()}
        )

    def advance(self) -> tuple[Steps, Tensor]:
        state, rows, width = self._state, self.rows, self.room.shape[1]
        joint, blank = self.head.joint, self.head.decoder.blank_id
        last = joint.joint_net[1]
        cells, stride = state.hidden.shape[-1], state.predicted.shape[-1]
        # Where each step starts, and after them where the next one would.
        position = state.position.new_empty(STEPS + 1, rows)
        repeats = torch.empty_like(position)
        position[0], repeats[0] = state.position, state.repeats
        steps = Steps(
            position[:STEPS],
            best=self.room.new_empty(STEPS, rows, COLUMNS, 3),
            label=position.new_empty(STEPS, rows, COLUMNS, 2),
            ahead=position.new_empty(STEPS, rows),
            found=position.new_empty(STEPS, rows, dtype=torch.bool),
            token=position.new_empty(STEPS, rows),
            full=position.new_empty(STEPS, rows, dtype=torch.bool),
        )
        frames = rows * COLUMNS
        for number in range(STEPS):
            here = Steps(*(tensor[number] for tensor in steps))
            joined = self.room.new_empty(frames, width)
            places = self._first, self._last, here.position
            heard = state.predicted, joint.pred.bias, joined
            sizes = COLUMNS, width, stride
            self._send("look", frames, width, self.room, *places, *heard, *sizes)
            scores = joined @ last.weight.T
            best = here.best, here.label, scores.shape[1]
            self._send("choose", frames, 1, scores, last.bias, *best)
            self._send(
                "say",
                rows,
                cells,
                here.best,
                here.label,
                self._lengths,
                self._noise,
                self._weights.entries,
                state.predicted,
                here.position,
                repeats[number],
                position[number + 1],
                repeats[number + 1],
                state.hidden,
                state.cell,
                here.ahead,
                here.found,
                here.token,
                here.full,
                COLUMNS,
                blank,
                self.max_symbols,
                cells,
                width,
            )
            torch.mm(state.hidden[0], self._weights.after, out=state.predicted)
        state.position.copy_(position[STEPS])
        state.repeats.copy_(repeats[STEPS])
        return steps, (state.position < self._lengths).any()


def proved(ours: CardWalk, plain: Walk, memory: Any, noise: float) -> bool:
    """Records our walk. False if the card does not run it or finds other labels or
    leads than by PyTorch's steps: then those run."""
    try:
        ours.record(memory)
        if same_search(ours, plain, noise):
            return True
        reason = "other labels or leads"
    # A card that is broken stops PyTorch's steps too, and with them the start.
    except RuntimeError as error:
        reason = str(error)
    log.warning("the search runs by PyTorch's steps", reason=reason, rows=plain.rows)
    return False


@torch.inference_mode()
def same_search(one: Walk, other: Walk, noise: float) -> bool:
    """Whether both find the same labels in the same frames, and by the same leads: a
    lead that comes out too large would hide a close choice. The frames are noise that
    grows from silence: at first a piece says nothing, at the end something in each."""
    room, size = one.room, min(PROOF_FRAMES, len(one.room) // one.rows)
    random = torch.Generator(room.device).manual_seed(0)
    frames = torch.randn(
        one.rows, size, room.shape[1], device=room.device, generator=random
    )
    frames *= torch.linspace(0, PROOF_LOUDNESS, size, device=room.device)[:, None]
    lengths = torch.full((one.rows,), size, device=room.device)
    found, expected = (
        greedy(
            walk.head,
            frames,
            lengths,
            walk.max_symbols,
            noise,
            timed=False,
            recorded=[walk],
        )
        for walk in (one, other)
    )
    # A close choice may go either way: such a piece proves nothing.
    sure = [
        (ours, theirs)
        for ours, theirs in zip(found, expected, strict=True)
        if ours.sure and theirs.sure
    ]
    if 2 * len(sure) <= one.rows or any(a.labels != b.labels for a, b in sure):
        return False
    left = one.run(frames, lengths, noise)
    # On frames this loud cuDNN rounds the LSTM too coarse to judge a lead by.
    with torch.backends.cudnn.flags(enabled=False):
        right = other.run(frames, lengths, noise)
    count = min(len(left.position), len(right.position))
    # After a close choice a piece may read other frames or remember another label.
    place = left.position[:count] == right.position[:count]
    same = (place & (left.token[:count] == right.token[:count])).all(0)
    shift = (left.best[:count, same] - right.best[:count, same]).diff().abs()
    return 2 * int(same.sum()) > one.rows and bool((shift <= noise).all())
