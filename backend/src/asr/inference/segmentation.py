"""Records longer than 30 s are cut by the gigaam VAD, as transcribe_longform cuts them.

gigaam.vad_utils.segment_audio_file reads a whole file, then cuts it. Here the cut
follows the decoder. The VAD hears a record in calls of vad_batch_size windows of 10 s,
each window on its own, so it can hear a record block by block as it is decoded: the
very calls it makes on the whole record, with the same samples and shapes, so the same
bits. A piece is given as soon as no later audio can change it: a pause longer than
merge_gap has closed it, or the speech goes on past the limit of a piece (ADR 0028). The
rules of the cut are those of segment_audio_file, line by line;
tests/inference/test_segmentation.py checks that both give the same boundaries.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import count, pairwise
from typing import Any

import numpy as np
import torch
from gigaam.vad_utils import _min_prob_cuts

from asr.inference.audio import SAMPLE_RATE
from asr.settings import Segmentation

# Tolerances of gigaam.vad_utils.segment_audio_file and speech_timestamps.
EPSILON = 1e-9
INNER_MARGIN = 1e-3

type Bounds = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Piece:
    """A piece of a record: its samples and where it lies in the record, in seconds."""

    samples: np.ndarray
    start: float
    end: float


class Cut:
    """A long record cut as it is decoded. Silence gives no pieces.

    marks() are the samples at which each call of the VAD can run. heard() takes the
    samples up to the next one: the VAD hears its block, and the pieces it settles come
    back. end() takes the whole record and gives the rest of its pieces.
    """

    def __init__(self, vad: Any, rules: Segmentation) -> None:
        self._vad = vad
        self._rules = rules
        self._cutter = Cutter(vad.step_sec, rules)
        self._block, self._overlap = _blocks(vad, rules.vad_batch_size)
        self._heard = 0

    def marks(self) -> Iterable[int]:
        """Where the blocks of the VAD end, one after another; none if it hears the
        record whole."""
        if not self._block:
            return ()
        return count(self._block + self._overlap, self._block)

    def heard(self, samples: np.ndarray) -> list[Piece]:
        """The pieces settled by the samples up to the next mark, after those given."""
        self._listen(samples)
        return self._pieces(samples, self._cutter.settled(samples.size / SAMPLE_RATE))

    def end(self, samples: np.ndarray) -> list[Piece]:
        """The rest of the pieces of the whole record."""
        while self._block and samples.size >= self._next_end():
            self._listen(samples)
        # The last call of speech_probs on the whole record: a batch of fewer
        # windows, then the tail.
        rest = samples[self._heard * self._block :]
        self._cutter.feed(self._probabilities(rest))
        return self._pieces(samples, self._cutter.finish(samples.size / SAMPLE_RATE))

    def _listen(self, samples: np.ndarray) -> None:
        """The VAD on the next block, as speech_probs hears it in the whole record."""
        block = samples[self._heard * self._block : self._next_end()]
        self._cutter.feed(self._probabilities(block))
        self._heard += 1

    def _next_end(self) -> int:
        return (self._heard + 1) * self._block + self._overlap

    def _probabilities(self, samples: np.ndarray) -> np.ndarray:
        found: np.ndarray = self._vad.speech_probs(
            torch.from_numpy(samples), batch_size=self._rules.vad_batch_size
        ).numpy()
        return found

    @staticmethod
    def _pieces(samples: np.ndarray, bounds: list[Bounds]) -> list[Piece]:
        return [
            Piece(samples[round(s * SAMPLE_RATE) : round(e * SAMPLE_RATE)], s, e)
            for s, e in bounds
        ]


def _blocks(vad: Any, batch_size: int) -> tuple[int, int]:
    """Samples between two calls of the VAD on a long record, and the samples a call
    takes past its block: the window of the STFT outruns its hop.

    speech_probabilities gives each call the features of its own samples only if the
    STFT is not centred and its window is n_fft; otherwise every call reads features of
    the whole record, and the VAD hears the record once it is whole: (0, 0).
    """
    features = vad.preprocessor
    if features.center or features.n_fft != features.win_length:
        return 0, 0
    subsampling = vad.cfg.encoder.subsampling_factor
    step = subsampling * features.hop_length
    window = round(vad.cfg.vad.window_sec * SAMPLE_RATE / step) * subsampling
    block: int = batch_size * window * features.hop_length
    overlap: int = features.n_fft - features.hop_length
    return block, overlap


class Cutter:
    """The steps of segment_audio_file on probabilities that come block by block.

    feed() runs the hysteresis of speech_timestamps over the next probabilities;
    settled() gives the pieces no later probability can change; finish() gives the rest
    once the record has ended. Their pieces together are segment_audio_file's.
    """

    def __init__(self, step_sec: float, rules: Segmentation) -> None:
        self._rules = rules
        # The very expressions of speech_timestamps, so the seconds match to the bit.
        self._step_sec = step_sec
        self._steps_per_sec = 1 / step_sec
        self._min_silence_steps = math.ceil(
            rules.min_silence_duration / step_sec - 1e-9
        )
        self._probs = np.empty(0, np.float32)
        # speech_timestamps' state, carried from one block to the next.
        self._triggered = False
        self._start = 0
        self._temp_end: int | None = None
        # Segments of speech that has ended, not yet in a piece given.
        self._segs: list[Bounds] = []
        # Where the next piece starts, if it goes on from the last one given.
        self._from: float | None = None

    def feed(self, probs: np.ndarray) -> None:
        """The next probabilities of the record, and the speech they end."""
        rules, first = self._rules, self._probs.size
        self._probs = np.concatenate((self._probs, probs))
        for step, prob in enumerate(probs.tolist(), start=first):
            if prob >= rules.threshold:
                self._temp_end = None
                if not self._triggered:
                    self._triggered, self._start = True, step
                continue
            if prob < rules.neg_threshold and self._triggered:
                if self._temp_end is None:
                    self._temp_end = step
                if step - self._temp_end + 1 < self._min_silence_steps:
                    continue
                if (self._temp_end - self._start) * self._step_sec > (
                    rules.min_speech_duration
                ):
                    self._speech(
                        self._seconds(self._start), self._seconds(self._temp_end)
                    )
                self._temp_end, self._triggered = None, False

    def settled(self, heard: float) -> list[Bounds]:
        """Pieces that no later probability can change, after those given before.

        heard: seconds of the record decoded so far. A group of segments is closed
        once later speech cannot start within merge_gap of its end, and its padded end
        is decoded: then the whole record cuts it the same way. A group that goes on
        gives the pieces it is already too long for.
        """
        # Later speech starts here at the soonest: where the speech going on began,
        # or past the last probability.
        later = self._seconds(self._start if self._triggered else self._probs.size)
        given: list[Bounds] = []
        closed = True
        while self._segs and closed:
            size = self._group()
            end = self._segs[size - 1][1]
            after = self._segs[size][0] if size < len(self._segs) else later
            closed = (
                after - end > self._rules.merge_gap + EPSILON
                and end + self._rules.pad <= heard
            )
            given += self._split(size, heard, closed=closed)
        return given

    def finish(self, total: float) -> list[Bounds]:
        """The rest of the pieces, once the record of total seconds has ended."""
        start = self._seconds(self._start)
        if self._triggered and total - start > self._rules.min_speech_duration:
            self._speech(start, total)
        self._triggered = False
        pieces: list[Bounds] = []
        while self._segs:
            pieces += self._split(self._group(), total, closed=True)
        return pieces

    def _seconds(self, step: int) -> float:
        return step / self._steps_per_sec

    def _speech(self, start: float, end: float) -> None:
        """Speech from start to end, split at the least likely steps if too long."""
        rules = self._rules
        limit = rules.strict_limit_duration
        inner = limit - max(2 * rules.pad, rules.merge_gap) - INNER_MARGIN
        margin = 0.1 * limit
        cuts = _min_prob_cuts(
            start, end, self._probs, self._steps_per_sec, inner, margin
        )
        self._segs += pairwise([start, *cuts, end])

    def _group(self) -> int:
        """Segments in the first group: pauses within it are at most merge_gap."""
        for size, (one, other) in enumerate(pairwise(self._segs), start=1):
            if other[0] - one[1] > self._rules.merge_gap + EPSILON:
                return size
        return len(self._segs)

    def _split(self, size: int, heard: float, *, closed: bool) -> list[Bounds]:
        """The pieces of the first group, of size segments, padded, split at its longest
        pauses to fit the limit.

        A piece looks for its pause no further than the limit from its start. So once a
        segment ends past that, the piece is settled, though the group goes on: a later
        pause lies past the limit too.
        """
        rules, segs = self._rules, self._segs
        limit = rules.strict_limit_duration
        found: list[Bounds] = []
        start = self._from
        if start is None:
            start = max(0.0, segs[0][0] - rules.pad)
        end = min(heard, segs[size - 1][1] + (rules.pad if closed else 0.0))
        k = 0
        while end - start > limit + EPSILON:
            candidates = []
            for m in range(k, size - 1):
                middle = (segs[m][1] + segs[m + 1][0]) / 2
                if middle - start > limit + EPSILON:
                    break
                candidates.append((segs[m + 1][0] - segs[m][1], middle, m))
            _, middle, m = max(candidates)
            found.append((start, middle))
            start, k = middle, m + 1
        if closed:
            found.append((start, end))
        self._from = None if closed else start
        del segs[: size if closed else k]
        return found
