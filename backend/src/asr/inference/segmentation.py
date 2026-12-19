"""Records longer than 30 s are cut by the gigaam VAD, as transcribe_longform cuts them.

gigaam.vad_utils.segment_audio_file reads a file and cuts it. Here the audio is
already decoded, so the same steps run on the samples: the same VAD, the same
thresholds and the same rules for merging, padding and splitting.
tests/inference/test_segmentation.py checks that both give the same boundaries.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from gigaam.vad_utils import _min_prob_cuts, speech_timestamps

from asr.inference.audio import SAMPLE_RATE
from asr.settings import Segmentation

# Tolerances of gigaam.vad_utils.segment_audio_file.
EPSILON = 1e-9
INNER_MARGIN = 1e-3


@dataclass(frozen=True, slots=True)
class Piece:
    """A piece of a record: its samples and where it lies in the record, in seconds."""

    samples: np.ndarray
    start: float
    end: float


def cut(samples: np.ndarray, vad: Any, rules: Segmentation) -> list[Piece]:
    """The pieces of a long record. Silence gives no pieces."""
    audio = torch.from_numpy(samples)
    probs = vad.speech_probs(audio, batch_size=rules.vad_batch_size).numpy()
    return [
        Piece(audio[round(s * SAMPLE_RATE) : round(e * SAMPLE_RATE)].numpy(), s, e)
        for s, e in boundaries(probs, vad.step_sec, samples.size / SAMPLE_RATE, rules)
    ]


def boundaries(
    probs: np.ndarray, step_sec: float, total: float, rules: Segmentation
) -> list[tuple[float, float]]:
    """Start and end of each piece: the steps of segment_audio_file, line by line."""
    speech = speech_timestamps(
        probs,
        step_sec,
        total,
        rules.threshold,
        rules.neg_threshold,
        rules.min_speech_duration,
        rules.min_silence_duration,
    )
    limit = rules.strict_limit_duration
    inner = limit - max(2 * rules.pad, rules.merge_gap) - INNER_MARGIN
    margin = 0.1 * limit

    segs: list[tuple[float, float]] = []
    for start, end in speech:
        cuts = _min_prob_cuts(start, end, probs, 1 / step_sec, inner, margin)
        edges = [start, *cuts, end]
        segs += list(pairwise(edges))

    groups: list[list[int]] = []
    for q in range(len(segs)):
        if groups and segs[q][0] - segs[q - 1][1] <= rules.merge_gap + EPSILON:
            groups[-1][1] = q
        else:
            groups.append([q, q])

    found: list[tuple[float, float]] = []
    for i, j in groups:
        start = max(0.0, segs[i][0] - rules.pad)
        end = min(total, segs[j][1] + rules.pad)
        k = i
        while end - start > limit + EPSILON:
            candidates = []
            for m in range(k, j):
                middle = (segs[m][1] + segs[m + 1][0]) / 2
                if middle - start > limit + EPSILON:
                    break
                candidates.append((segs[m + 1][0] - segs[m][1], middle, m))
            _, middle, m = max(candidates)
            found.append((start, middle))
            start, k = middle, m + 1
        found.append((start, end))
    return found
