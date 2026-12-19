"""Long records are cut exactly as gigaam's transcribe_longform cuts them."""

from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch
from gigaam.vad_utils import segment_audio_file

from asr.inference.segmentation import boundaries, cut
from asr.settings import Segmentation
from tests import tiny


@pytest.fixture(scope="module")
def vad():
    return tiny.vad()


@pytest.mark.parametrize(
    ("seconds", "seed", "rules"),
    [
        (75.0, 1, Segmentation()),
        (200.0, 3, Segmentation()),
        (200.0, 4, Segmentation(merge_gap=0.3, pad=0.1)),
        (120.0, 5, Segmentation(strict_limit_duration=15.0, threshold=0.6)),
        (31.0, 6, Segmentation()),
    ],
)
def test_the_cut_equals_gigaams(vad, tmp_path: Path, seconds, seed, rules):
    path = tmp_path / "long.wav"
    soundfile.write(path, tiny.speech(seconds, seed=seed), 16_000, subtype="PCM_16")
    samples = soundfile.read(path, dtype="float32")[0]

    def probs(audio: torch.Tensor) -> np.ndarray:
        found: np.ndarray = vad.speech_probs(
            audio, batch_size=rules.vad_batch_size
        ).numpy()
        return found

    segments, expected = segment_audio_file(
        str(path),
        16_000,
        merge_gap=rules.merge_gap,
        pad=rules.pad,
        strict_limit_duration=rules.strict_limit_duration,
        vad=probs,
        threshold=rules.threshold,
        neg_threshold=rules.neg_threshold,
        min_speech_duration=rules.min_speech_duration,
        min_silence_duration=rules.min_silence_duration,
    )
    pieces = cut(samples, vad, rules)

    assert [(p.start, p.end) for p in pieces] == expected
    for piece, segment in zip(pieces, segments, strict=True):
        np.testing.assert_array_equal(piece.samples, segment.numpy())
    assert all(p.end - p.start <= rules.strict_limit_duration + 1e-6 for p in pieces)


def test_silence_gives_no_pieces():
    assert boundaries(np.zeros(1_000), 0.04, 40.0, Segmentation()) == []
