"""Long records are cut exactly as gigaam's transcribe_longform cuts them, while they
are decoded."""

from itertools import takewhile
from pathlib import Path
from typing import Any

import gigaam
import numpy as np
import pytest
import soundfile
import torch
from gigaam import vad_utils

from asr.inference.segmentation import Bounds, Cut, Cutter, Piece
from asr.settings import Segmentation
from tests import tiny

STEP = 0.04
RATE = 16_000


@pytest.fixture(scope="module")
def vad():
    return tiny.vad()


class Listened:
    """The VAD, and what it gave in each call."""

    def __init__(self, vad: Any) -> None:
        self.vad = vad
        self.step_sec, self.preprocessor, self.cfg = (
            vad.step_sec,
            vad.preprocessor,
            vad.cfg,
        )
        self.calls: list[np.ndarray] = []

    def speech_probs(self, audio: torch.Tensor, batch_size: int) -> torch.Tensor:
        found: torch.Tensor = self.vad.speech_probs(audio, batch_size=batch_size)
        self.calls.append(found.numpy())
        return found


def by_gigaam(
    path: Path, rules: Segmentation, probs: Any
) -> tuple[list[torch.Tensor], list[Bounds]]:
    """segment_audio_file with these rules; probs: the VAD, as transcribe_longform
    takes it."""
    segments, bounds = vad_utils.segment_audio_file(
        str(path),
        RATE,
        merge_gap=rules.merge_gap,
        pad=rules.pad,
        strict_limit_duration=rules.strict_limit_duration,
        vad=probs,
        threshold=rules.threshold,
        neg_threshold=rules.neg_threshold,
        min_speech_duration=rules.min_speech_duration,
        min_silence_duration=rules.min_silence_duration,
    )
    return segments, bounds


def decoded(samples: np.ndarray, cut: Cut) -> tuple[list[Piece], list[Piece]]:
    """The pieces as the service gets them: before the end, as the record is decoded up
    to each mark, and at the end."""
    early: list[Piece] = []
    for mark in takewhile(lambda mark: mark <= samples.size, cut.marks()):
        early += cut.heard(samples[:mark])
    return early, cut.end(samples)


@pytest.mark.parametrize(
    ("seconds", "seed", "rules"),
    [
        (75.0, 1, Segmentation()),
        (75.0, 1, Segmentation(vad_batch_size=1)),
        (200.0, 3, Segmentation(vad_batch_size=2)),
        (200.0, 4, Segmentation(merge_gap=0.3, pad=0.1, vad_batch_size=3)),
        (120.0, 5, Segmentation(strict_limit_duration=15.0, threshold=0.6)),
        (120.0, 5, Segmentation(strict_limit_duration=15.0, vad_batch_size=1)),
        (31.0, 6, Segmentation(vad_batch_size=1)),
    ],
)
def test_the_cut_of_a_record_in_decoding_equals_gigaams(
    vad, tmp_path: Path, seconds, seed, rules
):
    path = tmp_path / "long.wav"
    soundfile.write(path, tiny.speech(seconds, seed=seed), RATE, subtype="PCM_16")
    samples = soundfile.read(path, dtype="float32")[0]

    def probs(audio: torch.Tensor) -> np.ndarray:
        found: np.ndarray = vad.speech_probs(
            audio, batch_size=rules.vad_batch_size
        ).numpy()
        return found

    segments, expected = by_gigaam(path, rules, probs)
    early, rest = decoded(samples, Cut(vad, rules))
    pieces = early + rest

    assert [(p.start, p.end) for p in pieces] == expected
    for piece, segment in zip(pieces, segments, strict=True):
        np.testing.assert_array_equal(piece.samples, segment.numpy())
    assert all(p.end - p.start <= rules.strict_limit_duration + 1e-6 for p in pieces)


def test_a_whole_record_is_cut_at_its_end_alone(vad):
    """end() hears the blocks nobody named to it before."""
    samples = tiny.speech(75.0, seed=1)
    rules = Segmentation(vad_batch_size=1)

    pieces = Cut(vad, rules).end(samples)

    early, rest = decoded(samples, Cut(vad, rules))
    assert [(p.start, p.end) for p in pieces] == [
        (p.start, p.end) for p in early + rest
    ]


def test_pieces_come_before_the_record_is_decoded(vad):
    samples = tiny.speech(200.0, seed=3)

    early, rest = decoded(samples, Cut(vad, Segmentation(vad_batch_size=1)))

    assert early
    assert rest
    assert early[-1].end <= rest[0].start


@pytest.mark.parametrize("blocks", [1, 2, 3])
@pytest.mark.parametrize("past", [-161, -160, -159, -1, 0, 1, 159, 160, 320, 4_000])
def test_the_vad_hears_in_blocks_what_it_hears_in_the_whole_record(vad, blocks, past):
    """The very calls of speech_probs on the whole record, so the same bits: a block
    ends at its last window, plus the samples its STFT reads past it."""
    batch = 2
    block = batch * 10 * RATE
    size = blocks * block + past
    samples = tiny.speech(size / RATE + 1, seed=blocks)[:size]
    listened = Listened(vad)

    decoded(samples, Cut(listened, Segmentation(vad_batch_size=batch)))

    whole = vad.speech_probs(torch.from_numpy(samples), batch_size=batch).numpy()
    np.testing.assert_array_equal(np.concatenate(listened.calls), whole)
    complete = blocks if past >= 160 else blocks - 1
    assert len(listened.calls) == complete + 1


def test_a_vad_that_reads_the_whole_record_hears_it_once_it_is_whole(tmp_path):
    """A centred STFT reads features of the whole record in every call."""
    config = tiny.vad_config()
    config["preprocessor"]["center"] = True
    centred = gigaam.GigaAMVAD(config).eval()
    tiny.randomize(centred, 1, 0.3)
    listened = Listened(centred)
    rules = Segmentation(vad_batch_size=1)
    path = tmp_path / "long.wav"
    soundfile.write(path, tiny.speech(45.0, seed=2), RATE, subtype="PCM_16")
    samples = soundfile.read(path, dtype="float32")[0]

    early, rest = decoded(samples, Cut(listened, rules))

    assert early == []
    assert len(listened.calls) == 1

    def probs(audio: torch.Tensor) -> np.ndarray:
        found: np.ndarray = centred.speech_probs(audio, batch_size=1).numpy()
        return found

    _, expected = by_gigaam(path, rules, probs)
    assert [(p.start, p.end) for p in rest] == expected


def random_probs(rng: np.random.Generator, steps: int) -> np.ndarray:
    """Probabilities as a VAD gives them: speech, pauses, doubt; now and then speech
    longer than any piece. In half of the records nobody pauses for long."""
    probs = np.empty(steps, np.float32)
    pause = int(rng.choice([6, 25]))
    at = 0
    while at < steps:
        kind = rng.choice(4, p=[0.4, 0.4, 0.15, 0.05])
        mean = (150, pause, 5, 1_200)[kind]
        low, high = ((0.5, 1.0), (0.0, 0.35), (0.3, 0.6), (0.4, 1.0))[kind]
        length = min(int(rng.exponential(mean)) + 1, steps - at)
        probs[at : at + length] = rng.uniform(low, high, length)
        at += length
    return probs


def random_rules(rng: np.random.Generator) -> Segmentation:
    threshold = float(rng.uniform(0.4, 0.7))
    return Segmentation(
        merge_gap=float(rng.uniform(0, 1.5)),
        pad=float(rng.uniform(0, 0.5)),
        strict_limit_duration=float(rng.uniform(8, 30)),
        threshold=threshold,
        neg_threshold=float(rng.uniform(0.2, threshold)),
        min_speech_duration=float(rng.uniform(0, 0.5)),
        min_silence_duration=float(rng.uniform(0, 0.5)),
    )


@pytest.mark.parametrize("seed", range(40))
def test_the_cut_in_blocks_equals_gigaams_on_any_probabilities(monkeypatch, seed):
    """Any probabilities, rules, blocks and lag of the decoder: the same pieces."""
    rng = np.random.default_rng(seed)
    probs = random_probs(rng, int(rng.integers(1, 30_000)))
    samples = probs.size * 640 + int(rng.integers(0, 640))
    total = samples / RATE
    rules = random_rules(rng)
    monkeypatch.setattr(vad_utils, "load_audio", lambda _: torch.zeros(samples))
    _, expected = by_gigaam(Path("record"), rules, lambda _: probs)

    cutter, found, fed, heard = Cutter(STEP, rules), [], 0, 0.0
    while fed < probs.size:
        block = int(rng.integers(1, 3_000))
        cutter.feed(probs[fed : fed + block])
        fed = min(probs.size, fed + block)
        heard = min(total, max(heard, fed * STEP + float(rng.uniform(-1, 2))))
        found += cutter.settled(heard)

    assert found + cutter.finish(total) == expected


def test_speech_without_long_pauses_is_cut_while_it_goes_on():
    """A synthetic voice or an announcer: no pause is longer than merge_gap."""
    phrase = np.repeat(np.array([0.9, 0.1], np.float32), [100, 8])
    probs = np.resize(phrase, 30_000)
    cutter = Cutter(STEP, Segmentation())

    for upto in range(1_000, probs.size + 1, 1_000):
        cutter.feed(probs[upto - 1_000 : upto])
        given = cutter.settled(upto * STEP)
        # What is left is a piece at most, and the phrase not ended yet.
        behind = upto * STEP - (given[-1][1] if given else 0.0)
        assert behind < 30.0 + 2 * phrase.size * STEP


def test_silence_gives_no_pieces():
    cutter = Cutter(STEP, Segmentation())
    cutter.feed(np.zeros(1_000, np.float32))

    assert cutter.settled(40.0) == []
    assert cutter.finish(40.0) == []
