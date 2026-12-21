"""A record's text and words from its pieces, joined the way gigaam joins them.

Up to 30 s a record is one piece, as transcribe() takes it. A longer one is cut by
the VAD, as transcribe_longform() cuts it; its text is the texts of its pieces joined
by a space, as LongformTranscriptionResult.text joins them. A word's time counts from
the start of the record, to the millisecond, as transcribe_longform() counts it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from asr.inference.audio import SAMPLE_RATE
from asr.inference.segmentation import Piece

# Below one STFT window (400 samples in v1-v3, 320 in Multilingual-v2) the model has
# not a single frame: transcribe() fails on such a record, a batch would get a
# negative length. Such a record has no speech to recognise and gets an empty text.
MIN_SAMPLES = 400


@dataclass(frozen=True, slots=True)
class Record:
    """A decoded record and the pieces the model hears."""

    duration: float
    pieces: list[Piece]


@dataclass(frozen=True, slots=True)
class Word:
    """A word and when it is said, in seconds."""

    text: str
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class Said:
    """What the model wrote for one piece: its text, and its words timed from the
    piece's start."""

    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Segment:
    """The text of one piece and where it lies in the record, in seconds; its words
    are timed from the record's start."""

    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class Transcript:
    """A record's result."""

    duration: float
    segments: list[Segment]

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    @property
    def words(self) -> list[Word]:
        return [word for segment in self.segments for word in segment.words]


def whole(samples: np.ndarray) -> Record:
    """A record of one piece."""
    duration = samples.size / SAMPLE_RATE
    heard = samples.size >= MIN_SAMPLES
    return Record(duration, [Piece(samples, 0.0, duration)] if heard else [])


def assemble(record: Record, said: Sequence[Said]) -> Transcript:
    """The record's transcript from what was said in its pieces, in their order."""
    segments = [
        Segment(piece.start, piece.end, item.text, _shifted(item.words, piece.start))
        for piece, item in zip(record.pieces, said, strict=True)
    ]
    return Transcript(record.duration, segments)


def _shifted(words: Sequence[Word], start: float) -> tuple[Word, ...]:
    """A piece's words, timed from the record's start."""
    return tuple(
        Word(word.text, round(word.start + start, 3), round(word.end + start, 3))
        for word in words
    )
