"""A record's text from its pieces, joined the way gigaam joins them.

Up to 30 s a record is one piece, as transcribe() takes it. A longer one is cut by
the VAD, as transcribe_longform() cuts it; its text is the texts of its pieces joined
by a space, as LongformTranscriptionResult.text joins them.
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
class Segment:
    """The text of one piece and where it lies in the record, in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    """A record's result."""

    duration: float
    segments: list[Segment]

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)


def whole(samples: np.ndarray) -> Record:
    """A record of one piece."""
    duration = samples.size / SAMPLE_RATE
    heard = samples.size >= MIN_SAMPLES
    return Record(duration, [Piece(samples, 0.0, duration)] if heard else [])


def assemble(record: Record, texts: Sequence[str]) -> Transcript:
    """The record's transcript from the texts of its pieces, in their order."""
    return Transcript(
        record.duration,
        [
            Segment(piece.start, piece.end, text)
            for piece, text in zip(record.pieces, texts, strict=True)
        ],
    )
