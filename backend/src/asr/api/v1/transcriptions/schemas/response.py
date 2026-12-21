"""What a transcription answers: OpenAI's objects and stream events (ADR 0009).

Names are OpenAI's, in snake_case: the openai SDK and LiteLLM read them as they are.
An error is Problem Details with OpenAI's `error` inside (api/problems.py).
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from asr.api.problems import OpenAIError, Problem


class Usage(BaseModel):
    """Seconds of audio heard: what LiteLLM counts."""

    type: Literal["duration"] = "duration"
    seconds: float


class Transcription(BaseModel):
    """response_format json."""

    text: str
    usage: Usage


class Segment(BaseModel):
    """A piece the model heard: up to 30 s, cut by the voice detector."""

    id: int
    start: float
    end: float
    text: str


class Word(BaseModel):
    """A word and when it is said, to a frame of the model: 40 ms."""

    word: str
    start: float
    end: float


class VerboseTranscription(BaseModel):
    """response_format verbose_json. `language` is the tag the model got."""

    task: Literal["transcribe"] = "transcribe"
    language: str
    duration: float
    text: str
    segments: list[Segment]
    words: list[Word] = Field(
        default_factory=list,
        description="Only with timestamp_granularities[]=word.",
    )
    usage: Usage


class TextDelta(BaseModel):
    """New text: a segment, after a space if it is not the first."""

    type: Literal["transcript.text.delta"] = "transcript.text.delta"
    delta: str


class TextDone(BaseModel):
    """The whole text: the deltas joined."""

    type: Literal["transcript.text.done"] = "transcript.text.done"
    text: str
    usage: Usage


class Failure(BaseModel):
    """The last event of a failed stream: the openai SDK raises with `error`."""

    type: Literal["error"] = "error"
    error: OpenAIError
    problem: Problem


type StreamEvent = Annotated[
    TextDelta | TextDone | Failure, Field(discriminator="type")
]
