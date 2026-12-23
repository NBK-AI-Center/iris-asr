"""The form of a transcription: OpenAI's /v1/audio/transcriptions, as this model
does it.

The service parses the form itself, after the access rule: a stranger's upload is
never read (http.py). A field the model cannot honour takes only its neutral value.
"""

from typing import Literal

from fastapi import UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from asr.api.schemas import LANGUAGE

# Formats a stream can carry: text arrives as deltas. LiteLLM asks for verbose_json when
# its client names no format (ADR 0021).
STREAMED = frozenset({"json", "text", "verbose_json"})

type Format = Literal["json", "text", "verbose_json", "srt", "vtt"]
type Granularity = Literal["segment", "word"]


class TranscriptionForm(BaseModel):
    """OpenAI's fields; `timestamp_granularities[]` keeps OpenAI's form name."""

    model_config = ConfigDict(extra="forbid")

    file: UploadFile = Field(
        description=(
            "The audio file: WAV, MP3, OGG, FLAC, MP4 (M4A) or WebM. Its type is read "
            "from its first bytes; its name and Content-Type are not trusted."
        )
    )
    model: str = Field(
        min_length=1,
        max_length=128,
        description="The name the client routes by. The service runs one model.",
    )
    language: str | None = Field(
        default=None,
        max_length=32,
        pattern=LANGUAGE,
        description=(
            "The language of the speech, such as ru or kk. Unset: the service's "
            "default. A named language is more exact than auto."
        ),
    )
    response_format: Format = "json"
    stream: bool = Field(
        default=False,
        description=(
            "Server-sent events: transcript.text.delta as segments are ready, then "
            "transcript.text.done. Only with json, text or verbose_json, and in all "
            "of them the events carry the text only."
        ),
    )
    temperature: float = Field(
        default=0.0, ge=0.0, le=0.0, description="Only 0: decoding is greedy."
    )
    prompt: str = Field(
        default="", max_length=0, description="Not supported: only empty."
    )
    chunking_strategy: Literal["auto"] | None = Field(
        default=None,
        description="Only auto: a record over 30 s is cut by the voice detector.",
    )
    timestamp_granularities: list[Granularity] = Field(
        default_factory=list,
        alias="timestamp_granularities[]",
        description=(
            "verbose_json always has segments. word adds `words`, each word with its "
            "start and end; only with verbose_json and without a stream."
        ),
    )

    @field_validator("stream")
    @classmethod
    def stream_of_text(cls, stream: bool, info: ValidationInfo) -> bool:
        if stream and info.data.get("response_format", "json") not in STREAMED:
            raise ValueError("stream needs response_format json, text or verbose_json")
        return stream

    @field_validator("timestamp_granularities")
    @classmethod
    def words_in_verbose_json(
        cls, granularities: list[Granularity], info: ValidationInfo
    ) -> list[Granularity]:
        verbose = info.data.get("response_format", "json") == "verbose_json"
        if "word" in granularities and (not verbose or info.data.get("stream")):
            raise ValueError("words need response_format verbose_json and no stream")
        return granularities
