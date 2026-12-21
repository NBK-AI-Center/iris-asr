"""One record from bytes to text: decode, cut, transcribe, join.

Long steps never hold the event loop: they run in the threads of intake.py and
engine.py, which share their batches between requests. While a step runs, a Waiting
comes at least every ping_seconds; the texts of pieces come in their order as soon as
they are ready.
"""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

from asr.api.codes import Unavailable
from asr.api.v1.transcriptions.codes import (
    AudioTooLong,
    AudioUnreadable,
    AudioUnsupported,
    LanguageUnknown,
)
from asr.inference import audio
from asr.inference.batching import ModelLost
from asr.inference.intake import Intake, Queued
from asr.inference.loader import ModelInfo
from asr.inference.transcript import Transcript

# gigaam reads "kz" as "kk" (language.LanguageEmbedding).
ALIASES = frozenset({"auto", "kz"})


@dataclass(frozen=True, slots=True)
class Waiting:
    """The work goes on; nothing new to say yet."""


@dataclass(frozen=True, slots=True)
class Piece:
    """The text of the record's piece number `index`, in order."""

    index: int
    text: str


@dataclass(frozen=True, slots=True)
class Finished:
    language: str
    transcript: Transcript


type Event = Waiting | Piece | Finished


@dataclass(frozen=True, slots=True)
class Transcriber:
    """The steps of a request. lifespan builds one per process."""

    intake: Intake
    model: ModelInfo
    default_language: str
    ping_seconds: float

    @property
    def lost(self) -> bool:
        """True once the card hangs or is gone: only a new process helps."""
        return self.intake.batcher.lost

    def language(self, requested: str | None) -> str:
        """The tag the model gets. A model without languages takes any tag."""
        tag = requested or self.default_language
        known = ALIASES.union(self.model.languages)
        if self.model.languages and not known.issuperset(tag.split("-")):
            raise LanguageUnknown
        return tag

    @staticmethod
    def check_type(data: bytes) -> None:
        """415 before any work: the first bytes say the type."""
        if audio.sniff(data[: audio.HEAD_BYTES]) is None:
            raise AudioUnsupported

    async def transcribe(
        self, data: bytes, language: str, *, words: bool = False
    ) -> AsyncGenerator[Event]:
        """Waiting while a step runs, pieces' texts in order, then Finished. words:
        the transcript has the words' times.

        A failure raises a DomainError.
        """
        taking = asyncio.create_task(self._take(data, language, words))
        try:
            while not await self._done(taking):
                yield Waiting()
            queued = taking.result()
            for index, said in enumerate(queued.said):
                while not await self._done(said):
                    yield Waiting()
                yield Piece(index, said.result().text)
            yield Finished(language, queued.transcript())
        except ModelLost as error:
            raise Unavailable from error
        finally:
            # The client went away or a piece failed: the rest is not needed.
            if taking.done() and not taking.cancelled() and not taking.exception():
                taking.result().drop()
            taking.cancel()

    async def _done(self, step: asyncio.Future[Any]) -> bool:
        """Waits for a step, but no longer than a client should hear nothing."""
        done, _ = await asyncio.wait({step}, timeout=self.ping_seconds)
        return bool(done)

    async def _take(self, data: bytes, language: str, words: bool) -> Queued:
        try:
            return await self.intake.take(data, language, words=words)
        except audio.AudioUnsupported as error:
            raise AudioUnsupported from error
        except audio.AudioUnreadable as error:
            raise AudioUnreadable from error
        except audio.AudioTooLong as error:
            limit = self.intake.long.max_seconds
            raise AudioTooLong(maxSeconds=f"{limit:g}") from error
