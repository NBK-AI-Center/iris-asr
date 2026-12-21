"""A record's way to the model: ffmpeg, the VAD, the queue.

Every file is first read up to 30 s. If it ends there, it is one piece, as transcribe()
takes it, and goes to the queue at once: a voice message does not wait behind meetings.

A longer one goes the way of transcribe_longform(), and its decoded audio is large: 230
MB an hour. So only a few such records are decoded at once, and none while the model
has enough to do; the others wait as the files they came as (ADR 0013).

The service and asr-transcribe take the same way.
"""

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np

from asr.inference.audio import SAMPLE_RATE, AudioTooLong, Decoder
from asr.inference.batching import MicroBatcher
from asr.inference.engine import PIECE_SECONDS, Chunk, OpenedModel, stream_of_its_own
from asr.inference.segmentation import cut
from asr.inference.transcript import Record, Said, Transcript, assemble, whole
from asr.settings import Segmentation, Settings


@dataclass(frozen=True, slots=True)
class Queued:
    """A record whose pieces are in the queue, and what they say, to come."""

    record: Record
    said: list[asyncio.Future[Said]]

    def transcript(self) -> Transcript:
        """The record's result, once every piece has said its text."""
        return assemble(self.record, [item.result() for item in self.said])

    def drop(self) -> None:
        """The rest is not needed: the client went away, or a piece failed."""
        for item in self.said:
            item.cancel()


@dataclass(frozen=True, slots=True)
class Intake:
    """Takes records in. running() makes one per process."""

    short: Decoder
    long: Decoder
    vad: Any
    segmentation: Segmentation
    batcher: MicroBatcher
    # ffmpeg runs in both, several files at once.
    short_files: Executor
    long_files: Executor
    # The VAD runs here, one record at a time, on a stream of the card of its own: it
    # does not wait for the encoder's batches, nor they for it.
    cutter: Executor
    # A long record keeps its turn until its pieces are in the queue.
    turns: asyncio.Semaphore

    async def take(
        self, source: bytes | Path, language: str, *, words: bool = False
    ) -> Queued:
        """Decodes a file, cuts it and puts its pieces in the queue. words: the
        model times the words."""
        loop = asyncio.get_running_loop()
        try:
            samples = await loop.run_in_executor(
                self.short_files, _decode, self.short, source
            )
        except AudioTooLong:
            return await self._take_long(source, language, words)
        record = whole(samples)
        chunks = _chunks(record, language, words)
        return Queued(record, self.batcher.submit(chunks))

    async def _take_long(
        self, source: bytes | Path, language: str, words: bool
    ) -> Queued:
        loop = asyncio.get_running_loop()
        async with self.turns:
            await self.batcher.room()
            samples = await loop.run_in_executor(
                self.long_files, _decode, self.long, source
            )
            pieces = await loop.run_in_executor(
                self.cutter, cut, samples, self.vad, self.segmentation
            )
            record = Record(samples.size / SAMPLE_RATE, pieces)
            size = self.segmentation.fr_batch_size
            batches = batched(_chunks(record, language, words), size, strict=False)
            return Queued(record, self.batcher.submit_long(batches))


@asynccontextmanager
async def running(model: OpenedModel, settings: Settings) -> AsyncIterator[Intake]:
    """The queue, its loop and the threads of audio, for as long as the block runs."""
    limit, timeout = settings.audio.max_seconds, settings.audio.decode_timeout
    workers = settings.audio.decode_workers
    batcher = MicroBatcher(model.engine, settings.batching)
    own = partial(stream_of_its_own, next(model.vad.parameters()).device)
    with (
        ThreadPoolExecutor(workers, thread_name_prefix="asr-short") as short_files,
        ThreadPoolExecutor(workers, thread_name_prefix="asr-long") as long_files,
        ThreadPoolExecutor(1, thread_name_prefix="asr-vad", initializer=own) as cutter,
    ):
        serving = asyncio.create_task(batcher.serve(), name="asr-batcher")
        try:
            yield Intake(
                short=Decoder(min(PIECE_SECONDS, limit), timeout),
                long=Decoder(limit, timeout),
                vad=model.vad,
                segmentation=settings.segmentation,
                batcher=batcher,
                short_files=short_files,
                long_files=long_files,
                cutter=cutter,
                turns=asyncio.Semaphore(workers),
            )
        finally:
            serving.cancel()
            await asyncio.wait({serving})


def _decode(decoder: Decoder, source: bytes | Path) -> np.ndarray:
    if isinstance(source, Path):
        return decoder.from_path(source)
    return decoder.from_bytes(source)


def _chunks(record: Record, language: str, words: bool) -> list[Chunk]:
    return [Chunk(piece.samples, language, words) for piece in record.pieces]
