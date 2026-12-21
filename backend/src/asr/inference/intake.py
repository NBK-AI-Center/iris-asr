"""A record's way to the model: ffmpeg, the VAD, the queue.

Every file is first read up to 30 s. If it ends there, it is one piece, as transcribe()
takes it, and goes to the queue at once: a voice message does not wait behind meetings.

A longer one goes the way of transcribe_longform(), and its decoded audio is large: 230
MB an hour. So only a few such records are decoded at once, and none while the model
has enough to do; the others wait as the files they came as (ADR 0013). Such a record is
cut while ffmpeg decodes it, and each of gigaam's batches of its pieces goes to the
queue once it is full: the first texts come while the rest is decoded (ADR 0019).

The service and asr-transcribe take the same way.
"""

import asyncio
from collections.abc import AsyncIterator, Coroutine, Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from asr.inference.audio import SAMPLE_RATE, AudioTooLong, Decoder, Progress
from asr.inference.batching import LongRecord, MicroBatcher
from asr.inference.engine import PIECE_SECONDS, Chunk, OpenedModel, stream_of_its_own
from asr.inference.segmentation import Cut, Piece
from asr.inference.transcript import Record, Said, Transcript, assemble, whole
from asr.settings import Segmentation, Settings


class Queued:
    """A record on its way: its pieces in the queue so far, what they say, to come, and
    the record once it is cut to the end.

    A short record has all its pieces at once. A long one gets them while it is
    decoded: said grows until record is done. If its decoding or its cut fails, record
    and every piece that still waits get the error.
    """

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self.said: list[asyncio.Future[Said]] = []
        self.record: asyncio.Future[Record] = loop.create_future()
        self._news: asyncio.Future[None] = loop.create_future()
        self._work: asyncio.Task[Record] | None = None

    @classmethod
    def of(cls, record: Record, said: list[asyncio.Future[Said]]) -> Queued:
        """A record whose pieces are all in the queue."""
        queued = cls()
        queued.said += said
        queued.record.set_result(record)
        queued._tell()
        return queued

    def follow(self, work: Coroutine[Any, Any, Record]) -> None:
        """The pieces come from this work, which gives the record at its end."""
        self._work = asyncio.create_task(work, name="asr-long-record")
        self._work.add_done_callback(self._ended)

    def add(self, said: list[asyncio.Future[Said]]) -> None:
        """More pieces in the queue."""
        self.said += said
        self._tell()

    def more(self) -> asyncio.Future[None]:
        """Done once more pieces are in the queue, or the record is cut to the end."""
        return self._news

    def transcript(self) -> Transcript:
        """The record's result, once it is cut and every piece has said its text."""
        return assemble(self.record.result(), [item.result() for item in self.said])

    async def finished(self) -> Transcript:
        """The record's result, once it comes; or the error of the record or a piece."""
        record = await self.record
        return assemble(record, await asyncio.gather(*self.said))

    def drop(self) -> None:
        """The rest is not needed: the client went away, or a piece failed."""
        if self._work is not None:
            self._work.cancel()
        for item in self.said:
            item.cancel()

    def _ended(self, work: asyncio.Task[Record]) -> None:
        if work.cancelled():
            self.record.cancel()
        elif (error := work.exception()) is not None:
            waiting: list[asyncio.Future[Any]] = [*self.said, self.record]
            for item in waiting:
                if not item.done():
                    item.set_exception(error)
                    # Seen: asyncio does not log an error nobody waits for any more.
                    item.exception()
        else:
            self.record.set_result(work.result())
        self._tell()

    def _tell(self) -> None:
        """Whoever waits for more hears of it; until the end, a new wait begins."""
        self._news.set_result(None)
        if not self.record.done():
            self._news = asyncio.get_running_loop().create_future()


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
        """Decodes a file, cuts it and puts its pieces in the queue; a long record's
        come while it is decoded. words: the model times the words."""
        loop = asyncio.get_running_loop()
        try:
            samples = await loop.run_in_executor(
                self.short_files, _decode, self.short, source
            )
        except AudioTooLong:
            queued = Queued()
            queued.follow(self._take_long(queued, source, language, words))
            return queued
        record = whole(samples)
        return Queued.of(
            record, self.batcher.submit(_chunks(record.pieces, language, words))
        )

    async def _take_long(
        self, queued: Queued, source: bytes | Path, language: str, words: bool
    ) -> Record:
        """Decodes a long record and cuts it meanwhile. Each of gigaam's batches of its
        pieces goes to the queue once it is full, as transcribe_longform() makes them:
        fr_batch_size pieces in a row, the last batch the rest."""
        loop = asyncio.get_running_loop()
        place = LongRecord()
        pieces: list[Piece] = []
        size = self.segmentation.fr_batch_size
        sent = 0

        def queue(found: list[Piece], *, last: bool = False) -> None:
            nonlocal sent
            pieces.extend(found)
            while len(pieces) - sent >= size or (last and sent < len(pieces)):
                batch = pieces[sent : sent + size]
                sent += len(batch)
                chunks = _chunks(batch, language, words)
                queued.add(self.batcher.submit_long(place, chunks))

        async with self.turns:
            await self.batcher.room()
            cut = Cut(self.vad, self.segmentation)
            news: asyncio.Queue[np.ndarray | None] = asyncio.Queue()

            def heard(samples: np.ndarray) -> None:
                # In ffmpeg's thread: the loop hears only of samples the cut can take.
                if cut.wants(samples.size):
                    loop.call_soon_threadsafe(news.put_nowait, samples)

            async def listen(samples: np.ndarray) -> None:
                # The VAD block by block; each block's settled pieces to the queue.
                while cut.wants(samples.size):
                    queue(await loop.run_in_executor(self.cutter, cut.heard, samples))

            progress = Progress(heard)
            decoding = loop.run_in_executor(
                self.long_files, _decode, self.long, source, progress
            )
            decoding.add_done_callback(partial(_decoded, news))
            try:
                while (samples := await news.get()) is not None:
                    await listen(samples)
                samples = await decoding
                await listen(samples)
                rest = await loop.run_in_executor(self.cutter, cut.end, samples)
                queue(rest, last=True)
            finally:
                # The client went away or a step failed: ffmpeg stops within a TICK.
                progress.stop.set()
                decoding.cancel()
        return Record(samples.size / SAMPLE_RATE, pieces)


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


def _decode(
    decoder: Decoder, source: bytes | Path, progress: Progress | None = None
) -> np.ndarray:
    if isinstance(source, Path):
        return decoder.from_path(source, progress)
    return decoder.from_bytes(source, progress)


def _decoded(
    news: asyncio.Queue[np.ndarray | None], decoding: asyncio.Future[np.ndarray]
) -> None:
    # A decode stopped after the client left fails for nobody: seen here, not logged.
    if not decoding.cancelled():
        decoding.exception()
    news.put_nowait(None)


def _chunks(pieces: Iterable[Piece], language: str, words: bool) -> list[Chunk]:
    return [Chunk(piece.samples, language, words) for piece in pieces]
