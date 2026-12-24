"""A record's way to the model: ffmpeg, the VAD, the queue.

A file that ends within 30 s is one piece, as transcribe() takes it. A longer one goes
the way of transcribe_longform(), but it is cut while ffmpeg decodes it: the first texts
come before the rest is decoded (ADR 0019).

Decoded audio is large, 230 MB an hour, so only a few long records are decoded at once,
and none while the model has enough to do (ADR 0013). A record that has to wait is kept
as the file it came as and read anew; the others are decoded once (ADR 0020). A call
does not wait for hours of sound to be read (ADR 0027).
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path
from traceback import clear_frames
from typing import Any

import numpy as np

from asr.inference.audio import (
    SAMPLE_RATE,
    AudioUnreadable,
    Decoder,
    Progress,
    is_quick,
)
from asr.inference.batching import SILENCE, LongRecord, MicroBatcher, ModelLost
from asr.inference.engine import PIECE_SECONDS, Chunk, OpenedModel, stream_of_its_own
from asr.inference.segmentation import Cut, Piece
from asr.inference.transcript import Record, Said, Transcript, assemble, whole
from asr.settings import Segmentation, Settings

# A record of more samples than this is a long one.
SHORT = PIECE_SECONDS * SAMPLE_RATE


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
        """The pieces come from this work, which gives the record at its end. It
        starts here and now: a turn that is free is its own when follow returns."""
        self._work = asyncio.create_task(work, name="asr-long-record", eager_start=True)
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
        # The work holds its frames, they hold the sound and this object.
        self._work = None
        if work.cancelled():
            self.record.cancel()
        elif (error := work.exception()) is not None:
            # The frames it came through hold the sound, and this object, which holds
            # the error: that ring too would wait for the garbage collector.
            clear_frames(error.__traceback__)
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


class _Reading:
    """A file while ffmpeg reads it in a thread, followed from the event loop."""

    def __init__(
        self,
        files: Executor,
        decoder: Decoder,
        source: bytes | Path,
        marks: Iterable[int],
    ) -> None:
        loop = asyncio.get_running_loop()
        # The samples up to each mark, then None: ffmpeg is done, well or not.
        news: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.news = news

        def heard(samples: np.ndarray) -> None:
            # Runs in ffmpeg's thread. Not self.news: a reading that holds itself keeps
            # its sound, 230 MB an hour, until the garbage collector comes.
            loop.call_soon_threadsafe(news.put_nowait, samples)

        self._progress = Progress(heard, marks)
        # The whole record, or what the file fails with.
        self.samples: asyncio.Future[np.ndarray] = loop.run_in_executor(
            files, _decode, decoder, source, self._progress
        )
        self.samples.add_done_callback(self._ended)

    def stop(self) -> None:
        """Nobody needs the rest: ffmpeg stops, if it still runs."""
        self._progress.stop.set()
        self.samples.cancel()

    def _ended(self, samples: asyncio.Future[np.ndarray]) -> None:
        # Seen: asyncio does not log the error of a reading nobody waits for any more.
        if not samples.cancelled():
            samples.exception()
        self.news.put_nowait(None)


@dataclass(frozen=True, slots=True)
class Intake:
    """Takes records in. running() makes one per process."""

    decoder: Decoder
    vad: Any
    segmentation: Segmentation
    batcher: MicroBatcher
    # ffmpeg runs here, several files at once: as many threads as looks and turns.
    files: Executor
    # The VAD runs here, one record at a time, on a stream of the card of its own: it
    # does not wait for the encoder's batches, nor they for it.
    cutter: Executor
    # Files whose first 30 s are read at once: no long record holds a place here, nor a
    # file that takes longer than look_timeout seconds.
    looks: asyncio.Semaphore
    look_timeout: float
    # A long record keeps its turn until its pieces are in the queue. A file that is not
    # quick to read takes a slow turn too. There are fewer of them: the last turns are
    # for the files that give them back in a second or so.
    turns: asyncio.Semaphore
    slow_turns: asyncio.Semaphore
    # A file of at most so many bytes is quick to read.
    quick_bytes: int

    async def take(
        self, source: bytes | Path, language: str, *, words: bool = False
    ) -> Queued:
        """Decodes a file, cuts it and puts its pieces in the queue; a long record's
        come while it is decoded. words: the model times the words."""
        if self.batcher.lost:
            raise ModelLost
        # A file on disk comes from the tools of cli/: no call waits for it.
        quick = isinstance(source, bytes) and is_quick(source, self.quick_bytes)
        cut = Cut(self.vad, self.segmentation)
        async with self.looks:
            # The first mark says that the record is long, the others are the VAD's.
            reading = self._read(source, chain([SHORT + 1], cut.marks()))
            long = None
            try:
                async with asyncio.timeout(self.look_timeout):
                    long = await reading.news.get() is not None
            except TimeoutError:
                reading.stop()
            except asyncio.CancelledError:
                reading.stop()
                raise
            if long is None:
                # Not raised above: with the timeout's error in it, it would keep the
                # whole file in memory until the garbage collector comes.
                raise AudioUnreadable
        if not long:
            # A copy: the decoder's array has room for the longest record.
            record = whole((await reading.samples).copy())
            return Queued.of(
                record, self.batcher.submit(_chunks(record.pieces, language, words))
            )
        goes_on = (
            self.batcher.has_room
            and not self.turns.locked()
            and (quick or not self.slow_turns.locked())
        )
        if not goes_on:
            reading.stop()
        queued = Queued()
        begun = reading if goes_on else None
        queued.follow(
            self._take_long(queued, quick, begun, cut, source, language, words)
        )
        return queued

    def _read(self, source: bytes | Path, marks: Iterable[int]) -> _Reading:
        return _Reading(self.files, self.decoder, source, marks)

    async def _take_long(
        self,
        queued: Queued,
        quick: bool,
        reading: _Reading | None,
        cut: Cut,
        source: bytes | Path,
        language: str,
        words: bool,
    ) -> Record:
        """Cuts a long record while it is read; quick: it may take the last turns;
        reading: if that goes on already. Each of gigaam's batches of its pieces goes to
        the queue once it is full, as transcribe_longform() makes them: fr_batch_size
        pieces in a row, the last batch the rest."""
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

        async with nullcontext() if quick else self.slow_turns, self.turns:
            if reading is None:
                # The card may be lost since: the others that wait need not find out
                # one by one.
                if self.batcher.lost:
                    raise ModelLost
                await self.batcher.room()
                reading = self._read(source, cut.marks())
            try:
                while (samples := await reading.news.get()) is not None:
                    queue(await self._listen(cut.heard, samples))
                    # A full queue takes no more of it: a call would wait for the room.
                    await self.batcher.room()
                samples = await reading.samples
                queue(await self._listen(cut.end, samples), last=True)
            finally:
                # The client went away or a step failed: the rest is not needed.
                reading.stop()
        return Record(samples.size / SAMPLE_RATE, pieces)

    async def _listen(
        self, step: Callable[[np.ndarray], list[Piece]], samples: np.ndarray
    ) -> list[Piece]:
        """A step of the VAD. While only long records come, no batch would find out that
        the card hangs or is gone: this does (ADR 0027)."""
        try:
            return await self._on_card(step, samples)
        except TimeoutError as error:
            self.batcher.lose(error)
            raise ModelLost from error
        except Exception as error:
            # This record's fault, or the card's: silence tells which.
            silence = Cut(self.vad, self.segmentation).end, SILENCE.samples
            try:
                await self._on_card(*silence)
            except Exception:  # noqa: BLE001 - whatever it is, silence should pass
                self.batcher.lose(error)
                raise ModelLost from error
            raise

    async def _on_card(
        self, step: Callable[[np.ndarray], list[Piece]], samples: np.ndarray
    ) -> list[Piece]:
        loop, limit = asyncio.get_running_loop(), self.batcher.batching.batch_timeout
        call = self.cutter.submit(step, samples)
        # Not the request's: a client that leaves would take the deadline along, and a
        # card that hangs would stay unnoticed.
        late = loop.call_later(limit, self.batcher.lose, TimeoutError())
        call.add_done_callback(lambda _: loop.call_soon_threadsafe(late.cancel))
        async with asyncio.timeout(limit):
            return await asyncio.wrap_future(call)


@asynccontextmanager
async def running(model: OpenedModel, settings: Settings) -> AsyncIterator[Intake]:
    """The queue, its loop and the threads of audio, for as long as the block runs."""
    workers, quick = settings.audio.decode_workers, settings.audio.quick_workers
    batcher = MicroBatcher(model.engine, settings.batching)
    own = partial(stream_of_its_own, next(model.vad.parameters()).device)
    with (
        ThreadPoolExecutor(
            2 * workers + quick, thread_name_prefix="asr-files"
        ) as files,
        ThreadPoolExecutor(1, thread_name_prefix="asr-vad", initializer=own) as cutter,
    ):
        serving = asyncio.create_task(batcher.serve(), name="asr-batcher")
        try:
            yield Intake(
                decoder=Decoder(
                    settings.audio.max_seconds, settings.audio.decode_timeout
                ),
                vad=model.vad,
                segmentation=settings.segmentation,
                batcher=batcher,
                files=files,
                cutter=cutter,
                looks=asyncio.Semaphore(workers),
                look_timeout=settings.audio.look_timeout,
                turns=asyncio.Semaphore(workers + quick),
                slow_turns=asyncio.Semaphore(workers),
                quick_bytes=settings.audio.quick_bytes,
            )
        finally:
            serving.cancel()
            await asyncio.wait({serving})


def _decode(decoder: Decoder, source: bytes | Path, progress: Progress) -> np.ndarray:
    if isinstance(source, Path):
        return decoder.from_path(source, progress)
    return decoder.from_bytes(source, progress)


def _chunks(pieces: Iterable[Piece], language: str, words: bool) -> list[Chunk]:
    return [Chunk(piece.samples, language, words) for piece in pieces]
