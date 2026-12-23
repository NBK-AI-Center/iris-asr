"""The queue between requests and the card: large batches, and gigaam's own texts.

A batch costs as much as items x longest item. So a shared batch takes the short record
that waits longest and others of about its length; what comes meanwhile waits for the
next batch, a fraction of a second later. Long records go as gigaam's own batches, each
as soon as it is cut (intake.py). These take turns with the shared ones, and long
records with each other: nobody waits behind hours of somebody's audio. A new record's
first batch goes before the others' next ones: its reader has no text yet, theirs do.
Two batches are on their way at once: the search finds the labels of one while the
encoder hears the other (engine.py).

A piece whose text rounding could have changed is computed once more, alone, beside the
batches (engine.py, ADR 0012). So are the pieces of a batch that failed: one bad piece
does not fail the others.

Nobody is refused: room() holds the next record back, before it is decoded, while the
service owes the texts of enough audio (ADR 0013).
"""

import asyncio
import math
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import structlog
from prometheus_client import Counter, Gauge, Histogram

from asr.inference.audio import SAMPLE_RATE
from asr.inference.engine import Chunk, Engine
from asr.inference.transcript import Said
from asr.settings import Batching

# Pieces computed alone in one call: the encoder runs for each, the search once for all.
SINGLES = 8
# Batches on their way at once: one heard, one searched. A third would only wait, and
# hold the card's memory.
IN_FLIGHT = 2
# The model hears it without fail, unless the card is lost.
SILENCE = Chunk(np.zeros(SAMPLE_RATE, np.float32), "auto")

AUDIO_SECONDS = Counter("asr_audio_seconds", "Seconds of audio transcribed.")
QUEUE_SECONDS = Gauge(
    "asr_queue_seconds", "Seconds of audio whose text is not written yet."
)
BATCH_DURATION = Histogram(
    "asr_batch_duration_seconds",
    "Time of one call of the model: shared, exact or alone.",
    ["kind"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
BATCH_ITEMS = Histogram(
    "asr_batch_items",
    "Pieces in one call of the model.",
    ["kind"],
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
)
BATCH_FAILURES = Counter(
    "asr_batch_failures", "Calls of the model that failed.", ["kind"]
)
CHECKED = Counter(
    "asr_checked_pieces",
    "Pieces computed once more: rounding could have changed their text.",
)
CORRECTED = Counter("asr_corrected_pieces", "Checked pieces whose text did change.")

log = structlog.stdlib.get_logger("batching")


class ModelLost(Exception):
    """The card hangs or is gone: only a new process helps."""


class PieceFailed(Exception):
    """The model failed on this piece, alone, and works on others."""


def next_batch(
    seconds: Sequence[float], max_batch_seconds: float, max_items: int
) -> list[int]:
    """Indices of the pieces of the next batch, longest first: piece 0, which waits
    longest, and as much audio as fits beside it.

    items x longest <= max_batch_seconds, and items <= max_items. A piece longer than
    max_batch_seconds gets a batch of its own.
    """
    order = sorted(range(len(seconds)), key=lambda i: seconds[i], reverse=True)
    oldest = order.index(0)
    best, most = [0], seconds[0]
    for first in range(max(0, oldest - max_items + 1), oldest + 1):
        # Sorted from long to short: the first piece of a batch is its longest.
        items = min(max_items, int(max_batch_seconds // seconds[order[first]]))
        batch = order[first : first + items]
        audio = sum(seconds[i] for i in batch)
        if 0 in batch and audio > most:
            best, most = batch, audio
    return best


@dataclass(slots=True, eq=False)
class _Piece:
    chunk: Chunk
    said: asyncio.Future[Said]
    # The text a shared batch wrote, if rounding could have changed it.
    draft: str | None = None


@dataclass(slots=True, eq=False)
class LongRecord:
    """A long record's place in the queue: its batches still to compute, in order.
    More come while it is cut."""

    batches: deque[list[_Piece]] = field(default_factory=deque)
    # None of them has gone to the model yet.
    new: bool = True


class MicroBatcher:
    """Pieces of many requests in, batches to the model, what each piece says back."""

    def __init__(self, engine: Engine, batching: Batching) -> None:
        self.engine = engine
        self.batching = batching
        # True once the card hangs or is gone (api/health.py tells Kubernetes).
        self.lost = False
        # Pieces whose text is not written yet, wherever they are, and their samples.
        self._owed: set[_Piece] = set()
        self._samples = 0
        self._room = asyncio.Event()
        self._room.set()
        self._work = asyncio.Event()
        self._short: list[_Piece] = []
        # Long records that wait for a batch, in turn.
        self._long: deque[LongRecord] = deque()
        self._alone: asyncio.Queue[_Piece] = asyncio.Queue()
        # Zero from the start: Prometheus sees a rise only in a series it saw before.
        for kind in ("shared", "exact", "alone"):
            BATCH_FAILURES.labels(kind)

    @property
    def has_room(self) -> bool:
        """Whether room() would return at once."""
        return self._room.is_set()

    async def room(self) -> None:
        """Returns once the service owes the texts of less audio than it may."""
        await self._room.wait()

    def submit(self, chunks: Iterable[Chunk]) -> list[asyncio.Future[Said]]:
        """Pieces that may share a batch with anyone's. Each future gets what its
        piece says; a cancelled one takes its piece out of the queue."""
        pieces = [self._promise(chunk) for chunk in chunks]
        self._short += pieces
        self._work.set()
        return [piece.said for piece in pieces]

    def submit_long(
        self, record: LongRecord, batch: Iterable[Chunk]
    ) -> list[asyncio.Future[Said]]:
        """The next of gigaam's own batches of a long record: it is computed as it is,
        after the record's batches before it."""
        pieces = [self._promise(chunk) for chunk in batch]
        if pieces:
            # A record waits in turn only while it has a batch to compute.
            if not record.batches:
                self._long.append(record)
            record.batches.append(pieces)
            self._work.set()
        return [piece.said for piece in pieces]

    async def serve(self) -> None:
        """The loop of the process: runs until cancelled, or until the card is lost."""
        try:
            async with asyncio.TaskGroup() as lanes:
                lanes.create_task(self._run_batches(), name="asr-batches")
                lanes.create_task(self._run_singles(), name="asr-singles")
        except* Exception as errors:
            # Whatever stopped a lane, no text comes any more.
            self.lost = True
            log.critical("the model is lost", exc_info=errors.exceptions[0])
        finally:
            for piece in list(self._owed):
                if self.lost:
                    _fail(piece, ModelLost())
                else:
                    piece.said.cancel()

    def _promise(self, chunk: Chunk) -> _Piece:
        if self.lost:
            raise ModelLost
        piece = _Piece(chunk, asyncio.get_running_loop().create_future())
        piece.said.add_done_callback(lambda _: self._settle(piece))
        self._owed.add(piece)
        self._count(chunk.samples.size)
        return piece

    def _settle(self, piece: _Piece) -> None:
        self._owed.discard(piece)
        self._count(-piece.chunk.samples.size)

    def _count(self, samples: int) -> None:
        self._samples += samples
        seconds = self._samples / SAMPLE_RATE
        QUEUE_SECONDS.set(seconds)
        if seconds < self.batching.max_queue_seconds:
            self._room.set()
        else:
            self._room.clear()

    async def _run_batches(self) -> None:
        """Shared batches and gigaam's own take turns, IN_FLIGHT at a time."""
        turns = asyncio.Semaphore(IN_FLIGHT)
        async with asyncio.TaskGroup() as calls:
            while True:
                await self._work.wait()
                self._work.clear()
                while self._short or self._long:
                    for take in (self._short_call, self._long_call):
                        # A batch is chosen once it can go: what comes meanwhile joins.
                        await turns.acquire()
                        call = take()
                        if call is None:
                            turns.release()
                        else:
                            task = calls.create_task(call)
                            task.add_done_callback(lambda _: turns.release())

    def _short_call(self) -> Coroutine[None, None, None] | None:
        pieces = self._next_short()
        if len(pieces) > 1:
            return self._share(pieces)
        # Nobody to share with: as transcribe() computes it.
        return self._compute(pieces) if pieces else None

    def _long_call(self) -> Coroutine[None, None, None] | None:
        return self._compute(self._next_long()) if self._long else None

    def _next_short(self) -> list[_Piece]:
        """The next shared batch. Pieces nobody needs any more leave the queue."""
        waiting = [piece for piece in self._short if not piece.said.done()]
        chosen: set[int] = set()
        if waiting:
            # Whole seconds, as the model pads a shared batch.
            seconds = [math.ceil(piece.chunk.seconds) for piece in waiting]
            limits = self.batching.max_batch_seconds, self.batching.max_batch_items
            chosen.update(next_batch(seconds, *limits))
        self._short = [p for i, p in enumerate(waiting) if i not in chosen]
        return [p for i, p in enumerate(waiting) if i in chosen]

    def _next_long(self) -> list[_Piece]:
        """The first batch of a new long record, or a batch of the one whose turn it
        is."""
        record = next((item for item in self._long if item.new), self._long[0])
        self._long.remove(record)
        record.new = False
        batch = record.batches.popleft()
        if record.batches:
            self._long.append(record)
        return batch

    async def _share(self, pieces: list[_Piece]) -> None:
        drafts = await self._call("shared", self.engine.shared, pieces)
        if drafts is None:
            self._repeat(pieces)
            return
        for piece, draft in zip(pieces, drafts, strict=True):
            if draft.sure:
                _write(piece, draft.said)
            else:
                piece.draft = draft.said.text
                self._repeat([piece])

    async def _compute(self, pieces: list[_Piece]) -> None:
        """A batch of gigaam's own. It runs whole while anyone needs a text of it:
        without some of its pieces it would be another batch."""
        if all(piece.said.done() for piece in pieces):
            return
        said = await self._call("exact", self.engine.exact, pieces)
        if said is None:
            self._repeat(pieces)
            return
        for piece, item in zip(pieces, said, strict=True):
            _write(piece, item)

    def _repeat(self, pieces: list[_Piece]) -> None:
        for piece in pieces:
            self._alone.put_nowait(piece)

    async def _run_singles(self) -> None:
        """Pieces computed alone: doubtful ones, and those of a batch that failed."""
        while True:
            pieces = [await self._alone.get()]
            while len(pieces) < SINGLES and not self._alone.empty():
                pieces.append(self._alone.get_nowait())
            needed = [piece for piece in pieces if not piece.said.done()]
            if not needed:
                continue
            said = await self._call("alone", self.engine.alone, needed)
            if said is None:
                await self._one_by_one(needed)
                continue
            for piece, item in zip(needed, said, strict=True):
                _write(piece, item)

    async def _one_by_one(self, pieces: list[_Piece]) -> None:
        """One of the pieces fails, or the card is lost: silence tells which."""
        for piece in pieces:
            said = await self._call("alone", self.engine.alone, [piece])
            if said is not None:
                _write(piece, said[0])
                continue
            async with asyncio.timeout(self.batching.batch_timeout):
                await self.engine.alone([SILENCE])
            _fail(piece, PieceFailed())

    async def _call[T](
        self,
        kind: str,
        call: Callable[[list[Chunk]], Awaitable[list[T]]],
        pieces: list[_Piece],
    ) -> list[T] | None:
        """The model's answer, or None if it failed. A call that hangs ends serve()."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            async with asyncio.timeout(self.batching.batch_timeout):
                answer = await call([piece.chunk for piece in pieces])
        except TimeoutError as error:
            raise ModelLost from error
        except Exception as error:
            # Not the end: its pieces are computed again alone.
            BATCH_FAILURES.labels(kind).inc()
            log.error("batch failed", kind=kind, pieces=len(pieces), exc_info=error)
            return None
        BATCH_DURATION.labels(kind).observe(loop.time() - started)
        BATCH_ITEMS.labels(kind).observe(len(pieces))
        return answer


def _write(piece: _Piece, said: Said) -> None:
    if piece.draft is not None:
        CHECKED.inc()
        CORRECTED.inc(said.text != piece.draft)
    if not piece.said.done():
        piece.said.set_result(said)
        AUDIO_SECONDS.inc(piece.chunk.seconds)


def _fail(piece: _Piece, error: Exception) -> None:
    if not piece.said.done():
        piece.said.set_exception(error)
        # Seen: asyncio does not log the error of a piece whose client has left.
        piece.said.exception()
