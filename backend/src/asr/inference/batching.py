"""The queue between requests and the card: large batches, and gigaam's own texts.

A shared batch takes the short record that waits longest and others of about its length:
a batch costs items x longest item. Long records go as gigaam's own batches, by turns
with the shared ones and with each other. A new record's first batch goes before the
others' next ones: its reader has no text yet. Only so many in a row, or records that
keep coming would hold the others for ever (ADR 0027).

A piece whose text rounding could have changed is computed once more, alone (ADR 0012).
So are the pieces of a batch that failed: one bad piece does not fail the others. While
one of them waits, no new shared batch starts. In a batch of gigaam's own a close choice
waits for gigaam's own search, and the next batches go on (ADR 0026). Nobody is refused:
room() holds the next record back while enough audio waits (ADR 0013).

A CPU takes gigaam's batch by parts, to give the first texts sooner, and computes it
whole if rounding could have changed any of them (ADR 0024).
"""

import asyncio
import math
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import batched

import numpy as np
import structlog
from prometheus_client import Counter, Gauge, Histogram

from asr.inference.audio import SAMPLE_RATE
from asr.inference.engine import SINGLES, Chunk, Engine, Own
from asr.inference.transcript import Said
from asr.settings import Batching

# Batches on their way at once: one heard, one searched. A third would only wait, and
# hold the card's memory.
IN_FLIGHT = 2
# New long records that may go before one that waits for its next batch.
NEW_IN_A_ROW = 8
# The model hears it without fail, unless the card is lost.
SILENCE = Chunk(np.zeros(SAMPLE_RATE, np.float32), "auto")

AUDIO_SECONDS = Counter("asr_audio_seconds", "Seconds of audio transcribed.")
QUEUE_SECONDS = Gauge(
    "asr_queue_seconds", "Seconds of audio whose text is not written yet."
)
BATCH_DURATION = Histogram(
    "asr_batch_duration_seconds",
    "Time of one call of the model: shared, exact, alone or gigaam's own search.",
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
class _Batch:
    """One of gigaam's own batches of a long record."""

    pieces: list[_Piece]
    # A part of it was in doubt, so all of it is computed at once: the parts that still
    # wait are not needed.
    whole: bool = False


@dataclass(slots=True, eq=False)
class LongRecord:
    """A long record's place in the queue: its batches still to compute, each whole or
    by parts, in order. More come while it is cut."""

    parts: deque[tuple[_Batch, list[_Piece]]] = field(default_factory=deque)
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
        # Long records that wait for a batch, in turn, and how many new ones have gone
        # before those since the last of their batches.
        self._long: deque[LongRecord] = deque()
        self._passed = 0
        self._alone: asyncio.Queue[_Piece] = asyncio.Queue()
        # Batches with a choice too close for our search. Few: each holds the output of
        # the encoder.
        self._close = asyncio.Queue[tuple[list[_Piece], Own]](IN_FLIGHT)
        self._loss = asyncio.Queue[Exception]()
        # Zero from the start: Prometheus sees a rise only in a series it saw before.
        for kind in ("shared", "exact", "alone", "gigaam"):
            BATCH_FAILURES.labels(kind)

    @property
    def filled(self) -> float:
        """The audio whose text is not written yet, as a share of what may wait."""
        return self._samples / SAMPLE_RATE / self.batching.max_queue_seconds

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
        """The next of gigaam's own batches of a long record: it is computed after the
        record's batches before it."""
        pieces = [self._promise(chunk) for chunk in batch]
        if pieces:
            # A record waits in turn only while it has something to compute.
            if not record.parts:
                self._long.append(record)
            size = self.batching.long_items or len(pieces)
            own = _Batch(pieces)
            parts = batched(pieces, size, strict=False)
            record.parts += [(own, list(part)) for part in parts]
            self._work.set()
        return [piece.said for piece in pieces]

    def lose(self, error: Exception) -> None:
        """The card hangs or is gone. The VAD tells it: no batch may be on its way."""
        self.lost = True
        self._loss.put_nowait(error)

    async def serve(self) -> None:
        """The loop of the process: runs until cancelled, or until the card is lost."""
        try:
            async with asyncio.TaskGroup() as lanes:
                lanes.create_task(self._run_batches(), name="asr-batches")
                lanes.create_task(self._run_singles(), name="asr-singles")
                lanes.create_task(self._run_close(), name="asr-close")
                lanes.create_task(self._run_loss(), name="asr-loss")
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
                while self._may_share or self._long:
                    for take in (self._short_call, self._long_call):
                        # A batch is chosen once it can go: what comes meanwhile joins.
                        await turns.acquire()
                        call = take()
                        if call is None:
                            turns.release()
                        else:
                            task = calls.create_task(call)
                            task.add_done_callback(lambda _: turns.release())

    @property
    def _may_share(self) -> bool:
        """Short pieces wait, and no doubtful one. A shared batch brings more of those,
        faster than they are checked beside it: the last would wait for seconds."""
        return bool(self._short) and self._alone.empty()

    def _short_call(self) -> Coroutine[None, None, None] | None:
        pieces = self._next_short() if self._may_share else []
        if len(pieces) > 1:
            return self._share(pieces)
        # Nobody to share with: as transcribe() computes it.
        return self._compute(pieces) if pieces else None

    def _long_call(self) -> Coroutine[None, None, None] | None:
        if not self._long:
            return None
        batch, pieces = self._next_long()
        if len(pieces) == len(batch.pieces):
            return self._compute(pieces)
        return self._part(batch, pieces)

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

    def _next_long(self) -> tuple[_Batch, list[_Piece]]:
        """The first batch of a new long record, or a batch of the one whose turn it
        is."""
        new = [record for record in self._long if record.new]
        others = [record for record in self._long if not record.new]
        if new and (not others or self._passed < NEW_IN_A_ROW):
            record = new[0]
            self._passed += bool(others)
        else:
            record = others[0]
            self._passed = 0
        self._long.remove(record)
        record.new = False
        part = record.parts.popleft()
        if record.parts:
            self._long.append(record)
        return part

    async def _share(self, pieces: list[_Piece]) -> None:
        self._repeat(await self._drafts(pieces))

    async def _part(self, batch: _Batch, pieces: list[_Piece]) -> None:
        """A few pieces of gigaam's batch. If one of the texts is in doubt, only the
        whole batch says what gigaam writes."""
        needed = [piece for piece in pieces if not piece.said.done()]
        if batch.whole or not needed:
            return
        doubtful = await self._drafts(needed)
        # Another part of the batch may have asked for it meanwhile.
        if doubtful and not batch.whole:
            batch.whole = True
            await self._compute(batch.pieces)

    async def _drafts(self, pieces: list[_Piece]) -> list[_Piece]:
        """Computes pieces together and writes the texts that are sure. Returns the
        pieces that still need one."""
        drafts = await self._call("shared", self.engine.shared(_heard(pieces)), pieces)
        if drafts is None:
            return pieces
        doubtful = []
        for piece, draft in zip(pieces, drafts, strict=True):
            if draft.sure:
                _write(piece, draft.said)
            else:
                piece.draft = draft.said.text
                doubtful.append(piece)
        return doubtful

    async def _compute(self, pieces: list[_Piece]) -> None:
        """A batch of gigaam's own. It runs whole while anyone needs a text of it:
        without some of its pieces it would be another batch."""
        if all(piece.said.done() for piece in pieces):
            return
        call = partial(self.engine.exact, _heard(pieces))
        said = await self._whole("exact", call, pieces)
        if isinstance(said, Own):
            await self._close.put((pieces, said))
        else:
            self._written(pieces, said)

    async def _run_close(self) -> None:
        """Beside the next batches, not instead of them."""
        while True:
            await self._next_close()

    async def _next_close(self) -> None:
        """gigaam's own search of a batch where a choice was too close for ours."""
        pieces, own = await self._close.get()
        call = partial(self.engine.settle, own)
        self._written(pieces, await self._whole("gigaam", call, pieces))

    async def _run_loss(self) -> None:
        raise await self._loss.get()

    def _written(self, pieces: list[_Piece], said: list[Said] | None) -> None:
        """What a batch of gigaam's own says; its pieces go alone if it failed twice."""
        if said is None:
            self._repeat(pieces)
            return
        for piece, item in zip(pieces, said, strict=True):
            _write(piece, item)

    def _repeat(self, pieces: list[_Piece]) -> None:
        for piece in pieces:
            self._alone.put_nowait(piece)

    async def _run_singles(self) -> None:
        # A call of its own each time: here no sound waits for the next piece.
        while True:
            await self._next_singles()

    async def _next_singles(self) -> None:
        """Pieces computed alone: doubtful ones, and those of a batch that failed."""
        pieces = [await self._alone.get()]
        while len(pieces) < SINGLES and not self._alone.empty():
            pieces.append(self._alone.get_nowait())
        # The shared batches may have waited for this.
        self._work.set()
        needed = [piece for piece in pieces if not piece.said.done()]
        if not needed:
            return
        said = await self._call("alone", self.engine.alone(_heard(needed)), needed)
        if said is None:
            await self._one_by_one(needed)
            return
        for piece, item in zip(needed, said, strict=True):
            _write(piece, item)

    async def _one_by_one(self, pieces: list[_Piece]) -> None:
        """One of the pieces fails, or the card is lost: silence tells which."""
        for piece in pieces:
            alone = self.engine.alone([piece.chunk])
            said = await self._call("alone", alone, [piece])
            if said is not None:
                _write(piece, said[0])
                continue
            async with asyncio.timeout(self.batching.batch_timeout):
                await self.engine.alone([SILENCE])
            _fail(piece, PieceFailed())

    async def _whole[T](
        self, kind: str, call: Callable[[], Awaitable[T]], pieces: list[_Piece]
    ) -> T | None:
        """A batch of gigaam's own, once more if it failed: apart its pieces may round
        to other texts (ADR 0012)."""
        answer = await self._call(kind, call(), pieces)
        return await self._call(kind, call(), pieces) if answer is None else answer

    async def _call[T](
        self, kind: str, call: Awaitable[T], pieces: list[_Piece]
    ) -> T | None:
        """The model's answer, or None if it failed. A call that hangs ends serve()."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            async with asyncio.timeout(self.batching.batch_timeout):
                answer = await call
        except TimeoutError as error:
            raise ModelLost from error
        except Exception as error:
            # Not the end: its pieces are computed again.
            BATCH_FAILURES.labels(kind).inc()
            log.error("batch failed", kind=kind, pieces=len(pieces), exc_info=error)
            return None
        BATCH_DURATION.labels(kind).observe(loop.time() - started)
        BATCH_ITEMS.labels(kind).observe(len(pieces))
        return answer


def _heard(pieces: list[_Piece]) -> list[Chunk]:
    return [piece.chunk for piece in pieces]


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
