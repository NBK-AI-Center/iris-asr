"""The model on batches of pieces, with the texts and word times gigaam itself gives.

On a card fp16 rounds the last bit differently in batches of other shapes, and a close
choice between two labels may turn over. So there are two ways to compute (ADR 0012):

- exact() runs the batches gigaam would run: the same bits, so the same texts;
- shared() puts short records of many requests into one batch and says of each text
  whether rounding could have changed it. Such a piece is computed once more, alone.

The encoder and the search have a thread each: the search of one batch runs while the
encoder hears the next (ADR 0015). The encoder's thread never waits for the card: it
sends a batch while the card computes the one before (ADR 0020).
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from gigaam.model import LONGFORM_THRESHOLD
from gigaam.timestamps_utils import compute_frame_shift, frames_to_words
from prometheus_client import Counter
from torch import Tensor
from torch.nn.functional import pad

from asr.inference.audio import SAMPLE_RATE
from asr.inference.convolution import CpuEncoder
from asr.inference.decoding import Hypothesis, Walk, greedy, project
from asr.inference.encoder import Encoder, card_encoder
from asr.inference.kernels import open_card
from asr.inference.loader import SERVICE_HEAD, ModelInfo, load_asr, load_vad
from asr.inference.search import CardWalk, proved, weights
from asr.inference.transcript import Said, Word
from asr.settings import Settings

# The longest piece the model takes; a longer record is cut (intake.py).
PIECE_SECONDS = LONGFORM_THRESHOLD // SAMPLE_RATE
# Below this lead of one label over another gigaam's own search decides. The heads run
# in fp32, but on a card cuDNN gives their LSTM a 10-bit mantissa (TF32) when two to
# five pieces go at once, as they do in that search. On the H200 this moved a lead by up
# to 0.0058, a close one by 0.003 (ADR 0026).
HEAD_NOISE = {"cuda": 6e-3, "cpu": 2e-3}
# Pieces computed alone in one call: the encoder runs for each, the search once for all.
SINGLES = 8

GIGAAM_SEARCHES = Counter(
    "asr_gigaam_searches",
    "Batches gigaam's own search decided: a choice was too close for the service's.",
)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece the model hears at once: mono float32 at 16 kHz, at most 30 s."""

    samples: np.ndarray
    language: str
    # Whether its words are timed: only a request that asks for them pays for them.
    words: bool = False

    @property
    def seconds(self) -> float:
        return self.samples.size / SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class Draft:
    """What a shared batch wrote for a piece; not sure if rounding could have changed
    its text."""

    said: Said
    sure: bool


@dataclass(frozen=True, slots=True)
class Own:
    """One of gigaam's own batches as its own search takes it. It holds nothing on the
    card but the lengths."""

    # Gives the output of gigaam's own encoder.
    encoded: Callable[[], Tensor]
    lengths: Tensor
    # The samples of each piece: over its frames they give how long a frame lasts.
    samples: list[int]
    # Whether the words of each piece are timed.
    words: list[bool]


@dataclass(frozen=True, slots=True)
class Heard:
    """A batch after the encoder: what the search reads. The card may still be at it."""

    # (pieces, frames, width): the encoder's output as the joint takes it.
    frames: Tensor
    lengths: Tensor
    samples: list[int]
    words: list[bool]
    # The same for gigaam's own search. None: that search never comes.
    own: Own | None = None
    # The card's mark that all of this is computed: the search is on another stream.
    ready: torch.cuda.Event | None = None

    def for_gigaam(self) -> Own:
        if self.own is None:
            raise ValueError("a shared batch is not one of gigaam's")
        return self.own


@dataclass(frozen=True, slots=True)
class Recognizer:
    """gigaam's model in steps, each for one thread."""

    model: Any
    # How far another shape of the batch may move the lead of one label over another.
    noise: float
    # The encoder and the search in commands of our own (ADR 0023), or the encoder with
    # a convolution of our own (ADR 0024). None: they go by the steps of gigaam and
    # PyTorch.
    encoder: Encoder | CpuEncoder | None = None
    walk: Callable[[Any, int, int, Tensor], CardWalk] | None = None
    # The searches a card has recorded, from small to large: for the thread of the
    # batches and for that of the pieces alone. On a CPU there are none.
    batches: list[Walk] = field(default_factory=list)
    singles: list[Walk] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return cast(torch.device, next(self.model.parameters()).device)

    @property
    def by_kernels(self) -> bool:
        """Whether the card took all of our commands: the encoder's, and those of the
        search in every size it has recorded."""
        walks = *self.batches, *self.singles
        searches = all(isinstance(walk, CardWalk) for walk in walks)
        return isinstance(self.encoder, Encoder) and searches

    @torch.inference_mode()
    def record(self, walks: list[Walk], rows: Iterable[int], frames: int) -> None:
        """The card records the search for batches of up to so many pieces, from small
        to large, and so many frames in all. On the thread that will use these walks,
        and with nothing else on the card."""
        weight = self._head.joint.enc.weight
        room = weight.new_zeros(frames, len(weight))
        memory = torch.cuda.graph_pool_handle()
        for count in rows:
            size = self._head, self._max_symbols, count, room
            walk = Walk(*size)
            if self.walk is not None:
                ours = self.walk(*size)
                if proved(ours, walk, memory, self._head_noise):
                    walks.append(ours)
                    continue
            walk.record(memory)
            walks.append(walk)

    @torch.inference_mode()
    def hear(self, chunks: Sequence[Chunk], *, shared: bool = False) -> Heard:
        """The encoder on one batch: gigaam's own, as transcribe_longform runs it, or a
        shared one. Returns once its commands are sent; the card computes them later,
        after those of the batch before."""
        # Few shapes: cuDNN plans each new one for tens of ms and keeps the plan.
        whole = shared and self.device.type == "cuda"
        waves, lengths = self._gather(chunks, whole_seconds=whole)
        samples = [chunk.samples.size for chunk in chunks]
        batch = (
            waves.to(self.device, non_blocking=True),
            lengths.to(self.device, non_blocking=True),
            [chunk.language for chunk in chunks],
        )
        if self.encoder is None:
            encoded, lengths = self.model.forward(*batch)
        else:
            padded = min(samples) < waves.shape[1]
            encoded, lengths = self.encoder(*batch, padded=padded)
        frames = project(self._head, encoded)
        words = [chunk.words for chunk in chunks]
        own = None
        if not shared:
            own = Own(self._encoded(batch, encoded), lengths, samples, words)
        ready = None
        if self.device.type == "cuda":
            ready = torch.cuda.current_stream(self.device).record_event()
        return Heard(frames, lengths, samples, words, own, ready)

    @torch.inference_mode()
    def drafts(self, heard: Heard) -> list[Draft]:
        """What a shared batch wrote, and whether rounding could have changed it."""
        found = self._search(heard, self.noise, self.batches)
        return [
            Draft(said, hypothesis.sure)
            for said, hypothesis in zip(self._said(heard, found), found, strict=True)
        ]

    @torch.inference_mode()
    def exact(self, heard: Heard) -> list[Said] | Own:
        """What one of gigaam's own batches says, or the batch for gigaam(): a choice is
        so close that only its own search may make it."""
        found = self._search(heard, self._head_noise, self.batches)
        if all(hypothesis.sure for hypothesis in found):
            return self._said(heard, found)
        return heard.for_gigaam()

    @torch.inference_mode()
    def gigaam(self, own: Own) -> list[Said]:
        """gigaam's own search on what the encoder gave for one of its batches."""
        GIGAAM_SEARCHES.inc()
        decoded = self.model._decode(
            own.encoded(), own.lengths, own.samples, word_timestamps=any(own.words)
        )
        return [
            Said(text, _words(words) if timed else ())
            for timed, (text, words) in zip(
                own.words, decoded[SERVICE_HEAD], strict=True
            )
        ]

    @torch.inference_mode()
    def alone(self, chunks: Sequence[Chunk]) -> list[Said]:
        """Each piece as a batch of its own, as transcribe() computes it. The search
        takes them together: its answer does not depend on the neighbours."""
        heard = [self.hear([chunk]) for chunk in chunks]
        size = max(piece.frames.shape[1] for piece in heard)
        together = Heard(
            torch.cat(
                [
                    pad(piece.frames, (0, 0, 0, size - piece.frames.shape[1]))
                    for piece in heard
                ]
            ),
            torch.cat([piece.lengths for piece in heard]),
            [chunk.samples.size for chunk in chunks],
            [chunk.words for chunk in chunks],
        )
        found = self._search(together, self._head_noise, self.singles)
        return [
            said if hypothesis.sure else self.gigaam(piece.for_gigaam())[0]
            for piece, said, hypothesis in zip(
                heard, self._said(together, found), found, strict=True
            )
        ]

    def _encoded(self, batch: tuple[Any, ...], encoded: Tensor) -> Callable[[], Tensor]:
        """What gives the output of gigaam's own encoder for this batch."""
        if isinstance(self.encoder, CpuEncoder):
            return lambda: cast(Tensor, self.model.forward(*batch)[0])
        # Ours has the same bits. It waits in the server's memory, as the card's is for
        # the next batch: pinned, as non_blocking takes it, and a millisecond of the
        # card's. It comes back in the numbers of the head, so once.
        waiting, numbers = encoded.to("cpu", non_blocking=True), self._head.joint.enc
        return partial(waiting.to, self.device, numbers.weight.dtype)

    def _gather(
        self, chunks: Sequence[Chunk], *, whole_seconds: bool
    ) -> tuple[Tensor, Tensor]:
        """The pieces row by row with silence after the shorter ones, as gigaam's
        AudioDataset.collate gives them, and their lengths.

        For a card they lie in pinned memory: it copies them itself, while this thread
        goes on. PyTorch keeps that memory for the next batches.
        """
        pinned = self.device.type == "cuda"
        sizes = [chunk.samples.size for chunk in chunks]
        width = max(sizes)
        if whole_seconds:
            width += -width % SAMPLE_RATE
        waves = torch.empty(len(chunks), width, pin_memory=pinned)
        for row, chunk in zip(waves, chunks, strict=True):
            row[: chunk.samples.size] = torch.from_numpy(chunk.samples)
            row[chunk.samples.size :] = 0
        return waves, torch.tensor(sizes, pin_memory=pinned)

    def _search(
        self, heard: Heard, noise: float, recorded: Sequence[Walk]
    ) -> list[Hypothesis]:
        if heard.ready is not None:
            # What this thread sends to its stream from here on runs after it.
            heard.ready.wait()
        return greedy(
            self._head,
            heard.frames,
            heard.lengths,
            self._max_symbols,
            noise,
            timed=any(heard.words),
            recorded=recorded,
        )

    @property
    def _head(self) -> Any:
        return self.model.heads[SERVICE_HEAD]

    @property
    def _head_noise(self) -> float:
        return HEAD_NOISE[self.device.type]

    @property
    def _max_symbols(self) -> int:
        symbols: int = self.model.decodings[SERVICE_HEAD].max_symbols
        return symbols

    def _said(self, heard: Heard, found: Sequence[Hypothesis]) -> list[Said]:
        """Texts, and the words asked for, timed as gigaam times them: a frame lasts
        the seconds of its piece over the piece's frames."""
        tokenizer = self.model.decodings[SERVICE_HEAD].tokenizer
        texts = [str(tokenizer.decode(hypothesis.labels)) for hypothesis in found]
        if not any(heard.words):
            return [Said(text, ()) for text in texts]
        said = []
        for text, hypothesis, samples, length, timed in zip(
            texts,
            found,
            heard.samples,
            heard.lengths.tolist(),
            heard.words,
            strict=True,
        ):
            if not timed:
                said.append(Said(text, ()))
                continue
            shift = compute_frame_shift(samples, length)
            words = frames_to_words(
                tokenizer, hypothesis.labels, hypothesis.frames, shift
            )
            said.append(Said(text, _words(words)))
        return said


class Engine(Protocol):
    """What the queue needs of a model (batching.py)."""

    async def shared(self, chunks: list[Chunk]) -> list[Draft]:
        """One batch of pieces of any requests."""

    async def exact(self, chunks: list[Chunk]) -> list[Said] | Own:
        """One batch of gigaam's own. Its texts, or what settle() needs to find them."""

    async def settle(self, own: Own) -> list[Said]:
        """The texts of a batch with a choice too close for exact()."""

    async def alone(self, chunks: list[Chunk]) -> list[Said]:
        """Each piece as a batch of its own."""


@dataclass(frozen=True, slots=True)
class TorchEngine:
    """A Recognizer behind three threads: the event loop never waits for the card.

    The encoder hears batches one by one, and the search finds their labels meanwhile.
    A piece alone is a thousand small steps, and the CPU sends them slower than the card
    computes: such pieces have a thread of their own, and gigaam's own search is on it.
    The search and the pieces alone send to streams that go first, so their small
    commands fit between those of a large batch instead of waiting behind it.
    """

    recognizer: Recognizer
    encoder: Executor
    search: Executor
    singles: Executor

    async def shared(self, chunks: list[Chunk]) -> list[Draft]:
        hear = partial(self.recognizer.hear, shared=True)
        heard = await _on(self.encoder, hear, chunks)
        return await _on(self.search, self.recognizer.drafts, heard)

    async def exact(self, chunks: list[Chunk]) -> list[Said] | Own:
        heard = await _on(self.encoder, self.recognizer.hear, chunks)
        return await _on(self.search, self.recognizer.exact, heard)

    async def settle(self, own: Own) -> list[Said]:
        return await _on(self.singles, self.recognizer.gigaam, own)

    async def alone(self, chunks: list[Chunk]) -> list[Said]:
        return await _on(self.singles, self.recognizer.alone, chunks)

    async def record(self, largest: list[Chunk], most: int) -> None:
        """The card records the search (ADR 0022): for batches of as many pieces as the
        largest one and for those of more but shorter pieces, up to `most`, then for
        pieces alone. In turn: a recording must be the only work on the card."""
        heard = await _on(self.encoder, self.recognizer.hear, largest[:1])
        size = heard.frames.shape[1]
        rows = [len(largest)]
        while rows[-1] < most:
            rows.append(min(2 * rows[-1], most))
        ours = self.recognizer
        batches = partial(ours.record, ours.batches, rows)
        await _on(self.search, batches, rows[0] * size)
        singles = partial(ours.record, ours.singles, [SINGLES])
        await _on(self.singles, singles, SINGLES * size)

    async def warm_up(self, largest: list[Chunk]) -> None:
        """Two of the largest batches at once beside gigaam's own search, then a piece
        alone: the card gives its memory now, not at the first request."""
        heard = await _on(self.encoder, self.recognizer.hear, largest)
        batches = self.exact(largest), self.exact(largest)
        await asyncio.gather(*batches, self.settle(heard.for_gigaam()))
        await self.alone(largest[:1])


@dataclass(frozen=True, slots=True)
class OpenedModel:
    """The model on its device: what runs it, its VAD, and what it is."""

    name: str
    engine: Engine
    vad: Any
    info: ModelInfo


@asynccontextmanager
async def open_model(folder: Path, settings: Settings) -> AsyncIterator[OpenedModel]:
    """The model in this process, on the card CUDA_VISIBLE_DEVICES leaves or on the
    CPU."""
    device, fp16 = settings.model.device, settings.model.fp16_encoder
    model, info = await asyncio.to_thread(
        load_asr, folder, device=device, fp16_encoder=fp16
    )
    vad = await asyncio.to_thread(load_vad, folder, device=device)
    card = await asyncio.to_thread(open_card, torch.device(device))
    ours: Encoder | CpuEncoder | None = None
    walk = None
    # PyTorch gives this function no types.
    together = torch.backends.mkldnn.is_available()  # type: ignore[no-untyped-call]
    if device == "cpu" and not together:
        ours = CpuEncoder(model)
    if card is not None:
        if fp16:
            ours = await asyncio.to_thread(card_encoder, model, card)
        shared = await asyncio.to_thread(weights, model.heads[SERVICE_HEAD])
        walk = partial(CardWalk, weights=shared, send=card)
    recognizer = Recognizer(model, settings.batching.rounding_noise, ours, walk)
    with _threads(recognizer.device) as threads:
        engine = TorchEngine(recognizer, *threads)
        if device == "cpu":
            # The weights come from the disk now, not at the first request.
            await engine.alone([_silence(1)])
            yield OpenedModel("cpu-fp32", engine, vad, info)
            return
        pieces = int(settings.batching.max_batch_seconds // PIECE_SECONDS)
        largest = max(pieces, settings.segmentation.fr_batch_size)
        batch = [_silence(PIECE_SECONDS)] * largest
        await engine.record(batch, settings.batching.max_batch_items)
        await engine.warm_up(batch)
        steps = "kernels" if recognizer.by_kernels else "torch"
        name = f"{steps}-fp16" if fp16 else f"{steps}-fp32"
        yield OpenedModel(name, engine, vad, info)


@contextmanager
def _threads(device: torch.device) -> Iterator[tuple[Executor, Executor, Executor]]:
    """The threads of the encoder, of the search and of the pieces alone. For a CPU they
    are one: each step takes all its cores, and two at once would only disturb each
    other."""
    if device.type == "cpu":
        with ThreadPoolExecutor(1, thread_name_prefix="asr-model") as one:
            yield one, one, one
        return
    first = partial(stream_of_its_own, device, first=True)
    with (
        ThreadPoolExecutor(1, thread_name_prefix="asr-encoder") as encoder,
        ThreadPoolExecutor(
            1, thread_name_prefix="asr-search", initializer=first
        ) as search,
        ThreadPoolExecutor(
            1, thread_name_prefix="asr-alone", initializer=first
        ) as singles,
    ):
        yield encoder, search, singles


def _silence(seconds: int) -> Chunk:
    return Chunk(np.zeros(seconds * SAMPLE_RATE, np.float32), "auto")


async def _on[A, T](executor: Executor, call: Callable[[A], T], batch: A) -> T:
    return await asyncio.get_running_loop().run_in_executor(executor, call, batch)


def _words(words: Iterable[Any]) -> tuple[Word, ...]:
    """gigaam's words (types.Word) as ours."""
    return tuple(Word(word.text, word.start, word.end) for word in words)


def stream_of_its_own(device: torch.device, *, first: bool = False) -> None:
    """What this thread sends to the card does not queue behind what the others sent,
    nor theirs behind it. first: the card starts it as soon as a block of the encoder's
    work is done."""
    if device.type == "cuda":
        priority = -1 if first else 0
        stream = torch.cuda.Stream(device, priority=priority)  # type: ignore[no-untyped-call]
        torch.cuda.set_stream(stream)


@contextmanager
def peak_memory(device: torch.device) -> Iterator[list[int]]:
    """Peak GPU memory in bytes over the block; [0] on a CPU."""
    peak = [0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    yield peak
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak[0] = torch.cuda.max_memory_allocated(device)
