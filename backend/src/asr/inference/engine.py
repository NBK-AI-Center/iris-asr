"""The model on batches of pieces, with the texts and word times gigaam itself gives.

gigaam computes a short record alone (transcribe) and a long one 16 pieces at a time
(transcribe_longform). On a card fp16 rounds the last bit differently in batches of
other shapes, and a close choice between two labels may then turn over. So there are
two ways to compute here (ADR 0012):

- exact() runs the batches gigaam would run. The same pieces, the same padding and the
  same kernels give the same bits, so the same texts;
- shared() puts short records of many requests into one batch, which is many times
  faster, and says of each text whether rounding could have changed it. Such a piece
  is computed once more, alone (batching.py).

The encoder and the search work on a batch one after the other, as at a conveyor
(ADR 0015). The encoder is a few large commands: the card computes and the CPU waits.
The search is thousands of small ones: the CPU sends them and the card waits. So each
has a thread of its own, and the search of one batch runs while the encoder hears the
next.
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from gigaam.model import LONGFORM_THRESHOLD
from gigaam.timestamps_utils import compute_frame_shift, frames_to_words
from gigaam.utils import AudioDataset
from prometheus_client import Counter
from torch import Tensor
from torch.nn.functional import pad

from asr.inference.audio import SAMPLE_RATE
from asr.inference.decoding import Hypothesis, greedy, project
from asr.inference.loader import SERVICE_HEAD, ModelInfo, load_asr, load_vad
from asr.inference.transcript import Said, Word
from asr.settings import Settings

# The longest piece the model takes; a longer record is cut (intake.py).
PIECE_SECONDS = LONGFORM_THRESHOLD // SAMPLE_RATE
# The heads run in fp32, but cuDNN may give their LSTM a 10-bit mantissa (TF32) in one
# shape of a batch and not in another. On real speech that moves a close lead by at
# most 0.0018. Below this lead gigaam's own search decides.
HEAD_NOISE = 2e-3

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
class Heard:
    """A batch after the encoder: what the search reads."""

    # (pieces, frames, width): the encoder's output as the joint takes it.
    frames: Tensor
    lengths: Tensor
    # The samples of each piece: over its frames they give how long a frame lasts.
    samples: list[int]
    # Whether the words of each piece are timed.
    words: list[bool]


@dataclass(frozen=True, slots=True)
class Recognizer:
    """gigaam's model in steps, each for one thread. A step returns when the card is
    done with it."""

    model: Any
    # How far another shape of the batch may move the lead of one label over another.
    noise: float

    @property
    def device(self) -> torch.device:
        return cast(torch.device, next(self.model.parameters()).device)

    @torch.inference_mode()
    def hear(self, chunks: Sequence[Chunk], *, whole_seconds: bool = False) -> Heard:
        """The encoder on one batch, as transcribe_longform runs it. The search reads
        the frames on another thread and stream, so the card finishes them first."""
        heard = self._hear(chunks, whole_seconds=whole_seconds)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return heard

    @torch.inference_mode()
    def drafts(self, heard: Heard) -> list[Draft]:
        """What a shared batch wrote, and whether rounding could have changed it."""
        found = self._search(heard, self.noise)
        return [
            Draft(said, hypothesis.sure)
            for said, hypothesis in zip(self._said(heard, found), found, strict=True)
        ]

    @torch.inference_mode()
    def exact(self, heard: Heard) -> list[Said] | None:
        """What one of gigaam's own batches says. None if a choice is so close that
        only gigaam's own search may make it: gigaam() does."""
        found = self._search(heard, HEAD_NOISE)
        if not all(hypothesis.sure for hypothesis in found):
            return None
        return self._said(heard, found)

    @torch.inference_mode()
    def gigaam(self, chunks: Sequence[Chunk]) -> list[Said]:
        """A batch as gigaam computes it: the encoder, then gigaam's own search."""
        GIGAAM_SEARCHES.inc()
        encoded, lengths = self._encode(chunks)
        samples = [chunk.samples.size for chunk in chunks]
        timed = any(chunk.words for chunk in chunks)
        decoded = self.model._decode(encoded, lengths, samples, word_timestamps=timed)
        return [
            Said(text, _words(words) if chunk.words else ())
            for chunk, (text, words) in zip(chunks, decoded[SERVICE_HEAD], strict=True)
        ]

    @torch.inference_mode()
    def alone(self, chunks: Sequence[Chunk]) -> list[Said]:
        """Each piece as a batch of its own, as transcribe() computes it. The search
        takes them together: its answer does not depend on the neighbours."""
        heard = [self._hear([chunk]) for chunk in chunks]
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
        found = self._search(together, HEAD_NOISE)
        return [
            said if hypothesis.sure else self.gigaam([chunk])[0]
            for chunk, said, hypothesis in zip(
                chunks, self._said(together, found), found, strict=True
            )
        ]

    def _hear(self, chunks: Sequence[Chunk], *, whole_seconds: bool = False) -> Heard:
        encoded, lengths = self._encode(chunks, whole_seconds=whole_seconds)
        # Only these frames wait for the search: a third of the encoder's output.
        samples = [chunk.samples.size for chunk in chunks]
        words = [chunk.words for chunk in chunks]
        return Heard(project(self._head, encoded), lengths, samples, words)

    def _encode(
        self, chunks: Sequence[Chunk], *, whole_seconds: bool = False
    ) -> tuple[Tensor, Tensor]:
        """The steps of transcribe_longform up to its search."""
        waves, lengths = AudioDataset.collate(
            [torch.from_numpy(chunk.samples) for chunk in chunks]
        )
        if whole_seconds:
            # Few shapes: cuDNN plans each new one for tens of ms and keeps the plan.
            waves = pad(waves, (0, -waves.shape[1] % SAMPLE_RATE))
        encoded: tuple[Tensor, Tensor] = self.model.forward(
            waves.to(device=self.device, dtype=torch.float32),
            lengths.to(self.device),
            [chunk.language for chunk in chunks],
        )
        return encoded

    def _search(self, heard: Heard, noise: float) -> list[Hypothesis]:
        symbols = self.model.decodings[SERVICE_HEAD].max_symbols
        timed = any(heard.words)
        return greedy(
            self._head, heard.frames, heard.lengths, symbols, noise, timed=timed
        )

    @property
    def _head(self) -> Any:
        return self.model.heads[SERVICE_HEAD]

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

    async def exact(self, chunks: list[Chunk]) -> list[Said]:
        """One batch of gigaam's own."""

    async def alone(self, chunks: list[Chunk]) -> list[Said]:
        """Each piece as a batch of its own."""


@dataclass(frozen=True, slots=True)
class TorchEngine:
    """A Recognizer behind three threads: the event loop never waits for the card.

    The encoder hears batches one by one, and the search finds their labels meanwhile.
    A piece alone is a thousand small steps, and the CPU sends them slower than the card
    computes: such pieces have a thread of their own. The search and the pieces alone
    send to streams that go first, so their small commands fit between those of a large
    batch instead of waiting behind it.
    """

    recognizer: Recognizer
    encoder: Executor
    search: Executor
    singles: Executor

    async def shared(self, chunks: list[Chunk]) -> list[Draft]:
        hear = partial(self.recognizer.hear, whole_seconds=True)
        heard = await _on(self.encoder, hear, chunks)
        return await _on(self.search, self.recognizer.drafts, heard)

    async def exact(self, chunks: list[Chunk]) -> list[Said]:
        heard = await _on(self.encoder, self.recognizer.hear, chunks)
        said = await _on(self.search, self.recognizer.exact, heard)
        if said is None:
            # gigaam's search reads the encoder's output, which is gone: the encoder
            # hears the batch again, and the card has no use for these frames.
            del heard
            said = await _on(self.encoder, self.recognizer.gigaam, chunks)
        return said

    async def alone(self, chunks: list[Chunk]) -> list[Said]:
        return await _on(self.singles, self.recognizer.alone, chunks)


@dataclass(frozen=True, slots=True)
class OpenedModel:
    """The model on its device: what runs it, its VAD, and what it is."""

    name: str
    engine: Engine
    vad: Any
    info: ModelInfo


@asynccontextmanager
async def open_model(folder: Path, settings: Settings) -> AsyncIterator[OpenedModel]:
    """The model in this process, on the card CUDA_VISIBLE_DEVICES leaves."""
    device, fp16 = settings.model.device, settings.model.fp16_encoder
    model, info = await asyncio.to_thread(
        load_asr, folder, device=device, fp16_encoder=fp16
    )
    vad = await asyncio.to_thread(load_vad, folder, device=device)
    recognizer = Recognizer(model, settings.batching.rounding_noise)
    first = partial(stream_of_its_own, recognizer.device, first=True)
    with (
        ThreadPoolExecutor(1, thread_name_prefix="asr-encoder") as encoder,
        ThreadPoolExecutor(
            1, thread_name_prefix="asr-search", initializer=first
        ) as search,
        ThreadPoolExecutor(
            1, thread_name_prefix="asr-alone", initializer=first
        ) as singles,
    ):
        engine = TorchEngine(recognizer, encoder, search, singles)
        # The largest batch, and a piece alone: the card gives its memory now, not at
        # the first request.
        longest = Chunk(np.zeros(PIECE_SECONDS * SAMPLE_RATE, np.float32), "auto")
        pieces = int(settings.batching.max_batch_seconds // PIECE_SECONDS)
        await engine.shared(
            [longest] * max(pieces, settings.segmentation.fr_batch_size)
        )
        await engine.alone([longest])
        name = "torch-fp16" if fp16 else "torch-fp32"
        yield OpenedModel(name, engine, vad, info)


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
