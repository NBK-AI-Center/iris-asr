"""asr-transcribe: many records through the service's path, or through gigaam's own.

  asr-transcribe golden.jsonl --model /models/iris --out fast.jsonl
  asr-transcribe golden.jsonl --model /models/iris --reference --out gigaam.jsonl
  asr-transcribe golden.jsonl --model /models/iris --reference --batch-items 1 \\
      --out single.jsonl
  asr-transcribe golden.jsonl --model /models/iris --reference --fp32 --out fp32.jsonl

A manifest is a JSONL file, one record per line: {"path": "a.wav", "language": "kk"}
plus any fields of its own (text, domain). A relative path counts from the manifest's
folder. A folder instead of a manifest takes every audio file in it.

The service's path is the service itself without HTTP: the same threads, queue and
batches (inference/intake.py). The reference is gigaam's transcribe() and
transcribe_longform() with their default arguments and both heads; with --batch-items 1
it computes each piece of a long record alone. asr-compare says how far apart two runs
are.
"""

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO, Any

import gigaam
import numpy as np
import soundfile
import torch
from gigaam.model import LONGFORM_THRESHOLD
from prometheus_client import REGISTRY

from asr.inference.audio import (
    SAMPLE_RATE,
    AudioTooLong,
    AudioUnreadable,
    AudioUnsupported,
)
from asr.inference.batching import PieceFailed
from asr.inference.engine import open_model, peak_memory
from asr.inference.intake import Intake, running
from asr.inference.loader import SERVICE_HEAD, ModelInfo, load_asr, load_vad
from asr.inference.transcript import Segment, Transcript
from asr.settings import Audio, Batching, Model, Segmentation, Settings

# The grid of gigaam's transcribe_longform for a VAD given as a function.
VAD_STEP = 0.04
AUDIO = frozenset({".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".mp4", ".webm"})
# Records on their way at once: more than the largest batch takes.
AHEAD = 1_024
GIB = 1 << 30

# A record's transcript per head, or the name of the error that stopped it.
type Outcome = dict[str, Transcript] | str


@dataclass(frozen=True, slots=True)
class Entry:
    """One record of the manifest: its name as written there, its file, its language."""

    name: str
    path: Path
    language: str


@dataclass(slots=True)
class Run:
    """The lines of one run, and what its speed is counted from."""

    out: IO[str]
    engine: str
    info: ModelInfo
    records: int = 0
    failed: int = 0
    audio_seconds: float = 0.0

    def write(self, entry: Entry, outcome: Outcome) -> None:
        written = json.dumps(
            line(entry, outcome, self.info, self.engine), ensure_ascii=False
        )
        self.out.write(written + "\n")
        self.records += 1
        if isinstance(outcome, str):
            self.failed += 1
        else:
            self.audio_seconds += outcome[SERVICE_HEAD].duration


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = _settings(args)
    if settings.model.device == "cuda" and not torch.cuda.is_available():
        sys.stderr.write("no CUDA device: pass --device cpu\n")
        return 2
    index, count = args.shard
    entries = entries_of(
        args.manifest, args.language or settings.model.default_language
    )[index::count]
    with _output(args.out) as out:
        if args.reference:
            run_reference(entries, args.model, settings, out)
        else:
            asyncio.run(run_fast(entries, args.model, settings, out))
    return 0


def entries_of(source: Path, language: str) -> list[Entry]:
    """The records of a JSONL manifest, or every audio file of a folder."""
    if source.is_dir():
        return [
            Entry(path.relative_to(source).as_posix(), path, language)
            for path in sorted(source.rglob("*"))
            if path.is_file() and path.suffix.lower() in AUDIO
        ]
    entries = []
    for number, text in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        item = json.loads(text)
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise SystemExit(f"{source}:{number}: a line needs a 'path'")
        path = Path(item["path"])
        entries.append(
            Entry(
                item["path"],
                path if path.is_absolute() else source.parent / path,
                str(item.get("language") or language),
            )
        )
    return entries


async def run_fast(
    entries: Sequence[Entry], folder: Path, settings: Settings, out: IO[str]
) -> None:
    """The service's path."""
    async with open_model(folder, settings) as model, running(model, settings) as way:
        with _measured(Run(out, model.name, model.info), settings) as run:
            async for entry, outcome in fast(entries, way):
                run.write(entry, outcome)


async def fast(
    entries: Sequence[Entry], intake: Intake
) -> AsyncIterator[tuple[Entry, Outcome]]:
    """Outcomes in the order of the entries, however the queue computes them."""
    ahead: deque[tuple[Entry, asyncio.Task[Outcome]]] = deque()
    for entry in entries:
        ahead.append((entry, asyncio.create_task(_outcome(entry, intake))))
        if len(ahead) == AHEAD:
            first, task = ahead.popleft()
            yield first, await task
    for entry, task in ahead:
        yield entry, await task


async def _outcome(entry: Entry, intake: Intake) -> Outcome:
    try:
        queued = await intake.take(entry.path, entry.language)
        await asyncio.gather(*queued.texts)
    except (
        AudioUnsupported,
        AudioUnreadable,
        AudioTooLong,
        OSError,
        PieceFailed,
    ) as error:
        return type(error).__name__
    return {SERVICE_HEAD: queued.transcript()}


def run_reference(
    entries: Sequence[Entry], folder: Path, settings: Settings, out: IO[str]
) -> None:
    """gigaam's own path, with both heads, as gigaam runs them."""
    device, fp16 = settings.model.device, settings.model.fp16_encoder
    vad = load_vad(folder, device=device)
    model, info = load_asr(folder, device=device, fp16_encoder=fp16, all_heads=True)
    lengths = _lengths(entries, settings.audio.decode_workers)
    _warm_reference(model, settings.model.default_language)
    name = "reference-fp16" if fp16 else "reference-fp32"
    with _measured(Run(out, name, info), settings) as run:
        for entry, outcome in reference(
            entries,
            lengths=lengths,
            model=model,
            vad=vad,
            rules=settings.segmentation,
        ):
            run.write(entry, outcome)


def reference(
    entries: Sequence[Entry],
    *,
    lengths: Sequence[int],
    model: Any,
    vad: Any,
    rules: Segmentation,
) -> Iterator[tuple[Entry, Outcome]]:
    """gigaam's own path, one record at a time.

    Nothing here but gigaam's calls: their time is the reference's speed.

    transcribe_longform of the gigaam package takes the VAD as a function of the
    audio and reads its probabilities on a 0.04 s grid. The Hugging Face wrapper
    takes the VAD model itself and reads its step_sec: for this VAD both are the
    same, and this run checks it.
    """
    if abs(vad.step_sec - VAD_STEP) > 1e-12:
        raise SystemExit(f"the reference expects a VAD step of {VAD_STEP} s")
    probabilities = partial(_probabilities, vad, rules.vad_batch_size)
    for entry, samples in zip(entries, lengths, strict=True):
        path, duration = str(entry.path), samples / SAMPLE_RATE
        outcome: Outcome
        try:
            if samples > LONGFORM_THRESHOLD:
                result = model.transcribe_longform(
                    path,
                    language=entry.language,
                    vad=probabilities,
                    **rules.model_dump(),
                )
                outcome = {
                    name: Transcript(
                        duration,
                        [Segment(s.start, s.end, s.text) for s in item.segments],
                    )
                    for name, item in result.items()
                }
            else:
                result = model.transcribe(path, language=entry.language)
                outcome = {
                    name: Transcript(duration, [Segment(0.0, duration, item.text)])
                    for name, item in result.items()
                }
        except Exception as error:  # noqa: BLE001 - a failed record is written as such; the run goes on
            outcome = type(error).__name__
        yield entry, outcome


def line(
    entry: Entry, outcome: Outcome, info: ModelInfo, engine: str
) -> dict[str, Any]:
    """One output line; asr-compare joins lines of two runs by path."""
    base: dict[str, Any] = {"path": entry.name, "language": entry.language}
    if isinstance(outcome, str):
        return base | {"error": outcome}
    main = outcome[SERVICE_HEAD]
    return base | {
        "duration": round(main.duration, 3),
        "text": main.text,
        "heads": {name: transcript.text for name, transcript in outcome.items()},
        "segments": [
            {
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "heads": {name: t.segments[i].text for name, t in outcome.items()},
            }
            for i, segment in enumerate(main.segments)
        ],
        "model": {
            "weightsSha256": info.weights_sha256,
            "gigaamCommit": info.gigaam_commit,
            "engine": engine,
        },
    }


def _probabilities(vad: Any, batch_size: int, audio: torch.Tensor) -> np.ndarray:
    probs: np.ndarray = vad.speech_probs(audio, batch_size=batch_size).numpy()
    return probs


def _lengths(entries: Sequence[Entry], workers: int) -> list[int]:
    """Samples in each file, read before the clock starts: gigaam's calls need to know
    which records are long, and none of them tells."""
    with ThreadPoolExecutor(workers, thread_name_prefix="asr-lengths") as pool:
        return list(pool.map(_length, [entry.path for entry in entries]))


def _length(path: Path) -> int:
    try:
        return int(gigaam.preprocess.load_audio(str(path)).numel())
    except RuntimeError, ValueError:
        # An unreadable or an empty file: gigaam's own call fails on it and says why.
        return 0


def _warm_reference(model: Any, language: str) -> None:
    """One call before the clock starts: CUDA starts up outside the measurement."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as file:
        second = np.zeros(SAMPLE_RATE, dtype=np.float32)
        soundfile.write(file.name, second, SAMPLE_RATE, subtype="PCM_16")
        model.transcribe(file.name, language=language)


@contextmanager
def _measured(run: Run, settings: Settings) -> Iterator[Run]:
    """The clock runs inside the block; then one line says the speed and the memory."""
    with peak_memory(torch.device(settings.model.device)) as peak:
        started = time.perf_counter()
        yield run
        wall = time.perf_counter() - started
    # RTFx: seconds of audio per second of work; 1000 means an hour in 3.6 s.
    sys.stderr.write(
        f"{run.engine}: {run.records} records ({run.failed} failed), "
        f"{run.audio_seconds / 3600:.2f} h of audio in {wall:.1f} s, "
        f"RTFx {run.audio_seconds / wall:.0f}, "
        f"peak GPU memory {peak[0] / GIB:.2f} GiB, "
        f"{_total('asr_checked_pieces'):.0f} pieces checked, "
        f"{_total('asr_corrected_pieces'):.0f} of them corrected, "
        f"{_total('asr_gigaam_searches'):.0f} batches searched by gigaam\n"
    )


def _total(counter: str) -> float:
    return REGISTRY.get_sample_value(f"{counter}_total") or 0.0


@contextmanager
def _output(target: str) -> Iterator[IO[str]]:
    """The output file, or stdout for "-"."""
    if target == "-":
        yield sys.stdout
        return
    with Path(target).open("w", encoding="utf-8") as file:
        yield file


def _settings(args: argparse.Namespace) -> Settings:
    """The service's settings with what the command line changes."""
    default = Settings()
    batching = default.batching
    return Settings(
        model=Model(
            device=args.device or default.model.device, fp16_encoder=not args.fp32
        ),
        segmentation=Segmentation(
            fr_batch_size=args.batch_items or default.segmentation.fr_batch_size
        ),
        batching=Batching(
            max_batch_seconds=args.batch_seconds or batching.max_batch_seconds,
            rounding_noise=(
                batching.rounding_noise
                if args.rounding_noise is None
                else args.rounding_noise
            ),
            # Nobody restarts a tool: a slow device, such as a CPU, is not a hung one.
            batch_timeout=3_600,
        ),
        audio=Audio(decode_workers=args.workers or default.audio.decode_workers),
    )


def _shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    shard = int(index), int(count or 1)
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError("I/N with 0 <= I < N")
    return shard


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-transcribe", description=__doc__.split("\n\n")[0] if __doc__ else ""
    )
    parser.add_argument("manifest", type=Path, help="a JSONL manifest or a folder")
    parser.add_argument("--model", type=Path, required=True, help="the model folder")
    parser.add_argument("--out", default="-", help="JSONL output; - for stdout")
    parser.add_argument("--language", help="for records that name none")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--reference", action="store_true", help="gigaam's own path")
    parser.add_argument("--fp32", action="store_true", help="the encoder in fp32")
    parser.add_argument(
        "--batch-items", type=int, help="pieces of a long record per batch"
    )
    parser.add_argument(
        "--batch-seconds", type=float, help="a shared batch: items x longest item"
    )
    parser.add_argument(
        "--rounding-noise",
        type=float,
        help="check texts whose labels lead by less; 0 checks none",
    )
    parser.add_argument("--workers", type=int, help="records decoded at once")
    parser.add_argument(
        "--shard", type=_shard, default=(0, 1), help="I/N: every N-th record from I"
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
