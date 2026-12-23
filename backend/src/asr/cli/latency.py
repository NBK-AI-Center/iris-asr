"""asr-latency: how soon a running service gives a text, with a stream and without.

  asr-latency long.jsonl --url http://127.0.0.1:8000/api/asr/v1
  asr-latency long.jsonl --at-once 13 --rounds 1 --out streamed.jsonl
  asr-compare gigaam.jsonl streamed.jsonl --exact     # the stream says gigaam's texts

The records are those of asr-transcribe: a manifest or a folder. The key comes from
ASR_API_KEY. A round sends every record with stream=true, then every one without. The
address and the key of a LiteLLM before the service give what its clients see.

A line per record, then one for all of them, in milliseconds since the request began:
first, the first text of the stream; end, the whole text at its end; gap, the longest
wait between two texts; plain, the whole answer without a stream. Each is the median
of the rounds, then the worst: a length the service meets first takes it longer.

The exit code is 1 when a request failed, or when the deltas joined, the end of the
stream and the plain answer are not one text.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx

from asr.cli.manifest import Entry, entries_of
from asr.settings import Model

KEY = "ASR_API_KEY"
PATH = "/audio/transcriptions"
# The head the service computes (ADR 0008): asr-compare looks for its texts.
HEAD = "e2e"
FIGURES = ("first", "end", "gap", "plain")
# Seconds without a byte from the service. A record may wait for its turn: LiteLLM waits
# as long (docs/deploy.md).
TIMEOUT = 600.0
DATA = "data: "
# LiteLLM ends a stream with this mark, as OpenAI's chat does. It is not an event.
DONE = f"{DATA}[DONE]"

type Clock = Callable[[], float]
type Ask = Callable[[httpx.AsyncClient, Record, Clock], Awaitable[None]]


class Failed(Exception):
    """The service answered with an error, or its stream broke off."""


@dataclass(slots=True)
class Record:
    """A record and what the requests with it gave."""

    entry: Entry
    sound: bytes
    seconds: float = 0.0
    # Every text the service gave for it: they must be one.
    texts: set[str] = field(default_factory=set)
    # Milliseconds, round by round, of each figure.
    times: dict[str, list[float]] = field(
        default_factory=lambda: {name: [] for name in FIGURES}
    )
    error: str | None = None

    @property
    def wrong(self) -> str | None:
        """Why its figures say nothing, or None."""
        if self.error is None and len(self.texts) > 1:
            return "the texts differ"
        return self.error

    def note(self, **seconds: float) -> None:
        for name, value in seconds.items():
            self.times[name].append(1000 * value)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    key = os.environ.get(KEY)
    if not key:
        sys.stderr.write(f"{KEY} is not set\n")
        return 2
    entries = entries_of(args.manifest, args.language or Model().default_language)
    # Read before the clock starts: the disk is not the service's time.
    records = [Record(entry, entry.path.read_bytes()) for entry in entries]
    asyncio.run(_run(records, args.url, key, rounds=args.rounds, at_once=args.at_once))
    if args.out is not None:
        with args.out.open("w", encoding="utf-8") as out:
            out.writelines(line(record) + "\n" for record in records)
    sys.stdout.writelines(row + "\n" for row in table(records))
    wrong = [record for record in records if record.wrong]
    sys.stderr.writelines(f"{item.entry.name}: {item.wrong}\n" for item in wrong)
    return 1 if wrong else 0


async def _run(
    records: Sequence[Record], url: str, key: str, *, rounds: int, at_once: int
) -> None:
    async with connect(url, key) as client:
        await measure(client, records, rounds=rounds, at_once=at_once)


def connect(url: str, key: str) -> httpx.AsyncClient:
    """Straight to the service: a proxy of the environment would be measured too."""
    return httpx.AsyncClient(
        base_url=url,
        headers={"Authorization": f"Bearer {key}"},
        timeout=TIMEOUT,
        limits=httpx.Limits(),
        trust_env=False,
    )


async def measure(
    client: httpx.AsyncClient,
    records: Sequence[Record],
    *,
    rounds: int,
    at_once: int,
    clock: Clock = time.perf_counter,
) -> None:
    """Sends the records, at_once at a time. What comes back goes into them."""
    places = asyncio.Semaphore(at_once)

    async def send(ask: Ask, record: Record) -> None:
        async with places:
            try:
                await ask(client, record, clock)
            except (Failed, httpx.HTTPError) as error:
                record.error = str(error) or type(error).__name__

    asks: tuple[Ask, ...] = (streamed, plain)
    for _ in range(rounds):
        for ask in asks:
            async with asyncio.TaskGroup() as requests:
                for record in records:
                    requests.create_task(send(ask, record))


async def streamed(client: httpx.AsyncClient, record: Record, clock: Clock) -> None:
    """A request with stream=true: each text is timed as it comes."""
    deltas: list[str] = []
    said: list[float] = []
    whole: str | None = None
    form, files = _body(record, stream=True)
    started = clock()
    async with client.stream("POST", PATH, data=form, files=files) as response:
        _check(response)
        async for text in response.aiter_lines():
            if not text.startswith(DATA) or text == DONE:
                continue
            now = clock() - started
            match json.loads(text.removeprefix(DATA)):
                case {"type": "transcript.text.delta", "delta": str(delta)}:
                    deltas.append(delta)
                    said.append(now)
                case {"type": "transcript.text.done", "text": str(whole)}:
                    end = now
                case {"error": {"code": code}}:
                    raise Failed(str(code))
    if whole is None:
        raise Failed("the stream broke off")
    record.texts |= {"".join(deltas), whole}
    # A record without speech has no text before the end.
    first = said[0] if said else end
    gap = max((later - text for text, later in pairwise(said)), default=0.0)
    record.note(first=first, end=end, gap=gap)


async def plain(client: httpx.AsyncClient, record: Record, clock: Clock) -> None:
    """A request without a stream: the whole text at once."""
    form, files = _body(record, stream=False)
    started = clock()
    response = await client.post(PATH, data=form, files=files)
    _check(response)
    record.note(plain=clock() - started)
    answer = response.json()
    record.texts.add(answer["text"])
    record.seconds = answer["usage"]["seconds"]


def line(record: Record) -> str:
    """A record's line for asr-compare, with the milliseconds of every round."""
    entry = record.entry
    written: dict[str, Any] = {"path": entry.name, "language": entry.language}
    if record.wrong:
        written["error"] = record.wrong
    else:
        [text] = record.texts
        written |= {"duration": record.seconds, "text": text, "heads": {HEAD: text}}
        written["ms"] = {
            name: [round(ms, 1) for ms in times] for name, times in record.times.items()
        }
    return json.dumps(written, ensure_ascii=False)


def table(records: Sequence[Record]) -> Iterable[str]:
    """Tab-separated: a header, a row per record, a row for all of them."""
    figures = [cell for name in FIGURES for cell in (f"{name}_ms", f"{name}_worst_ms")]
    yield "\t".join(["path", "seconds", *figures])
    fine = [record for record in records if not record.wrong]
    for record in fine:
        yield _row(record.entry.name, [record])
    yield _row("all", fine)


def _row(name: str, records: Sequence[Record]) -> str:
    cells = [name, f"{sum(record.seconds for record in records):.1f}"]
    for figure in FIGURES:
        times = [ms for record in records for ms in record.times[figure]]
        found = (statistics.median(times), max(times)) if times else ()
        cells += [f"{ms:.0f}" for ms in found] or ["-", "-"]
    return "\t".join(cells)


def _body(
    record: Record, *, stream: bool
) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    entry = record.entry
    form = {
        "model": "iris-asr",
        "language": entry.language,
        "stream": json.dumps(stream),
    }
    return form, {"file": (entry.path.name, record.sound)}


def _check(response: httpx.Response) -> None:
    if response.status_code != httpx.codes.OK:
        raise Failed(f"HTTP {response.status_code}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-latency", description=__doc__.split("\n\n")[0] if __doc__ else ""
    )
    parser.add_argument("manifest", type=Path, help="a JSONL manifest or a folder")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/api/asr/v1",
        help="the base URL an OpenAI client takes",
    )
    parser.add_argument("--rounds", type=int, default=5, help="requests of each kind")
    parser.add_argument("--at-once", type=int, default=1, help="records at a time")
    parser.add_argument("--language", help="for records that name none")
    parser.add_argument("--out", type=Path, help="JSONL with the texts and the times")
    return parser


if __name__ == "__main__":
    sys.exit(main())
