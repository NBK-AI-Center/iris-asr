"""asr-latency: what it times, what it writes, and what it calls a failure."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from asr.cli import compare, latency
from asr.cli.latency import Record, measure, table
from asr.cli.manifest import Entry, entries_of
from asr.inference.loader import SERVICE_HEAD
from tests import tiny
from tests.apps import API_KEY, app_for, serving
from tests.audio import wav

URL = "http://asr.test/api/asr/v1"
TEXT = "Сәлем, әлем!"

type Event = dict[str, Any]


def delta(text: str) -> Event:
    return {"type": "transcript.text.delta", "delta": text}


def done(text: str) -> Event:
    return {"type": "transcript.text.done", "text": text}


class Service:
    """A service that answers by a clock of its own: each event of the stream comes so
    many seconds after the one before, and the plain answer after 1.5 s. The stream
    ends as LiteLLM ends it."""

    def __init__(
        self,
        *events: tuple[float, Event],
        text: str = TEXT,
        status: int = 200,
    ) -> None:
        self.events = events
        self.text, self.status = text, status
        self.now = 0.0
        self.open = self.most = 0

    def clock(self) -> float:
        return self.now

    async def answer(self, request: httpx.Request) -> httpx.Response:
        assert request.url == f"{URL}/audio/transcriptions"
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        body = await request.aread()
        assert b'name="language"\r\n\r\nkk\r\n' in body
        self.open += 1
        self.most = max(self.most, self.open)
        await asyncio.sleep(0)
        self.open -= 1
        if self.status != 200:
            return httpx.Response(self.status)
        if b'name="stream"\r\n\r\ntrue\r\n' in body:
            return httpx.Response(200, content=self._stream())
        self.now += 1.5
        answer = {"text": self.text, "usage": {"type": "duration", "seconds": 60.0}}
        return httpx.Response(200, json=answer)

    async def _stream(self) -> AsyncIterator[bytes]:
        yield b": ping\n\n"
        for seconds, event in self.events:
            self.now += seconds
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
        yield b"data: [DONE]\n\n"


GOOD = (
    (0.3, delta("Сәлем,")),
    (0.2, delta(" әл")),
    (0.6, delta("ем!")),
    (0.1, done(TEXT)),
)


@pytest.fixture
def folder(tmp_path) -> Path:
    """Three records for the tool."""
    records: Path = tmp_path / "records"
    records.mkdir()
    for name in ("a.wav", "b.wav", "c.wav"):
        (records / name).write_bytes(wav(np.zeros(1_000, np.float32)))
    return records


@pytest.fixture
def run(folder, tmp_path, monkeypatch):
    """The tool against a service: its exit code and the lines it wrote."""

    def run(service: Service, *options: str) -> tuple[int, list[dict[str, Any]]]:
        async def answer(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            return await service.answer(request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
        monkeypatch.setenv("ASR_API_KEY", API_KEY)
        # A proxy of the environment is not on the way to the service.
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.test:3128")
        out = tmp_path / "out.jsonl"
        command = [str(folder), "--url", URL, "--language", "kk", "--out", str(out)]
        code = latency.main([*command, *options])
        return code, [json.loads(text) for text in out.read_text().splitlines()]

    return run


async def test_each_figure_is_the_time_a_client_waits():
    service = Service(*GOOD)
    record = Record(Entry("a.wav", Path("a.wav"), "kk"), b"RIFF")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(service.answer),
        base_url=URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
    ) as client:
        await measure(client, [record], rounds=2, at_once=1, clock=service.clock)

    assert record.wrong is None
    assert list(table([record])) == [
        "path\tseconds\tfirst_ms\tfirst_worst_ms\tend_ms\tend_worst_ms\t"
        "gap_ms\tgap_worst_ms\tplain_ms\tplain_worst_ms",
        "a.wav\t60.0\t300\t300\t1200\t1200\t600\t600\t1500\t1500",
        "all\t60.0\t300\t300\t1200\t1200\t600\t600\t1500\t1500",
    ]


async def test_a_real_stream_says_the_text_of_the_plain_answer(identity, tmp_path):
    (tmp_path / "long.wav").write_bytes(wav(tiny.speech(75.0, seed=75)))
    (tmp_path / "short.wav").write_bytes(wav(np.zeros(16_000, np.float32)))
    entries = entries_of(tmp_path, "kk")
    records = [Record(entry, entry.path.read_bytes()) for entry in entries]
    async with serving(app_for(), identity) as client:
        client.base_url = URL
        client.headers["Authorization"] = f"Bearer {API_KEY}"
        await measure(client, records, rounds=1, at_once=2)

    long, short = records
    assert (long.wrong, short.wrong) == (None, None)
    assert [record.seconds for record in records] == [75.0, 1.0]
    assert short.texts == {"kk:16000"}
    assert all(
        len(record.times[name]) == 1 for record in records for name in short.times
    )


def test_the_lines_of_a_run_pass_through_asr_compare(run, tmp_path, capsys):
    service = Service(*GOOD)

    code, lines = run(service, "--rounds", "2", "--at-once", "2")

    assert code == 0
    assert service.most == 2
    assert [line["path"] for line in lines] == ["a.wav", "b.wav", "c.wav"]
    assert lines[0]["heads"] == {SERVICE_HEAD: TEXT}
    assert [len(times) for times in lines[0]["ms"].values()] == [2, 2, 2, 2]
    printed = capsys.readouterr().out
    assert "\nall\t180.0\t" in printed
    assert TEXT not in printed
    out = str(tmp_path / "out.jsonl")
    assert compare.main([out, out, "--exact"]) == 0


@pytest.mark.parametrize(
    ("service", "reason"),
    [
        (Service((0.1, delta("Сәлем")), (0.1, done(TEXT))), "the texts differ"),
        (Service(*GOOD, text="Сәлем"), "the texts differ"),
        (Service((0.1, delta("Сәлем"))), "the stream broke off"),
        (
            Service((0.1, {"type": "error", "error": {"code": "asr.AUDIO_TOO_LONG"}})),
            "asr.AUDIO_TOO_LONG",
        ),
        # As LiteLLM tells of it.
        (Service((0.1, {"error": {"message": "…", "code": "500"}})), "500"),
        (Service(status=503), "HTTP 503"),
    ],
)
def test_a_record_that_went_wrong_fails_the_run(run, capsys, service, reason):
    code, lines = run(service, "--rounds", "1")

    assert code == 1
    assert [line["error"] for line in lines] == [reason] * 3
    printed = capsys.readouterr()
    assert f"a.wav: {reason}\n" in printed.err
    # Its times would only blur those of the others.
    assert printed.out.splitlines()[1:] == ["all\t0.0" + "\t-" * 8]


def test_without_a_key_nothing_is_sent(folder, monkeypatch, capsys):
    monkeypatch.delenv("ASR_API_KEY", raising=False)

    assert latency.main([str(folder)]) == 2
    assert "ASR_API_KEY is not set" in capsys.readouterr().err
