"""POST /api/asr/v1/audio/transcriptions: OpenAI's transcription, whole or streamed."""

import asyncio
import gc
import json
import tempfile
import tracemalloc
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid7

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from starlette.types import Receive, Send

from asr.api.problems import contract
from asr.api.v1.transcriptions import service
from asr.inference.batching import IN_FLIGHT
from asr.inference.transcript import Segment, Transcript
from asr.main import build_app
from asr.settings import Audio, Segmentation, Settings, Stream
from tests import tiny
from tests.apps import (
    API_KEY,
    SECRET,
    FakeEngine,
    app_for,
    quiet_settings,
    serving,
)
from tests.audio import wav
from tests.identity import Identity

URL = "/api/asr/v1/audio/transcriptions"
ROLE = "asr.transcribe"
SILENCE = wav(np.zeros(1_000, np.float32))
# The first bytes of a WAV, and no audio after them.
BROKEN = b"RIFF\x00\x00\x00\x00WAVEjunk" * 20


async def post(
    client: httpx.AsyncClient,
    identity: Identity,
    audio: bytes,
    *roles: str,
    headers: dict[str, str] | None = None,
    form: dict[str, Any] | None = None,
    **fields: Any,
) -> httpx.Response:
    """The file and OpenAI's fields; `form` takes the names that are not words."""
    if headers is None:
        headers = identity.headers(uuid7(), *(roles or (ROLE,)))
    return await client.post(
        URL,
        files={"file": ("record.wav", audio, "audio/wav")},
        data={"model": "iris-asr", **(form or {}), **fields},
        headers=headers,
    )


def events(response: httpx.Response) -> list[dict[str, Any]]:
    """The JSON of each `data:` event; comments are skipped, as SSE clients do."""
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.split("\n")
        if line.startswith("data: ")
    ]


async def test_json_is_the_text_and_the_seconds_heard(client, identity):
    response = await post(
        client, identity, wav(np.zeros(32_000, np.float32)), language="kk"
    )

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "application/json"
    assert response.headers["Cache-Control"] == "private, no-store"
    assert response.json() == {
        "text": "kk:32000",
        "usage": {"type": "duration", "seconds": 2.0},
    }


async def test_the_model_gateway_comes_in_with_its_key(client, identity):
    headers = {"Authorization": f"Bearer {API_KEY}"}

    response = await post(client, identity, SILENCE, headers=headers)

    assert response.status_code == 200


async def test_verbose_json_has_the_segments(client, identity):
    response = await post(
        client,
        identity,
        wav(np.zeros(32_000, np.float32)),
        language="kk",
        response_format="verbose_json",
        form={"timestamp_granularities[]": ["segment"]},
    )

    assert response.json() == {
        "task": "transcribe",
        "language": "kk",
        "duration": 2.0,
        "text": "kk:32000",
        "segments": [{"id": 0, "start": 0.0, "end": 2.0, "text": "kk:32000"}],
        "usage": {"type": "duration", "seconds": 2.0},
    }


async def test_verbose_json_lists_the_words_when_asked(client, identity):
    response = await post(
        client,
        identity,
        wav(np.zeros(32_000, np.float32)),
        language="kk",
        response_format="verbose_json",
        form={"timestamp_granularities[]": ["word", "segment"]},
    )

    body = response.json()
    assert body["segments"] == [{"id": 0, "start": 0.0, "end": 2.0, "text": "kk:32000"}]
    assert body["words"] == [{"word": "kk:32000", "start": 0.25, "end": 0.5}]


@pytest.mark.parametrize(
    ("form", "timed"),
    [
        ({"timestamp_granularities[]": ["word"]}, True),
        ({"timestamp_granularities[]": ["segment"]}, False),
        ({}, False),
    ],
)
async def test_only_a_request_for_words_has_them_timed(identity, form, timed):
    engine = FakeEngine()
    async with serving(app_for(engine=engine), identity) as client:
        response = await post(
            client, identity, SILENCE, response_format="verbose_json", form=form
        )

    assert response.status_code == 200
    assert engine.timed == [timed]


async def test_words_of_a_long_record_count_from_its_start(client, identity):
    response = await post(
        client,
        identity,
        wav(tiny.speech(75.0, seed=75)),
        response_format="verbose_json",
        form={"timestamp_granularities[]": ["word"]},
    )

    body = response.json()
    assert len(body["segments"]) > 1
    assert body["words"] == [
        {
            "word": segment["text"],
            "start": round(segment["start"] + 0.25, 3),
            "end": round(segment["start"] + 0.5, 3),
        }
        for segment in body["segments"]
    ]


async def test_text_is_the_text_alone(client, identity):
    response = await post(
        client, identity, SILENCE, language="ru", response_format="text"
    )

    assert response.headers["Content-Type"] == "text/plain; charset=utf-8"
    assert response.text == "ru:1000"


async def test_subtitles_of_a_long_record_have_one_cue_per_segment(client, identity):
    audio = wav(tiny.speech(75.0, seed=75))

    srt = await post(client, identity, audio, response_format="srt")
    vtt = await post(client, identity, audio, response_format="vtt")
    verbose = await post(client, identity, audio, response_format="verbose_json")

    segments = verbose.json()["segments"]
    assert len(segments) > 1
    assert srt.text.startswith("1\n00:00:")
    assert srt.text.count(" --> ") == len(segments)
    assert f"\n\n{len(segments)}\n" in srt.text
    assert vtt.headers["Content-Type"] == "text/vtt; charset=utf-8"
    assert vtt.text.startswith("WEBVTT\n\n00:00:")
    assert vtt.text.count(" --> ") == len(segments)


async def test_a_long_record_is_cut_by_the_vad_and_joined_with_spaces(client, identity):
    response = await post(
        client,
        identity,
        wav(tiny.speech(75.0, seed=75)),
        response_format="verbose_json",
    )

    body = response.json()
    segments = body["segments"]
    assert all(s["end"] - s["start"] <= 30.0 + 1e-6 for s in segments)
    assert body["text"] == " ".join(s["text"] for s in segments)
    for segment in segments:
        size = round(segment["end"] * 16_000) - round(segment["start"] * 16_000)
        assert segment["text"].rpartition(":")[2] == str(size)


async def test_an_upload_over_a_megabyte_stays_in_memory(client, identity, monkeypatch):
    """Sound only in memory: Starlette moves a part over 1 MB to disk unless told."""
    to_disk: list[int] = []
    monkeypatch.setattr(
        tempfile.SpooledTemporaryFile, "rollover", lambda self: to_disk.append(1)
    )
    audio = wav(np.zeros(16_000 * 35, np.float32))

    response = await post(client, identity, audio)

    assert len(audio) > 1024 * 1024
    assert response.status_code == 200
    assert to_disk == []


async def test_without_a_language_the_default_is_used(client, identity):
    response = await post(client, identity, SILENCE, response_format="verbose_json")

    assert response.json()["language"] == "auto"


@pytest.mark.parametrize("language", ["kz", "ru-kk", "auto"])
async def test_known_tags_and_mixes_are_taken(client, identity, language):
    response = await post(
        client, identity, SILENCE, language=language, response_format="verbose_json"
    )

    assert response.json()["language"] == language


async def test_an_unknown_language_is_400(client, identity):
    response = await post(client, identity, SILENCE, language="xx")

    assert response.status_code == 400
    assert response.json()["code"] == "asr.LANGUAGE_UNKNOWN"


async def test_a_record_shorter_than_one_window_has_an_empty_text(client, identity):
    response = await post(
        client,
        identity,
        wav(np.zeros(100, np.float32)),
        response_format="verbose_json",
    )

    assert response.json()["text"] == ""
    assert response.json()["segments"] == []


@pytest.mark.parametrize(
    ("fields", "field", "issue"),
    [
        ({"language": "Russian"}, "language", "string_pattern_mismatch"),
        ({"prompt": "names: Iris"}, "prompt", "string_too_long"),
        ({"temperature": "0.4"}, "temperature", "less_than_equal"),
        (
            {"timestamp_granularities[]": ["sentence"]},
            "timestamp_granularities[].0",
            "literal_error",
        ),
        (
            {"timestamp_granularities[]": ["word"]},
            "timestamp_granularities[]",
            "value_error",
        ),
        ({"response_format": "srt", "stream": "true"}, "stream", "value_error"),
        (
            {
                "response_format": "verbose_json",
                "stream": "true",
                "timestamp_granularities[]": ["word"],
            },
            "timestamp_granularities[]",
            "value_error",
        ),
        ({"include[]": ["logprobs"]}, "include[]", "extra_forbidden"),
        ({"model": ""}, "model", "string_too_short"),
    ],
)
async def test_a_field_the_model_cannot_honour_is_400_with_its_name(
    client, identity, fields, field, issue
):
    response = await post(client, identity, SILENCE, form=fields)

    problem = response.json()
    assert response.status_code == 400
    assert problem["code"] == "common.VALIDATION"
    assert [e["field"] for e in problem["errors"]] == [field]
    assert issue in problem["errors"][0]["issue"]
    assert problem["error"]["param"] == field
    assert problem["error"]["type"] == "invalid_request_error"


async def test_a_form_without_a_file_is_400(client, identity):
    response = await client.post(
        URL,
        data={"model": "iris-asr"},
        files={"other": ("x", b"x")},
        headers=identity.headers(uuid7(), ROLE),
    )

    assert response.status_code == 400
    fields = {e["field"] for e in response.json()["errors"]}
    assert {"file", "other"} <= fields


async def test_a_second_file_is_400_with_a_code_of_the_contract(client, identity):
    response = await client.post(
        URL,
        data={"model": "iris-asr"},
        files=[("file", ("a.wav", SILENCE)), ("file", ("b.wav", SILENCE))],
        headers=identity.headers(uuid7(), ROLE),
    )

    route = contract(build_app(Settings()))["paths"][URL]["post"]
    answer = route["responses"]["400"]["content"]["application/problem+json"]
    listed = answer["schema"]["allOf"][1]["properties"]["code"]["enum"]
    assert response.status_code == 400
    assert response.json()["code"] == "common.BAD_REQUEST"
    assert "common.BAD_REQUEST" in listed


async def test_a_file_that_is_not_audio_is_415(client, identity):
    response = await post(client, identity, b"%PDF-1.7 not audio at all")

    assert response.status_code == 415
    assert response.json()["code"] == "asr.AUDIO_UNSUPPORTED"
    assert response.json()["error"]["code"] == "asr.AUDIO_UNSUPPORTED"


async def test_without_a_token_is_401_and_the_form_is_not_read(client):
    response = await client.post(
        URL,
        content=b"--broken\r\nnot a form at all",
        headers={"Content-Type": "multipart/form-data; boundary=broken"},
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["error"]["type"] == "authentication_error"


async def test_a_wrong_key_is_401(client, identity):
    headers = {"Authorization": f"Bearer {API_KEY}x"}

    response = await post(client, identity, SILENCE, headers=headers)

    assert response.status_code == 401


async def test_without_the_role_is_403(client, identity):
    response = await post(client, identity, SILENCE, "asr.read")

    assert response.status_code == 403
    assert response.json()["error"]["type"] == "permission_error"


async def answer(
    identity: Identity, body: bytes, stream: bool = False, **app_changes: Any
) -> httpx.Response:
    """An answer from an app with changes."""
    async with serving(app_for(**app_changes), identity) as client:
        return await post(client, identity, body, form={"stream": stream})


async def test_a_broken_wav_is_unreadable(identity):
    response = await answer(identity, BROKEN)

    assert response.status_code == 422
    assert response.json()["code"] == "asr.AUDIO_UNREADABLE"


async def test_a_record_over_the_limit_is_refused(identity):
    settings = quiet_settings(audio=Audio(max_seconds=1))

    response = await answer(
        identity, wav(np.zeros(32_000, np.float32)), settings=settings
    )

    assert response.status_code == 413
    assert response.json()["code"] == "asr.AUDIO_TOO_LONG"
    assert response.json()["params"] == {"maxSeconds": "1"}


async def test_a_lost_card_is_503_and_another_instance_takes_the_request(identity):
    response = await answer(identity, SILENCE, engine=FakeEngine(bad=None))

    assert response.status_code == 503
    assert response.json()["code"] == "common.UNAVAILABLE"
    assert response.headers["Retry-After"] == "1"


async def test_a_stream_starts_at_once_and_its_deltas_make_the_text(identity):
    response = await answer(identity, wav(tiny.speech(75.0, seed=75)), stream=True)

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/event-stream; charset=utf-8"
    assert response.headers["X-Accel-Buffering"] == "no"
    assert response.text.startswith(": ping\n\n")
    *deltas, done = events(response)
    assert len(deltas) > 1
    assert {event["type"] for event in deltas} == {"transcript.text.delta"}
    assert done["type"] == "transcript.text.done"
    assert done["text"] == "".join(event["delta"] for event in deltas)
    assert done["usage"] == {"type": "duration", "seconds": 75.0}


@pytest.mark.parametrize("response_format", ["json", "text", "verbose_json"])
async def test_a_stream_is_the_same_in_every_format_it_takes(
    client, identity, response_format
):
    """LiteLLM asks for verbose_json when its client names no format."""
    response = await post(
        client,
        identity,
        SILENCE,
        language="kk",
        form={"stream": "true", "response_format": response_format},
    )

    assert events(response) == [
        {"type": "transcript.text.delta", "delta": "kk:1000"},
        {
            "type": "transcript.text.done",
            "text": "kk:1000",
            "usage": {"type": "duration", "seconds": 0.0625},
        },
    ]


async def test_pings_come_while_the_model_works(identity):
    class Slow:
        def language(self, requested):
            return "kk"

        def check_type(self, data):
            return None

        async def transcribe(
            self, data, language, *, words
        ) -> AsyncIterator[service.Event]:
            for _ in range(3):
                yield service.Waiting()
            yield service.Piece(0, "a")
            yield service.Finished("kk", Transcript(1.0, [Segment(0.0, 1.0, "a")]))

    app = app_for()
    async with serving(app, identity) as client:
        app.state.transcriber = Slow()
        response = await post(client, identity, SILENCE, stream=True)

    # One more at once: the answer starts before any work.
    assert response.text.startswith(": ping\n\n" * 4 + "data: ")
    assert [event["type"] for event in events(response)] == [
        "transcript.text.delta",
        "transcript.text.done",
    ]


async def test_a_failure_after_the_start_is_the_last_event(identity):
    response = await answer(identity, BROKEN, stream=True)

    last = events(response)[-1]
    assert response.status_code == 200
    assert last["type"] == "error"
    assert last["error"]["code"] == "asr.AUDIO_UNREADABLE"
    assert last["error"]["type"] == "invalid_request_error"
    assert last["problem"]["status"] == 422
    assert last["problem"]["requestId"]


async def test_a_piece_the_model_fails_on_ends_the_stream_without_details(
    identity, capsys
):
    engine = FakeEngine(bad=[1_000 / 16_000])

    response = await answer(identity, SILENCE, stream=True, engine=engine)

    last = events(response)[-1]
    assert last["error"]["code"] == "common.INTERNAL"
    assert last["error"]["type"] == "server_error"
    assert SECRET not in response.text
    out = capsys.readouterr().out
    assert "RuntimeError" in out
    assert SECRET not in out


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("record", "limit"),
    [
        pytest.param(wav(tiny.speech(20.0, seed=6)), 60, id="short"),
        pytest.param(wav(tiny.speech(45.0, seed=6)), 60, id="long"),
        pytest.param(wav(tiny.speech(45.0, seed=6)), 40, id="too-long"),
        pytest.param(b"fLaC" + bytes(1_000_000), 60, id="unreadable"),
    ],
)
async def test_a_request_leaves_no_sound_in_memory(identity, record, limit, stream):
    """An hour is 230 MB of sound. Held by a ring of references, it would stay after
    the answer until the garbage collector comes, and here it never does."""
    app = app_for(quiet_settings(audio=Audio(max_seconds=limit)))
    try:
        async with serving(app, identity) as client:
            # The first request also makes what the app keeps for good.
            await post(client, identity, record, form={"stream": stream})
            gc.collect()
            gc.disable()
            tracemalloc.start()
            await post(client, identity, record, form={"stream": stream})
        # The app is closed: its threads hold nothing any more.
        kept, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()

    assert kept < len(record) / 4
    assert peak > len(record)


async def test_a_client_that_leaves_a_stream_leaves_no_sound(identity):
    """The same for a client that went away while its record was cut."""
    early = Segmentation(fr_batch_size=1, vad_batch_size=1)
    app = app_for(quiet_settings(segmentation=early))
    record = wav(tiny.speech(180.0, seed=6))

    async def leave() -> None:
        steps = app.state.transcriber.transcribe(record, "kk")
        assert isinstance(await anext(steps), service.Piece)
        await steps.aclose()
        # What was cancelled has yet to end.
        await asyncio.sleep(0.2)

    try:
        async with serving(app, identity):
            await leave()
            gc.collect()
            gc.disable()
            tracemalloc.start()
            await leave()
        kept, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()

    assert kept < len(record) / 4
    assert peak > len(record)


def form_of(audio: bytes, **fields: str) -> httpx.Request:
    """The client's request, to be sent by hand: call() plays the server's side."""
    return httpx.Request(
        "POST",
        "http://asr.test" + URL,
        files={"file": ("record.wav", audio)},
        data={"model": "iris-asr", **fields},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )


async def call(app: FastAPI, form: httpx.Request, receive: Receive, send: Send) -> None:
    """One request as uvicorn gives it to the app."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": URL,
        "raw_path": URL.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(name.lower(), value) for name, value in form.headers.raw],
        "client": ("127.0.0.1", 1),
        "server": ("asr.test", 80),
    }
    await app(scope, receive, send)


async def test_a_client_that_leaves_closes_the_work_at_once(identity):
    """The stream is closed as soon as the client leaves."""
    closed = asyncio.Event()

    class Endless:
        def language(self, requested):
            return "auto"

        def check_type(self, data):
            return None

        async def transcribe(
            self, data, language, *, words
        ) -> AsyncIterator[service.Event]:
            try:
                while True:
                    yield service.Waiting()
                    await asyncio.sleep(0)
            finally:
                closed.set()

    sent: list[dict[str, Any]] = []
    form = form_of(SILENCE, stream="true")
    bodies = [form.read()]
    silence = asyncio.Event()

    async def receive():
        if bodies:
            return {"type": "http.request", "body": bodies.pop(), "more_body": False}
        await silence.wait()  # the client neither sends nor leaves: never set
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and len(sent) > 2:
            raise OSError("the client went away")

    app = app_for()
    async with serving(app, identity):
        app.state.transcriber = Endless()
        with pytest.raises(OSError, match="went away"):
            await call(app, form, receive, send)

    assert closed.is_set()


async def test_a_client_that_leaves_before_the_whole_answer_frees_the_card(
    identity, capsys
):
    """LiteLLM waits for the whole text. If it gave up, nobody needs the rest."""
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(
        stream=Stream(ping_seconds=0.02), segmentation=Segmentation(fr_batch_size=1)
    )
    app = app_for(settings, engine=engine)
    sent: list[dict[str, Any]] = []
    form = form_of(wav(tiny.speech(75.0, seed=75)))
    bodies = [form.read()]

    async def receive():
        if bodies:
            return {"type": "http.request", "body": bodies.pop(), "more_body": False}
        await engine.started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    async with asyncio.timeout(5), serving(app, identity) as client:
        await call(app, form, receive, send)
        on_their_way = len(engine.calls)
        engine.go.set()
        await post(client, identity, SILENCE)

    assert sent[0]["status"] == 499
    # The batches on their way are finished; no other batch of the record starts.
    assert 0 < on_their_way <= IN_FLIGHT
    assert [len(seconds) for _, seconds in engine.calls] == [1] * (on_their_way + 1)
    assert engine.calls[-1] == ("exact", [1_000 / 16_000])
    assert '"level": "error"' not in capsys.readouterr().out


async def test_a_client_that_leaves_while_it_sends_is_not_our_failure(identity, capsys):
    engine = FakeEngine()
    app = app_for(engine=engine)
    sent: list[dict[str, Any]] = []
    form = form_of(SILENCE)
    half = form.read()[: len(form.content) // 2]
    messages = [
        {"type": "http.disconnect"},
        {"type": "http.request", "body": half, "more_body": True},
    ]

    async def receive():
        return messages.pop()

    async def send(message):
        sent.append(message)

    async with serving(app, identity):
        await call(app, form, receive, send)

    assert sent[0]["status"] == 499
    assert engine.calls == []
    assert '"level": "error"' not in capsys.readouterr().out
