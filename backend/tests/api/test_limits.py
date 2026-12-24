"""Process limits: 413 for a big body, 503 with Retry-After for a full process, and a
body that waits unread while the others fill the memory."""

import asyncio
from collections.abc import AsyncIterator
from uuid import uuid7

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from asr.settings import Limits
from tests.apps import app_for, quiet_settings, serving

URL = "/api/asr/v1/audio/transcriptions"


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


class Held:
    """POST /held reads its body and answers only once the test lets it."""

    def __init__(self, app: FastAPI) -> None:
        self.inside, self.go = asyncio.Event(), asyncio.Event()
        app.add_api_route("/held", self.answer, methods=["POST"])

    async def answer(self, request: Request) -> None:
        await request.body()
        self.inside.set()
        await self.go.wait()


async def test_a_declared_big_body_is_413_before_it_is_read():
    app = app_for(quiet_settings(limits=Limits(max_body_bytes=1024)))

    async with client_for(app) as client:
        response = await client.post(URL, content=b"x" * 2048)

    assert response.status_code == 413
    assert response.json()["code"] == "common.CONTENT_TOO_LARGE"


async def test_a_streamed_big_body_is_413_while_it_is_read(identity):
    app = app_for(quiet_settings(limits=Limits(max_body_bytes=1024)))
    form = httpx.Request(
        "POST",
        "http://test",
        files={"file": ("record.wav", b"x" * 2048)},
        data={"model": "iris-asr"},
    )
    body = form.read()

    async def chunks():
        for start in range(0, len(body), 512):
            yield body[start : start + 512]

    upload = chunks()
    headers = identity.headers(uuid7(), "asr.transcribe")
    headers["Content-Type"] = form.headers["Content-Type"]
    async with serving(app, identity) as client:
        response = await client.post(URL, content=upload, headers=headers)
    # The service stopped reading it, and httpx never closes what is left.
    await upload.aclose()

    assert response.status_code == 413
    assert response.json()["code"] == "common.CONTENT_TOO_LARGE"


async def test_a_full_process_answers_503_with_retry_after():
    app = app_for(quiet_settings(limits=Limits(max_concurrent_requests=1)))
    held = Held(app)

    async with asyncio.timeout(5), client_for(app) as client:
        first = asyncio.create_task(client.post("/held"))
        await held.inside.wait()
        second = await client.post("/held")
        held.go.set()
        assert (await first).status_code == 200

    assert second.status_code == 503
    assert second.headers["Retry-After"] == "1"
    assert second.json()["code"] == "common.OVERLOADED"


async def test_probes_pass_a_full_process():
    limits = Limits(
        max_body_bytes=1024, max_bodies_bytes=1024, max_concurrent_requests=1
    )
    app = app_for(quiet_settings(limits=limits))
    held = Held(app)

    async with asyncio.timeout(5), client_for(app) as client:
        first = asyncio.create_task(client.post("/held", content=b"x" * 1024))
        await held.inside.wait()
        probe = await client.get("/health/live")
        held.go.set()
        await first

    assert probe.status_code == 204


async def chunks_of(size: int) -> AsyncIterator[bytes]:
    """A body sent in chunks: its size is not declared."""
    yield b"x" * size


@pytest.mark.parametrize("declared", [True, False])
async def test_a_body_waits_unread_while_the_others_fill_the_memory(declared):
    """A body of unknown size takes the room of the largest."""
    limits = Limits(max_body_bytes=1024, max_bodies_bytes=1500)
    app = app_for(quiet_settings(limits=limits))
    held, read = Held(app), asyncio.Event()

    async def quick(request: Request) -> None:
        await request.body()

    async def watched() -> AsyncIterator[bytes]:
        read.set()
        yield b"x" * 600

    app.add_api_route("/quick", quick, methods=["POST"])
    async with asyncio.timeout(5), client_for(app) as client:
        body = b"x" * 1000 if declared else chunks_of(10)
        first = asyncio.create_task(client.post("/held", content=body))
        await held.inside.wait()
        second = asyncio.create_task(
            client.post("/quick", content=watched(), headers={"Content-Length": "600"})
        )
        await asyncio.wait({second}, timeout=0.05)
        assert not read.is_set()
        # A small one has room beside the first, though it came after the second.
        third = await client.post("/quick", content=b"x" * 400)
        assert third.status_code == 200

        held.go.set()
        assert (await first).status_code == 200
        assert (await second).status_code == 200

    assert read.is_set()


async def test_a_body_that_stops_halfway_gives_its_room_back():
    """A gateway that died says nothing: its connection stays, and so would the room."""
    limits = Limits(max_body_bytes=1024, max_bodies_bytes=1024, body_pause_seconds=0.05)
    app = app_for(quiet_settings(limits=limits))

    async def reads(request: Request) -> None:
        await request.body()

    async def half() -> AsyncIterator[bytes]:
        yield b"x" * 512
        await asyncio.Event().wait()

    app.add_api_route("/reads", reads, methods=["POST"])
    async with asyncio.timeout(5), client_for(app) as client:
        stopped = await client.post(
            "/reads", content=half(), headers={"Content-Length": "1024"}
        )
        whole = await client.post("/reads", content=b"x" * 1024)

    assert stopped.status_code == 408
    assert stopped.json()["code"] == "common.REQUEST_TIMEOUT"
    # The rest of the body would come as the next request.
    assert stopped.headers["Connection"] == "close"
    assert whole.status_code == 200


async def test_an_answer_may_take_longer_than_a_pause_of_the_body():
    """The wait after the body is for the client to leave: it has no end."""
    app = app_for(quiet_settings(limits=Limits(body_pause_seconds=0.02)))

    async def slow(request: Request) -> str:
        await request.body()
        try:
            async with asyncio.timeout(0.1):
                return str(await request.receive())
        except TimeoutError:
            return "still there"

    app.add_api_route("/slow", slow, methods=["POST"])
    async with asyncio.timeout(5), client_for(app) as client:
        answer = await client.post("/slow", content=b"x")

    assert answer.json() == "still there"


async def test_a_refusal_does_not_wait_for_room(identity):
    limits = Limits(max_body_bytes=1024, max_bodies_bytes=1024)
    app = app_for(quiet_settings(limits=limits))
    held = Held(app)

    async with asyncio.timeout(5), serving(app, identity) as client:
        first = asyncio.create_task(client.post("/held", content=b"x" * 1024))
        await held.inside.wait()
        refused = await client.post(URL, content=b"x" * 1024)
        held.go.set()
        await first

    assert refused.status_code == 401


async def test_the_room_of_a_failed_request_is_free_again():
    limits = Limits(max_body_bytes=1024, max_bodies_bytes=1024)
    app = app_for(quiet_settings(limits=limits))

    async def fails(request: Request) -> None:
        await request.body()
        raise HTTPException(400)

    app.add_api_route("/fails", fails, methods=["POST"])
    async with asyncio.timeout(5), client_for(app) as client:
        answers = [await client.post("/fails", content=b"x" * 1024) for _ in range(2)]

    assert [answer.status_code for answer in answers] == [400, 400]
