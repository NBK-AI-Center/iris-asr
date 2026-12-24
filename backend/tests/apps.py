"""Apps for tests: no metrics server, no traces kept, no network, a fake engine."""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Collection
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import torch
from fastapi import FastAPI
from pydantic import SecretStr

from asr.api.auth import Gate
from asr.inference.engine import Chunk, Draft, OpenedModel, Own
from asr.inference.loader import ModelInfo
from asr.inference.transcript import Said, Word
from asr.main import create_app
from asr.settings import Environment, Settings, Telemetry
from tests import tiny
from tests.identity import ISSUER, JWKS_URL, Identity

# Any folder passes the settings check; the fake engine reads nothing from it.
FOLDER = Path(__file__).parent
# The model gateway's key in tests: as long as a real one must be.
API_KEY = "litellm-test-key-0123456789abcdefghijkl"
# The text of an error may hold anything: no answer and no log may repeat it.
SECRET = "4400 4300 0000 0000"
INFO = ModelInfo(
    weights_sha256="0" * 64,
    gigaam_commit="323ca6982c2238f9a7dd728e769dce09e1bcb908",
    heads=("e2e",),
    languages=tuple(tiny.LANGUAGES),
)
_VAD = tiny.vad()


def quiet_settings(**changes: Any) -> Settings:
    """One metrics port per process, so tests run none; no trace is kept."""
    defaults = {"telemetry": Telemetry(serve_metrics=False, trace_sample_ratio=0)}
    return Settings(**(defaults | changes))


def environment(folder: Path = FOLDER, **changes: Any) -> Environment:
    values: dict[str, Any] = {
        "jwks_url": JWKS_URL,
        "token_issuer": ISSUER,
        "model_path": folder,
    }
    return Environment(**(values | changes))


@dataclass(frozen=True, slots=True)
class Close(Own):
    """A batch the fake engine leaves to gigaam's own search."""

    chunks: list[Chunk]

    @classmethod
    def of(cls, chunks: list[Chunk]) -> Close:
        sizes = [chunk.samples.size for chunk in chunks]
        words = [chunk.words for chunk in chunks]
        return cls(partial(torch.empty, 0), torch.tensor(sizes), sizes, words, chunks)


class FakeEngine:
    """Texts that say which piece they belong to: its language and its length. Each
    text is one word, said from 0.25 s to 0.5 s of its piece, if its words are timed.

    doubts: lengths whose text is not sure in a shared batch. close: lengths that leave
    gigaam's own batch to gigaam's own search. holds: kinds of calls that wait until the
    test sets go. bad: lengths the model fails on; None: on all.
    """

    def __init__(
        self,
        *,
        doubts: Collection[float] = (),
        close: Collection[float] = (),
        holds: Collection[str] = (),
        bad: Collection[float] | None = (),
    ) -> None:
        self.doubts, self.close, self.holds, self.bad = doubts, close, holds, bad
        self.calls: list[tuple[str, list[float]]] = []
        # Whether each piece the model got had its words timed.
        self.timed: list[bool] = []
        self.started = asyncio.Event()
        self.go = asyncio.Event()

    def text(self, kind: str, chunk: Chunk) -> str:
        return f"{chunk.language}:{chunk.samples.size}"

    async def shared(self, chunks: list[Chunk]) -> list[Draft]:
        said = await self._call("shared", chunks)
        return [
            Draft(item, sure=chunk.seconds not in self.doubts)
            for chunk, item in zip(chunks, said, strict=True)
        ]

    async def exact(self, chunks: list[Chunk]) -> list[Said] | Own:
        said = await self._call("exact", chunks)
        if any(chunk.seconds in self.close for chunk in chunks):
            return Close.of(chunks)
        return said

    async def settle(self, own: Own) -> list[Said]:
        assert isinstance(own, Close)
        return await self._call("gigaam", own.chunks)

    async def alone(self, chunks: list[Chunk]) -> list[Said]:
        return await self._call("alone", chunks)

    async def _call(self, kind: str, chunks: list[Chunk]) -> list[Said]:
        self.calls.append((kind, [chunk.seconds for chunk in chunks]))
        self.timed += [chunk.words for chunk in chunks]
        if kind in self.holds:
            self.started.set()
            await self.go.wait()
        if self.bad is None or any(chunk.seconds in self.bad for chunk in chunks):
            raise RuntimeError(f"the card is gone, and {SECRET} with it")
        said = []
        for chunk in chunks:
            text = self.text(kind, chunk)
            words = (Word(text, 0.25, 0.5),) if chunk.words else ()
            said.append(Said(text, words))
        return said


class HeldThreads(ThreadPoolExecutor):
    """A thread that works only once the test lets it go: a long ffmpeg or VAD."""

    def __init__(self) -> None:
        super().__init__(1)
        self.started = asyncio.Event()
        self.go = threading.Event()
        self.given = 0

    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        self.given += 1
        self.started.set()

        def held() -> T:
            self.go.wait()
            return fn(*args, **kwargs)

        return super().submit(held)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self.go.set()
        super().shutdown(wait, cancel_futures=cancel_futures)


def opened(engine: FakeEngine | None = None) -> OpenedModel:
    return OpenedModel("fake", engine or FakeEngine(), _VAD, INFO)


def opener(
    model: OpenedModel,
) -> Callable[..., AbstractAsyncContextManager[OpenedModel]]:
    def open_fake(*_: object) -> AbstractAsyncContextManager[OpenedModel]:
        return nullcontext(model)

    return open_fake


def app_for(
    settings: Settings | None = None, *, engine: FakeEngine | None = None
) -> FastAPI:
    app = create_app(settings or quiet_settings(), environment())
    app.state.opener = opener(opened(engine))
    return app


@asynccontextmanager
async def serving(
    app: FastAPI, identity: Identity, key: str | None = API_KEY
) -> AsyncIterator[httpx.AsyncClient]:
    """The app started by its lifespan; tokens are checked with the fake identity's
    keys, and the model gateway's key opens the door too."""
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(identity.serve)) as keys,
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://asr.test"
        ) as client,
    ):
        app.state.gate = Gate(identity.verifier(keys), SecretStr(key) if key else None)
        yield client
