"""Shared fixtures: no network, a fake identity, the tiny model on disk."""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from tests import tiny
from tests.apps import app_for, serving
from tests.identity import Identity

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reaches the real network fails: pass httpx.MockTransport instead."""

    async def refuse(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        message = f"network in a test: {request.method} {request.url}"
        raise RuntimeError(message)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)


@pytest.fixture
def identity() -> Identity:
    return Identity()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny model in the Hugging Face layout, once per run."""
    return tiny.save(tmp_path_factory.mktemp("model") / "tiny")


@pytest.fixture
async def client(identity) -> AsyncIterator[httpx.AsyncClient]:
    """The app with a fake engine; keys from the fake identity."""
    async with serving(app_for(), identity) as client:
        yield client
