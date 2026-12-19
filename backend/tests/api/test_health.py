"""Probes: live needs a card that is not lost, ready needs a loaded model too."""

import asyncio

import httpx
import numpy as np
import pytest

from tests.apps import FakeEngine, app_for, serving
from tests.audio import wav


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


async def test_live_answers_before_the_model_loads():
    async with client_for(app_for()) as client:
        response = await client.get("/health/live")

    assert response.status_code == 204


async def test_ready_when_the_model_is_loaded(client):
    response = await client.get("/health/ready")

    assert response.status_code == 204


async def test_not_ready_before_the_model_loads():
    async with client_for(app_for()) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["code"] == "common.UNAVAILABLE"


async def test_not_ready_once_the_service_stops(identity):
    app = app_for()
    async with serving(app, identity):
        pass

    async with client_for(app) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503


@pytest.mark.parametrize("probe", ["live", "ready"])
async def test_a_lost_card_fails_both_probes_so_the_pod_starts_again(identity, probe):
    app = app_for(engine=FakeEngine(bad=None))
    async with serving(app, identity) as client:
        before = await client.get(f"/health/{probe}")
        queued = await app.state.transcriber.intake.take(
            wav(np.zeros(16_000, np.float32)), "kk"
        )
        await asyncio.wait(queued.texts)
        after = await client.get(f"/health/{probe}")

    assert before.status_code == 204
    assert after.status_code == 503


async def test_metrics_are_not_on_the_main_port():
    async with client_for(app_for()) as client:
        response = await client.get("/metrics")

    assert response.status_code == 404
