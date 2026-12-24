"""Telemetry: one JSON line per request, shared metric names, no personal data."""

import errno
import json
import logging
import time

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from prometheus_client import REGISTRY

from asr.api import observability
from asr.api.observability import (
    WithoutPersonalData,
    mask_personal_data,
    setup_observability,
)
from tests.apps import app_for

ASR = "/api/asr/v1/audio/transcriptions"
REQUESTS = "http_server_request_duration_seconds_count"


def client_for(app):
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def request_lines(out):
    lines = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    return [line for line in lines if line.get("event") == "request"]


def count(route, status, method="GET"):
    labels = {
        "http_request_method": method,
        "http_route": route,
        "http_response_status_code": status,
    }
    return REGISTRY.get_sample_value(REQUESTS, labels) or 0


async def test_a_request_writes_one_line_with_its_ids(capsys):
    app = app_for()
    async with app.router.lifespan_context(app), client_for(app) as client:
        response = await client.post(ASR)

    (line,) = request_lines(capsys.readouterr().out)
    assert line["route"] == ASR
    assert line["status"] == 401
    assert line["request_id"] == response.headers["X-Request-ID"]
    assert len(line["trace_id"]) == 32


async def test_an_error_is_logged_by_its_type_not_its_text(capsys):
    app = app_for()

    async def broken() -> None:
        raise RuntimeError("card 4400 4300 0000 0000")

    app.add_api_route("/broken", broken)
    async with client_for(app) as client:
        await client.get("/broken")

    out = capsys.readouterr().out
    (line,) = request_lines(out)
    assert line["status"] == 500
    assert line["error_type"] == "RuntimeError"
    assert "4400" not in out


async def test_requests_are_counted_under_the_shared_names():
    before = count(ASR, "401", "POST")
    app = app_for()

    async with app.router.lifespan_context(app), client_for(app) as client:
        await client.post(ASR)

    assert count(ASR, "401", "POST") == before + 1


async def test_probes_are_counted_but_not_logged(capsys):
    before = count("/health/live", "204")

    async with client_for(app_for()) as client:
        await client.get("/health/live")

    assert count("/health/live", "204") == before + 1
    assert request_lines(capsys.readouterr().out) == []


def test_uvicorn_access_lines_stay_silent(capsys):
    app_for()

    logging.getLogger("uvicorn.access").info('"GET /asr?email=person@mail.kz"')

    assert "person@mail.kz" not in capsys.readouterr().out


def test_personal_data_is_masked_in_any_text():
    masked = mask_personal_data("IIN 900101300123, mail person@mail.kz")

    assert masked == "IIN [iin], mail [email]"


def test_a_forged_path_is_masked_in_one_pass():
    """Open repeats would try each start against the rest: minutes for 100 KB."""
    path = "/" + "a" * 100_000 + "@"

    started = time.perf_counter()
    masked = mask_personal_data(path)

    assert time.perf_counter() - started < 2
    assert masked == path


def test_a_long_span_attribute_is_replaced_whole():
    class Kept(SpanExporter):
        def __init__(self) -> None:
            self.spans: list[ReadableSpan] = []

        def export(self, spans):
            self.spans.extend(spans)
            return SpanExportResult.SUCCESS

    kept = Kept()
    attributes = {"url.path": "/" + "a" * 2_000 + "@mail.kz", "note": "a@mail.kz"}

    WithoutPersonalData(kept).export([ReadableSpan("GET", attributes=attributes)])

    assert kept.spans[0].attributes == {"url.path": "[too long]", "note": "[email]"}


def test_a_stand_without_a_collector_does_not_start():
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_ENDPOINT"):
        setup_observability(
            FastAPI(),
            service_name="asr",
            service_version="0",
            environment="production",
            otlp_endpoint=None,
            metrics=None,
        )


def test_processes_of_one_machine_serve_metrics_on_ports_of_their_own(monkeypatch):
    """Replicas of a Ray cluster share a machine and its environment (cluster.py)."""
    taken = {9464}

    def start(port, addr):
        if port in taken:
            raise OSError(errno.EADDRINUSE, "taken")
        taken.add(port)

    monkeypatch.setattr(observability, "start_http_server", start)

    observability._serve_metrics("127.0.0.1", range(9464, 9466))
    assert taken == {9464, 9465}

    # Without /metrics a replica would run unseen.
    with pytest.raises(OSError, match="taken"):
        observability._serve_metrics("127.0.0.1", range(9464, 9466))


def test_an_address_that_cannot_be_taken_stops_the_start(monkeypatch):
    tried = []

    def start(port, addr):
        tried.append(port)
        raise OSError(errno.EADDRNOTAVAIL, "no such address")

    monkeypatch.setattr(observability, "start_http_server", start)

    with pytest.raises(OSError, match="no such address"):
        observability._serve_metrics("192.0.2.15", range(9464, 9466))
    assert tried == [9464]
