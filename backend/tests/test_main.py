"""The assembled app: a fresh contract, closed docs, a rule on every route, engine."""

import resource

import httpx
from starlette.formparsers import MultiPartParser

from asr.api import observability
from asr.api.problems import contract
from asr.main import build_app, create_app, openapi_json
from asr.settings import Batching, Model, Segmentation, Settings, Telemetry
from tests import tiny
from tests.apps import API_KEY, app_for, environment, quiet_settings, serving
from tests.audio import wav
from tests.conftest import ROOT


def test_openapi_json_in_git_is_fresh():
    committed = (ROOT / "openapi.json").read_text()

    assert committed == openapi_json(), "Run: uv run python -m asr.main > openapi.json"


def test_every_route_names_its_roles_and_error_codes():
    paths = contract(build_app(Settings()))["paths"]

    for operations in paths.values():
        for operation in operations.values():
            assert operation["security"]
            assert "400" in operation["responses"]
            assert "default" in operation["responses"]


def test_openais_form_answers_and_events_are_in_the_contract():
    document = contract(build_app(Settings()))
    operation = document["paths"]["/api/asr/v1/audio/transcriptions"]["post"]
    answer = operation["responses"]["200"]["content"]
    form = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    data = answer["text/event-stream"]["itemSchema"]["properties"]["data"]

    assert form == {"$ref": "#/components/schemas/TranscriptionForm"}
    assert set(answer) == {
        "application/json",
        "text/plain",
        "text/vtt",
        "text/event-stream",
    }
    assert data["contentMediaType"] == "application/json"
    assert data["contentSchema"]["discriminator"] == {"propertyName": "type"}
    assert "x-components" not in operation
    assert {
        "TranscriptionForm",
        "Transcription",
        "VerboseTranscription",
        "TextDelta",
        "TextDone",
        "Failure",
        "Problem",
        "OpenAIError",
    } <= set(document["components"]["schemas"])


def test_uploads_stay_in_memory_up_to_the_body_limit():
    settings = Settings()

    build_app(settings)

    assert MultiPartParser.spool_max_size >= settings.limits.max_body_bytes


def test_metrics_listen_where_the_environment_says(monkeypatch):
    started = []
    monkeypatch.setattr(
        observability,
        "start_http_server",
        lambda port, addr: started.append((addr, port)),
    )
    monkeypatch.setenv("OTEL_EXPORTER_PROMETHEUS_HOST", "192.0.2.15")
    monkeypatch.setenv("OTEL_EXPORTER_PROMETHEUS_PORT", "9465")

    create_app(Settings(telemetry=Telemetry(trace_sample_ratio=0)), environment())

    assert started == [("192.0.2.15", 9465)]


async def test_a_crash_of_the_service_writes_no_core_file():
    app = app_for()

    async with app.router.lifespan_context(app):
        assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)


async def test_docs_and_contract_are_not_served():
    app = app_for()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        docs = await client.get("/docs")
        document = await client.get("/openapi.json")

    assert docs.status_code == 404
    assert document.status_code == 404


async def test_the_service_opens_the_model_of_its_folder(model_dir, identity):
    """The real engine behind the real door, on the tiny model."""
    settings = quiet_settings(
        model=Model(device="cpu"),
        segmentation=Segmentation(fr_batch_size=1),
        batching=Batching(max_batch_seconds=30),
    )
    app = create_app(settings, environment(model_dir))

    async with serving(app, identity) as client:
        response = await client.post(
            "/api/asr/v1/audio/transcriptions",
            files={"file": ("record.wav", wav(tiny.speech(2.0)))},
            data={"model": "iris-asr", "language": "kk"},
            headers={"Authorization": f"Bearer {API_KEY}"},
        )

    assert response.status_code == 200
    assert response.json()["text"]
