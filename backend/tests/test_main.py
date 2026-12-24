"""The assembled app: a fresh contract, closed docs, a rule on every route, engine."""

import json
import resource

import httpx
import yaml
from starlette.formparsers import MultiPartParser

from asr import main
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


async def test_the_service_takes_all_the_open_files_it_is_allowed(monkeypatch):
    """A container may start with 1,024 of them, and an idle connection is one."""
    taken: dict[int, tuple[int, int]] = {}
    monkeypatch.setattr(resource, "getrlimit", lambda _: (1_024, 524_288))
    monkeypatch.setattr(resource, "setrlimit", taken.__setitem__)
    app = app_for()

    async with app.router.lifespan_context(app):
        assert taken[resource.RLIMIT_NOFILE] == (524_288, 524_288)


async def test_docs_and_contract_are_not_served():
    app = app_for()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        docs = await client.get("/docs")
        document = await client.get("/openapi.json")

    assert docs.status_code == 404
    assert document.status_code == 404


def test_a_machine_without_a_card_is_named_not_guessed(monkeypatch):
    """The service never moves to the CPU by itself."""
    built: list[Settings] = []
    monkeypatch.setattr(main, "create_app", built.append)

    main.create_cpu_app()

    assert [settings.model.device for settings in built] == ["cpu"]
    assert Settings().model.device == "cuda"


def command_of_the_image() -> list[str]:
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    command: list[str] = json.loads(lines[-1].removeprefix("CMD "))
    return command


def test_the_service_never_closes_an_idle_connection_before_the_gateway():
    """LiteLLM sends the next request on a connection it keeps: closed at that moment,
    the request is lost. Its longest default is 120 s."""
    image = command_of_the_image()
    ray = yaml.safe_load((ROOT.parent / "deploy" / "ray" / "serve.yaml").read_text())

    seconds = int(image[image.index("--timeout-keep-alive") + 1])

    assert seconds > 120
    assert ray["http_options"]["keep_alive_timeout_s"] == seconds


def test_the_stand_without_a_card_starts_as_the_image_does():
    """compose.cpu.yaml repeats the command of the image with another application and
    with more time to stop: a long record takes a CPU minutes."""
    image = command_of_the_image()
    stand = (ROOT.parent / "deploy" / "compose.cpu.yaml").read_text()
    # The tag is Compose's own: it drops what compose.yaml says.
    service = yaml.safe_load(stand.replace("!reset", ""))["services"]["asr"]

    assert image[1] == "asr.main:create_app"
    assert image[-2:] == ["--timeout-graceful-shutdown", "20"]
    ours = [image[0], "asr.main:create_cpu_app", *image[2:-1], "600"]
    assert service["command"] == ours
    # Docker waits for uvicorn.
    assert service["stop_grace_period"] == "610s"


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
