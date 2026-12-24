"""On a Ray cluster a replica is the service itself, on one card (ADR 0025)."""

from contextlib import asynccontextmanager
from importlib.metadata import version
from inspect import signature
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from ray.serve.config import AutoscalingConfig, AutoscalingContext
from ray.serve.schema import ServeDeploySchema

from asr import cluster
from asr.inference.batching import ModelLost
from asr.settings import Settings
from tests.conftest import ROOT

DEPLOY = ROOT.parent / "deploy" / "ray"


def service(transcriber):
    replica = cluster.Service()
    replica.app = FastAPI()
    replica.app.state.transcriber = transcriber
    return replica


def cards(application):
    return application._bound_deployment.ray_actor_options["num_gpus"]


def test_a_replica_takes_a_card_and_refuses_before_ray_does():
    """Ray would refuse in a form of its own, not in the service's."""
    ours = Settings().limits
    deployment = cluster.app._bound_deployment

    assert (cards(cluster.app), cards(cluster.cpu_app)) == (1, 0)
    assert deployment.max_ongoing_requests > ours.max_concurrent_requests
    assert deployment.max_queued_requests == ours.max_concurrent_requests


def test_a_replica_without_a_card_has_time_to_finish_a_long_record():
    stops = [
        application._bound_deployment._deployment_config.graceful_shutdown_timeout_s
        for application in (cluster.app, cluster.cpu_app)
    ]

    assert stops == [20, 600]


@pytest.mark.parametrize(
    ("build", "device"), [(cluster.on_card, "cuda"), (cluster.on_cpu, "cpu")]
)
def test_a_replica_is_the_service_with_a_metrics_port_of_its_own(
    monkeypatch, build, device
):
    built: list[Settings] = []

    def create_app(settings):
        built.append(settings)
        return FastAPI()

    monkeypatch.setattr(cluster, "create_app", create_app)

    build()

    (settings,) = built
    assert settings.model.device == device
    assert settings.telemetry.metrics_ports > 1


async def test_ray_gets_the_answer_of_a_failed_request_but_not_its_error(monkeypatch):
    """Ray logs the error it gets with its text, and the text may hold personal data."""
    said = "what a client said"
    app = FastAPI()

    @app.get("/")
    async def fail():
        raise ValueError(said)

    transport = ASGITransport(app)
    async with AsyncClient(transport=transport, base_url="http://ray") as client:
        with pytest.raises(ValueError, match=said):
            await client.get("/")
        app.middleware_stack = None
        monkeypatch.setattr(cluster, "create_app", lambda settings: app)

        cluster.on_card()

        assert (await client.get("/")).status_code == 500


async def test_ray_learns_that_a_replica_did_not_start(monkeypatch):
    @asynccontextmanager
    async def broken(app):
        service(SimpleNamespace(lost=True)).check_health()
        yield

    app = FastAPI(lifespan=broken)
    monkeypatch.setattr(cluster, "create_app", lambda settings: app)
    sent = []

    async def receive():
        return {"type": "lifespan.startup"}

    async def send(message):
        sent.append(message["type"])

    with pytest.raises(ModelLost):
        await cluster.on_card()({"type": "lifespan"}, receive, send)

    assert sent == ["lifespan.startup.failed"]


def test_ray_replaces_a_replica_that_lost_its_card():
    service(SimpleNamespace(lost=False)).check_health()
    # Ray asks before the model is loaded, too.
    service(None).check_health()

    with pytest.raises(ModelLost):
        service(SimpleNamespace(lost=True)).check_health()


@pytest.mark.parametrize(
    ("filled", "requests", "needed"),
    [
        # Short records: Ray's own count decides.
        ({"one": 0.1}, 750, 3),
        # Four long ones fill two queues to the top.
        ({"one": 1.0, "other": 1.0}, 4, 4),
        ({}, 0, 0),
    ],
)
def test_replicas_come_for_requests_and_for_audio(filled, requests, needed):
    known: dict[str, Any] = dict.fromkeys(signature(AutoscalingContext).parameters)
    known["aggregated_metrics"] = {cluster.FILLED: filled} if filled else None
    known["total_num_requests"] = requests
    known["config"] = AutoscalingConfig(target_ongoing_requests=250)

    assert cluster.replicas_needed(AutoscalingContext(**known)) == (needed, {})


def test_a_replica_says_how_full_its_queue_is():
    busy = service(SimpleNamespace(filled=0.75)).record_autoscaling_stats()
    loading = service(None).record_autoscaling_stats()

    assert (busy[cluster.FILLED], loading[cluster.FILLED]) == (0.75, 0)


def documents(name):
    return list(yaml.safe_load_all((DEPLOY / name).read_text(encoding="utf-8")))


def test_the_config_deploys_what_the_code_has():
    """Ray takes the file as it is, and its names are those of the code."""
    (config,) = documents("serve.yaml")

    (application,) = ServeDeploySchema.model_validate(config).applications

    module, name = application.import_path.split(":")
    assert module == cluster.__name__
    (deployment,) = application.deployments
    assert deployment.name == getattr(cluster, name)._bound_deployment.name
    scaling = AutoscalingConfig.model_validate(deployment.autoscaling_config)
    assert scaling.policy.policy_function == "asr.cluster:replicas_needed"
    limits = Settings().limits
    assert scaling.target_ongoing_requests == limits.max_concurrent_requests / 2


def test_kubernetes_gets_the_same_application():
    (config,) = documents("serve.yaml")
    _, service = documents("rayservice.example.yaml")

    ours, nodes = service["spec"]["serveConfigV2"], service["spec"]["rayClusterConfig"]

    assert yaml.safe_load(ours) == config
    assert nodes["rayVersion"] == version("ray")
    # A pod has one card, so there are as many pods as replicas.
    scaling = config["applications"][0]["deployments"][0]["autoscaling_config"]
    (group,) = nodes["workerGroupSpecs"]
    assert group["minReplicas"] == scaling["min_replicas"]
    assert group["maxReplicas"] == scaling["max_replicas"]
