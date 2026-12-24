"""The service on a Ray cluster: a replica is the whole service on a card (ADR 0025).

  serve deploy deploy/ray/serve.yaml

Ray Serve keeps as many replicas as that file allows, gives each a card, sends a request
to the least busy one, and replaces one that has lost its card. Inside a replica nothing
is new: the application of main.py with its own queue and batches.
"""

from collections.abc import Callable
from typing import Any, cast

from fastapi import FastAPI
from ray import serve
from ray.serve import Application
from ray.serve.config import (
    AutoscalingConfig,
    AutoscalingContext,
    BackpressureConfig,
)
from starlette.types import ASGIApp, Receive, Scope, Send

from asr.inference.batching import ModelLost
from asr.main import create_app
from asr.settings import ON_CPU, Settings, Telemetry

# Replicas of one machine take a port of /metrics each, from 9464 on.
SHARED = Telemetry(metrics_ports=16)
# CPU threads of a replica: ffmpeg, the event loop, and those that feed the card.
THREADS = 4
# What a replica tells replicas_needed().
FILLED = "filled"


class Service:
    """What Ray asks of a replica besides its requests."""

    # serve.ingress puts it here: the application, already started.
    app: FastAPI

    def check_health(self) -> None:
        """Ray replaces a replica whose check fails: only a new process gets a lost card
        back (ADR 0013)."""
        transcriber = self.app.state.transcriber
        if transcriber is not None and transcriber.lost:
            raise ModelLost

    def record_autoscaling_stats(self) -> dict[str, float]:
        transcriber = self.app.state.transcriber
        return {FILLED: 0.0 if transcriber is None else transcriber.filled}


def replicas_needed(context: AutoscalingContext) -> tuple[float, dict[str, Any]]:
    """Ray counts requests, but a long record is as much work as hundreds of short ones:
    here the audio that waits counts too. The queues stay half empty, because a new
    replica takes minutes to start. serve.yaml sets the bounds and the delays."""
    filled = (context.aggregated_metrics or {}).get(FILLED, {})
    by_audio = 2 * sum(filled.values())
    config = cast(AutoscalingConfig, context.config)
    by_requests = context.total_num_requests / config.get_target_ongoing_requests()
    return max(by_audio, by_requests), {}


class ErrorsStayInside:
    """The outermost layer. Starlette answers 500 and raises the error once more, for
    the server to log. RequestTelemetry has logged it already, without its text: there
    may be personal data in it, and Ray would show it in its files and its dashboard."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        except Exception:
            if scope["type"] != "http":
                raise


def on_card() -> FastAPI:
    """Ray calls it in each replica: the model loads there, before the first request."""
    return _replica(Settings())


def on_cpu() -> FastAPI:
    """The same for a machine without a card (ADR 0024)."""
    return _replica(ON_CPU)


def _replica(settings: Settings) -> FastAPI:
    app = create_app(settings.model_copy(update={"telemetry": SHARED}))
    app.middleware_stack = ErrorsStayInside(app.build_middleware_stack())
    return app


def _application(
    build: Callable[[], FastAPI], *, cards: int, stop_seconds: float
) -> Application:
    limits = Settings().limits
    deployment = serve.deployment(
        name="asr",
        # Ray's own default is 5: too few to fill a batch. One more than the service
        # takes, so that it is the service that refuses, in its own form of an error.
        max_ongoing_requests=limits.max_concurrent_requests + 1,
        # While no replica is up, requests wait in the memory of Ray's proxy.
        max_queued_requests=limits.max_concurrent_requests,
        backpressure_config=BackpressureConfig(
            retry_after_s=limits.retry_after_seconds
        ),
        ray_actor_options={"num_gpus": cards, "num_cpus": THREADS},
        graceful_shutdown_timeout_s=stop_seconds,
    )
    return deployment(serve.ingress(build)(Service)).bind()


# What serve.yaml names as import_path: asr.cluster:app, or asr.cluster:cpu_app. A
# replica that stops finishes what it has: 3 hours of audio take a card seconds and a
# CPU minutes.
app = _application(on_card, cards=1, stop_seconds=20)
cpu_app = _application(on_cpu, cards=0, stop_seconds=600)
