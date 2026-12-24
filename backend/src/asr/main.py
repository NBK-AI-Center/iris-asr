"""Build the application: settings, limits, error handlers, routes, the model.

Run:      uvicorn asr.main:create_app --factory
No card:  uvicorn asr.main:create_cpu_app --factory
Contract: python -m asr.main > openapi.json

One process per GPU. lifespan loads the model and warms it up before uvicorn opens
its port; Kubernetes waits with a startupProbe (docs/deploy.md).
"""

import json
import resource
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import httpx
import structlog
from fastapi import FastAPI
from starlette.formparsers import MultiPartParser

from asr.api.auth import Gate, TokenVerifier, check_access_rules
from asr.api.headers import NoStore
from asr.api.health import router as health_router
from asr.api.limits import RequestLimits
from asr.api.observability import setup_observability
from asr.api.problems import contract, install_problem_handlers
from asr.api.v1.transcriptions.http import router as transcriptions_router
from asr.api.v1.transcriptions.service import Transcriber
from asr.inference.engine import OpenedModel, open_model
from asr.inference.intake import running
from asr.settings import ON_CPU, Environment, Settings

log = structlog.stdlib.get_logger("asr")

type Opener = Callable[[Path, Settings], AbstractAsyncContextManager[OpenedModel]]


def build_app(settings: Settings) -> FastAPI:
    """Routes, errors and limits: everything the contract shows. No environment."""
    app = FastAPI(
        title=settings.service_name,
        version="1",
        lifespan=lifespan,
        # No /docs and no /openapi.json: the contract is a file built by this module.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    # Uploads stay in memory up to the body limit: audio never touches the disk.
    MultiPartParser.spool_max_size = max(
        MultiPartParser.spool_max_size, settings.limits.max_body_bytes
    )
    install_problem_handlers(app)
    app.add_middleware(RequestLimits, limits=settings.limits)
    app.add_middleware(NoStore)
    # Routers by name: tools/atlas.py finds them so (docs/atlas/api.md).
    app.include_router(health_router)
    app.include_router(transcriptions_router)
    check_access_rules(app)
    return app


def create_app(
    settings: Settings | None = None, environment: Environment | None = None
) -> FastAPI:
    """Uvicorn calls this once per process. A wrong environment stops the start."""
    settings = settings or Settings()
    environment = environment or Environment()
    app = build_app(settings)
    app.state.environment = environment
    app.state.opener = open_model
    collector = environment.otlp_endpoint
    port, ports = environment.metrics_port, settings.telemetry.metrics_ports
    # Added last, so its middleware runs first: limit refusals get a request id too.
    setup_observability(
        app,
        service_name=settings.service_name,
        service_version=version(settings.service_name),
        environment=environment.deployment_environment,
        otlp_endpoint=str(collector) if collector else None,
        sample_ratio=settings.telemetry.trace_sample_ratio,
        metrics=(environment.metrics_host, range(port, port + ports))
        if settings.telemetry.serve_metrics
        else None,
    )
    return app


def create_cpu_app() -> FastAPI:
    """The same service on a machine without a card (ADR 0024). Never chosen by itself:
    a service that lost its card would only get slow, and nobody would know why."""
    return create_app(ON_CPU)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model and open clients at start; after SIGTERM and the last answer,
    close everything in the reverse order."""
    settings: Settings = app.state.settings
    environment: Environment = app.state.environment
    opener: Opener = app.state.opener
    # A crash writes no core file, here or in ffmpeg: it would put uploads and their
    # texts on a disk.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Each connection is an open file, an idle one of the gateway too, and a container
    # may start with 1,024 of the many it is allowed. A Mac allows no "all of them".
    _, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    if most != resource.RLIM_INFINITY:
        resource.setrlimit(resource.RLIMIT_NOFILE, (most, most))
    async with AsyncExitStack() as stack:
        # trust_env=False: proxies from the environment never see internal calls.
        verifier = None
        if environment.jwks_url is not None and environment.token_issuer is not None:
            keys = await stack.enter_async_context(httpx.AsyncClient(trust_env=False))
            verifier = TokenVerifier(
                keys,
                str(environment.jwks_url),
                environment.token_issuer,
                settings.tokens,
            )
        app.state.gate = Gate(verifier, environment.api_key)
        model = await stack.enter_async_context(
            opener(environment.model_path, settings)
        )
        log.info(
            "model ready",
            engine=model.name,
            weights_sha256=model.info.weights_sha256,
            gigaam_commit=model.info.gigaam_commit,
            heads=list(model.info.heads),
        )
        app.state.transcriber = Transcriber(
            intake=await stack.enter_async_context(running(model, settings)),
            model=model.info,
            default_language=settings.model.default_language,
            ping_seconds=settings.stream.ping_seconds,
        )
        try:
            yield
        finally:
            app.state.transcriber = None


def openapi_json() -> str:
    """The contract as the service builds it. openapi.json in git must equal it."""
    document = contract(build_app(Settings()))
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    sys.stdout.write(openapi_json())
