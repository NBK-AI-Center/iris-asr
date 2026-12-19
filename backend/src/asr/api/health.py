"""Kubernetes probes. They are outside the contract and the access rules.

The gateway does not open them to the internet. Metrics have their own port.
The model loads and warms up before uvicorn opens its port: until then the pod
answers nothing, and its startupProbe waits (docs/deploy.md).

A card that hangs or falls off the bus takes every answer with it, and only a new
process gets it back. So both probes fail then, and Kubernetes restarts the pod
(ADR 0013).
"""

from fastapi import APIRouter, Request, Response

from asr.api.codes import Unavailable
from asr.api.v1.transcriptions.service import Transcriber

router = APIRouter(include_in_schema=False)


@router.get("/health/live", status_code=204)
async def live(request: Request) -> Response:
    """The process answers and has its card. If not, Kubernetes restarts the pod."""
    transcriber = _transcriber(request)
    if transcriber is not None and transcriber.lost:
        raise Unavailable
    return Response(status_code=204)


@router.get("/health/ready", status_code=204)
async def ready(request: Request) -> Response:
    """The model is loaded and works. Only then does Kubernetes send traffic here."""
    transcriber = _transcriber(request)
    if transcriber is None or transcriber.lost:
        raise Unavailable
    return Response(status_code=204)


def _transcriber(request: Request) -> Transcriber | None:
    ready: Transcriber | None = getattr(request.app.state, "transcriber", None)
    return ready
