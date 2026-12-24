"""Observability for one FastAPI service: traces, metrics and JSON logs.

- Traces: OpenTelemetry SDK -> OTLP/gRPC -> collector -> Tempo.
- Metrics: prometheus-client on its own port; the collector scrapes it -> Prometheus.
- Logs: structlog, one JSON object per line on stdout, with request_id and trace_id.

Personal data is removed here and again in the collector.

Call setup_observability() once, after the app is created and before it starts
serving.
"""

import errno
import logging
import os
import re
import sys
import time
import traceback
import uuid
from collections.abc import Sequence
from types import TracebackType

import structlog
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.propagate import set_global_textmap
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import ParentBasedTraceIdRatio
from opentelemetry.trace import Status
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.util.types import AttributeValue
from prometheus_client import (
    Gauge,
    Histogram,
    disable_created_metrics,
    start_http_server,
)
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from structlog.typing import EventDict, Processor, WrappedLogger

PROBE_PATHS = ("/health/live", "/health/ready")
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_MAX_FRAMES = 20

# The collector's masks, in the same order:
# what looks like an email, card number, IIN or phone.
# Every repeat is bounded (an email's local part is at most 64 characters, a domain
# label 63): an open one tries each start against the whole rest, and a 16 KB path
# would hold the GIL for half a second.
PERSONAL_DATA = (
    (
        re.compile(
            r"[\w.%+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){0,8}\.[A-Za-z]{2,24}",
            re.ASCII,
        ),
        "[email]",
    ),
    (
        re.compile(r"(?<![\w-])\d{4}(?:[ -]?\d{4}){3}(?:\d{1,3})?(?![\w-])", re.ASCII),
        "[card]",
    ),
    (re.compile(r"(?<![\w-])\d{12}(?![\w-])", re.ASCII), "[iin]"),
    (
        re.compile(
            r"(?<![\w+-])(?:\+7|8)[ (-]*\d{3}[ )-]*\d{3}[ -]*\d{2}[ -]*\d{2}(?![\w-])",
            re.ASCII,
        ),
        "[phone]",
    ),
)
# A span attribute longer than this is a forged path or the like. It is replaced
# whole: not searched at length, and not cut in the middle of an email.
_MAX_ATTRIBUTE = 1_024
# Filled in by the instrumentations, but never part of a trace:
# query, client, browser, exception text.
_SPAN_DROPPED = frozenset(
    {
        "url.query",
        "client.address",
        "user_agent.original",
        "http.user_agent",
        "http.client_ip",
        "net.peer.ip",
    }
)
_EVENT_DROPPED = frozenset({"exception.message", "exception.stacktrace"})

# Bucket edges in seconds. The latency target (250 ms) is an edge,
# so "p95 above target" is exact.
HTTP_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
)

# No extra *_created series: half the series for the same answers.
# The library has no annotations.
disable_created_metrics()  # type: ignore[no-untyped-call]

# Names follow OpenTelemetry semantic conventions:
# dashboards survive a move to OpenTelemetry metrics.
HTTP_DURATION = Histogram(
    "http_server_request_duration_seconds",
    "Duration of HTTP requests by route template.",
    ["http_request_method", "http_route", "http_response_status_code"],
    buckets=HTTP_BUCKETS,
)
HTTP_ACTIVE = Gauge(
    "http_server_active_requests", "HTTP requests being served right now."
)

log = structlog.stdlib.get_logger("observability")


# The only environment where spans may go to stderr: a developer machine.
LOCAL_ENVIRONMENT = "local"


def setup_observability(
    app: FastAPI,
    *,
    service_name: str,
    service_version: str,
    environment: str,
    otlp_endpoint: str | None,
    sample_ratio: float = 1.0,
    metrics: tuple[str, range] | None = None,
) -> None:
    """Wire logs, traces and metrics.

    otlp_endpoint: "http://otel-collector:4317" inside the mesh (the mesh adds mTLS),
    "https://..." without a mesh. None only when environment is "local": spans then
    go to stderr. Anywhere else a missing endpoint stops the start, so spans never
    mix with the logs.
    metrics: the host of /metrics and the ports it may take; None, no metrics server.
    """
    if otlp_endpoint is None and environment != LOCAL_ENVIRONMENT:
        raise ValueError(
            f"OTEL_EXPORTER_OTLP_ENDPOINT is required outside {LOCAL_ENVIRONMENT!r}, "
            f"the environment is {environment!r}"
        )
    _setup_logging(logging.INFO)
    # Stable attribute names (http.route, url.path). Fixed in code, not a setting.
    os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "http")
    # Only W3C traceparent: no baggage,
    # so outside headers are not carried to other systems.
    set_global_textmap(TraceContextTextMapPropagator())

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": service_version,
            "deployment.environment.name": environment,
        }
    )
    provider = TracerProvider(
        resource=resource, sampler=ParentBasedTraceIdRatio(sample_ratio)
    )
    exporter: SpanExporter = (
        OTLPSpanExporter(endpoint=otlp_endpoint)
        if otlp_endpoint
        else ConsoleSpanExporter(out=sys.stderr)
    )
    provider.add_span_processor(BatchSpanProcessor(WithoutPersonalData(exporter)))
    trace.set_tracer_provider(provider)

    app.add_middleware(RequestTelemetry)
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        excluded_urls=",".join(PROBE_PATHS),
        exclude_spans=["receive", "send"],
    )
    # The instrumentors have no annotations: hence the type: ignore below.
    HTTPXClientInstrumentor().instrument(tracer_provider=provider)  # type: ignore[no-untyped-call]
    if metrics is not None:
        _serve_metrics(*metrics)


def _serve_metrics(host: str, ports: range) -> None:
    """/metrics on a port of its own, which the gateway never exposes: the first one no
    other process of this machine has taken."""
    for port in ports:
        try:
            start_http_server(port, addr=host)
        except OSError as error:
            if error.errno != errno.EADDRINUSE or port == ports[-1]:
                raise
        else:
            return


class RequestTelemetry:
    """Request id, RED metrics and one log line per request.

    Successful probes are not logged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _incoming_request_id(scope) or str(uuid.uuid7())
        # The 500 handler sits outside this middleware:
        # it reads request.state.request_id.
        scope.setdefault("state", {})["request_id"] = request_id
        status: int | None = None

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        error: Exception | None = None
        started = time.perf_counter()
        HTTP_ACTIVE.inc()
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception as exc:
                error = exc
                raise
            finally:
                HTTP_ACTIVE.dec()
                # No response and no error means the client went away: 499, as in nginx.
                code = status if status is not None else (500 if error else 499)
                _record_request(scope, code, time.perf_counter() - started, error)


def _record_request(
    scope: Scope, status: int, seconds: float, error: Exception | None
) -> None:
    method = scope["method"] if scope["method"] in _METHODS else "_OTHER"
    route = getattr(scope.get("route"), "path", None) or "unmatched"
    HTTP_DURATION.labels(method, route, str(status)).observe(
        seconds, exemplar=_exemplar()
    )
    if route in PROBE_PATHS and status < 400:
        return
    fields = {
        "method": method,
        "route": route,
        "status": status,
        "duration_ms": round(seconds * 1000, 1),
    }
    if error is not None or status >= 500:
        log.error("request", exc_info=error, **fields)
    else:
        log.info("request", **fields)


def _incoming_request_id(scope: Scope) -> str | None:
    """Keep the gateway's X-Request-ID only if it is a UUID: no log injection."""
    for name, value in scope["headers"]:
        if name == b"x-request-id":
            try:
                return str(uuid.UUID(value.decode("latin-1")))
            except ValueError:
                return None
    return None


def _exemplar() -> dict[str, str] | None:
    """trace_id of the current sampled span: a slow bucket links to its trace."""
    context = trace.get_current_span().get_span_context()
    if context.is_valid and context.trace_flags.sampled:
        return {"trace_id": trace.format_trace_id(context.trace_id)}
    return None


class WithoutPersonalData(SpanExporter):
    """Cleans spans before they leave the process; the collector cleans them again."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([_clean_span(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _clean_span(span: ReadableSpan) -> ReadableSpan:
    attributes = {
        key: _masked(value)
        for key, value in (span.attributes or {}).items()
        if key not in _SPAN_DROPPED
        and not key.startswith(("http.request.header.", "http.response.header."))
    }
    if isinstance(full_url := attributes.get("url.full"), str):
        attributes["url.full"] = re.split(r"[?#]", full_url, maxsplit=1)[0]
    events = [
        Event(
            item.name,
            {
                k: v
                for k, v in (item.attributes or {}).items()
                if k not in _EVENT_DROPPED
            },
            item.timestamp,
        )
        for item in span.events
    ]
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=events,
        links=span.links,
        kind=span.kind,
        status=Status(
            span.status.status_code
        ),  # the description repeats the exception text
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def mask_personal_data(text: str) -> str:
    for pattern, marker in PERSONAL_DATA:
        text = pattern.sub(marker, text)
    return text


def _masked(value: AttributeValue) -> AttributeValue:
    if not isinstance(value, str):
        return value
    if len(value) > _MAX_ATTRIBUTE:
        return "[too long]"
    return mask_personal_data(value)


def _setup_logging(level: int) -> None:
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _add_trace_ids,
        _error_without_text,
        _mask_log_values,
    ]
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            # Lines from uvicorn, gigaam and others get the same fields.
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
    # uvicorn's access line has the query string and the client address;
    # RequestTelemetry logs instead.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    # RequestTelemetry already logged the failed request with request_id and trace_id.
    logging.getLogger("uvicorn.error").addFilter(_skip_unhandled_duplicate)
    # httpx logs every full URL, query string included, at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _skip_unhandled_duplicate(record: logging.LogRecord) -> bool:
    return not record.getMessage().startswith("Exception in ASGI application")


def _add_trace_ids(
    _logger: WrappedLogger, _method: str, event_dict: EventDict
) -> EventDict:
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict["trace_id"] = trace.format_trace_id(context.trace_id)
        event_dict["span_id"] = trace.format_span_id(context.span_id)
    return event_dict


def _error_without_text(
    _logger: WrappedLogger, _method: str, event_dict: EventDict
) -> EventDict:
    """Error type and place only.

    The exception text may hold personal data.
    """
    exc_info = event_dict.pop("exc_info", None)
    if exc_info is True:
        exc_info = sys.exc_info()
    elif isinstance(exc_info, BaseException):
        exc_info = (type(exc_info), exc_info, exc_info.__traceback__)
    if not isinstance(exc_info, tuple) or exc_info[0] is None:
        return event_dict
    exc_type: type[BaseException] = exc_info[0]
    exc: BaseException = exc_info[1]
    tb: TracebackType | None = exc_info[2]
    event_dict["error_type"] = _type_name(exc_type)
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        event_dict["error_cause"] = _type_name(type(cause))
    frames = traceback.extract_tb(tb)[-_MAX_FRAMES:]
    event_dict["error_stack"] = [
        f"{frame.filename.rpartition('site-packages/')[2]}:{frame.lineno} {frame.name}"
        for frame in frames
    ]
    return event_dict


def _mask_log_values(
    _logger: WrappedLogger, _method: str, event_dict: EventDict
) -> EventDict:
    """An IIN may arrive as a number too: numbers are checked as text."""
    for key, value in event_dict.items():
        if isinstance(value, str):
            event_dict[key] = mask_personal_data(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            text = str(value)
            if (masked := mask_personal_data(text)) != text:
                event_dict[key] = masked
    return event_dict


def _type_name(exc_type: type[BaseException]) -> str:
    module = exc_type.__module__
    return (
        exc_type.__qualname__
        if module == "builtins"
        else f"{module}.{exc_type.__qualname__}"
    )
