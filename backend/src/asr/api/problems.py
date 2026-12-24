"""Problem Details (RFC 9457): one error shape for every answer that is not a success.

{"type": "about:blank", "title": "Unsupported Media Type", "status": 415,
 "code": "asr.AUDIO_UNSUPPORTED", "params": {}, "errors": [],
 "requestId": "0193a5c2-...",
 "error": {"message": "Unsupported Media Type (asr.AUDIO_UNSUPPORTED)",
           "type": "invalid_request_error", "param": null,
           "code": "asr.AUDIO_UNSUPPORTED"}}

`error` repeats the same error the way OpenAI clients read it (the openai SDK,
LiteLLM): RFC 9457 allows extra members (ADR 0009). After a stream has started, the
same object arrives as its last event.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import Scope

from asr.api.codes import (
    DomainError,
    Forbidden,
    InternalError,
    InvalidRequest,
    Overloaded,
    TimedOut,
    TooLarge,
    Unauthenticated,
    Unavailable,
)
from asr.settings import Settings

PROBLEM_JSON = "application/problem+json"
PROBLEM_REF = "#/components/schemas/Problem"
# Answers sent as a stream of server-sent events, one JSON object per event.
EVENT_STREAM = "text/event-stream"
# Errors any route can answer. A route adds its own codes with problems(...).
COMMON: tuple[type[DomainError], ...] = (
    InvalidRequest,
    Unauthenticated,
    Forbidden,
    TimedOut,
    TooLarge,
    InternalError,
    Overloaded,
    Unavailable,
)


class FieldIssue(BaseModel):
    """One wrong field: its path, such as "language", and why, such as "missing"."""

    field: str
    issue: str


class OpenAIError(BaseModel):
    """The error as OpenAI clients read it: the openai SDK raises with it."""

    message: str
    type: str
    param: str | None
    code: str


class Problem(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, serialize_by_alias=True, validate_by_name=True
    )

    type: str = "about:blank"
    title: str
    status: int
    code: str
    params: dict[str, str]
    errors: list[FieldIssue]
    request_id: str
    error: OpenAIError


def openai_type(status: int) -> str:
    """OpenAI's kind of error for a status: clients and LiteLLM decide by it."""
    if status == HTTPStatus.UNAUTHORIZED:
        return "authentication_error"
    if status == HTTPStatus.FORBIDDEN:
        return "permission_error"
    if status == HTTPStatus.TOO_MANY_REQUESTS:
        return "rate_limit_error"
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return "server_error"
    return "invalid_request_error"


def request_id_of(scope: Scope) -> str:
    """The id that RequestContext gave this request."""
    return str(scope.get("state", {}).get("request_id", ""))


def problem_of(
    scope: Scope,
    status: int,
    code: str,
    *,
    params: Mapping[str, str] | None = None,
    errors: Sequence[FieldIssue] = (),
) -> Problem:
    title = HTTPStatus(status).phrase
    # Field names and reasons only: the values sent are never echoed back.
    issues = "; ".join(f"{e.field or 'body'}: {e.issue}" for e in errors)
    return Problem(
        title=title,
        status=status,
        code=code,
        params=dict(params or {}),
        errors=list(errors),
        request_id=request_id_of(scope),
        error=OpenAIError(
            message=f"{title} ({code})" + (f": {issues}" if issues else ""),
            type=openai_type(status),
            param=next((e.field for e in errors if e.field), None),
            code=code,
        ),
    )


def problem_response(
    scope: Scope,
    status: int,
    code: str,
    *,
    params: Mapping[str, str] | None = None,
    errors: Sequence[FieldIssue] = (),
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id = request_id_of(scope)
    body = problem_of(scope, status, code, params=params, errors=errors)
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=status,
        media_type=PROBLEM_JSON,
        headers={
            **(headers or {}),
            "Cache-Control": "private, no-store",
            "X-Request-ID": request_id,
        },
    )


def retry_after(request: Request) -> dict[str, str]:
    settings: Settings = request.app.state.settings
    return {"Retry-After": str(settings.limits.retry_after_seconds)}


async def domain_error(request: Request, error: DomainError) -> JSONResponse:
    headers: dict[str, str] = {}
    if error.status == HTTPStatus.UNAUTHORIZED:
        headers["WWW-Authenticate"] = "Bearer"
    if error.status == HTTPStatus.SERVICE_UNAVAILABLE:
        headers |= retry_after(request)
    return problem_response(
        request.scope, error.status, error.code, params=error.params, headers=headers
    )


async def invalid_request(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """400 with every wrong field. The values sent are never echoed back."""
    issues = []
    for item in error.errors():
        # The first part says where the field was: body, query, path or header.
        path = ".".join(str(part) for part in item["loc"][1:])
        issue = str(item["type"])
        issues.append(
            FieldIssue(field="" if issue == "json_invalid" else path, issue=issue)
        )
    return problem_response(
        request.scope, InvalidRequest.status, InvalidRequest.code, errors=issues
    )


async def http_error(request: Request, error: HTTPException) -> JSONResponse:
    """Answers of the framework itself: unknown path, wrong method, body too large."""
    code = f"common.{HTTPStatus(error.status_code).name}"
    return problem_response(
        request.scope, error.status_code, code, headers=error.headers
    )


async def client_left(_: Request, __: Exception) -> Response:
    """Nobody reads this. 499, as in nginx, keeps it apart from our own failures."""
    return Response(status_code=499)


async def unexpected(request: Request, _: Exception) -> JSONResponse:
    """500 without details. The server log gets the error's type and place."""
    return problem_response(request.scope, InternalError.status, InternalError.code)


def install_problem_handlers(app: FastAPI) -> None:
    app.exception_handler(DomainError)(domain_error)
    app.exception_handler(RequestValidationError)(invalid_request)
    app.exception_handler(HTTPException)(http_error)
    app.exception_handler(ClientDisconnect)(client_left)
    app.exception_handler(Exception)(unexpected)


def problems(*errors: type[DomainError]) -> dict[int | str, dict[str, Any]]:
    """The error answers of one route for OpenAPI: each status with its codes."""
    codes: defaultdict[int, set[str]] = defaultdict(set)
    for error in (*COMMON, *errors):
        codes[error.status].add(error.code)
    responses: dict[int | str, dict[str, Any]] = {
        status: {
            "description": HTTPStatus(status).phrase,
            "content": {
                PROBLEM_JSON: {
                    "schema": {
                        "allOf": [
                            {"$ref": PROBLEM_REF},
                            {"properties": {"code": {"enum": sorted(names)}}},
                        ]
                    }
                }
            },
        }
        for status, names in sorted(codes.items())
    }
    # Any other status has the same shape too.
    responses["default"] = {
        "description": "Error",
        "content": {PROBLEM_JSON: {"schema": {"$ref": PROBLEM_REF}}},
    }
    return responses


def contract(app: FastAPI) -> dict[str, Any]:
    """The OpenAPI document, with the Problem schema that error answers refer to.

    A stream of events describes one event (itemSchema, OpenAPI 3.2), not the whole
    body: its `data` is a JSON object of the schema the route names.
    """
    document = app.openapi()
    schemas = document.setdefault("components", {}).setdefault("schemas", {})
    for operations in document.get("paths", {}).values():
        for operation in operations.values():
            # Schemas a route refers to in content FastAPI does not build itself.
            schemas.update(operation.pop("x-components", {}))
            for answer in operation.get("responses", {}).values():
                content = answer.get("content", {}).get(EVENT_STREAM, {})
                if "schema" in content:
                    content["itemSchema"] = {
                        "type": "object",
                        "required": ["data"],
                        "properties": {
                            "data": {
                                "type": "string",
                                "contentMediaType": "application/json",
                                "contentSchema": content.pop("schema"),
                            }
                        },
                    }
    problem = Problem.model_json_schema(
        by_alias=True,
        mode="serialization",
        ref_template="#/components/schemas/{model}",
    )
    schemas.update(problem.pop("$defs", {}))
    schemas["Problem"] = problem
    return document
