"""POST /api/asr/v1/audio/transcriptions: OpenAI's transcription (ADR 0009).

LiteLLM and the openai SDK call it with base URL /api/asr/v1. The access rule runs
before the body is read: the form is parsed here, after it, in memory (main.py keeps
uploads off the disk). Mistakes seen at once (no token, a wrong field or language,
not an audio file, too large a body) are answered before any work.

With stream=true the answer starts at once: text deltas as
segments are ready, a ping whenever nothing else came for ping_seconds, then the
whole text. A failure after the start is the stream's last event.
"""

import contextlib
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Annotated, Any

import anyio
import structlog
from fastapi import APIRouter, Depends, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic.json_schema import models_json_schema
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from asr.api.auth import Caller, authorize
from asr.api.codes import BadRequest, DomainError, InternalError, Unavailable
from asr.api.problems import EVENT_STREAM, problem_of, problems
from asr.api.v1.transcriptions import service
from asr.api.v1.transcriptions.codes import (
    AudioTooLong,
    AudioUnreadable,
    AudioUnsupported,
    FileInfected,
    LanguageUnknown,
)
from asr.api.v1.transcriptions.schemas.request import Format, TranscriptionForm
from asr.api.v1.transcriptions.schemas.response import (
    Failure,
    Segment,
    StreamEvent,
    TextDelta,
    TextDone,
    Transcription,
    Usage,
    VerboseTranscription,
    Word,
)
from asr.inference.transcript import Transcript

ROLE = "asr.transcribe"
# A comment line: SSE clients skip it, proxies see a live connection.
PING = b": ping\n\n"
# Fields a form may repeat; the rest come once.
LISTS = frozenset({"timestamp_granularities[]"})
# The form's own fields are short; only the file is large.
MAX_FIELDS = 16
MAX_FIELD_BYTES = 4_096
EVENT = TypeAdapter[StreamEvent](StreamEvent)
MS_PER_HOUR, MS_PER_MINUTE = 3_600_000, 60_000

REF = "#/components/schemas/{model}"
_, _DEFS = models_json_schema(
    [
        (model, "serialization")
        for model in (Transcription, VerboseTranscription, TextDelta, TextDone, Failure)
    ]
    + [(TranscriptionForm, "validation")],
    ref_template=REF,
)


def _ref(model: type[BaseModel]) -> dict[str, str]:
    return {"$ref": REF.format(model=model.__name__)}


ANSWER: dict[str, Any] = {
    "description": (
        "json, verbose_json: an object. text, srt: text/plain. vtt: text/vtt. "
        "stream=true: server-sent events, each a JSON object in `data`; while the "
        "model works, an event or a `: ping` comment comes at least every 2 s. A "
        "failure after the start is an `error` event with the Problem Details inside."
    ),
    "content": {
        "application/json": {
            "schema": {"oneOf": [_ref(Transcription), _ref(VerboseTranscription)]}
        },
        "text/plain": {"schema": {"type": "string"}},
        "text/vtt": {"schema": {"type": "string"}},
        EVENT_STREAM: {
            "schema": {
                "oneOf": [_ref(TextDelta), _ref(TextDone), _ref(Failure)],
                "discriminator": {"propertyName": "type"},
            }
        },
    },
}
FORM_BODY: dict[str, Any] = {
    "required": True,
    "content": {"multipart/form-data": {"schema": _ref(TranscriptionForm)}},
}

router = APIRouter(prefix="/api/asr/v1/audio", tags=["transcriptions"])
log = structlog.stdlib.get_logger("transcriptions")


class EventStream(StreamingResponse):
    """Closes its generator even when the client left while an event was being sent.

    StreamingResponse alone does not.
    """

    media_type = EVENT_STREAM

    def __init__(self, content: AsyncIterator[bytes]) -> None:
        # A proxy such as nginx must pass events on at once, not collect them.
        super().__init__(content, headers={"X-Accel-Buffering": "no"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                # The request may already be cancelled: closing must still run.
                with anyio.CancelScope(shield=True):
                    await close()


def transcriber(request: Request) -> service.Transcriber:
    ready: service.Transcriber | None = getattr(request.app.state, "transcriber", None)
    if ready is None:
        raise Unavailable
    return ready


@router.post(
    "/transcriptions",
    summary="Transcribe a record (OpenAI-compatible)",
    response_class=Response,
    responses={
        200: ANSWER,
        **problems(
            BadRequest,
            LanguageUnknown,
            AudioUnsupported,
            AudioTooLong,
            AudioUnreadable,
            FileInfected,
        ),
    },
    openapi_extra={"requestBody": FORM_BODY, "x-components": _DEFS["$defs"]},
)
async def transcribe(
    request: Request,
    _: Annotated[Caller, Security(authorize, scopes=[ROLE])],
    transcriber: Annotated[service.Transcriber, Depends(transcriber)],
) -> Response:
    """The text of one record, as gigaam's transcribe() or transcribe_longform()."""
    form = await read_form(request)
    try:
        tag = transcriber.language(form.language)
        data = await form.file.read()
    finally:
        await form.file.close()
    transcriber.check_type(data)
    # Only verbose_json takes word, and a stream never carries it.
    words = "word" in form.timestamp_granularities
    steps = transcriber.transcribe(data, tag, words=words)
    if form.stream:
        return EventStream(events(steps, request))
    return render(await last(steps, request), form.response_format, words=words)


async def read_form(request: Request) -> TranscriptionForm:
    """The form, in memory; its mistakes are a 400 that names each field."""
    try:
        form = await request.form(
            max_files=1, max_fields=MAX_FIELDS, max_part_size=MAX_FIELD_BYTES
        )
    except HTTPException as error:
        # Starlette's 400: not a form, or one over the limits above. A body over the
        # size limit stays a 413.
        if error.status_code != BadRequest.status:
            raise
        raise BadRequest from error
    values: dict[str, Any] = {}
    for key in form:
        items = form.getlist(key)
        values[key] = items if key in LISTS or len(items) > 1 else items[0]
    try:
        return TranscriptionForm.model_validate(values)
    except ValidationError as error:
        await form.close()
        issues = error.errors(include_url=False, include_input=False)
        raise RequestValidationError(
            [{**issue, "loc": ("body", *issue["loc"])} for issue in issues]
        ) from error


async def last(
    steps: AsyncGenerator[service.Event], request: Request
) -> service.Finished:
    """The whole result. A client that left takes its record out of the queue."""
    finished = None
    async with contextlib.aclosing(steps) as stream:
        async for step in stream:
            if isinstance(step, service.Finished):
                finished = step
            elif await request.is_disconnected():
                break
    if finished is None:
        raise ClientDisconnect
    return finished


async def events(
    steps: AsyncGenerator[service.Event], request: Request
) -> AsyncIterator[bytes]:
    """OpenAI's transcription events; a failure becomes the last one."""
    yield PING
    async with contextlib.aclosing(steps) as stream:
        try:
            async for step in stream:
                match step:
                    case service.Waiting():
                        yield PING
                    case service.Piece(index=index, text=text):
                        # The deltas joined give the text: pieces join with a space.
                        delta = text if index == 0 else f" {text}"
                        yield sse(TextDelta(delta=delta))
                    case service.Finished(transcript=transcript):
                        usage = Usage(seconds=transcript.duration)
                        yield sse(TextDone(text=transcript.text, usage=usage))
        except DomainError as error:
            yield sse(failure(request, error.status, error.code, error.params))
        except Exception as error:
            log.error("transcription failed", exc_info=error)
            yield sse(failure(request, InternalError.status, InternalError.code))


def failure(
    request: Request, status: int, code: str, params: dict[str, str] | None = None
) -> Failure:
    problem = problem_of(request.scope, status, code, params=params)
    return Failure(error=problem.error, problem=problem)


def sse(event: TextDelta | TextDone | Failure) -> bytes:
    return b"data: " + EVENT.dump_json(event) + b"\n\n"


def render(
    finished: service.Finished, response_format: Format, *, words: bool = False
) -> Response:
    """words: verbose_json lists the words with their times, as OpenAI's does only
    when asked."""
    transcript = finished.transcript
    usage = Usage(seconds=transcript.duration)
    match response_format:
        case "json":
            body = Transcription(text=transcript.text, usage=usage)
            return JSONResponse(body.model_dump(mode="json"))
        case "verbose_json":
            verbose = VerboseTranscription(
                language=finished.language,
                duration=transcript.duration,
                text=transcript.text,
                segments=segments(transcript),
                words=[
                    Word(word=word.text, start=word.start, end=word.end)
                    for word in transcript.words
                ],
                usage=usage,
            )
            hidden = None if words else {"words"}
            return JSONResponse(verbose.model_dump(mode="json", exclude=hidden))
        case "text":
            return PlainTextResponse(transcript.text)
        case "srt":
            return PlainTextResponse(srt(transcript))
        case "vtt":
            return Response(vtt(transcript), media_type="text/vtt; charset=utf-8")


def segments(transcript: Transcript) -> list[Segment]:
    return [
        Segment(id=index, start=piece.start, end=piece.end, text=piece.text)
        for index, piece in enumerate(transcript.segments)
    ]


def srt(transcript: Transcript) -> str:
    """SubRip: a number, the times with a comma, the text; a blank line between."""
    return "\n".join(
        f"{s.id + 1}\n{clock(s.start, ',')} --> {clock(s.end, ',')}\n{s.text}\n"
        for s in segments(transcript)
    )


def vtt(transcript: Transcript) -> str:
    """WebVTT: the header, then the times with a dot and the text."""
    cues = "\n".join(
        f"{clock(s.start, '.')} --> {clock(s.end, '.')}\n{s.text}\n"
        for s in segments(transcript)
    )
    return f"WEBVTT\n\n{cues}"


def clock(seconds: float, mark: str) -> str:
    """hh:mm:ss and milliseconds after the mark: 00:01:02,345."""
    hours, rest = divmod(round(seconds * 1000), MS_PER_HOUR)
    minutes, rest = divmod(rest, MS_PER_MINUTE)
    whole, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d}{mark}{ms:03d}"
