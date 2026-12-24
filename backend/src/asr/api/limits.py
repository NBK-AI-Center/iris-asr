"""Process limits.

A body over the limit gets 413 before it is read; a full process gets 503. All bodies
together must fit into memory too: one that does not waits unread, and meanwhile costs
a socket (ADR 0013). A body that stops halfway gets 408: a gateway that died would
otherwise keep its room for ever (ADR 0027).
"""

import asyncio

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from asr.api.codes import Overloaded, TimedOut, TooLarge
from asr.api.problems import problem_response
from asr.settings import Limits

# Probes always answer: a busy pod must not look dead to Kubernetes.
PROBES = "/health/"


class RequestLimits:
    def __init__(self, app: ASGIApp, limits: Limits) -> None:
        self.app = app
        self.limits = limits
        self.active = 0
        # Bytes of the bodies in memory, and the sign that one of them left it.
        self.held = 0
        self.left = asyncio.Event()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].startswith(PROBES):
            await self.app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length", "")
        # A body sent in chunks does not say its size: it may be the largest.
        size = int(declared) if declared.isdigit() else self.limits.max_body_bytes
        if size > self.limits.max_body_bytes:
            response = problem_response(scope, TooLarge.status, TooLarge.code)
            await response(scope, receive, send)
            return
        if self.active >= self.limits.max_concurrent_requests:
            retry = {"Retry-After": str(self.limits.retry_after_seconds)}
            response = problem_response(
                scope, Overloaded.status, Overloaded.code, headers=retry
            )
            await response(scope, receive, send)
            return
        received, inside, whole = 0, False, False

        async def counted_receive() -> Message:
            """The body comes into memory here, once there is room for it. One sent in
            chunks is counted as it comes."""
            nonlocal received, inside, whole
            if not inside:
                await self._enter(size)
                inside = True
            if whole:
                # What comes after a body is that the client left: there is no hurry.
                return await receive()
            try:
                async with asyncio.timeout(self.limits.body_pause_seconds):
                    message = await receive()
            except TimeoutError as error:
                close = {"Connection": "close"}
                raise HTTPException(TimedOut.status, headers=close) from error
            whole = not message.get("more_body", False)
            received += len(message.get("body", b""))
            if received > self.limits.max_body_bytes:
                raise HTTPException(TooLarge.status)
            return message

        self.active += 1
        try:
            await self.app(scope, counted_receive, send)
        finally:
            self.active -= 1
            if inside:
                self._leave(size)

    async def _enter(self, size: int) -> None:
        while self.held + size > self.limits.max_bodies_bytes:
            self.left.clear()
            await self.left.wait()
        self.held += size

    def _leave(self, size: int) -> None:
        self.held -= size
        self.left.set()
