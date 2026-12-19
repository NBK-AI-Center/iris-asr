"""Access rules: every route checks its caller's token and roles.

Two kinds of caller send `Authorization: Bearer ...`:
- a gateway or another service, with a short JWT (RFC 9068) that the service
  checks itself, with the public keys (JWKS) of the identity service;
- the model gateway (LiteLLM), with its key: it cannot fetch short tokens (ADR 0009).

A route names its roles in OpenAPI; a route under /api/ without them stops the start.
"""

import asyncio
import hmac
from dataclasses import dataclass
from math import inf
from time import monotonic
from typing import Annotated
from uuid import UUID

import httpx
import jwt
from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
    SecurityScopes,
)
from pydantic import SecretStr
from starlette.requests import HTTPConnection

from asr.api.codes import Forbidden, Unauthenticated, Unavailable
from asr.settings import Tokens

# Asymmetric signatures only: "none" and HS256 are refused.
ALGORITHMS = ["EdDSA", "ES256"]
TOKEN_TYPES = {"at+jwt", "application/at+jwt"}
# What the model gateway's key may do: transcribe, nothing else.
KEY_ROLES = frozenset({"asr.transcribe"})
bearer = HTTPBearer(
    auto_error=False,
    description="A short JWT from the gateway, or the model gateway's key",
)


@dataclass(frozen=True, slots=True)
class Caller:
    """Who sends the request: the token's subject and roles.

    The model gateway's key has no subject.
    """

    subject: UUID | None
    roles: frozenset[str]


class TokenVerifier:
    """Checks tokens with the identity service's keys, kept for a few minutes."""

    def __init__(
        self, client: httpx.AsyncClient, jwks_url: str, issuer: str, tokens: Tokens
    ) -> None:
        self._client = client
        self._jwks_url = jwks_url
        self._issuer = issuer
        self._tokens = tokens
        self._keys: dict[str, jwt.PyJWK] = {}
        self._loaded_at = -inf
        # The last try to load them, whether it worked or not.
        self._tried_at = -inf
        self._lock = asyncio.Lock()

    async def verify(self, token: str) -> Caller:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as error:
            raise Unauthenticated from error
        kind, algorithm = header.get("typ"), header.get("alg")
        # The header is JSON from anyone: typ may be a list, which a set cannot hold.
        if not isinstance(kind, str) or kind not in TOKEN_TYPES:
            raise Unauthenticated
        if algorithm not in ALGORITHMS:
            raise Unauthenticated
        key = await self._key(str(header.get("kid", "")))
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=ALGORITHMS,
                audience=self._tokens.audience,
                issuer=self._issuer,
                leeway=self._tokens.leeway_seconds,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
            subject = UUID(claims["sub"])
        except (jwt.InvalidTokenError, ValueError) as error:
            raise Unauthenticated from error
        roles = claims.get("roles", [])
        if not isinstance(roles, list):
            raise Unauthenticated
        return Caller(
            subject, frozenset(role for role in roles if isinstance(role, str))
        )

    async def _key(self, kid: str) -> jwt.PyJWK:
        """The key by its id. Only keys of our identity service are ever used.

        The keys are asked for at most once per keys_refresh_seconds, whether the last
        try worked or not: while the identity service is down, requests are refused at
        once instead of queueing here for its timeout one after another.
        """
        async with self._lock:
            now = monotonic()
            stale = now - self._loaded_at > self._tokens.keys_cache_seconds
            due = now - self._tried_at > self._tokens.keys_refresh_seconds
            if (stale or kid not in self._keys) and due:
                self._tried_at = now
                await self._load()
            elif stale:
                raise Unavailable
        key = self._keys.get(kid)
        if key is None:
            raise Unauthenticated
        return key

    async def _load(self) -> None:
        try:
            response = await self._client.get(
                self._jwks_url, timeout=self._tokens.keys_timeout
            )
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("the key list is not a JSON object")
            keys = jwt.PyJWKSet.from_dict(body).keys
        except (httpx.HTTPError, ValueError, jwt.PyJWTError) as error:
            # No keys, no check: the person sees "unavailable", not "forbidden".
            raise Unavailable from error
        self._keys = {key.key_id: key for key in keys if key.key_id}
        self._loaded_at = monotonic()


@dataclass(frozen=True, slots=True)
class Gate:
    """The ways in that the environment opened: tokens, the gateway's key, or both."""

    verifier: TokenVerifier | None
    key: SecretStr | None = None

    async def caller(self, token: str) -> Caller:
        if self.key is not None and hmac.compare_digest(
            token.encode(), self.key.get_secret_value().encode()
        ):
            return Caller(None, KEY_ROLES)
        if self.verifier is None:
            raise Unauthenticated
        return await self.verifier.verify(token)


def gate(connection: HTTPConnection) -> Gate:
    """lifespan sets it at start; until then nobody is let in."""
    ready: Gate | None = getattr(connection.app.state, "gate", None)
    if ready is None:
        raise Unavailable
    return ready


async def authorize(
    scopes: SecurityScopes,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    entrance: Annotated[Gate, Depends(gate)],
) -> Caller:
    """The access rule: a valid token that holds every role the route names."""
    if credentials is None:
        raise Unauthenticated
    caller = await entrance.caller(credentials.credentials)
    if not caller.roles.issuperset(scopes.scopes):
        raise Forbidden
    return caller


def check_access_rules(app: FastAPI) -> None:
    """Deny by default: a route under /api/ without roles stops the start."""
    hidden = [
        route.path
        for route in app.routes
        if isinstance(route, APIRoute)
        and route.path.startswith("/api/")
        and not route.include_in_schema
    ]
    if hidden:
        raise RuntimeError(f"{hidden} are hidden from the contract")
    for path, operations in app.openapi().get("paths", {}).items():
        for method, operation in operations.items():
            roles = [r for need in operation.get("security", []) for r in need.values()]
            if path.startswith("/api/") and not any(roles):
                raise RuntimeError(f"{method.upper()} {path} has no access rule")
