"""Token checks: our keys only, asymmetric signatures only, fresh tokens only;
the model gateway's key, exactly."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid7

import httpx
import jwt
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from asr.api.auth import KEY_ROLES, Gate, check_access_rules
from asr.api.codes import Unauthenticated, Unavailable
from asr.settings import Tokens
from tests.identity import ISSUER, Identity


@pytest.fixture
async def keys(identity) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(identity.serve)
    ) as client:
        yield client


async def test_a_valid_token_names_the_subject_and_roles(identity, keys):
    subject = uuid7()

    caller = await identity.verifier(keys).verify(identity.token(subject, "asr.read"))

    assert caller.subject == subject
    assert caller.roles == {"asr.read"}


@pytest.mark.parametrize(
    "changes",
    [
        {"exp": datetime.now(UTC) - timedelta(minutes=1)},
        {"aud": "payments"},
        {"iss": "https://elsewhere.test"},
        {"sub": "not-a-uuid"},
        {"roles": "asr.read"},
    ],
)
async def test_a_wrong_claim_is_refused(identity, keys, changes):
    token = identity.token(uuid7(), "asr.read", **changes)

    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify(token)


@pytest.mark.parametrize(
    ("key", "algorithm", "headers"),
    [
        ("a-shared-secret-of-thirty-two-bytes!", "HS256", {"typ": "at+jwt"}),
        (None, "none", {"typ": "at+jwt"}),
    ],
)
async def test_a_symmetric_or_unsigned_token_is_refused(
    identity, keys, key, algorithm, headers
):
    claims = {"iss": ISSUER, "aud": "asr", "sub": str(uuid7())}
    token = jwt.encode(claims, key, algorithm=algorithm, headers=headers)

    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify(token)


async def test_an_id_token_is_not_an_access_token(identity, keys):
    token = jwt.encode(
        {"iss": ISSUER, "aud": "asr", "sub": str(uuid7())},
        identity.signer,
        algorithm="EdDSA",
        headers={"kid": identity.kid, "typ": "JWT"},
    )

    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify(token)


async def test_a_token_signed_by_another_key_is_refused(identity, keys):
    stranger = Identity(kid=identity.kid)

    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify(stranger.token(uuid7()))


async def test_garbage_is_refused(identity, keys):
    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify("not-a-token")


async def test_a_new_key_id_fetches_the_keys_again(identity, keys):
    verifier = identity.verifier(keys, Tokens(keys_refresh_seconds=0))
    await verifier.verify(identity.token(uuid7()))
    rotated = Identity(kid="key-2")
    identity.signer, identity.kid = rotated.signer, rotated.kid

    await verifier.verify(identity.token(uuid7()))

    assert identity.fetches == 2


async def test_without_keys_the_answer_is_503(identity):
    def down(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502)

    async with httpx.AsyncClient(transport=httpx.MockTransport(down)) as broken:
        with pytest.raises(Unavailable):
            await identity.verifier(broken).verify(identity.token(uuid7()))


async def test_a_down_identity_service_is_asked_once_per_refresh(identity):
    asked = 0

    def down(_: httpx.Request) -> httpx.Response:
        nonlocal asked
        asked += 1
        return httpx.Response(502)

    async with httpx.AsyncClient(transport=httpx.MockTransport(down)) as broken:
        verifier = identity.verifier(broken)
        for _ in range(3):
            with pytest.raises(Unavailable):
                await verifier.verify(identity.token(uuid7()))

    assert asked == 1


async def test_a_key_list_that_is_not_an_object_is_503(identity):
    def odd(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[identity.jwks()])

    async with httpx.AsyncClient(transport=httpx.MockTransport(odd)) as client:
        with pytest.raises(Unavailable):
            await identity.verifier(client).verify(identity.token(uuid7()))


async def test_a_type_that_is_not_text_is_refused(identity, keys):
    token = jwt.encode(
        {"sub": str(uuid7())},
        identity.signer,
        algorithm="EdDSA",
        headers={"kid": identity.kid, "typ": ["at+jwt"]},
    )

    with pytest.raises(Unauthenticated):
        await identity.verifier(keys).verify(token)


KEY = "litellm-key-0123456789abcdefghijklmnop"


async def test_the_gateway_key_may_transcribe_and_names_nobody(identity, keys):
    gate = Gate(identity.verifier(keys), SecretStr(KEY))

    caller = await gate.caller(KEY)

    assert caller.subject is None
    assert caller.roles == KEY_ROLES == {"asr.transcribe"}
    assert identity.fetches == 0


@pytest.mark.parametrize("token", [KEY[:-1], KEY + "x", KEY.upper(), ""])
async def test_only_the_exact_key_opens_without_a_token_service(token):
    gate = Gate(None, SecretStr(KEY))

    with pytest.raises(Unauthenticated):
        await gate.caller(token)


async def test_with_a_key_tokens_still_work(identity, keys):
    gate = Gate(identity.verifier(keys), SecretStr(KEY))
    subject = uuid7()

    caller = await gate.caller(identity.token(subject, "asr.transcribe"))

    assert caller.subject == subject


async def test_without_a_key_only_tokens_open(identity, keys):
    gate = Gate(identity.verifier(keys))

    with pytest.raises(Unauthenticated):
        await gate.caller(KEY)


def test_a_route_without_roles_stops_the_start():
    app = FastAPI()

    @app.get("/api/asr/v1/open")
    async def open_route() -> None:
        """No access rule."""

    with pytest.raises(RuntimeError, match="no access rule"):
        check_access_rules(app)


def test_a_route_hidden_from_the_contract_stops_the_start():
    app = FastAPI()

    @app.get("/api/asr/v1/hidden", include_in_schema=False)
    async def hidden_route() -> None:
        """Hidden from OpenAPI, so its rule could not be checked."""

    with pytest.raises(RuntimeError, match="hidden"):
        check_access_rules(app)
