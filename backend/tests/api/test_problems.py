"""One error shape for everything: Problem Details with a code and a request id."""

import httpx
import pytest

from asr.api.problems import openai_type
from tests.apps import app_for

URL = "/api/asr/v1/audio/transcriptions"


def client_for(app):
    # raise_app_exceptions=False: see the 500 answer as a client would.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_an_unexpected_error_is_500_without_details():
    app = app_for()

    async def broken() -> None:
        raise RuntimeError("card 4400 4300 0000 0000")

    app.add_api_route("/broken", broken)
    async with client_for(app) as client:
        response = await client.get("/broken")

    assert response.status_code == 500
    problem = response.json()
    assert problem["code"] == "common.INTERNAL"
    assert problem["requestId"] == response.headers["X-Request-ID"]
    assert "4400" not in response.text
    # The openai SDK and LiteLLM read OpenAI's own member.
    assert problem["error"] == {
        "message": "Internal Server Error (common.INTERNAL)",
        "type": "server_error",
        "param": None,
        "code": "common.INTERNAL",
    }


async def test_an_unknown_path_is_404_in_the_same_shape():
    async with client_for(app_for()) as client:
        response = await client.get("/api/asr/v1/nothing")

    assert response.status_code == 404
    assert response.headers["Content-Type"] == "application/problem+json"
    assert response.json()["code"] == "common.NOT_FOUND"
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (413, "invalid_request_error"),
        (429, "rate_limit_error"),
        (500, "server_error"),
        (503, "server_error"),
    ],
)
def test_the_openai_type_follows_the_status(status, kind):
    assert openai_type(status) == kind


async def test_a_wrong_method_is_405_with_allow():
    async with client_for(app_for()) as client:
        response = await client.delete(URL)

    assert response.status_code == 405
    assert response.json()["code"] == "common.METHOD_NOT_ALLOWED"
    assert response.headers["Allow"] == "POST"
