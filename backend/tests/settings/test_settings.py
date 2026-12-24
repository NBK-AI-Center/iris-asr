"""Settings: addresses from the environment; a bad value stops the start."""

import pytest
from pydantic import ValidationError

from asr.settings import ON_CPU, Environment, Limits, Model, Segmentation
from tests.apps import FOLDER, environment
from tests.identity import ISSUER, JWKS_URL


def test_the_environment_gives_addresses(monkeypatch):
    monkeypatch.setenv("ASR_JWKS_URL", JWKS_URL)
    monkeypatch.setenv("ASR_TOKEN_ISSUER", ISSUER)
    monkeypatch.setenv("ASR_MODEL_PATH", str(FOLDER))

    settings = Environment()

    assert settings.model_path == FOLDER
    assert str(settings.jwks_url) == JWKS_URL


def test_an_empty_variable_takes_the_default(monkeypatch):
    for name, value in {
        "ASR_JWKS_URL": JWKS_URL,
        "ASR_TOKEN_ISSUER": ISSUER,
        "ASR_MODEL_PATH": str(FOLDER),
        "OTEL_EXPORTER_OTLP_ENDPOINT": "",
        "DEPLOYMENT_ENVIRONMENT": "",
        "FORWARDED_ALLOW_IPS": "",
        "OTEL_EXPORTER_PROMETHEUS_HOST": "",
        "OTEL_EXPORTER_PROMETHEUS_PORT": "",
    }.items():
        monkeypatch.setenv(name, value)

    settings = Environment()

    assert settings.otlp_endpoint is None
    assert settings.deployment_environment == "local"
    assert settings.trusted_proxies == []
    assert (settings.metrics_host, settings.metrics_port) == ("127.0.0.1", 9464)


def test_an_empty_secret_is_a_missing_one(monkeypatch):
    monkeypatch.setenv("ASR_TOKEN_ISSUER", "")

    with pytest.raises(ValidationError, match="go together"):
        Environment(jwks_url=JWKS_URL, model_path=FOLDER)


def test_a_missing_variable_stops_the_start(monkeypatch):
    monkeypatch.delenv("ASR_MODEL_PATH", raising=False)

    with pytest.raises(ValidationError, match="model_path"):
        Environment(jwks_url=JWKS_URL, token_issuer=ISSUER)


def test_a_model_path_without_a_folder_stops_the_start(tmp_path):
    with pytest.raises(ValidationError, match="no model folder"):
        environment(tmp_path / "nothing")


def test_a_tuning_number_in_the_environment_stops_the_start(monkeypatch):
    monkeypatch.setenv("ASR_MAX_BATCH_SECONDS", "50")

    with pytest.raises(ValidationError, match="ASR_MAX_BATCH_SECONDS"):
        environment()


def test_uvicorn_takes_only_its_address_from_the_environment(monkeypatch):
    monkeypatch.setenv("UVICORN_HOST", "192.0.2.15")
    monkeypatch.setenv("UVICORN_PORT", "8100")
    environment()
    monkeypatch.setenv("UVICORN_FORWARDED_ALLOW_IPS", "*")

    with pytest.raises(ValidationError, match="UVICORN_FORWARDED_ALLOW_IPS"):
        environment()


def test_plain_http_to_another_machine_stops_the_start():
    with pytest.raises(ValidationError, match="https"):
        environment(jwks_url="http://elsewhere.test/x")


def test_plain_http_to_this_machine_is_allowed():
    settings = environment(jwks_url="http://127.0.0.1:8000")

    assert settings.jwks_url is not None
    assert settings.jwks_url.host == "127.0.0.1"


def test_trusted_proxies_are_addresses(monkeypatch):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "192.0.2.0/24, 127.0.0.1")

    settings = environment()

    assert [str(net) for net in settings.trusted_proxies] == [
        "192.0.2.0/24",
        "127.0.0.1/32",
    ]


@pytest.mark.parametrize(
    "value", ["*", "192.0.2.0/24,*", "gateway.local", "0.0.0.0/0", "192.0.2.1,::/0"]
)
def test_trusting_anyone_stops_the_start(monkeypatch, value):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", value)

    with pytest.raises(ValidationError, match="FORWARDED_ALLOW_IPS"):
        environment()


def test_metrics_listen_on_this_machine_unless_the_environment_says(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_PROMETHEUS_HOST", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_PROMETHEUS_PORT", raising=False)
    default = environment()
    monkeypatch.setenv("OTEL_EXPORTER_PROMETHEUS_HOST", "192.0.2.15")
    monkeypatch.setenv("OTEL_EXPORTER_PROMETHEUS_PORT", "9465")
    chosen = environment()

    assert (default.metrics_host, default.metrics_port) == ("127.0.0.1", 9464)
    assert (chosen.metrics_host, chosen.metrics_port) == ("192.0.2.15", 9465)


@pytest.mark.parametrize("port", ["80", "65536", "nine"])
def test_a_wrong_metrics_port_stops_the_start(monkeypatch, port):
    monkeypatch.setenv("OTEL_EXPORTER_PROMETHEUS_PORT", port)

    with pytest.raises(ValidationError, match="OTEL_EXPORTER_PROMETHEUS_PORT"):
        environment()


def test_the_stand_name_is_a_plain_word(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "Prod / main")

    with pytest.raises(ValidationError, match="DEPLOYMENT_ENVIRONMENT"):
        environment()


def test_without_a_card_gigaams_own_batches_go_by_parts():
    """Smaller batches of our own would change the texts (ADR 0024)."""
    assert ON_CPU.segmentation == Segmentation()
    assert 0 < (ON_CPU.batching.long_items or 0) < ON_CPU.segmentation.fr_batch_size


def test_a_wrong_number_stops_the_start():
    with pytest.raises(ValidationError, match="max_body_bytes"):
        Limits(max_body_bytes=10)


def test_room_for_less_than_one_upload_stops_the_start():
    """The largest upload would wait for it forever."""
    with pytest.raises(ValidationError, match="max_bodies_bytes"):
        Limits(max_body_bytes=2048, max_bodies_bytes=1024)


@pytest.mark.parametrize("language", ["auto", "kk", "ru-kk"])
def test_the_default_language_is_a_tag(language):
    assert Model(default_language=language).default_language == language


def test_a_default_language_that_is_not_a_tag_stops_the_start():
    with pytest.raises(ValidationError, match="default_language"):
        Model(default_language="Kazakh")


KEY = "k" * 32


def test_the_gateway_key_alone_lets_the_service_start(monkeypatch):
    monkeypatch.setenv("ASR_API_KEY", KEY)

    settings = Environment(model_path=FOLDER)

    assert settings.jwks_url is None
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == KEY
    assert KEY not in repr(settings)


def test_a_service_nobody_may_enter_does_not_start():
    with pytest.raises(ValidationError, match="no way in"):
        Environment(model_path=FOLDER)


def test_the_issuer_without_its_keys_stops_the_start():
    with pytest.raises(ValidationError, match="go together"):
        Environment(token_issuer=ISSUER, api_key=KEY, model_path=FOLDER)


def test_a_short_gateway_key_stops_the_start():
    with pytest.raises(ValidationError, match="api_key"):
        environment(api_key="k" * 31)
