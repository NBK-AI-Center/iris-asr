"""Settings: secrets and addresses come from the environment, the rest is code.

pydantic checks every value when the process starts: a wrong one stops the start.
Everything that changes what the model writes lives here, under version control:
the model's language, the cut of long records, the decoder of audio (ADR 0002).
"""

import os
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    IPvAnyNetwork,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PREFIX = "ASR_"
# uvicorn reads any of its options from a variable with this prefix. Only its address
# may come from there: UVICORN_FORWARDED_ALLOW_IPS=* would pass by the proxy check.
SERVER_PREFIX = "UVICORN_"
SERVER_ADDRESS = frozenset({"UVICORN_HOST", "UVICORN_PORT"})
# Plain http is allowed only to this machine: in production a mesh sidecar listens
# there and encrypts the rest of the way. pydantic writes IPv6 in brackets.
LOOPBACK = frozenset({"localhost", "127.0.0.1", "[::1]"})


class Environment(BaseSettings):
    """Everything the API process reads from the environment."""

    # env_ignore_empty: a variable left empty, as in .env.example, takes the default.
    model_config = SettingsConfigDict(
        env_prefix=PREFIX, frozen=True, hide_input_in_errors=True, env_ignore_empty=True
    )

    # The identity service's public keys (JWKS) and the issuer its tokens name:
    # callers with a short JWT, such as the gateway. Both or neither.
    jwks_url: AnyHttpUrl | None = None
    token_issuer: str | None = Field(default=None, min_length=1)
    # The key of the model gateway (LiteLLM), which cannot fetch short tokens: it
    # sends this key as its Bearer token (ADR 0009). secrets.token_urlsafe(32).
    api_key: SecretStr | None = Field(default=None, min_length=32)
    # Where the model lies: a folder of the Hugging Face layout (config.json,
    # model.safetensors, tokenizers, vad.safetensors, vad_config.json).
    model_path: Path
    # The OpenTelemetry collector, under its standard name. Inside the mesh plain
    # http://otel-collector...:4317 is fine: the mesh adds mTLS. Unset: spans go to
    # stderr, for a developer machine only.
    otlp_endpoint: AnyHttpUrl | None = Field(
        default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    # The environment, such as dev, test or prod: traces carry it as
    # deployment.environment.name. The collector reads the same variable.
    deployment_environment: str = Field(
        default="local",
        pattern=r"^[a-z][a-z0-9-]*$",
        validation_alias="DEPLOYMENT_ENVIRONMENT",
    )
    # The gateway's addresses or subnets: only they may name the client in
    # X-Forwarded-For. uvicorn reads this variable itself; the start checks it here.
    # Unset, uvicorn trusts only 127.0.0.1.
    trusted_proxies: Annotated[list[IPvAnyNetwork], NoDecode] = Field(
        default_factory=list, validation_alias="FORWARDED_ALLOW_IPS"
    )
    # Where Prometheus reads /metrics, under the OpenTelemetry names. Unset: port 9464
    # of this machine only. The image listens on every interface of its container.
    metrics_host: str = Field(
        default="127.0.0.1",
        min_length=1,
        validation_alias="OTEL_EXPORTER_PROMETHEUS_HOST",
    )
    metrics_port: int = Field(
        default=9464,
        ge=1024,
        le=65535,
        validation_alias="OTEL_EXPORTER_PROMETHEUS_PORT",
    )

    @field_validator("jwks_url")
    @classmethod
    def tls_only(cls, url: AnyHttpUrl | None) -> AnyHttpUrl | None:
        """An outside system is reached over TLS; plain http only on this machine.

        A forged key list over plain http would let anyone sign tokens.
        """
        if url is not None and url.scheme != "https" and url.host not in LOOPBACK:
            raise ValueError("an outside system needs https://")
        return url

    @field_validator("model_path")
    @classmethod
    def model_exists(cls, path: Path) -> Path:
        """A folder of the Hugging Face layout (inference/loader.py)."""
        if not path.is_dir():
            raise ValueError("no model folder at this path")
        return path

    @field_validator("trusted_proxies", mode="before")
    @classmethod
    def proxy_list(cls, value: object) -> object:
        """uvicorn's format: 192.0.2.0/24,127.0.0.1. A star would trust anyone."""
        if not isinstance(value, str):
            return value
        proxies = [part.strip() for part in value.split(",") if part.strip()]
        if "*" in proxies:
            raise ValueError("* trusts anyone: list the gateway's addresses")
        return proxies

    @field_validator("trusted_proxies")
    @classmethod
    def not_everyone(cls, networks: list[IPvAnyNetwork]) -> list[IPvAnyNetwork]:
        """0.0.0.0/0 and ::/0 are a star by another name."""
        if any(network.prefixlen == 0 for network in networks):
            raise ValueError("a /0 network trusts anyone: list the gateway's addresses")
        return networks

    @model_validator(mode="after")
    def a_way_in(self) -> Self:
        """Tokens, the gateway's key, or both; never a service anyone may call."""
        if (self.jwks_url is None) != (self.token_issuer is None):
            raise ValueError("ASR_JWKS_URL and ASR_TOKEN_ISSUER go together")
        if self.jwks_url is None and self.api_key is None:
            raise ValueError(
                "no way in: set ASR_JWKS_URL and ASR_TOKEN_ISSUER, or ASR_API_KEY"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def only_known_variables(cls, data: Any) -> Any:
        """A typo or a tuning number in the environment stops the start: ours and
        uvicorn's, which reads them before it calls create_app."""
        known = SERVER_ADDRESS | {
            PREFIX + name.upper()
            for name, field in cls.model_fields.items()
            if field.validation_alias is None
        }
        unknown = sorted(
            name
            for name in os.environ
            if name.startswith((PREFIX, SERVER_PREFIX)) and name not in known
        )
        if unknown:
            raise ValueError(
                f"unknown variables {unknown}: the environment holds only secrets "
                "and addresses, the rest is code"
            )
        return data


class Limits(BaseModel):
    """Above these limits the service answers 413 or 503 instead of falling over."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    # An upload is an audio file: an hour of MP3 is about 60 MB.
    max_body_bytes: int = Field(default=64 * 1024 * 1024, ge=1_024)
    # All uploads in memory together, a hundred of the largest. The next one waits
    # unread (ADR 0013).
    max_bodies_bytes: int = Field(default=100 * 64 * 1024 * 1024, ge=1_024)
    # Seconds a body may stand still halfway: then its sender is gone (ADR 0027).
    body_pause_seconds: float = Field(default=30.0, gt=0, le=3_600)
    # Requests at once, the waiting ones too: each holds a socket, and a process may be
    # allowed as few as 1 024 open files.
    max_concurrent_requests: int = Field(default=500, ge=1, le=10_000)
    # Seconds a refused client waits before it tries again (Retry-After).
    retry_after_seconds: int = Field(default=1, ge=1, le=60)

    @model_validator(mode="after")
    def room_for_the_largest(self) -> Self:
        """Without it the largest upload would wait forever."""
        if self.max_bodies_bytes < self.max_body_bytes:
            raise ValueError("max_bodies_bytes must hold a body of max_body_bytes")
        return self


class Model(BaseModel):
    """How the model is loaded. The reference outputs were made with the same values."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    # "cuda" uses the card that CUDA_VISIBLE_DEVICES leaves: one process per card.
    device: Literal["cuda", "cpu"] = "cuda"
    # The encoder in fp16, as gigaam.load_model does by default. Not bf16: ADR 0002.
    fp16_encoder: bool = True
    # A request without a language gets this one. "auto" lets the model guess;
    # a named language is more exact (model card: 2.4% -> 1.4% WER).
    default_language: str = Field(
        default="auto", pattern=r"^[a-z]{2}(-[a-z]{2})*$|^auto$"
    )


class Segmentation(BaseModel):
    """Records longer than 30 s: the arguments of transcribe_longform, at its defaults.

    Another cut gives the model other context, another batch other rounding, so other
    texts (ADR 0002, 0012).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    merge_gap: float = Field(default=0.7, ge=0)
    pad: float = Field(default=0.2, ge=0)
    strict_limit_duration: float = Field(default=30.0, gt=0, le=30.0)
    threshold: float = Field(default=0.5, gt=0, lt=1)
    neg_threshold: float = Field(default=0.35, gt=0, lt=1)
    min_speech_duration: float = Field(default=0.1, ge=0)
    min_silence_duration: float = Field(default=0.1, ge=0)
    vad_batch_size: int = Field(default=32, ge=1, le=1024)
    # Pieces of one record in one batch.
    fr_batch_size: int = Field(default=16, ge=1, le=1024)


class Batching(BaseModel):
    """How short records of different requests share one pass of the model."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    # Seconds of audio in a shared batch, padding included (items x longest item). Less
    # than gigaam's own largest batch, 16 pieces of 30 s: beside the batch the encoder
    # hears, the card holds the frames of the one searched and a piece alone, and all
    # of it fits in the memory gigaam takes (measured on an H200: 1.3 MiB a second).
    max_batch_seconds: float = Field(default=450.0, gt=0)
    max_batch_items: int = Field(default=128, ge=1, le=1024)
    # Pieces of a long record the model takes at once: a part of gigaam's batch. None:
    # all of it, as gigaam does.
    long_items: int | None = Field(default=None, ge=1, le=1024)
    # How far another shape of a batch may move the lead of one label over another. A
    # closer choice is computed once more, alone (ADR 0012).
    rounding_noise: float = Field(default=0.05, ge=0, le=10)
    # Seconds of audio the service may owe texts for. Above it no more records are
    # decoded: they wait as the small files they came as (ADR 0013).
    max_queue_seconds: float = Field(default=4 * 3600.0, gt=0)
    # Seconds of one batch, 0.2 as a rule, after which the card counts as hung.
    batch_timeout: float = Field(default=60.0, gt=0, le=3_600)


class Audio(BaseModel):
    """Limits of one record."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    max_seconds: float = Field(default=3 * 3600.0, gt=0)
    # Seconds ffmpeg may spend on one file before the request fails. 3 hours of Opus
    # take 30 s of a fast core, and several times more on a busy server.
    decode_timeout: float = Field(default=300.0, gt=0, le=3_600)
    # Of them, seconds until its first 30 s are read: 0.1 as a rule. A file made to take
    # longer would hold a place that short records need (ADR 0027).
    look_timeout: float = Field(default=30.0, gt=0, le=3_600)
    # Long records decoded and cut at once; each holds up to max_seconds of float32.
    # Beside them as many files are read up to 30 s: the short ones never wait for them.
    decode_workers: int = Field(default=4, ge=1, le=64)
    # And so many more long records, if they are quick to read: a call does not wait
    # until hours of sound are read (ADR 0027).
    quick_workers: int = Field(default=2, ge=0, le=64)
    # Quick to read: at most so many bytes, ten minutes at 128 kbit/s, or a WAV. A wrong
    # guess costs time, never a text.
    quick_bytes: int = Field(default=10 * 1024 * 1024, ge=0)


class Stream(BaseModel):
    """The streamed answer of a file (api/v1/transcriptions, stream=true)."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    # A ping at least this often while the model works: the client sees the work go
    # on, and proxies do not close a quiet connection.
    ping_seconds: float = Field(default=2.0, gt=0, le=30)


class Tokens(BaseModel):
    """How the tokens of the identity service are checked."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    audience: str = Field(default="asr", min_length=1)
    # Seconds of clock difference allowed between the services.
    leeway_seconds: int = Field(default=10, ge=0, le=60)
    # Keys are trusted this long, then fetched again.
    keys_cache_seconds: float = Field(default=300, ge=1, le=3_600)
    # A token with an unknown key id makes a new fetch at most this often.
    keys_refresh_seconds: float = Field(default=30, ge=0, le=3_600)
    keys_timeout: float = Field(default=2, gt=0, le=10)


class Telemetry(BaseModel):
    """Metrics and traces; see api/observability.py."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    # False: no /metrics server, for tests that build many apps in one process. Where
    # it listens is an address, so the environment names it (Environment).
    serve_metrics: bool = True
    # Ports /metrics may take, from the one the environment names: the first free one.
    # Several replicas on one machine need several (cluster.py).
    metrics_ports: int = Field(default=1, ge=1, le=64)
    # Share of traces kept. The first service of a trace decides for the rest.
    trace_sample_ratio: float = Field(default=1.0, ge=0, le=1)


class Settings(BaseModel):
    """Everything that is neither a secret nor an address. It changes by a commit."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    service_name: str = Field(default="asr", pattern=r"^[a-z][a-z0-9_]*$")
    model: Model = Field(default_factory=Model)
    segmentation: Segmentation = Field(default_factory=Segmentation)
    batching: Batching = Field(default_factory=Batching)
    audio: Audio = Field(default_factory=Audio)
    stream: Stream = Field(default_factory=Stream)
    limits: Limits = Field(default_factory=Limits)
    telemetry: Telemetry = Field(default_factory=Telemetry)
    tokens: Tokens = Field(default_factory=Tokens)


# A machine without a card (ADR 0024). A CPU moves the weights before each product, for
# one frame as for thousands: a minute of audio shares that price, and more of it would
# only make the first text wait.
ON_CPU = Settings(
    model=Model(device="cpu"),
    batching=Batching(
        max_batch_seconds=60,
        max_batch_items=16,
        long_items=2,
        # fp32 rounds 8,000 times finer than the fp16 of a card.
        rounding_noise=0.002,
        # The audio that waits lies in the memory of the machine.
        max_queue_seconds=3_600,
        # A slow computer is not a card that hangs.
        batch_timeout=600,
    ),
    # Files are read much faster than a CPU transcribes them, and what is read lies in
    # the same memory.
    audio=Audio(decode_workers=1, quick_workers=1),
    # Eight of the largest uploads.
    limits=Limits(max_bodies_bytes=8 * 64 * 1024 * 1024),
)
