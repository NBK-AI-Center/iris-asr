# Two stages: the first installs the locked dependencies with uv, the second only runs them.
# Images are pinned by digest. A new digest after a version change:
#   docker buildx imagetools inspect python:3.14.11-slim-trixie
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

FROM python:3.14.11-slim-trixie@sha256:4f5e968fa5626f4e8cd05b669f930d985d25643c98017d71e4a013f42c5debe0 AS build
COPY --from=uv /uv /usr/local/bin/uv
# git: gigaam comes from its repository at the pinned commit (ADR 0004).
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git > /dev/null \
    && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# --build-arg EXTRAS="--extra ray": the image for a Ray cluster (ADR 0025).
ARG EXTRAS=""
# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project $EXTRAS
COPY src ./src
RUN uv sync --locked --no-dev --no-editable $EXTRAS

FROM python:3.14.11-slim-trixie@sha256:4f5e968fa5626f4e8cd05b669f930d985d25643c98017d71e4a013f42c5debe0
# ffmpeg decodes every format but plain WAV (inference/audio.py). From Debian trixie.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg > /dev/null \
    && rm -rf /var/lib/apt/lists/*
# PYTHON_DISABLE_REMOTE_DEBUG: nobody attaches a debugger to the running process (PEP 768).
# PYTORCH_CUDA_ALLOC_CONF: batches change shape all the time; expandable segments keep the
# card's memory from fragmenting. It changes where tensors live, never what they hold.
# OMP_NUM_THREADS: the card computes, the CPU only copies audio. PyTorch would start a
# thread per core of the server for that, in every thread of ours.
# TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT: every thread keeps a cuDNN plan for each shape of a
# convolution, up to 10000 of them, and records come in any length. 3000 bounds the memory
# they hold; a plan built again is the same plan.
# TORCH_CUDNN_SDPA_DEPRIORITIZED: on the H200 torch 2.15 attends through cuDNN, which builds
# plans for each new length, about 0.8 s at its first request (ADR 0017). Efficient
# attention, which torch chose by itself up to 2.10, has its kernels built already. The
# reference in this image attends the same way, so gigaam's own batches keep its bits.
ENV PATH=/app/.venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHON_DISABLE_REMOTE_DEBUG=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS=4 TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=3000 \
    TORCH_CUDNN_SDPA_DEPRIORITIZED=1
# Where the API and /metrics listen: uvicorn's own variables and OpenTelemetry's
# (settings/). In the container both take every interface; which ports of the server
# lead to them is the deployment's choice (compose: PUBLISH and METRICS).
ENV UVICORN_HOST=0.0.0.0 UVICORN_PORT=8000 \
    OTEL_EXPORTER_PROMETHEUS_HOST=0.0.0.0 OTEL_EXPORTER_PROMETHEUS_PORT=9464
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
USER 65532:65532
# 8000: the API, behind the gateway. 9464: /metrics for the collector, never public.
EXPOSE 8000 9464
# One server process per GPU: CUDA_VISIBLE_DEVICES picks the card. The model is not in
# the image: ASR_MODEL_PATH names a read-only volume (README, "Image").
# Behind the gateway the deployment sets FORWARDED_ALLOW_IPS to the gateway's subnet:
# uvicorn takes the client's address from X-Forwarded-For only from there. Never "*".
# --timeout-keep-alive: LiteLLM keeps an idle connection for 15 s, before 1.107 for 120 s.
# If the service closed it first (uvicorn: 5 s), a request sent on it would be lost.
CMD ["uvicorn", "asr.main:create_app", "--factory", "--proxy-headers", "--no-access-log", "--no-server-header", "--timeout-keep-alive", "130", "--timeout-graceful-shutdown", "20"]
