<p align="center">
  <img src="assets/banner.svg" alt="Iris ASR: speech recognition for Kazakh, Russian and English" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-1c6b6f"></a>
  <img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-1c6b6f">
  <a href="https://huggingface.co/ddcnb/Iris-ASR-0.8B"><img alt="Model: Iris-ASR-0.8B" src="https://img.shields.io/badge/model-Iris--ASR--0.8B-1c6b6f"></a>
  <img alt="API: OpenAI-compatible" src="https://img.shields.io/badge/API-OpenAI--compatible-1c6b6f">
</p>

**Iris ASR** is the speech recognition service of the NBK AI Center, National Bank of Kazakhstan. It serves
[Iris-ASR-0.8B](https://huggingface.co/ddcnb/Iris-ASR-0.8B), our model for Kazakh, Russian and English, through
an OpenAI-compatible API.

The weights are the ones on Hugging Face; only the inference around them is new. Throughout, the *base model*
means the same weights run the standard way, by the official inference code with its defaults. On every
recording of our test sets, Iris ASR returns the same transcript as the base model, on average 14.8 times faster
on short recordings and 3.7 times faster on long ones.
Requests of many users share one pass of the GPU, and any piece whose text a shared batch could have changed is
computed again the way the base model computes it.

## Demo

https://github.com/user-attachments/assets/fe701275-4008-4f5f-8256-0b14df35b03a

On the left is the base model with its standard inference code, on the right Iris ASR. They ran one after the other on
one NVIDIA H200, on the same recordings, and the video replays what each terminal printed. It shows the 2-hour
recording in real time and fast-forwards the 2,278 short ones 20 times. The transcripts are identical.

## Results

<p align="center">
  <img src="assets/speed.svg" alt="Time to transcribe 8.1 hours of audio on one NVIDIA H200, average of three runs. Short recordings: base model 183.5 s, Iris ASR 12.4 s, 14.8 times faster. Long recordings: 38.7 s and 10.4 s, 3.7 times faster." width="100%">
</p>

### Speed

| One NVIDIA H200 | Run 1 | Run 2 | Run 3 | Average |
|---|---|---|---|---|
| Short recordings: 2,278 files, 8.1 h of audio | 14.6× | 15.1× | 14.8× | **14.8× faster** |
| Long recordings: 13 files, 8.1 h of audio | 3.71× | 3.77× | 3.71× | **3.7× faster** |

Each figure is the base model's time divided by Iris ASR's, on the same audio.

### One recording

How long one client waits while nothing else runs on the GPU:

| Length of the recording | Base model | Iris ASR, the whole transcript | Iris ASR, the first text of a stream |
|---|---|---|---|
| 1 min | 0.13 s | 0.06 s | 0.05 s |
| 10 min | 0.80 s | 0.33 s | 0.20 s |
| 35 min | 2.9 s | 0.96 s | 0.21 s |
| 1 h | 5.2 s | 1.6 s | 0.22 s |
| 2 h | 9.1 s | 3.1 s | 0.49 s |

The recordings are MP3 files, 16 kHz mono. Iris ASR answers through HTTP; the base model's time is that of its own
call, for the 2-hour recording through HTTP too.

The first text of a stream depends on the speech, not only on the length. Three recordings of 2 hours gave it after
0.27, 0.43 and 0.49 s, and the table has the slowest. The one of 0.43 s has no pauses over 0.7 s between its
sentences; a recording of 35 minutes of that kind gave its first text after 0.37 s. In the one of 0.49 s a choice
among the first pieces was too close, so the base model's own search made it, and that took 0.2 s.

### Quality

Every transcript matched the base model's, in every run: 2,278 of 2,278 short recordings and 13 of 13 long ones.
So did 8,364 more recordings (27.3 h) from the train split of FLEURS. The word error rate is therefore the same for
both, here against the FLEURS transcripts of the test split:

| Word error rate, % | All | Kazakh | Russian | English |
|---|---|---|---|---|
| Short recordings | 4.093 | 4.216 | 2.921 | 5.181 |
| Long recordings | 4.885 | 4.469 | 3.086 | 7.178 |

### Latency through the API

On one NVIDIA H200, through HTTP. No request was refused, and no transcript differed from the base model's. The
load generator ran on the same 4 CPU threads as the service.

All 2,278 short recordings, sent 128 at a time to both sides through HTTP, took Iris ASR 15.9 s and
the base model, which takes one recording after another, 190.3 s.

| Load | Half of the answers within | 95 % within |
|---|---|---|
| Short recordings, one at a time | 0.03 s | 0.04 s |
| Short recordings, 16 clients at once | 0.15 s | 0.31 s |
| Short recordings, 64 clients at once | 0.42 s | 0.88 s |
| Short recordings, 128 clients at once | 0.80 s | 1.60 s |
| Short recordings, 200 clients at once | 1.20 s | 2.80 s |
| Long recordings, one at a time | 1.08 s | 1.52 s |
| All 13 long recordings at once | 8.28 s | 9.47 s |
| Short recordings, 16 clients at once, while all 13 long recordings run | 0.26 s | 0.72 s |

### GPU memory

| Peak GPU memory | Base model | Iris ASR |
|---|---|---|
| Short recordings | 1.56 GiB | 2.04 GiB |
| Long recordings | 2.11 GiB | 2.04 GiB |

On short recordings Iris ASR holds more at once: one shared batch carries the audio of many requests.

**Method.** The base model ran in its official inference code at
[the commit this service pins](backend/pyproject.toml), with its own defaults: both of its output heads, a recording
of up to 30 s alone, a longer one cut by its voice detector and decoded 16 pieces at a time. Iris ASR runs one head,
the one it answers with. With that head alone the base model takes 3.9 s for the 1-hour recording, not 5.2 s.

Both ran on one H200 with the same weights and the same audio: the test split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) in Kazakh, Russian and English, and 13 long recordings that
join its files, up to 200 in each. The language was left to the model (`auto`). Every file was read once before the
runs. Then the base model and the service took turns, the order switching each round, so that neither a cold disk nor
a slow drift of the server helped one side. Times include reading the files.

> [!NOTE]
> All figures are from the NVIDIA H200. The numbers will differ on other GPUs. On a new kind of GPU, run the
> [comparison](#how-transcripts-stay-identical) before production.

### Measure it yourself

`asr-transcribe` runs the base model or the service's path over a folder of recordings, and its last line gives
the time, RTFx and peak GPU memory of the run. The short recordings of the tables are the test split of FLEURS in
three languages, 1.4 GB to download. The long ones join those files 200 at a time, in name order. With the
service set up as in [Quick start](#quick-start), and ffmpeg:

```sh
mkdir -p long
for lang in kk_kz ru_ru en_us; do
  hf download google/fleurs data/$lang/audio/test.tar.gz --repo-type dataset --local-dir fleurs
  tar -xzf fleurs/data/$lang/audio/test.tar.gz -C fleurs/data/$lang/audio
  rm fleurs/data/$lang/audio/test.tar.gz
  find fleurs/data/$lang -name '*.wav' | LC_ALL=C sort | sed "s|.*|file '../&'|" | split -l 200 - long/$lang-
done
for list in long/*-??; do    # 13 long recordings: 5 in Kazakh, 4 in Russian, 4 in English
  ffmpeg -nostdin -v error -y -f concat -safe 0 -i "$list" -c:a libmp3lame -b:a 64k "$list.mp3" && rm "$list"
done

docker compose stop asr    # the GPU for the measurement alone
# As your own user, so the container reads your files whatever their mode
run() { docker compose run --rm -T -u "$(id -u):$(id -g)" -v "$PWD:/work:ro" asr "$@"; }
for set in fleurs long; do
  run asr-transcribe /work/$set --model /model --reference > $set-base.jsonl   # the base model
  run asr-transcribe /work/$set --model /model > $set-iris.jsonl               # Iris ASR
  run asr-compare /work/$set-base.jsonl /work/$set-iris.jsonl --exact          # the same transcripts
done
docker compose start asr
```

Times vary from run to run: repeat the pairs a few times, switching the order. Without Docker, stop the service
and run the pairs in the shell of [Without Docker](#without-docker):

```sh
for set in fleurs long; do
  .venv/bin/asr-transcribe ../$set --model "$ASR_MODEL_PATH" --reference > ../$set-base.jsonl
  .venv/bin/asr-transcribe ../$set --model "$ASR_MODEL_PATH" > ../$set-iris.jsonl
  .venv/bin/asr-compare ../$set-base.jsonl ../$set-iris.jsonl --exact
done
```

`asr-latency` times a running service as its clients see it: the first text of a stream, the whole text, the
longest wait between two texts, and the answer without a stream. Start the service as in
[Without Docker](#without-docker), then, from the same shell:

```sh
.venv/bin/asr-latency ../long --url "http://127.0.0.1:$UVICORN_PORT/api/asr/v1"
```

It exits with 1 if a request failed or if the stream and the plain answer gave different texts.

## How it works

<p align="center">
  <img src="assets/flow.svg" alt="How a request goes through Iris ASR. The API decodes the upload with ffmpeg. A recording of up to 30 s goes to the batch queue; a longer one is first cut by the voice detector, as the base model cuts it. Batches go through the fp16 encoder and the greedy RNN-T search on the GPU. A sure piece goes into the transcript; a close call is recomputed alone, as the base model computes it." width="100%">
</p>

- **Shared batches.** Short recordings that arrive while the GPU is busy wait for its next pass. The next batch
  takes the one that waited longest and as many others of about its length as fit: up to 450 seconds of audio in
  one pass. Long recordings go in the base model's own batches of 16 pieces and take turns with the shared ones,
  so a voice message never waits behind a meeting. The first batch of a new long recording goes before the next
  ones of the others, at most eight in a row: its reader has no text yet.
- **The same transcripts in any batch.** On a GPU, fp16 rounds the last bit differently in batches of different
  shapes, and a close choice between two labels can turn over. The batched search measures how far each choice
  led. A piece with a choice inside the rounding noise is computed again alone, exactly as the base model
  computes it, and no new shared batch starts while such a piece waits. Long recordings run the base model's own
  batches, and where a choice is close there, its own search decides, beside the batches that follow. A rare tie
  can still slip past the check: we estimate one short recording in 80,000 to 200,000.
- **The search of a whole batch runs on the GPU.** The base model's search moves each piece through Python lists.
  Here all pieces of a batch move together as tensors, and the CPU looks at the GPU only once every few steps.
  The GPU records these steps when the service starts and repeats them with one command (CUDA Graphs), so the CPU
  does not send each of them again.
- **One command between two matrix products.** PyTorch sends the GPU a command for almost every addition and
  multiplication, and each reads the whole batch from memory and writes it back. Here one command of our own does
  everything between two matrix products, so about a third of the commands are left. The products themselves,
  attention and the convolutions stay PyTorch's. Our commands round after every step, as PyTorch's do, so the bits
  stay the same. The service builds them for its GPU when it starts and proves them there on noise: the encoder's
  output bit for bit, the search by its labels and by how far each one led. If they differ, or the GPU does not take
  the commands, the base model's own steps run, slower and with the same transcripts. The log line `model ready`
  names what runs: `kernels-fp16`, or `torch-fp16` if any of our commands did not pass.
- **Encoder and search as a conveyor.** The encoder is large GPU commands, the search thousands of small ones.
  Each has a thread and a CUDA stream of its own, so the search of one batch runs while the encoder runs
  the next. A batch is sent while the GPU still computes the one before, so the GPU does not wait in between.
- **Only what is served is computed.** The model has two output heads; the service runs only `e2e`, the one it
  answers with.
- **Nothing else stands in the GPU's way.** ffmpeg decodes into memory at a lower CPU priority, the voice
  detector has a CUDA stream of its own, and attention runs without cuDNN, so a new audio length does not wait
  while cuDNN builds a plan for it.
- **A call does not wait for hours of audio.** Four long recordings are decoded at once, and two more if they are
  quick to read: up to 10 MB, or a WAV.
- **A full queue refuses nobody.** The queue counts the audio it owes, not requests. At four hours of owed audio
  the decoding of long recordings pauses, the next ones wait as the compressed files they came as, and short
  recordings pass beside them. Only above 500 requests at once does the service answer `503` with `Retry-After`,
  before the upload is read.

### How transcripts stay identical

Every change to the model's path (audio decoding, cutting, precision, batching, library versions) passes one gate:
the base model and the service run over the same real recordings, and every transcript must match character for
character. Run it inside the image, where both compute attention the same way, or in a `uv sync` environment on a GPU
machine with `TORCH_CUDNN_SDPA_DEPRIORITIZED=1` set, as the image sets it:

```sh
asr-transcribe set.jsonl --model models/iris-asr-0.8b --reference --out base.jsonl   # the base model
asr-transcribe set.jsonl --model models/iris-asr-0.8b --out iris.jsonl               # the service's path
asr-compare base.jsonl iris.jsonl --exact --truth set.jsonl --by language
```

A manifest names one recording per line: `{"path": "a.wav", "language": "kk", "text": "the true transcript"}`.
`asr-compare` prints the share of identical transcripts and the word error rate of both runs by group. It exits
with 1 if any transcript differs or the error rate grew in any group. The tests check the same in miniature: the
GPU commands (built for the CPU), the batched search and its word times, the audio decoder and the cut, each
against the base model's own.

Computing close calls again costs time, and we pay it on purpose. On the 2,263 short recordings of up to 30 s,
about 280 pieces (12 %) were computed again in each run, and 2 or 3 of them changed. Without that second pass the run
takes 6.9 s instead of 12.4 s, and 2 or 3 transcripts differ from the base model's.

## Quick start

You need a Linux server with an NVIDIA GPU and driver 580 or newer (CUDA 13), Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and access to the model: accept its terms on [Hugging Face](https://huggingface.co/ddcnb/Iris-ASR-0.8B). For a
computer without a GPU, see [Without a GPU](#without-a-gpu).

```sh
git clone https://github.com/NBK-AI-Center/iris-asr.git && cd iris-asr

# The model. hf is Hugging Face's CLI: curl -LsSf https://hf.co/cli/install.sh | bash
hf auth login
hf download ddcnb/Iris-ASR-0.8B --local-dir models/iris-asr-0.8b
chmod -R a+rX models

# Settings: a random key of 43 characters in ASR_API_KEY
cp .env.example .env && chmod 600 .env
sed -i.bak "s|^ASR_API_KEY=.*|ASR_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')|" .env
rm .env.bak

docker compose up -d    # the published image; --build makes it here from backend/
docker compose ps       # healthy once the model has loaded and warmed up
```

Transcribe a file:

```sh
export ASR_API_KEY="$(sed -n 's/^ASR_API_KEY=//p' .env)"
curl http://127.0.0.1:8000/api/asr/v1/audio/transcriptions \
  -H "Authorization: Bearer $ASR_API_KEY" \
  -F file=@speech.mp3 -F model=iris-asr -F language=kk
```

```json
{"text": "...", "usage": {"type": "duration", "seconds": 4.2}}
```

With the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/api/asr/v1", api_key="<ASR_API_KEY>")
with open("speech.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(model="iris-asr", file=audio, language="kk")
print(result.text)
```

With `stream=true` the answer starts at once, and the text comes as server-sent events while the model works. A
recording over 30 s is cut while ffmpeg still decodes it, so its first text comes before the rest of the file is
decoded:

```sh
curl -N http://127.0.0.1:8000/api/asr/v1/audio/transcriptions \
  -H "Authorization: Bearer $ASR_API_KEY" \
  -F file=@meeting.m4a -F model=iris-asr -F stream=true
```

```text
data: {"type":"transcript.text.delta","delta":"..."}

: ping

data: {"type":"transcript.text.done","text":"...","usage":{"type":"duration","seconds":3600.0}}
```

The first text of a long recording needs its first 16 pieces. When the speaker pauses for 0.7 s now and then, that
is about the first five minutes of audio. Speech without such pauses, an announcer's or a synthetic one, needs up
to 11 minutes, so a shorter recording of that kind gives its first text almost with the whole.

Through LiteLLM a stream needs LiteLLM 1.110.0 or newer: older versions return all events as one string.

### Just the image

One computer with an NVIDIA GPU is enough, a home one too: the published image runs without the repository and
compose. It needs the same driver and Docker setup as above.

```sh
hf auth login    # once, after accepting the model's terms on Hugging Face
hf download ddcnb/Iris-ASR-0.8B --local-dir models/iris-asr-0.8b && chmod -R a+rX models
export ASR_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker run -d --name iris-asr --gpus all -p 127.0.0.1:8000:8000 \
  -e ASR_API_KEY -e ASR_MODEL_PATH=/model -v "$PWD/models/iris-asr-0.8b:/model:ro" \
  ghcr.io/nbk-ai-center/iris-asr:0.2.0
# The port opens once the model has loaded and warmed up
until curl -sf http://127.0.0.1:8000/health/ready > /dev/null; do
  [ "$(docker inspect -f '{{.State.Running}}' iris-asr)" = true ] || { docker logs --tail 20 iris-asr; break; }
  sleep 2
done
```

Then send files as above: `ASR_API_KEY` is already set in this shell. `docker rm -f iris-asr` stops and removes
the service. On a server, use compose: it adds a health check, log limits, a read-only file system and restarts.

### Without Docker

On a GPU server without Docker, such as a notebook server, run the service with
[uv](https://docs.astral.sh/uv/), git and ffmpeg. uv brings Python 3.14 and the locked dependencies; the
variables are the ones the image sets. With the model downloaded as above (`uvx hf` runs the same CLI without
installing it):

```sh
cd backend
uv sync --locked --no-dev
export ASR_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export ASR_MODEL_PATH="$(realpath ../models/iris-asr-0.8b)"
export TORCH_CUDNN_SDPA_DEPRIORITIZED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  OMP_NUM_THREADS=4 TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=3000
# Two free ports: the API and Prometheus /metrics
export UVICORN_PORT=8000 OTEL_EXPORTER_PROMETHEUS_PORT=9464
.venv/bin/uvicorn asr.main:create_app --factory --no-access-log --timeout-keep-alive 130 > server.log 2>&1 &
server=$!
until curl -sf "http://127.0.0.1:$UVICORN_PORT/health/ready" > /dev/null; do
  kill -0 "$server" 2> /dev/null || { tail -n 20 server.log; break; }
  sleep 2
done
```

Both ports listen on 127.0.0.1 only, so other users of the server cannot reach them. Send the requests above
from the same shell, without the line that reads `.env` and with your port in place of 8000. `kill "$server"`
stops the service once it has finished the requests it has.

The log goes to `server.log`, about 1.6 KB per request: a line of log and, with no collector set, the request's
trace. A million requests make 1.6 GB, so for a long run use compose: it keeps at most 250 MB of log.

### Without a GPU

The same service runs on a CPU, much slower: a long recording takes it minutes. Plan 8 GiB of memory, 3.2 GiB of
it for the weights. With the model and `.env` from [Quick start](#quick-start), on Linux or macOS:

```sh
docker compose -f compose.yaml -f deploy/compose.cpu.yaml up -d --build
```

`--build` makes the image here, for the processor of this computer: the published one is for linux/amd64. The other
compose commands take the same two `-f`. `CORES` in `.env` is the number of cores the model takes, best all
physical cores of the computer.

Without Docker, start the service as in [Without Docker](#without-docker), with `asr.main:create_cpu_app` in place
of `asr.main:create_app` and the number of cores in `OMP_NUM_THREADS`.

The service never moves to a CPU by itself: a lost GPU has to be noticed. The comparison with the base model has
been run on the H200 only. To run it on your CPU, add `--device cpu` to both runs of
[the comparison](#how-transcripts-stay-identical).

## API

`POST /api/asr/v1/audio/transcriptions` takes OpenAI's multipart form. The full contract is
[backend/openapi.json](backend/openapi.json).

| Field | |
|---|---|
| `file` | WAV, MP3, OGG, FLAC, MP4 (M4A) or WebM, up to 64 MB and 3 hours. The type is read from the bytes |
| `model` | Required, as in OpenAI's API. Any name of up to 128 characters: the service runs one model |
| `language` | `kk`, `ru`, `en` or `auto`, the default. A named language is more exact |
| `response_format` | `json` (default), `text`, `verbose_json` with timed segments, `srt` or `vtt` |
| `timestamp_granularities[]` | `segment` or `word`. `verbose_json` always has segments; `word` adds `words` and needs `verbose_json` without a stream |
| `stream` | `true`: server-sent events with the text, for `json`, `text` or `verbose_json`. While the model works, an event or a `: ping` comes at least every 2 s |

Word times are seconds from the start of the file, rounded to the millisecond. Each word starts and ends at the
edge of a model frame, about 40 ms long. In a shared batch an edge may fall one frame earlier or later than the
base model's; the words are the same.

```sh
curl http://127.0.0.1:8000/api/asr/v1/audio/transcriptions \
  -H "Authorization: Bearer $ASR_API_KEY" \
  -F file=@speech.mp3 -F model=iris-asr -F response_format=verbose_json \
  -F "timestamp_granularities[]=word"
```

```json
{"task": "transcribe", "language": "auto", "duration": 4.2, "text": "...",
 "segments": [{"id": 0, "start": 0.0, "end": 4.2, "text": "..."}],
 "words": [{"word": "...", "start": 0.24, "end": 0.64}, {"word": "...", "start": 0.72, "end": 1.2}],
 "usage": {"type": "duration", "seconds": 4.2}}
```

Three fields take only one value. Any other is a 400 that names the field, so a client never takes it as applied.

- `temperature`: only 0. Decoding is greedy, so a file always gets the same transcript.
- `prompt`: only empty. The model has no input for a prompt.
- `chunking_strategy`: only `auto`. A file over 30 s is cut by the voice detector.

Errors are Problem Details (RFC 9457) with OpenAI's `error` object, so OpenAI SDKs raise them as usual. After a
stream has started, a failure is its last event, `error`. The length of a recording is known only as it is
decoded, so in a stream a file over 3 hours ends with `error` after its first texts. An upload that stands still
for 30 s gets a 408. `GET /health/live` and `GET /health/ready` serve the orchestrator.

## Configuration

The service takes only secrets and addresses from its environment. Everything else is a default in
[backend/src/asr/settings/](backend/src/asr/settings/). An `ASR_` variable it does not know stops the start,
and so does a `UVICORN_` one other than the address. `.env` holds those compose passes on and a few of its own:

| Variable | |
|---|---|
| `ASR_API_KEY` | The Bearer key of your clients or gateway, 32 characters or more |
| `ASR_JWKS_URL`, `ASR_TOKEN_ISSUER` | Optional, both or neither: short access tokens (RFC 9068) from your identity service. Header `typ: at+jwt`, EdDSA or ES256, a `kid` from its key list; claims `exp`, `iat`, audience `asr`, a UUID in `sub`, `asr.transcribe` in `roles` |
| `DEPLOYMENT_ENVIRONMENT`, `OTEL_EXPORTER_OTLP_ENDPOINT` | Production: the environment's name, such as `prod`, and its OpenTelemetry collector. With a name set, the service does not start without a collector |
| `FORWARDED_ALLOW_IPS` | Behind a proxy: its subnet, the only one that may set `X-Forwarded-For`. Never `*` |
| `UVICORN_HOST`, `UVICORN_PORT` | Without compose: where the API listens, `127.0.0.1:8000` by default. In the image: port 8000 on every interface of its container |
| `OTEL_EXPORTER_PROMETHEUS_HOST`, `OTEL_EXPORTER_PROMETHEUS_PORT` | Without compose: where Prometheus `/metrics` listens, `127.0.0.1:9464` by default. In the image: port 9464 on every interface of its container |
| `MODEL_DIR` | For compose: the model folder on the server, mounted read-only |
| `GPU` | For compose: the GPU, by its number in `nvidia-smi`. `0` by default |
| `CORES` | For compose [without a GPU](#without-a-gpu): how many cores the model takes. `4` by default |
| `PUBLISH`, `METRICS` | For compose: where the API and Prometheus `/metrics` listen, `127.0.0.1:8000` and `127.0.0.1:9464` by default |
| `TAG` | For compose: the version of the image, such as `0.2.0` |

## In production

- **One service per GPU.** A second GPU gets a copy of the `asr` service with its own `GPU` and ports, behind
  your gateway.
- **Behind TLS.** The service itself speaks plain HTTP. Keep `PUBLISH` on `127.0.0.1` and put your gateway or a
  TLS proxy in front of it, so that keys and audio never cross a network unencrypted.
- **Locked down.** The container runs as an unprivileged user, with a read-only root file system and no
  capabilities. Uploads and transcripts stay in memory: they never reach the disk, the logs or the metrics, and
  a crash writes no core file. ffmpeg gets none of the service's keys, and a forged file cannot make it decode
  more than the length limit.
- **On Kubernetes,** set `enableServiceLinks: false` in the pod: a Service named `asr` would add `ASR_PORT` and
  the like to the environment, and the service does not start on a variable it does not know.
- **On a Ray cluster,** where several models share the GPUs, the service is a Ray Serve application,
  `asr.cluster:app`: a replica is the whole service on one GPU, and Ray adds replicas by the requests and by the
  audio that waits. [deploy/ray/](deploy/ray/) holds the config for `serve deploy` and an example for Kubernetes with
  KubeRay. Build the image with `--build-arg EXTRAS="--extra ray"`: it then also holds HAProxy (GPL 2.0), which comes
  with Ray Serve. Whoever reaches Ray's own ports runs code on the cluster, so keep them closed and set
  `RAY_AUTH_MODE=token`. So far it has run without GPUs, on the small model of the tests, and not on a cluster with
  GPUs.
- **Behind a gateway.** The image keeps an idle connection for 130 s, longer than LiteLLM does. A connection the
  service closes first may lose the request that was just sent on it. Uvicorn's own default is 5 s, so without the
  image start it with `--timeout-keep-alive 130`, as above.
- **Observable.** JSON logs with personal data masked, Prometheus metrics `asr_*` on port 9464, OpenTelemetry
  traces.
- **Image.** Two stages, base images pinned by digest, no weights inside: the model folder is mounted read-only
  and named by `ASR_MODEL_PATH`. GitHub builds it from each version tag and publishes it as
  `ghcr.io/nbk-ai-center/iris-asr`, for linux/amd64, with a signed record of the commit it came from. Check it
  with `gh attestation verify oci://ghcr.io/nbk-ai-center/iris-asr:0.2.0 --repo NBK-AI-Center/iris-asr`.
- **Warm before traffic.** The model loads and warms up before the port opens; the health check gives it up to
  5 minutes.

Prometheus metrics on port 9464:

| Metric | What it shows |
|---|---|
| `asr_audio_seconds_total` | Seconds of audio transcribed |
| `asr_queue_seconds` | Seconds of audio whose text is not written yet |
| `asr_batch_duration_seconds` | Time of one call of the model, by `kind`: `shared`, `exact`, `alone` or `gigaam`, the base model's own search |
| `asr_batch_items` | Pieces in one call of the model, by `kind` |
| `asr_batch_failures_total` | Calls of the model that failed, by `kind` |
| `asr_checked_pieces_total` | Pieces computed again: rounding could have changed their text |
| `asr_corrected_pieces_total` | Checked pieces whose text did change |
| `asr_gigaam_searches_total` | Batches the base model's own search decided: a choice was too close |
| `http_server_request_duration_seconds` | HTTP requests by method, route and status |
| `http_server_active_requests` | HTTP requests being served right now |

## Development

```sh
cd backend
uv sync
uv run ruff format --check && uv run ruff check && uv run mypy && uv run lint-imports
uv run pytest
```

The tests need ffmpeg and a C++ compiler, but no GPU, network or Docker: they run a tiny model of the same
architecture with random weights, and the GPU commands built for the CPU. `uvx pre-commit install` in your clone
turns on gitleaks, which stops a commit that holds a key, a token or a password.

GitHub runs these checks on each push to main, each pull request and each Monday. It also checks that
`backend/openapi.json` matches the code and that no package in `backend/uv.lock` has a known vulnerability.

A release is a tag `vX.Y.Z` that matches the version in `backend/pyproject.toml`, with the same version as `TAG`
in `.env.example`. GitHub then builds the image and publishes it. Run by hand, the workflow only builds it.

```text
backend/
  src/asr/api/         HTTP: the OpenAI-compatible route, access rules, errors, health, telemetry
  src/asr/inference/   the model without HTTP: decode, cut, batch, run, search, join
  src/asr/cli/         asr-transcribe, asr-compare and asr-latency
  src/asr/settings/    the environment and the defaults
  src/asr/cluster.py   the service as a Ray Serve application
  tests/               mirrors src/
  Dockerfile           two stages, base images pinned by digest
compose.yaml           one GPU server
deploy/compose.cpu.yaml  over compose.yaml: a computer without a GPU
deploy/ray/            a Ray cluster, on Kubernetes too
.github/workflows/ci.yml     the checks above, on each push, pull request and Monday
.github/workflows/image.yml  the image: built by GitHub, published from a version tag
.github/dependabot.yml       a pull request each month that updates the pinned actions
.pre-commit-config.yaml  gitleaks before every commit
```

## Design records

Comments in the code cite design records by number, and a few point to our internal deployment notes. The
records, in short:

| Record | Decision |
|---|---|
| ADR 0002 | Faster, never different: every change to the model's path passes the exact comparison with the base model |
| ADR 0003 | `inference/` is the model without HTTP; `cli/` holds the tools for many recordings |
| ADR 0004 | The base model's inference code is pinned to one commit; a new commit repeats the comparison |
| ADR 0008 | Only the `e2e` head is computed |
| ADR 0009 | An OpenAI-compatible API, so gateways such as LiteLLM and the OpenAI SDKs work as they are |
| ADR 0012 | The base model's transcripts in any batch: its own batches where it batches, shared ones with a check of close choices |
| ADR 0013 | A queue that refuses nobody: it counts the audio it owes, and files wait undecoded |
| ADR 0015 | Encoder and search as a conveyor, on threads and CUDA streams of their own |
| ADR 0016 | No antivirus: an upload is never stored or passed on, and the risk is in parsing it, which signatures do not catch |
| ADR 0017 | Attention without cuDNN, for the service and the base model alike |
| ADR 0018 | Word timestamps: the search keeps the frame of every label, and words are timed from those frames as the base model times them |
| ADR 0019 | A long recording is cut and queued while it is decoded, with the base model's own voice detector calls and batches |
| ADR 0020 | A long recording is decoded once unless it has to wait, its first batch goes before the next ones of others, and a batch is sent while the GPU computes the one before |
| ADR 0021 | A stream takes `verbose_json` too: LiteLLM asks for it when its client names no format |
| ADR 0022 | The GPU records the steps of the search once, when the service starts, and repeats them |
| ADR 0023 | Between the matrix products the GPU runs commands of our own that give the same bits. They prove it at every start, or the base model's steps run |
| ADR 0024 | A computer without a GPU runs the same service by a command of its own, and the weights are loaded without a second copy in memory |
| ADR 0025 | On a Ray cluster a replica is the whole service on one GPU, with its own queue and batches |
| ADR 0026 | Close calls do not delay other requests: the base model's own search runs beside the next batches, and no shared batch starts while a doubtful piece waits |
| ADR 0027 | Under load no request gets stuck: long recordings notice a lost GPU too, an upload and the first look at a file have time limits, and a call does not wait for hours of other audio |
| ADR 0028 | Speech without long pauses is cut while it is decoded too, at the base model's own borders |

## Model and data

- [Iris-ASR-0.8B](https://huggingface.co/ddcnb/Iris-ASR-0.8B): the model the service runs. Its card names the model
  it was fine-tuned from, the languages and the license.
- [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google: the audio of the benchmark (CC BY 4.0).

## License

[Apache License 2.0](LICENSE). The model has its own card and terms on
[Hugging Face](https://huggingface.co/ddcnb/Iris-ASR-0.8B).
