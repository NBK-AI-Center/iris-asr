"""Audio files for tests, made in memory or with ffmpeg."""

import io
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile

RATE = 16_000
FFMPEG = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"


def wav(samples: np.ndarray, rate: int = RATE, subtype: str = "PCM_16") -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def encode(source: Path, target: Path, *options: str) -> Path:
    """A file of another format, made by ffmpeg from a WAV."""
    command = [FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-i", str(source)]
    subprocess.run([*command, *options, str(target)], check=True)  # noqa: S603 - fixed arguments
    return target


def held_ffmpeg(folder: Path, samples: np.ndarray, seconds: float) -> Path:
    """A stand-in for ffmpeg: it writes the first seconds of the samples, then waits
    for a file "go" beside it before it writes the rest. It keeps its pid beside it."""
    raw, go, pid = folder / "samples.f32", folder / "go", folder / "pid"
    raw.write_bytes(samples.astype("<f4").tobytes())
    first = int(seconds * RATE) * 4
    fake = folder / "ffmpeg"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        f"open({str(pid)!r}, 'w').write(str(os.getpid()))\n"
        f"data = open({str(raw)!r}, 'rb').read()\n"
        f"sys.stdout.buffer.write(data[:{first}])\n"
        "sys.stdout.flush()\n"
        f"while not os.path.exists({str(go)!r}):\n"
        "    time.sleep(0.01)\n"
        f"sys.stdout.buffer.write(data[{first}:])\n"
    )
    fake.chmod(0o755)
    return fake


def flac(folder: Path) -> Path:
    """A file the decoder takes: the stand-in for ffmpeg writes the samples."""
    source = folder / "source.wav"
    soundfile.write(source, np.zeros(RATE, np.float32), RATE, subtype="PCM_16")
    return encode(source, folder / "record.flac", "-c:a", "flac")
