"""Audio files for tests, made in memory or with ffmpeg."""

import io
import shutil
import subprocess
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
