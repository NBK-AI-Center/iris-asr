"""Audio as the model hears it: mono float32 at 16 kHz, decoded the way gigaam does.

gigaam reads 16 kHz mono 16-bit WAV with soundfile and the rest with ffmpeg
(utils.AudioDataset); transcribe() sends every file through ffmpeg. Both give the
same numbers for such WAV files: tests/inference/test_audio.py checks it. Another
resampler would give the model another signal, so other texts (ADR 0002).

ffmpeg reads files from outside: it gets the same arguments as gigaam.load_audio, plus
options that change nothing in the samples. It may open local files only (no http://
in a playlist), and only the containers of audio listed below. It gets none of the
service's environment, so none of its secrets.

Sound never touches a disk: it stays in memory. On Linux ffmpeg reads an
upload from a memfd, memory that looks like a file, and writes the samples to another
one; elsewhere, on a developer's machine, these are temporary files. Not to a pipe:
Python reads a pipe 32 KB at a time, and every read takes the GIL from the threads that
feed the card. ffmpeg also runs at a lower priority: it gets the processor they leave.
"""

import io
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

SAMPLE_RATE = 16_000
# Bytes of one float32 sample, as ffmpeg writes them.
SAMPLE_BYTES = 4
FFMPEG = "ffmpeg"
# How far below the service ffmpeg runs: the threads that feed the card come first.
# The system caps a nice value at its maximum.
NICE = 10
# Containers ffmpeg may open. "mov" covers mp4 and m4a, "matroska" covers webm.
FORMATS = "wav,mp3,ogg,flac,mov,matroska"
# What the first bytes of a file say about its type: its name and declared type may lie.
SIGNATURES = (
    (0, b"RIFF", "wav"),
    (0, b"ID3", "mp3"),
    (0, b"OggS", "ogg"),
    (0, b"fLaC", "flac"),
    (4, b"ftyp", "mp4"),
    (0, b"\x1aE\xdf\xa3", "webm"),
)
HEAD_BYTES = 12


class AudioUnsupported(Exception):
    """The first bytes are not of an audio type we accept."""


class AudioUnreadable(Exception):
    """ffmpeg could not decode the file or took too long, or the samples are not
    numbers (NaN, infinity)."""


class AudioTooLong(Exception):
    """The record is longer than the limit."""


@dataclass(frozen=True, slots=True)
class Decoder:
    """Turns a file into samples. The limits come from settings.Audio."""

    max_seconds: float
    timeout: float

    def from_bytes(self, data: bytes) -> np.ndarray:
        """Samples of an uploaded file, read by ffmpeg from memory.

        ffmpeg needs a file it can seek, not a pipe: an m4a keeps its index at the end.
        """
        kind = sniff(data[:HEAD_BYTES])
        if kind is None:
            raise AudioUnsupported
        if kind == "wav" and (samples := self._wav(io.BytesIO(data))) is not None:
            return self._checked(samples)
        with file_of(data) as (path, descriptors):
            return self._checked(self._ffmpeg(path, descriptors))

    def from_path(self, path: Path) -> np.ndarray:
        """Samples of a file on disk, for the tools in cli/."""
        with path.open("rb") as file:
            kind = sniff(file.read(HEAD_BYTES))
        if kind is None:
            raise AudioUnsupported
        if kind == "wav" and (samples := self._wav(path)) is not None:
            return self._checked(samples)
        return self._checked(self._ffmpeg(str(path)))

    def _wav(self, source: io.BytesIO | Path) -> np.ndarray | None:
        """Samples of a 16 kHz mono 16-bit WAV, as gigaam reads it, up to one past the
        limit; None for other WAV."""
        try:
            with soundfile.SoundFile(source) as audio:
                if (
                    audio.format == "WAV"
                    and audio.subtype == "PCM_16"
                    and audio.channels == 1
                    and audio.samplerate == SAMPLE_RATE
                ):
                    limit = int(self.max_seconds * SAMPLE_RATE) + 1
                    samples: np.ndarray = audio.read(limit, dtype="float32")
                    return samples
        except RuntimeError:
            # Not a WAV soundfile can read: ffmpeg gets it, as in gigaam.
            return None
        return None

    def _ffmpeg(self, path: str, descriptors: tuple[int, ...] = ()) -> np.ndarray:
        with file_of(b"") as (target, written):
            # The arguments of gigaam.load_audio, with -t one second past the limit:
            # a longer file stops there and is refused below. -t goes by the times the
            # file itself names, and a forged file can name 0 for every frame; -fs
            # counts the bytes written, so hours of output never fill the memory.
            limit = self.max_seconds + 1
            command = [
                FFMPEG,
                "-nostdin",
                # Nobody reads what ffmpeg says; a broken file can make it say a lot.
                "-loglevel",
                "quiet",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FORMATS,
                "-threads",
                "0",
                "-i",
                path,
                "-t",
                str(limit),
                "-fs",
                str(int(limit * SAMPLE_RATE) * SAMPLE_BYTES),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(SAMPLE_RATE),
                # The file is there already, empty.
                "-y",
                target,
            ]
            try:
                _run(command, self.timeout, descriptors + written)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raise AudioUnreadable from error
            return _samples(target)

    def _checked(self, samples: np.ndarray) -> np.ndarray:
        if samples.size > self.max_seconds * SAMPLE_RATE:
            raise AudioTooLong
        # A float WAV may hold NaN or infinity: such a piece is no sound, and the
        # search would emit labels on every frame of it, holding up everyone's.
        if not np.isfinite(samples).all():
            raise AudioUnreadable
        return samples


@contextmanager
def file_of(data: bytes) -> Iterator[tuple[str, tuple[int, ...]]]:
    """A file in memory with these bytes: the path ffmpeg opens, and the descriptors it
    must inherit for that path.

    Linux: a memfd; ffmpeg opens its own copy of the descriptor, /proc/self/fd/N.
    """
    if sys.platform == "linux":
        descriptor = os.memfd_create("asr-audio", os.MFD_CLOEXEC)
        try:
            with open(descriptor, "wb", closefd=False) as memory:
                memory.write(data)
            yield f"/proc/self/fd/{descriptor}", (descriptor,)
        finally:
            os.close(descriptor)
    else:
        with tempfile.NamedTemporaryFile(prefix="asr-") as temporary:
            temporary.write(data)
            temporary.flush()
            yield temporary.name, ()


def _run(command: list[str], timeout: float, descriptors: tuple[int, ...]) -> None:
    """subprocess.run(command, check=True, timeout=timeout), at a lower priority."""
    # Counted from this thread's: without privileges a nice value only goes up.
    lower = os.getpriority(os.PRIO_PROCESS, 0) + NICE
    # The command is a fixed list without a shell; the paths are ours.
    with subprocess.Popen(  # noqa: S603
        command,
        stdout=subprocess.DEVNULL,
        # Its end says ffmpeg is done; without a pipe, the wait would poll for that.
        stderr=subprocess.PIPE,
        pass_fds=descriptors,
        # A group of its own: one call reaches every thread of ffmpeg.
        process_group=0,
        # Only PATH: the keys in the service's environment stay with the service.
        env={"PATH": os.environ.get("PATH", os.defpath)},
    ) as process:
        try:
            # ffmpeg may be done already.
            with suppress(ProcessLookupError):
                os.setpriority(os.PRIO_PGRP, process.pid, lower)
            process.communicate(timeout=timeout)
        except BaseException:
            process.kill()
            raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def _samples(path: str) -> np.ndarray:
    """What ffmpeg wrote, read in one go: the GIL is free meanwhile."""
    with open(path, "rb") as output:
        samples = np.empty(
            os.fstat(output.fileno()).st_size // SAMPLE_BYTES, np.float32
        )
        read = output.readinto(samples)
    return samples[: read // SAMPLE_BYTES]


def sniff(head: bytes) -> str | None:
    """The type of a file by its first bytes, or None if it is not audio we take."""
    for offset, signature, kind in SIGNATURES:
        if head[offset : offset + len(signature)] == signature:
            return kind
    # An MP3 without ID3 starts with a frame header: 11 bits of ones.
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "mp3"
    return None
