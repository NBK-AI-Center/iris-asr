"""Audio as the model hears it: mono float32 at 16 kHz, decoded the way gigaam does.

gigaam reads 16 kHz mono 16-bit WAV with soundfile and the rest with ffmpeg
(utils.AudioDataset); transcribe() sends every file through ffmpeg. Both give the
same numbers for such WAV files: tests/inference/test_audio.py checks it. Another
resampler would give the model another signal, so other texts (ADR 0002).

ffmpeg reads files from outside: it gets the same arguments as gigaam.load_audio, plus
options that change nothing in the samples. It may open local files only (no http://
in a playlist), and only the containers of audio listed below. It gets none of the
service's environment, so none of its secrets.

Sound never touches a disk: it stays in memory. On Linux ffmpeg reads an upload from a
memfd, memory that looks like a file; elsewhere, on a developer's machine, a temporary
file. It writes the samples to a pipe, and they go straight into the array of the
record: the samples decoded so far are there while the rest is decoded. While a long
record is decoded on Linux, ffmpeg's writes of 32 KB gather in a pipe of a megabyte
between two reads: a tenth of the reads, so the GIL seldom leaves the threads that feed
the card. ffmpeg also runs at a lower priority: it gets the processor they leave.
"""

import fcntl
import io
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, cast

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
# The pipe ffmpeg writes to on Linux: the most one read takes.
PIPE_BYTES = 1 << 20
# Seconds between two looks at a quiet ffmpeg: how soon a stop is heard.
TICK = 0.1
# Seconds a reader of a long record lets ffmpeg's writes gather in the pipe, after a
# read of less than a quarter of it. A megabyte is 10 ms of 100 MB/s: more than ffmpeg
# writes, so it seldom waits for the reader.
GATHER = 0.01


class AudioUnsupported(Exception):
    """The first bytes are not of an audio type we accept."""


class AudioUnreadable(Exception):
    """ffmpeg could not decode the file or took too long, or the samples are not
    numbers (NaN, infinity)."""


class AudioTooLong(Exception):
    """The record is longer than the limit."""


class Stopped(Exception):
    """The decoder was told to stop: nobody needs the record any more."""


@dataclass(frozen=True, slots=True)
class Progress:
    """A decode followed from another thread, as a long record is."""

    # Called in the decoding thread with the samples decoded so far, whenever there
    # are more. They never change after.
    heard: Callable[[np.ndarray], None]
    # Once set, the decoder stops within a TICK and raises Stopped.
    stop: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True, slots=True)
class Decoder:
    """Turns a file into samples. The limits come from settings.Audio."""

    max_seconds: float
    timeout: float

    def from_bytes(self, data: bytes, progress: Progress | None = None) -> np.ndarray:
        """Samples of an uploaded file, read by ffmpeg from memory.

        ffmpeg needs a file it can seek, not a pipe: an m4a keeps its index at the end.
        A WAV soundfile reads is there at once, so progress hears nothing of it.
        """
        kind = sniff(data[:HEAD_BYTES])
        if kind is None:
            raise AudioUnsupported
        if kind == "wav" and (samples := self._wav(io.BytesIO(data))) is not None:
            return self._checked(samples)
        with file_of(data) as (path, descriptors):
            return self._checked(self._ffmpeg(path, descriptors, progress))

    def from_path(self, path: Path, progress: Progress | None = None) -> np.ndarray:
        """Samples of a file on disk, for the tools in cli/."""
        with path.open("rb") as file:
            kind = sniff(file.read(HEAD_BYTES))
        if kind is None:
            raise AudioUnsupported
        if kind == "wav" and (samples := self._wav(path)) is not None:
            return self._checked(samples)
        return self._checked(self._ffmpeg(str(path), progress=progress))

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

    def _ffmpeg(
        self,
        path: str,
        descriptors: tuple[int, ...] = (),
        progress: Progress | None = None,
    ) -> np.ndarray:
        # The arguments of gigaam.load_audio, with -t one second past the limit: a
        # longer file stops there and is refused below. -t goes by the times the file
        # itself names, and a forged file can name 0 for every frame; -fs counts the
        # bytes written, so hours of output never fill the memory.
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
            # Writes of its whole buffer, 32 KB, not of every packet: a hundredth of
            # the reads below. The samples are the same.
            "-flush_packets",
            "0",
            "pipe:1",
        ]
        # Address space for the longest record: memory comes only as samples are
        # written. -fs lets the write that crosses it through, and one sample past the
        # limit is enough to refuse the record.
        samples = np.empty(int(limit * SAMPLE_RATE) + 1, np.float32)
        try:
            count = _run(command, self.timeout, descriptors, samples, progress)
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            TimeoutError,
        ) as error:
            raise AudioUnreadable from error
        return samples[:count]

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


def _run(
    command: list[str],
    timeout: float,
    descriptors: tuple[int, ...],
    samples: np.ndarray,
    progress: Progress | None,
) -> int:
    """Runs ffmpeg at a lower priority and reads what it writes into samples; returns
    how many it wrote. Once samples are full the rest is neither read nor waited for:
    the record is too long."""
    # Counted from this thread's: without privileges a nice value only goes up.
    lower = os.getpriority(os.PRIO_PROCESS, 0) + NICE
    deadline = time.monotonic() + timeout
    # The command is a fixed list without a shell; the paths are ours.
    with subprocess.Popen(  # noqa: S603
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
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
            pipe = cast("IO[bytes]", process.stdout)
            count = _read(pipe.fileno(), samples, deadline, progress)
            if count == samples.size:
                process.kill()
                return count
            process.wait(max(0.0, deadline - time.monotonic()))
        except BaseException:
            process.kill()
            raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return count


def _read(
    descriptor: int, samples: np.ndarray, deadline: float, progress: Progress | None
) -> int:
    """What ffmpeg writes to the pipe, read straight into samples until it closes the
    pipe or samples are full. Returns the samples read."""
    gather = _widened(descriptor) and progress is not None
    memory = memoryview(samples).cast("B")
    filled = 0
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_READ)
        while filled < len(memory):
            if progress is not None and progress.stop.is_set():
                raise Stopped
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            if not selector.select(min(left, TICK)):
                continue
            read = os.readv(descriptor, [memory[filled:]])
            if not read:
                break
            whole, filled = filled // SAMPLE_BYTES, filled + read
            if progress is None:
                continue
            if filled // SAMPLE_BYTES > whole:
                # These samples leave before the end, so before _checked sees them.
                if not np.isfinite(samples[whole : filled // SAMPLE_BYTES]).all():
                    raise AudioUnreadable
                progress.heard(samples[: filled // SAMPLE_BYTES])
            if gather and read < PIPE_BYTES // 4:
                # ffmpeg writes 32 KB at a time: the next read takes more at once.
                progress.stop.wait(GATHER)
    return filled // SAMPLE_BYTES


def _widened(descriptor: int) -> bool:
    """A pipe of PIPE_BYTES, on Linux; False where a pipe keeps its size."""
    resize = getattr(fcntl, "F_SETPIPE_SZ", None)
    if resize is None:
        return False
    try:
        fcntl.fcntl(descriptor, resize, PIPE_BYTES)
    except OSError:
        # Above /proc/sys/fs/pipe-max-size.
        return False
    return True


def sniff(head: bytes) -> str | None:
    """The type of a file by its first bytes, or None if it is not audio we take."""
    for offset, signature, kind in SIGNATURES:
        if head[offset : offset + len(signature)] == signature:
            return kind
    # An MP3 without ID3 starts with a frame header: 11 bits of ones.
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "mp3"
    return None
