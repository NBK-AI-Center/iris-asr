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
file. It writes the samples to a socket, and they go straight into the array of the
record. Who follows a long record names the marks to hear of, and the kernel gathers
ffmpeg's writes of 32 KB up to the next one: Python wakes once a mark, so the GIL stays
with the threads that feed the card. ffmpeg also runs at a lower priority: it gets the
processor they leave.
"""

import io
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from itertools import takewhile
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
# Milliseconds a read of ffmpeg's samples may last: how soon a stop is heard.
TICK = 20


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

    # Called in the decoding thread with the samples up to each mark, once they are
    # decoded. They never change after.
    heard: Callable[[np.ndarray], None]
    # In samples. One that is passed already is told at once, one past the end never.
    marks: Iterable[int]
    # Once set, the decoder raises Stopped: ffmpeg within a TICK, a WAV at a mark.
    stop: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True, slots=True)
class Decoder:
    """Turns a file into samples. The limits come from settings.Audio."""

    max_seconds: float
    timeout: float

    def from_bytes(self, data: bytes, progress: Progress | None = None) -> np.ndarray:
        """Samples of an uploaded file, read by ffmpeg from memory.

        ffmpeg needs a file it can seek, not a pipe: an m4a keeps its index at the end.
        """
        kind = sniff(data[:HEAD_BYTES])
        if kind is None:
            raise AudioUnsupported
        if kind == "wav":
            samples = self._wav(io.BytesIO(data), progress)
            if samples is not None:
                return self._checked(samples)
        with file_of(data) as (path, descriptors):
            return self._checked(self._ffmpeg(path, descriptors, progress))

    def from_path(self, path: Path, progress: Progress | None = None) -> np.ndarray:
        """Samples of a file on disk, for the tools in cli/."""
        with path.open("rb") as file:
            kind = sniff(file.read(HEAD_BYTES))
        if kind is None:
            raise AudioUnsupported
        if kind == "wav" and (samples := self._wav(path, progress)) is not None:
            return self._checked(samples)
        return self._checked(self._ffmpeg(str(path), progress=progress))

    def _wav(
        self, source: io.BytesIO | Path, progress: Progress | None
    ) -> np.ndarray | None:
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
                    samples = np.empty(min(limit, audio.frames), np.float32)
                    count = _fill(
                        samples, lambda part: len(audio.read(out=part)), progress
                    )
                    return samples[:count]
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
    # A socket, not a pipe: its reader may ask for much at once (_received).
    ours, theirs = socket.socketpair()
    with ours:
        with theirs:
            # The command is a fixed list without a shell; the paths are ours.
            process = subprocess.Popen(  # noqa: S603
                command,
                stdout=theirs.fileno(),
                stderr=subprocess.DEVNULL,
                pass_fds=descriptors,
                # A group of its own: one call reaches every thread of ffmpeg.
                process_group=0,
                # Only PATH: the keys in the service's environment stay with the
                # service.
                env={"PATH": os.environ.get("PATH", os.defpath)},
            )
        with process:
            try:
                # ffmpeg may be done already.
                with suppress(ProcessLookupError):
                    os.setpriority(os.PRIO_PGRP, process.pid, lower)
                stop = None if progress is None else progress.stop
                count = _fill(samples, _received(ours, deadline, stop), progress)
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


def _received(
    source: socket.socket, deadline: float, stop: threading.Event | None
) -> Callable[[np.ndarray], int]:
    """Reads ffmpeg's samples from the socket, for _fill.

    MSG_WAITALL: the kernel returns once all that was asked for is there, so this
    thread takes the GIL once for megabytes of ffmpeg's writes. SO_RCVTIMEO: it returns
    after a TICK with what there is, to see whether anybody still needs the record.
    """
    tick = struct.pack("ll", 0, TICK * 1000)
    source.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, tick)

    def read(part: np.ndarray) -> int:
        memory = memoryview(part).cast("B")
        filled = 0
        while filled < len(memory):
            if stop is not None and stop.is_set():
                raise Stopped
            if time.monotonic() >= deadline:
                raise TimeoutError
            try:
                came = source.recv_into(memory[filled:], flags=socket.MSG_WAITALL)
            except BlockingIOError:
                # Not a byte for a TICK.
                continue
            if not came:
                break
            filled += came
        return filled // SAMPLE_BYTES

    return read


def _fill(
    samples: np.ndarray,
    read: Callable[[np.ndarray], int],
    progress: Progress | None,
) -> int:
    """Reads a record into samples until it ends or they are full; returns how many
    came. Who follows the record hears of each mark. read: fills the part it is given
    and returns how many samples came, fewer only at the end of the record."""
    filled = 0
    if progress is not None:
        for mark in takewhile(lambda mark: mark <= samples.size, progress.marks):
            if progress.stop.is_set():
                raise Stopped
            start, filled = filled, filled + read(samples[filled:mark])
            if filled < mark:
                return filled
            # These samples leave before the end, so before _checked sees them.
            if not np.isfinite(samples[start:mark]).all():
                raise AudioUnreadable
            progress.heard(samples[:mark])
    return filled + read(samples[filled:])


def sniff(head: bytes) -> str | None:
    """The type of a file by its first bytes, or None if it is not audio we take."""
    for offset, signature, kind in SIGNATURES:
        if head[offset : offset + len(signature)] == signature:
            return kind
    # An MP3 without ID3 starts with a frame header: 11 bits of ones.
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "mp3"
    return None
