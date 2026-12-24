"""Audio as gigaam hears it: the same samples as gigaam.load_audio, or a refusal."""

import os
import subprocess
import sys
import time
from itertools import count
from pathlib import Path

import numpy as np
import pytest
import soundfile
from gigaam.preprocess import load_audio

from asr.inference import audio
from asr.inference.audio import (
    NICE,
    AudioTooLong,
    AudioUnreadable,
    AudioUnsupported,
    Decoder,
    Progress,
    Stopped,
    file_of,
    is_quick,
    sniff,
)
from tests import tiny
from tests.audio import FFMPEG, encode, wav

DECODER = Decoder(max_seconds=600, timeout=60)


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Path:
    path: Path = tmp_path_factory.mktemp("audio") / "source.wav"
    soundfile.write(path, tiny.speech(3.0, seed=5), 44_100, subtype="PCM_16")
    return path


@pytest.mark.parametrize(
    ("head", "kind"),
    [
        (b"RIFF\x00\x00\x00\x00WAVE", "wav"),
        (b"ID3\x04\x00\x00\x00\x00\x00\x00", "mp3"),
        (b"\xff\xfb\x90\x64\x00\x00", "mp3"),
        (b"OggS\x00\x02\x00\x00", "ogg"),
        (b"fLaC\x00\x00\x00\x22", "flac"),
        (b"\x00\x00\x00\x20ftypM4A ", "mp4"),
        (b"\x1aE\xdf\xa3\x01\x00\x00\x00", "webm"),
        (b"%PDF-1.7\n", None),
        (b"#EXTM3U\n", None),
        (b"ffconcat version 1.0", None),
        (b"", None),
    ],
)
def test_the_type_comes_from_the_first_bytes(head, kind):
    assert sniff(head) == kind


@pytest.mark.parametrize(
    ("head", "size", "expected"),
    [(b"ID3", 100, True), (b"ID3", 101, False), (b"RIFF", 101, True)],
)
def test_a_small_file_or_a_wav_is_quick_to_read(head, size, expected):
    assert is_quick(head.ljust(size, b"\0"), 100) is expected


def test_a_16_khz_mono_wav_equals_gigaams_ffmpeg_read(tmp_path):
    samples = tiny.speech(2.0, seed=9)
    path = tmp_path / "a.wav"
    path.write_bytes(wav(samples))

    ours = DECODER.from_bytes(path.read_bytes())

    assert ours.dtype == np.float32
    np.testing.assert_array_equal(ours, load_audio(str(path)).numpy())
    np.testing.assert_array_equal(DECODER.from_path(path), ours)


@pytest.mark.parametrize(
    ("suffix", "options"),
    [
        (".wav", ["-c:a", "pcm_s16le", "-ac", "2"]),
        (".flac", ["-c:a", "flac"]),
        (".mp3", ["-c:a", "libmp3lame", "-b:a", "64k"]),
        (".ogg", ["-c:a", "libvorbis"]),
        (".opus", ["-c:a", "libopus"]),
        (".m4a", ["-c:a", "aac", "-b:a", "64k"]),
        (".webm", ["-c:a", "libopus"]),
    ],
)
def test_other_formats_equal_gigaams_ffmpeg_read(source, tmp_path, suffix, options):
    path = encode(source, tmp_path / f"a{suffix}", *options)

    ours = DECODER.from_bytes(path.read_bytes())

    np.testing.assert_array_equal(ours, load_audio(str(path)).numpy())


def test_a_record_over_the_limit_is_refused(tmp_path):
    short = Decoder(max_seconds=1, timeout=60)
    long = wav(np.zeros(2 * 16_000, np.float32))

    with pytest.raises(AudioTooLong):
        short.from_bytes(long)
    path = encode_long(tmp_path)
    with pytest.raises(AudioTooLong):
        short.from_path(path)


def test_a_record_at_the_limit_is_whole(tmp_path):
    """The limit stops ffmpeg and soundfile later, so it changes no sample."""
    samples = tiny.speech(2.0, seed=9)
    path = tmp_path / "a.wav"
    path.write_bytes(wav(samples))
    flac = encode(path, tmp_path / "a.flac", "-c:a", "flac")
    limited = Decoder(max_seconds=2, timeout=60)

    for file in (path, flac):
        np.testing.assert_array_equal(
            limited.from_path(file), load_audio(str(path)).numpy()
        )


def test_a_file_whose_times_stand_still_stops_at_the_limit(tmp_path):
    """-t goes by the file's own times, and a forged file names 0 for every frame."""
    source = tmp_path / "a.flac"
    soundfile.write(source, np.zeros(60 * 16_000, np.float32), 16_000, subtype="PCM_16")
    zero = "setts=pts=0:dts=0"
    still = encode(source, tmp_path / "still.mkv", "-c:a", "copy", "-bsf:a", zero)
    plain = [FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(still), "-t", "2"]
    # -t alone lets every second of it through.
    output = subprocess.run(  # noqa: S603 - fixed arguments
        [*plain, "-f", "f32le", "-"], capture_output=True, check=True
    ).stdout
    assert len(output) > 30 * 16_000 * 4

    samples = Decoder(max_seconds=1, timeout=60)._ffmpeg(str(still))

    assert samples.size < 10 * 16_000


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_samples_that_are_not_numbers_are_unreadable(value):
    samples = tiny.speech(1.0, seed=3).astype(np.float32)
    samples[100] = value

    with pytest.raises(AudioUnreadable):
        DECODER.from_bytes(wav(samples, subtype="FLOAT"))


def encode_long(tmp_path: Path) -> Path:
    source = tmp_path / "long.wav"
    soundfile.write(source, np.zeros(3 * 16_000, np.float32), 16_000, subtype="PCM_16")
    return encode(source, tmp_path / "long.flac", "-c:a", "flac")


def test_a_broken_file_is_unreadable():
    with pytest.raises(AudioUnreadable):
        DECODER.from_bytes(b"fLaC" + b"\x00" * 100)


def test_a_slow_decode_is_stopped(source, tmp_path):
    path = encode(source, tmp_path / "a.flac", "-c:a", "flac")

    with pytest.raises(AudioUnreadable):
        Decoder(max_seconds=600, timeout=0.000_001).from_bytes(path.read_bytes())


def test_what_is_not_audio_is_unsupported(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("#EXTM3U\nhttp://example.test/a.mp3\n")

    with pytest.raises(AudioUnsupported):
        DECODER.from_bytes(path.read_bytes())
    with pytest.raises(AudioUnsupported):
        DECODER.from_path(path)


def test_a_wav_that_soundfile_cannot_read_goes_to_ffmpeg(tmp_path, source):
    path = encode(source, tmp_path / "a.wav", "-c:a", "pcm_mulaw", "-ar", "8000")

    ours = DECODER.from_bytes(path.read_bytes())

    np.testing.assert_array_equal(ours, load_audio(str(path)).numpy())


@pytest.mark.skipif(sys.platform != "linux", reason="a memfd is Linux's")
def test_ffmpeg_reads_an_upload_from_memory_not_from_a_disk():
    with file_of(b"abc") as (path, descriptors):
        assert path == f"/proc/self/fd/{descriptors[0]}"
        assert os.readlink(path).startswith("/memfd:asr-audio")
        assert Path(path).read_bytes() == b"abc"

    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(descriptors[0])


def fake_ffmpeg(folder: Path, body: str) -> Path:
    """A stand-in for ffmpeg: a Python script that writes samples to its output."""
    fake = folder / "ffmpeg"
    fake.write_text(f"#!{sys.executable}\nimport os, struct, sys, time\n{body}")
    fake.chmod(0o755)
    return fake


def test_ffmpeg_runs_below_the_service(tmp_path, monkeypatch, source):
    # Its one sample is its own nice value, a moment after start.
    fake = fake_ffmpeg(
        tmp_path,
        "time.sleep(0.2)\n"
        "nice = os.getpriority(os.PRIO_PROCESS, 0)\n"
        "sys.stdout.buffer.write(struct.pack('<f', nice))\n",
    )
    path = encode(source, tmp_path / "a.flac", "-c:a", "flac")
    monkeypatch.setattr(audio, "FFMPEG", str(fake))

    samples = DECODER.from_path(path)

    own = os.getpriority(os.PRIO_PROCESS, 0)
    # The system caps a nice value: at 19 on Linux, at 20 on macOS.
    assert samples.tolist() == [min(own + NICE, 19 if sys.platform == "linux" else 20)]


def test_ffmpeg_gets_none_of_the_services_secrets(tmp_path, monkeypatch, source):
    # Its one sample says whether it sees a variable of ours.
    fake = fake_ffmpeg(
        tmp_path,
        "seen = any(name.startswith('ASR_') for name in os.environ)\n"
        "sys.stdout.buffer.write(struct.pack('<f', seen))\n",
    )
    path = encode(source, tmp_path / "a.flac", "-c:a", "flac")
    monkeypatch.setenv("ASR_API_KEY", "k" * 43)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))

    assert DECODER.from_path(path).tolist() == [0.0]


@pytest.mark.parametrize("rate", [16_000, 44_100])
def test_samples_come_at_the_marks(tmp_path, rate):
    """From soundfile (16 kHz) and from ffmpeg: up to each mark inside the record, and
    they never change after."""
    path = tmp_path / "long.wav"
    soundfile.write(path, tiny.speech(60.0, seed=4), rate, subtype="PCM_16")
    whole = DECODER.from_path(path)
    seen: list[np.ndarray] = []
    progress = Progress(seen.append, count(100_160, 100_000))

    samples = DECODER.from_path(path, progress)

    np.testing.assert_array_equal(samples, whole)
    assert [so_far.size for so_far in seen] == list(range(100_160, whole.size, 100_000))
    assert len(seen) > 1
    for so_far in seen:
        assert np.shares_memory(so_far, samples)


@pytest.mark.parametrize("rate", [16_000, 44_100])
def test_a_mark_passed_already_is_told_at_once_and_one_past_the_end_never(
    tmp_path, rate
):
    path = tmp_path / "short.wav"
    soundfile.write(path, tiny.speech(1.0, seed=4), rate, subtype="PCM_16")
    size = DECODER.from_path(path).size
    seen: list[int] = []
    marks = (300, 100, size, size + 1)

    DECODER.from_path(path, Progress(lambda so_far: seen.append(so_far.size), marks))

    assert seen == [300, 100, size]


def test_samples_that_come_slowly_come_whole(tmp_path, monkeypatch, source):
    # Seven bytes at a time, and silences longer than a read lasts.
    fake = fake_ffmpeg(
        tmp_path,
        "data = struct.pack('<8f', *range(8))\n"
        "for start in range(0, len(data), 7):\n"
        "    os.write(1, data[start:start + 7])\n"
        "    time.sleep(0.12 if start == 14 else 0.01)\n",
    )
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    path = encode(source, tmp_path / "a.flac", "-c:a", "flac")
    seen: list[list[float]] = []

    samples = DECODER.from_path(
        path, Progress(lambda so_far: seen.append(so_far.tolist()), (2, 5, 9))
    )

    assert samples.tolist() == list(range(8))
    assert seen == [[0, 1], [0, 1, 2, 3, 4]]


def test_a_stop_ends_the_decode_at_once(tmp_path, monkeypatch, source):
    # It writes a sample, then would decode for a minute.
    fake = fake_ffmpeg(
        tmp_path,
        "sys.stdout.buffer.write(struct.pack('<f', 0.5))\n"
        "sys.stdout.flush()\n"
        "time.sleep(60)\n",
    )
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    progress = Progress(lambda _: progress.stop.set(), (1,))
    path = encode(source, tmp_path / "a.flac", "-c:a", "flac")
    started = time.monotonic()

    with pytest.raises(Stopped):
        DECODER.from_path(path, progress)

    assert time.monotonic() - started < 10


def test_a_stop_ends_the_reading_of_a_wav_at_its_next_mark():
    seen: list[int] = []

    def heard(so_far: np.ndarray) -> None:
        seen.append(so_far.size)
        progress.stop.set()

    progress = Progress(heard, (100, 200, 300))

    with pytest.raises(Stopped):
        DECODER.from_bytes(wav(tiny.speech(1.0, seed=3)), progress)

    assert seen == [100]


def test_samples_that_are_not_numbers_never_leave_a_decode_in_progress():
    samples = tiny.speech(1.0, seed=3).astype(np.float32)
    samples[150] = np.nan
    seen: list[np.ndarray] = []
    progress = Progress(seen.append, (100, 200, 300))

    with pytest.raises(AudioUnreadable):
        DECODER.from_bytes(wav(samples, subtype="FLOAT"), progress)

    assert [so_far.size for so_far in seen] == [100]
