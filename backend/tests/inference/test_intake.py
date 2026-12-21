"""A record's way to the model: the batches gigaam would run, as soon as they can go,
and no sound in excess."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import torch

from asr.inference import audio
from asr.inference.audio import AudioTooLong
from asr.inference.engine import OpenedModel, Recognizer, TorchEngine
from asr.inference.intake import running
from asr.settings import Audio, Batching, Segmentation
from tests import tiny
from tests.apps import INFO, FakeEngine, HeldThreads, opened, quiet_settings
from tests.audio import encode, flac, held_ffmpeg, wav

SHORT = wav(np.zeros(16_000, np.float32))
LONG = wav(tiny.speech(35.0, seed=6))


def by_gigaam(model: Any, path: Path, vad: Any, rules: Segmentation | None) -> Any:
    """gigaam's own call: transcribe_longform() if there are rules to cut by."""
    if rules is None:
        return model.transcribe(str(path), word_timestamps=True, language="kk")

    def probabilities(audio: torch.Tensor) -> np.ndarray:
        found: np.ndarray = vad.speech_probs(audio, rules.vad_batch_size).numpy()
        return found

    return model.transcribe_longform(
        str(path),
        word_timestamps=True,
        language="kk",
        vad=probabilities,
        **rules.model_dump(),
    )


@pytest.mark.parametrize(
    ("seconds", "rules", "kind"),
    [
        (30.0, None, "wav"),
        (75.0, Segmentation(fr_batch_size=2), "wav"),
        # Cut while ffmpeg decodes it, in blocks of the VAD of 10 s.
        (75.0, Segmentation(fr_batch_size=2, vad_batch_size=1), "flac"),
    ],
)
async def test_the_model_hears_a_record_bit_for_bit_as_from_gigaam(
    tmp_path, monkeypatch, seconds, rules, kind
):
    """The same bits in, the same kernels: so the same text and words out, on any
    card."""
    model, vad = tiny.asr(), tiny.vad()
    path = tmp_path / "record.wav"
    soundfile.write(path, tiny.speech(seconds, seed=75), 16_000, subtype="PCM_16")
    if kind == "flac":
        path = encode(path, tmp_path / "record.flac", "-c:a", "flac")
    heard = tiny.listen(model, monkeypatch)
    settings = quiet_settings(segmentation=rules or Segmentation())

    reference = by_gigaam(model, path, vad, rules)["e2e"]
    theirs = heard.copy()
    heard.clear()
    with (
        ThreadPoolExecutor(1) as encoder,
        ThreadPoolExecutor(1) as search,
        ThreadPoolExecutor(1) as singles,
    ):
        engine = TorchEngine(Recognizer(model, noise=0.05), encoder, search, singles)
        async with running(OpenedModel("tiny", engine, vad, INFO), settings) as intake:
            queued = await intake.take(path, "kk", words=True)
            transcript = await queued.finished()

    assert len(theirs) > 1 or rules is None
    for batch, gigaams in zip(heard, theirs, strict=True):
        assert torch.equal(batch.waves, gigaams.waves)
        assert batch.lengths == gigaams.lengths
        assert batch.languages == gigaams.languages
    assert transcript.text == reference.text
    # To the millisecond, as transcribe_longform() gives them: transcribe() leaves them.
    assert reference.words
    assert [(w.text, w.start, w.end) for w in transcript.words] == [
        (w.text, round(w.start, 3), round(w.end, 3)) for w in reference.words
    ]


async def test_short_records_share_a_batch():
    """Records that come while the model is busy with two batches."""
    engine = FakeEngine(holds=["exact"])
    async with asyncio.timeout(5), running(opened(engine), quiet_settings()) as intake:
        first = []
        for _ in range(2):
            first.append(await intake.take(SHORT, "kk"))
            await engine.started.wait()
            engine.started.clear()
        others = [await intake.take(SHORT, "kk") for _ in range(2)]
        engine.go.set()
        for queued in [*first, *others]:
            await queued.finished()

    assert engine.calls == [
        ("exact", [1.0]),
        ("exact", [1.0]),
        ("shared", [1.0, 1.0]),
    ]


async def test_a_long_record_waits_for_room_and_a_short_one_does_not():
    """While the queue is full, the sound of a long record stays the file it came as."""
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(batching=Batching(max_queue_seconds=1))
    with HeldThreads() as long_files:
        long_files.go.set()
        async with asyncio.timeout(5), running(opened(engine), settings) as intake:
            watched = replace(intake, long_files=long_files)
            first = await watched.take(SHORT, "kk")
            waiting = asyncio.create_task(watched.take(LONG, "kk"))
            await engine.started.wait()
            second = await watched.take(SHORT, "ru")
            assert long_files.given == 0

            engine.go.set()
            for queued in [first, second, await waiting]:
                await queued.finished()

    assert long_files.given == 1


async def test_a_long_record_keeps_its_turn_until_its_pieces_are_in_the_queue():
    """Decoded sound is large: no more records hold it than there are turns."""
    settings = quiet_settings(audio=Audio(decode_workers=1))
    with HeldThreads() as long_files, HeldThreads() as cutter:
        long_files.go.set()
        async with asyncio.timeout(5), running(opened(), settings) as intake:
            held = replace(intake, long_files=long_files, cutter=cutter)
            both = asyncio.gather(held.take(LONG, "kk"), held.take(LONG, "ru"))
            await cutter.started.wait()
            assert long_files.given == 1

            cutter.go.set()
            for queued in await both:
                await queued.finished()

    assert long_files.given == 2


async def test_the_queue_stops_with_the_block():
    engine = FakeEngine(holds=["exact"])
    async with running(opened(engine), quiet_settings()) as intake:
        queued = await intake.take(SHORT, "kk")
        await engine.started.wait()

    assert all(said.cancelled() for said in queued.said)


EARLY = Segmentation(fr_batch_size=1, vad_batch_size=1)


async def test_the_first_texts_of_a_long_record_come_while_it_is_decoded(
    tmp_path, monkeypatch
):
    fake = held_ffmpeg(tmp_path, tiny.speech(120.0, seed=7), seconds=60.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(segmentation=EARLY)
    async with asyncio.timeout(10), running(opened(engine), settings) as intake:
        queued = await intake.take(flac(tmp_path), "kk")
        await engine.started.wait()

        # ffmpeg still waits on its first minute.
        assert not queued.record.done()
        assert queued.said
        (tmp_path / "go").touch()
        engine.go.set()
        transcript = await queued.finished()

    assert transcript.segments[-1].end > 60
    assert len(engine.calls) == len(transcript.segments)


async def test_a_long_record_nobody_needs_stops_its_ffmpeg(tmp_path, monkeypatch):
    fake = held_ffmpeg(tmp_path, tiny.speech(120.0, seed=7), seconds=60.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(segmentation=EARLY)
    with ThreadPoolExecutor(1) as long_files:
        async with asyncio.timeout(10), running(opened(engine), settings) as intake:
            queued = await replace(intake, long_files=long_files).take(
                flac(tmp_path), "kk"
            )
            await engine.started.wait()
            ffmpeg = int((tmp_path / "pid").read_text())

            queued.drop()
            # The decode ends once ffmpeg is stopped.
            await asyncio.to_thread(long_files.shutdown)

            assert not running_process(ffmpeg)
            assert queued.record.cancelled()


def running_process(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_a_record_found_too_long_as_it_is_decoded_fails_after_its_first_pieces(
    tmp_path,
):
    source = tmp_path / "long.wav"
    soundfile.write(source, tiny.speech(90.0, seed=7), 16_000, subtype="PCM_16")
    path = encode(source, tmp_path / "long.flac", "-c:a", "flac")
    settings = quiet_settings(audio=Audio(max_seconds=60), segmentation=EARLY)
    async with asyncio.timeout(10), running(opened(), settings) as intake:
        queued = await intake.take(path, "kk")

        with pytest.raises(AudioTooLong):
            await queued.finished()

    assert queued.said
    assert all(said.done() for said in queued.said)
