"""A record's way to the model: the batches gigaam would run, as soon as they can go,
and no sound in excess."""

import asyncio
import gc
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import torch

from asr.inference import audio
from asr.inference.audio import AudioTooLong, AudioUnreadable
from asr.inference.batching import ModelLost
from asr.inference.engine import OpenedModel, Recognizer, TorchEngine
from asr.inference.intake import running
from asr.settings import Audio, Batching, Segmentation
from tests import tiny
from tests.apps import INFO, FakeEngine, HeldThreads, opened, quiet_settings
from tests.audio import encode, flac, held_ffmpeg, wav

SHORT = wav(np.zeros(16_000, np.float32))
LONG = wav(tiny.speech(35.0, seed=6))
# A piece goes to the queue as soon as it is cut, and the VAD hears blocks of 10 s.
EARLY = Segmentation(fr_batch_size=1, vad_batch_size=1)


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


async def test_a_doubt_on_a_cpu_is_settled_by_the_batch_gigaam_runs(
    tmp_path, monkeypatch
):
    """A CPU takes a long record by parts. Here every choice is too close to be sure."""
    model, vad, rules = tiny.asr(), tiny.vad(), Segmentation(fr_batch_size=4)
    path = tmp_path / "record.wav"
    soundfile.write(path, tiny.speech(75.0, seed=75), 16_000, subtype="PCM_16")
    heard = tiny.listen(model, monkeypatch)
    settings = quiet_settings(
        segmentation=rules, batching=Batching(long_items=1, rounding_noise=10)
    )

    reference = by_gigaam(model, path, vad, rules)["e2e"]
    theirs = heard.copy()
    heard.clear()
    with ThreadPoolExecutor(1) as one:
        engine = TorchEngine(Recognizer(model, noise=10), one, one, one)
        served = OpenedModel("tiny", engine, vad, INFO)
        async with asyncio.timeout(30), running(served, settings) as intake:
            transcript = await (await intake.take(path, "kk")).finished()

    assert transcript.text == reference.text
    whole = [batch for batch in heard if len(batch.lengths) == 4]
    # The rest of the record, a batch of one piece, is as large as a part.
    for batch, gigaams in zip(whole, theirs[:-1], strict=True):
        assert torch.equal(batch.waves, gigaams.waves)
        assert batch.lengths == gigaams.lengths
    assert len(heard) > len(theirs)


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


@pytest.mark.parametrize("kind", ["wav", "flac"])
@pytest.mark.parametrize(("samples", "long"), [(480_000, False), (480_001, True)])
async def test_a_record_is_long_from_the_first_sample_past_30_s(
    tmp_path, kind, samples, long
):
    """As for gigaam: transcribe() refuses it, transcribe_longform() cuts it."""
    path = tmp_path / "record.wav"
    speech = tiny.speech(31.0, seed=6)[:samples]
    soundfile.write(path, speech, 16_000, subtype="PCM_16")
    if kind == "flac":
        path = encode(path, tmp_path / "record.flac", "-c:a", "flac")
    async with asyncio.timeout(5), running(opened(), quiet_settings()) as intake:
        transcript = await (await intake.take(path, "kk")).finished()

    assert transcript.duration == samples / 16_000
    assert (len(transcript.segments) > 1) == long


async def test_a_file_is_decoded_once():
    """A long record too: ffmpeg does not stop at 30 s to begin again."""
    with HeldThreads() as files:
        files.go.set()
        async with asyncio.timeout(5), running(opened(), quiet_settings()) as intake:
            watched = replace(intake, files=files)
            for source in (SHORT, LONG):
                await (await watched.take(source, "kk")).finished()

    assert files.given == 2


async def test_a_long_record_waits_for_room_and_a_short_one_does_not():
    """While the queue is full, the sound of a long record stays the file it came as."""
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(batching=Batching(max_queue_seconds=1))
    with HeldThreads() as files:
        files.go.set()
        async with asyncio.timeout(5), running(opened(engine), settings) as intake:
            watched = replace(intake, files=files)
            first = await watched.take(SHORT, "kk")
            waiting = await watched.take(LONG, "kk")
            second = await watched.take(SHORT, "ru")
            # The long one is read up to 30 s, and no further.
            assert files.given == 3
            assert not waiting.said

            engine.go.set()
            for queued in [first, second, waiting]:
                await queued.finished()

    assert files.given == 4


async def test_a_long_record_keeps_its_turn_until_its_pieces_are_in_the_queue():
    """Decoded sound is large: no more records hold it than there are turns."""
    settings = quiet_settings(audio=Audio(decode_workers=1, quick_workers=1))
    with HeldThreads() as files, HeldThreads() as cutter:
        files.go.set()
        async with asyncio.timeout(5), running(opened(), settings) as intake:
            held = replace(intake, files=files, cutter=cutter)
            records = [await held.take(LONG, "kk") for _ in range(3)]
            await cutter.started.wait()
            # The third one is read up to 30 s, to know that it is long.
            assert files.given == 3

            cutter.go.set()
            for queued in records:
                await queued.finished()

    assert files.given == 4


async def test_a_call_does_not_wait_for_hours_of_sound(tmp_path, monkeypatch):
    """Files that take long to read never hold the last turns."""
    fake = held_ffmpeg(tmp_path, tiny.speech(60.0, seed=7), seconds=40.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    slow = flac(tmp_path).read_bytes()
    settings = quiet_settings(
        audio=Audio(decode_workers=1, quick_workers=1, quick_bytes=0)
    )
    async with asyncio.timeout(10), running(opened(), settings) as intake:
        hours = [await intake.take(slow, "ru") for _ in range(2)]
        call = await intake.take(LONG, "kk")
        try:
            async with asyncio.timeout(5):
                assert (await call.finished()).text
            assert not any(queued.record.done() for queued in hours)
        finally:
            (tmp_path / "go").touch()
        for queued in hours:
            await queued.finished()


async def test_a_full_queue_takes_no_more_of_a_long_record():
    """Hours of sound do not overfill it: a call would wait until there is room."""
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(
        segmentation=EARLY, batching=Batching(max_queue_seconds=30)
    )
    async with asyncio.timeout(10), running(opened(engine), settings) as intake:
        queued = await intake.take(wav(tiny.speech(120.0, seed=7)), "kk")
        await asyncio.wait({queued.record}, timeout=0.5)

        assert not queued.record.done()
        # What it owes: up to 30 s and the pieces of a block more.
        assert 1 <= intake.batcher.filled <= 2.5
        engine.go.set()
        transcript = await queued.finished()

    assert transcript.segments[-1].end > 110


async def test_a_client_that_leaves_while_the_first_30_s_are_read_stops_its_ffmpeg(
    tmp_path, monkeypatch
):
    fake = held_ffmpeg(tmp_path, tiny.speech(60.0, seed=7), seconds=10.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    with HeldThreads() as files:
        async with running(opened(), quiet_settings()) as intake:
            taking = asyncio.create_task(
                replace(intake, files=files).take(flac(tmp_path), "kk")
            )
            await files.started.wait()

            taking.cancel()
            await asyncio.wait({taking})
            try:
                # The thread ends, though this ffmpeg waits for its "go" for ever.
                async with asyncio.timeout(5):
                    await asyncio.to_thread(files.shutdown)
            finally:
                (tmp_path / "go").touch()

    assert taking.cancelled()


async def test_a_file_that_hides_its_first_30_s_gives_its_place_back(
    tmp_path, monkeypatch
):
    """A few of them would keep every short record waiting."""
    fake = held_ffmpeg(tmp_path, tiny.speech(60.0, seed=7), seconds=10.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    settings = quiet_settings(audio=Audio(decode_workers=1, look_timeout=1.0))
    async with asyncio.timeout(10), running(opened(), settings) as intake:
        slow = asyncio.create_task(intake.take(flac(tmp_path), "kk"))
        await asyncio.sleep(0)
        after = await intake.take(SHORT, "kk")

        with pytest.raises(AudioUnreadable):
            await slow
        assert (await after.finished()).text


async def test_a_refused_file_leaves_the_memory_at_once(tmp_path, monkeypatch):
    """Not when the garbage collector comes: until then hundreds of them may."""
    fake = held_ffmpeg(tmp_path, tiny.speech(60.0, seed=7), seconds=10.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    settings = quiet_settings(audio=Audio(look_timeout=0.2))
    file = flac(tmp_path)
    alone = sys.getrefcount(file)
    gc.disable()
    try:
        async with asyncio.timeout(10), running(opened(), settings) as intake:
            with pytest.raises(AudioUnreadable):
                await asyncio.create_task(intake.take(file, "kk"))
        # The thread that read it has ended with the block, and now the loop hears it.
        await asyncio.sleep(0.1)
        assert sys.getrefcount(file) == alone
    finally:
        gc.enable()


class Vad:
    """The tests' VAD, until its card goes: then it fails on any sound, on this record
    only, or not at all but never returns."""

    def __init__(self, vad: Any, loss: str) -> None:
        self._vad, self._loss = vad, loss
        self.called, self.go = threading.Event(), threading.Event()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._vad, name)

    def speech_probs(self, samples: torch.Tensor, batch_size: int) -> torch.Tensor:
        self.called.set()
        if self._loss == "hangs":
            self.go.wait()
        if self._loss == "gone" or (self._loss == "record" and samples.any()):
            raise RuntimeError("CUDA error: unknown error")
        found: torch.Tensor = self._vad.speech_probs(samples, batch_size=batch_size)
        return found


@pytest.mark.parametrize("loss", ["gone", "hangs"])
async def test_the_vad_finds_out_that_the_card_is_lost(loss):
    """While only long records come, no batch is there to find it out: without this the
    probes would call the service well for ever."""
    settings = quiet_settings(batching=Batching(batch_timeout=0.2))
    model = opened()
    vad = Vad(model.vad, loss)
    async with (
        asyncio.timeout(10),
        running(replace(model, vad=vad), settings) as intake,
    ):
        try:
            queued = await intake.take(LONG, "kk")
            with pytest.raises(ModelLost):
                await queued.finished()
            assert intake.batcher.lost
            # Whoever comes next hears it at once.
            with pytest.raises(ModelLost):
                await intake.take(LONG, "kk")
        finally:
            vad.go.set()


async def test_a_client_that_leaves_does_not_hide_a_card_that_hangs():
    """The deadline is the step's, not the request's."""
    settings = quiet_settings(batching=Batching(batch_timeout=0.2))
    model = opened()
    vad = Vad(model.vad, "hangs")
    async with (
        asyncio.timeout(10),
        running(replace(model, vad=vad), settings) as intake,
    ):
        try:
            queued = await intake.take(LONG, "kk")
            await asyncio.to_thread(vad.called.wait)
            queued.drop()
            await asyncio.sleep(0.5)
            assert intake.batcher.lost
        finally:
            vad.go.set()


async def test_a_client_that_leaves_a_well_card_is_not_its_loss():
    settings = quiet_settings(batching=Batching(batch_timeout=0.2))
    async with asyncio.timeout(10), running(opened(), settings) as intake:
        queued = await intake.take(LONG, "kk")
        queued.drop()
        await asyncio.sleep(0.5)

        assert not intake.batcher.lost
        assert (await (await intake.take(LONG, "kk")).finished()).text


async def test_records_that_wait_for_a_turn_hear_of_the_loss_together():
    """Not one after another, each after a deadline of its own."""
    settings = quiet_settings(
        audio=Audio(decode_workers=1), batching=Batching(batch_timeout=0.5)
    )
    model = opened()
    vad = Vad(model.vad, "hangs")
    async with (
        asyncio.timeout(10),
        running(replace(model, vad=vad), settings) as intake,
    ):
        try:
            queued = [await intake.take(LONG, "kk") for _ in range(12)]
            async with asyncio.timeout(1.5):
                ends = await asyncio.gather(
                    *(one.finished() for one in queued), return_exceptions=True
                )
            assert all(isinstance(end, ModelLost) for end in ends)
        finally:
            vad.go.set()


async def test_a_record_the_vad_fails_on_is_not_the_loss_of_the_card():
    model = opened()
    model = replace(model, vad=Vad(model.vad, "record"))
    async with asyncio.timeout(10), running(model, quiet_settings()) as intake:
        queued = await intake.take(LONG, "kk")
        with pytest.raises(RuntimeError, match="CUDA"):
            await queued.finished()

        assert not intake.batcher.lost
        assert (await (await intake.take(SHORT, "kk")).finished()).text


async def test_the_queue_stops_with_the_block():
    engine = FakeEngine(holds=["exact"])
    async with running(opened(engine), quiet_settings()) as intake:
        queued = await intake.take(SHORT, "kk")
        await engine.started.wait()

    assert all(said.cancelled() for said in queued.said)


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
    with ThreadPoolExecutor(1) as files:
        async with asyncio.timeout(10), running(opened(engine), settings) as intake:
            queued = await replace(intake, files=files).take(flac(tmp_path), "kk")
            await engine.started.wait()
            ffmpeg = int((tmp_path / "pid").read_text())

            queued.drop()
            # The decode ends once ffmpeg is stopped.
            await asyncio.to_thread(files.shutdown)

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
