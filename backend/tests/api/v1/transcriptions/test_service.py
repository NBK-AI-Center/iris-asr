"""The steps of a record: Waiting while a step lasts, the rest dropped at a leave."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from asr.api.codes import Unavailable
from asr.api.v1.transcriptions import service
from asr.api.v1.transcriptions.codes import AudioTooLong, AudioUnsupported
from asr.api.v1.transcriptions.service import Transcriber
from asr.inference import audio, segmentation
from asr.inference.batching import IN_FLIGHT
from asr.inference.intake import Queued
from asr.inference.transcript import Record, Said
from asr.settings import Audio, Segmentation, Stream
from tests import tiny
from tests.apps import FakeEngine, HeldThreads, app_for, quiet_settings, serving
from tests.audio import flac, held_ffmpeg, wav

PING = 0.02
SILENCE = wav(np.zeros(1_000, np.float32))
LONG = wav(tiny.speech(75.0, seed=75))


async def finish(transcriber: Transcriber, record: bytes) -> None:
    """A record to its last step."""
    async for _ in transcriber.transcribe(record, "kk"):
        pass


@pytest.mark.parametrize("step", ["short_files", "long_files", "cutter"])
async def test_a_long_step_says_it_is_still_working(identity, step):
    """A sign of life at least every ping_seconds."""
    app = app_for(quiet_settings(stream=Stream(ping_seconds=PING)))
    seen: list[str] = []
    with HeldThreads() as held:
        async with asyncio.timeout(5), serving(app, identity):
            whole = app.state.transcriber
            transcriber = replace(whole, intake=replace(whole.intake, **{step: held}))
            record = LONG if step in {"long_files", "cutter"} else SILENCE
            async with aclosing(transcriber.transcribe(record, "kk")) as steps:
                async for event in steps:
                    seen.append(type(event).__name__)
                    if seen.count("Waiting") == 3:
                        held.go.set()

    assert seen.count("Waiting") >= 3
    assert seen[-2:] == ["Piece", "Finished"]


async def test_a_quick_record_says_only_what_it_heard(identity):
    app = app_for(quiet_settings(stream=Stream(ping_seconds=1.0)))
    async with serving(app, identity):
        steps = app.state.transcriber.transcribe(SILENCE, "kk")
        seen = [type(event).__name__ async for event in steps]

    assert seen == ["Piece", "Finished"]


async def test_a_client_that_leaves_takes_its_pieces_out_of_the_queue(identity):
    engine = FakeEngine(holds=["exact"])
    settings = quiet_settings(
        stream=Stream(ping_seconds=PING), segmentation=Segmentation(fr_batch_size=1)
    )
    app = app_for(settings, engine=engine)
    async with asyncio.timeout(5), serving(app, identity):
        transcriber = app.state.transcriber
        steps = transcriber.transcribe(LONG, "kk")
        async for _ in steps:
            if engine.started.is_set():
                break
        await steps.aclose()
        on_their_way = len(engine.calls)
        engine.go.set()
        # Whoever comes next is served at once: nothing of that record is left.
        await finish(transcriber, SILENCE)

    # The batches on their way are finished; no other batch of the record starts.
    assert 0 < on_their_way <= IN_FLIGHT
    assert [len(seconds) for _, seconds in engine.calls] == [1] * (on_their_way + 1)
    assert engine.calls[-1] == ("exact", [1_000 / 16_000])


async def test_a_client_that_leaves_while_its_file_is_decoded_leaves_nothing(identity):
    engine = FakeEngine()
    app = app_for(quiet_settings(stream=Stream(ping_seconds=PING)), engine=engine)
    with HeldThreads() as held:
        async with asyncio.timeout(5), serving(app, identity):
            whole = app.state.transcriber
            intake = replace(whole.intake, short_files=held)
            transcriber = replace(whole, intake=intake)
            steps = transcriber.transcribe(SILENCE, "kk")
            await anext(steps)
            await steps.aclose()
            held.go.set()

            await finish(transcriber, wav(np.zeros(32_000, np.float32)))

    assert engine.calls == [("exact", [2.0])]


async def test_what_is_not_audio_is_refused_by_the_service_too(identity):
    app = app_for()
    async with serving(app, identity):
        with pytest.raises(AudioUnsupported):
            await finish(app.state.transcriber, b"%PDF-1.7")


class Fed:
    """An intake whose long record gets its pieces from the test."""

    def __init__(self) -> None:
        self.queued: Queued | None = None
        self.cut = asyncio.Event()

    async def take(self, data: bytes, language: str, *, words: bool) -> Queued:
        self.queued = Queued()
        self.queued.follow(self._record())
        return self.queued

    async def _record(self) -> Record:
        await self.cut.wait()
        samples = np.zeros(16_000, np.float32)
        return Record(1.0, [segmentation.Piece(samples, 0.0, 1.0)])


async def test_a_piece_that_comes_while_a_waiting_is_sent_goes_at_once(identity):
    app = app_for(quiet_settings(stream=Stream(ping_seconds=PING)))
    fed = Fed()
    async with asyncio.timeout(5), serving(app, identity):
        transcriber = replace(app.state.transcriber, intake=cast(Any, fed))
        steps = transcriber.transcribe(SILENCE, "kk")
        assert await anext(steps) == service.Waiting()
        said = asyncio.get_running_loop().create_future()
        said.set_result(Said("a", ()))
        assert fed.queued is not None
        fed.queued.add([said])

        assert await anext(steps) == service.Piece(0, "a")
        fed.cut.set()
        assert type(await anext(steps)) is service.Finished


async def test_a_lost_card_is_an_unavailable_service(identity):
    app = app_for(engine=FakeEngine(bad=None))
    async with serving(app, identity):
        transcriber = app.state.transcriber
        for _ in range(2):
            with pytest.raises(Unavailable):
                await finish(transcriber, SILENCE)

        assert transcriber.lost


# Each piece a batch of its own, and the VAD in blocks of 10 s.
EARLY = Segmentation(fr_batch_size=1, vad_batch_size=1)


async def test_the_first_texts_of_a_long_record_come_while_it_is_decoded(
    identity, tmp_path, monkeypatch
):
    fake = held_ffmpeg(tmp_path, tiny.speech(120.0, seed=7), seconds=60.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    app = app_for(quiet_settings(stream=Stream(ping_seconds=PING), segmentation=EARLY))
    go = tmp_path / "go"
    early = []
    async with asyncio.timeout(10), serving(app, identity):
        steps = app.state.transcriber.transcribe(flac(tmp_path).read_bytes(), "kk")
        async for event in steps:
            if type(event).__name__ == "Piece" and not go.exists():
                # ffmpeg still waits on its first minute.
                early.append(event)
                go.touch()
            last = event

    assert early
    assert type(last).__name__ == "Finished"
    assert last.transcript.duration == 120.0


async def test_a_record_found_too_long_fails_after_the_texts_before_it(
    identity, tmp_path, monkeypatch
):
    fake = held_ffmpeg(tmp_path, tiny.speech(90.0, seed=7), seconds=50.0)
    monkeypatch.setattr(audio, "FFMPEG", str(fake))
    app = app_for(quiet_settings(audio=Audio(max_seconds=60), segmentation=EARLY))
    seen: list[str] = []

    async def follow(transcriber: Transcriber) -> None:
        async for event in transcriber.transcribe(flac(tmp_path).read_bytes(), "kk"):
            seen.append(type(event).__name__)
            if seen[-1] == "Piece":
                # Only now does ffmpeg go past the limit.
                (tmp_path / "go").touch()

    async with asyncio.timeout(10), serving(app, identity):
        with pytest.raises(AudioTooLong) as refused:
            await follow(app.state.transcriber)

    assert "Piece" in seen
    assert refused.value.params == {"maxSeconds": "60"}
