"""The queue: who shares a batch, what is computed again, and what a failure costs."""

import asyncio
import gc
import weakref
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest
from prometheus_client import REGISTRY

from asr.inference.batching import (
    BATCH_FAILURES,
    NEW_IN_A_ROW,
    LongRecord,
    MicroBatcher,
    ModelLost,
    PieceFailed,
    next_batch,
)
from asr.inference.engine import SINGLES, Chunk, Own
from asr.inference.transcript import Said
from asr.settings import Batching
from tests.apps import FakeEngine


def chunk(seconds: float) -> Chunk:
    return Chunk(np.zeros(int(seconds * 16_000), np.float32), "kk")


class Card(FakeEngine):
    """Texts that say how a piece was computed: "shared 2" is a piece of 2 s."""

    def text(self, kind: str, chunk: Chunk) -> str:
        return f"{kind} {chunk.seconds:g}"


@asynccontextmanager
async def serving(engine: FakeEngine, **changes: Any) -> AsyncIterator[MicroBatcher]:
    """The queue of a running service; its loop stops at the end, as at SIGTERM."""
    batcher = MicroBatcher(engine, Batching(**changes))
    loop = asyncio.create_task(batcher.serve())
    try:
        # A text that never comes is a failure, not a test that hangs.
        async with asyncio.timeout(5):
            yield batcher
    finally:
        loop.cancel()
        await asyncio.wait({loop})


async def outcomes(futures: Iterable[asyncio.Future[Said]]) -> list[object]:
    """Each text, or the type of the error instead of it."""
    done = await asyncio.gather(*futures, return_exceptions=True)
    return [
        type(item) if isinstance(item, BaseException) else item.text for item in done
    ]


def total(metric: str) -> float:
    return REGISTRY.get_sample_value(f"{metric}_total") or 0.0


def submit_long(
    batcher: MicroBatcher, batches: Iterable[Iterable[Chunk]]
) -> list[asyncio.Future[Said]]:
    """A long record cut at once: its batches come one after another."""
    record = LongRecord()
    return [said for batch in batches for said in batcher.submit_long(record, batch)]


@pytest.mark.parametrize("seed", range(20))
def test_a_batch_has_the_piece_that_waits_longest_and_the_most_audio(seed):
    rng = np.random.default_rng(seed)
    seconds = [int(s) for s in rng.integers(1, 31, size=int(rng.integers(1, 200)))]
    limit = float(rng.choice([30.0, 120.0, 480.0]))
    items = int(rng.choice([1, 4, 64]))

    batch = next_batch(seconds, limit, items)

    def fits(pieces: list[int]) -> bool:
        longest = max(seconds[i] for i in pieces)
        return len(pieces) <= items and len(pieces) * longest <= limit

    assert 0 in batch
    assert fits(batch)
    # The fullest of all batches of neighbours in length: nothing else is as close.
    order = sorted(range(len(seconds)), key=lambda i: seconds[i], reverse=True)
    others = [
        order[first:last]
        for first in range(len(order))
        for last in range(first + 1, min(first + items, len(order)) + 1)
        if 0 in order[first:last] and fits(order[first:last])
    ]
    audio = [sum(seconds[i] for i in pieces) for pieces in others]
    assert sum(seconds[i] for i in batch) == max(audio)


def test_a_piece_longer_than_the_limit_gets_a_batch_of_its_own():
    assert next_batch([50.0, 10.0, 10.0], 40.0, 64) == [0]


def test_close_lengths_share_a_batch():
    assert next_batch([1.0, 29.0, 1.1, 28.5, 0.9], 6.0, 64) == [2, 0, 4]
    assert next_batch([29.0, 1.0, 1.1, 28.5, 0.9], 60.0, 64) == [0, 3]


async def test_a_lone_short_record_is_computed_as_gigaam_computes_it():
    async with serving(Card()) as batcher:
        assert await outcomes(batcher.submit([chunk(2)])) == ["exact 2"]


async def test_records_of_many_requests_share_a_batch_and_get_their_own_texts():
    card = Card()
    async with serving(card) as batcher:
        requests = [batcher.submit([chunk(seconds)]) for seconds in (1, 3, 2)]

        texts = [await outcomes(request) for request in requests]

    assert texts == [["shared 1"], ["shared 3"], ["shared 2"]]
    assert card.calls == [("shared", [1, 3, 2])]


async def test_only_a_doubtful_text_is_computed_again_alone():
    card = Card(doubts=[2])
    checked, corrected = total("asr_checked_pieces"), total("asr_corrected_pieces")
    async with serving(card) as batcher:
        texts = await outcomes(batcher.submit([chunk(1), chunk(2), chunk(3)]))

    assert texts == ["shared 1", "alone 2", "shared 3"]
    assert card.calls == [("shared", [1, 2, 3]), ("alone", [2])]
    assert total("asr_checked_pieces") == checked + 1
    assert total("asr_corrected_pieces") == corrected + 1


async def test_nobody_waits_for_the_check_of_a_doubtful_text():
    card = Card(doubts=[2], holds=["alone"])
    async with serving(card) as batcher:
        sure, doubtful = batcher.submit([chunk(1), chunk(2)])
        await card.started.wait()

        assert (await sure).text == "shared 1"
        assert await outcomes(batcher.submit([chunk(4)])) == ["exact 4"]
        assert not doubtful.done()

        card.go.set()
        assert (await doubtful).text == "alone 2"


async def test_a_shared_batch_waits_for_the_doubtful_texts_before_it():
    """It would bring new ones faster than they are checked."""
    card = Card(doubts=[2], holds=["alone"])
    async with serving(card) as batcher:
        # One call takes all of them but the last.
        doubtful = batcher.submit([chunk(2)] * (SINGLES + 1))
        await card.started.wait()
        short = batcher.submit([chunk(5)])

        # A long record's batch brings none.
        assert await outcomes(submit_long(batcher, [[chunk(20)]])) == ["exact 20"]
        assert ("exact", [5]) not in card.calls

        card.go.set()
        assert await outcomes(doubtful) == ["alone 2"] * len(doubtful)
        assert await outcomes(short) == ["exact 5"]


async def test_the_piece_that_waits_longest_goes_first_with_those_like_it():
    card = Card(holds=["exact"])
    async with serving(card, max_batch_seconds=20) as batcher:
        futures = batcher.submit([chunk(5)])
        await card.started.wait()
        futures += batcher.submit(map(chunk, (4, 10, 3.6, 9.5, 4, 10, 3.2, 3.9)))
        card.go.set()
        await outcomes(futures)

    assert card.calls == [
        ("exact", [5]),
        ("shared", [4, 3.6, 4, 3.2, 3.9]),
        ("shared", [10, 9.5]),
        ("exact", [10]),
    ]


async def test_batches_of_a_long_record_stay_whole_and_everybody_takes_turns():
    """Nobody waits behind hours of somebody's audio: not a short record, not a longer
    one that came later."""
    card = Card(holds=["exact"])
    async with serving(card, max_batch_items=2) as batcher:
        futures = batcher.submit([chunk(1)])
        await card.started.wait()
        futures += submit_long(
            batcher, [[chunk(20), chunk(9), chunk(25)], [chunk(21)], [chunk(22)]]
        )
        futures += submit_long(batcher, [[chunk(7)]])
        futures += batcher.submit([chunk(3)] * 4)
        card.go.set()
        await outcomes(futures)

    assert card.calls == [
        ("exact", [1]),
        ("shared", [3, 3]),
        ("exact", [20, 9, 25]),
        ("shared", [3, 3]),
        ("exact", [7]),
        ("exact", [21]),
        ("exact", [22]),
    ]


async def test_a_batch_cut_later_waits_its_turn_behind_the_others():
    """Batches of long records come while the records are cut: each waits in turn."""
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        first, second = LongRecord(), LongRecord()
        futures = batcher.submit_long(first, [chunk(20)])
        await card.started.wait()
        futures += batcher.submit_long(second, [chunk(21)])
        futures += batcher.submit_long(second, [chunk(22)])
        futures += batcher.submit_long(first, [chunk(23)])
        card.go.set()

        assert await outcomes(futures) == [f"exact {s}" for s in (20, 21, 22, 23)]

    assert card.calls == [
        ("exact", [20]),
        ("exact", [21]),
        ("exact", [23]),
        ("exact", [22]),
    ]


async def test_the_first_batch_of_a_new_long_record_goes_before_the_others_next():
    """Its reader has no text yet. After that it takes turns like everybody."""
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(20)], [chunk(21)], [chunk(22)]])
        futures += submit_long(batcher, [[chunk(23)], [chunk(24)]])
        await card.started.wait()
        await asyncio.sleep(0.01)
        futures += submit_long(batcher, [[chunk(25)], [chunk(26)]])
        futures += submit_long(batcher, [[chunk(27)]])
        card.go.set()
        await outcomes(futures)

    assert [pieces for _, pieces in card.calls] == [
        [20],
        [23],
        # New ones, in the order they came.
        [25],
        [27],
        [21],
        [24],
        [26],
        [22],
    ]


async def test_new_long_records_do_not_hold_the_others_for_ever():
    """A client that sends its archive at full speed leaves a turn for those who came
    before."""
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(20)], [chunk(21)], [chunk(22)]])
        await card.started.wait()
        await asyncio.sleep(0.01)
        for _ in range(2 * NEW_IN_A_ROW):
            futures += submit_long(batcher, [[chunk(5)]])
        futures += submit_long(batcher, [[chunk(6)]])
        card.go.set()
        await outcomes(futures)

    crowd = [[5]] * NEW_IN_A_ROW
    # Two were on their way before the others came.
    assert [pieces for _, pieces in card.calls] == [
        [20],
        [21],
        *crowd,
        [22],
        *crowd,
        [6],
    ]


async def test_two_batches_are_on_their_way_at_once():
    """One heard, one searched (engine.py); the next one waits for a turn."""
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(20)], [chunk(21)], [chunk(22)]])
        await card.started.wait()
        await asyncio.sleep(0.01)

        assert card.calls == [("exact", [20]), ("exact", [21])]

        card.go.set()
        assert await outcomes(futures) == ["exact 20", "exact 21", "exact 22"]


async def test_a_close_choice_does_not_hold_the_next_batches():
    """gigaam's own search is slow: it runs beside them, even when every batch on its
    way needs it."""
    card = Card(close=[21, 22], holds=["gigaam"])
    async with serving(card) as batcher:
        futures = submit_long(
            batcher, [[chunk(20), chunk(21)], [chunk(22)], [chunk(23)], [chunk(24)]]
        )

        assert await outcomes(futures[3:]) == ["exact 23", "exact 24"]
        assert not any(future.done() for future in futures[:3])

        card.go.set()
        assert await outcomes(futures[:3]) == ["gigaam 20", "gigaam 21", "gigaam 22"]


async def test_few_batches_wait_for_gigaams_own_search():
    """Each holds the encoder's output in the server's memory."""
    card = Card(close=range(20, 30), holds=["gigaam"])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(seconds)] for seconds in range(20, 30)])
        await card.started.wait()
        await asyncio.sleep(0.01)

        # One is searched, two wait, and two more cannot leave their places.
        assert [kind for kind, _ in card.calls].count("exact") == 5

        card.go.set()
        assert await outcomes(futures) == [f"gigaam {s}" for s in range(20, 30)]


@pytest.mark.parametrize("kind", ["exact", "gigaam"])
async def test_a_batch_that_fails_once_is_computed_whole_again(kind):
    """Apart its pieces may round to other texts than gigaam's."""

    class Slip(Card):
        async def _call(self, name: str, chunks: list[Chunk]) -> list[Said]:
            slip = name == kind and all(call[0] != kind for call in self.calls)
            said = await super()._call(name, chunks)
            if slip:
                raise RuntimeError("out of memory")
            return said

    card = Slip(close=[20])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(20), chunk(21)]])

        assert await outcomes(futures) == ["gigaam 20", "gigaam 21"]
        assert not batcher.lost

    assert "alone" not in {name for name, _ in card.calls}


async def test_a_batch_whose_search_fails_is_computed_piece_by_piece():
    card = Card(close=[20])
    async with serving(card) as batcher:
        failures = REGISTRY.get_sample_value(
            "asr_batch_failures_total", {"kind": "gigaam"}
        )
        settle, card.settle = card.settle, failing  # type: ignore[method-assign]
        futures = submit_long(batcher, [[chunk(20), chunk(21)]])

        assert await outcomes(futures) == ["alone 20", "alone 21"]

        card.settle = settle  # type: ignore[method-assign]
        assert not batcher.lost
    after = REGISTRY.get_sample_value("asr_batch_failures_total", {"kind": "gigaam"})
    # Once more whole, before its pieces go alone.
    assert after == (failures or 0) + 2


async def failing(own: Own) -> list[Said]:
    raise RuntimeError("out of memory")


@pytest.mark.parametrize("kind", ["gigaam", "alone"])
async def test_a_record_does_not_stay_in_memory_till_the_next_doubt(kind):
    """An hour of sound is 230 MB, and the next doubt may come tomorrow."""
    card = Card(close=[20], doubts=[2])
    async with serving(card) as batcher:
        sound = np.zeros((20 if kind == "gigaam" else 2) * 16_000, np.float32)
        gone = weakref.ref(sound)
        piece = Chunk(sound[:], "kk")
        if kind == "gigaam":
            futures = submit_long(batcher, [[piece]])
        else:
            futures = batcher.submit([piece, chunk(1)])

        assert f"{kind} {piece.seconds:g}" in await outcomes(futures)

        del sound, piece, futures
        card.calls.clear()
        await asyncio.sleep(0.01)
        gc.collect()
        assert gone() is None


async def test_a_batch_of_a_long_record_runs_whole_while_anyone_needs_it():
    """Without one of its pieces it would be another batch, so another rounding."""
    card = Card()
    async with serving(card) as batcher:
        *unneeded, needed = submit_long(
            batcher, [[chunk(20), chunk(21)], [chunk(22), chunk(23)]]
        )
        for text in unneeded:
            text.cancel()

        assert (await needed).text == "exact 23"

    assert card.calls == [("exact", [22, 23])]


async def test_a_cpu_takes_the_batch_of_a_long_record_by_parts():
    """The first texts come sooner. A batch no larger than a part goes as it is."""
    card = Card()
    async with serving(card, long_items=2) as batcher:
        futures = submit_long(batcher, [[chunk(20), chunk(21), chunk(22)], [chunk(23)]])

        texts = await outcomes(futures)

    assert texts == ["shared 20", "shared 21", "shared 22", "exact 23"]
    assert card.calls == [
        ("shared", [20, 21]),
        ("shared", [22]),
        ("exact", [23]),
    ]


async def test_a_doubtful_part_is_computed_again_as_the_whole_batch():
    """Not alone: only gigaam's own batch rounds as gigaam does. The parts that still
    wait are not needed then, and a text that is written stays."""
    card = Card(doubts=[20, 22], holds=["shared", "exact"])
    checked, corrected = total("asr_checked_pieces"), total("asr_corrected_pieces")
    async with serving(card, long_items=2) as batcher:
        futures = submit_long(batcher, [map(chunk, range(20, 26))])
        await card.started.wait()
        await asyncio.sleep(0.01)
        # The two parts end. The whole batch is held, and the last part could go now.
        card.go.set()
        card.go.clear()
        await asyncio.sleep(0.01)
        card.go.set()

        texts = await outcomes(futures)

    assert texts == [
        "exact 20",
        "shared 21",
        "exact 22",
        "shared 23",
        "exact 24",
        "exact 25",
    ]
    # Two parts were on their way, each with a doubt: one batch settled both.
    assert card.calls == [
        ("shared", [20, 21]),
        ("shared", [22, 23]),
        ("exact", [20, 21, 22, 23, 24, 25]),
    ]
    assert total("asr_checked_pieces") == checked + 2
    assert total("asr_corrected_pieces") == corrected + 2


async def test_a_part_that_fails_does_not_fail_the_rest_of_its_batch():
    card = Card(bad=[21], holds=["shared"])
    async with serving(card, long_items=2) as batcher:
        futures = submit_long(batcher, [map(chunk, range(20, 26))])
        await card.started.wait()
        await asyncio.sleep(0.01)
        card.go.set()

        assert await outcomes(futures) == [
            "alone 20",
            PieceFailed,
            "shared 22",
            "shared 23",
            "alone 24",
            "alone 25",
        ]
        assert not batcher.lost


async def test_a_part_is_computed_only_for_the_pieces_somebody_needs():
    card = Card()
    async with serving(card, long_items=2) as batcher:
        *unneeded, needed = submit_long(batcher, [map(chunk, range(20, 24))])
        for text in unneeded:
            text.cancel()

        assert (await needed).text == "shared 23"

    assert card.calls == [("shared", [23])]


async def test_a_long_record_without_speech_has_no_texts():
    card = Card()
    async with serving(card) as batcher:
        assert batcher.submit_long(LongRecord(), []) == []
        for _ in range(2):
            assert await outcomes(batcher.submit([chunk(2)])) == ["exact 2"]


async def test_a_short_record_nobody_needs_leaves_the_queue():
    card = Card()
    async with serving(card) as batcher:
        gone, needed = batcher.submit([chunk(1), chunk(2)])
        gone.cancel()

        assert (await needed).text == "exact 2"

    assert card.calls == [("exact", [2])]


async def test_a_doubtful_text_nobody_needs_is_not_checked():
    card = Card(doubts=[1, 2], holds=["shared"])
    async with serving(card) as batcher:
        gone, needed = batcher.submit([chunk(1), chunk(2)])
        await card.started.wait()
        gone.cancel()
        card.go.set()

        assert (await needed).text == "alone 2"

    assert card.calls == [("shared", [1, 2]), ("alone", [2])]


@pytest.mark.parametrize("long", [False, True])
async def test_one_bad_piece_does_not_fail_the_others(long):
    pieces = [chunk(1), chunk(3), chunk(5)]
    async with serving(Card(bad=[3])) as batcher:
        futures = submit_long(batcher, [pieces]) if long else batcher.submit(pieces)

        assert await outcomes(futures) == ["alone 1", PieceFailed, "alone 5"]
        assert await outcomes(batcher.submit([chunk(2)])) == ["exact 2"]
        assert not batcher.lost


async def test_a_card_that_fails_on_silence_too_is_lost():
    async with serving(Card(bad=None)) as batcher:
        futures = batcher.submit([chunk(1), chunk(2)])
        futures += submit_long(batcher, [[chunk(20)]])

        assert await outcomes(futures) == [ModelLost] * 3
        assert batcher.lost
        with pytest.raises(ModelLost):
            batcher.submit([chunk(1)])


@pytest.mark.parametrize("kind", ["exact", "shared", "alone"])
async def test_a_card_that_hangs_is_lost(kind):
    card = Card(doubts=[1, 2], holds=[kind])
    async with serving(card, batch_timeout=0.02) as batcher:
        futures = batcher.submit(
            [chunk(1)] if kind == "exact" else [chunk(1), chunk(2)]
        )

        assert set(await outcomes(futures)) == {ModelLost}
        assert batcher.lost


async def test_the_loss_of_the_card_may_be_told_from_outside():
    """The VAD is on the card too, and may be the first to miss it."""
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        futures = submit_long(batcher, [[chunk(20)], [chunk(21)], [chunk(22)]])
        await card.started.wait()

        batcher.lose(RuntimeError("the card is gone"))

        assert await outcomes(futures) == [ModelLost] * 3
        assert batcher.lost


async def test_there_is_room_again_once_enough_texts_are_written():
    card = Card(holds=["shared"])
    async with serving(card, max_queue_seconds=3) as batcher:
        await batcher.room()
        futures = batcher.submit([chunk(1), chunk(2)])
        room = asyncio.create_task(batcher.room())
        await card.started.wait()
        assert not room.done()
        assert batcher.filled == 1

        card.go.set()
        await room

        assert await outcomes(futures) == ["shared 1", "shared 2"]
        assert batcher.filled == 0
        assert REGISTRY.get_sample_value("asr_queue_seconds") == 0


async def test_a_client_that_leaves_makes_room():
    card = Card(holds=["exact"])
    async with serving(card, max_queue_seconds=3) as batcher:
        (text,) = batcher.submit([chunk(3)])
        await card.started.wait()

        text.cancel()

        await batcher.room()


async def test_stopping_cancels_every_text_the_service_owes():
    card = Card(holds=["exact"])
    async with serving(card) as batcher:
        futures = batcher.submit([chunk(1)]) + submit_long(batcher, [[chunk(20)]])
        await card.started.wait()

    assert all(future.cancelled() for future in futures)
    assert not batcher.lost


async def test_failures_are_shown_as_zero_before_the_first_one():
    """Prometheus sees a rise only in a series it saw before (deploy/alerts.yaml)."""
    BATCH_FAILURES.clear()

    MicroBatcher(FakeEngine(), Batching())

    for kind in ("shared", "exact", "alone", "gigaam"):
        labels = {"kind": kind}
        assert REGISTRY.get_sample_value("asr_batch_failures_total", labels) == 0
