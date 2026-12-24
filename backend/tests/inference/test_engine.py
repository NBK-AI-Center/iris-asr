"""The engine: gigaam's own texts and word times, and honest doubt in batches it
would not run."""

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import torch
from prometheus_client import REGISTRY
from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode

from asr.inference import decoding, engine
from asr.inference.convolution import CpuEncoder
from asr.inference.decoding import Walk
from asr.inference.encoder import Encoder
from asr.inference.engine import (
    SINGLES,
    Chunk,
    Own,
    Recognizer,
    TorchEngine,
    open_model,
    peak_memory,
)
from asr.inference.kernels import Send
from asr.inference.search import CardWalk, weights
from asr.inference.transcript import Said, Word
from asr.settings import ON_CPU, Batching, Model, Segmentation
from tests import tiny
from tests.apps import quiet_settings
from tests.card import CudaArithmetic, Processor, autocast, refusing, spoiled

PIECES = [
    (0.05, "ru"),
    (0.5, "kk"),
    (1.3, "en"),
    (2.7, "auto"),
    (4.1, "ru-kk"),
    (7.9, "kz"),
    (11.2, "kk"),
    (29.9, "ru"),
]
# On a CPU in fp32 another shape of the batch moves the scores by far less.
NOISE = 1e-3


@pytest.fixture(scope="module")
def model():
    return tiny.asr()


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return [
        Chunk(tiny.speech(seconds, seed=index), language, words=True)
        for index, (seconds, language) in enumerate(PIECES)
    ]


@pytest.fixture(scope="module")
def gigaams(model, chunks, tmp_path_factory) -> list[Said]:
    """What gigaam's transcribe() says, file by file: the text and the timed words."""
    said = []
    path: Path = tmp_path_factory.mktemp("pieces") / "piece.wav"
    for chunk in chunks:
        soundfile.write(path, chunk.samples, 16_000, subtype="FLOAT")
        result = model.transcribe(
            str(path), word_timestamps=True, language=chunk.language
        )["e2e"]
        words = tuple(Word(word.text, word.start, word.end) for word in result.words)
        said.append(Said(result.text, words))
    assert all(item.words for item in said)
    assert len({item.text for item in said}) > 1
    return said


@contextmanager
def threads(recognizer: Recognizer) -> Iterator[TorchEngine]:
    """The engine of the service on its threads, without a warm-up."""
    with (
        ThreadPoolExecutor(1) as encoder,
        ThreadPoolExecutor(1) as search,
        ThreadPoolExecutor(1) as singles,
    ):
        yield TorchEngine(recognizer, encoder, search, singles)


@pytest.fixture(scope="module", params=["PyTorch's convolution", "ours"])
def recognizer(request, model) -> Recognizer:
    """As it is on a CPU with oneDNN, and on one without it (ADR 0024)."""
    ours = CpuEncoder(model) if request.param == "ours" else None
    return Recognizer(model, NOISE, ours)


def test_pieces_alone_get_the_texts_and_words_of_gigaams_transcribe(
    recognizer, chunks, gigaams
):
    assert recognizer.alone(chunks) == gigaams


def test_a_batch_of_gigaams_own_gets_its_texts_and_words(recognizer, chunks, gigaams):
    heard = recognizer.hear(chunks)

    assert recognizer.exact(heard) == gigaams
    assert recognizer.gigaam(heard.for_gigaam()) == gigaams


def test_the_encoder_never_waits_for_what_the_card_computes(chunks):
    """Its thread sends the next batch meanwhile (ADR 0020). The tensors here hold no
    data, so whoever reads one is caught, as the search is."""
    recognizer = Recognizer(tiny.asr(), NOISE)

    with FakeTensorMode(allow_non_fake_inputs=True):
        heard = recognizer.hear(chunks)
        recognizer.hear(chunks, shared=True)
        with pytest.raises(DataDependentOutputException):
            recognizer.exact(heard)


def test_a_shared_batch_gives_the_same_texts_and_words(model, chunks, gigaams):
    recognizer = Recognizer(model, NOISE)

    drafts = recognizer.drafts(recognizer.hear(chunks, shared=True))

    assert [draft.said for draft in drafts] == gigaams
    assert all(draft.sure for draft in drafts)


def test_a_shared_batch_is_never_left_to_gigaams_own_search(model, chunks):
    """gigaam has no such batch: its doubtful pieces are computed alone."""
    recognizer = Recognizer(model, NOISE)

    with pytest.raises(ValueError, match="not one of gigaam's"):
        recognizer.hear(chunks, shared=True).for_gigaam()


def test_words_are_timed_only_where_they_are_asked_for(model, chunks, gigaams):
    """The texts stay gigaam's; a piece without the request has no words."""
    recognizer = Recognizer(model, NOISE)
    asked = [replace(chunk, words=index % 2 == 0) for index, chunk in enumerate(chunks)]
    expected = [
        item if index % 2 == 0 else Said(item.text, ())
        for index, item in enumerate(gigaams)
    ]
    plain = [replace(chunk, words=False) for chunk in chunks]
    texts = [Said(item.text, ()) for item in gigaams]

    for pieces, said in ((asked, expected), (plain, texts)):
        assert recognizer.alone(pieces) == said
        assert recognizer.exact(recognizer.hear(pieces)) == said
        assert recognizer.gigaam(recognizer.hear(pieces).for_gigaam()) == said
        drafts = recognizer.drafts(recognizer.hear(pieces, shared=True))
        assert [draft.said for draft in drafts] == said


def test_under_noise_the_texts_are_the_same_but_not_sure(model, chunks, gigaams):
    recognizer = Recognizer(model, noise=100.0)

    drafts = recognizer.drafts(recognizer.hear(chunks, shared=True))

    assert [draft.said for draft in drafts] == gigaams
    assert not any(draft.sure for draft in drafts)


async def test_batches_come_to_the_model_as_gigaam_pads_them(
    model, chunks, monkeypatch
):
    heard = tiny.listen(model, monkeypatch)

    with threads(Recognizer(model, NOISE)) as torch_engine:
        await torch_engine.shared(chunks[:3])
        await torch_engine.exact(chunks[3:5])

    assert [batch.waves.shape[1] / 16_000 for batch in heard] == [1.3, 4.1]
    for batch, pieces in zip(heard, (chunks[:3], chunks[3:5]), strict=True):
        assert batch.languages == [piece.language for piece in pieces]
        assert batch.lengths == [piece.samples.size for piece in pieces]
        assert_padded(batch.waves, pieces)


def test_shared_batches_come_to_a_card_in_few_shapes(model, chunks):
    """cuDNN plans each new shape, so there such a batch is whole seconds wide."""
    waves, _ = Recognizer(model, NOISE)._gather(chunks[:3], whole_seconds=True)

    assert waves.shape == (3, 2 * 16_000)
    assert_padded(waves, chunks[:3])


def assert_padded(waves: torch.Tensor, pieces: Sequence[Chunk]) -> None:
    """Silence after the end of each piece."""
    for row, piece in zip(waves.numpy(), pieces, strict=True):
        samples, rest = np.split(row, [piece.samples.size])
        assert np.array_equal(samples, piece.samples)
        assert not rest.any()


@pytest.mark.parametrize(("noise", "searches"), [(0.0, []), (100.0, [3, 5, 1])])
async def test_a_close_choice_is_left_to_gigaams_own_steps(
    recognizer, model, chunks, gigaams, monkeypatch, noise, searches
):
    """They read what the encoder gave, so no batch is heard twice; but a convolution
    of our own may round otherwise, and then gigaam's encoder hears it too."""
    twice = searches if recognizer.encoder else []
    sizes: list[int] = []
    decode = model._decode

    def seen(encoded: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(encoded))
        return decode(encoded, *args, **kwargs)

    heard = tiny.listen(model, monkeypatch)
    monkeypatch.setattr(model, "_decode", seen)
    monkeypatch.setattr(engine, "HEAD_NOISE", {"cpu": noise})
    before = REGISTRY.get_sample_value("asr_gigaam_searches_total") or 0.0

    with threads(recognizer) as torch_engine:
        texts = []
        for batch in (chunks[:3], chunks[3:]):
            found = await torch_engine.exact(batch)
            assert isinstance(found, Own) == bool(searches)
            if isinstance(found, Own):
                found = await torch_engine.settle(found)
            texts.append(found)
        alone = await torch_engine.alone(chunks[:1])

    assert texts == [gigaams[:3], gigaams[3:]]
    assert alone == gigaams[:1]
    assert sizes == searches
    assert len(heard) == 3 + len(twice)
    after = REGISTRY.get_sample_value("asr_gigaam_searches_total")
    assert after == before + len(searches)


def test_each_piece_of_a_batch_hears_its_own_language(model):
    """The tags reach the encoder row by row, as LanguageEmbedding.encode_tags does."""
    samples = torch.from_numpy(tiny.speech(3.0, seed=7)).unsqueeze(0).repeat(3, 1)
    lengths = torch.full((3,), samples.shape[1])

    with torch.inference_mode():
        mixed, _ = model.forward(samples, lengths, ["ru", "kk", "en"])
        alone = [
            model.forward(samples[:1], lengths[:1], [tag])[0]
            for tag in ("ru", "kk", "en")
        ]

    assert not torch.equal(alone[0], alone[1])
    for row, single in enumerate(alone):
        torch.testing.assert_close(mixed[row : row + 1], single)


async def test_any_batch_of_the_service_fits_what_the_card_records(
    model, chunks, gigaams, monkeypatch
):
    """The card records the search once, at the start (ADR 0022). A batch that did not
    fit would be searched the slow way, step by step."""
    recorded: list[int] = []
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(Walk, "record", lambda walk, memory: recorded.append(walk.rows))
    recognizer = Recognizer(model, NOISE)
    largest = [Chunk(tiny.speech(30.0), "ru")] * Segmentation().fr_batch_size
    limits = Batching()

    with threads(recognizer) as torch_engine:
        await torch_engine.record(largest, limits.max_batch_items)
        assert recorded == [16, 32, 64, 128, SINGLES]
        # From here on nobody makes a walk of its own.
        monkeypatch.setattr(decoding, "Walk", None)
        drafts = await torch_engine.shared(chunks)
        batch = await torch_engine.exact(chunks)
        alone = await torch_engine.alone(chunks)

    assert [draft.said for draft in drafts] == batch == alone == gigaams
    _, size, width = recognizer.hear(largest[:1]).frames.shape
    assert recognizer.batches[0].fits(torch.empty(len(largest), size, width))
    assert recognizer.singles[0].fits(torch.empty(SINGLES, size, width))
    for seconds in range(1, 31):
        items = min(limits.max_batch_items, int(limits.max_batch_seconds // seconds))
        piece = Chunk(np.zeros(seconds * 16_000, np.float32), "ru")
        size = recognizer.hear([piece], shared=True).frames.shape[1]
        shared = torch.empty(items, size, width)
        assert any(walk.fits(shared) for walk in recognizer.batches), seconds


@pytest.mark.parametrize("trouble", [None, "other labels", "no command is taken"])
def test_our_own_commands_say_what_gigaams_steps_say(
    chunks, tmp_path, monkeypatch, trouble
):
    """The whole path of a card (ADR 0023). A search that does not prove itself is not
    recorded: PyTorch's steps are."""
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(Walk, "record", lambda walk, memory: None)
    model = tiny.asr()
    model.encoder.half()

    def heard_by(recognizer: Recognizer) -> tuple[Any, ...]:
        return (
            recognizer.exact(recognizer.hear(chunks)),
            recognizer.drafts(recognizer.hear(chunks, shared=True)),
            recognizer.alone(chunks),
        )

    with autocast(model.encoder):
        expected = heard_by(Recognizer(model, NOISE))
    card = Processor(tmp_path)
    sends: dict[str | None, Send] = {
        None: card,
        "other labels": spoiled(card, "say", 10),
        "no command is taken": refusing,
    }
    search = partial(CardWalk, weights=weights(model.heads["e2e"]), send=sends[trouble])
    ours = Recognizer(model, NOISE, Encoder(model, card), search)
    with CudaArithmetic(casts=False):
        size = ours.hear([Chunk(tiny.speech(30.0), "ru")]).frames.shape[1]
        ours.record(ours.batches, [len(chunks)], len(chunks) * size)
        ours.record(ours.singles, [SINGLES], SINGLES * size)
        found = heard_by(ours)

    assert not isinstance(expected[0], Own)
    assert found == expected
    recorded = {type(walk) for walk in (*ours.batches, *ours.singles)}
    assert recorded == {CardWalk if trouble is None else Walk}
    # The log names the engine by this.
    assert ours.by_kernels == (trouble is None)


async def test_the_card_gives_its_memory_at_the_start(model, monkeypatch):
    """The largest batches, gigaam's own search beside them and a piece alone run before
    the first request."""
    sizes = sizes_heard(monkeypatch)
    before = REGISTRY.get_sample_value("asr_gigaam_searches_total") or 0.0

    with threads(Recognizer(model, NOISE)) as torch_engine:
        await torch_engine.warm_up([Chunk(tiny.speech(1.0), "ru")] * 3)

    assert sizes == [3, 3, 3, 1]
    assert REGISTRY.get_sample_value("asr_gigaam_searches_total") == before + 1


@pytest.mark.parametrize("onednn", [True, False])
@pytest.mark.parametrize(
    "settings", [quiet_settings(model=Model(device="cpu")), ON_CPU]
)
async def test_the_model_opens_and_answers_on_a_cpu(
    model_dir, chunks, gigaams, monkeypatch, settings, onednn
):
    monkeypatch.setattr(torch.backends.mkldnn, "is_available", lambda: onednn)
    sizes = sizes_heard(monkeypatch)

    async with open_model(model_dir, settings) as opened:
        assert isinstance(opened.engine, TorchEngine)
        assert (opened.engine.recognizer.encoder is None) == onednn
        # A second of silence: the weights are read before the first request.
        assert sizes == [1]
        drafts = await opened.engine.shared(chunks[:3])
        batch = await opened.engine.exact(chunks[:3])
        alone = await opened.engine.alone(chunks[:3])

    assert [draft.said for draft in drafts] == batch == alone == gigaams[:3]
    assert sizes == [1, 3, 3, 1, 1, 1]
    assert opened.name == "cpu-fp32"
    assert opened.info.heads == ("e2e",)
    assert opened.vad.step_sec == 0.04


def sizes_heard(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Pieces in each batch the encoder hears from now on."""
    sizes: list[int] = []
    hear = Recognizer.hear

    def seen(self: Recognizer, batch: list[Chunk], **kwargs: bool) -> Any:
        sizes.append(len(batch))
        return hear(self, batch, **kwargs)

    monkeypatch.setattr(Recognizer, "hear", seen)
    return sizes


def test_peak_memory_on_a_cpu_is_zero():
    with peak_memory(torch.device("cpu")) as peak:
        torch.zeros(10)

    assert peak == [0]
