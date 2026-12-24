"""The model folder: loaded into gigaam's classes, from safetensors only."""

import json
import shutil
from pathlib import Path
from typing import Any

import gigaam
import pytest
import sentencepiece
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from asr.inference.engine import Chunk, Recognizer
from asr.inference.loader import (
    ModelUnusable,
    _weights,
    gigaam_commit,
    load_asr,
    load_vad,
    sha256_of,
)
from asr.inference.transcript import Said
from tests import tiny

PINNED = "323ca6982c2238f9a7dd728e769dce09e1bcb908"


def copy(model_dir: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(model_dir, tmp_path / "model"))


def said(model: Any) -> list[list[Said]]:
    """What the model says in a few pieces of sound: the texts and the words' times."""
    recognizer = Recognizer(model, noise=0)
    found = [
        recognizer.gigaam(recognizer.hear(batch).for_gigaam())
        for batch in (
            [Chunk(tiny.speech(0.7, seed=0), "ru"), Chunk(tiny.speech(3.2), "kk")],
            [Chunk(tiny.speech(29.0, seed=3), "ru-kk")],
        )
    ]
    assert all(item.text for batch in found for item in batch)
    return found


def test_the_folder_gives_the_same_model(model_dir):
    model, info = load_asr(model_dir, device="cpu", fp16_encoder=True)

    assert said(model) == said(tiny.asr())
    assert info.languages == ("ru", "en", "kk")
    assert info.gigaam_commit == PINNED
    assert info.weights_sha256 == sha256_of([model_dir / "model.safetensors"])
    assert model.cfg.encoder_autocast_dtype == "float32"


def test_the_weights_want_gradients_as_gigaams_do(model_dir):
    """Nobody computes them, but without the mark PyTorch multiplies a batch of matrices
    by another program of the card: another last bit."""
    model, _ = load_asr(model_dir, device="cpu", fp16_encoder=True)

    ours, gigaams = (
        {name: value.requires_grad for name, value in one.named_parameters()}
        for one in (model, tiny.asr())
    )
    assert ours.items() <= gigaams.items()


def test_no_random_weights_are_drawn_for_the_model(model_dir):
    """On 0.8 billion of them the start would wait seconds, and hold them all beside the
    real ones."""
    before = torch.random.get_rng_state()

    load_asr(model_dir, device="cpu", fp16_encoder=True)

    assert torch.equal(torch.random.get_rng_state(), before)


def test_on_a_cpu_the_weights_stay_in_the_file(model_dir):
    """The system reads them as it needs, and two processes share them."""
    file = (model_dir / "model.safetensors").read_bytes()
    size = int.from_bytes(file[:8], "little")
    stored = json.loads(file[8 : 8 + size])

    model, _ = load_asr(model_dir, device="cpu", fp16_encoder=True)

    # They lie in memory as in the file, one after another.
    places = {item["data_offsets"][0] for item in stored.values() if "dtype" in item}
    known = "heads.e2e.joint.pred.weight"
    start = model.get_parameter(known).data_ptr()
    start -= stored[f"model.{known}"]["data_offsets"][0]
    assert {value.data_ptr() - start for value in model.parameters()} <= places


def test_for_a_card_only_the_encoder_is_halved(model_dir):
    """As gigaam does it: the same rounding, and the heads in fp32."""
    model = tiny.asr()
    halved = tiny.asr()
    halved.encoder.half()
    files = [model_dir / "model.safetensors"]

    weights = _weights(files, model, torch.device("cpu"), half_encoder=True)

    expected = halved.state_dict()
    assert weights.keys() == expected.keys()
    for name, value in weights.items():
        assert value.dtype == expected[name].dtype, name
        assert torch.equal(value, expected[name]), name


@pytest.mark.parametrize("change", ["missing", "unknown", "another shape"])
def test_weights_of_another_model_are_refused(model_dir, tmp_path, change):
    folder = copy(model_dir, tmp_path)
    file = str(folder / "model.safetensors")
    state = {name: value.clone() for name, value in load_file(file).items()}
    name = "model.heads.e2e.joint.pred.weight"
    if change == "missing":
        del state[name]
    elif change == "unknown":
        state["model.encoder.new"] = torch.zeros(1)
    else:
        state[name] = torch.zeros(1, 2)
    save_file(state, file)

    with pytest.raises(RuntimeError, match="state_dict"):
        load_asr(folder, device="cpu", fp16_encoder=True)


def test_shards_load_as_one_file(model_dir, tmp_path):
    folder = copy(model_dir, tmp_path)
    state = load_file(str(folder / "model.safetensors"))
    (folder / "model.safetensors").unlink()
    names = sorted(state)
    half = len(names) // 2
    parts = {"model-1.safetensors": names[:half], "model-2.safetensors": names[half:]}
    for file, keys in parts.items():
        save_file({key: state[key] for key in keys}, str(folder / file))
    index = {"weight_map": {key: file for file, keys in parts.items() for key in keys}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))

    model, info = load_asr(folder, device="cpu", fp16_encoder=False)

    assert said(model) == said(tiny.asr())
    assert info.weights_sha256 == sha256_of([folder / file for file in sorted(parts)])


def test_a_missing_shard_is_named(model_dir, tmp_path):
    folder = copy(model_dir, tmp_path)
    (folder / "model.safetensors").unlink()
    index = {"weight_map": {"model.x": "model-9.safetensors"}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))

    with pytest.raises(ModelUnusable, match="model-9"):
        load_asr(folder, device="cpu", fp16_encoder=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: (f / "config.json").unlink(), "no config.json"),
        (lambda f: (f / "config.json").write_text("{}"), "under 'cfg'"),
        (lambda f: (f / "config.json").write_text("[1]"), "under 'cfg'"),
        (lambda f: (f / "model.safetensors").unlink(), "no model.safetensors"),
    ],
)
def test_a_broken_folder_is_refused(model_dir, tmp_path, change, message):
    folder = copy(model_dir, tmp_path)
    change(folder)

    with pytest.raises(ModelUnusable, match=message):
        load_asr(folder, device="cpu", fp16_encoder=True)


def test_tokenizers_are_read_from_the_folder(tmp_path):
    """A sentencepiece tokenizer named in config.json comes from the model folder."""
    folder = tmp_path / "model"
    folder.mkdir()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(["сәлем әлем", "привет мир", "hello world"] * 50))
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "raw_tokenizer"),
        vocab_size=23,
        minloglevel=2,
    )
    cfg = tiny.config()
    cfg["heads"]["raw"] = tiny.head(24)
    cfg["decodings"]["raw"] = {
        "_target_": "gigaam.decoding.RNNTGreedyDecoding",
        "max_symbols_per_step": 3,
        "model_path": str(folder / "raw_tokenizer.model"),
    }
    model = gigaam.GigaAMDualASR(OmegaConf.create(cfg))
    save_file(
        {f"model.{k}": v.clone() for k, v in model.state_dict().items()},
        str(folder / "model.safetensors"),
    )
    # Written elsewhere at training time: only the file name counts.
    cfg["decodings"]["raw"]["model_path"] = "/elsewhere/raw_tokenizer.model"
    (folder / "config.json").write_text(json.dumps({"cfg": cfg}))

    loaded, _ = load_asr(folder, device="cpu", fp16_encoder=True, all_heads=True)

    assert len(loaded.decodings["raw"].tokenizer) == 23
    assert not loaded.decodings["raw"].tokenizer.charwise
    (folder / "raw_tokenizer.model").unlink()
    with pytest.raises(ModelUnusable, match=r"raw_tokenizer\.model"):
        load_asr(folder, device="cpu", fp16_encoder=True)


def test_the_vad_loads_in_fp32(model_dir):
    vad = load_vad(model_dir, device="cpu")

    assert vad.step_sec == 0.04
    assert all(
        p.dtype.is_floating_point and p.dtype.itemsize == 4 for p in vad.parameters()
    )
    assert vad.speech_probs(torch.zeros(16_000)).ndim == 1


def test_a_folder_without_the_vad_is_refused(model_dir, tmp_path):
    folder = copy(model_dir, tmp_path)
    (folder / "vad.safetensors").unlink()

    with pytest.raises(ModelUnusable, match=r"vad\.safetensors"):
        load_vad(folder, device="cpu")


def test_the_pinned_gigaam_is_installed():
    assert gigaam_commit() == PINNED


def test_only_the_head_the_service_runs_is_kept(model_dir):
    """raw shares with e2e only the encoder's output: without it e2e stays as it was."""
    both, named = load_asr(model_dir, device="cpu", fp16_encoder=True, all_heads=True)
    alone, info = load_asr(model_dir, device="cpu", fp16_encoder=True)

    assert named.heads == ("e2e", "raw")
    assert info.heads == tuple(alone.heads) == tuple(alone.decodings) == ("e2e",)
    assert said(alone) == said(both)


@pytest.mark.parametrize(
    "target",
    ["subprocess.run", "gigaam.os.system", "gigaam.load_model", "gigaam.no.such", 7],
)
def test_a_config_that_builds_more_than_gigaam_is_refused(model_dir, tmp_path, target):
    """gigaam builds what a _target_ names, so config.json could run any code."""
    folder = copy(model_dir, tmp_path)
    cfg = tiny.config()
    cfg["decodings"]["e2e"] = {**cfg["decodings"]["e2e"], "_target_": target}
    (folder / "config.json").write_text(json.dumps({"cfg": cfg}))

    with pytest.raises(ModelUnusable, match="not a class of gigaam"):
        load_asr(folder, device="cpu", fp16_encoder=True)


CTC = {"_target_": "gigaam.decoder.CTCHead", "feat_in": 32, "num_classes": 38}


@pytest.mark.parametrize(
    ("heads", "message"),
    [
        ({"raw": tiny.head(36)}, "no e2e head"),
        (None, "no e2e head"),
        ({"e2e": CTC, "raw": tiny.head(36)}, "not RNN-T"),
    ],
)
def test_a_model_the_search_cannot_run_is_refused(model_dir, tmp_path, heads, message):
    folder = copy(model_dir, tmp_path)
    (folder / "config.json").write_text(
        json.dumps({"cfg": tiny.config() | {"heads": heads}})
    )

    with pytest.raises(ModelUnusable, match=message):
        load_asr(folder, device="cpu", fp16_encoder=True)
