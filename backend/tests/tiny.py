"""A model of the real architecture with random weights, small enough for a CPU.

The same classes as Iris-ASR-0.8B: a Zapformer encoder, two RNN-T heads, language
conditioning, a preprocessor without centring; and a Conformer VAD. Only the sizes
are small. Tests compare the service's path with gigaam's own on it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gigaam
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

E2E = list(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя.,?")
RAW = list(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
LANGUAGES = ["ru", "en", "kk"]
RATE = 16_000


def head(classes: int) -> dict[str, Any]:
    return {
        "_target_": "gigaam.decoder.RNNTHead",
        "decoder": {"num_classes": classes, "pred_hidden": 16, "pred_rnn_layers": 1},
        "joint": {
            "enc_hidden": 32,
            "joint_hidden": 16,
            "num_classes": classes,
            "pred_hidden": 16,
        },
    }


def config(*, layers: str = "1,1,1", film_every: int = 1) -> dict[str, Any]:
    """The gigaam config of the tiny model, as config.json keeps it under "cfg"."""
    return {
        "model_name": "rnnt",
        "encoder_autocast_dtype": "float32",
        "preprocessor": {
            "_target_": "gigaam.preprocess.FeatureExtractor",
            "center": False,
            "features": 64,
            "hop_length": 160,
            "mel_norm": None,
            "mel_scale": "htk",
            "n_fft": 320,
            "sample_rate": RATE,
            "win_length": 320,
        },
        "encoder": {
            "_target_": "gigaam.encoder.ZapformerEncoder",
            "causal_frontend": True,
            "chunk_size": [-1, 4, 8, 16],
            "conv_params": "5,3,5",
            "downsampling_factor": "1,2,1",
            "dropout": 0.0,
            "dual_mode": True,
            "encoder_dim": "32,48,32",
            "feedforward_multiple": "2,2,2",
            "frontend_channels": "4,8,16",
            "in_channels": 64,
            "num_encoder_layers": layers,
            "num_heads": "2,2,2",
            "query_head_dim": "16,16,16",
            "value_head_dim": "16,16,16",
            "window_size": [[-1, -1], [32, 0], [32, 0], [32, 0]],
        },
        "heads": {"e2e": head(len(E2E) + 1), "raw": head(len(RAW) + 1)},
        "decodings": {
            name: {
                "_target_": "gigaam.decoding.RNNTGreedyDecoding",
                "max_symbols_per_step": 3,
                "vocabulary": vocabulary,
            }
            for name, vocabulary in (("e2e", E2E), ("raw", RAW))
        },
        "language_conditioning": {
            "default_tag": None,
            "embedding_dim": 8,
            "film": {
                "enabled": True,
                "every_n": film_every,
                "layers": None,
                "placement": "every_n",
            },
            "init": "normal",
            "languages": LANGUAGES,
            "late_fusion": {
                "activation": "relu",
                "dropout": 0.0,
                "enabled": True,
                "fusion": "mlp",
                "hidden": 16,
            },
            "num_slots": 8,
            "unknown_policy": "raise",
        },
        "streaming": {"contexts": [{"future_context_ms": 160, "left_context": 32}]},
    }


def vad_config() -> dict[str, Any]:
    return {
        "model_name": "vad",
        "preprocessor": {
            "_target_": "gigaam.preprocess.FeatureExtractor",
            "sample_rate": RATE,
            "features": 64,
            "win_length": 320,
            "hop_length": 160,
            "n_fft": 320,
            "center": False,
        },
        "encoder": {
            "_target_": "gigaam.encoder.ConformerEncoder",
            "feat_in": 64,
            "subsampling_factor": 4,
            "n_layers": 1,
            "d_model": 16,
            "n_heads": 2,
            "ff_expansion_factor": 2,
            "conv_kernel_size": 15,
            "conv_norm_type": "layer_norm",
            "subsampling": "conv1d",
            "subs_kernel_size": 3,
            "self_attention_model": "rotary",
            "pos_emb_max_len": 10000,
        },
        "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": 16, "num_classes": 1},
        "vad": {"window_sec": 10.0},
    }


def randomize(module: torch.nn.Module, seed: int, std: float) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)


def asr(*, seed: int = 0, **options: Any) -> Any:
    model = gigaam.GigaAMDualASR(OmegaConf.create(config(**options)))
    # Zero FiLM layers would make the language change nothing: all weights random.
    randomize(model, seed, 0.3)
    return gigaam._finalize_model(model, False, torch.device("cpu"))


def vad(*, seed: int = 1, sharpness: float = 30.0) -> Any:
    model = gigaam.GigaAMVAD(vad_config())
    randomize(model, seed, 0.3)
    model.eval()
    # Random weights give probabilities close to one value. Spread them around 0.5:
    # the VAD then finds speech and pauses, and long regions get split.
    probs = model.speech_probs(torch.from_numpy(speech(60.0, seed=3))).numpy()
    middle = float(np.median(np.log(probs / (1 - probs))))
    layer = model.head.decoder_layers[0]
    with torch.no_grad():
        layer.weight *= sharpness
        layer.bias.copy_((layer.bias - middle) * sharpness)
    return model


def save(folder: Path) -> Path:
    """The tiny model in the Hugging Face layout of Iris-ASR-0.8B."""
    folder.mkdir(parents=True, exist_ok=True)
    model = asr()
    (folder / "config.json").write_text(
        json.dumps({"cfg": config(), "model_type": "gigaam"}),
        encoding="utf-8",
    )
    save_file(
        {f"model.{k}": v.clone() for k, v in model.state_dict().items()},
        str(folder / "model.safetensors"),
    )
    detector = vad()
    (folder / "vad_config.json").write_text(json.dumps(vad_config()), encoding="utf-8")
    save_file(
        {k: v.clone() for k, v in detector.state_dict().items()},
        str(folder / "vad.safetensors"),
    )
    return folder


@dataclass(frozen=True, slots=True)
class Heard:
    """A batch as the encoder gets it."""

    waves: torch.Tensor
    lengths: list[int]
    languages: list[str]


def listen(model: Any, monkeypatch: pytest.MonkeyPatch) -> list[Heard]:
    """The batches the model hears from now on."""
    heard: list[Heard] = []
    forward = model.forward

    def listened(
        waves: torch.Tensor, lengths: torch.Tensor, language: Any, **options: Any
    ) -> Any:
        # gigaam gives one tag for the whole batch.
        tags = [language] * len(waves) if isinstance(language, str) else list(language)
        heard.append(Heard(waves.clone(), lengths.tolist(), tags))
        return forward(waves, lengths, language, **options)

    monkeypatch.setattr(model, "forward", listened)
    return heard


def speech(seconds: float, seed: int = 0) -> np.ndarray:
    """Tones that rise and fall, with pauses: something for the VAD to cut."""
    rng = np.random.default_rng(seed)
    size = int(seconds * RATE)
    t = np.arange(size) / RATE
    tone = np.sin(2 * np.pi * (180 + 320 * rng.random()) * t)
    envelope = np.clip(np.sin(2 * np.pi * 0.23 * t + rng.random()) * 3, 0, 1)
    noise = 0.02 * rng.standard_normal(size)
    samples: np.ndarray = (0.4 * tone * envelope + noise).astype(np.float32)
    return samples
