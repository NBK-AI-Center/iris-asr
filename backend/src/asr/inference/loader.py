"""Load the model and its VAD the way the reference loads them, without the network.

The model is a folder of the Hugging Face layout, as Iris-ASR-0.8B keeps it:
config.json with the gigaam config under "cfg", model.safetensors (or shards with an
index), the tokenizers, vad.safetensors and vad_config.json.

The weights go into the classes of the pinned gigaam package. The folder's own
modeling_gigaam.py is never run (trust_remote_code stays off), and only safetensors
are read: unlike a pickled .ckpt, they cannot run code when loaded. config.json can:
gigaam builds what its "_target_" names with hydra, so only classes defined in gigaam
may be named there.

The dtypes match from_pretrained(fp16_encoder=True) of the model card: on CUDA the
encoder in fp16 under autocast, the preprocessor, the heads and the language layers
in fp32; on a CPU everything in fp32.

The service runs the e2e head only, so the raw one is not even read (ADR 0008).

The weights are never in memory twice: the modules are built without them, and each one
goes from the file straight to its place (ADR 0024).
"""

import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any

import gigaam
import torch
from gigaam.decoder import RNNTHead
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.modules.module import register_module_parameter_registration_hook

CONFIG = "config.json"
WEIGHTS = "model.safetensors"
INDEX = "model.safetensors.index.json"
VAD_WEIGHTS = "vad.safetensors"
VAD_CONFIG = "vad_config.json"
# The Hugging Face wrapper keeps the gigaam model under this attribute.
PREFIX = "model."
# The head whose text the service gives: with punctuation and capital letters. raw is
# read by nobody, and e2e does not depend on it (ADR 0008).
SERVICE_HEAD = "e2e"
CHUNK = 1 << 24


class ModelUnusable(Exception):
    """The files at the model path are not a model this service can load."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """What a result was made with: enough to make it again."""

    weights_sha256: str
    gigaam_commit: str
    heads: tuple[str, ...]
    # Language tags the model knows; empty if it has no language conditioning.
    languages: tuple[str, ...]


def load_asr(
    folder: Path, *, device: str, fp16_encoder: bool, all_heads: bool = False
) -> tuple[Any, ModelInfo]:
    """The ASR model and its identity. all_heads: as gigaam itself runs it."""
    target = torch.device(device)
    cfg = _config(folder)
    # Tokenizers lie in the same folder; nothing is downloaded.
    for decoding in cfg.get("decodings", {}).values():
        if decoding.get("model_path"):
            local = folder / Path(decoding.model_path).name
            if not local.is_file():
                raise ModelUnusable(f"no tokenizer {local.name} in the model folder")
            decoding.model_path = str(local)
    # As gigaam.load_model(use_flash=False): Zapformer attends through SDPA.
    gigaam._apply_flash_policy(cfg, False, target)
    with _without_weights():
        model = gigaam.GigaAMDualASR(cfg)
    if not isinstance(model.heads[SERVICE_HEAD], RNNTHead):
        raise ModelUnusable(f"the {SERVICE_HEAD} head is not RNN-T")
    if not all_heads:
        head, decoding = model.heads[SERVICE_HEAD], model.decodings[SERVICE_HEAD]
        model.heads = torch.nn.ModuleDict({SERVICE_HEAD: head})
        model.decodings = {SERVICE_HEAD: decoding}
    files = _weight_files(folder)
    half = fp16_encoder and target.type == "cuda"
    with ThreadPoolExecutor(1, thread_name_prefix="asr-digest") as beside:
        digest = beside.submit(sha256_of, files)
        weights = _weights(files, model, target, half_encoder=half)
        model.load_state_dict(weights, strict=True, assign=True)
        info = ModelInfo(
            weights_sha256=digest.result(),
            gigaam_commit=gigaam_commit(),
            heads=tuple(model.heads),
            languages=_languages(cfg),
        )
    return gigaam._finalize_model(model, fp16_encoder, target), info


def load_vad(folder: Path, *, device: str) -> Any:
    """The VAD that cuts long records, in fp32 as gigaam keeps it."""
    weights, config = folder / VAD_WEIGHTS, folder / VAD_CONFIG
    if not weights.is_file() or not config.is_file():
        raise ModelUnusable(f"no {VAD_WEIGHTS} and {VAD_CONFIG} in the model folder")
    vad = gigaam.GigaAMVAD(json.loads(config.read_text(encoding="utf-8")))
    vad.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    return vad.eval().to(device=torch.device(device), dtype=torch.float32)


@contextmanager
def _without_weights() -> Iterator[None]:
    """The modules built inside have parameters with a shape and no numbers: gigaam
    would draw random ones for them."""

    def empty(_: object, __: str, drawn: torch.nn.Parameter) -> torch.nn.Parameter:
        return torch.nn.Parameter(drawn.to("meta"), requires_grad=drawn.requires_grad)

    # Its annotation forgets that a hook may return the new parameter.
    hook = register_module_parameter_registration_hook(empty)  # type: ignore[arg-type]
    try:
        yield
    finally:
        hook.remove()


def _weights(
    files: list[Path], model: Any, target: torch.device, *, half_encoder: bool
) -> dict[str, torch.Tensor]:
    """The weights of the model, each on its device and in its dtype. On a CPU those
    that need no other dtype stay in the file, and the system reads them as it needs."""
    expected = model.state_dict()
    unused = tuple(
        f"heads.{name}." for name in model.cfg.heads if name not in model.heads
    )
    backend = "mmap" if target.type == "cpu" else "pread"
    weights: dict[str, torch.Tensor] = {}
    for file in files:
        with safe_open(str(file), framework="pt", backend=backend) as stored:
            for key in stored.keys():  # noqa: SIM118 - not a dict
                name = key.removeprefix(PREFIX)
                if name.startswith(unused):
                    continue
                value = stored.get_tensor(key)
                # A stranger stays as it is: load_state_dict names it.
                dtype = expected.get(name, value).dtype
                if (
                    half_encoder
                    and name.startswith("encoder.")
                    and dtype.is_floating_point
                ):
                    dtype = torch.float16
                weights[name] = value.to(target, dtype)
    return weights


def _config(folder: Path) -> DictConfig:
    path = folder / CONFIG
    if not path.is_file():
        raise ModelUnusable(f"no {CONFIG} in the model folder")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("cfg"), dict):
        raise ModelUnusable(f"{CONFIG} has no gigaam config under 'cfg'")
    _only_gigaam_classes(config["cfg"])
    cfg = OmegaConf.create(config["cfg"])
    if not isinstance(cfg, DictConfig):
        raise ModelUnusable(f"{CONFIG} has no gigaam config under 'cfg'")
    if SERVICE_HEAD not in (cfg.get("heads") or {}):
        raise ModelUnusable(f"the model has no {SERVICE_HEAD} head")
    return cfg


def _only_gigaam_classes(node: object) -> None:
    """Every "_target_" in the config names a class defined in gigaam.

    The name is resolved as hydra resolves it. A prefix alone is not enough: gigaam's
    attributes reach other modules too, as gigaam.os.system does.
    """
    if isinstance(node, list):
        for item in node:
            _only_gigaam_classes(item)
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if key != "_target_":
            _only_gigaam_classes(value)
            continue
        refused = ModelUnusable(f"{CONFIG} builds {value!r}, not a class of gigaam")
        if not isinstance(value, str) or not value.startswith("gigaam."):
            raise refused
        try:
            built = get_class(value)
        except (ImportError, ValueError) as error:
            raise refused from error
        if built.__module__.split(".")[0] != "gigaam":
            raise refused


def _languages(cfg: DictConfig) -> tuple[str, ...]:
    conditioning = cfg.get("language_conditioning") or {}
    return tuple(str(code) for code in conditioning.get("languages", []))


def _weight_files(folder: Path) -> list[Path]:
    if (folder / WEIGHTS).is_file():
        return [folder / WEIGHTS]
    if (folder / INDEX).is_file():
        index = json.loads((folder / INDEX).read_text(encoding="utf-8"))
        names = sorted(set(index["weight_map"].values()))
        files = [folder / Path(name).name for name in names]
        if missing := [file.name for file in files if not file.is_file()]:
            raise ModelUnusable(f"shards missing in the model folder: {missing}")
        return files
    raise ModelUnusable(f"no {WEIGHTS} in the model folder")


def sha256_of(files: list[Path]) -> str:
    """One digest over the weight files in order: the model's identity."""
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as stream:
            while block := stream.read(CHUNK):
                digest.update(block)
    return digest.hexdigest()


def gigaam_commit() -> str:
    """The commit of the installed gigaam, as uv recorded it (PEP 610)."""
    try:
        recorded = distribution("gigaam").read_text("direct_url.json")
    except PackageNotFoundError:
        return "unknown"
    if not recorded:
        return "unknown"
    commit = json.loads(recorded).get("vcs_info", {}).get("commit_id")
    return str(commit) if commit else "unknown"
