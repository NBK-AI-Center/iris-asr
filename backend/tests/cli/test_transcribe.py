"""asr-transcribe: the fast path writes what gigaam's own path writes."""

import json
from pathlib import Path
from typing import Any

import gigaam
import numpy as np
import pytest
import soundfile
import torch

from asr.cli import compare, transcribe
from asr.cli.manifest import entries_of
from asr.inference.intake import running
from asr.inference.loader import load_asr, load_vad
from asr.settings import ON_CPU, Segmentation, Settings
from tests import tiny
from tests.apps import FakeEngine, opened, quiet_settings
from tests.audio import encode

ON_A_CPU = ["--device", "cpu", "--batch-seconds", "60"]


@pytest.fixture(scope="module")
def records(tmp_path_factory) -> Path:
    folder: Path = tmp_path_factory.mktemp("records")
    soundfile.write(
        folder / "short.wav", tiny.speech(2.0, seed=1), 16_000, subtype="PCM_16"
    )
    soundfile.write(
        folder / "long.wav", tiny.speech(75.0, seed=2), 16_000, subtype="PCM_16"
    )
    source = folder / "source.wav"
    soundfile.write(source, tiny.speech(12.0, seed=3), 44_100, subtype="PCM_16")
    encode(source, folder / "nested.flac", "-c:a", "flac")
    encode(source, folder / "talk.mp3", "-c:a", "libmp3lame")
    source.unlink()
    return folder


def run(source: Path, model: Path, out: Path, *options: str) -> list[dict[str, Any]]:
    """The lines the tool writes."""
    command = [str(source), "--model", str(model), "--out", str(out)]
    assert transcribe.main([*command, *ON_A_CPU, *options]) == 0
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_the_fast_path_writes_what_the_reference_writes(
    records, model_dir, tmp_path, capsys
):
    fast, reference = tmp_path / "fast.jsonl", tmp_path / "ref.jsonl"

    ours = run(records, model_dir, fast, "--language", "kk")
    theirs = run(records, model_dir, reference, "--language", "kk", "--reference")

    assert [line["path"] for line in ours] == [
        "long.wav",
        "nested.flac",
        "short.wav",
        "talk.mp3",
    ]
    for one, other in zip(ours, theirs, strict=True):
        assert one["model"].pop("engine") == "cpu-fp32"
        assert other["model"].pop("engine") == "reference-fp16"
        # gigaam's path runs both heads; the fast path runs e2e, to the same letter.
        assert set(other["heads"]) == {"e2e", "raw"}
        other["heads"].pop("raw")
        for segment in other["segments"]:
            segment["heads"].pop("raw")
        assert one == other
    assert len(ours[0]["segments"]) > 1
    assert compare.main([str(reference), str(fast)]) == 0
    err = capsys.readouterr().err
    assert "cpu-fp32: 4 records (0 failed), " in err
    assert "e2e: 4/4 texts equal (100.00%)" in err
    assert "raw: in one run only, not compared" in err


def test_the_reference_runs_nothing_but_gigaam_on_the_clock(
    records, model_dir, monkeypatch
):
    """Decoding a file once more there would make gigaam look slower than it is."""
    entries = entries_of(records, "kk")
    lengths = transcribe._lengths(entries, workers=2)
    model, _ = load_asr(model_dir, device="cpu", fp16_encoder=True, all_heads=True)
    vad = load_vad(model_dir, device="cpu")

    def decoded_again(*_: object) -> None:
        raise AssertionError("gigaam decodes the file itself")

    monkeypatch.setattr(gigaam.preprocess, "load_audio", decoded_again)
    outcomes = [
        outcome
        for _, outcome in transcribe.reference(
            entries, lengths=lengths, model=model, vad=vad, rules=Segmentation()
        )
    ]

    assert [round(length / 16_000) for length in lengths] == [75, 4, 2, 4]
    assert not any(isinstance(outcome, str) for outcome in outcomes)


@pytest.mark.parametrize(("options", "size"), [([], 16), (["--batch-items", "1"], 1)])
def test_the_reference_batches_a_long_record_as_gigaam_does_unless_told(
    records, model_dir, tmp_path, monkeypatch, options, size
):
    sizes: list[int] = []
    longform = gigaam.GigaAMDualASR.transcribe_longform

    def seen(self: Any, *args: Any, **kwargs: Any) -> Any:
        sizes.append(kwargs["fr_batch_size"])
        return longform(self, *args, **kwargs)

    monkeypatch.setattr(gigaam.GigaAMDualASR, "transcribe_longform", seen)

    run(records, model_dir, tmp_path / "ref.jsonl", "--reference", *options)

    assert sizes == [size]


async def test_a_record_the_model_fails_on_does_not_stop_the_run(records, monkeypatch):
    """And outcomes come in the order of the records, however many are on their way."""
    monkeypatch.setattr(transcribe, "AHEAD", 2)
    entries = entries_of(records, "kk")[1:]
    engine = FakeEngine(bad=[2.0])

    async with running(opened(engine), quiet_settings()) as intake:
        outcomes = [
            (entry.name, outcome if isinstance(outcome, str) else outcome["e2e"].text)
            async for entry, outcome in transcribe.fast(entries, intake)
        ]

    assert [name for name, _ in outcomes] == ["nested.flac", "short.wav", "talk.mp3"]
    assert outcomes[1][1] == "PieceFailed"
    assert outcomes[0][1].startswith("kk:")


@pytest.mark.parametrize(
    ("device", "default"), [([], Settings()), (["--device", "cpu"], ON_CPU)]
)
def test_options_change_only_what_they_name(device, default):
    def settings(*options: str) -> Settings:
        arguments = ["records", "--model", "model", *device, *options]
        return transcribe._settings(transcribe._parser().parse_args(arguments))

    plain = settings()
    changed = settings(
        "--rounding-noise", "0", "--batch-seconds", "240", "--workers", "8", "--fp32"
    )

    assert plain.segmentation == default.segmentation
    # Any time is given to a tool: the rest is what the service does.
    patient = default.batching.model_copy(update={"batch_timeout": 3_600})
    assert plain.batching == patient
    assert changed.batching.rounding_noise == 0
    assert changed.batching.max_batch_seconds == 240
    assert changed.audio.decode_workers == 8
    assert not changed.model.fp16_encoder


def test_a_manifest_names_files_languages_and_shards(records, model_dir, tmp_path):
    manifest = tmp_path / "golden.jsonl"
    items = [
        {"path": str(records / "short.wav"), "language": "ru", "text": "a"},
        {"path": "missing.wav", "text": "b"},
        {"path": str(records / "talk.mp3"), "language": "en", "domain": "calls"},
    ]
    manifest.write_text("\n".join(json.dumps(item) for item in items) + "\n\n")
    out = tmp_path / "out.jsonl"

    whole = run(manifest, model_dir, out, "--shard", "0/1")
    half = run(manifest, model_dir, out, "--shard", "1/2")

    assert [line["language"] for line in whole] == ["ru", "auto", "en"]
    assert whole[1] == {
        "path": "missing.wav",
        "language": "auto",
        "error": "FileNotFoundError",
    }
    assert half == whole[1:2]


def test_a_manifest_line_without_a_path_stops_the_run(model_dir, tmp_path):
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text('{"file": "a.wav"}\n')

    with pytest.raises(SystemExit, match="needs a 'path'"):
        run(manifest, model_dir, tmp_path / "out.jsonl")


def test_a_wrong_shard_is_refused():
    with pytest.raises(SystemExit):
        transcribe.main([".", "--model", ".", "--shard", "2/2"])


def test_without_cuda_the_default_device_is_refused(
    model_dir, records, capsys, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert transcribe.main([str(records), "--model", str(model_dir)]) == 2
    assert "--device cpu" in capsys.readouterr().err


def test_to_stdout_by_default(records, model_dir, capsys):
    command = [str(records), "--model", str(model_dir), *ON_A_CPU]

    assert transcribe.main(command) == 0

    out = capsys.readouterr().out.splitlines()
    assert len(out) == 4
    assert json.loads(out[2])["path"] == "short.wav"


def test_a_record_the_reference_cannot_read_is_written_as_failed(model_dir, tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "broken.wav").write_bytes(b"RIFF" + b"\x00" * 50)
    soundfile.write(
        folder / "blip.wav", np.zeros(100, np.float32), 16_000, subtype="PCM_16"
    )

    written = run(folder, model_dir, tmp_path / "out.jsonl", "--reference")

    assert all("error" in line for line in written)
