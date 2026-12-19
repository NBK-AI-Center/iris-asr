"""asr-compare: equal texts, WER against the truth, and the exit code."""

import json
from pathlib import Path
from typing import Any

import pytest

from asr.cli.compare import Errors, distance, main, words


def write(path: Path, items: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    )
    return path


def run_line(path: str, e2e: str, raw: str) -> dict[str, Any]:
    return {"path": path, "heads": {"e2e": e2e, "raw": raw}}


def test_words_ignore_case_punctuation_and_yo():
    assert words("Ёлка, ЁЖ! Сәлем — Hello?") == ["елка", "еж", "сәлем", "hello"]


@pytest.mark.parametrize(
    ("truth", "heard", "expected"),
    [
        ("a b c", "a b c", 0),
        ("a b c", "a x c", 1),
        ("a b c", "a c", 1),
        ("a b", "a b c d", 2),
        ("", "a", 1),
        ("a", "", 1),
    ],
)
def test_distance_counts_word_edits(truth, heard, expected):
    assert distance(truth.split(), heard.split()) == expected


def test_wer_is_errors_over_true_words():
    errors = Errors()
    errors.add("a x c", "a b c")
    errors.add("d", "d e")

    assert errors.wer == pytest.approx(100 * 2 / 5)
    assert Errors().wer == 0.0


def test_equal_runs_pass(tmp_path, capsys):
    items = [run_line("a.wav", "Да.", "да"), run_line("b.wav", "Нет.", "нет")]
    first, second = (
        write(tmp_path / "1.jsonl", items),
        write(tmp_path / "2.jsonl", items),
    )

    assert main([str(first), str(second)]) == 0
    assert "e2e: 2/2 texts equal (100.00%)" in capsys.readouterr().err


def test_wer_per_group_and_a_growth_above_the_limit_fails(tmp_path, capsys):
    reference = write(
        tmp_path / "ref.jsonl",
        [
            run_line("a.wav", "сәлем әлем", "сәлем әлем"),
            run_line("b.wav", "привет", "привет"),
        ],
    )
    candidate = write(
        tmp_path / "cand.jsonl",
        [
            run_line("a.wav", "сәлем алем", "сәлем әлем"),
            run_line("b.wav", "привет", "привет"),
        ],
    )
    truth = write(
        tmp_path / "truth.jsonl",
        [
            {"path": "a.wav", "text": "Сәлем, әлем!", "language": "kk"},
            {"path": "b.wav", "text": "Привет", "language": "ru"},
        ],
    )

    assert main([str(reference), str(candidate), "--truth", str(truth)]) == 1
    out = capsys.readouterr()
    assert "e2e\tkk\t1\t0.000\t50.000\t+50.000" in out.out
    assert "raw\tall\t2\t0.000\t0.000\t+0.000" in out.out
    assert "differs: a.wav" in out.err
    assert (
        main(
            [str(reference), str(candidate), "--truth", str(truth), "--max-delta", "50"]
        )
        == 0
    )
    assert (
        main([str(reference), str(reference), "--truth", str(truth), "--by", ""]) == 0
    )


def test_a_record_missing_or_failed_in_one_run_fails(tmp_path, capsys):
    reference = write(
        tmp_path / "ref.jsonl",
        [run_line("a.wav", "a", "a"), run_line("b.wav", "b", "b")],
    )
    candidate = write(
        tmp_path / "cand.jsonl",
        [run_line("a.wav", "a", "a") | {"error": "AudioUnreadable"}],
    )

    assert main([str(reference), str(candidate)]) == 1
    err = capsys.readouterr().err
    assert "1 records are in one run only" in err
    assert "1 records failed in one run only" in err


def test_a_head_of_one_run_only_is_not_compared(tmp_path, capsys):
    reference = write(tmp_path / "ref.jsonl", [run_line("a.wav", "Сәлем!", "сәлем")])
    candidate = write(
        tmp_path / "fast.jsonl", [{"path": "a.wav", "heads": {"e2e": "Сәлем!"}}]
    )
    truth = write(tmp_path / "truth.jsonl", [{"path": "a.wav", "text": "Сәлем"}])

    assert main([str(reference), str(candidate), "--truth", str(truth)]) == 0
    out = capsys.readouterr()
    assert "raw: in one run only, not compared" in out.err
    assert "e2e: 1/1 texts equal (100.00%)" in out.err
    assert "raw\t" not in out.out


def test_exact_fails_on_one_comma_that_wer_does_not_see(tmp_path, capsys):
    reference = write(tmp_path / "ref.jsonl", [run_line("a.wav", "Да, нет.", "да нет")])
    candidate = write(tmp_path / "new.jsonl", [run_line("a.wav", "Да нет.", "да нет")])
    truth = write(tmp_path / "truth.jsonl", [{"path": "a.wav", "text": "да нет"}])
    paths = [str(reference), str(candidate), "--truth", str(truth)]

    assert main(paths) == 0
    assert main([*paths, "--exact"]) == 1
    assert "differs: a.wav" in capsys.readouterr().err


def test_exact_passes_equal_texts_of_the_shared_head(tmp_path):
    reference = write(tmp_path / "ref.jsonl", [run_line("a.wav", "Да.", "да")])
    service = {"path": "a.wav", "heads": {"e2e": "Да."}}
    candidate = write(tmp_path / "new.jsonl", [service])

    assert main([str(reference), str(candidate), "--exact"]) == 0


def test_exact_fails_when_no_head_was_compared(tmp_path, capsys):
    reference = write(
        tmp_path / "ref.jsonl", [{"path": "a.wav", "heads": {"raw": "да"}}]
    )
    candidate = write(
        tmp_path / "new.jsonl", [{"path": "a.wav", "heads": {"e2e": "Да."}}]
    )

    assert main([str(reference), str(candidate), "--exact"]) == 1
    assert "nothing was compared" in capsys.readouterr().err
