"""asr-compare: how far a fast run is from the reference, record by record.

  asr-compare gigaam.jsonl fast.jsonl --exact --truth golden.jsonl  # the gate, ADR 0002
  asr-compare gigaam.jsonl fast.jsonl --truth golden.jsonl --by language,domain
  asr-compare gigaam.jsonl fp32.jsonl --truth golden.jsonl   # the noise of fp16

Always: the share of records whose text equals the reference's, per head.
With --truth (a manifest whose lines carry "text"): WER of both runs against it and
their difference, per group. The exit code is 1 when a group's WER grew by more than
--max-delta percentage points, or when a record failed in one run only. With
--exact it is 1 as well when a single text differs, by one comma or one capital
letter: WER does not see those, and one record better and another worse cancel out.

WER counts words after one normalisation for both runs: lower case, Cyrillic yo as
ye, no punctuation. So e2e and raw texts are measured the same way.
"""

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MISMATCHES_SHOWN = 20
# Cyrillic yo and ye: the same word is written with either.
YO, YE = "\u0451", "\u0435"


@dataclass(slots=True)
class Errors:
    """Word errors and reference words: WER is their ratio."""

    errors: int = 0
    words: int = 0

    def add(self, hypothesis: str, truth: str) -> None:
        said, heard = words(truth), words(hypothesis)
        self.errors += distance(said, heard)
        self.words += len(said)

    @property
    def wer(self) -> float:
        return 100 * self.errors / self.words if self.words else 0.0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    reference, candidate = _lines(args.reference), _lines(args.candidate)
    failing = 0
    shared = [path for path in reference if path in candidate]
    missing = sorted(reference.keys() ^ candidate.keys())
    if missing:
        _say(f"{len(missing)} records are in one run only, such as {missing[0]}")
        failing = 1
    broken = [
        p for p in shared if ("error" in reference[p]) != ("error" in candidate[p])
    ]
    if broken:
        _say(f"{len(broken)} records failed in one run only, such as {broken[0]}")
        failing = 1
    both = [
        p for p in shared if "error" not in reference[p] and "error" not in candidate[p]
    ]
    heads = _heads(reference, candidate, both)
    if args.exact and not heads:
        _say("no head in both runs: nothing was compared")
        failing = 1
    for head in heads:
        differ = [
            p for p in both if _text(reference[p], head) != _text(candidate[p], head)
        ]
        share = 100 * (len(both) - len(differ)) / len(both) if both else 100.0
        _say(
            f"{head}: {len(both) - len(differ)}/{len(both)} texts equal ({share:.2f}%)"
        )
        for path in differ[:MISMATCHES_SHOWN]:
            _say(f"  differs: {path}")
        if args.exact and differ:
            failing = 1
    if args.truth is None:
        return failing
    truth = _truth(args.truth)
    by = [name for name in args.by.split(",") if name]
    sys.stdout.write("head\tgroup\trecords\twer_reference\twer_candidate\tdelta_pp\n")
    for head in heads:
        groups: defaultdict[str, tuple[Errors, Errors]] = defaultdict(
            lambda: (Errors(), Errors())
        )
        counts: defaultdict[str, int] = defaultdict(int)
        for path in both:
            if path not in truth or not isinstance(truth[path].get("text"), str):
                continue
            item = truth[path]
            for group in _groups(item, by):
                ref, cand = groups[group]
                ref.add(_text(reference[path], head), item["text"])
                cand.add(_text(candidate[path], head), item["text"])
                counts[group] += 1
        for group, (ref, cand) in sorted(groups.items()):
            delta = cand.wer - ref.wer
            sys.stdout.write(
                f"{head}\t{group}\t{counts[group]}\t{ref.wer:.3f}\t{cand.wer:.3f}\t"
                f"{delta:+.3f}\n"
            )
            if delta > args.max_delta:
                failing = 1
    return failing


def words(text: str) -> list[str]:
    """Lower case, Cyrillic yo as ye, punctuation as spaces; split on spaces."""
    folded = text.casefold().replace(YO, YE)
    return "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in folded
    ).split()


def distance(truth: Sequence[str], heard: Sequence[str]) -> int:
    """Substitutions, deletions and insertions that turn truth into heard."""
    previous = list(range(len(heard) + 1))
    for i, said in enumerate(truth, 1):
        current = [i]
        for j, word in enumerate(heard, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (said != word),
                )
            )
        previous = current
    return previous[-1]


def _lines(path: Path) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for text in path.read_text(encoding="utf-8").splitlines():
        if text.strip():
            item = json.loads(text)
            items[str(item["path"])] = item
    return items


def _truth(path: Path) -> dict[str, dict[str, Any]]:
    return _lines(path)


def _heads(
    reference: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    paths: Iterable[str],
) -> list[str]:
    """Heads both runs have. The reference runs both heads, the service e2e only."""
    for path in paths:
        ours, theirs = set(reference[path]["heads"]), set(candidate[path]["heads"])
        for head in sorted(ours ^ theirs):
            _say(f"{head}: in one run only, not compared")
        return sorted(ours & theirs)
    return []


def _text(item: dict[str, Any], head: str) -> str:
    return str(item["heads"].get(head, ""))


def _groups(item: dict[str, Any], by: list[str]) -> list[str]:
    """ "all", and the record's own group if --by names fields."""
    if not by:
        return ["all"]
    return ["all", "/".join(str(item.get(name, "-")) for name in by)]


def _say(text: str) -> None:
    sys.stderr.write(text + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="asr-compare")
    parser.add_argument("reference", type=Path, help="JSONL of asr-transcribe")
    parser.add_argument("candidate", type=Path, help="JSONL of asr-transcribe")
    parser.add_argument("--truth", type=Path, help="the manifest with true texts")
    parser.add_argument("--by", default="language", help="fields to group by")
    parser.add_argument(
        "--exact",
        action="store_true",
        help="fail when any text differs from the reference's, character by character",
    )
    parser.add_argument(
        "--max-delta",
        type=float,
        default=0.0,
        help="allowed WER growth, percentage points",
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
