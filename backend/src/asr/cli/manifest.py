"""The records a command works on: the lines of a manifest, or the files of a folder."""

import json
from dataclasses import dataclass
from pathlib import Path

AUDIO = frozenset({".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".mp4", ".webm"})


@dataclass(frozen=True, slots=True)
class Entry:
    """One record of the manifest: its name as written there, its file, its language."""

    name: str
    path: Path
    language: str


def entries_of(source: Path, language: str) -> list[Entry]:
    """The records of a JSONL manifest, or every audio file of a folder. language: for
    records that name none."""
    if source.is_dir():
        return [
            Entry(path.relative_to(source).as_posix(), path, language)
            for path in sorted(source.rglob("*"))
            if path.is_file() and path.suffix.lower() in AUDIO
        ]
    entries = []
    for number, text in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        item = json.loads(text)
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise SystemExit(f"{source}:{number}: a line needs a 'path'")
        path = Path(item["path"])
        entries.append(
            Entry(
                item["path"],
                path if path.is_absolute() else source.parent / path,
                str(item.get("language") or language),
            )
        )
    return entries
