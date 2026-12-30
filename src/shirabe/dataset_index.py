"""Read user-supplied charts and split by song before tokenization."""

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import re


@dataclass(frozen=True)
class ChartEntry:
    song_id: str
    diff_class: int
    diff_name: str
    chart_constant: float
    chart_path: str
    audio_path: str
    bpm_base: float
    bpm_str: str
    split: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_dataset_index(
    manifest: Path,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.05,
) -> list[ChartEntry]:
    """Each song ID belongs to one split, including all its difficulties."""
    required = {"song_id", "diff_class", "chart_constant", "chart_path", "audio_path"}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
        rows = list(reader)

    songs = sorted({row["song_id"] for row in rows})
    random.Random(seed).shuffle(songs)
    n_test = max(1, round(len(songs) * test_ratio))
    n_val = max(1, round(len(songs) * val_ratio))
    if n_test + n_val >= len(songs):
        raise ValueError(f"{manifest}: need enough distinct songs for train, val and test")
    splits = {song: "test" for song in songs[:n_test]}
    splits.update({song: "val" for song in songs[n_test:n_test + n_val]})

    entries = []
    seen = set()
    for line, row in enumerate(rows, start=2):
        song = row["song_id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", song):
            raise ValueError(f"{manifest}:{line}: invalid song_id {song!r}")
        diff = int(row["diff_class"])
        if diff < 0 or (song, diff) in seen:
            raise ValueError(f"{manifest}:{line}: invalid or duplicate chart {song}_{diff}")
        seen.add((song, diff))
        constant = float(row["chart_constant"])
        if not 1.0 <= constant <= 12.0:
            raise ValueError(f"{manifest}:{line}: chart_constant must be in [1, 12]")
        bpm = float(row.get("bpm_base") or 0)
        if not math.isfinite(bpm) or bpm < 0:
            raise ValueError(f"{manifest}:{line}: invalid bpm_base")
        chart = manifest.parent / row["chart_path"]
        audio = manifest.parent / row["audio_path"]
        for path in (chart, audio):
            if not path.is_file():
                raise FileNotFoundError(f"{manifest}:{line}: {path}")
        entries.append(ChartEntry(
            song_id=song,
            diff_class=diff,
            diff_name=row.get("diff_name") or str(diff),
            chart_constant=constant,
            chart_path=str(chart),
            audio_path=str(audio),
            bpm_base=bpm,
            bpm_str=row.get("bpm_str") or "",
            split=splits.get(song, "train"),
        ))
    return entries
