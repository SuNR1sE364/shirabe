"""Freeze 10 ms and grid-aligned Rhythm V3 probabilities and original hard onsets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shirabe.beat_grid import BeatGrid
from shirabe.rhythm_plan import (
    _DEFAULT_RHYTHM_V3_CKPT,
    FrozenRhythmV3,
    SongRhythmPlan,
    run_rhythm_v3_raw,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=_DEFAULT_RHYTHM_V3_CKPT)
    parser.add_argument("--out", type=Path, default=Path("data/processed/rhythm"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Process only the first N manifest entries")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index = json.loads(Path("data/features/feature_index.json").read_text(encoding="utf8"))
    model = None
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    rows = Path("data/processed/manifest.jsonl").read_text(encoding="utf8").splitlines()[:args.limit]
    for i, line in enumerate(rows):
        row = json.loads(line)
        key = f"{row['song_id']}_{row['diff_class']}"
        meta = index[key]
        if not meta["num_bars"] and meta["skipped_reason"] == "empty_chart_zero_bars":
            print("empty", key)
            continue
        path = args.out / f"{key}.npz"
        if args.resume and path.exists():
            with np.load(path) as data:
                if (
                    data["checkpoint"] != digest
                    or data["grid_sig"] != meta["grid_sig"]
                    or data["constant"] != row["chart_constant"]
                ):
                    raise ValueError(f"Stale cache {path}")
            continue
        grid = BeatGrid.from_segments_dicts(meta["grid_segments"])
        offset, shift = meta["audio_offset"], meta["tick_shift"]
        dur = meta["audio_duration_sec"] * 1000
        if model is None:
            model = FrozenRhythmV3(args.checkpoint)
        raw = run_rhythm_v3_raw(Path(row["audio_path"]), row["chart_constant"], checkpoint=args.checkpoint, frozen=model)
        plan = SongRhythmPlan.from_raw(
            raw,
            grid,
            offset,
            meta["num_bars"],
            tick_shift=shift,
            duration_ms=dur,
            min_chart_ms=-offset,
            max_chart_ms=round(dur) - offset,
        )
        phase = plan.prediction.phase_shift_ms
        times = grid.beats_to_ms_array((np.arange(len(plan.hard)) - shift) / 24)
        frames = np.rint((times + offset + phase) / 10).astype(int)
        valid = (frames >= 0) & (frames < len(raw["scores"]))
        aligned = np.zeros((len(frames), 8), np.float32)
        aligned[valid] = raw["scores"][frames[valid]]
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                **raw,
                aligned=aligned,
                available=valid,
                hard=plan.hard,
                phase=phase,
                grid_sig=meta["grid_sig"],
                checkpoint=digest,
                tick_shift=shift,
                audio_offset=offset,
            )
        path.with_suffix(".tmp").replace(path)
        if i % 50 == 0 or i == len(rows) - 1:
            print(i + 1, key, flush=True)


if __name__ == "__main__":
    main()
