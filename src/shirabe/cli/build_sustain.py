"""Generate sustain labels and plans on the feature grid."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from shirabe.aff_parser import parse_aff_file
from shirabe.arc_labels import extract_labels
from shirabe.beat_grid import BeatGrid
from shirabe.cleaner import clean_basic_actions
from shirabe.tokenizer import ArcaeaTokenizer, clean_chart_to_aff

ROOT = Path("data/processed/sustain")


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    index = json.loads(Path("data/features/feature_index.json").read_text(encoding="utf8"))
    tok = ArcaeaTokenizer()
    ROOT.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    arrays, masks = {}, {}
    slides = []
    for line in Path("data/processed/manifest.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = f"{row['song_id']}_{row['diff_class']}"
        meta = index[key]
        if not meta["num_bars"]:
            continue
        grid = BeatGrid.from_segments_dicts(meta["grid_segments"])
        aff = parse_aff_file(Path(row["chart_path"]))
        n = meta["num_bars"] * 96
        labels, plan = extract_labels(
            aff, grid, meta["tick_shift"], n, key, meta["grid_sig"], row["chart_constant"]
        )
        save(ROOT / f"{key}.labels.json", labels)
        plan.save(ROOT / f"{key}.plan.json")
        masks[key] = plan.invalid
        basic = clean_basic_actions(aff, labels)
        ids, shift = tok.encode(basic, grid, row["chart_constant"])
        if shift != meta["tick_shift"] or ids.count(tok.token_to_id["BAR"]) * 96 != n:
            raise ValueError(f"{key}: basic-action tokens desynchronized")
        arrays[key] = np.asarray(ids, np.uint16)
        if row["chart_constant"] < 9.5 or row["pct_over_5ms"] > 5:
            continue
        decoded = tok.decode(ids, grid, shift)
        exported = clean_chart_to_aff(decoded, grid)
        actual = {(h.start, h.end, h.lane) for h in exported.holds}
        holds = [
            h for h in labels["holds"] if not h["noinput"] and 1 <= h["lane"] <= 4 and h["end"] > h["start"]
        ]
        for h in holds:
            if h["planned"] and (
                (h["export_start"], h["export_end"], h["lane"]) not in actual or h["export_combo"] < 2
            ):
                raise AssertionError((key, h))
        if row["split"] != "train":
            continue
        stats.update(
            charts=1,
            holds=len(holds),
            raw_multi=sum(h["raw_combo"] >= 2 for h in holds),
            cross_timing=sum(h["cross_timing"] for h in holds),
            clamped=sum(h["clamped"] for h in holds),
            corrected=sum(h["delta_ms"] for h in holds),
            planned=sum(h["planned"] for h in holds),
            recovered=sum(h["delta_ms"] and h["raw_combo"] >= 2 for h in holds),
            raw_to_single=sum(h["raw_combo"] >= 2 > h["export_combo"] for h in holds),
            single_to_multi=sum(h["raw_combo"] < 2 <= h["export_combo"] for h in holds),
            invalid_ticks=sum(b - a for a, b in plan.invalid),
            ticks=n,
        )
        valid = plan.window(0, n).valid
        for color in (0, 1):
            recent = []
            for a in sorted((a for a in decoded.arc_segments if a.color == color), key=lambda a: a.end):
                t = round(grid.ms_to_beat(a.end) * 24) + shift
                dt = t - round(grid.ms_to_beat(a.start) * 24) - shift
                if not valid[t]:
                    recent.clear()
                    continue
                recent = [(p, z) for p, z in recent if p > t - 24]
                recent.append((t, dt == 0))
                slides.append((sum(z for _, z in recent), len(recent)))
                stats.update(segments=1, micro=int(dt in (1, 2)))
        if stats["charts"] % 50 == 0:
            print(key, stats, flush=True)
    np.savez_compressed(ROOT / "tokens.npz", **arrays)
    save(ROOT / "masks.json", masks)
    if slides:
        stats["p99_p995"] = np.percentile(slides, [99, 99.5], axis=0, method="higher").tolist()
    save(ROOT / "audit.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
