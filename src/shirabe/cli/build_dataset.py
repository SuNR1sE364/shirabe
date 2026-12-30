"""Build verified dataset manifest and run chart roundtrip validation."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import time
import numpy as np
import yaml

from shirabe import CONFIG_DIR
from shirabe.aff_parser import parse_aff_file, parse_aff_text
from shirabe.beat_grid import build_beat_grid
from shirabe.cleaner import clean_chart, mirror_clean_chart
from shirabe.dataset_index import build_dataset_index
from shirabe.tokenizer import (
    ArcaeaTokenizer,
    TokenizerConfig,
    clean_chart_to_aff,
    clean_chart_to_aff_text,
)
from shirabe.validator import validate_aff


def _match_errors(orig_vals: list[float], rec_vals: list[float]) -> list[float]:
    assert len(orig_vals) == len(rec_vals), f"Length mismatch: {len(orig_vals)} vs {len(rec_vals)}"
    return [abs(a - b) for a, b in zip(orig_vals, rec_vals)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Shirabe dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "Shirabe-1.yaml",
    )
    parser.add_argument(
        "--export-samples",
        nargs="*",
        default=[],
        help="Chart keys (<song_id>_<diff>) to export roundtrip .aff samples for ArcCreate inspection.",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = Path(cfg["paths"]["dataset_manifest"])
    out_dir = Path(cfg["paths"]["processed_dir"])
    sample_dir = Path(cfg["paths"]["sample_export_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    tok_cfg = TokenizerConfig(
        ticks_per_beat=cfg["grid"]["ticks_per_beat"],
        beats_per_bar=cfg["grid"]["beats_per_bar"],
        x_min=cfg["quantization"]["x_min"],
        x_max=cfg["quantization"]["x_max"],
        x_step_denom=cfg["quantization"]["x_step_denom"],
        y_min=cfg["quantization"]["y_min"],
        y_max=cfg["quantization"]["y_max"],
        y_step=cfg["quantization"]["y_step"],
    )
    tokenizer = ArcaeaTokenizer(tok_cfg)

    t_start = time.perf_counter()
    entries = build_dataset_index(
        manifest,
        seed=cfg["split"]["seed"],
        val_ratio=cfg["split"]["val_ratio"],
        test_ratio=cfg["split"]["test_ratio"],
    )

    grid_modes = collections.Counter()
    split_counts = collections.Counter()
    total_tokens = 0
    total_bars = 0
    max_chart_tokens = (0, "")
    all_time_errs: list[float] = []
    all_x_errs: list[float] = []
    all_y_errs: list[float] = []
    high_err_charts: list[dict] = []
    mirror_exact_ok = 0
    reparse_ok = 0
    validator_zero_err = 0
    validator_faults = collections.Counter()

    manifest_records: list[dict] = []
    token_arrays: dict[str, np.ndarray] = {}
    sample_set = set(args.export_samples)

    for entry in entries:
        key = f"{entry.song_id}_{entry.diff_class}"
        aff = parse_aff_file(entry.chart_path)
        cleaned = clean_chart(aff)
        main_timings = [t for t in aff.timings if t.group_id == 0]
        grid, mode = build_beat_grid(
            main_timings=main_timings,
            note_times=cleaned.all_event_times(),
            bpm_base=entry.bpm_base,
            bpm_str=entry.bpm_str,
            ticks_per_beat=tok_cfg.ticks_per_beat,
            min_sv_segment_ms=cfg["grid"]["min_sv_segment_ms"],
        )
        grid_modes[mode] += 1
        split_counts[entry.split] += 1

        token_ids, tick_shift = tokenizer.encode(cleaned, grid, entry.chart_constant)
        token_arrays[key] = np.asarray(token_ids, dtype=np.uint16)
        decoded = tokenizer.decode(token_ids, grid, tick_shift, audio_offset=cleaned.audio_offset)

        # Verify event count preservation (holds may only shrink if 0-ms edge case)
        assert len(decoded.taps) == len(cleaned.taps), f"{key}: tap count mismatch"
        assert len(decoded.holds) == len(cleaned.holds), f"{key}: hold count mismatch"
        assert len(decoded.arctaps) == len(cleaned.arctaps), f"{key}: arctap count mismatch"
        assert len(decoded.arc_segments) == len(cleaned.arc_segments), (
            f"{key}: arc segment count mismatch ({len(decoded.arc_segments)} vs {len(cleaned.arc_segments)})"
        )

        # Verify exact token-space mirror == chart-space mirror!
        mirrored_chart = mirror_clean_chart(cleaned)
        mirrored_ids_from_chart, _ = tokenizer.encode(mirrored_chart, grid, entry.chart_constant)
        mirrored_ids_from_tok = tokenizer.mirror_token_ids(token_ids)
        if mirrored_ids_from_chart == mirrored_ids_from_tok:
            mirror_exact_ok += 1

        # Re-serialize back to .aff, strictly re-parse, and validate with Arcade Alpha rules
        aff_rt = clean_chart_to_aff(decoded, grid)
        v_rep = validate_aff(aff_rt, check_cross_timing=False)
        for fk, fv in v_rep.counts.items():
            validator_faults[fk] += fv
        if v_rep.error_count == 0:
            validator_zero_err += 1

        aff_text = clean_chart_to_aff_text(decoded, grid)
        reparsed = parse_aff_text(aff_text, source=f"roundtrip:{key}")
        assert len(reparsed.taps) == len(decoded.taps)
        assert len(reparsed.holds) == len(decoded.holds)
        reparse_ok += 1

        if key in sample_set:
            (sample_dir / f"{key}_roundtrip.aff").write_text(aff_text, encoding="utf-8")

        # Measure reconstruction errors
        orig_t = sorted(cleaned.all_event_times())
        rec_t = sorted(decoded.all_event_times())
        t_errs = _match_errors([float(x) for x in orig_t], [float(x) for x in rec_t])
        all_time_errs.extend(t_errs)

        orig_xs = sorted(
            [a.x for a in cleaned.arctaps]
            + [v for s in cleaned.arc_segments for v in (s.x1, s.x2)]
        )
        rec_xs = sorted(
            [a.x for a in decoded.arctaps]
            + [v for s in decoded.arc_segments for v in (s.x1, s.x2)]
        )
        x_errs = _match_errors(orig_xs, rec_xs)
        all_x_errs.extend(x_errs)

        orig_ys = sorted(
            [a.y for a in cleaned.arctaps]
            + [v for s in cleaned.arc_segments for v in (s.y1, s.y2)]
        )
        rec_ys = sorted(
            [a.y for a in decoded.arctaps]
            + [v for s in decoded.arc_segments for v in (s.y1, s.y2)]
        )
        y_errs = _match_errors(orig_ys, rec_ys)
        all_y_errs.extend(y_errs)

        bar_tok_id = tokenizer.token_to_id["BAR"]
        n_bars = token_ids.count(bar_tok_id)
        n_toks = len(token_ids)
        total_tokens += n_toks
        total_bars += n_bars
        if n_toks > max_chart_tokens[0]:
            max_chart_tokens = (n_toks, key)

        chart_mae_ms = sum(t_errs) / len(t_errs) if t_errs else 0.0
        chart_over5 = sum(1 for e in t_errs if e > 5.0) / len(t_errs) if t_errs else 0.0
        if chart_over5 > 0.05:
            high_err_charts.append(
                {
                    "key": key,
                    "mode": mode,
                    "bpm_str": entry.bpm_str,
                    "mae_ms": round(chart_mae_ms, 2),
                    "pct_over_5ms": round(chart_over5 * 100, 2),
                }
            )

        rec = entry.to_dict()
        rec.update(
            {
                "grid_mode": mode,
                "num_timing_segments": len(grid.segments),
                "tick_shift": tick_shift,
                "num_bars": n_bars,
                "num_tokens": n_toks,
                "mae_time_ms": round(chart_mae_ms, 3),
                "pct_over_5ms": round(chart_over5 * 100, 2),
                "clean_stats": cleaned.stats.__dict__,
            }
        )
        manifest_records.append(rec)

    # Save manifest, compressed token corpus & summary report
    np.savez_compressed(out_dir / "tokens.npz", **token_arrays)
    (out_dir / "vocab.json").write_text(
        json.dumps(tokenizer.token_to_id, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fp:
        for rec in manifest_records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def pct(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        s = sorted(arr)
        return s[min(len(s) - 1, int(len(s) * q))]

    def coordinate_errors(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "mae": round(sum(values) / len(values), 4),
            "p99": round(pct(values, 0.99), 4),
        }

    elapsed = time.perf_counter() - t_start
    report = {
        "total_charts": len(entries),
        "charts_with_audio": sum(1 for e in entries if e.audio_path is not None),
        "missing_audio_charts": [f"{e.song_id}_{e.diff_class}" for e in entries if e.audio_path is None],
        "missing_constant_charts": [f"{e.song_id}_{e.diff_class}" for e in entries if e.chart_constant is None],
        "vocab_size": tokenizer.vocab_size,
        "splits": dict(split_counts),
        "grid_modes": dict(grid_modes),
        "reparse_ok": reparse_ok,
        "validator_zero_error_charts": validator_zero_err,
        "validator_fault_counts": dict(validator_faults),
        "mirror_exact_token_match": mirror_exact_ok,
        "total_tokens": total_tokens,
        "avg_tokens_per_chart": round(total_tokens / len(entries), 1),
        "avg_tokens_per_bar": round(total_tokens / max(1, total_bars), 2),
        "max_chart_tokens": {"count": max_chart_tokens[0], "chart": max_chart_tokens[1]},
        "time_err_ms": {
            "mae": round(sum(all_time_errs) / len(all_time_errs), 3),
            "p95": round(pct(all_time_errs, 0.95), 2),
            "p99": round(pct(all_time_errs, 0.99), 2),
            "pct_le_3ms": round(sum(1 for e in all_time_errs if e <= 3.0) / len(all_time_errs) * 100, 2),
            "pct_le_5ms": round(sum(1 for e in all_time_errs if e <= 5.0) / len(all_time_errs) * 100, 2),
        } if all_time_errs else None,
        "coord_err_x": coordinate_errors(all_x_errs),
        "coord_err_y": coordinate_errors(all_y_errs),
        "high_err_charts_count": len(high_err_charts),
        "high_err_charts_top15": sorted(
            high_err_charts, key=lambda x: x["pct_over_5ms"], reverse=True
        )[:15],
        "elapsed_sec": round(elapsed, 2),
    }

    report_path = out_dir / "roundtrip_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
