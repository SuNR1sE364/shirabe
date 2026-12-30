"""Extract and cache Stage 2 beat-aligned Demucs + MERT features for Shirabe."""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from safetensors import safe_open
from tqdm import tqdm
import yaml

from shirabe import CONFIG_DIR
from shirabe.aff_parser import parse_aff_file
from shirabe.audio_features import (
    ACOUSTIC_DIM,
    MERT_DIM,
    META_DIM,
    AudioFeatureExtractor,
    FeatureConfig,
    align_dense_features,
    compute_grid_signature,
    save_aligned_features,
)
from shirabe.beat_grid import BeatGrid, build_beat_grid
from shirabe.cleaner import clean_chart


@dataclass
class ChartGridJob:
    chart_key: str
    song_id: str
    diff_class: int
    diff_name: str
    split: str
    audio_path: Path
    audio_stem: str
    audio_offset: int
    tick_shift: int
    num_bars: int
    grid_mode: str
    grid: BeatGrid
    grid_sig: str
    note_ticks: list[int]  # Used for onset-alignment sanity diagnostics


@dataclass
class GridGroup:
    audio_path: Path
    audio_stem: str
    grid_sig: str
    audio_offset: int
    tick_shift: int
    grid: BeatGrid
    max_num_bars: int
    charts: list[ChartGridJob]

    @property
    def feature_filename(self) -> str:
        return f"{self.audio_stem}__{self.grid_sig}.safetensors"


def _existing_file_valid(path: Path, max_num_bars: int, cfg: FeatureConfig) -> bool:
    if not path.is_file():
        return False
    expected_24 = max_num_bars * cfg.acoustic_frames_per_bar
    expected_12 = max_num_bars * cfg.mert_frames_per_bar
    try:
        with safe_open(str(path), framework="numpy") as f:
            keys = set(f.keys())
            if keys != {"acoustic", "mert", "meta"}:
                return False
            s_ac = f.get_slice("acoustic").get_shape()
            s_me = f.get_slice("mert").get_shape()
            s_mt = f.get_slice("meta").get_shape()
            return (
                tuple(s_ac) == (expected_24, ACOUSTIC_DIM)
                and tuple(s_me) == (expected_12, MERT_DIM)
                and tuple(s_mt) == (expected_24, META_DIM)
            )
    except Exception:
        return False


def _compute_onset_alignment_ratio(acoustic: np.ndarray, note_ticks: list[int]) -> float | None:
    """Diagnostic ratio: mean onset strength near actual notes vs song baseline (>1.0 = aligned)."""
    if not note_ticks or acoustic.shape[0] < 10:
        return None
    # Onset flux channels are indices 64, 66, 68, 70 (drums, bass, vocals, other flux)
    # and local peaks are 65, 67, 69, 71. Use sum of all 4 onset fluxes.
    flux = acoustic[:, [64, 66, 68, 70]].astype(np.float32).sum(axis=1)
    baseline = float(flux.mean())
    if baseline <= 1e-6:
        return None
    n = len(flux)
    idx = np.array(note_ticks, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < n)]
    if len(idx) == 0:
        return None
    # Max within +-1 tick (~+-15ms) around each note tick
    lo = np.maximum(0, idx - 1)
    hi = np.minimum(n - 1, idx + 1)
    note_flux = np.maximum(np.maximum(flux[lo], flux[idx]), flux[hi])
    return float(note_flux.mean() / baseline)


def build_extraction_plan(
    manifest_records: list[dict[str, Any]],
    cfg_yaml: dict[str, Any],
    song_filter: set[str] | None = None,
) -> tuple[dict[Path, list[GridGroup]], list[dict[str, Any]]]:
    """Parse charts and group unique (audio_path, grid_sig) extraction targets."""
    ticks_per_beat = int(cfg_yaml["grid"]["ticks_per_beat"])
    min_sv_ms = int(cfg_yaml["grid"]["min_sv_segment_ms"])

    skipped_records: list[dict[str, Any]] = []
    groups_by_audio: dict[Path, dict[str, GridGroup]] = collections.defaultdict(dict)

    for rec in manifest_records:
        song_id = rec["song_id"]
        if song_filter is not None and song_id not in song_filter:
            continue

        chart_key = f"{song_id}_{rec['diff_class']}"
        num_bars = int(rec["num_bars"])
        if num_bars <= 0 or rec.get("audio_path") is None:
            skipped_records.append(
                {
                    "chart_key": chart_key,
                    "song_id": song_id,
                    "diff_class": int(rec["diff_class"]),
                    "diff_name": rec["diff_name"],
                    "split": rec["split"],
                    "num_bars": num_bars,
                    "feature_file": None,
                    "skipped_reason": "empty_chart_zero_bars" if num_bars <= 0 else "missing_audio",
                }
            )
            continue

        chart_path = Path(rec["chart_path"])
        audio_path = Path(rec["audio_path"])
        aff = parse_aff_file(chart_path)
        cleaned = clean_chart(aff)
        main_timings = [t for t in aff.timings if t.group_id == 0]
        grid, mode = build_beat_grid(
            main_timings=main_timings,
            note_times=cleaned.all_event_times(),
            bpm_base=float(rec["bpm_base"]),
            bpm_str=str(rec["bpm_str"]),
            ticks_per_beat=ticks_per_beat,
            min_sv_segment_ms=min_sv_ms,
        )
        tick_shift = int(rec["tick_shift"])
        audio_offset = int(aff.audio_offset)
        grid_sig = compute_grid_signature(audio_offset, tick_shift, grid)

        # Collect tap & arctap ticks for alignment verification diagnostics
        hit_times = [t.time for t in cleaned.taps] + [a.time for a in cleaned.arctaps]
        note_ticks = [
            int(round(grid.ms_to_beat(float(t)) * ticks_per_beat)) + tick_shift for t in hit_times
        ]

        job = ChartGridJob(
            chart_key=chart_key,
            song_id=song_id,
            diff_class=int(rec["diff_class"]),
            diff_name=rec["diff_name"],
            split=rec["split"],
            audio_path=audio_path,
            audio_stem=audio_path.name,
            audio_offset=audio_offset,
            tick_shift=tick_shift,
            num_bars=num_bars,
            grid_mode=mode,
            grid=grid,
            grid_sig=grid_sig,
            note_ticks=note_ticks,
        )

        audio_groups = groups_by_audio[audio_path]
        if grid_sig not in audio_groups:
            audio_groups[grid_sig] = GridGroup(
                audio_path=audio_path,
                audio_stem=audio_path.name,
                grid_sig=grid_sig,
                audio_offset=audio_offset,
                tick_shift=tick_shift,
                grid=grid,
                max_num_bars=num_bars,
                charts=[job],
            )
        else:
            grp = audio_groups[grid_sig]
            grp.charts.append(job)
            if num_bars > grp.max_num_bars:
                grp.max_num_bars = num_bars

    ordered: dict[Path, list[GridGroup]] = {}
    for ap in sorted(groups_by_audio.keys(), key=lambda p: p.name):
        ordered[ap] = list(groups_by_audio[ap].values())
    return ordered, skipped_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Stage 2 beat-aligned audio features.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "Shirabe-1.yaml",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N unique audio files (for smoke testing).",
    )
    parser.add_argument(
        "--songs",
        nargs="*",
        default=None,
        help="Optional list of song_ids to extract.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract and overwrite existing valid .safetensors files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override ('cuda' or 'cpu'). Defaults to CUDA if available.",
    )
    args = parser.parse_args()

    cfg_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    processed_dir = Path(cfg_yaml["paths"]["processed_dir"])
    features_dir = Path(cfg_yaml["paths"]["features_dir"])
    tensors_dir = features_dir / "tensors"
    tensors_dir.mkdir(parents=True, exist_ok=True)

    feat_cfg = FeatureConfig.from_yaml_dict(cfg_yaml)
    manifest_path = processed_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing manifest at {manifest_path}. Run shirabe-build-dataset first."
        )
    manifest_records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    song_filter = set(args.songs) if args.songs else None
    t_plan_start = time.perf_counter()
    groups_by_audio, skipped_records = build_extraction_plan(
        manifest_records, cfg_yaml, song_filter=song_filter
    )
    all_audio_paths = list(groups_by_audio.keys())
    if args.limit is not None:
        all_audio_paths = all_audio_paths[: args.limit]
        groups_by_audio = {ap: groups_by_audio[ap] for ap in all_audio_paths}

    total_audios = len(all_audio_paths)
    total_groups = sum(len(v) for v in groups_by_audio.values())
    total_charts = sum(len(g.charts) for gs in groups_by_audio.values() for g in gs)
    print(
        f"[Plan] {total_audios} unique audios -> {total_groups} unique (audio, grid) tensors "
        f"covering {total_charts} active charts (+ {len(skipped_records)} skipped empty charts) "
        f"in {time.perf_counter() - t_plan_start:.1f}s",
        flush=True,
    )

    # Check which audios actually need GPU extraction
    audios_needing_gpu: list[Path] = []
    for ap in all_audio_paths:
        groups = groups_by_audio[ap]
        if args.overwrite or any(
            not _existing_file_valid(tensors_dir / g.feature_filename, g.max_num_bars, feat_cfg)
            for g in groups
        ):
            audios_needing_gpu.append(ap)

    print(
        f"[Cache] {total_audios - len(audios_needing_gpu)}/{total_audios} audios already cached; "
        f"{len(audios_needing_gpu)} audios to extract.",
        flush=True,
    )

    extractor: AudioFeatureExtractor | None = None
    if audios_needing_gpu:
        t_init = time.perf_counter()
        extractor = AudioFeatureExtractor(config=feat_cfg, device=args.device)
        print(
            f"[Models] Loaded Demucs ({feat_cfg.demucs_model}) + MERT ({feat_cfg.mert_model}) "
            f"on {extractor.device} in {time.perf_counter() - t_init:.1f}s",
            flush=True,
        )

    t_run_start = time.perf_counter()
    extracted_audios = 0
    skipped_audios = 0
    extracted_tensors = 0
    onset_ratios: list[float] = []
    total_bytes = 0
    feature_index: dict[str, dict[str, Any]] = {}

    for sk in skipped_records:
        feature_index[sk["chart_key"]] = sk

    pbar = tqdm(all_audio_paths, desc="Extracting features", unit="audio")
    for ap in pbar:
        groups = groups_by_audio[ap]
        needs_work = args.overwrite or any(
            not _existing_file_valid(tensors_dir / g.feature_filename, g.max_num_bars, feat_cfg)
            for g in groups
        )

        audio_duration_sec: float | None = None
        if needs_work:
            assert extractor is not None
            dense = extractor.extract_dense_audio_features(ap)
            audio_duration_sec = dense.audio_duration_sec
            extracted_audios += 1

            for grp in groups:
                out_path = tensors_dir / grp.feature_filename
                aligned = align_dense_features(
                    dense=dense,
                    grid=grp.grid,
                    num_bars=grp.max_num_bars,
                    tick_shift=grp.tick_shift,
                    audio_offset_ms=grp.audio_offset,
                    cfg=feat_cfg,
                )
                meta_header = {
                    "audio_stem": grp.audio_stem,
                    "grid_sig": grp.grid_sig,
                    "audio_offset": str(grp.audio_offset),
                    "tick_shift": str(grp.tick_shift),
                    "max_num_bars": str(grp.max_num_bars),
                    "audio_duration_sec": f"{dense.audio_duration_sec:.6f}",
                    "demucs_model": feat_cfg.demucs_model,
                    "mert_model": feat_cfg.mert_model,
                    "mert_layers": ",".join(str(x) for x in feat_cfg.mert_layers),
                }
                save_aligned_features(out_path, aligned, metadata=meta_header)
                extracted_tensors += 1
                total_bytes += out_path.stat().st_size

                for job in grp.charts:
                    ratio = _compute_onset_alignment_ratio(
                        aligned.acoustic[: job.num_bars * feat_cfg.acoustic_frames_per_bar],
                        job.note_ticks,
                    )
                    if ratio is not None:
                        onset_ratios.append(ratio)
                    feature_index[job.chart_key] = {
                        "chart_key": job.chart_key,
                        "song_id": job.song_id,
                        "diff_class": job.diff_class,
                        "diff_name": job.diff_name,
                        "split": job.split,
                        "audio_stem": grp.audio_stem,
                        "grid_sig": grp.grid_sig,
                        "feature_file": f"tensors/{grp.feature_filename}",
                        "num_bars": job.num_bars,
                        "tensor_max_bars": grp.max_num_bars,
                        "audio_offset": job.audio_offset,
                        "tick_shift": job.tick_shift,
                        "grid_mode": job.grid_mode,
                        "audio_duration_sec": round(dense.audio_duration_sec, 4),
                        "onset_align_ratio": round(ratio, 3) if ratio is not None else None,
                        "grid_segments": grp.grid.to_segments_dicts(),
                    }
        else:
            skipped_audios += 1
            for grp in groups:
                out_path = tensors_dir / grp.feature_filename
                total_bytes += out_path.stat().st_size
                with safe_open(str(out_path), framework="numpy") as f:
                    hdr = f.metadata() or {}
                    audio_duration_sec = float(hdr.get("audio_duration_sec", "0.0"))
                    acoustic_arr = f.get_tensor("acoustic")
                for job in grp.charts:
                    ratio = _compute_onset_alignment_ratio(
                        acoustic_arr[: job.num_bars * feat_cfg.acoustic_frames_per_bar],
                        job.note_ticks,
                    )
                    if ratio is not None:
                        onset_ratios.append(ratio)
                    feature_index[job.chart_key] = {
                        "chart_key": job.chart_key,
                        "song_id": job.song_id,
                        "diff_class": job.diff_class,
                        "diff_name": job.diff_name,
                        "split": job.split,
                        "audio_stem": grp.audio_stem,
                        "grid_sig": grp.grid_sig,
                        "feature_file": f"tensors/{grp.feature_filename}",
                        "num_bars": job.num_bars,
                        "tensor_max_bars": grp.max_num_bars,
                        "audio_offset": job.audio_offset,
                        "tick_shift": job.tick_shift,
                        "grid_mode": job.grid_mode,
                        "audio_duration_sec": round(audio_duration_sec, 4),
                        "onset_align_ratio": round(ratio, 3) if ratio is not None else None,
                        "grid_segments": grp.grid.to_segments_dicts(),
                    }

        pbar.set_postfix(
            ext=extracted_audios,
            skip=skipped_audios,
            gb=f"{total_bytes / (1024**3):.2f}",
        )

    elapsed = time.perf_counter() - t_run_start
    is_partial = (args.limit is not None) or (args.songs is not None)

    report = {
        "partial_run": is_partial,
        "total_audios": total_audios,
        "extracted_audios": extracted_audios,
        "skipped_audios": skipped_audios,
        "total_unique_tensors": total_groups,
        "extracted_tensors": extracted_tensors,
        "active_charts": total_charts,
        "skipped_empty_charts": len(skipped_records),
        "total_size_mb": round(total_bytes / (1024**2), 2),
        "total_size_gb": round(total_bytes / (1024**3), 3),
        "feature_dims": {
            "acoustic": ACOUSTIC_DIM,
            "mert": MERT_DIM,
            "meta": META_DIM,
            "acoustic_frames_per_bar": feat_cfg.acoustic_frames_per_bar,
            "mert_frames_per_bar": feat_cfg.mert_frames_per_bar,
            "dtype": feat_cfg.dtype,
        },
        "onset_alignment_ratio": {
            "count": len(onset_ratios),
            "mean": round(float(np.mean(onset_ratios)), 3) if onset_ratios else None,
            "median": round(float(np.median(onset_ratios)), 3) if onset_ratios else None,
            "p10": round(float(np.percentile(onset_ratios, 10)), 3) if onset_ratios else None,
            "p90": round(float(np.percentile(onset_ratios, 90)), 3) if onset_ratios else None,
            "pct_gt_1_5": round(
                sum(1 for x in onset_ratios if x > 1.5) / max(1, len(onset_ratios)) * 100.0, 2
            )
            if onset_ratios
            else None,
        },
        "device": str(extractor.device) if extractor is not None else "cached",
        "elapsed_sec": round(elapsed, 2),
    }

    if is_partial:
        smoke_report_path = features_dir / "smoke_report.json"
        smoke_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[Smoke Report] Saved to {smoke_report_path}", flush=True)
    else:
        index_path = features_dir / "feature_index.json"
        index_tmp = index_path.with_suffix(".json.tmp")
        index_tmp.write_text(
            json.dumps(feature_index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        index_tmp.replace(index_path)

        report_path = features_dir / "extraction_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[Full Report] Saved index to {index_path} and report to {report_path}", flush=True)

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
