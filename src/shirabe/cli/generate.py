"""Stage 4 end-to-end audio-to-chart (.aff) generator with physical constrained decoding.

Pipeline:
  1. Decode arbitrary audio (FLAC/MP3/OGG/WAV) and run Demucs + MERT dense feature extraction
     (with optional on-disk dense feature cache for rapid multi-difficulty chart generation).
  2. Estimate constant or multi-BPM BeatGrid + AudioOffset from Demucs multi-stem onset
     envelope (or apply user-specified --bpm / --offset / --timing-aff).
  3. Align dual-branch audio features onto the beat grid and release encoder models from GPU.
  4. Run rhythm selection, sustain planning and whole-song decoding
     (grammar + exact bar counting + Arcade Alpha fault blocking + 2-hand physical limits).
  5. Compile to standard .aff, strict roundtrip re-parse, run Arcade Alpha validate_aff(),
     compute musical onset alignment & NPS report, and export an Arcade Alpha ready folder
     (including base.ogg + 2.aff + 2_report.json).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import yaml

from shirabe import CHECKPOINT_DIR, CONFIG_DIR, MODEL_NAME
from shirabe.aff_parser import AffChart, parse_aff_text, serialize_aff
from shirabe.anti_snowball import AntiSnowballConfig
from shirabe.cleaner import clean_chart as clean_aff
from shirabe.pattern_metrics import analyze_sustains
from shirabe.rhythm_guided_decoding import RhythmGuidanceConfig
from shirabe.rhythm_plan import SongRhythmPlan, align_rhythm_raw_to_grid, fuse_audio_onsets, onset_ticks, run_rhythm_v3_raw
from shirabe.sustain_check import check_sustains
from shirabe.sustain_plan import SongSustainPlan
from shirabe.sustain_planner import (
    PlannerSamplingConfig,
    SustainPlannerConfig,
    SustainPlannerModel,
    sample_sustain_plan,
)
from shirabe.chart_export import ClipWindow, ReviewExporter
from shirabe.audio_features import (
    AudioFeatureExtractor,
    DenseAudioFeatures,
    FeatureConfig,
    align_dense_features,
)
from shirabe.constrained_decoding import DecodingConstraintsConfig
from shirabe.dataset import WindowConfig, WindowVocab
from shirabe.eval_metrics import (
    count_playable_note_objects,
    decode_tokens_with_diagnostics,
    extract_unique_onsets_ms,
    generate_full_chart_tokens,
)
from shirabe.model import ShirabeModel, ModelConfig
from shirabe.tempo import (
    detect_active_audio_bounds,
    estimate_beat_grid,
    onset_envelope_from_dense_features,
)
from shirabe.postprocess import PseudoThreeHandPostprocessConfig, postprocess_pseudo_three_hands
from shirabe.validator import MAX_PLAYABLE_Y
from shirabe.tokenizer import ArcaeaTokenizer, TokenizerConfig, clean_chart_to_aff


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an Arcaea .aff chart with Shirabe-1.1."
    )
    parser.add_argument("--force-struct", metavar="STRUCT_TOKEN_NAME")
    parser.add_argument(
        "--fuse-onsets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fuse high-similarity bars on the 96-tick grid (default: enabled for fresh planner runs, disabled with --sustain-plan; pass --no-fuse-onsets to disable)",
    )
    parser.add_argument("audio", type=Path, help="Input audio file (FLAC/MP3/OGG/WAV)")
    parser.add_argument(
        "-c",
        "--constant",
        type=float,
        default=9.5,
        help="Target Arcaea chart constant (e.g. 8.5, 9.8, 10.7; default: 9.5)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DIR / "placement.pt",
        help="Shirabe placement checkpoint (default: Shirabe-1.1)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "Shirabe-1.1.yaml",
        help="Path to the model configuration",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Separate review directory per result (defaults to an audio/model/clip/seed folder in outputs/)",
    )
    parser.add_argument(
        "--diff-file",
        type=str,
        default="2.aff",
        choices=["2.aff"],
        help="Review charts always use 2.aff. Use a separate output directory per result.",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Manual constant BPM override (if omitted, automatically estimated from audio)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Manual AudioOffset in ms (Arcaea convention: t_audio = t_chart + AudioOffset)",
    )
    parser.add_argument(
        "--timing-aff",
        type=Path,
        default=None,
        help="Optional existing .aff file providing exact timing() events and AudioOffset",
    )
    parser.add_argument(
        "--tempo-mode",
        type=str,
        default="auto",
        choices=["auto", "constant", "dynamic"],
        help="Automatic tempo estimation mode when --bpm/--timing-aff are omitted (default: auto)",
    )
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p")
    parser.add_argument(
        "--anti-snowball",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable multi-lag decoupled anti-snowball placement decoding (default: enabled; pass --no-anti-snowball to disable)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Max new tokens per window (defaults to 640 for 8-bar or 1360 for 16-bar models)",
    )
    parser.add_argument("--retry-budget", type=int, nargs="?", const=2048,
                        help="Strict only: retry windows with budget-forced Tap runs once (default limit 2048)")
    parser.add_argument("--retry-min-run", type=int, default=4,
                        help="Minimum consecutive budget-forced onsets to retry (default 4)")
    parser.add_argument("--seed", type=int, default=42, help="Default seed for both sampling stages")
    parser.add_argument(
        "--placement-seed",
        type=int,
        default=None,
        help="Optional explicit placement seed alias (overrides --seed when provided)",
    )
    parser.add_argument(
        "--planner-checkpoint",
        type=Path,
        default=CHECKPOINT_DIR / "planner.pt",
        help="Shirabe sustain planner checkpoint (default: Shirabe-1.1)",
    )
    parser.add_argument(
        "--sustain-plan",
        type=Path,
        default=None,
        help="load an existing SongSustainPlan JSON instead of sampling a new plan",
    )
    parser.add_argument(
        "--sustain-plan-seed",
        type=int,
        default=None,
        help="Independent seed for sustain planner (defaults to placement seed)",
    )
    parser.add_argument("--planner-greedy", action="store_true", help="greedy Planner sampling")
    parser.add_argument("--planner-start-temp", type=float, default=0.85)
    parser.add_argument("--planner-start-top-p", type=float, default=0.90)
    parser.add_argument("--planner-kind-temp", type=float, default=0.80)
    parser.add_argument("--planner-end-temp", type=float, default=0.85)
    parser.add_argument("--planner-end-top-p", type=float, default=0.90)
    parser.add_argument("--planner-stop-bias", type=float, default=0.0, help="Sustain Planner STOP logit bias (default: 0.0 for Shirabe-1.1; pass 2.0 for Shirabe-1)")
    parser.add_argument("--planner-hold-bias", type=float, default=0.0, help="Sustain Planner HOLD logit bias (default: 0.0 for Shirabe-1.1; pass 0.25 for Shirabe-1)")
    parser.add_argument("--planner-refine-threshold", type=float, default=0.50)
    parser.add_argument(
        "--planner-max-single-pass-bars",
        type=int,
        default=144,
        help="auto-chunk songs longer than this many bars into ~96-bar phrase chunks (0 disables)",
    )
    parser.add_argument(
        "--clip-start-sec",
        type=float,
        default=None,
        help="Single-clip mode: start time in audio seconds (snapped to nearest bar)",
    )
    parser.add_argument(
        "--clip-start-bar",
        type=int,
        default=None,
        help="Single-clip mode: explicit 0-indexed starting bar",
    )
    parser.add_argument(
        "--clip-bars",
        type=int,
        default=None,
        help="Single-clip mode: number of bars to generate (e.g. 16 for a focused playable section)",
    )
    parser.add_argument(
        "--no-lead-in-traces",
        action="store_true",
        help="Disable automatic lead-in trace skylines for non-default playable arc starts",
    )
    parser.add_argument(
        "--allow-multifinger",
        action="store_true",
        help="Allow up to 4 simultaneous hands (for 11+ / BYD charts); default enforces strict 2-hand playability",
    )
    parser.add_argument(
        "--cache-dense-features",
        type=Path,
        default=None,
        help="Optional .npz path to save/load extracted Demucs+MERT dense features for fast multi-difficulty runs",
    )
    parser.add_argument(
        "--no-trim-silence",
        action="store_true",
        help="Disable trailing-silence cutoff (still enforces strict file-duration upper bound)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--pseudo3-postprocess", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pseudo3-short-mode", choices=["downgrade", "halve"], default="downgrade")
    parser.add_argument("--allow-y-over-1", action="store_true")
    parser.add_argument("--rhythm-checkpoint", type=Path, default=CHECKPOINT_DIR / "rhythm.pt")
    parser.add_argument("--rhythm-density", type=float, default=1.)
    parser.add_argument("--rhythm-threshold", type=float)
    parser.add_argument("--disable-local-echo", action="store_true", help="Disable local Echo branch in Shirabe-1.1")
    parser.add_argument(
        "--place-temp",
        type=float,
        default=0.0,
        help="Echo-protected decoupled placement temperature on non-echo bars (default: 0.0 / disabled for Shirabe-1.1; pass 0.90 for Shirabe-1)",
    )
    args = parser.parse_args(argv)
    if args.fuse_onsets is None:
        args.fuse_onsets = args.sustain_plan is None
    return args


def resolve_device_and_amp(device_arg: str, precision: str) -> tuple[torch.device, torch.dtype | None]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type != "cuda":
        return device, None
    p = precision.lower()
    if p == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but current CUDA GPU does not support bfloat16")
        return device, torch.bfloat16
    if p == "fp16":
        return device, torch.float16
    if p == "fp32":
        return device, None
    raise ValueError(f"Unsupported precision: {precision!r}")


def build_tokenizer_from_yaml(cfg: dict[str, Any]) -> ArcaeaTokenizer:
    gcfg = cfg.get("grid", {})
    qcfg = cfg.get("quantization", {})
    tcfg = TokenizerConfig(
        ticks_per_beat=int(gcfg.get("ticks_per_beat", 24)),
        beats_per_bar=int(gcfg.get("beats_per_bar", 4)),
        x_min=float(qcfg.get("x_min", -0.50)),
        x_max=float(qcfg.get("x_max", 1.50)),
        x_step_denom=int(qcfg.get("x_step_denom", 24)),
        y_min=float(qcfg.get("y_min", -0.20)),
        y_max=float(qcfg.get("y_max", 1.65)),
        y_step=float(qcfg.get("y_step", 0.05)),
    )
    return ArcaeaTokenizer(tcfg)


def load_or_extract_dense_features(
    audio_path: Path,
    fcfg: FeatureConfig,
    device: torch.device,
    cache_path: Path | None,
) -> tuple[DenseAudioFeatures, float, bool]:
    """Extract Demucs+MERT dense audio features or load them from a verified cache."""
    t0 = time.perf_counter()
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as data:
            dense = DenseAudioFeatures(
                acoustic_dense=data["acoustic_dense"].astype(np.float32),
                acoustic_times_sec=data["acoustic_times_sec"].astype(np.float64),
                mert_dense=data["mert_dense"].astype(np.float32),
                mert_times_sec=data["mert_times_sec"].astype(np.float64),
                audio_duration_sec=float(data["audio_duration_sec"].item()),
            )
        return dense, time.perf_counter() - t0, True

    extractor = AudioFeatureExtractor(config=fcfg, device=str(device))
    dense = extractor.extract_dense_audio_features(audio_path)

    # Release Demucs & MERT from VRAM before loading Transformer
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp.npz")
        np.savez(
            tmp,
            acoustic_dense=dense.acoustic_dense,
            acoustic_times_sec=dense.acoustic_times_sec,
            mert_dense=dense.mert_dense,
            mert_times_sec=dense.mert_times_sec,
            audio_duration_sec=np.array(dense.audio_duration_sec, dtype=np.float64),
        )
        tmp.replace(cache_path)

    return dense, time.perf_counter() - t0, False


def compute_chart_note_onset_alignment(
    note_times_ms: np.ndarray,
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    audio_offset_ms: int,
    tol_ms: float = 20.0,
) -> float:
    """Measure mean local-peak onset strength at generated note timestamps / overall mean."""
    if len(note_times_ms) == 0 or len(onset_env) == 0 or len(times_sec) < 2:
        return 0.0
    overall = float(np.mean(onset_env))
    if overall <= 1e-12:
        return 0.0
    t_audio = (note_times_ms + float(audio_offset_ms)) / 1000.0
    valid = (t_audio >= 0.0) & (t_audio <= float(times_sec[-1]))
    t_audio = t_audio[valid]
    if len(t_audio) == 0:
        return 0.0
    dt = float(np.median(np.diff(times_sec)))
    tol_frames = max(1, int(round((tol_ms / 1000.0) / max(dt, 1e-4))))
    idx = np.clip(np.searchsorted(times_sec, t_audio), 0, len(onset_env) - 1)
    n_env = len(onset_env)
    peaks = [float(onset_env[max(0, int(ix) - tol_frames) : min(n_env, int(ix) + tol_frames + 1)].max()) for ix in idx]
    return float(np.mean(peaks)) / overall


def compute_peak_nps(note_times_ms: np.ndarray, window_ms: float = 1000.0) -> float:
    """Compute peak notes-per-second inside any sliding `window_ms` interval."""
    if len(note_times_ms) == 0:
        return 0.0
    ts = np.sort(note_times_ms)
    j = 0
    best = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > window_ms:
            j += 1
        best = max(best, i - j + 1)
    return float(best) / (window_ms / 1000.0)


def main(argv=None) -> dict:
    report = generate(argv, chart_only=False)
    assert isinstance(report, dict)
    return report


def generate(argv, *, chart_only: bool) -> dict | AffChart:
    """Return original chart coordinates for editor jobs, or export a standalone review."""
    args = parse_args(argv)
    t_total0 = time.perf_counter()

    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    required = [args.checkpoint, args.rhythm_checkpoint]
    if args.sustain_plan is None:
        required.append(args.planner_checkpoint)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Shirabe-1 checkpoint: {path}")
    if not args.config.is_file():
        raise FileNotFoundError(f"Config not found: {args.config}")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fcfg = FeatureConfig.from_yaml_dict(cfg)
    device, amp_dtype = resolve_device_and_amp(args.device, args.precision)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    const_tag = f"{args.constant:.1f}".replace(".", "p")
    safe_stem = audio_path.stem.strip()
    model_tag = MODEL_NAME
    clip_tag = ""
    if args.clip_start_bar is not None:
        clip_tag = f"_bar{args.clip_start_bar}"
    elif args.clip_start_sec is not None:
        clip_tag = f"_sec{args.clip_start_sec:g}"
    if args.clip_bars is not None:
        clip_tag += f"_{args.clip_bars}bars"
    if args.retry_budget is not None:
        model_tag += f"_retry{args.retry_budget}_run{args.retry_min_run}"
    placement_seed = int(args.placement_seed) if args.placement_seed is not None else int(args.seed)
    plan_seed = int(args.sustain_plan_seed) if args.sustain_plan_seed is not None else placement_seed
    default_name = f"{safe_stem}_c{const_tag}_{model_tag}{clip_tag}_s{placement_seed}"
    if args.sustain_plan_seed is not None and args.sustain_plan_seed != placement_seed:
        default_name += f"_ps{plan_seed}"
    output_dir = args.output_dir if args.output_dir is not None else Path("outputs") / default_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 4] Input audio   : {audio_path}")
    print(f"[Stage 4] Target const  : {args.constant:.1f} | Checkpoint: {args.checkpoint}")
    print(f"[Stage 4] Output dir    : {output_dir} (chart: {args.diff_file})")
    print(f"[Stage 4] Device / AMP  : {device} / {amp_dtype}")

    # 1. Dense audio feature extraction (Demucs 4-stem + MERT-v1-95M)
    dense, feat_sec, from_cache = load_or_extract_dense_features(
        audio_path=audio_path,
        fcfg=fcfg,
        device=device,
        cache_path=args.cache_dense_features,
    )
    src_tag = "cache" if from_cache else "Demucs+MERT"
    print(
        f"[Stage 4] Audio features: {src_tag} done in {feat_sec:.2f}s | "
        f"duration={dense.audio_duration_sec:.2f}s | "
        f"acoustic={dense.acoustic_dense.shape}, mert={dense.mert_dense.shape}"
    )

    # 2. BPM, AudioOffset & active-audio boundary estimation (using sharp Demucs multi-stem onset envelope)
    t_tempo0 = time.perf_counter()
    onset_env, onset_times = onset_envelope_from_dense_features(dense)
    if args.no_trim_silence:
        active_audio_end_sec = dense.audio_duration_sec
    else:
        _, active_audio_end_sec, _ = detect_active_audio_bounds(audio_path)
    tempo_res = estimate_beat_grid(
        onset_env=onset_env,
        times_sec=onset_times,
        audio_duration_sec=dense.audio_duration_sec,
        tempo_mode=args.tempo_mode,
        manual_bpm=args.bpm,
        manual_offset_ms=args.offset,
        timing_aff_path=args.timing_aff,
        beats_per_bar=fcfg.beats_per_bar,
        active_audio_end_sec=active_audio_end_sec,
    )
    tempo_sec = time.perf_counter() - t_tempo0
    print(
        f"[Stage 4] BeatGrid      : mode={tempo_res.mode} | primary_bpm={tempo_res.primary_bpm:.2f} | "
        f"AudioOffset={tempo_res.audio_offset_ms}ms | active_end={tempo_res.active_audio_end_sec:.2f}s | "
        f"max_chart_ms={tempo_res.max_chart_ms} | bars={tempo_res.num_bars} | "
        f"segments={len(tempo_res.segments_summary)} | grid_onset_align={tempo_res.onset_alignment_ratio:.3f}x "
        f"({tempo_sec:.2f}s)"
    )
    for idx, seg in enumerate(tempo_res.segments_summary):
        print(
            f"           seg[{idx}]: {seg['start_ms']/1000.0:6.2f}s -> {seg['end_ms']/1000.0:6.2f}s | "
            f"BPM={seg['bpm']:6.2f} | start_beat={seg['start_beat']:.1f}"
        )

    # 3. Beat-aligned feature resampling
    aligned = align_dense_features(
        dense=dense,
        grid=tempo_res.grid,
        num_bars=tempo_res.num_bars,
        tick_shift=0,
        audio_offset_ms=tempo_res.audio_offset_ms,
        cfg=fcfg,
    )

    # 4. Load trained ShirabeModel & verify vocabulary exact match
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = build_tokenizer_from_yaml(cfg)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    vocab = WindowVocab.for_model_config(mcfg, tokenizer)
    force_struct_id = None
    if args.force_struct is not None:
        force_struct_id = vocab.token_to_id.get(args.force_struct)
        if force_struct_id not in vocab.struct_ids:
            raise ValueError(f"Invalid STRUCT token for checkpoint: {args.force_struct}")
    ckpt_vocab = ckpt.get("vocab_tokens")
    if ckpt_vocab is not None and list(ckpt_vocab) != vocab.id_to_token:
        raise ValueError("Checkpoint vocabulary does not match current WindowVocab!")

    if not (
        mcfg.whole_song and mcfg.enable_global_enc
        and mcfg.rhythm_conditioned and mcfg.sustain_conditioned
    ):
        raise ValueError("Expected a Shirabe whole-song placement checkpoint")
    soft_hints = mcfg.resolve_soft_hints(None)
    wcfg = WindowConfig(**ckpt["window_config"])
    planner_diag: dict[str, Any] | None = None
    planner_sha256: str | None = None
    if not np.isfinite(args.rhythm_density) or args.rhythm_density < 0:
        raise ValueError("Rhythm density must be finite and nonnegative")
    raw = run_rhythm_v3_raw(
        audio_path, args.constant, checkpoint=args.rhythm_checkpoint,
        density=args.rhythm_density, threshold=args.rhythm_threshold, device=str(device),
    )
    r8, r_avail, orig_hard, _, base_song = align_rhythm_raw_to_grid(
        raw,
        tempo_res.grid,
        tempo_res.audio_offset_ms,
        tempo_res.num_bars,
        tick_shift=0,
        duration_ms=dense.audio_duration_sec * 1000.0,
    )
    if args.fuse_onsets:
        if args.sustain_plan:
            raise ValueError("--fuse-onsets requires a fresh planner run")
        r8, orig_hard = fuse_audio_onsets(
            r8, r_avail, orig_hard, raw["threshold"], aligned.acoustic, aligned.mert, aligned.meta
        )
        np.savez_compressed(output_dir / "fused_grid.npz", aligned=r8, hard=orig_hard)
    raw_onset_scores = r8[:, 0].astype(np.float32)
    assert base_song.prediction is not None
    (output_dir / "plan.json").write_text(
        json.dumps(base_song.prediction.to_summary_dict(), indent=2, allow_nan=False), encoding="utf8"
    )
    grid_sig = hashlib.sha1(
        json.dumps(tempo_res.segments_summary, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    if args.sustain_plan is not None:
        if not args.sustain_plan.is_file():
            raise FileNotFoundError(f"Sustain plan file not found: {args.sustain_plan}")
        sustain_plan = SongSustainPlan.load(args.sustain_plan)
        if sustain_plan.num_ticks != tempo_res.num_bars * 96:
            raise ValueError(
                f"Loaded sustain plan ticks ({sustain_plan.num_ticks}) != audio bars*96 ({tempo_res.num_bars * 96})"
            )
        print(
            f"[Stage 4] SustainPlan   : loaded {args.sustain_plan} "
            f"(events={len(sustain_plan.events)}, other={len(sustain_plan.other_onsets)})"
        )
    else:
        t_pl0 = time.perf_counter()
        planner_sha256 = hashlib.sha256(args.planner_checkpoint.read_bytes()).hexdigest()
        p_ckpt = torch.load(args.planner_checkpoint, map_location="cpu", weights_only=True)
        pcfg = SustainPlannerConfig.from_dict(p_ckpt["model_config"])
        if pcfg.variant != "S2":
            raise ValueError("Expected a Shirabe S2 planner checkpoint")
        planner = SustainPlannerModel(pcfg).to(device).eval()
        planner.load_weights_from_checkpoint(p_ckpt, allow_missing_decoder=False)
        scfg = PlannerSamplingConfig(
            seed=plan_seed,
            greedy=bool(args.planner_greedy),
            start_temperature=args.planner_start_temp,
            start_top_p=args.planner_start_top_p,
            kind_temperature=args.planner_kind_temp,
            end_temperature=args.planner_end_temp,
            end_top_p=args.planner_end_top_p,
            stop_bias=args.planner_stop_bias,
            hold_bias=args.planner_hold_bias,
            refine_threshold=args.planner_refine_threshold,
            max_single_pass_bars=int(args.planner_max_single_pass_bars),
        )
        n_ticks = tempo_res.num_bars * 96
        sustain_plan, p_diag = sample_sustain_plan(
            planner,
            acoustic=aligned.acoustic[:n_ticks],
            mert=aligned.mert[: n_ticks // 2],
            meta=aligned.meta[:n_ticks],
            rhythm_8ch=r8,
            rhythm_avail=r_avail,
            orig_hard=orig_hard,
            constant=args.constant,
            grid=tempo_res.grid,
            tick_shift=0,
            song_id=safe_stem,
            grid_sig=grid_sig,
            rhythm_ref=hashlib.sha256(args.rhythm_checkpoint.read_bytes()).hexdigest()[:16],
            min_chart_ms=max(0, -tempo_res.audio_offset_ms),
            max_chart_ms=tempo_res.max_chart_ms,
            sampling_cfg=scfg,
            device=device,
        )
        planner_sec = time.perf_counter() - t_pl0
        planner_diag = {
            "num_events": p_diag["num_events"],
            "num_arcs": p_diag["num_arcs"],
            "num_holds": p_diag["num_holds"],
            "hit_max_events": p_diag["hit_max_events"],
            "num_chunks": p_diag["num_chunks"],
            "chunk_bars": p_diag["chunk_bars"],
            "plan_sec": round(planner_sec, 2),
        }
        chunk_note = f" chunks={p_diag['num_chunks']}" if p_diag["num_chunks"] > 1 else ""
        print(
            f"[Stage 4] SustainPlan   : sampled in {planner_sec:.2f}s (plan_seed={plan_seed}{chunk_note}) | "
            f"arcs={p_diag['num_arcs']}, holds={p_diag['num_holds']}, "
            f"other={len(sustain_plan.other_onsets)}"
        )
        del planner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    sustain_plan_path = output_dir / "sustain_plan.json"
    sustain_plan.save(sustain_plan_path)
    song = base_song.with_sustains(sustain_plan)
    model = ShirabeModel(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Resolve optional single-clip range (e.g. 16-bar focused section)
    clip_mode = (
        args.clip_bars is not None
        or args.clip_start_bar is not None
        or args.clip_start_sec is not None
    )
    clip_start_bar = 0
    clip_bars: int | None = None
    if clip_mode:
        clip_bars = int(args.clip_bars) if args.clip_bars is not None else int(wcfg.window_bars)
        if args.clip_start_bar is not None:
            clip_start_bar = max(0, min(int(args.clip_start_bar), max(0, tempo_res.num_bars - 1)))
        elif args.clip_start_sec is not None:
            target_chart_ms = max(0.0, float(args.clip_start_sec) * 1000.0 - float(tempo_res.audio_offset_ms))
            est_bar = int(round(tempo_res.grid.ms_to_beat(target_chart_ms) / float(fcfg.beats_per_bar)))
            clip_start_bar = max(0, min(est_bar, max(0, tempo_res.num_bars - 1)))
        clip_bars = min(clip_bars, max(1, tempo_res.num_bars - clip_start_bar))
        if sustain_plan is not None:
            # Expand clip bounds to nearest carry-free bar boundaries so no planned sustain is cut mid-span.
            lo_b = clip_start_bar
            hi_b = min(tempo_res.num_bars, clip_start_bar + clip_bars)
            while lo_b > 0 and any(e.start_tick < lo_b * 96 <= e.end_tick for e in sustain_plan.events):
                lo_b = max(0, lo_b - wcfg.window_bars)
            while hi_b < tempo_res.num_bars and any(e.start_tick < hi_b * 96 <= e.end_tick for e in sustain_plan.events):
                hi_b = min(tempo_res.num_bars, hi_b + wcfg.window_bars)
            if lo_b != clip_start_bar or hi_b != (clip_start_bar + clip_bars):
                print(
                    f"[Stage 4] ClipCarry  : expanded clip bars [{clip_start_bar}, {clip_start_bar + clip_bars}) "
                    f"-> carry-free [{lo_b}, {hi_b})"
                )
            clip_start_bar = lo_b
            clip_bars = hi_b - lo_b

    eff_max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else 0
    max_y = None if args.allow_y_over_1 else MAX_PLAYABLE_Y
    constraints = DecodingConstraintsConfig(
        max_y=max_y,
        max_hands=4 if args.allow_multifinger else 2,
        min_chart_ms=max(0, -tempo_res.audio_offset_ms),
        max_chart_ms=tempo_res.max_chart_ms,
    )
    print(
        f"[Stage 4] Decoding      : Constrained (syntax + exact_bars + physics + "
        f"max_hands={constraints.max_hands} + max_chart_ms={constraints.max_chart_ms}) | "
        f"{MODEL_NAME} whole-song | "
        f"temp={args.temperature} top_p={args.top_p} placement_seed={placement_seed}"
        + (
            f" plan_seed={plan_seed if args.sustain_plan is None else 'file'}"
            if sustain_plan is not None
            else ""
        )
    )
    if clip_mode:
        print(f"[Stage 4] Single-Clip   : bars [{clip_start_bar}, {clip_start_bar + int(clip_bars)}) ({clip_bars} bars)")

    # 5. Constrained autoregressive generation
    t_gen0 = time.perf_counter()
    full_tokens, gen_stats = generate_full_chart_tokens(
        model=model,
        vocab=vocab,
        wcfg=wcfg,
        acoustic_full=aligned.acoustic,
        mert_full=aligned.mert,
        meta_full=aligned.meta,
        grid=tempo_res.grid,
        num_bars=tempo_res.num_bars,
        chart_constant=args.constant,
        device=device,
        tick_shift=0,
        fallback_bpm=tempo_res.primary_bpm,
        max_new_tokens=eff_max_new_tokens,
        force_struct_id=force_struct_id,
        temperature=args.temperature,
        top_p=args.top_p,
        amp_dtype=amp_dtype,
        seed=placement_seed,
        constraints=constraints,
        song_plan=song,
        guidance=RhythmGuidanceConfig(lock_onsets=True) if song is not None else None,
        retry_budget=args.retry_budget,
        retry_min_run=args.retry_min_run,
        start_bar_offset=clip_start_bar,
        clip_bars=clip_bars,
        sustain_plan=sustain_plan,
        raw_onset_scores=raw_onset_scores,
        disable_local_echo=bool(args.disable_local_echo),
        dynamic_budget=(args.max_new_tokens is None),
        anti_snowball=(
            AntiSnowballConfig.decoupled_place_calibration(
                base_temperature=float(args.temperature),
                place_temp=float(args.place_temp),
                arc_geom_temp=float(args.place_temp),
                long_echo_min_lag=max(16, int(mcfg.echo_min_lag_bars)),
                enable_lag1_penalties=bool(args.anti_snowball),
            )
            if (args.place_temp is not None and float(args.place_temp) > 0.0)
            else (
                AntiSnowballConfig(
                    enabled=True,
                    base_temperature=float(args.temperature),
                    long_echo_min_lag=max(16, int(mcfg.echo_min_lag_bars)),
                )
                if args.anti_snowball
                else None
            )
        ),
    )
    gen_sec = time.perf_counter() - t_gen0

    # 6. Decode tokens -> CleanChart -> AffChart -> strict roundtrip parse & Arcade Alpha validation
    diag = decode_tokens_with_diagnostics(
        full_tokens,
        vocab=vocab,
        grid=tempo_res.grid,
        tick_shift=0,
        audio_offset=tempo_res.audio_offset_ms,
        bar_offset=clip_start_bar,
    )
    clean_chart = diag.chart
    pseudo3_cfg = PseudoThreeHandPostprocessConfig(
        enabled=args.pseudo3_postprocess, short_mode=args.pseudo3_short_mode,
    )
    span_plan: SongSustainPlan | None = None
    sustain_bindings: dict[str, int] | None = gen_stats.get("sustain_bindings")
    if sustain_plan is not None:
        eff_bars_count = int(clip_bars) if clip_mode and clip_bars is not None else tempo_res.num_bars
        lo_t = clip_start_bar * 96
        hi_t = (clip_start_bar + eff_bars_count) * 96
        span_plan = SongSustainPlan(
            song_id=sustain_plan.song_id,
            grid_sig=sustain_plan.grid_sig,
            constant=sustain_plan.constant,
            num_ticks=sustain_plan.num_ticks,
            events=tuple(e for e in sustain_plan.events if lo_t <= e.start_tick and e.end_tick < hi_t),
            other_onsets=tuple(t for t in sustain_plan.other_onsets if lo_t <= t < hi_t),
            invalid=(),
            rhythm_ref=sustain_plan.rhythm_ref,
            seed=sustain_plan.seed,
            sampling=sustain_plan.sampling,
        )
    clean_chart, post = postprocess_pseudo_three_hands(
        clean_chart,
        tempo_res.grid,
        pseudo3_cfg,
        sustain_plan=span_plan,
        bindings=sustain_bindings,
        tick_shift=0,
    )
    if span_plan is not None:
        check_sustains(
            clean_chart,
            tempo_res.grid,
            span_plan,
            sustain_bindings,
            tick_shift=0,
        )
    print(f"[Stage 4] Pseudo3: enabled={pseudo3_cfg.enabled} mode={pseudo3_cfg.short_mode} "
          f"arc/hold={post.arc_pseudo3_found}/{post.hold_pseudo3_found} "
          f"trimmed={post.arcs_trimmed}/{post.holds_trimmed} "
          f"downgraded={post.arcs_downgraded_to_arctap}/{post.holds_downgraded_to_tap} "
          f"halved={post.arcs_halved}/{post.holds_halved} "
          f"blocked={post.arcs_downgrade_blocked_halved}/{post.holds_downgrade_blocked_halved} "
          f"unchanged={post.arcs_unchanged}/{post.holds_unchanged}")
    aff_chart = clean_chart_to_aff(
        clean_chart,
        tempo_res.grid,
        merge_stationary_arcs=True,
        add_lead_in_traces=not args.no_lead_in_traces,
        split_cross_timing=True,
        max_chart_ms=tempo_res.max_chart_ms,
    )

    if chart_only:
        if (diag.has_integrity_failure or gen_stats.get("budget_truncated_windows", 0)
                or gen_stats["exact_bar_windows"] != gen_stats["total_windows"]):
            raise ValueError(f"Incomplete editor decode: {gen_stats}")
        return parse_aff_text(serialize_aff(aff_chart))

    clip = None
    if clip_mode:
        assert clip_bars is not None
        clip = ClipWindow.from_grid(tempo_res.grid, clip_start_bar, clip_bars,
                                    aff_chart.audio_offset, dense.audio_duration_sec,
                                    beats_per_bar=fcfg.beats_per_bar)
    shift_ms = clip.shift_ms if clip else 0
    clip_audio_start_sec = clip.audio_start_sec if clip else None
    clip_audio_end_sec = clip.audio_end_sec if clip else None
    aff_out_path = output_dir / "2.aff"
    ogg_path = output_dir / "base.ogg"
    reparsed_aff, val_report, ogg_status = ReviewExporter().write(output_dir, aff_chart, audio_path, clip, max_y=max_y)
    audio_duration_ms = (clip.duration_ms if clip else dense.audio_duration_sec * 1000.0)
    print(f"[Stage 4] Exported audio: {ogg_path} ({ogg_status})")

    # 7. Compute musical & playability report (including true max object end timestamp)
    onsets_ms = extract_unique_onsets_ms(clean_chart)
    note_objects = count_playable_note_objects(clean_chart)
    all_end_times = (
        [t.time for t in reparsed_aff.taps]
        + [h.end for h in reparsed_aff.holds]
        + [a.end for a in reparsed_aff.arcs if (not a.is_skyline) or a.arctaps]
        + [at for a in reparsed_aff.arcs if a.is_skyline for at in a.arctaps]
    )
    last_object_end_ms = int(max(all_end_times)) if all_end_times else None
    last_object_audio_end_ms = (
        int(last_object_end_ms + reparsed_aff.audio_offset) if last_object_end_ms is not None else None
    )
    eff_dur_sec = (
        max(1.0, (clip_audio_end_sec - clip_audio_start_sec))
        if (clip_audio_start_sec is not None and clip_audio_end_sec is not None)
        else max(1.0, tempo_res.active_audio_end_sec)
    )
    mean_nps = note_objects / eff_dur_sec
    peak_nps = compute_peak_nps(onsets_ms, window_ms=1000.0)
    note_onset_align = compute_chart_note_onset_alignment(
        note_times_ms=onsets_ms,
        onset_env=onset_env,
        times_sec=onset_times,
        audio_offset_ms=tempo_res.audio_offset_ms,
        tol_ms=20.0,
    )
    total_sec = time.perf_counter() - t_total0

    (output_dir / "tokens.json").write_text(json.dumps(full_tokens), encoding="utf8")
    strict = None
    if song is not None:
        points = song.window(clip_start_bar, clip_bars or tempo_res.num_bars).plan.onsets
        ticks = {(p.bar - clip_start_bar) * 96 + p.pos for p in points}
        ms = {p.time_ms for p in points}
        actual = onset_ticks(full_tokens, vocab)
        final = set(map(int, extract_unique_onsets_ms(clean_aff(reparsed_aff)) + shift_ms))
        strict = dict(planned=len(ticks), tick_missing=sorted(ticks - actual), tick_extra=sorted(actual - ticks),
                      aff_missing=sorted(ms - final), aff_extra=sorted(final - ms),
                      checkpoint=str(args.rhythm_checkpoint), density=args.rhythm_density,
                      rhythm_sha256=hashlib.sha256(args.rhythm_checkpoint.read_bytes()).hexdigest(),
                      plan_sha256=hashlib.sha256(song.hard.tobytes()).hexdigest())
    sustain_report = None
    if span_plan is not None and sustain_plan_path is not None:
        full_reparsed = parse_aff_text(serialize_aff(aff_chart), source="full_sustain")
        sustain_metrics = analyze_sustains(
            full_reparsed,
            tempo_res.grid,
            plan=span_plan,
            bindings=sustain_bindings,
            tick_shift=0,
        )
        sustain_report = {
            "sustain_plan_path": str(sustain_plan_path),
            "sustain_plan_sha256": hashlib.sha256(sustain_plan_path.read_bytes()).hexdigest(),
            "sustain_plan_seed": plan_seed if args.sustain_plan is None else None,
            "placement_seed": placement_seed,
            "planner_checkpoint": str(args.planner_checkpoint) if args.sustain_plan is None else None,
            "planner_sha256": planner_sha256,
            "planner_diag": planner_diag,
            "metrics": sustain_metrics,
        }
    report: dict[str, Any] = {
        "max_y": max_y,
        "postprocess": {**asdict(pseudo3_cfg), **asdict(post)},
        "strict": strict,
        "sustain": sustain_report,
        "fuse_onsets": args.fuse_onsets,
        "rhythm_conditioned": mcfg.rhythm_conditioned,
        "sustain_conditioned": mcfg.sustain_conditioned,
        "soft_hints": soft_hints,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "audio_path": str(audio_path),
        "model": MODEL_NAME,
        "checkpoint": str(args.checkpoint),
        "aff_path": str(aff_out_path),
        "ogg_path": str(ogg_path),
        "ogg_export": ogg_status,
        "export_audio_offset_ms": reparsed_aff.audio_offset,
        "target_constant": float(args.constant),
        "clip": (
            {
                "enabled": True,
                "start_bar": clip_start_bar,
                "clip_bars": clip_bars,
                "keep_full_timeline": False,
                "audio_start_sec": round(clip_audio_start_sec, 3) if clip_audio_start_sec is not None else None,
                "audio_end_sec": round(clip_audio_end_sec, 3) if clip_audio_end_sec is not None else None,
            }
            if clip_mode
            else {"enabled": False}
        ),
        "decoding": {
            "constrained": True,
            "constraints": asdict(constraints) if constraints is not None else None,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "seed": placement_seed,
            "sustain_plan_seed": plan_seed if (sustain_plan is not None and args.sustain_plan is None) else None,
            "max_new_tokens": eff_max_new_tokens,
            "retry_budget": args.retry_budget,
            "retry_min_run": args.retry_min_run,
            **gen_stats,
            "exact_bar_window_rate": gen_stats["exact_bar_windows"] / max(1, gen_stats["total_windows"]),
            "syntax_errors": diag.syntax_errors,
            "incomplete_arg_errors": diag.incomplete_arg_errors,
            "unclosed_holds": list(diag.unclosed_holds),
            "unclosed_arcs": list(diag.unclosed_arcs),
            "unmoved_arcs": list(diag.unmoved_arcs),
            "has_integrity_failure": bool(
                diag.has_integrity_failure or gen_stats.get("budget_truncated_windows", 0) > 0
            ),
        },
        "tempo": {
            "mode": tempo_res.mode,
            "primary_bpm": tempo_res.primary_bpm,
            "audio_offset_ms": tempo_res.audio_offset_ms,
            "num_bars": tempo_res.num_bars,
            "audio_duration_sec": round(tempo_res.audio_duration_sec, 3),
            "active_audio_end_sec": round(tempo_res.active_audio_end_sec, 3),
            "max_chart_ms": int(tempo_res.max_chart_ms),
            "grid_onset_alignment_ratio": round(tempo_res.onset_alignment_ratio, 4),
            "segments": tempo_res.segments_summary,
        },
        "chart_stats": {
            "taps": len(clean_chart.taps),
            "holds": len(clean_chart.holds),
            "arctaps": len(clean_chart.arctaps),
            "arc_segments": len(clean_chart.arc_segments),
            "playable_note_objects": note_objects,
            "unique_onsets": int(len(onsets_ms)),
            "mean_nps": round(mean_nps, 3),
            "peak_1s_onset_nps": round(peak_nps, 3),
            "note_onset_alignment_ratio": round(note_onset_align, 4),
            "first_note_ms": int(onsets_ms[0]) - shift_ms if len(onsets_ms) else None,
            "last_note_ms": int(onsets_ms[-1]) - shift_ms if len(onsets_ms) else None,
            "last_object_end_ms": last_object_end_ms,
            "last_object_audio_end_ms": last_object_audio_end_ms,
        },
        "validation": {
            "reparse_ok": True,
            "error_count": val_report.error_count,
            "warning_count": val_report.warning_count,
            "fault_counts": val_report.counts,
            "max_simultaneous_hands": val_report.max_simultaneous_hands,
            "three_hand_events": val_report.three_hand_events,
            "sample_faults": [
                {"kind": f.kind, "severity": f.severity, "time_ms": f.time_ms, "detail": f.detail}
                for f in val_report.faults[:10]
            ],
        },
        "timing_sec": {
            "features": round(feat_sec, 2),
            "tempo": round(tempo_sec, 2),
            "generation": round(gen_sec, 2),
            "total": round(total_sec, 2),
        },
    }

    if song is not None:
        print(f"[Stage 4] Budget        : {gen_stats['budget_retry_windows']} retried, "
              f"{gen_stats['budget_hit_windows']} at limit, "
              f"{gen_stats['budget_forced_tap_count']} forced Taps in final output")
    report_path = output_dir / f"{aff_out_path.stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Stage 4] Generated     : {gen_stats['num_tokens']} tokens across {gen_stats['total_windows']} windows "
        f"({gen_stats['exact_bar_windows']}/{gen_stats['total_windows']} exact bars, "
        f"syntax_errors={diag.syntax_errors}) in {gen_sec:.2f}s"
    )
    print(
        f"[Stage 4] Chart stats   : taps={len(clean_chart.taps)}, holds={len(clean_chart.holds)}, "
        f"arctaps={len(clean_chart.arctaps)}, arc_segs={len(clean_chart.arc_segments)} | "
        f"NPS={mean_nps:.2f} (peak={peak_nps:.1f}) | note_onset_align={note_onset_align:.3f}x | "
        f"last_end={last_object_end_ms}ms (aud={last_object_audio_end_ms}ms / {audio_duration_ms:.0f}ms)"
    )
    print(
        f"[Stage 4] Validation    : errors={val_report.error_count} | warnings={val_report.warning_count} | "
        f"max_hands={val_report.max_simultaneous_hands} | 3-hand_events={val_report.three_hand_events} | "
        f"faults={val_report.counts}"
    )
    if strict and (any(strict[k] for k in ("tick_missing", "tick_extra", "aff_missing", "aff_extra"))
                   or report["decoding"]["has_integrity_failure"] or val_report.error_count
                   or (not args.allow_multifinger and val_report.three_hand_events)
                   or gen_stats["exact_bar_windows"] != gen_stats["total_windows"]):
        raise RuntimeError(f"Strict generation failed validation, see {report_path}: {strict}")
    print(f"[Stage 4] Done ({total_sec:.2f}s) -> {aff_out_path} (report: {report_path})")
    return report


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
