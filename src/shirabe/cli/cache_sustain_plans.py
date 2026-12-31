"""Offline cache of Sustain Planner V1/V2 predicted SongSustainPlans for Phase 3 adaptation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch
from tqdm import tqdm

from shirabe.rhythm_plan import fuse_audio_onsets
from shirabe.beat_grid import BeatGrid
from shirabe.sustain_plan import SongSustainPlan
from shirabe.sustain_planner import (
    PlannerSamplingConfig,
    SustainPlannerConfig,
    SustainPlannerModel,
    sample_sustain_plan,
)
from scripts.train_sustain_planner import load_planner_charts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache predicted SongSustainPlans across corpus splits.")
    parser.add_argument("--fuse-onsets", action="store_true", help="Fuse high-similarity bars on the 96-tick grid")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v4_planner_m3_joint/best.pt"))
    parser.add_argument("--out-dir", type=Path, help="Defaults to predicted_plans (S2) or predicted_plans_base")
    parser.add_argument("--splits", type=str, default="train,val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-temp", type=float, default=0.85)
    parser.add_argument("--start-top-p", type=float, default=0.90)
    parser.add_argument("--kind-temp", type=float, default=0.80)
    parser.add_argument("--end-temp", type=float, default=0.85)
    parser.add_argument("--end-top-p", type=float, default=0.90)
    parser.add_argument("--stop-bias", type=float, default=0.0)
    parser.add_argument("--hold-bias", type=float, default=0.0)
    parser.add_argument("--refine-threshold", type=float, default=0.50)
    parser.add_argument("--max-pct-over-5ms", type=float, default=5.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--sustain-dir", type=Path, default=Path("data/processed/sustain"))
    parser.add_argument("--rhythm-cache-dir", type=Path, default=Path("data/processed/rhythm_v3"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mcfg = SustainPlannerConfig.from_dict(ckpt["model_config"])
    is_v2 = mcfg.variant != "v1"
    if args.fuse_onsets and args.out_dir is None:
        raise ValueError("Use a separate --out-dir for fused plans")
    if args.out_dir is None:
        args.out_dir = args.processed_dir / ("predicted_plans" if is_v2 else "predicted_plans_base")
    model = SustainPlannerModel(mcfg).to(dev).eval()
    model.load_weights_from_checkpoint(ckpt, allow_missing_decoder=False)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    charts = load_planner_charts(
        args.processed_dir / "manifest.jsonl",
        args.features_dir / "feature_index.json",
        args.features_dir,
        args.sustain_dir,
        args.rhythm_cache_dir,
        splits,
        max_pct_over_5ms=args.max_pct_over_5ms,
        load_other_chord=False,
        limit=args.limit,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scfg = PlannerSamplingConfig(
        seed=int(args.seed),
        greedy=False,
        start_temperature=args.start_temp,
        start_top_p=args.start_top_p,
        kind_temperature=args.kind_temp,
        end_temperature=args.end_temp,
        end_top_p=args.end_top_p,
        stop_bias=args.stop_bias,
        hold_bias=args.hold_bias,
        refine_threshold=args.refine_threshold,
    )

    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if is_v2:
        # Write before the first chart so interrupted runs can resume without mixing weights or seeds.
        signature = {"checkpoint_sha256": sha, "sampling": asdict(scfg)}
        if args.fuse_onsets:
            signature["fusion"] = "grid96-v1"
        signature_path = args.out_dir / "planner_signature.json"
        if signature_path.exists():
            if json.loads(signature_path.read_text(encoding="utf-8")) != signature:
                raise ValueError(f"Planner weights or sampling parameters changed. Use a separate --out-dir: {args.out_dir}")
        elif any(args.out_dir.glob("*.plan.json")):
            raise ValueError(f"Existing plans have no V2 signature: {args.out_dir}")
        else:
            signature_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    t0 = time.perf_counter()
    generated = 0
    skipped = 0
    total_arcs = 0
    total_holds = 0
    for ch in tqdm(charts, desc="Caching P2 plans"):
        out_path = args.out_dir / f"{ch.chart_key}.plan.json"
        if not args.overwrite and out_path.is_file() and out_path.stat().st_size > 0:
            if is_v2:
                cached = SongSustainPlan.load(out_path)
                if cached.grid_sig != ch.grid_sig or cached.num_ticks != ch.num_bars * 96:
                    raise ValueError(f"Cached plan grid mismatch: {out_path}")
                total_arcs += sum(e.kind == "arc" for e in cached.events)
                total_holds += sum(e.kind == "hold" for e in cached.events)
            skipped += 1
            continue
        gt_plan = SongSustainPlan.load(ch.plan_path)
        n = gt_plan.num_ticks
        with safe_open(str(ch.feature_path), framework="numpy") as f:
            ac = f.get_tensor("acoustic")[:n]
            me = f.get_tensor("mert")[: n // 2]
            mt = f.get_tensor("meta")[:n]
        with np.load(ch.rhythm_cache_path, allow_pickle=False) as rd:
            r8 = rd["aligned"][:n]
            ra = rd["available"][:n]
            oh = rd["hard"][:n]
            if args.fuse_onsets:
                r8, oh = fuse_audio_onsets(r8, ra, oh, float(rd["threshold"]), ac, me, mt, gt_plan.invalid)
        grid = BeatGrid.from_segments_dicts(ch.grid_segments)
        pred_plan, diag = sample_sustain_plan(
            model,
            acoustic=ac,
            mert=me,
            meta=mt,
            rhythm_8ch=r8,
            rhythm_avail=ra,
            orig_hard=oh,
            constant=ch.chart_constant,
            grid=grid,
            tick_shift=ch.tick_shift,
            song_id=ch.song_id,
            grid_sig=gt_plan.grid_sig,
            rhythm_ref=gt_plan.rhythm_ref,
            invalid=gt_plan.invalid,
            min_chart_ms=max(0, -ch.audio_offset),
            max_chart_ms=int(round(ch.audio_duration_sec * 1000)) - ch.audio_offset if is_v2 else None,
            sampling_cfg=scfg,
            device=dev,
        )
        if is_v2 and diag["hit_max_events"]:
            raise RuntimeError(f"Truncated V2 plan: {ch.chart_key}, seed={scfg.seed}")
        tmp_path = out_path.with_suffix(".tmp")
        pred_plan.save(tmp_path)
        tmp_path.replace(out_path)
        generated += 1
        total_arcs += int(diag["num_arcs"])
        total_holds += int(diag["num_holds"])

    meta = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha,
        "variant": mcfg.variant,
        "splits": splits,
        "sampling": scfg.summary_str(),
        "seed": int(args.seed),
        "total_charts": len(charts),
        "generated": generated,
        "skipped": skipped,
        "total_arcs": total_arcs,
        "total_holds": total_holds,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "cache_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
