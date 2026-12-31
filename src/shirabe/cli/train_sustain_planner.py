"""Train Sustain Planner V1 (M2/M3) and V2 (S0-FT/S1/S2/S3, optional joint adaptation).

Supports:
  - Stage M2 (P1): MultiScaleSongEncoder + per-tick occupancy/boundary heads + OnsetRefinementModule
    (interval decoder disabled; trains on Oracle intervals + frozen Rhythm V3 8-channel cache).
  - Stage M3 (P2): Warm-starts from M2 best.pt, enables autoregressive interval decoder
    (`start_tick/STOP -> kind -> end_tick`), and trains jointly with length-bucketed batching.
  - Fixed-budget ablation `P-Arc` (`arc_only: true`) vs `P-Joint` (`arc_only: false`).
  - Full-constant pretraining (30 ep, lr 2e-4 -> 2e-5) and target-constant fine-tuning
    (10 ep, lr 3e-5 -> 3e-6, 55% / 20% / 15% / 10% tier sampling).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterator

import numpy as np
from safetensors import safe_open
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
import yaml

from shirabe.audio_features import ACOUSTIC_DIM, MERT_DIM, META_DIM
from shirabe.audio_ssm import MACRO_SUMMARY_DIM
from shirabe.beat_grid import BeatGrid
from shirabe.dataset import ThreadedBatchLoader, WindowVocab
from shirabe.sustain_plan import SongSustainPlan
from shirabe.sustain_planner import (
    PLAN_REFINE_CORE_DIM,
    SLOT_STATE_DIM,
    PlannerLossConfig,
    PlannerSamplingConfig,
    SustainPlannerConfig,
    SustainPlannerModel,
    build_teacher_forcing_targets,
    compute_bpm_and_hold_min_ticks,
    compute_planner_loss,
    evaluate_plan_against_gt,
    planner_audio_structure,
    sample_sustain_plan,
)

_START_PREFIXES = ("TAP_", "ARCTAP", "HOLD_START_", "ARC_START_")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    p = precision.lower()
    if p == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but current CUDA device does not support bfloat16")
        return torch.bfloat16
    if p == "fp16":
        return torch.float16
    if p == "fp32":
        return None
    raise ValueError(f"Unsupported precision: {precision!r}")


def _extract_start_counts_from_tokens(token_ids: np.ndarray, vocab: WindowVocab, num_ticks: int) -> np.ndarray:
    """Count total new-onset start tokens per tick in basic-action tokens."""
    positions = np.full(vocab.vocab_size, -1, dtype=np.int32)
    positions[vocab.token_to_id["POS_0"] : vocab.token_to_id["POS_0"] + 96] = np.arange(96)
    starts = np.array([name.startswith(_START_PREFIXES) for name in vocab.id_to_token])
    bars = (token_ids == vocab.bar_id).cumsum() - 1
    pos = positions[token_ids]
    last = np.maximum.accumulate(np.where(pos >= 0, np.arange(len(pos)) + 1, 0))
    ticks = np.r_[-1, bars * 96 + pos][last[starts[token_ids]]]
    ticks = ticks[(ticks >= 0) & (ticks < num_ticks)]
    return np.bincount(ticks, minlength=num_ticks).astype(np.int8)


@dataclass
class PlannerChartMeta:
    chart_key: str
    song_id: str
    diff_class: int
    split: str
    chart_constant: float
    num_bars: int
    tick_shift: int
    audio_offset: int
    grid_sig: str
    grid_segments: list[dict[str, float]]
    feature_path: Path
    plan_path: Path
    rhythm_cache_path: Path
    other_chord_ticks: tuple[int, ...] = ()
    audio_duration_sec: float | None = None


def load_planner_charts(
    manifest_path: Path,
    feature_index_path: Path,
    features_dir: Path,
    sustain_dir: Path,
    rhythm_cache_dir: Path,
    splits: list[str],
    *,
    max_pct_over_5ms: float | None = 5.0,
    min_constant: float | None = None,
    max_constant: float | None = None,
    max_bars: int | None = None,
    load_other_chord: bool = True,
    limit: int | None = None,
) -> list[PlannerChartMeta]:
    feat_index = json.loads(feature_index_path.read_text(encoding="utf-8"))
    split_set = set(splits)
    items: list[PlannerChartMeta] = []

    vocab = WindowVocab() if load_other_chord else None
    tokens_path = sustain_dir / "tokens.npz"
    tokens_npz = np.load(tokens_path) if (load_other_chord and tokens_path.is_file()) else None
    try:
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if limit is not None and len(items) >= limit:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["split"] not in split_set:
                continue
            if rec.get("chart_constant") is None:
                continue
            c = float(rec["chart_constant"])
            if min_constant is not None and c < min_constant - 1e-6:
                continue
            if max_constant is not None and c > max_constant + 1e-6:
                continue
            if max_pct_over_5ms is not None and float(rec.get("pct_over_5ms", 0.0)) > max_pct_over_5ms:
                continue

            key = f"{rec['song_id']}_{rec['diff_class']}"
            finfo = feat_index.get(key)
            if not finfo or not finfo.get("feature_file") or not int(finfo.get("num_bars", 0)):
                continue
            num_bars = int(finfo["num_bars"])
            if max_bars is not None and num_bars > max_bars:
                continue

            feat_path = features_dir / finfo["feature_file"]
            plan_path = sustain_dir / f"{key}.plan.json"
            rc_path = rhythm_cache_dir / f"{key}.npz"
            if not feat_path.is_file():
                raise FileNotFoundError(f"Missing feature file for {key}: {feat_path}")
            if not plan_path.is_file():
                raise FileNotFoundError(f"Missing sustain plan for {key}: {plan_path}")
            if not rc_path.is_file():
                raise FileNotFoundError(f"Missing Rhythm V3 8-channel cache for {key}: {rc_path}")

            chord_ticks: tuple[int, ...] = ()
            if tokens_npz is not None and vocab is not None and key in tokens_npz:
                n_ticks = num_bars * 96
                plan = SongSustainPlan.load(plan_path)
                view = plan.window(0, n_ticks)
                total_starts = _extract_start_counts_from_tokens(tokens_npz[key], vocab, n_ticks)
                plan_heads = view.S_arc + view.S_hold
                other_starts = total_starts.astype(np.int16) - plan_heads.astype(np.int16)
                chord_ticks = tuple(int(t) for t in np.flatnonzero(other_starts >= 2))

            items.append(
                PlannerChartMeta(
                    chart_key=key,
                    song_id=str(rec["song_id"]),
                    diff_class=int(rec["diff_class"]),
                    split=str(rec["split"]),
                    chart_constant=c,
                    num_bars=num_bars,
                    tick_shift=int(finfo["tick_shift"]),
                    audio_offset=int(finfo["audio_offset"]),
                    grid_sig=str(finfo["grid_sig"]),
                    grid_segments=list(finfo["grid_segments"]),
                    feature_path=feat_path,
                    plan_path=plan_path,
                    rhythm_cache_path=rc_path,
                    other_chord_ticks=chord_ticks,
                    audio_duration_sec=float(finfo["audio_duration_sec"]),
                )
            )
    finally:
        if tokens_npz is not None:
            tokens_npz.close()

    if not items:
        raise RuntimeError(f"No planner charts loaded for splits={splits}")
    return items


def compute_chart_sampling_weights(
    charts: list[PlannerChartMeta],
    *,
    tier_ratios: list[dict[str, float]] | None = None,
    max_song_weight_ratio: float = 3.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute per-chart sampling probabilities with exact constant-tier ratios and song exposure capping.

    When `tier_ratios` is supplied (e.g. target-constant FT: 55% / 20% / 15% / 10%), each tier's
    total weight equals its exact target ratio, with per-song inverse-sqrt smoothing inside each tier.
    When `tier_ratios` is None (full-constant pretraining), balances across songs gently so songs
    with 4 difficulties do not dominate 1-difficulty songs.
    """
    n = len(charts)
    song_counts = Counter(ch.song_id for ch in charts)
    base_song_w = np.asarray([1.0 / math.sqrt(song_counts[ch.song_id]) for ch in charts], dtype=np.float64)

    if not tier_ratios:
        weights = base_song_w
        tier_report = {"mode": "uniform_with_song_balance", "charts": n, "unique_songs": len(song_counts)}
    else:
        weights = np.zeros(n, dtype=np.float64)
        assigned = np.zeros(n, dtype=bool)
        tier_members: list[tuple[str, float, list[int]]] = []
        for r in tier_ratios:
            lo = float(r.get("min", -1e9))
            hi = float(r.get("max", 1e9))
            ratio = float(r["ratio"])
            label = str(r.get("name", f"[{lo},{hi}]"))
            members = [
                i for i, ch in enumerate(charts)
                if not assigned[i] and (lo - 1e-6 <= ch.chart_constant <= hi + 1e-6)
            ]
            for i in members:
                assigned[i] = True
            if members and ratio > 0:
                tier_members.append((label, ratio, members))
        if not bool(assigned.all()):
            unassigned = [charts[i].chart_key for i in np.flatnonzero(~assigned)[:5]]
            raise ValueError(f"Charts did not match any tier_sampling_ratios rule: {unassigned}")

        ratio_sum = sum(r for _, r, _ in tier_members)
        if ratio_sum <= 0:
            raise ValueError("Sum of active tier_sampling_ratios must be positive")
        tier_report = {"mode": "tier_ratios", "tiers": {}}
        for label, ratio, members in tier_members:
            norm_ratio = ratio / ratio_sum
            sub_song_cnt = Counter(charts[i].song_id for i in members)
            sub_w = np.asarray([1.0 / math.sqrt(sub_song_cnt[charts[i].song_id]) for i in members], dtype=np.float64)
            sub_w = sub_w / sub_w.sum() * norm_ratio
            for i, w in zip(members, sub_w):
                weights[i] = w
            tier_report["tiers"][label] = {"charts": len(members), "prob": round(norm_ratio, 4)}

    # Cap song-level exposure ratio relative to the median song weight
    if max_song_weight_ratio > 0:
        song_totals: dict[str, float] = {}
        for ch, w in zip(charts, weights):
            song_totals[ch.song_id] = song_totals.get(ch.song_id, 0.0) + float(w)
        med = float(np.median(list(song_totals.values())))
        cap = med * float(max_song_weight_ratio)
        for i, ch in enumerate(charts):
            tot = song_totals[ch.song_id]
            if tot > cap > 0:
                weights[i] *= cap / tot

    weights = weights / weights.sum()
    return weights, tier_report


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Epoch-level weighted or shuffled sampler that groups similar-length songs into batches.

    Minimizes whole-song padding overhead while keeping batch ordering randomized each epoch.
    Supports `max_batch_bars` so rare 250-284 bar charts automatically form smaller micro-batches
    to avoid GPU OOM without truncating audio.
    """

    def __init__(
        self,
        lengths_bars: list[int],
        batch_size: int,
        *,
        sample_weights: np.ndarray | None = None,
        epoch_samples: int | None = None,
        max_batch_bars: int | None = None,
        jitter_bars: float = 12.0,
        seed: int = 42,
        shuffle: bool = True,
    ):
        self.lengths = np.asarray(lengths_bars, dtype=np.int64)
        self.batch_size = max(1, int(batch_size))
        self.sample_weights = sample_weights
        self.epoch_samples = int(epoch_samples) if epoch_samples is not None else len(lengths_bars)
        self.max_batch_bars = int(max_batch_bars) if max_batch_bars else None
        self.jitter_bars = float(jitter_bars)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable").tolist()
        else:
            if self.sample_weights is not None:
                chosen = rng.choice(
                    len(self.lengths), size=self.epoch_samples, replace=True, p=self.sample_weights
                )
            else:
                chosen = rng.permutation(len(self.lengths))
            # Sort by jittered length so nearby-length songs share a batch without deterministic pairing
            noisy_len = self.lengths[chosen].astype(np.float64) + rng.uniform(
                -self.jitter_bars, self.jitter_bars, size=len(chosen)
            )
            order = chosen[np.argsort(noisy_len, kind="stable")].tolist()

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx in order:
            l_i = int(self.lengths[idx])
            next_max = max(cur_max, l_i)
            exceeds_bars = (
                self.max_batch_bars is not None
                and cur
                and next_max * (len(cur) + 1) > self.max_batch_bars
            )
            if len(cur) >= self.batch_size or exceeds_bars:
                batches.append(cur)
                cur = [idx]
                cur_max = l_i
            else:
                cur.append(idx)
                cur_max = next_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        # Exact count for current epoch
        return len(self._build_batches())


def crop_planner_plan(plan: SongSustainPlan, rng: np.random.Generator) -> tuple[SongSustainPlan, int]:
    """Sample a 64–144 bar sub-song, keeping closed interval endpoints and FSM targets intact."""
    bars = plan.num_ticks // 96
    if bars <= 64:
        return plan, 0
    safe = np.ones(bars + 1, dtype=bool)
    for e in plan.events:
        safe[e.start_tick // 96 + 1 : e.end_tick // 96 + 1] = False
    cuts = np.flatnonzero(safe)
    widths = cuts[None, :] - cuts[:, None]
    left, right = np.nonzero((widths >= 64) & (widths <= 144) & (widths < bars))
    if not len(left):
        return plan, 0  # No shorter window can preserve the complete boundary events.
    i = rng.integers(len(left))
    lo, hi = int(cuts[left[i]]) * 96, int(cuts[right[i]]) * 96
    return replace(
        plan, num_ticks=hi - lo,
        events=tuple(replace(e, start_tick=e.start_tick - lo, end_tick=e.end_tick - lo)
                     for e in plan.events if lo <= e.start_tick < hi),
        other_onsets=tuple(t - lo for t in plan.other_onsets if lo <= t < hi),
        invalid=tuple((max(a, lo) - lo, min(b, hi) - lo) for a, b in plan.invalid if a < hi and b > lo),
    ), lo


class PlannerRAMCache:
    """In-memory shared cache for audio features (native fp16), rhythm cache, plans, hold_min, and full-song SSM.

    Eliminates per-epoch disk I/O and redundant uncropped SSM computation while fitting comfortably in 32 GB RAM
    (~7.5 GB fp16 audio + ~0.6 GB rhythm + ~0.2 GB SSM). Safe for multi-threaded prefetching in a single process.
    """

    def __init__(
        self,
        charts: list[PlannerChartMeta],
        *,
        use_ssm: bool = False,
        num_workers: int = 6,
    ):
        t0 = time.perf_counter()
        n_thr = max(2, min(8, int(num_workers) if num_workers > 0 else 4))
        self.features: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.plans: dict[str, SongSustainPlan] = {}
        self.targets: dict[tuple[str, bool, bool], dict[str, np.ndarray]] = {}
        self.rhythm: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.hold_min: dict[str, np.ndarray] = {}
        self.other_chord: dict[str, np.ndarray | None] = {}
        self.ssm_cache: dict[tuple[Path, int, tuple[tuple[int, int], ...]], dict[str, np.ndarray]] = {}

        uniq_feat_paths = sorted({ch.feature_path for ch in charts})

        def _load_feat(p: Path) -> tuple[Path, tuple[np.ndarray, np.ndarray, np.ndarray]]:
            with safe_open(str(p), framework="numpy") as f:
                ac = np.array(f.get_tensor("acoustic"), copy=True)
                me = np.array(f.get_tensor("mert"), copy=True)
                mt = np.array(f.get_tensor("meta"), copy=True)
            return p, (ac, me, mt)

        def _load_chart_meta(ch: PlannerChartMeta) -> tuple[str, SongSustainPlan, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray | None]:
            plan = SongSustainPlan.load(ch.plan_path)
            n_ticks = plan.num_ticks
            if n_ticks != ch.num_bars * 96:
                raise ValueError(f"{ch.chart_key}: plan num_ticks ({n_ticks}) != num_bars*96 ({ch.num_bars * 96})")
            with np.load(ch.rhythm_cache_path, allow_pickle=False) as rd:
                if str(rd["grid_sig"]) != ch.grid_sig:
                    raise ValueError(f"{ch.chart_key}: rhythm cache grid_sig mismatch")
                r8 = rd["aligned"][:n_ticks].astype(np.float16, copy=True)
                ra = rd["available"][:n_ticks].astype(np.bool_, copy=True)
                oh = rd["hard"][:n_ticks].astype(np.bool_, copy=True)
            grid = BeatGrid.from_segments_dicts(ch.grid_segments)
            _, _, hm = compute_bpm_and_hold_min_ticks(grid, n_ticks, ch.tick_shift, min_ms=0)
            oc = None
            if ch.other_chord_ticks:
                oc = np.zeros(n_ticks, dtype=bool)
                for t in ch.other_chord_ticks:
                    if 0 <= t < n_ticks:
                        oc[t] = True
            return ch.chart_key, plan, (r8, ra, oh), hm, oc

        with ThreadPoolExecutor(max_workers=n_thr) as ex:
            for p, arrs in ex.map(_load_feat, uniq_feat_paths):
                self.features[p] = arrs
            for key, plan, rhy, hm, oc in ex.map(_load_chart_meta, charts):
                self.plans[key] = plan
                self.rhythm[key] = rhy
                self.hold_min[key] = hm
                self.other_chord[key] = oc

        if use_ssm:
            ssm_tasks: dict[tuple[Path, int, tuple[tuple[int, int], ...]], tuple[Path, int, tuple[tuple[int, int], ...]]] = {}
            for ch in charts:
                plan = self.plans[ch.chart_key]
                sk = (ch.feature_path, plan.num_ticks, plan.invalid)
                if sk not in ssm_tasks:
                    ssm_tasks[sk] = sk

            def _calc_ssm(sk: tuple[Path, int, tuple[tuple[int, int], ...]]) -> tuple[Any, dict[str, np.ndarray]]:
                fp, nt, inv = sk
                ac_f, me_f, mt_f = self.features[fp]
                st = planner_audio_structure(
                    me_f[: nt // 2].astype(np.float32),
                    ac_f[:nt].astype(np.float32),
                    mt_f[:nt].astype(np.float32),
                    inv,
                )
                return sk, st

            with ThreadPoolExecutor(max_workers=n_thr) as ex:
                for sk, st in ex.map(_calc_ssm, list(ssm_tasks.values())):
                    self.ssm_cache[sk] = st

        feat_gb = sum(a.nbytes + m.nbytes + mt.nbytes for a, m, mt in self.features.values()) / 1e9
        rhy_gb = sum(r.nbytes + ra.nbytes + oh.nbytes for r, ra, oh in self.rhythm.values()) / 1e9
        ssm_gb = sum(sum(v.nbytes for v in d.values()) for d in self.ssm_cache.values()) / 1e9
        print(
            f"[PlannerRAMCache] Loaded {len(self.features)} audio files ({feat_gb:.2f}GB), "
            f"{len(self.plans)} charts rhythm ({rhy_gb:.2f}GB), {len(self.ssm_cache)} SSMs ({ssm_gb:.2f}GB) "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )


def apply_gpu_augmentations_(
    batch: dict[str, Any],
    *,
    audio_noise_std: float,
    feature_drop_prob: float,
    rhythm_noise_std: float,
    target_dtype: torch.dtype,
) -> None:
    """In-place GPU data augmentation matching CPU WholeSongPlannerDataset semantics exactly."""
    ac = batch["acoustic"].to(dtype=target_dtype)
    me = batch["mert"].to(dtype=target_dtype)
    mt = batch["meta"].to(dtype=target_dtype)
    r8 = batch["rhythm_8ch"].to(dtype=target_dtype)
    ra = batch["rhythm_avail"]

    in_audio = mt[..., 6] > 0.5
    if audio_noise_std > 0.0:
        ac = ac + torch.randn_like(ac) * float(audio_noise_std)
        me = me + torch.randn_like(me) * float(audio_noise_std)
    if feature_drop_prob > 0.0:
        B = ac.size(0)
        ac_drop = torch.rand((B, 1, ACOUSTIC_DIM), device=ac.device) < float(feature_drop_prob)
        me_drop = torch.rand((B, 1, MERT_DIM), device=me.device) < float(feature_drop_prob)
        ac = ac.masked_fill(ac_drop, 0.0)
        me = me.masked_fill(me_drop, 0.0)
    ac = ac.masked_fill(~in_audio.unsqueeze(-1), 0.0)
    me_valid = in_audio[:, 0::2] | in_audio[:, 1::2]
    me = me.masked_fill(~me_valid.unsqueeze(-1), 0.0)
    if rhythm_noise_std > 0.0:
        r8 = (r8 + torch.randn_like(r8) * float(rhythm_noise_std)).clamp(0.0, 1.0)
        r8 = r8.masked_fill(~ra.unsqueeze(-1), 0.0)

    batch["acoustic"] = ac
    batch["mert"] = me
    batch["meta"] = mt
    batch["rhythm_8ch"] = r8


class WholeSongPlannerDataset(Dataset[dict[str, Any]]):
    """Whole-song dataset returning audio features, frozen Rhythm V3 8-ch cache, and exact FSM targets."""

    def __init__(
        self,
        charts: list[PlannerChartMeta],
        *,
        arc_only: bool = False,
        training: bool = False,
        audio_noise_std: float = 0.02,
        feature_drop_prob: float = 0.05,
        rhythm_noise_std: float = 0.01,
        crop_prob: float = 0.0,
        use_ssm: bool = False,
        seed: int = 42,
        ram_cache: PlannerRAMCache | None = None,
        gpu_augment: bool = False,
        train_decoder: bool = True,
    ):
        self.charts = charts
        self.arc_only = bool(arc_only)
        self.training = bool(training)
        self.audio_noise_std = float(audio_noise_std)
        self.feature_drop_prob = float(feature_drop_prob)
        self.rhythm_noise_std = float(rhythm_noise_std)
        if not 0.0 <= crop_prob <= 1.0:
            raise ValueError(f"Invalid crop probability: {crop_prob}")
        self.crop_prob = crop_prob
        self.use_ssm = use_ssm
        self.seed = int(seed)
        self.ram_cache = ram_cache
        self.gpu_augment = bool(gpu_augment)
        self.train_decoder = train_decoder

    def __len__(self) -> int:
        return len(self.charts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.training else self.seed + idx
        return self.get_seeded(idx, seed)

    def get_seeded(self, idx: int, seed: int) -> dict[str, Any]:
        ch = self.charts[idx]
        rng = np.random.default_rng(seed)

        rc = self.ram_cache
        if rc is not None:
            plan = rc.plans[ch.chart_key]
            n_ticks = plan.num_ticks
            ac_raw, me_raw, mt_raw = rc.features[ch.feature_path]
            acoustic = ac_raw[:n_ticks]
            mert = me_raw[: n_ticks // 2]
            meta = mt_raw[:n_ticks]
            rhythm_8ch, rhythm_avail, orig_hard = rc.rhythm[ch.chart_key]
            hold_min = rc.hold_min[ch.chart_key]
            other_chord = rc.other_chord[ch.chart_key]
        else:
            plan = SongSustainPlan.load(ch.plan_path)
            n_ticks = plan.num_ticks
            if n_ticks != ch.num_bars * 96:
                raise ValueError(f"{ch.chart_key}: plan num_ticks ({n_ticks}) != num_bars*96 ({ch.num_bars * 96})")

            with safe_open(str(ch.feature_path), framework="numpy") as f:
                acoustic = f.get_tensor("acoustic")[:n_ticks].astype(np.float32, copy=True)
                mert = f.get_tensor("mert")[: n_ticks // 2].astype(np.float32, copy=True)
                meta = f.get_tensor("meta")[:n_ticks].astype(np.float32, copy=True)

            with np.load(ch.rhythm_cache_path, allow_pickle=False) as rd:
                if str(rd["grid_sig"]) != ch.grid_sig:
                    raise ValueError(f"{ch.chart_key}: rhythm cache grid_sig mismatch")
                rhythm_8ch = rd["aligned"][:n_ticks].astype(np.float32, copy=True)
                rhythm_avail = rd["available"][:n_ticks].astype(np.bool_, copy=True)
                orig_hard = rd["hard"][:n_ticks].astype(np.bool_, copy=True)

            grid = BeatGrid.from_segments_dicts(ch.grid_segments)
            _, _, hold_min = compute_bpm_and_hold_min_ticks(grid, n_ticks, ch.tick_shift, min_ms=0)

            other_chord = None
            if ch.other_chord_ticks:
                other_chord = np.zeros(n_ticks, dtype=bool)
                for t in ch.other_chord_ticks:
                    if 0 <= t < n_ticks:
                        other_chord[t] = True

        if (
            acoustic.shape != (n_ticks, ACOUSTIC_DIM)
            or mert.shape != (n_ticks // 2, MERT_DIM)
            or meta.shape != (n_ticks, META_DIM)
            or rhythm_8ch.shape != (n_ticks, 8)
        ):
            raise ValueError(f"{ch.chart_key}: feature/rhythm tensor shape mismatch for n_ticks={n_ticks}")

        cropped = False
        orig_n_ticks = n_ticks
        if self.training and self.crop_prob and rng.random() < self.crop_prob:
            new_plan, lo = crop_planner_plan(plan, rng)
            if new_plan.num_ticks != orig_n_ticks:
                cropped = True
                plan = new_plan
                n_ticks = plan.num_ticks
                ticks = slice(lo, lo + n_ticks)
                acoustic, meta = acoustic[ticks], meta[ticks]
                mert = mert[lo // 2 : (lo + n_ticks) // 2]
                rhythm_8ch, rhythm_avail, orig_hard = rhythm_8ch[ticks], rhythm_avail[ticks], orig_hard[ticks]
                hold_min = hold_min[ticks]
                if other_chord is not None:
                    other_chord = other_chord[ticks]

        if self.use_ssm:
            if rc is not None and not cropped:
                sk = (ch.feature_path, orig_n_ticks, plan.invalid)
                structure = rc.ssm_cache[sk]
            else:
                structure = planner_audio_structure(
                    mert.astype(np.float32, copy=False),
                    acoustic.astype(np.float32, copy=False),
                    meta.astype(np.float32, copy=False),
                    plan.invalid,
                )
        else:
            structure = {}

        # Only reuse labels across validation passes. Keeping the full training set's
        # event-by-tick masks alongside audio and frozen encodings exhausts 32 GB.
        key = (ch.chart_key, self.arc_only, self.train_decoder)
        reuse_targets = rc is not None and not self.training
        targets = rc.targets.get(key) if reuse_targets else None
        if targets is None:
            targets = build_teacher_forcing_targets(
                plan, hold_min, arc_only=self.arc_only, other_chord=other_chord, train_decoder=self.train_decoder,
            )
            if reuse_targets:
                rc.targets[key] = targets

        if self.training and not self.gpu_augment:
            acoustic = acoustic.astype(np.float32, copy=True)
            mert = mert.astype(np.float32, copy=True)
            meta = meta.astype(np.float32, copy=True)
            rhythm_8ch = rhythm_8ch.astype(np.float32, copy=True)
            in_audio = meta[:, 6] > 0.5
            if self.audio_noise_std > 0:
                acoustic += rng.standard_normal(size=acoustic.shape, dtype=np.float32) * np.float32(self.audio_noise_std)
                mert += rng.standard_normal(size=mert.shape, dtype=np.float32) * np.float32(self.audio_noise_std)
            if self.feature_drop_prob > 0:
                ac_drop = rng.random(ACOUSTIC_DIM) < self.feature_drop_prob
                me_drop = rng.random(MERT_DIM) < self.feature_drop_prob
                acoustic[:, ac_drop] = 0.0
                mert[:, me_drop] = 0.0
            acoustic[~in_audio] = 0.0
            mert[~(in_audio[0::2] | in_audio[1::2])] = 0.0
            if self.rhythm_noise_std > 0:
                rhythm_8ch = np.clip(
                    rhythm_8ch + rng.standard_normal(size=rhythm_8ch.shape, dtype=np.float32) * np.float32(self.rhythm_noise_std),
                    0.0,
                    1.0,
                )
                rhythm_8ch[~rhythm_avail] = 0.0
        elif not self.gpu_augment and rc is not None:
            # Keep float32 when not using GPU-side cast/augment (e.g. CPU evaluation)
            acoustic = acoustic.astype(np.float32, copy=False)
            mert = mert.astype(np.float32, copy=False)
            meta = meta.astype(np.float32, copy=False)
            rhythm_8ch = rhythm_8ch.astype(np.float32, copy=False)

        return {
            "chart_key": ch.chart_key,
            "chart_constant": float(ch.chart_constant),
            "num_ticks": n_ticks,
            "num_events": len(targets["ev_start"]),
            "acoustic": acoustic,
            "mert": mert,
            "meta": meta,
            "rhythm_8ch": rhythm_8ch,
            "rhythm_avail": rhythm_avail,
            "orig_hard": orig_hard,
            **structure,
            **targets,
        }


def collate_planner_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length whole-song samples, remapping each song's STOP index to `max_t`."""
    bsz = len(batch)
    max_t = max(int(item["num_ticks"]) for item in batch)
    if max_t % 96 != 0:
        raise ValueError(f"Expected num_ticks multiple of 96, got {max_t}")
    max_m = max_t // 2
    max_k = max(int(item["num_events"]) for item in batch)
    structure = {}
    if any("s_p4" in item for item in batch):
        bars = max_t // 96
        structure = {
            "s1_sharp": torch.zeros(bsz, bars, bars),
            "s_p4": torch.zeros(bsz, bars, bars),
            "bar_macro": torch.zeros(bsz, bars, MACRO_SUMMARY_DIM),
        }

    ac_dtype = torch.float16 if batch[0]["acoustic"].dtype == np.float16 else torch.float32
    r8_dtype = torch.float16 if batch[0]["rhythm_8ch"].dtype == np.float16 else torch.float32
    acoustic = torch.zeros((bsz, max_t, ACOUSTIC_DIM), dtype=ac_dtype)
    mert = torch.zeros((bsz, max_m, MERT_DIM), dtype=ac_dtype)
    meta = torch.zeros((bsz, max_t, META_DIM), dtype=ac_dtype)
    rhythm_8ch = torch.zeros((bsz, max_t, 8), dtype=r8_dtype)
    rhythm_avail = torch.zeros((bsz, max_t), dtype=torch.bool)
    orig_hard = torch.zeros((bsz, max_t), dtype=torch.bool)
    tick_keep = torch.zeros((bsz, max_t), dtype=torch.bool)
    valid_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    constant = torch.tensor([item["chart_constant"] for item in batch], dtype=torch.float32)

    occ_arc = torch.zeros((bsz, max_t), dtype=torch.long)
    occ_hold = torch.zeros((bsz, max_t), dtype=torch.long)
    occ_total = torch.zeros((bsz, max_t), dtype=torch.long)
    bdy_s_arc = torch.zeros((bsz, max_t), dtype=torch.long)
    bdy_e_arc = torch.zeros((bsz, max_t), dtype=torch.long)
    bdy_s_hold = torch.zeros((bsz, max_t), dtype=torch.long)
    bdy_e_hold = torch.zeros((bsz, max_t), dtype=torch.long)

    plan_refine_core = torch.zeros((bsz, max_t, PLAN_REFINE_CORE_DIM), dtype=torch.float32)
    refine_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    refine_target = torch.zeros((bsz, max_t), dtype=torch.float32)
    refine_region = torch.zeros((bsz, max_t), dtype=torch.int8)
    chord_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    chord_target = torch.zeros((bsz, max_t), dtype=torch.float32)

    ev_valid = torch.zeros((bsz, max_k), dtype=torch.bool)
    ev_start = torch.zeros((bsz, max_k), dtype=torch.long)
    ev_kind = torch.zeros((bsz, max_k), dtype=torch.long)
    ev_end = torch.zeros((bsz, max_k), dtype=torch.long)
    ev_dur_bucket = torch.zeros((bsz, max_k), dtype=torch.long)
    ev_slot_state = torch.zeros((bsz, max_k + 1, SLOT_STATE_DIM), dtype=torch.float32)

    start_target = torch.full((bsz, max_k + 1), max_t, dtype=torch.long)
    start_loss_valid = torch.zeros((bsz, max_k + 1), dtype=torch.bool)
    start_legal_mask = torch.zeros((bsz, max_k + 1, max_t + 1), dtype=torch.bool)
    kind_legal_mask = torch.zeros((bsz, max_k, 2), dtype=torch.bool)
    end_legal_mask = torch.zeros((bsz, max_k, max_t), dtype=torch.bool)

    for i, item in enumerate(batch):
        nt = int(item["num_ticks"])
        nm = nt // 2
        k = int(item["num_events"])

        acoustic[i, :nt] = torch.from_numpy(item["acoustic"])
        mert[i, :nm] = torch.from_numpy(item["mert"])
        meta[i, :nt] = torch.from_numpy(item["meta"])
        rhythm_8ch[i, :nt] = torch.from_numpy(item["rhythm_8ch"])
        rhythm_avail[i, :nt] = torch.from_numpy(item["rhythm_avail"])
        orig_hard[i, :nt] = torch.from_numpy(item["orig_hard"])
        tick_keep[i, :nt] = True
        valid_mask[i, :nt] = torch.from_numpy(item["valid_mask"])
        if structure:
            nb = nt // 96
            for key in ("s1_sharp", "s_p4"):
                structure[key][i, :nb, :nb] = torch.from_numpy(item[key])
            structure["bar_macro"][i, :nb] = torch.from_numpy(item["bar_macro"])

        occ_arc[i, :nt] = torch.from_numpy(item["occ_arc"])
        occ_hold[i, :nt] = torch.from_numpy(item["occ_hold"])
        occ_total[i, :nt] = torch.from_numpy(item["occ_total"])
        bdy_s_arc[i, :nt] = torch.from_numpy(item["bdy_s_arc"])
        bdy_e_arc[i, :nt] = torch.from_numpy(item["bdy_e_arc"])
        bdy_s_hold[i, :nt] = torch.from_numpy(item["bdy_s_hold"])
        bdy_e_hold[i, :nt] = torch.from_numpy(item["bdy_e_hold"])

        plan_refine_core[i, :nt] = torch.from_numpy(item["plan_refine_core"])
        refine_mask[i, :nt] = torch.from_numpy(item["refine_mask"])
        refine_target[i, :nt] = torch.from_numpy(item["refine_target"])
        refine_region[i, :nt] = torch.from_numpy(item["refine_region"])
        chord_mask[i, :nt] = torch.from_numpy(item["chord_mask"])
        chord_target[i, :nt] = torch.from_numpy(item["chord_target"])

        if k > 0:
            ev_valid[i, :k] = True
            ev_start[i, :k] = torch.from_numpy(item["ev_start"])
            ev_kind[i, :k] = torch.from_numpy(item["ev_kind"])
            ev_end[i, :k] = torch.from_numpy(item["ev_end"])
            ev_dur_bucket[i, :k] = torch.from_numpy(item["ev_dur_bucket"])
            kind_legal_mask[i, :k] = torch.from_numpy(item["kind_legal_mask"])
            end_legal_mask[i, :k, :nt] = torch.from_numpy(item["end_legal_mask"])

        ev_slot_state[i, : k + 1] = torch.from_numpy(item["ev_slot_state"])
        st_raw = torch.from_numpy(item["start_target"])
        # Map per-song STOP index (nt) to unified batch STOP column (max_t)
        st_mapped = torch.where(st_raw == nt, torch.full_like(st_raw, max_t), st_raw)
        start_target[i, : k + 1] = st_mapped
        start_loss_valid[i, : k + 1] = torch.from_numpy(item["start_loss_valid"])

        slm_raw = torch.from_numpy(item["start_legal_mask"])
        start_legal_mask[i, : k + 1, :nt] = slm_raw[:, :nt]
        start_legal_mask[i, : k + 1, max_t] = slm_raw[:, nt]

    return {
        "chart_keys": [item["chart_key"] for item in batch],
        **structure,
        "stop_token_index": max_t,
        "acoustic": acoustic,
        "mert": mert,
        "meta": meta,
        "rhythm_8ch": rhythm_8ch,
        "rhythm_avail": rhythm_avail,
        "orig_hard": orig_hard,
        "tick_keep": tick_keep,
        "valid_mask": valid_mask,
        "constant": constant,
        "occ_arc": occ_arc,
        "occ_hold": occ_hold,
        "occ_total": occ_total,
        "bdy_s_arc": bdy_s_arc,
        "bdy_e_arc": bdy_e_arc,
        "bdy_s_hold": bdy_s_hold,
        "bdy_e_hold": bdy_e_hold,
        "plan_refine_core": plan_refine_core,
        "refine_mask": refine_mask,
        "refine_target": refine_target,
        "refine_region": refine_region,
        "chord_mask": chord_mask,
        "chord_target": chord_target,
        "ev_valid": ev_valid,
        "ev_start": ev_start,
        "ev_kind": ev_kind,
        "ev_end": ev_end,
        "ev_dur_bucket": ev_dur_bucket,
        "ev_slot_state": ev_slot_state,
        "start_target": start_target,
        "start_loss_valid": start_loss_valid,
        "start_legal_mask": start_legal_mask,
        "kind_legal_mask": kind_legal_mask,
        "end_legal_mask": end_legal_mask,
    }


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _f1_from_counts(tp: float, fp: float, fn: float) -> float:
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def evaluate_planner(
    model: SustainPlannerModel,
    loader: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    loss_cfg: PlannerLossConfig,
    *,
    train_decoder: bool,
    prefix: str = "val",
    enc_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]] | None = None,
    populate_enc_cache: bool = False,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    weighted_nums: dict[str, float] = {}
    weighted_dens: dict[str, float] = {}
    n_batches = 0
    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    input_dtype = amp_dtype if use_amp else torch.float32
    use_cached_enc = (enc_cache is not None) and (not populate_enc_cache) and (len(enc_cache) > 0)

    _AUX_STATIC_KEYS = (
        "occ_loss",
        "occ_arc_loss",
        "occ_hold_loss",
        "bdy_loss",
        "bdy_arc_loss",
        "bdy_hold_loss",
        "refine_loss",
        "chord_loss",
        "ref_solo_arc_tp",
        "ref_solo_arc_fp",
        "ref_solo_arc_fn",
        "ref_solo_hold_tp",
        "ref_solo_hold_fp",
        "ref_solo_hold_fn",
        "ref_bdy_free_tp",
        "ref_bdy_free_fp",
        "ref_bdy_free_fn",
    )

    for b_idx, batch in enumerate(loader):
        dev_batch = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
            if not use_cached_enc or k not in ("acoustic", "mert", "meta", "rhythm_8ch", "rhythm_avail", "orig_hard")
        }
        for fk in (() if use_cached_enc else ("acoustic", "mert", "meta", "rhythm_8ch")):
            if dev_batch[fk].dtype != input_dtype:
                dev_batch[fk] = dev_batch[fk].to(dtype=input_dtype)

        if use_cached_enc:
            c_e96, c_e24, c_k24, static_aux = enc_cache[b_idx]
            cached_enc = (
                c_e96.to(device, non_blocking=True),
                c_e24.to(device, non_blocking=True),
                c_k24.to(device, non_blocking=True),
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, aux = compute_planner_loss(
                    model, dev_batch, loss_cfg, train_decoder=train_decoder,
                    skip_unused_aux=True, compute_metrics=True, cached_enc=cached_enc,
                )
            aux.update(static_aux)
        elif populate_enc_cache and enc_cache is not None:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                enc_96, enc_24, _, keep_24 = model.encode(
                    dev_batch["acoustic"],
                    dev_batch["mert"],
                    dev_batch["meta"],
                    dev_batch["rhythm_8ch"],
                    dev_batch["rhythm_avail"],
                    dev_batch["orig_hard"],
                    dev_batch["constant"],
                    dev_batch["tick_keep"],
                    dev_batch.get("s1_sharp"),
                    dev_batch.get("bar_macro"),
                )
                _, aux = compute_planner_loss(
                    model, dev_batch, loss_cfg, train_decoder=train_decoder,
                    cached_enc=(enc_96, enc_24, keep_24),
                )
            static_aux = {k: float(aux[k]) for k in _AUX_STATIC_KEYS}
            store_dtype = amp_dtype if use_amp else torch.float32
            enc_cache.append((
                enc_96.detach().to(device="cpu", dtype=store_dtype),
                enc_24.detach().to(device="cpu", dtype=store_dtype),
                keep_24.detach().cpu(),
                static_aux,
            ))
        else:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, aux = compute_planner_loss(model, dev_batch, loss_cfg, train_decoder=train_decoder)

        n_batches += 1
        for k in (
            "total_loss",
            "occ_loss",
            "occ_arc_loss",
            "occ_hold_loss",
            "bdy_loss",
            "bdy_arc_loss",
            "bdy_hold_loss",
            "refine_loss",
            "chord_loss",
            "start_loss",
            "kind_loss",
            "end_loss",
            "end_arc_loss",
            "end_hold_loss",
            "dur_loss",
        ):
            sums[k] = sums.get(k, 0.0) + float(aux[k])

        for r in ("solo_arc", "solo_hold", "bdy_free"):
            for s in ("tp", "fp", "fn"):
                key = f"ref_{r}_{s}"
                sums[key] = sums.get(key, 0.0) + float(aux[key])

        for metric_k, count_k in (
            ("start_acc", "start_count"),
            ("start_tol2_acc", "start_count"),
            ("stop_acc", "stop_count"),
            ("kind_acc", "kind_count"),
            ("end_acc", "end_count"),
            ("end_tol2_acc", "end_count"),
            ("dur_acc", "end_count"),
        ):
            c = float(aux[count_k])
            weighted_nums[metric_k] = weighted_nums.get(metric_k, 0.0) + float(aux[metric_k]) * c
            weighted_dens[metric_k] = weighted_dens.get(metric_k, 0.0) + c

    out: dict[str, float] = {}
    for k in (
        "total_loss",
        "occ_loss",
        "occ_arc_loss",
        "occ_hold_loss",
        "bdy_loss",
        "bdy_arc_loss",
        "bdy_hold_loss",
        "refine_loss",
        "chord_loss",
        "start_loss",
        "kind_loss",
        "end_loss",
        "end_arc_loss",
        "end_hold_loss",
        "dur_loss",
    ):
        name = f"{prefix}_loss" if k == "total_loss" else f"{prefix}_{k}"
        out[name] = sums.get(k, 0.0) / max(1, n_batches)

    for r in ("solo_arc", "solo_hold", "bdy_free"):
        out[f"{prefix}_ref_{r}_f1"] = _f1_from_counts(
            sums.get(f"ref_{r}_tp", 0.0),
            sums.get(f"ref_{r}_fp", 0.0),
            sums.get(f"ref_{r}_fn", 0.0),
        )
    tot_tp = sum(sums.get(f"ref_{r}_tp", 0.0) for r in ("solo_arc", "solo_hold", "bdy_free"))
    tot_fp = sum(sums.get(f"ref_{r}_fp", 0.0) for r in ("solo_arc", "solo_hold", "bdy_free"))
    tot_fn = sum(sums.get(f"ref_{r}_fn", 0.0) for r in ("solo_arc", "solo_hold", "bdy_free"))
    out[f"{prefix}_ref_f1"] = _f1_from_counts(tot_tp, tot_fp, tot_fn)

    for mk, num in weighted_nums.items():
        den = weighted_dens.get(mk, 0.0)
        out[f"{prefix}_{mk}"] = (num / den) if den > 0 else 0.0
    return out


@torch.no_grad()
def evaluate_free_sampling_subset(
    model: SustainPlannerModel,
    charts: list[PlannerChartMeta],
    device: torch.device,
    *,
    max_songs: int = 24,
) -> dict[str, float]:
    """Quick greedy autoregressive whole-song validation to monitor real P2 interval quality."""
    if model.decoder is None or not charts:
        return {}
    model.eval()
    subset = charts[: max(1, int(max_songs))]
    arc_iou_f1s: list[float] = []
    hold_iou_f1s: list[float] = []
    all_tol2_f1s: list[float] = []
    pred_arc_bt = 0.0
    gt_arc_bt = 0.0
    pred_hold_bt = 0.0
    gt_hold_bt = 0.0
    empty_fp = 0
    non_empty_gt = 0

    scfg = PlannerSamplingConfig(seed=42, greedy=True)
    for ch in subset:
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
        grid = BeatGrid.from_segments_dicts(ch.grid_segments)
        pred_plan, _ = sample_sustain_plan(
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
            grid_sig=ch.grid_sig,
            rhythm_ref=gt_plan.rhythm_ref,
            invalid=gt_plan.invalid,
            sampling_cfg=scfg,
            device=device,
        )
        ev = evaluate_plan_against_gt(pred_plan, gt_plan, oh, arc_only=model.cfg.arc_only)
        arc_iou_f1s.append(float(ev["arc"]["iou_f1"]))
        hold_iou_f1s.append(float(ev["hold"]["iou_f1"]))
        all_tol2_f1s.append(float(ev["all"]["tol2_f1"]))
        pred_arc_bt += float(ev["arc"]["pred_beats"])
        gt_arc_bt += float(ev["arc"]["gt_beats"])
        pred_hold_bt += float(ev["hold"]["pred_beats"])
        gt_hold_bt += float(ev["hold"]["gt_beats"])
        if not ev["gt_is_empty"]:
            non_empty_gt += 1
            if ev["pred_is_empty"]:
                empty_fp += 1

    return {
        "free_arc_iou_f1": float(np.mean(arc_iou_f1s)),
        "free_hold_iou_f1": float(np.mean(hold_iou_f1s)),
        "free_all_tol2_f1": float(np.mean(all_tol2_f1s)),
        "free_arc_beats_ratio": pred_arc_bt / max(1e-6, gt_arc_bt),
        "free_hold_beats_ratio": pred_hold_bt / max(1e-6, gt_hold_bt) if not model.cfg.arc_only else 0.0,
        "free_empty_fp_rate": empty_fp / max(1, non_empty_gt),
    }


def planner_param_groups(
    model: SustainPlannerModel,
    *,
    freeze_backbone: bool,
    weight_decay: float,
    new_lr_scale: float,
    freeze_v1_decoder: bool = False,
    lowdim_lr_scale: float | None = None,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, bool], list[torch.Tensor]] = {}
    eff_lowdim_scale = new_lr_scale if lowdim_lr_scale is None else lowdim_lr_scale
    for name, p in model.named_parameters():
        is_v2 = model.is_v2_parameter(name)
        if freeze_backbone and not name.startswith("decoder."):
            p.requires_grad_(False)
            continue
        if freeze_v1_decoder and not is_v2:
            p.requires_grad_(False)
            continue
        is_lowdim_v2 = is_v2 and p.numel() <= 64
        tier = 2 if is_lowdim_v2 else (1 if is_v2 else 0)
        no_decay = is_lowdim_v2 or p.ndim < 2 or any(s in name for s in ("norm", "bias", "emb"))
        groups.setdefault((tier, no_decay), []).append(p)
    tier_scales = {0: 1.0, 1: new_lr_scale, 2: eff_lowdim_scale}
    return [
        {
            "params": groups[tier, no_decay],
            "weight_decay": 0.0 if no_decay else weight_decay,
            "lr_scale": tier_scales[tier],
        }
        for tier, no_decay in sorted(groups)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train whole-song Sustain Planner V1/V2.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--stage", type=str, default=None, choices=["m2", "m3"])
    parser.add_argument("--variant", choices=["S0-FT", "S1", "S2", "S3"])
    parser.add_argument("--variants", type=str, default=None, help="Comma-separated variants to run sequentially sharing RAM cache")
    parser.add_argument("--joint", action="store_true", help="Unfreeze V2 encoder/refiner and restore M3 losses")
    parser.add_argument("--arc-only", action="store_true", default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-batch-bars", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--new-lr", type=float, default=None)
    parser.add_argument("--lowdim-lr", type=float, default=None)
    parser.add_argument("--crop-prob", type=float, default=None)
    parser.add_argument("--freeze-v1-decoder", action="store_true", help="Freeze all V1 parameters, train only V2 parameters")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-ram-cache", action="store_true", help="Disable in-RAM feature/SSM cache")
    parser.add_argument("--limit-charts", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--eval-sample-every", type=int, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--sustain-dir", type=Path, default=None)
    parser.add_argument("--rhythm-cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def _run_training(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    *,
    variant_override: str | None,
    device: torch.device,
    train_charts: list[PlannerChartMeta],
    val_charts: list[PlannerChartMeta],
    val_high_charts: list[PlannerChartMeta],
    ram_cache: PlannerRAMCache | None,
    load_elapsed_sec: float,
) -> None:
    paths = cfg["paths"]
    mcfg_yaml = dict(cfg.get("model", {}))
    tcfg_yaml = dict(cfg.get("train", {}))
    if variant_override:
        mcfg_yaml["variant"] = variant_override
    variant = mcfg_yaml.get("variant", "v1")
    if args.joint:
        if variant == "v1" or not (args.init_from or args.resume):
            raise ValueError("--joint requires a V2 variant and --init-from or --resume")
        tcfg_yaml.update(cfg["joint"])
    if variant != "v1":
        suffix = variant.lower().replace("-", "_") + ("_joint" if args.joint else "")
        tcfg_yaml["run_name"] = f"{tcfg_yaml['run_name']}_{suffix}"

    if args.run_name is not None:
        tcfg_yaml["run_name"] = args.run_name
    if args.stage is not None:
        tcfg_yaml["stage"] = args.stage
    if args.arc_only is not None:
        mcfg_yaml["arc_only"] = bool(args.arc_only)
    if args.init_from is not None:
        raw_init = args.init_from.strip()
        tcfg_yaml["init_from"] = None if raw_init.lower() in ("", "none", "null") else raw_init
    if args.epochs is not None:
        tcfg_yaml["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg_yaml["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        tcfg_yaml["grad_accum_steps"] = args.grad_accum
    if args.max_batch_bars is not None:
        tcfg_yaml["max_batch_bars"] = args.max_batch_bars
    if args.lr is not None:
        tcfg_yaml["lr"] = args.lr
    if args.new_lr is not None:
        tcfg_yaml["new_lr"] = args.new_lr
    if args.lowdim_lr is not None:
        tcfg_yaml["lowdim_lr"] = args.lowdim_lr
    if args.crop_prob is not None:
        tcfg_yaml["crop_prob"] = args.crop_prob
    if args.freeze_v1_decoder:
        tcfg_yaml["freeze_v1_decoder"] = True
    if args.num_workers is not None:
        tcfg_yaml["num_workers"] = args.num_workers
    if args.eval_sample_every is not None:
        tcfg_yaml["eval_sample_every"] = args.eval_sample_every

    stage = str(tcfg_yaml.get("stage", "m3")).lower()
    if stage not in ("m2", "m3"):
        raise ValueError(f"Unsupported planner stage: {stage!r} (expected 'm2' or 'm3')")
    train_decoder = stage == "m3"
    mcfg_yaml["enable_decoder"] = train_decoder

    seed = int(tcfg_yaml.get("seed", 42))
    set_seed(seed)

    amp_dtype = resolve_amp_dtype(str(tcfg_yaml.get("precision", "bf16")), device)
    use_scaler = (amp_dtype == torch.float16) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_root = Path(args.checkpoints_dir) if args.checkpoints_dir else Path(paths.get("checkpoints_dir", "checkpoints"))
    run_name = str(tcfg_yaml.get("run_name", f"v4_planner_{stage}"))
    run_dir = ckpt_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    sample_weights, tier_report = compute_chart_sampling_weights(
        train_charts,
        tier_ratios=tcfg_yaml.get("tier_sampling_ratios"),
        max_song_weight_ratio=float(tcfg_yaml.get("max_song_weight_ratio", 3.0)),
    )

    mcfg = SustainPlannerConfig.from_dict(mcfg_yaml)
    freeze_backbone = bool(tcfg_yaml.get("freeze_backbone", False))
    if freeze_backbone and not train_decoder:
        raise ValueError("Freezing the backbone requires a decoder")

    audio_noise_std = float(tcfg_yaml.get("audio_noise_std", 0.02))
    feature_drop_prob = float(tcfg_yaml.get("feature_drop_prob", 0.05))
    rhythm_noise_std = float(tcfg_yaml.get("rhythm_noise_std", 0.01))
    gpu_augment = device.type == "cuda"

    train_ds = WholeSongPlannerDataset(
        train_charts,
        arc_only=mcfg.arc_only,
        training=True,
        audio_noise_std=audio_noise_std,
        feature_drop_prob=feature_drop_prob,
        rhythm_noise_std=rhythm_noise_std,
        crop_prob=float(tcfg_yaml.get("crop_prob", 0.0)),
        use_ssm=mcfg.use_ssm,
        seed=seed,
        ram_cache=ram_cache,
        gpu_augment=gpu_augment, train_decoder=train_decoder,
    )
    val_ds = WholeSongPlannerDataset(
        val_charts, arc_only=mcfg.arc_only, use_ssm=mcfg.use_ssm, seed=seed,
        ram_cache=ram_cache, gpu_augment=gpu_augment, train_decoder=train_decoder,
    )
    val_high_ds = WholeSongPlannerDataset(
        val_high_charts, arc_only=mcfg.arc_only, use_ssm=mcfg.use_ssm, seed=seed,
        ram_cache=ram_cache, gpu_augment=gpu_augment, train_decoder=train_decoder,
    )

    batch_size = int(tcfg_yaml.get("batch_size", 4))
    grad_accum = max(1, int(tcfg_yaml.get("grad_accum_steps", 8)))
    max_batch_bars = tcfg_yaml.get("max_batch_bars", 640)
    num_workers = int(tcfg_yaml.get("num_workers", 2))

    train_batch_sampler = LengthBucketBatchSampler(
        [ch.num_bars for ch in train_charts],
        batch_size=batch_size,
        sample_weights=sample_weights,
        epoch_samples=int(tcfg_yaml.get("epoch_samples", len(train_charts))),
        max_batch_bars=int(max_batch_bars) if max_batch_bars else None,
        seed=seed,
        shuffle=True,
    )
    val_batch_sampler = LengthBucketBatchSampler(
        [ch.num_bars for ch in val_charts],
        batch_size=batch_size,
        max_batch_bars=int(max_batch_bars) if max_batch_bars else None,
        seed=seed,
        shuffle=False,
    )
    val_high_batch_sampler = LengthBucketBatchSampler(
        [ch.num_bars for ch in val_high_charts],
        batch_size=batch_size,
        max_batch_bars=int(max_batch_bars) if max_batch_bars else None,
        seed=seed,
        shuffle=False,
    )

    if ram_cache is not None:
        # A 16-song batch can occupy hundreds of MB in both pageable and pinned RAM.
        # Bound the queue independently of the number of SSM preload workers.
        pref_workers = max(1, min(num_workers, 4))
        train_loader: Any = ThreadedBatchLoader(
            train_ds, train_batch_sampler, collate_planner_batch, num_workers=pref_workers,
            pin_memory=(device.type == "cuda"), prefetch_batches=pref_workers,
        )
        val_loader: Any = ThreadedBatchLoader(
            val_ds, val_batch_sampler, collate_planner_batch, num_workers=pref_workers,
            pin_memory=(device.type == "cuda"), prefetch_batches=2,
        )
        val_high_loader: Any = ThreadedBatchLoader(
            val_high_ds, val_high_batch_sampler, collate_planner_batch, num_workers=pref_workers,
            pin_memory=(device.type == "cuda"), prefetch_batches=2,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_planner_batch,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_batch_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_planner_batch,
        )
        val_high_loader = DataLoader(
            val_high_ds,
            batch_sampler=val_high_batch_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_planner_batch,
        )

    model = SustainPlannerModel(mcfg).to(device)
    init_info: dict[str, Any] | None = None
    init_from = tcfg_yaml.get("init_from")
    if variant != "v1" and not (init_from or args.resume):
        raise ValueError("Planner V2 requires a warm start or resume checkpoint")
    if args.resume is None and init_from:
        init_path = Path(init_from)
        if not init_path.is_file():
            raise FileNotFoundError(f"Missing init_from checkpoint: {init_path}")
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        init_info = model.load_weights_from_checkpoint(
            init_ckpt, allow_missing_decoder=train_decoder and variant == "v1",
            warm_start_v2=variant != "v1" and not args.joint,
        )
        print(f"[Planner {stage.upper()}] Warm-started from {init_path}: {init_info}", flush=True)

    n_params = model.num_parameters()
    print(
        f"[Planner {stage.upper()} | {'P-Arc' if mcfg.arc_only else 'P-Joint'}] "
        f"Device={device}, AMP={amp_dtype}, bs={batch_size}x{grad_accum} (max_bars={max_batch_bars}), "
        f"ram_cache={ram_cache is not None} | params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"train={len(train_charts)} charts, val={len(val_charts)} (high={len(val_high_charts)}) | "
        f"sampling={tier_report} ({load_elapsed_sec:.1f}s)",
        flush=True,
    )

    loss_yaml = dict(tcfg_yaml.get("loss", {}))
    if freeze_backbone:
        loss_yaml.update(occupancy_weight=0.0, boundary_weight=0.0, refine_weight=0.0, other_chord_weight=0.0)
    if freeze_backbone and loss_yaml.get("block_excess", 0):
        raise ValueError("Block calibration requires --joint with trainable occupancy heads")
    loss_cfg = PlannerLossConfig(
        block_excess=float(loss_yaml.get("block_excess", 0)),
        hold_balance=float(loss_yaml.get("hold_balance", 0)),
        echo_bonus=float(loss_yaml.get("echo_bonus", 0)),
        early_start_weight=float(loss_yaml.get("early_start_weight", 0)),
        echo_skip_weight=float(loss_yaml.get("echo_skip_weight", 0)),
        start_weight=float(loss_yaml.get("start_weight", 1.0)),
        kind_weight=float(loss_yaml.get("kind_weight", 1.0)),
        end_weight=float(loss_yaml.get("end_weight", 1.0)),
        duration_weight=float(loss_yaml.get("duration_weight", 0.3)),
        occupancy_weight=float(loss_yaml.get("occupancy_weight", 0.3)),
        boundary_weight=float(loss_yaml.get("boundary_weight", 0.2)),
        refine_weight=float(loss_yaml.get("refine_weight", 0.5)),
        other_chord_weight=float(loss_yaml.get("other_chord_weight", 0.1)),
        refine_pos_weight=float(loss_yaml.get("refine_pos_weight", 1.0)),
        boundary_pos_weight=float(loss_yaml.get("boundary_pos_weight", 1.0)),
    )

    epochs = int(tcfg_yaml.get("epochs", 30))
    base_lr = float(tcfg_yaml.get("lr", 2e-4))
    min_lr = float(tcfg_yaml.get("min_lr", 2e-5))
    weight_decay = float(tcfg_yaml.get("weight_decay", 0.05))
    grad_clip = float(tcfg_yaml.get("grad_clip", 1.0))
    select_metric = str(tcfg_yaml.get("select_metric", "val_loss"))
    eval_sample_every = int(tcfg_yaml.get("eval_sample_every", 5 if train_decoder else 0))
    eval_sample_songs = int(tcfg_yaml.get("eval_sample_songs", 24))

    new_lr = float(tcfg_yaml.get("new_lr", base_lr))
    lowdim_lr = float(tcfg_yaml.get("lowdim_lr", new_lr))
    freeze_v1_decoder = bool(tcfg_yaml.get("freeze_v1_decoder", False))
    groups = planner_param_groups(
        model,
        freeze_backbone=freeze_backbone,
        weight_decay=weight_decay,
        new_lr_scale=new_lr / base_lr,
        freeze_v1_decoder=freeze_v1_decoder,
        lowdim_lr_scale=lowdim_lr / base_lr,
    )
    # Keep worker seeds and dropout streams comparable despite variant-specific initializers.
    if variant != "v1":
        set_seed(seed)
        print(
            f"[{variant}] run={run_name} freeze_backbone={freeze_backbone} "
            f"freeze_v1_decoder={freeze_v1_decoder} lr={base_lr} new_lr={new_lr} lowdim_lr={lowdim_lr}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        groups,
        lr=base_lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    est_batches = len(train_batch_sampler)
    steps_per_ep = min(est_batches, args.max_steps_per_epoch) if args.max_steps_per_epoch else est_batches
    opt_steps_per_ep = max(1, math.ceil(steps_per_ep / grad_accum))
    total_opt_steps = epochs * opt_steps_per_ep
    warmup_steps = max(1, int(total_opt_steps * float(tcfg_yaml.get("warmup_ratio", 0.08))))

    start_epoch = 1
    global_opt_step = 0
    best_metric = float("inf")
    best_epoch = 0

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_weights_from_checkpoint(ckpt, allow_missing_decoder=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_opt_step = int(ckpt["global_opt_step"])
        best_metric = float(ckpt.get("best_metric", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        print(f"[Planner {stage.upper()}] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    history_path = run_dir / "history.jsonl"
    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    input_dtype = amp_dtype if use_amp else torch.float32
    t_train0 = time.perf_counter()
    peak_mem_mb = 0.0
    val_enc_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]] | None = [] if freeze_backbone else None
    val_high_enc_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]] | None = [] if freeze_backbone else None

    for epoch in range(start_epoch, epochs + 1):
        train_batch_sampler.set_epoch(epoch)
        model.train()
        if freeze_backbone:
            model.encoder.eval()
            model.refiner.eval()
        ep_t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)

        tr_sums: dict[str, float] = {}
        n_b = 0
        ep_batches = len(train_batch_sampler)
        ep_limit = min(ep_batches, args.max_steps_per_epoch) if args.max_steps_per_epoch else ep_batches
        pbar = tqdm(enumerate(train_loader), total=ep_limit, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)

        for batch_idx, batch in pbar:
            if args.max_steps_per_epoch is not None and batch_idx >= args.max_steps_per_epoch:
                break
            dev_batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            if gpu_augment:
                apply_gpu_augmentations_(
                    dev_batch,
                    audio_noise_std=audio_noise_std,
                    feature_drop_prob=feature_drop_prob,
                    rhythm_noise_std=rhythm_noise_std,
                    target_dtype=input_dtype,
                )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, aux = compute_planner_loss(
                    model, dev_batch, loss_cfg, train_decoder=train_decoder,
                    skip_unused_aux=freeze_backbone, compute_metrics=False,
                )
            if not math.isfinite(aux["total_loss"]):
                raise RuntimeError(
                    f"Non-finite planner loss ({aux['total_loss']}) at epoch {epoch}, batch {batch_idx}, "
                    f"keys={batch['chart_keys']}"
                )

            for k in (
                "total_loss",
                "start_loss",
                "kind_loss",
                "end_loss",
                "dur_loss",
                "occ_loss",
                "bdy_loss",
                "refine_loss",
            ):
                tr_sums[k] = tr_sums.get(k, 0.0) + float(aux[k])
            n_b += 1

            scaled = loss / float(grad_accum)
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) == ep_limit):
                cur_lr = lr_for_step(global_opt_step, total_opt_steps, warmup_steps, base_lr, min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1
                pbar.set_postfix(loss=f"{aux['total_loss']:.4f}", lr=f"{cur_lr:.2e}")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - ep_t0
        val_metrics = evaluate_planner(
            model, val_loader, device, amp_dtype, loss_cfg, train_decoder=train_decoder, prefix="val",
            enc_cache=val_enc_cache, populate_enc_cache=(val_enc_cache is not None and len(val_enc_cache) == 0),
        )
        val_high_metrics = evaluate_planner(
            model, val_high_loader, device, amp_dtype, loss_cfg, train_decoder=train_decoder, prefix="val_high",
            enc_cache=val_high_enc_cache, populate_enc_cache=(val_high_enc_cache is not None and len(val_high_enc_cache) == 0),
        )
        free_metrics: dict[str, float] = {}
        if train_decoder and eval_sample_every > 0 and (epoch % eval_sample_every == 0 or epoch == epochs):
            free_metrics = evaluate_free_sampling_subset(
                model, val_high_charts, device, max_songs=eval_sample_songs
            )

        if device.type == "cuda":
            peak_mem_mb = max(peak_mem_mb, torch.cuda.max_memory_allocated(device) / (1024 * 1024))

        ep_sec = time.perf_counter() - ep_t0
        record: dict[str, Any] = {
            "epoch": epoch,
            "stage": stage,
            "arc_only": mcfg.arc_only,
            "global_opt_step": global_opt_step,
            "lr": optimizer.param_groups[0]["lr"],
            "variant": variant,
            "max_lr": max(group["lr"] for group in optimizer.param_groups),
            "train_loss": tr_sums.get("total_loss", 0.0) / max(1, n_b),
            "train_start_loss": tr_sums.get("start_loss", 0.0) / max(1, n_b),
            "train_kind_loss": tr_sums.get("kind_loss", 0.0) / max(1, n_b),
            "train_end_loss": tr_sums.get("end_loss", 0.0) / max(1, n_b),
            "train_dur_loss": tr_sums.get("dur_loss", 0.0) / max(1, n_b),
            "train_occ_loss": tr_sums.get("occ_loss", 0.0) / max(1, n_b),
            "train_bdy_loss": tr_sums.get("bdy_loss", 0.0) / max(1, n_b),
            "train_refine_loss": tr_sums.get("refine_loss", 0.0) / max(1, n_b),
            **val_metrics,
            **val_high_metrics,
            **free_metrics,
            "epoch_sec": round(ep_sec, 2),
            "train_sec": round(train_sec, 3),
            "val_sec": round(ep_sec - train_sec, 3),
            "peak_mem_mb": round(peak_mem_mb, 1),
        }

        if select_metric not in record:
            raise KeyError(f"Configured select_metric {select_metric!r} missing from evaluation record")
        cur_score = float(record[select_metric])
        is_best = cur_score < best_metric
        if is_best:
            best_metric = cur_score
            best_epoch = epoch
        record["is_best"] = is_best

        payload = {
            "epoch": epoch,
            "stage": stage,
            "global_opt_step": global_opt_step,
            "select_metric": select_metric,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": mcfg.to_dict(),
            "train_config": tcfg_yaml,
            "loss_config": vars(loss_cfg),
            "metrics": record,
        }
        save_checkpoint_atomic(run_dir / "last.pt", payload)
        if tcfg_yaml.get("save_every_epoch", False):
            save_checkpoint_atomic(run_dir / f"epoch_{epoch:02d}.pt", {k: v for k, v in payload.items() if k != "optimizer"})
        if is_best:
            save_checkpoint_atomic(run_dir / "best.pt", {k: v for k, v in payload.items() if k != "optimizer"})
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(record, ensure_ascii=False) + "\n")

        star = " *BEST*" if is_best else ""
        if train_decoder:
            free_str = (
                f" | free(A={free_metrics['free_arc_iou_f1']:.3f},H={free_metrics['free_hold_iou_f1']:.3f},"
                f"Ar={free_metrics['free_arc_beats_ratio']:.2f},Hr={free_metrics['free_hold_beats_ratio']:.2f})"
                if free_metrics
                else ""
            )
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
                f"tr={record['train_loss']:.4f} | val={record['val_loss']:.4f} (hi={record['val_high_loss']:.4f}) | "
                f"s={record['val_start_loss']:.3f}/k={record['val_kind_loss']:.3f}/e={record['val_end_loss']:.3f}/"
                f"refF1={record['val_ref_f1']:.3f}{free_str}{star}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
                f"tr={record['train_loss']:.4f} | val={record['val_loss']:.4f} (hi={record['val_high_loss']:.4f}) | "
                f"occ={record['val_occ_loss']:.3f} bdy={record['val_bdy_loss']:.3f} "
                f"ref={record['val_refine_loss']:.3f} refF1={record['val_ref_f1']:.3f} "
                f"(A={record['val_ref_solo_arc_f1']:.3f},H={record['val_ref_solo_hold_f1']:.3f}){star}",
                flush=True,
            )

    summary = {
        "run_name": run_name,
        "stage": stage,
        "arc_only": mcfg.arc_only,
        "device": str(device),
        "precision": str(tcfg_yaml.get("precision", "bf16")),
        "num_parameters": n_params,
        "peak_mem_mb": round(peak_mem_mb, 1),
        "model_config": mcfg.to_dict(),
        "train_charts": len(train_charts),
        "val_charts": len(val_charts),
        "val_high_charts": len(val_high_charts),
        "sampling": tier_report,
        "init_from": str(init_from) if init_from else None,
        "init_info": init_info,
        "epochs_completed": epochs,
        "select_metric": select_metric,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "total_elapsed_sec": round(time.perf_counter() - t_train0, 2),
        "best_checkpoint": str(run_dir / "best.pt"),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Planner {stage.upper()}] Finished in {summary['total_elapsed_sec']:.1f}s | Summary -> {run_dir / 'train_summary.json'}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    tcfg_base = dict(cfg.get("train", {}))

    if args.variants:
        if args.variant or args.run_name or args.resume:
            raise ValueError("--variants cannot be combined with --variant, --run-name, or --resume")
        variant_list: list[str | None] = [v.strip() for v in args.variants.split(",") if v.strip()]
        valid_v = {"S0-FT", "S1", "S2", "S3"}
        bad = [v for v in variant_list if v not in valid_v]
        if bad:
            raise ValueError(f"Unknown variants in --variants: {bad}")
    else:
        variant_list = [args.variant]

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else (args.device if args.device != "auto" else "cpu")
    )
    if device.type == "cuda":
        # Batch workers already run concurrently. Avoid nested CPU thread pools.
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processed_dir = Path(args.processed_dir) if args.processed_dir else Path(paths["processed_dir"])
    features_dir = Path(args.features_dir) if args.features_dir else Path(paths["features_dir"])
    sustain_dir = (
        Path(args.sustain_dir) if args.sustain_dir else Path(paths.get("sustain_dir", processed_dir / "sustain"))
    )
    rhythm_cache_dir = (
        Path(args.rhythm_cache_dir)
        if args.rhythm_cache_dir
        else Path(paths.get("rhythm_cache_dir", processed_dir / "rhythm_v3"))
    )

    max_pct = tcfg_base.get("max_pct_over_5ms", 5.0)
    min_c = tcfg_base.get("min_constant")
    max_c = tcfg_base.get("max_constant")
    max_bars = tcfg_base.get("max_bars")

    t0 = time.perf_counter()
    train_charts = load_planner_charts(
        processed_dir / "manifest.jsonl",
        features_dir / "feature_index.json",
        features_dir,
        sustain_dir,
        rhythm_cache_dir,
        ["train"],
        max_pct_over_5ms=float(max_pct) if max_pct is not None else None,
        min_constant=float(min_c) if min_c is not None else None,
        max_constant=float(max_c) if max_c is not None else None,
        max_bars=int(max_bars) if max_bars is not None else None,
        limit=args.limit_charts,
    )
    val_charts = load_planner_charts(
        processed_dir / "manifest.jsonl",
        features_dir / "feature_index.json",
        features_dir,
        sustain_dir,
        rhythm_cache_dir,
        ["val"],
        max_pct_over_5ms=float(max_pct) if max_pct is not None else None,
        min_constant=float(min_c) if min_c is not None else None,
        max_constant=float(max_c) if max_c is not None else None,
        max_bars=int(max_bars) if max_bars is not None else None,
        limit=args.limit_charts,
    )

    val_high_charts = [ch for ch in val_charts if ch.chart_constant >= 9.5 - 1e-6]
    if not val_high_charts:
        val_high_charts = list(val_charts)

    use_ram_cache = bool(tcfg_base.get("ram_cache", False)) and not args.no_ram_cache
    ram_cache: PlannerRAMCache | None = None
    if use_ram_cache:
        any_ssm = any(
            (v or cfg.get("model", {}).get("variant", "v1")) in ("S2", "S3")
            for v in variant_list
        )
        n_w = int(args.num_workers) if args.num_workers is not None else int(tcfg_base.get("num_workers", 6))
        ram_cache = PlannerRAMCache(train_charts + val_charts, use_ssm=any_ssm, num_workers=n_w)
    load_elapsed = time.perf_counter() - t0

    for v in variant_list:
        _run_training(
            args,
            cfg,
            variant_override=v,
            device=device,
            train_charts=train_charts,
            val_charts=val_charts,
            val_high_charts=val_high_charts,
            ram_cache=ram_cache,
            load_elapsed_sec=load_elapsed,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
