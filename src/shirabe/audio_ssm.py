"""Shared parameter-free whole-song audio structure module (Shirabe-1).

Computes deterministic, mirror-invariant bar-level self-similarity matrices
(`S1`, `S_lead4`, `S_trail4`, `S_p4`, and sharpened / source-masked views) and
a 10-dim bidirectional whole-song macro summary (`bar_macro_summary`) from
frozen beat-aligned MERT (48 fpb) and Demucs acoustic (96 fpb) features.

Calibrated on per-song per-dimension standardized 4-beat pooled embeddings
(`beat_z`), which eliminate cross-song timbre baseline drift (`off-diag median`
locked in `[-0.05, -0.02]`) and improve 4-bar musical repeat retrieval
(`R@1 = 84.6%`, `R@5 = 98.4%` on Val FTR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .audio_features import ACOUSTIC_DIM, MERT_DIM

# Melodic stems slice in 100-dim acoustic features (vocals: 72..85, other: 86..99)
MELODY_ACOUSTIC_START: int = 72
MELODY_ACOUSTIC_END: int = 100

# Modality fusion weights (Section 3.1)
W_MERT: float = 0.80
W_ACOUSTIC: float = 0.50
W_MEL: float = 0.33

# Calibrated z-score scale thresholds (beat_z standardization)
SSM_SHARPEN_FLOOR: float = 0.20      # relu(S - 0.20) / 0.80; zeroes ~91.4% unrelated background
SSM_LOW_SIM_THRESHOLD: float = 0.35  # low-audio-similarity cutoff for non-repeat signature arc reuse
SSM_STAGE2_REF_THRESHOLD: float = 0.45  # Stage 2 V2 cursor-causal historical plan projection cutoff
SSM_REPEAT_CNT_THRESHOLD: float = 0.50  # macro summary past/future repeat count cutoff
SSM_HIGH_SIM_THRESHOLD: float = 0.55    # Echo F1 & strong/weak pair audio similarity cutoff

MACRO_SUMMARY_NAMES: tuple[str, ...] = (
    "max_past_s1",
    "max_past_p4",
    "past_energy_diff",
    "past_repeat_cnt",
    "max_fut_s1",
    "max_fut_p4",
    "fut_energy_diff",
    "fut_repeat_cnt",
    "rel_pos",
    "energy_rank",
)
MACRO_SUMMARY_DIM: int = len(MACRO_SUMMARY_NAMES)

_TICKS_PER_BAR = 96
_MERT_PER_BAR = 48
_BEATS_PER_BAR = 4
_STD_EPS = 1e-5
_NORM_EPS = 1e-6


@dataclass(frozen=True)
class AudioSSMResult:
    """Whole-song bar-level audio structure matrices and macro summary.

    Naming convention:
      - `S1`, `S_lead4`, `S_trail4`, `S_p4`: raw cosine matrices in `[-1, 1]`,
        strictly symmetric, zeroed wherever either bar lacks valid audio.
      - `S1_sharp`, `S_p4_sharp`: sharpened
        `relu(S - floor) / (1 - floor)` in `[0, 1]`, audio-valid masked only
        (suitable for bidirectional audio encoders & audio-only retrieval).
      - `S1_src`, `S_lead4_src`, `S_trail4_src`, `S_p4_src`: sharpened matrices
        with columns `k` overlapping `invalid_ticks` strictly zeroed so decoder
        attention & Stage 2 history projection never copy multi-finger regions.
      - `bar_macro_summary`: `(B, 10)` float32 bidirectional macro summary.
    """

    num_bars: int
    bar_audio_valid: np.ndarray        # (B,) bool
    invalid_source_bars: np.ndarray    # (B,) bool (True = overlaps invalid_ticks)
    bar_energy: np.ndarray             # (B,) float32 (robustly normalized per-bar acoustic energy)
    S1: np.ndarray                     # (B, B) float32
    S_lead4: np.ndarray                # (B, B) float32
    S_trail4: np.ndarray               # (B, B) float32
    S_p4: np.ndarray                   # (B, B) float32
    S1_sharp: np.ndarray               # (B, B) float32
    S_p4_sharp: np.ndarray             # (B, B) float32
    S1_src: np.ndarray                 # (B, B) float32
    S_lead4_src: np.ndarray            # (B, B) float32
    S_trail4_src: np.ndarray           # (B, B) float32
    S_p4_src: np.ndarray               # (B, B) float32
    bar_macro_summary: np.ndarray      # (B, 10) float32


def audio_valid_from_meta(meta: np.ndarray) -> np.ndarray:
    """Extract per-tick boolean valid-audio mask `(B*96,)` from aligned meta features."""
    arr = np.asarray(meta)
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError(f"Expected meta of shape (T, >=7), got {arr.shape}")
    return arr[:, 6] > 0.5


def bars_overlapping_invalid(
    num_bars: int,
    invalid_intervals: Sequence[tuple[int, int]] | None,
) -> np.ndarray:
    """Return boolean `(num_bars,)` mask where True marks bars overlapping any `[a, b)` interval."""
    if num_bars <= 0:
        raise ValueError(f"num_bars must be positive, got {num_bars}")
    out = np.zeros(num_bars, dtype=bool)
    if not invalid_intervals:
        return out
    total_ticks = num_bars * _TICKS_PER_BAR
    for a, b in invalid_intervals:
        lo = max(0, int(a))
        hi = min(total_ticks, int(b))
        if lo >= hi:
            continue
        b_lo = lo // _TICKS_PER_BAR
        b_hi = (hi - 1) // _TICKS_PER_BAR
        out[b_lo : b_hi + 1] = True
    return out


def sharpen_ssm(
    sim: np.ndarray,
    floor: float = SSM_SHARPEN_FLOOR,
) -> np.ndarray:
    """Sharpen cosine similarity via `relu(S - floor) / (1 - floor)` clamped to `[0, 1]`."""
    if not (0.0 <= floor < 1.0):
        raise ValueError(f"floor must be in [0, 1), got {floor}")
    scale = 1.0 / (1.0 - float(floor))
    out = np.maximum(sim.astype(np.float32, copy=False) - float(floor), 0.0) * scale
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _pool_valid_beats(
    feat: np.ndarray,
    frame_valid: np.ndarray,
    num_bars: int,
    frames_per_bar: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool valid frames into `(num_bars, 4, D)` beats; mark silent/unpadded beats invalid."""
    f_per_beat = frames_per_bar // _BEATS_PER_BAR
    dim = feat.shape[-1]
    xr = feat.reshape(num_bars, _BEATS_PER_BAR, f_per_beat, dim)
    if bool(frame_valid.all()):
        pooled = xr.mean(axis=2, dtype=np.float32)
        beat_has_frames = np.ones((num_bars, _BEATS_PER_BAR), dtype=bool)
    else:
        vr = frame_valid.reshape(num_bars, _BEATS_PER_BAR, f_per_beat)
        cnt = vr.sum(axis=2, keepdims=True)
        pooled = (xr.astype(np.float32, copy=False) * vr[..., None]).sum(axis=2, dtype=np.float32)
        pooled /= np.maximum(cnt, 1).astype(np.float32)
        beat_has_frames = cnt[..., 0] > 0

    # Zero-norm beats carry no acoustic information and must not skew per-song stats
    raw_norm = np.linalg.norm(pooled, axis=-1)
    beat_valid = beat_has_frames & (raw_norm > _NORM_EPS)
    if not bool(beat_valid.all()):
        pooled = np.where(beat_valid[..., None], pooled, 0.0)
    return pooled, beat_valid


def _standardize_and_l2_bars(
    beat_feat: np.ndarray,
    beat_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-song per-dim z-score across valid beats, then flatten 4 beats/bar and L2-normalize."""
    num_bars, n_beats, dim = beat_feat.shape
    flat = beat_feat.reshape(num_bars * n_beats, dim)
    fmask = beat_valid.reshape(num_bars * n_beats)
    n_valid = int(fmask.sum())

    if n_valid >= 2:
        valid_rows = flat[fmask]
        mu = valid_rows.mean(axis=0, keepdims=True)
        sd = valid_rows.std(axis=0, keepdims=True)
        # Constant channels (e.g. silent vocal stem) stay zero instead of amplifying fp16 jitter
        active_dim = sd > _STD_EPS
        safe_sd = np.where(active_dim, sd, 1.0)
        normed = np.where(active_dim, (flat - mu) / safe_sd, 0.0)
        normed = np.where(fmask[:, None], normed, 0.0)
    elif n_valid == 1:
        # Single valid beat has zero cross-beat variance; retain raw direction without centering
        normed = np.where(fmask[:, None], flat, 0.0)
    else:
        normed = np.zeros_like(flat)

    bar_vec = normed.reshape(num_bars, n_beats * dim)
    bar_norm = np.linalg.norm(bar_vec, axis=1, keepdims=True)
    bar_valid = beat_valid.any(axis=1) & (bar_norm[:, 0] > _NORM_EPS)
    bar_vec = np.where(bar_valid[:, None], bar_vec / np.maximum(bar_norm, 1e-8), 0.0)
    return bar_vec.astype(np.float32, copy=False), bar_valid


def _phrase_4bar_align(
    s1: np.ndarray,
    bar_audio_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute border-blur-free `S_lead4`, `S_trail4`, and `S_p4 = max(S_lead4, S_trail4)`."""
    B = s1.shape[0]
    valid_pair = bar_audio_valid[:, None] & bar_audio_valid[None, :]
    s1_clean = np.where(valid_pair, s1, 0.0).astype(np.float32, copy=False)
    vp_f = valid_pair.astype(np.float32)

    lead_num = np.zeros((B, B), dtype=np.float32)
    lead_den = np.zeros((B, B), dtype=np.float32)
    trail_num = np.zeros((B, B), dtype=np.float32)
    trail_den = np.zeros((B, B), dtype=np.float32)

    max_off = min(4, B)
    for o in range(max_off):
        if o == 0:
            lead_num += s1_clean
            lead_den += vp_f
            trail_num += s1_clean
            trail_den += vp_f
        else:
            lead_num[: B - o, : B - o] += s1_clean[o:, o:]
            lead_den[: B - o, : B - o] += vp_f[o:, o:]
            trail_num[o:, o:] += s1_clean[: B - o, : B - o]
            trail_den[o:, o:] += vp_f[: B - o, : B - o]

    lead_ok = valid_pair & (lead_den > 0.0)
    trail_ok = valid_pair & (trail_den > 0.0)
    s_lead4 = np.where(lead_ok, lead_num / np.maximum(lead_den, 1.0), 0.0)
    s_trail4 = np.where(trail_ok, trail_num / np.maximum(trail_den, 1.0), 0.0)
    s_lead4 = np.clip(s_lead4, -1.0, 1.0).astype(np.float32, copy=False)
    s_trail4 = np.clip(s_trail4, -1.0, 1.0).astype(np.float32, copy=False)
    s_p4 = np.maximum(s_lead4, s_trail4)
    return s_lead4, s_trail4, s_p4


def _compute_bar_energy(
    acoustic: np.ndarray,
    audio_valid: np.ndarray,
    bar_audio_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute robustly normalized per-bar acoustic energy and `[0, 1]` percentile rank."""
    B = bar_audio_valid.shape[0]
    ac_f = acoustic.reshape(B, _TICKS_PER_BAR, ACOUSTIC_DIM).astype(np.float32, copy=False)
    frame_norms = np.linalg.norm(ac_f, axis=-1)  # (B, 96)
    vr = audio_valid.reshape(B, _TICKS_PER_BAR)
    cnt = vr.sum(axis=1)
    raw_e = (frame_norms * vr).sum(axis=1) / np.maximum(cnt, 1).astype(np.float32)

    energy_norm = np.zeros(B, dtype=np.float32)
    energy_rank = np.zeros(B, dtype=np.float32)
    valid_idx = np.flatnonzero(bar_audio_valid)
    if len(valid_idx) == 0:
        return energy_norm, energy_rank

    ev = raw_e[valid_idx]
    if len(valid_idx) >= 2:
        q25, med, q75 = np.percentile(ev, [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)
        if iqr > _STD_EPS:
            energy_norm[valid_idx] = np.clip((ev - float(med)) / iqr, -5.0, 5.0).astype(np.float32)
        else:
            sd = float(ev.std())
            if sd > _STD_EPS:
                energy_norm[valid_idx] = np.clip((ev - float(med)) / sd, -5.0, 5.0).astype(np.float32)
        # Mid-rank percentile in [0, 1] for tie stability
        less = (ev[:, None] > ev[None, :]).sum(axis=1).astype(np.float32)
        equal = (ev[:, None] == ev[None, :]).sum(axis=1).astype(np.float32)
        ranks = less + 0.5 * (equal - 1.0)
        energy_rank[valid_idx] = ranks / float(len(valid_idx) - 1)
    else:
        energy_rank[valid_idx] = 0.5
    return energy_norm, energy_rank


def _compute_macro_summary(
    s1: np.ndarray,
    s_p4: np.ndarray,
    bar_audio_valid: np.ndarray,
    bar_energy: np.ndarray,
    energy_rank: np.ndarray,
    *,
    match_floor: float = SSM_SHARPEN_FLOOR,
    repeat_threshold: float = SSM_REPEAT_CNT_THRESHOLD,
) -> np.ndarray:
    """Compute `(B, 10)` bidirectional whole-song macro summary (Section 3.2)."""
    B = s1.shape[0]
    summary = np.zeros((B, MACRO_SUMMARY_DIM), dtype=np.float32)
    rel_pos = np.arange(B, dtype=np.float32) / float(max(1, B - 1))
    summary[:, 8] = rel_pos
    summary[:, 9] = energy_rank

    if B == 0:
        return summary
    valid_pairs = bar_audio_valid[:, None] & bar_audio_valid[None, :]
    indices = np.arange(B)
    delta = indices[None, :] - indices[:, None]
    # Keep source bars in ascending order so tied matches choose the same first bar.
    for start, direction in ((0, -1), (4, 1)):
        mask = valid_pairs & (direction * delta >= 4)
        eligible = np.where(mask, s_p4, -np.inf)
        best = eligible.argmax(axis=1)
        best_p4 = eligible[indices, best]
        summary[:, start] = np.max(s1, axis=1, where=mask, initial=0.0).clip(max=1.0)
        summary[:, start + 1] = best_p4.clip(0.0, 1.0)
        matched = best_p4.astype(np.float64) >= match_floor
        summary[matched, start + 2] = direction * (bar_energy[best[matched]] - bar_energy[matched])
        counts = (mask & (s_p4 >= repeat_threshold)).sum(axis=1)
        summary[:, start + 3] = np.minimum(counts / 4.0, 1.0)

    return summary


def compute_audio_ssm(
    mert: np.ndarray,
    acoustic: np.ndarray,
    audio_valid: np.ndarray | None = None,
    *,
    invalid_intervals: Sequence[tuple[int, int]] | None = None,
    invalid_source_bars: np.ndarray | None = None,
    sharpen_floor: float = SSM_SHARPEN_FLOOR,
    repeat_threshold: float = SSM_REPEAT_CNT_THRESHOLD,
) -> AudioSSMResult:
    """Compute whole-song audio self-similarity matrices and 10-dim macro summary.

    Args:
        mert: `(B*48, 768)` beat-aligned MERT features.
        acoustic: `(B*96, 100)` beat-aligned Demucs acoustic features.
        audio_valid: Optional `(B*96,)` boolean mask of in-bounds audio frames
            (e.g. `meta[:, 6] > 0.5`). Padding frames (`False`) never enter stats.
        invalid_intervals: Optional multi-finger invalid tick intervals `[(a, b), ...]`.
        invalid_source_bars: Optional `(B,)` boolean mask merged with `invalid_intervals`.
        sharpen_floor: Floor `theta` in `relu(S - theta) / (1 - theta)`.
        repeat_threshold: `S_p4` threshold for `past_repeat_cnt` / `fut_repeat_cnt`.
    """
    mert_arr = np.asarray(mert)
    ac_arr = np.asarray(acoustic)
    if ac_arr.ndim != 2 or ac_arr.shape[1] != ACOUSTIC_DIM:
        raise ValueError(f"Expected acoustic shape (B*96, {ACOUSTIC_DIM}), got {ac_arr.shape}")
    if ac_arr.shape[0] == 0 or ac_arr.shape[0] % _TICKS_PER_BAR != 0:
        raise ValueError(f"acoustic length must be a positive multiple of 96, got {ac_arr.shape[0]}")
    num_bars = ac_arr.shape[0] // _TICKS_PER_BAR
    if mert_arr.shape != (num_bars * _MERT_PER_BAR, MERT_DIM):
        raise ValueError(
            f"Expected mert shape ({num_bars * _MERT_PER_BAR}, {MERT_DIM}), got {mert_arr.shape}"
        )

    if audio_valid is None:
        av = np.ones(num_bars * _TICKS_PER_BAR, dtype=bool)
    else:
        av = np.asarray(audio_valid, dtype=bool)
        if av.shape != (num_bars * _TICKS_PER_BAR,):
            raise ValueError(
                f"Expected audio_valid shape ({num_bars * _TICKS_PER_BAR},), got {av.shape}"
            )

    if not np.isfinite(mert_arr).all() or not np.isfinite(ac_arr).all():
        raise ValueError("Non-finite values detected in mert or acoustic features")

    inv_bars = bars_overlapping_invalid(num_bars, invalid_intervals)
    if invalid_source_bars is not None:
        isb = np.asarray(invalid_source_bars, dtype=bool)
        if isb.shape != (num_bars,):
            raise ValueError(f"Expected invalid_source_bars shape ({num_bars},), got {isb.shape}")
        inv_bars = inv_bars | isb

    # Exact frame alignment: align_dense_features samples MERT at acoustic ticks [::2]
    mert_valid = av[::2]
    mert_beats, mert_bvalid = _pool_valid_beats(mert_arr, mert_valid, num_bars, _MERT_PER_BAR)
    ac_beats, ac_bvalid = _pool_valid_beats(ac_arr, av, num_bars, _TICKS_PER_BAR)
    mel_beats = ac_beats[..., MELODY_ACOUSTIC_START:MELODY_ACOUSTIC_END]
    mel_raw_norm = np.linalg.norm(mel_beats, axis=-1)
    mel_bvalid = ac_bvalid & (mel_raw_norm > _NORM_EPS)
    if not bool(mel_bvalid.all()):
        mel_beats = np.where(mel_bvalid[..., None], mel_beats, 0.0)

    v_mert, ok_mert = _standardize_and_l2_bars(mert_beats, mert_bvalid)
    v_ac, ok_ac = _standardize_and_l2_bars(ac_beats, ac_bvalid)
    v_mel, ok_mel = _standardize_and_l2_bars(mel_beats, mel_bvalid)

    v_comb = np.concatenate(
        (W_MERT * v_mert, W_ACOUSTIC * v_ac, W_MEL * v_mel),
        axis=1,
    )
    comb_norm = np.linalg.norm(v_comb, axis=1, keepdims=True)
    bar_audio_valid = (ok_mert | ok_ac | ok_mel) & (comb_norm[:, 0] > _NORM_EPS)
    v_comb = np.where(bar_audio_valid[:, None], v_comb / np.maximum(comb_norm, 1e-8), 0.0).astype(
        np.float32, copy=False
    )

    valid_pair = bar_audio_valid[:, None] & bar_audio_valid[None, :]
    s1 = np.clip(v_comb @ v_comb.T, -1.0, 1.0).astype(np.float32, copy=False)
    s1 = np.where(valid_pair, s1, 0.0).astype(np.float32, copy=False)

    s_lead4, s_trail4, s_p4 = _phrase_4bar_align(s1, bar_audio_valid)

    s1_sharp = np.where(valid_pair, sharpen_ssm(s1, sharpen_floor), 0.0).astype(np.float32, copy=False)
    s_p4_sharp = np.where(valid_pair, sharpen_ssm(s_p4, sharpen_floor), 0.0).astype(
        np.float32, copy=False
    )

    # Source-key masking: zero columns k overlapping invalid_ticks
    src_keep = (~inv_bars)[None, :]
    s1_src = np.where(src_keep, s1_sharp, 0.0).astype(np.float32, copy=False)
    valid_source = valid_pair & src_keep
    s_lead4_src = np.where(valid_source, sharpen_ssm(s_lead4, sharpen_floor), 0.0).astype(np.float32, copy=False)
    s_trail4_src = np.where(valid_source, sharpen_ssm(s_trail4, sharpen_floor), 0.0).astype(np.float32, copy=False)
    s_p4_src = np.where(src_keep, s_p4_sharp, 0.0).astype(np.float32, copy=False)

    bar_energy, energy_rank = _compute_bar_energy(ac_arr, av, bar_audio_valid)
    macro_summary = _compute_macro_summary(
        s1,
        s_p4,
        bar_audio_valid,
        bar_energy,
        energy_rank,
        match_floor=sharpen_floor,
        repeat_threshold=repeat_threshold,
    )

    return AudioSSMResult(
        num_bars=num_bars,
        bar_audio_valid=bar_audio_valid,
        invalid_source_bars=inv_bars,
        bar_energy=bar_energy,
        S1=s1,
        S_lead4=s_lead4,
        S_trail4=s_trail4,
        S_p4=s_p4,
        S1_sharp=s1_sharp,
        S_p4_sharp=s_p4_sharp,
        S1_src=s1_src,
        S_lead4_src=s_lead4_src,
        S_trail4_src=s_trail4_src,
        S_p4_src=s_p4_src,
        bar_macro_summary=macro_summary,
    )


def compute_window_pair_audio_sim(
    s1: np.ndarray,
    bar_audio_valid: np.ndarray,
    start_a: int,
    start_b: int,
    length: int,
) -> float:
    """Mean aligned single-bar similarity between `[start_a, start_a+length)` and `[start_b, start_b+length)`."""
    B = s1.shape[0]
    if length <= 0 or start_a < 0 or start_b < 0 or start_a + length > B or start_b + length > B:
        raise ValueError(
            f"Out-of-bounds window pair: B={B}, start_a={start_a}, start_b={start_b}, length={length}"
        )
    idx_a = np.arange(start_a, start_a + length)
    idx_b = np.arange(start_b, start_b + length)
    valid = bar_audio_valid[idx_a] & bar_audio_valid[idx_b]
    if not bool(valid.any()):
        return 0.0
    return float(s1[idx_a[valid], idx_b[valid]].mean())
