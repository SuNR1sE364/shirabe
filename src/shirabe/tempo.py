"""Automatic BPM, phase/AudioOffset, and multi-BPM BeatGrid estimation for arbitrary audio."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .aff_parser import parse_aff_file
from .audio_features import DenseAudioFeatures
from .beat_grid import BeatGrid, BeatSegment, build_beat_grid


@dataclass(frozen=True)
class TempoEstimationResult:
    """Estimated musical beat grid, AudioOffset, bar count, active bounds, and alignment diagnostics."""

    grid: BeatGrid
    audio_offset_ms: int
    num_bars: int
    audio_duration_sec: float
    active_audio_end_sec: float
    max_chart_ms: int
    mode: str  # "manual_constant" | "manual_timings" | "auto_constant" | "auto_multi_bpm"
    primary_bpm: float
    onset_alignment_ratio: float
    segments_summary: list[dict[str, float]]


def detect_active_audio_bounds(
    audio_path: str | Path,
    rel_db_thresh: float = -45.0,
    frame_ms: float = 50.0,
) -> tuple[float, float, float]:
    """Detect audible [active_start_sec, active_end_sec] and total duration_sec via short-time RMS.

    Frames whose RMS falls below `rel_db_thresh` dB relative to track peak RMS are treated as
    leading/trailing silence.
    """
    import soundfile as sf

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError(f"Decoded empty audio from {audio_path}")
    mono = data.mean(axis=1)
    duration_sec = float(len(mono)) / float(sr)
    step = max(1, int(round((frame_ms / 1000.0) * float(sr))))
    n_frames = len(mono) // step
    if n_frames == 0:
        return (0.0, duration_sec, duration_sec)
    rms = np.sqrt(np.mean(mono[: n_frames * step].reshape(n_frames, step) ** 2, axis=1))
    peak = float(np.max(rms))
    if peak <= 1e-8:
        return (0.0, duration_sec, duration_sec)
    thresh = peak * (10.0 ** (float(rel_db_thresh) / 20.0))
    active = np.nonzero(rms >= thresh)[0]
    if len(active) == 0:
        return (0.0, duration_sec, duration_sec)
    start_sec = float(active[0]) * (float(step) / float(sr))
    end_sec = min(duration_sec, float(active[-1] + 1) * (float(step) / float(sr)))
    return (start_sec, end_sec, duration_sec)


def _detect_active_onset_end_sec(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    audio_duration_sec: float,
    tail_pad_sec: float = 1.0,
) -> float:
    """Estimate active audio end time from an onset envelope when raw audio RMS is unavailable."""
    if len(onset_env) == 0 or len(times_sec) == 0:
        return float(audio_duration_sec)
    p95 = float(np.percentile(onset_env, 95))
    if p95 <= 1e-8:
        return float(audio_duration_sec)
    thresh = max(0.08 * p95, 1e-6)
    active = np.nonzero(onset_env >= thresh)[0]
    if len(active) == 0:
        return float(audio_duration_sec)
    last_t = float(times_sec[int(active[-1])])
    return min(float(audio_duration_sec), last_t + float(tail_pad_sec))


def _smooth_onset_for_scoring(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    sigma_sec: float = 0.008,
) -> np.ndarray:
    """Convolve onset envelope with a narrow Gaussian kernel (sigma~8ms) for sharp phase-sensitive scoring."""
    if len(onset_env) < 3 or len(times_sec) < 2:
        return np.asarray(onset_env, dtype=np.float64)
    dt = float(np.median(np.diff(times_sec)))
    if dt <= 1e-6:
        return np.asarray(onset_env, dtype=np.float64)
    rad = max(1, int(round(3.0 * sigma_sec / dt)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64) * dt
    kern = np.exp(-0.5 * (xs / sigma_sec) ** 2)
    kern /= float(kern.sum())
    return np.convolve(np.asarray(onset_env, dtype=np.float64), kern, mode="same")


def _segment_grid_alignment_score(
    smooth_onset: np.ndarray,
    times_sec: np.ndarray,
    start_aud_sec: float,
    end_aud_sec: float,
    bpm: float,
) -> tuple[float, int]:
    """Evaluate volume-invariant phase-locked half-beat onset alignment ratio inside [start, end]."""
    if end_aud_sec <= start_aud_sec + 0.1 or len(smooth_onset) == 0 or len(times_sec) < 2:
        return (0.0, 0)
    half_period = 30.0 / float(bpm)
    n_half = int(math.floor((end_aud_sec - start_aud_sec) / half_period)) + 1
    if n_half <= 0:
        return (0.0, 0)
    t_pts = start_aud_sec + np.arange(n_half, dtype=np.float64) * half_period
    valid = (t_pts >= float(times_sec[0])) & (t_pts <= float(times_sec[-1]))
    t_pts = t_pts[valid]
    if len(t_pts) == 0:
        return (0.0, 0)

    # Normalize by the segment's own mean onset energy so loud vs quiet passages never bias split points
    i0 = int(np.searchsorted(times_sec, start_aud_sec, side="left"))
    i1 = int(np.searchsorted(times_sec, end_aud_sec, side="right"))
    seg_mean = float(np.mean(smooth_onset[i0:i1])) if i1 > i0 else float(np.mean(smooth_onset))
    if seg_mean <= 1e-12:
        return (0.0, 0)

    vals = np.interp(t_pts, times_sec, smooth_onset)
    weights = np.where((np.arange(len(vals)) % 2) == 0, 1.0, 0.45)
    ratio = float(np.sum(vals * weights) / np.sum(weights)) / seg_mean
    return (ratio, len(vals))


def _refine_anchored_bpm(
    smooth_onset: np.ndarray,
    times_sec: np.ndarray,
    start_aud_sec: float,
    end_aud_sec: float,
    coarse_bpm: float,
    search_radius: float = 1.5,
    step: float = 0.05,
    max_snap_drift_sec: float = 0.010,
    snap_keep_ratio: float = 0.992,
) -> tuple[float, float]:
    """Refine segment BPM while strictly locking its phase to `start_aud_sec`."""
    lo = max(50.0, float(coarse_bpm) - search_radius)
    hi = min(300.0, float(coarse_bpm) + search_radius)
    best_sc = -1.0
    best_bpm = float(coarse_bpm)
    for cand in np.arange(lo, hi + 1e-9, step):
        sc, n = _segment_grid_alignment_score(
            smooth_onset, times_sec, start_aud_sec, end_aud_sec, float(cand)
        )
        if n > 0 and sc > best_sc:
            best_sc = sc
            best_bpm = float(cand)

    # Drift-bounded snap to integer / 0.5 BPM: never introduce > max_snap_drift_sec across the segment
    seg_dur = max(1.0, float(end_aud_sec) - float(start_aud_sec))
    max_snap_bpm = min(0.20, (max_snap_drift_sec / seg_dur) * best_bpm)
    snapped_int = round(best_bpm)
    snapped_half = round(best_bpm * 2.0) / 2.0
    for cand_snap in (snapped_int, snapped_half):
        if abs(cand_snap - best_bpm) <= max_snap_bpm:
            sc_snap, n_snap = _segment_grid_alignment_score(
                smooth_onset, times_sec, start_aud_sec, end_aud_sec, float(cand_snap)
            )
            if n_snap > 0 and sc_snap >= snap_keep_ratio * best_sc:
                return (float(cand_snap), sc_snap)
    return (round(best_bpm, 2), best_sc)


def onset_envelope_from_dense_features(dense: DenseAudioFeatures) -> tuple[np.ndarray, np.ndarray]:
    """Build a sharp multi-stem rhythmic onset envelope from Demucs dense features.

    Channel layout in `dense.acoustic_dense` (100 dims):
      - [64, 65]: drums flux, drums local peak
      - [66, 67]: bass flux, bass local peak
      - [68, 69]: vocals flux, vocals local peak
      - [70, 71]: other flux, other local peak
    """
    ac = np.asarray(dense.acoustic_dense, dtype=np.float32)
    times = np.asarray(dense.acoustic_times_sec, dtype=np.float64)
    if ac.ndim != 2 or ac.shape[1] < 72:
        raise ValueError(f"Unexpected acoustic_dense shape: {ac.shape}")

    drums = 0.55 * ac[:, 64] + 0.45 * ac[:, 65]
    bass = 0.55 * ac[:, 66] + 0.45 * ac[:, 67]
    vocals = 0.55 * ac[:, 68] + 0.45 * ac[:, 69]
    other = 0.55 * ac[:, 70] + 0.45 * ac[:, 71]

    # Weight drums highest when present, while retaining melodic/bass attacks for drumless intros
    env = 0.55 * drums + 0.15 * bass + 0.08 * vocals + 0.22 * other
    env = np.maximum(env, 0.0).astype(np.float64)
    return env, times


def _build_comb_kernel(n_bins: int = 48) -> np.ndarray:
    """Rhythmic comb kernel emphasizing beat (0), eighth (1/2), and sixteenth (1/4, 3/4) attacks."""
    k = np.zeros(n_bins, dtype=np.float64)
    # Beat peak (width ±1 bin = ±2% of beat)
    k[0] = 1.00
    k[1] = 0.45
    k[-1] = 0.45
    # Half-beat (8th note)
    half = n_bins // 2
    k[half] = 0.50
    k[half - 1] = 0.20
    k[half + 1] = 0.20
    # Quarter-beats (16th notes)
    q1 = n_bins // 4
    q3 = (3 * n_bins) // 4
    k[q1] = 0.22
    k[q3] = 0.22
    return k


_COMB_KERNEL_48 = _build_comb_kernel(48)
_COMB_KERNEL_48_FFT_CONJ = np.conj(np.fft.rfft(_COMB_KERNEL_48))


def _tempo_prior_weight(bpm: float, center_bpm: float = 160.0, sigma_oct: float = 0.55) -> float:
    """Gentle log-normal prior preferring canonical Arcaea beat tempos (~110-220 BPM)."""
    d = math.log2(max(bpm, 1.0) / center_bpm)
    return math.exp(-0.5 * (d / sigma_oct) ** 2)


def _comb_score_and_phase(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    bpm: float,
    n_bins: int = 48,
) -> tuple[float, float, float]:
    """Evaluate rhythmic comb alignment score, optimal phase (sec), and beat-vs-offbeat ratio."""
    period = 60.0 / float(bpm)
    phase = (times_sec / period) % 1.0
    bins = np.floor(phase * n_bins).astype(np.int64) % n_bins
    hist = np.bincount(bins, weights=onset_env, minlength=n_bins)
    mean_h = float(hist.mean())
    if mean_h <= 1e-12:
        return (0.0, 0.0, 0.0)

    if n_bins == 48:
        conv = np.fft.irfft(np.fft.rfft(hist) * _COMB_KERNEL_48_FFT_CONJ, n=48)
    else:
        kern = _build_comb_kernel(n_bins)
        conv = np.fft.irfft(np.fft.rfft(hist) * np.conj(np.fft.rfft(kern)), n=n_bins)

    best_bin = int(np.argmax(conv))
    # Normalize by kernel weight sum & mean histogram density -> dimensionless peak concentration
    score = float(conv[best_bin]) / (mean_h * float(_COMB_KERNEL_48.sum()) + 1e-12)
    phase_sec = (float(best_bin) / float(n_bins)) * period

    # Beat energy vs half-beat energy at best_bin (helps disambiguate half-time vs double-time)
    half_bin = (best_bin + n_bins // 2) % n_bins
    beat_e = float(hist[best_bin] + 0.5 * hist[(best_bin - 1) % n_bins] + 0.5 * hist[(best_bin + 1) % n_bins])
    half_e = float(hist[half_bin] + 0.5 * hist[(half_bin - 1) % n_bins] + 0.5 * hist[(half_bin + 1) % n_bins])
    half_ratio = half_e / (beat_e + 1e-12)
    return (score, phase_sec, half_ratio)


def _refine_constant_bpm(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    coarse_bpm: float,
    search_radius: float = 1.5,
    step: float = 0.05,
) -> tuple[float, float, float]:
    """Refine BPM around coarse_bpm and softly snap to 0.5 BPM when score is virtually identical."""
    lo = max(50.0, coarse_bpm - search_radius)
    hi = min(300.0, coarse_bpm + search_radius)
    best_sc = -1.0
    best_bpm = coarse_bpm
    best_phase = 0.0
    for cand in np.arange(lo, hi + 1e-9, step):
        sc, ph, _ = _comb_score_and_phase(onset_env, times_sec, float(cand))
        if sc > best_sc:
            best_sc = sc
            best_bpm = float(cand)
            best_phase = ph

    # Fine snap: if nearest 0.5 BPM is within 0.15 BPM and achieves >=99.2% of peak score, snap cleanly
    snapped = round(best_bpm * 2.0) / 2.0
    if abs(snapped - best_bpm) <= 0.15:
        sc_snap, ph_snap, _ = _comb_score_and_phase(onset_env, times_sec, snapped)
        if sc_snap >= 0.992 * best_sc:
            return snapped, ph_snap, sc_snap
    return round(best_bpm, 2), best_phase, best_sc


def estimate_optimal_offset_ms(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    bpm: float,
    beats_per_bar: int = 4,
    prefer_downbeat: bool = True,
) -> int:
    """Estimate optimal AudioOffset (ms) in [0, beat_ms) or [0, bar_ms) for a known constant BPM."""
    period = 60.0 / float(bpm)
    # High-resolution phase scan (1ms steps across one beat)
    n_steps = max(48, int(round(period * 1000.0)))
    n_steps = min(n_steps, 1000)
    _, coarse_phase, _ = _comb_score_and_phase(onset_env, times_sec, bpm, n_bins=48)

    # Fine 1ms scan in ±25ms around coarse_phase
    best_phase = coarse_phase
    best_val = -1.0
    max_t = float(times_sec[-1]) if len(times_sec) else 0.0
    for delta_ms in range(-25, 26):
        cand_ph = (coarse_phase + delta_ms / 1000.0) % period
        n_beats = int(math.floor((max_t - cand_ph) / period)) + 1
        if n_beats <= 0:
            continue
        beat_ts = cand_ph + np.arange(n_beats, dtype=np.float64) * period
        # Sample onset strength on exact beats + 0.5 weight on eighth notes
        eighth_ts = beat_ts + 0.5 * period
        eighth_ts = eighth_ts[eighth_ts <= max_t]
        val = float(np.interp(beat_ts, times_sec, onset_env).mean())
        if len(eighth_ts) > 0:
            val += 0.4 * float(np.interp(eighth_ts, times_sec, onset_env).mean())
        if val > best_val:
            best_val = val
            best_phase = cand_ph

    if not prefer_downbeat or beats_per_bar <= 1:
        return int(round(best_phase * 1000.0))

    # Pick which beat mod beats_per_bar has the strongest downbeat attack
    best_bar_offset = best_phase
    best_db_val = -1.0
    for shift in range(beats_per_bar):
        cand_start = best_phase + shift * period
        if cand_start >= max_t:
            continue
        bar_period = period * beats_per_bar
        n_bars = int(math.floor((max_t - cand_start) / bar_period)) + 1
        if n_bars <= 0:
            continue
        db_ts = cand_start + np.arange(n_bars, dtype=np.float64) * bar_period
        db_val = float(np.interp(db_ts, times_sec, onset_env).mean())
        if db_val > best_db_val:
            best_db_val = db_val
            best_bar_offset = cand_start

    return int(round(best_bar_offset * 1000.0))


def compute_grid_onset_alignment_ratio(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    grid: BeatGrid,
    audio_offset_ms: int,
    audio_duration_sec: float,
) -> float:
    """Measure mean onset energy on grid beats+eighths divided by overall active-audio mean."""
    if len(onset_env) == 0 or len(times_sec) < 2:
        return 0.0
    overall_mean = float(np.mean(onset_env))
    if overall_mean <= 1e-12:
        return 0.0

    max_chart_ms = audio_duration_sec * 1000.0 - float(audio_offset_ms)
    max_beat = max(1.0, grid.ms_to_beat(max_chart_ms))
    # Evaluate on every half-beat (beat + eighth note) with a small ±12ms local max tolerance
    half_beats = np.arange(0.0, max_beat, 0.5, dtype=np.float64)
    t_audio = (grid.beats_to_ms_array(half_beats) + float(audio_offset_ms)) / 1000.0
    valid = (t_audio >= 0.0) & (t_audio <= float(times_sec[-1]))
    t_audio = t_audio[valid]
    if len(t_audio) == 0:
        return 0.0

    dt = float(np.median(np.diff(times_sec)))
    tol_frames = max(1, int(round(0.015 / max(dt, 1e-4))))
    idx = np.clip(np.searchsorted(times_sec, t_audio), 0, len(onset_env) - 1)
    # Local max within ±tol_frames around each grid point
    peaks = np.empty(len(idx), dtype=np.float64)
    n_env = len(onset_env)
    for k, ix in enumerate(idx):
        lo = max(0, int(ix) - tol_frames)
        hi = min(n_env, int(ix) + tol_frames + 1)
        peaks[k] = float(onset_env[lo:hi].max())

    # Weight full beats (even indices) 1.0 and eighth notes (odd indices) 0.5
    weights = np.where((np.arange(len(peaks)) % 2) == 0, 1.0, 0.5)
    weighted_mean = float(np.sum(peaks * weights) / np.sum(weights))
    return weighted_mean / overall_mean


def _estimate_global_constant_bpm(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    bpm_min: float = 75.0,
    bpm_max: float = 240.0,
) -> tuple[float, float, float]:
    """Estimate single best global constant BPM with octave disambiguation."""
    # Step 1: scan coarse 0.5 BPM grid
    raw_scores: list[tuple[float, float, float, float]] = []
    for bpm in np.arange(bpm_min, bpm_max + 1e-9, 0.5):
        sc, ph, half_r = _comb_score_and_phase(onset_env, times_sec, float(bpm))
        # Mild prior keeps musical tempo in canonical Arcaea octave [110, 220]
        weighted = sc * (0.70 + 0.30 * _tempo_prior_weight(float(bpm)))
        raw_scores.append((weighted, sc, float(bpm), half_r))

    raw_scores.sort(key=lambda x: x[0], reverse=True)
    _, best_sc, best_bpm, best_half_r = raw_scores[0]

    # Step 2: check 2x octave if winner landed in half-time (< 118 BPM) and half-beat energy is strong
    if best_bpm < 118.0 and (2.0 * best_bpm) <= bpm_max:
        sc_2x, _, _ = _comb_score_and_phase(onset_env, times_sec, 2.0 * best_bpm)
        if sc_2x >= 0.88 * best_sc and best_half_r >= 0.60:
            best_bpm = 2.0 * best_bpm

    # Step 3: refine to 0.05 BPM (with clean 0.5 BPM snap)
    return _refine_constant_bpm(onset_env, times_sec, best_bpm)


def _estimate_multi_bpm_grid(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    audio_duration_sec: float,
    active_end_sec: float | None = None,
    beats_per_bar: int = 4,
    bpm_min: float = 95.0,
    bpm_max: float = 235.0,
    win_sec: float = 8.0,
    hop_sec: float = 2.0,
    change_penalty: float = 1.8,
    min_segment_sec: float = 6.0,
) -> tuple[BeatGrid, int, list[dict[str, float]]]:
    """Viterbi piecewise-constant BPM tracker with bar-locked phase-aligned segment stitching."""
    eff_end_sec = (
        min(float(audio_duration_sec), float(active_end_sec))
        if active_end_sec is not None
        else _detect_active_onset_end_sec(onset_env, times_sec, audio_duration_sec)
    )
    eff_end_sec = max(min(float(audio_duration_sec), 1.0), eff_end_sec)
    bpb = max(1, int(beats_per_bar))

    bpm_grid = np.arange(bpm_min, bpm_max + 1e-9, 1.0, dtype=np.float64)
    n_bpms = len(bpm_grid)
    prior_w = np.array([0.72 + 0.28 * _tempo_prior_weight(float(b)) for b in bpm_grid], dtype=np.float64)

    # Frame centers strictly inside audible audio [0, eff_end_sec] (never track trailing silence!)
    centers = np.arange(win_sec * 0.5, max(win_sec * 0.5 + 0.1, eff_end_sec - win_sec * 0.25), hop_sec)
    if len(centers) < 2:
        m_act = times_sec <= eff_end_sec
        o_act = onset_env[m_act] if int(m_act.sum()) >= 32 else onset_env
        t_act = times_sec[m_act] if int(m_act.sum()) >= 32 else times_sec
        bpm, _, _ = _estimate_global_constant_bpm(o_act, t_act, bpm_min, bpm_max)
        offset_ms = estimate_optimal_offset_ms(o_act, t_act, bpm, beats_per_bar=bpb)
        grid = BeatGrid([BeatSegment(0.0, bpm, 0.0, float(bpb))])
        return grid, offset_ms, [{"start_ms": 0.0, "end_ms": eff_end_sec * 1000.0, "bpm": bpm, "start_beat": 0.0}]

    n_frames = len(centers)
    scores = np.zeros((n_frames, n_bpms), dtype=np.float64)
    frame_active = np.zeros(n_frames, dtype=bool)
    m_global = times_sec <= eff_end_sec
    active_env_ref = onset_env[m_global] if int(m_global.sum()) >= 32 else onset_env
    global_median_e = float(np.median(active_env_ref)) + 1e-8
    global_mean_e = float(np.mean(active_env_ref)) + 1e-8

    for fi, c_sec in enumerate(centers):
        lo = max(0.0, float(c_sec - win_sec * 0.5))
        hi = min(eff_end_sec, float(c_sec + win_sec * 0.5))
        m = (times_sec >= lo) & (times_sec <= hi)
        t_seg = times_sec[m]
        o_seg = onset_env[m]
        if len(o_seg) < 32 or float(o_seg.mean()) < max(0.15 * global_median_e, 0.08 * global_mean_e):
            continue
        frame_active[fi] = True
        row = np.empty(n_bpms, dtype=np.float64)
        for bi, bpm in enumerate(bpm_grid):
            sc, _, _ = _comb_score_and_phase(o_seg, t_seg, float(bpm))
            row[bi] = sc * prior_w[bi]
        # Z-score normalize per frame so transition penalty is scale-invariant across quiet/loud passages
        std = float(row.std())
        if std > 1e-8:
            scores[fi] = (row - float(row.mean())) / std

    # Viterbi DP: stay at same BPM costs 0; switch BPM costs `change_penalty`.
    # Inactive/silent frames are forced to stay at the previous BPM (no spurious silence switches).
    dp = np.full((n_frames, n_bpms), -1e18, dtype=np.float64)
    back = np.zeros((n_frames, n_bpms), dtype=np.int64)
    dp[0] = scores[0]

    for fi in range(1, n_frames):
        prev = dp[fi - 1]
        if not frame_active[fi]:
            dp[fi] = prev
            back[fi] = np.arange(n_bpms)
            continue
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_idx])

        stay_val = prev
        switch_val = best_prev_val - change_penalty
        use_stay = stay_val >= switch_val
        dp[fi] = np.where(use_stay, stay_val, switch_val) + scores[fi]
        back[fi] = np.where(use_stay, np.arange(n_bpms), best_prev_idx)

    # Backtrack optimal BPM index per frame
    path = np.zeros(n_frames, dtype=np.int64)
    path[-1] = int(np.argmax(dp[-1]))
    for fi in range(n_frames - 2, -1, -1):
        path[fi] = back[fi + 1, path[fi + 1]]

    # Group consecutive frames with identical coarse BPM into segments, tracking active duration
    raw_runs: list[list[float]] = []  # [start_sec, end_sec, coarse_bpm, active_sec]
    run_start_fi = 0
    for fi in range(1, n_frames + 1):
        if fi == n_frames or path[fi] != path[run_start_fi]:
            s_sec = 0.0 if run_start_fi == 0 else float(0.5 * (centers[run_start_fi - 1] + centers[run_start_fi]))
            e_sec = eff_end_sec if fi == n_frames else float(0.5 * (centers[fi - 1] + centers[fi]))
            n_act = int(np.sum(frame_active[run_start_fi:fi]))
            act_sec = float(n_act) * hop_sec
            raw_runs.append([s_sec, e_sec, float(bpm_grid[path[run_start_fi]]), act_sec])
            run_start_fi = fi

    # Merge tiny or silent/low-activity runs into adjacent longer run
    merged: list[list[float]] = []
    for run in raw_runs:
        if merged and abs(run[2] - merged[-1][2]) <= 1.5:
            merged[-1][1] = run[1]
            merged[-1][3] += run[3]
            continue
        if ((run[1] - run[0]) < min_segment_sec or run[3] < min_segment_sec * 0.5) and merged:
            merged[-1][1] = run[1]
            merged[-1][3] += run[3]
            continue
        merged.append(run)
    if len(merged) >= 2 and ((merged[0][1] - merged[0][0]) < min_segment_sec or merged[0][3] < min_segment_sec * 0.5):
        merged[1][0] = 0.0
        merged[1][3] += merged[0][3]
        merged.pop(0)

    # Refine each segment's BPM & phase independently on its active audio slice
    refined_segs: list[tuple[float, float, float, float]] = []  # (start_sec, end_sec, bpm, phase_sec)
    for s_sec, e_sec, c_bpm, _ in merged:
        m = (times_sec >= s_sec) & (times_sec <= min(e_sec, eff_end_sec))
        if int(m.sum()) >= 64:
            r_bpm, r_phase, _ = _refine_constant_bpm(onset_env[m], times_sec[m], c_bpm, search_radius=2.0, step=0.05)
        else:
            r_bpm, r_phase = c_bpm, 0.0
        refined_segs.append((s_sec, e_sec, r_bpm, r_phase))

    # Merge adjacent segments whose refined BPMs converged within 0.6 BPM
    compact: list[tuple[float, float, float, float]] = []
    for seg in refined_segs:
        if compact and abs(seg[2] - compact[-1][2]) <= 0.6:
            prev_s, _, prev_bpm, _ = compact[-1]
            m = (times_sec >= prev_s) & (times_sec <= min(seg[1], eff_end_sec))
            nbpm, nph, _ = _refine_constant_bpm(onset_env[m], times_sec[m], 0.5 * (prev_bpm + seg[2]))
            compact[-1] = (prev_s, seg[1], nbpm, nph)
        else:
            compact.append(seg)

    # Anchor segment 0 with downbeat-aligned AudioOffset
    s0, e0, bpm0, _ = compact[0]
    m0 = (times_sec >= s0) & (times_sec <= min(e0, eff_end_sec))
    if int(m0.sum()) >= 64:
        audio_offset_ms = estimate_optimal_offset_ms(onset_env[m0], times_sec[m0], bpm0, beats_per_bar=bpb)
    else:
        audio_offset_ms = estimate_optimal_offset_ms(onset_env, times_sec, bpm0, beats_per_bar=bpb)

    beat_segments: list[BeatSegment] = [
        BeatSegment(start_ms=0.0, bpm=bpm0, start_beat=0.0, beats_per_bar=float(bpb))
    ]
    smooth_onset = _smooth_onset_for_scoring(onset_env, times_sec, sigma_sec=0.008)

    # Stitch subsequent segments STRICTLY on bar boundaries (cand_beat % bpb == 0) using
    # phase-locked bar selection + bounded prev-BPM micro-tuning + anchored cur-BPM refinement.
    for idx in range(1, len(compact)):
        s_sec, e_sec, bpm_i, phase_i = compact[idx]
        cur_end_aud = min(float(e_sec), eff_end_sec)
        prev = beat_segments[-1]
        prev_start_aud = (prev.start_ms + float(audio_offset_ms)) / 1000.0
        period_i = 60.0 / float(bpm_i)

        approx_chart_ms = s_sec * 1000.0 - float(audio_offset_ms)
        approx_beat = prev.start_beat + (approx_chart_ms - prev.start_ms) * (prev.bpm / 60000.0)
        # Snap center of search to nearest bar boundary strictly after prev.start_beat
        min_bar_beat = int(math.floor(prev.start_beat / bpb) + 1) * bpb
        base_bar_beat = max(min_bar_beat, int(round(approx_beat / bpb)) * bpb)

        search_bars = 2  # ±2 bars around coarse Viterbi boundary
        cand_bar_beats = [
            b
            for b in range(
                max(min_bar_beat, base_bar_beat - search_bars * bpb),
                base_bar_beat + search_bars * bpb + 1,
                bpb,
            )
        ]

        # Fine-tune prev.bpm within ±0.30 BPM (step 0.05) so the bar transition lands phase-locked
        # onto segment i's true beat phase while keeping prev segment alignment intact.
        prev_bpm_cands = np.round(
            np.clip(prev.bpm + np.arange(-0.30, 0.301, 0.05), 50.0, 300.0), 2
        )
        best_obj = -1e18
        best_choice: tuple[int, float, float] | None = None  # (beat, prev_bpm, trans_ms)

        for cand_beat in cand_bar_beats:
            raw_chart_ms = prev.start_ms + (float(cand_beat) - prev.start_beat) * (60000.0 / prev.bpm)
            raw_aud_sec = (raw_chart_ms + float(audio_offset_ms)) / 1000.0
            if raw_aud_sec <= prev_start_aud + 0.5 or raw_aud_sec >= cur_end_aud - 0.5:
                continue
            base_sc_prev, _ = _segment_grid_alignment_score(
                smooth_onset, times_sec, prev_start_aud, raw_aud_sec, prev.bpm
            )

            for pb in prev_bpm_cands:
                pb_f = float(pb)
                cand_chart_ms = prev.start_ms + (float(cand_beat) - prev.start_beat) * (60000.0 / pb_f)
                cand_aud_sec = (cand_chart_ms + float(audio_offset_ms)) / 1000.0
                if cand_aud_sec <= prev_start_aud + 0.5 or cand_aud_sec >= cur_end_aud - 0.5:
                    continue
                sc_prev, n_prev = _segment_grid_alignment_score(
                    smooth_onset, times_sec, prev_start_aud, cand_aud_sec, pb_f
                )
                # Guard: never degrade previous segment alignment by more than 4%
                if base_sc_prev > 0.0 and sc_prev < 0.96 * base_sc_prev:
                    continue
                sc_cur, n_cur = _segment_grid_alignment_score(
                    smooth_onset, times_sec, cand_aud_sec, cur_end_aud, float(bpm_i)
                )
                if n_prev == 0 or n_cur == 0:
                    continue
                # Circular phase error relative to segment i's comb phase
                diff = (cand_aud_sec - phase_i) % period_i
                phase_err = min(diff, period_i - diff)
                phase_bonus = math.exp(-0.5 * (phase_err / 0.015) ** 2)
                # Gentle proximity preference toward Viterbi boundary prevents swallowing adjacent segments
                bar_dist = abs(cand_beat - base_bar_beat) / float(bpb)
                prox_pen = 0.03 * bar_dist
                # Weight by actual segment lengths so long high-clarity segments dominate phase locking
                w_prev = float(n_prev) / float(n_prev + n_cur)
                w_cur = float(n_cur) / float(n_prev + n_cur)
                obj = (w_prev * sc_prev + w_cur * sc_cur) + 0.35 * phase_bonus - prox_pen
                if obj > best_obj:
                    best_obj = obj
                    best_choice = (cand_beat, pb_f, cand_chart_ms)

        if best_choice is None:
            cand_beat = base_bar_beat
            trans_chart_ms = prev.start_ms + (float(cand_beat) - prev.start_beat) * (60000.0 / prev.bpm)
            if trans_chart_ms <= prev.start_ms + 100.0:
                continue
            final_prev_bpm = prev.bpm
        else:
            cand_beat, final_prev_bpm, trans_chart_ms = best_choice

        # Update previous segment BPM with jointly aligned value (if refined)
        if abs(final_prev_bpm - prev.bpm) > 1e-6:
            beat_segments[-1] = BeatSegment(
                start_ms=prev.start_ms,
                bpm=float(final_prev_bpm),
                start_beat=prev.start_beat,
                beats_per_bar=float(bpb),
            )

        # Anchor-locked BPM refinement on segment i starting at exact `trans_aud_sec`
        # Keep tight search radius (±0.50 BPM) so refinement eliminates drift without distorting tempo.
        trans_aud_sec = (trans_chart_ms + float(audio_offset_ms)) / 1000.0
        refined_cur_bpm, _ = _refine_anchored_bpm(
            smooth_onset,
            times_sec,
            start_aud_sec=trans_aud_sec,
            end_aud_sec=cur_end_aud,
            coarse_bpm=float(bpm_i),
            search_radius=0.50,
            step=0.05,
        )
        beat_segments.append(
            BeatSegment(
                start_ms=float(trans_chart_ms),
                bpm=float(refined_cur_bpm),
                start_beat=float(cand_beat),
                beats_per_bar=float(bpb),
            )
        )

    # Final anchor-locked refinement on the very last segment (if single segment was not yet anchored)
    if len(beat_segments) == 1:
        seg0 = beat_segments[0]
        s0_aud = (seg0.start_ms + float(audio_offset_ms)) / 1000.0
        rb0, _ = _refine_anchored_bpm(smooth_onset, times_sec, s0_aud, eff_end_sec, seg0.bpm)
        beat_segments[0] = BeatSegment(seg0.start_ms, rb0, seg0.start_beat, float(bpb))

    grid = BeatGrid(beat_segments)
    summary: list[dict[str, float]] = []
    for i, seg in enumerate(grid.segments):
        end_ms = (
            float(grid.segments[i + 1].start_ms)
            if i + 1 < len(grid.segments)
            else max(seg.start_ms, eff_end_sec * 1000.0 - float(audio_offset_ms))
        )
        summary.append(
            {
                "start_ms": round(float(seg.start_ms), 2),
                "end_ms": round(float(end_ms), 2),
                "bpm": round(float(seg.bpm), 2),
                "start_beat": round(float(seg.start_beat), 2),
            }
        )
    return grid, audio_offset_ms, summary


def estimate_beat_grid(
    onset_env: np.ndarray,
    times_sec: np.ndarray,
    audio_duration_sec: float,
    tempo_mode: str = "auto",
    manual_bpm: float | None = None,
    manual_offset_ms: int | None = None,
    timing_aff_path: str | Path | None = None,
    beats_per_bar: int = 4,
    active_audio_end_sec: float | None = None,
    tail_margin_sec: float = 0.25,
) -> TempoEstimationResult:
    """Build or automatically estimate a BeatGrid + AudioOffset for an arbitrary audio track.

    Args:
        onset_env: 1D rhythmic onset strength array.
        times_sec: 1D timestamps (sec) matching `onset_env`.
        audio_duration_sec: Total audio duration in seconds.
        tempo_mode: "auto" (detect constant vs multi-BPM), "constant", or "dynamic".
        manual_bpm: Optional explicit constant BPM override.
        manual_offset_ms: Optional explicit AudioOffset (ms) override.
        timing_aff_path: Optional .aff file whose timing() events & AudioOffset define the exact grid.
        beats_per_bar: Musical beats per bar (default 4).
        active_audio_end_sec: Optional audible end time (sec) excluding trailing silence.
            If omitted, estimated from `onset_env`.
        tail_margin_sec: Small post-fade margin (sec) allowed after `active_audio_end_sec`
            for final note releases, strictly clamped below total `audio_duration_sec`.
    """
    eff_active_end_sec = (
        min(float(audio_duration_sec), max(0.0, float(active_audio_end_sec)))
        if active_audio_end_sec is not None
        else _detect_active_onset_end_sec(onset_env, times_sec, audio_duration_sec)
    )
    m_act = times_sec <= eff_active_end_sec
    act_env = onset_env[m_act] if int(m_act.sum()) >= 32 else onset_env
    act_times = times_sec[m_act] if int(m_act.sum()) >= 32 else times_sec

    if timing_aff_path is not None:
        aff = parse_aff_file(timing_aff_path)
        main_timings = [t for t in aff.timings if t.group_id == 0]
        grid, _ = build_beat_grid(main_timings, note_times=[])
        audio_offset_ms = int(manual_offset_ms) if manual_offset_ms is not None else int(aff.audio_offset)
        mode = "manual_timings"
        primary_bpm = float(grid.segments[0].bpm)
        summary = [
            {
                "start_ms": round(float(s.start_ms), 2),
                "end_ms": round(
                    float(grid.segments[i + 1].start_ms)
                    if i + 1 < len(grid.segments)
                    else max(s.start_ms, eff_active_end_sec * 1000.0 - float(audio_offset_ms)),
                    2,
                ),
                "bpm": round(float(s.bpm), 2),
                "start_beat": round(float(s.start_beat), 2),
            }
            for i, s in enumerate(grid.segments)
        ]
    elif manual_bpm is not None:
        if manual_bpm <= 0:
            raise ValueError(f"manual_bpm must be positive, got {manual_bpm}")
        bpm = float(manual_bpm)
        grid = BeatGrid([BeatSegment(0.0, bpm, 0.0, float(beats_per_bar))])
        if manual_offset_ms is not None:
            audio_offset_ms = int(manual_offset_ms)
        else:
            audio_offset_ms = estimate_optimal_offset_ms(act_env, act_times, bpm, beats_per_bar=beats_per_bar)
        mode = "manual_constant"
        primary_bpm = bpm
        summary = [
            {
                "start_ms": 0.0,
                "end_ms": round(max(0.0, eff_active_end_sec * 1000.0 - float(audio_offset_ms)), 2),
                "bpm": round(bpm, 2),
                "start_beat": 0.0,
            }
        ]
    else:
        if tempo_mode not in ("auto", "constant", "dynamic"):
            raise ValueError(f"Unsupported tempo_mode: {tempo_mode!r} (expected auto|constant|dynamic)")

        # Constant-BPM candidate (evaluated strictly on audible audio)
        const_bpm, _, _ = _estimate_global_constant_bpm(act_env, act_times)
        const_offset = (
            int(manual_offset_ms)
            if manual_offset_ms is not None
            else estimate_optimal_offset_ms(act_env, act_times, const_bpm, beats_per_bar=beats_per_bar)
        )
        const_grid = BeatGrid([BeatSegment(0.0, const_bpm, 0.0, float(beats_per_bar))])
        const_align = compute_grid_onset_alignment_ratio(
            act_env, act_times, const_grid, const_offset, eff_active_end_sec
        )

        if tempo_mode == "constant":
            grid = const_grid
            audio_offset_ms = const_offset
            mode = "auto_constant"
            primary_bpm = const_bpm
            summary = [
                {
                    "start_ms": 0.0,
                    "end_ms": round(max(0.0, eff_active_end_sec * 1000.0 - float(audio_offset_ms)), 2),
                    "bpm": round(const_bpm, 2),
                    "start_beat": 0.0,
                }
            ]
        else:
            dyn_grid, dyn_offset, dyn_summary = _estimate_multi_bpm_grid(
                onset_env,
                times_sec,
                audio_duration_sec,
                active_end_sec=eff_active_end_sec,
                beats_per_bar=beats_per_bar,
            )
            if manual_offset_ms is not None:
                dyn_offset = int(manual_offset_ms)
            dyn_align = compute_grid_onset_alignment_ratio(
                act_env, act_times, dyn_grid, dyn_offset, eff_active_end_sec
            )

            # In auto mode, adopt multi-BPM only when multiple segments exist AND beat-grid alignment
            # genuinely improves significantly (> +12% relative gain) over constant BPM
            if tempo_mode == "dynamic" or (len(dyn_grid.segments) > 1 and dyn_align > const_align * 1.12):
                grid = dyn_grid
                audio_offset_ms = dyn_offset
                mode = "auto_multi_bpm" if len(dyn_grid.segments) > 1 else "auto_constant"
                longest = max(dyn_summary, key=lambda d: d["end_ms"] - d["start_ms"])
                primary_bpm = float(longest["bpm"])
                summary = dyn_summary
            else:
                grid = const_grid
                audio_offset_ms = const_offset
                mode = "auto_constant"
                primary_bpm = const_bpm
                summary = [
                    {
                        "start_ms": 0.0,
                        "end_ms": round(max(0.0, eff_active_end_sec * 1000.0 - float(audio_offset_ms)), 2),
                        "bpm": round(const_bpm, 2),
                        "start_beat": 0.0,
                    }
                ]

    # Strict hard upper bound in chart time:
    # 1) Never exceed physical audio file end (leave 1ms margin for single-ArcTap 1ms skylines).
    # 2) Never generate notes deep inside trailing silence beyond active_audio_end_sec + tail_margin_sec.
    hard_file_max_chart_ms = max(0, int(math.floor(float(audio_duration_sec) * 1000.0)) - int(audio_offset_ms) - 1)
    active_max_chart_ms = max(
        0, int(round((eff_active_end_sec + max(0.0, float(tail_margin_sec))) * 1000.0)) - int(audio_offset_ms)
    )
    max_chart_ms = min(hard_file_max_chart_ms, active_max_chart_ms)

    # Compute exact number of full bars covering [0, max_chart_ms] (no wasted trailing silence bars)
    total_beats = max(float(beats_per_bar), grid.ms_to_beat(float(max_chart_ms)))
    num_bars = max(1, int(math.ceil(total_beats / float(beats_per_bar))))

    align_ratio = compute_grid_onset_alignment_ratio(
        act_env, act_times, grid, audio_offset_ms, eff_active_end_sec
    )
    return TempoEstimationResult(
        grid=grid,
        audio_offset_ms=int(audio_offset_ms),
        num_bars=num_bars,
        audio_duration_sec=float(audio_duration_sec),
        active_audio_end_sec=round(float(eff_active_end_sec), 3),
        max_chart_ms=int(max_chart_ms),
        mode=mode,
        primary_bpm=float(primary_bpm),
        onset_alignment_ratio=float(align_ratio),
        segments_summary=summary,
    )
