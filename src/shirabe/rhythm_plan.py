"""Stage 1 rhythm-plan interface: RhythmV3 inference, musical and BeatGrid snapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import CHECKPOINT_DIR
from .beat_grid import BeatGrid
from .rhythm.audio import decode
from .rhythm.beat import features as beat_features
from .rhythm.conformer import RhythmV3, decode_onsets, infer
from .rhythm.features import log_mel
from .rhythm.rhythm import peaks
from .rhythm.targets import HEADS

_DEFAULT_RHYTHM_V3_CKPT = CHECKPOINT_DIR / "rhythm.pt"

# Standard musical tick positions inside a 24-tick beat:
#   16th notes: 0, 6, 12, 18
#   12th notes (triplets): 0, 8, 16
#   32nd / 24th notes: multiples of 3 or 4
_TICKS_16TH = np.array([0, 6, 12, 18, 24], dtype=np.float64)
_TICKS_12TH = np.array([0, 8, 16, 24], dtype=np.float64)
_TICKS_FINE = np.array([0, 3, 4, 6, 8, 9, 12, 15, 16, 18, 20, 21, 24], dtype=np.float64)


@dataclass(frozen=True)
class PlannedOnset:
    """One musically snapped Stage-1 onset with soft multi-head hints."""

    bar: int
    pos: int
    time_ms: int
    raw_time_ms: int
    snap_error_ms: float
    onset: float
    tap: float
    arctap: float
    hold: float
    arc: float
    chord: float


@dataclass(frozen=True)
class WindowRhythmPlan:
    """Window-scoped rhythm plan aligned to a 96-tick/bar BeatGrid."""

    start_bar: int
    num_bars: int
    constant: float
    threshold: float
    density_scale: float
    phase_shift_ms: float
    onsets: tuple[PlannedOnset, ...]
    # Continuous end-probability curves sampled onto (num_bars, 96) ticks
    hold_end_grid: np.ndarray  # shape (num_bars, 96), float32
    arc_end_grid: np.ndarray   # shape (num_bars, 96), float32

    def by_bar(self) -> list[dict[int, PlannedOnset]]:
        """Group planned onsets by relative bar index [0..num_bars-1] -> {pos: PlannedOnset}."""
        grouped: list[dict[int, PlannedOnset]] = [{} for _ in range(self.num_bars)]
        for item in self.onsets:
            rel_bar = item.bar - self.start_bar
            if 0 <= rel_bar < self.num_bars:
                grouped[rel_bar][item.pos] = item
        return grouped

    def to_summary_dict(self) -> dict[str, Any]:
        subdiv_counts: dict[str, int] = {"16th": 0, "triplet": 0, "fine": 0, "other": 0}
        for item in self.onsets:
            m = item.pos % 24
            if m % 6 == 0:
                subdiv_counts["16th"] += 1
            elif m % 8 == 0:
                subdiv_counts["triplet"] += 1
            elif m % 3 == 0 or m % 4 == 0:
                subdiv_counts["fine"] += 1
            else:
                subdiv_counts["other"] += 1
        snap_errs = [abs(o.snap_error_ms) for o in self.onsets]
        return {
            "start_bar": self.start_bar,
            "num_bars": self.num_bars,
            "constant": self.constant,
            "threshold": self.threshold,
            "density_scale": self.density_scale,
            "phase_shift_ms": round(self.phase_shift_ms, 2),
            "num_onsets": len(self.onsets),
            "subdivision_counts": subdiv_counts,
            "median_snap_error_ms": round(float(np.median(snap_errs)), 2) if snap_errs else 0.0,
            "max_snap_error_ms": round(float(np.max(snap_errs)), 2) if snap_errs else 0.0,
            "onsets": [asdict(o) for o in self.onsets],
        }


class FrozenRhythmV3:
    """Reuse weights and audio features across difficulties of the same song."""

    def __init__(self, checkpoint=_DEFAULT_RHYTHM_V3_CKPT, device=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("version") != 3 or "calibration" not in state:
            raise ValueError(f"Expected calibrated RhythmV3 checkpoint at {checkpoint}")
        self.calibration = state["calibration"]
        self.checkpoint = Path(checkpoint).resolve()
        self.model = RhythmV3()
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False).to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._path = None

    def features(self, path):
        if path != self._path:
            self._features = beat_features(log_mel(decode(path)).astype(np.float16))
            self._path = path
        return self._features


def run_rhythm_v3_raw(
    audio_path: Path,
    constant: float,
    *,
    checkpoint: Path = _DEFAULT_RHYTHM_V3_CKPT,
    threshold: float | None = None,
    density: float = 1.0,
    device: str | None = None,
    frozen: FrozenRhythmV3 | None = None,
) -> dict[str, Any]:
    """Run RhythmV3 on audio and return full 10ms 8-head scores plus peak-decoded onsets."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RhythmV3 checkpoint not found: {checkpoint}")
    if not (1.0 <= constant <= 12.0):
        raise ValueError(f"RhythmV3 constant must be in [1.0, 12.0], got {constant}")


    if frozen is None:
        frozen = FrozenRhythmV3(checkpoint, device)
    elif frozen.checkpoint != checkpoint.resolve():
        raise ValueError("Supplied frozen model has a different checkpoint")
    calibration = frozen.calibration
    eff_threshold = float(calibration["threshold"] if threshold is None else threshold)
    if not (0.0 < eff_threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {eff_threshold}")
    features = frozen.features(audio_path)
    scores, rates = infer(frozen.model, features, float(constant))
    eff_scale = float(density) * float(calibration["scale"])
    limited = decode_onsets(scores[:, 0], rates, eff_scale)
    peak_indices = peaks(limited, eff_threshold)

    return {
        "scores": scores,  # (T, 8) float32 at 10ms hop, order = HEADS
        "heads": tuple(HEADS),
        "rates": rates,
        "peak_indices": peak_indices,  # 1D int array of 10ms frame indices
        "threshold": eff_threshold,
        "density_scale": eff_scale,
        "constant": float(constant),
    }


def estimate_global_phase_shift_ms(
    peak_times_audio_ms: np.ndarray,
    grid: BeatGrid,
    audio_offset_ms: int,
    tick_shift: int = 0,
    max_shift_ms: int = 25,
) -> float:
    """Estimate constant sub-frame offset (ms) between RhythmV3 10ms peaks and BeatGrid 16ths."""
    if len(peak_times_audio_ms) < 4:
        return 0.0
    best_shift = 0.0
    best_loss = float("inf")
    shift_beats = float(tick_shift) / 24.0
    for shift in sorted(range(-max_shift_ms, max_shift_ms + 1), key=abs):
        chart_ms = peak_times_audio_ms - float(shift) - float(audio_offset_ms)
        # Distance to nearest 16th note in ms (using local beat duration)
        errs = []
        for t in chart_ms:
            b = grid.ms_to_beat(float(t)) + shift_beats
            b16 = round(b * 4.0) / 4.0
            t16 = grid.beat_to_ms(b16 - shift_beats)
            errs.append(min(25.0, abs(float(t) - t16)))
        # Robust trimmed mean (L1 clipped at 25ms) ignores triplets/outliers
        loss = float(np.mean(errs))
        if loss < best_loss:
            best_loss = loss
            best_shift = float(shift)
    return best_shift


def _snap_chart_ms_to_musical_tick(
    chart_ms: float,
    grid: BeatGrid,
    tick_shift: int,
    ticks_per_beat: int = 24,
) -> tuple[int, float]:
    """Snap a chart timestamp (ms) onto a musically clean 96-tick/bar grid position.

    Prefers standard 16th-note subdivisions (0, 6, 12, 18), then triplets (0, 8, 16),
    then 32nd/24th subdivisions (multiples of 3 or 4), avoiding spurious off-grid ticks
    such as tick 1 or tick 13 caused by 10ms frame quantization.
    """
    shift_beats = float(tick_shift) / float(ticks_per_beat)
    beat_f = grid.ms_to_beat(chart_ms) + shift_beats
    beat_floor = int(np.floor(beat_f))

    def _eval_candidates(cands: np.ndarray) -> tuple[int, float]:
        best_tk = 0
        best_err = float("inf")
        for c in cands:
            tk = beat_floor * ticks_per_beat + int(c)
            t_cand = grid.beat_to_ms(float(tk) / float(ticks_per_beat) - shift_beats)
            err = chart_ms - t_cand
            if abs(err) < abs(best_err):
                best_tk = tk
                best_err = err
        return best_tk, best_err

    tk16, err16 = _eval_candidates(_TICKS_16TH)
    tk12, err12 = _eval_candidates(_TICKS_12TH)

    # Local 16th-note duration for tempo-adaptive tolerance
    t_b0 = grid.beat_to_ms(float(beat_floor) - shift_beats)
    t_b1 = grid.beat_to_ms(float(beat_floor + 1) - shift_beats)
    sixteenth_ms = max(35.0, (t_b1 - t_b0) / 4.0)
    tol_16th = min(22.0, 0.36 * sixteenth_ms)

    # Choose triplet only if it beats 16th by a clear margin and is genuinely tight
    if abs(err12) <= 14.0 and abs(err12) < 0.55 * abs(err16) and (tk12 % 6 != 0):
        return tk12, err12
    if abs(err16) <= tol_16th:
        return tk16, err16
    if abs(err12) <= min(20.0, tol_16th):
        return tk12, err12

    tk_fine, err_fine = _eval_candidates(_TICKS_FINE)
    return tk_fine, err_fine


def _project_song(
    raw: dict[str, Any],
    grid: BeatGrid,
    audio_offset_ms: int,
    start_bar: int,
    num_bars: int,
    *,
    tick_shift: int = 0,
    ticks_per_beat: int = 24,
    beats_per_bar: int = 4,
    min_chart_ms: int | None = None,
    max_chart_ms: int | None = None,
    phase_shift_ms: float | None = None,
) -> WindowRhythmPlan:
    """Project RhythmV3 10ms predictions onto a [start_bar, start_bar + num_bars) BeatGrid."""
    tpb = ticks_per_beat * beats_per_bar
    shift_beats = float(tick_shift) / float(ticks_per_beat)
    win_start_ms = grid.beat_to_ms(float(start_bar * beats_per_bar) - shift_beats)
    win_end_ms = grid.beat_to_ms(float((start_bar + num_bars) * beats_per_bar) - shift_beats)

    scores: np.ndarray = raw["scores"]
    peak_indices: np.ndarray = raw["peak_indices"]
    peak_times_aud_ms = peak_indices.astype(np.float64) * 10.0

    if phase_shift_ms is None:
        eff_phase = estimate_global_phase_shift_ms(
            peak_times_aud_ms, grid=grid, audio_offset_ms=audio_offset_ms, tick_shift=tick_shift
        )
    else:
        eff_phase = float(phase_shift_ms)

    # Snap each peak inside the window to a musical tick and deduplicate
    snapped: dict[tuple[int, int], PlannedOnset] = {}
    for frame_idx in peak_indices:
        raw_aud_ms = int(frame_idx) * 10
        adj_chart_ms = float(raw_aud_ms) - eff_phase - float(audio_offset_ms)
        if adj_chart_ms < win_start_ms - 35.0 or adj_chart_ms >= win_end_ms + 25.0:
            continue

        abs_tick, snap_err = _snap_chart_ms_to_musical_tick(
            adj_chart_ms, grid=grid, tick_shift=tick_shift, ticks_per_beat=ticks_per_beat
        )
        bar = abs_tick // tpb
        pos = abs_tick % tpb
        if not (start_bar <= bar < start_bar + num_bars):
            continue

        snapped_ms = int(round(grid.beat_to_ms(float(abs_tick) / float(ticks_per_beat) - shift_beats)))
        if min_chart_ms is not None and snapped_ms < min_chart_ms:
            continue
        if max_chart_ms is not None and snapped_ms > max_chart_ms:
            continue

        sc = scores[int(frame_idx)]
        cand = PlannedOnset(
            bar=int(bar),
            pos=int(pos),
            time_ms=snapped_ms,
            raw_time_ms=raw_aud_ms,
            snap_error_ms=float(snap_err),
            onset=float(sc[0]),
            tap=float(sc[1]),
            arctap=float(sc[2]),
            hold=float(sc[3]),
            arc=float(sc[4]),
            chord=float(sc[5]),
        )
        key = (int(bar), int(pos))
        prev = snapped.get(key)
        if prev is None or cand.onset > prev.onset:
            snapped[key] = cand

    ordered = tuple(snapped[k] for k in sorted(snapped.keys()))

    # Sample hold_end (ch 6) and arc_end (ch 7) curves onto every (rel_bar, pos)
    hold_end_grid = np.zeros((num_bars, tpb), dtype=np.float32)
    arc_end_grid = np.zeros((num_bars, tpb), dtype=np.float32)
    n_frames = scores.shape[0]
    for b in range(num_bars):
        base_tk = (start_bar + b) * tpb
        for p in range(tpb):
            t_chart = grid.beat_to_ms(float(base_tk + p) / float(ticks_per_beat) - shift_beats)
            f_idx = int(round((t_chart + float(audio_offset_ms) + eff_phase) / 10.0))
            if 0 <= f_idx < n_frames:
                # Local max over +-10ms (3 frames) to account for 10ms frame discretization
                lo = max(0, f_idx - 1)
                hi = min(n_frames, f_idx + 2)
                hold_end_grid[b, p] = float(scores[lo:hi, 6].max())
                arc_end_grid[b, p] = float(scores[lo:hi, 7].max())

    return WindowRhythmPlan(
        start_bar=int(start_bar),
        num_bars=int(num_bars),
        constant=float(raw["constant"]),
        threshold=float(raw["threshold"]),
        density_scale=float(raw["density_scale"]),
        phase_shift_ms=float(eff_phase),
        onsets=ordered,
        hold_end_grid=hold_end_grid,
        arc_end_grid=arc_end_grid,
    )


_STARTS = ("TAP_", "ARCTAP", "HOLD_START_", "ARC_START_")
_PLAN_EVENTS = (*_STARTS, "HOLD_END_", "ARC_END_")


def _events(tokens, vocab):
    bar = -1
    for tid in tokens:
        token = vocab.id_to_token[int(tid)]
        if token == "BAR":
            bar += 1
        elif token.startswith("POS_"):
            tick = 96 * bar + int(token[4:])
        elif token.startswith(_PLAN_EVENTS):
            yield tick, token


def onset_ticks(tokens, vocab) -> set[int]:
    """Unique new event starts, relative to the first BAR. Never count a bend."""
    return {t for t, name in _events(tokens, vocab) if name.startswith(_STARTS)}


@dataclass(frozen=True)
class WindowRhythmView:
    plan: WindowRhythmPlan
    rhythm_plan: np.ndarray
    tick_ms: np.ndarray
    tick_valid: np.ndarray
    plan_available: np.ndarray
    target_tick_mask: np.ndarray

    def features(self, must_close: bool) -> dict:
        return dict(rhythm_plan=self.rhythm_plan, tick_ms=self.tick_ms,
                    tick_valid=self.tick_valid, plan_available=self.plan_available,
                    target_tick_mask=self.target_tick_mask, must_close_before_eos=must_close)


@dataclass(frozen=True)
class SongRhythmPlan:
    grid: BeatGrid
    audio_offset_ms: int
    tick_shift: int
    duration_ms: float
    hard: np.ndarray
    available: np.ndarray
    constant: float
    prediction: WindowRhythmPlan | None = None
    # Whole-song probabilities in Charter order. None denotes a hard-only plan.
    soft: np.ndarray | None = None
    probabilities: np.ndarray | None = None

    @classmethod
    def from_cache(cls, path, grid, grid_sig, num_bars, duration_ms, *, soft_hints=False):
        with np.load(path, allow_pickle=False) as data:
            if str(data["grid_sig"]) != grid_sig or data["aligned"].shape != (num_bars * 96, 8):
                raise ValueError(f"Rhythm cache/grid mismatch: {path}")
            offset = int(data["audio_offset"])
            raw = {
                k: data[k]
                for k in ("heads", "scores", "peak_indices", "constant", "threshold", "density_scale")
            }
            plan = cls.from_raw(
                raw,
                grid,
                offset,
                num_bars,
                tick_shift=int(data["tick_shift"]),
                duration_ms=duration_ms,
                phase_shift_ms=float(data["phase"]),
                soft_hints=soft_hints,
                min_chart_ms=-offset,
                max_chart_ms=round(duration_ms) - offset,
            )
            if not np.array_equal(plan.hard, data["hard"]):
                raise ValueError(f"Rhythm replay mismatch: {path}")
            return replace(plan, probabilities=data["aligned"])

    @classmethod
    def from_raw(cls, raw, grid, audio_offset_ms, num_bars, *, tick_shift=0,
                 duration_ms=None, soft_hints=False, **kwargs):
        if "heads" in raw and tuple(raw["heads"]) != (
            "onset", "tap", "arctap", "hold", "arc", "chord", "hold_end", "arc_end"
        ):
            raise ValueError(f"Unexpected RhythmV3 head order: {raw['heads']}")
        pred = _project_song(raw, grid, audio_offset_ms, 0, num_bars, tick_shift=tick_shift, **kwargs)
        hard = np.zeros(num_bars * 96, dtype=bool)
        soft = np.zeros((len(hard), 5), np.float32) if soft_hints else None
        for point in pred.onsets:
            tick = point.bar * 96 + point.pos
            hard[tick] = True
            if soft is not None:
                soft[tick, :3] = point.chord, point.hold, point.arc
        if soft is not None:
            soft[:, 3] = pred.hold_end_grid.ravel()
            soft[:, 4] = pred.arc_end_grid.ravel()
        if duration_ms is None:
            duration_ms = len(raw["scores"]) * 10
        return cls(grid, audio_offset_ms, tick_shift, duration_ms, hard,
                   np.ones_like(hard), pred.constant, pred, soft)

    @classmethod
    def oracle(cls, chart, vocab, *, mirror=False, soft_hints=False):
        bars = chart.mirror_bar_slices if mirror else chart.bar_slices
        hard = np.zeros(chart.num_bars * 96, dtype=bool)
        soft = np.zeros((len(hard), 5), np.float32) if soft_hints else None
        for tick, name in _events(np.concatenate(bars), vocab):
            if name.startswith(_STARTS):
                if soft is not None:
                    # A second independent start at this tick, excluding carries and bends.
                    if hard[tick]:
                        soft[tick, 0] = 1
                    if name.startswith("HOLD_START_"):
                        soft[tick, 1] = 1
                    elif name.startswith("ARC_START_"):
                        soft[tick, 2] = 1
                hard[tick] = True
            elif soft is not None:
                # ARC_END is emitted only on the last segment of a chain.
                soft[tick, 3 if name.startswith("HOLD_END_") else 4] = 1
        return cls(BeatGrid.from_segments_dicts(chart.grid_segments), chart.audio_offset,
                   chart.tick_shift, chart.audio_duration_sec * 1000, hard,
                   np.ones_like(hard), chart.chart_constant, soft=soft)

    def with_sustains(self, plan):
        if plan.num_ticks != len(self.hard):
            raise ValueError("Sustain and rhythm grid lengths differ")
        view = plan.window(0, plan.num_ticks)
        return replace(self, prediction=None, hard=view.hard, available=self.available & view.valid)

    def window(self, start_bar, num_bars, left=2, right=2) -> WindowRhythmView:
        if not (0 <= start_bar < len(self.hard) // 96 and num_bars > 0 and min(left, right) >= 0):
            raise ValueError(f"Invalid window: start={start_bar}, bars={num_bars}, context={left}/{right}")
        lo, hi = start_bar * 96, (start_bar + num_bars) * 96
        ticks = np.arange(lo - left * 96, hi + right * 96)
        ms = self.grid.beats_to_ms_array((ticks - self.tick_shift) / 24)
        inside = (ticks >= 0) & (ticks < len(self.hard))
        valid = inside & (ms + self.audio_offset_ms >= 0) & (ms + self.audio_offset_ms <= self.duration_ms)
        available = inside.copy()
        available[inside] = self.available[ticks[inside]]
        target = inside & (ticks >= lo) & (ticks < hi)
        features = np.zeros((len(ticks), 9), dtype=np.float32)
        features[available, 0] = self.hard[ticks[available]]
        if self.soft is not None:
            known = valid & available
            features[known, 1:6] = self.soft[ticks[known]]
            features[known, 6:9] = 1
        pred = self.prediction
        if pred is None:
            points = tuple(
                PlannedOnset(*divmod(int(ticks[i]), 96), round(ms[i]), round(ms[i]) + self.audio_offset_ms,
                             0., 1., 0., 0., 0., 0., 0.)
                for i in np.flatnonzero(target & (features[:, 0] == 1))
            )
            zeros = np.zeros((num_bars, 96), dtype=np.float32)
            target_bars = min(num_bars, len(self.hard) // 96 - start_bar)
            plan = WindowRhythmPlan(start_bar, target_bars, self.constant, 0., 1., 0., points,
                                    zeros[:target_bars], zeros[:target_bars])
        else:
            sl = slice(start_bar, start_bar + num_bars)
            plan = WindowRhythmPlan(start_bar, min(num_bars, pred.num_bars - start_bar), pred.constant, pred.threshold, pred.density_scale,
                                    pred.phase_shift_ms, tuple(o for o in pred.onsets if start_bar <= o.bar < sl.stop),
                                    pred.hold_end_grid[sl], pred.arc_end_grid[sl])
        return WindowRhythmView(plan, features, ms.astype(np.float32), valid, available, target)


def align_rhythm_raw_to_grid(
    raw: dict[str, Any],
    grid: BeatGrid,
    audio_offset_ms: int,
    num_bars: int,
    *,
    tick_shift: int = 0,
    duration_ms: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, SongRhythmPlan]:
    """Align raw 10ms 8-head RhythmV3 probabilities onto the 96-tick/bar BeatGrid.

    Matches `shirabe-cache-rhythm` bit-for-bit so inference on unseen songs produces the exact
    same (aligned, available, hard, phase) tensors consumed during Sustain Planner training.
    """
    eff_dur = float(len(raw["scores"]) * 10.0) if duration_ms is None else float(duration_ms)
    plan = SongRhythmPlan.from_raw(
        raw,
        grid,
        audio_offset_ms,
        num_bars,
        tick_shift=tick_shift,
        duration_ms=eff_dur,
        min_chart_ms=-int(audio_offset_ms),
        max_chart_ms=round(eff_dur) - int(audio_offset_ms),
    )
    assert plan.prediction is not None
    phase = float(plan.prediction.phase_shift_ms)
    times = grid.beats_to_ms_array((np.arange(len(plan.hard)) - int(tick_shift)) / 24.0)
    frames = np.rint((times + float(audio_offset_ms) + phase) / 10.0).astype(int)
    valid = (frames >= 0) & (frames < len(raw["scores"]))
    aligned = np.zeros((len(frames), 8), dtype=np.float32)
    aligned[valid] = raw["scores"][frames[valid]]
    plan_with_probs = replace(plan, probabilities=aligned)
    return aligned, valid, plan.hard, phase, plan_with_probs


def fuse_grid_onsets(r8, available, hard, threshold, ssm, strength=0.50):
    """Simultaneous residual fusion on the beat grid. Preserve snapped peaks away from crossings."""
    if not 0 <= strength <= 0.5:
        raise ValueError("Fusion strength must be in [0, 0.5]")
    p = r8[:, 0].reshape(-1, 96)
    valid = available.reshape(p.shape).astype(bool)
    fused = r8.copy()
    out = fused[:, 0].reshape(p.shape)
    bars = np.arange(len(p))
    for b in bars:
        if ssm.invalid_source_bars[b]:
            continue
        sim = ssm.S_p4[b]
        candidates = np.flatnonzero((abs(bars - b) >= 16) & (sim >= .55)
                                    & (ssm.S1[b] >= .50) & ~ssm.invalid_source_bars)
        if not candidates.size:
            continue
        src = candidates[np.argsort(-sim[candidates], kind="stable")[:2]]
        weights = np.exp(12 * (sim[src] - sim[src].max()))
        weights /= weights.sum()
        energy = np.maximum(0., 1 - abs(ssm.bar_energy[src] - ssm.bar_energy[b]) / 2)
        w = (weights * energy)[:, None] * valid[src]
        diff = p[src] - p[b]
        w *= abs(diff) <= .45
        out[b] += strength * valid[b] * (w * diff).sum(0)

    before, after = r8[:, 0], fused[:, 0]
    change = (before >= threshold) != (after >= threshold)
    result = hard.copy()
    count = int(hard.sum())
    budget = max(0, (count - 1) // 100)
    # Leave all unaffected physical-frame peaks at their original snapped ticks.
    for t in sorted(np.flatnonzero(change), key=lambda i: -abs(after[i] - before[i])):
        nearby = slice(max(0, t - 2), t + 3)
        add = after[t] >= threshold
        if add and (result[nearby].any() or after[t] < after[nearby].max()):
            continue
        if not add and before[t] < before[nearby].max():
            continue
        delta = int(add) - int(result[t])
        if abs(int(result.sum()) + delta - count) <= budget:
            result[t] = add
    return fused, result


def fuse_audio_onsets(r8, available, hard, threshold, acoustic, mert, meta, invalid=()):
    from .audio_ssm import audio_valid_from_meta, compute_audio_ssm

    n = len(hard)
    ssm = compute_audio_ssm(mert[:n // 2], acoustic[:n], audio_valid_from_meta(meta[:n]),
                            invalid_intervals=invalid)
    return fuse_grid_onsets(r8, available, hard, threshold, ssm)
