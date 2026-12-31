"""Stage 3 end-to-end batched autoregressive generation & objective chart evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
from typing import Any, Sequence

import numpy as np
import torch

from .anti_snowball import AntiSnowballConfig, AntiSnowballTracker
from .audio_ssm import AudioSSMResult, audio_valid_from_meta, compute_audio_ssm
from .beat_grid import BeatGrid
from .graph_weights import GraphWeights
from .cleaner import (
    CleanArcSegment,
    CleanArcTap,
    CleanChart,
    CleanHold,
    CleanTap,
    is_arc_connected,
)
from .constrained_decoding import (
    ChartPhysicsState,
    ConstrainedLogitsProcessor,
    ConstraintVocabTables,
    DecodingConstraintsConfig,
    WindowConstraintState,
)
from .dataset import (
    REGION_TARGET,
    CarryState,
    ChartItem,
    WindowConfig,
    WindowVocab,
    advance_carry_state,
    build_prefix_tokens,
    estimate_window_bpm,
    slice_audio_window,
)
from .rhythm_guided_decoding import (
    RhythmGuidanceConfig,
    RhythmGuidedLogitsProcessor,
    RhythmGuidedWindowState,
)
from .rhythm_plan import SongRhythmPlan
from .rhythm_conditioning import EncoderContext, PlanBatch
from .sustain_plan import SongSustainPlan
from .model import ShirabeModel, DecoderCache


def _object_starts_ms(chart: CleanChart) -> list[int]:
    """Preserve simultaneous objects for NPS, but count each connected arc chain once."""
    times = [t.time for t in chart.taps] + [h.start for h in chart.holds] + [a.time for a in chart.arctaps]
    for color in (0, 1):
        prev = None
        for seg in sorted((s for s in chart.arc_segments if s.color == color), key=lambda s: (s.start, s.end)):
            if prev is None or not is_arc_connected(prev, seg):
                times.append(seg.start)
            prev = seg
    return times


def extract_unique_onsets_ms(chart: CleanChart) -> np.ndarray:
    return np.asarray(sorted(set(_object_starts_ms(chart))), dtype=np.float64)


def count_playable_note_objects(chart: CleanChart) -> int:
    return len(_object_starts_ms(chart))


@dataclass
class DecodeDiagnostics:
    chart: CleanChart
    syntax_errors: int
    total_tokens: int
    incomplete_arg_errors: int = 0
    unclosed_holds: tuple[int, ...] = ()
    unclosed_arcs: tuple[int, ...] = ()
    unmoved_arcs: tuple[int, ...] = ()
    missing_eos: bool = False
    bars_emitted: int = 0
    per_bar_token_counts: tuple[int, ...] = ()
    allow_open_carry: bool = False
    forced_budget_close: bool = False
    forced_budget_bar_flush: bool = False
    forced_budget_eos: bool = False
    forced_final_bar_close: bool = False
    budget_exhausted_bar: int | None = None
    truncation_reasons: tuple[str, ...] = ()

    @property
    def unclosed_object_count(self) -> int:
        return len(self.unclosed_holds) + len(self.unclosed_arcs)

    @property
    def has_unclosed_objects(self) -> bool:
        return (not self.allow_open_carry) and (self.unclosed_object_count > 0)

    @property
    def has_budget_truncation(self) -> bool:
        return bool(self.forced_budget_bar_flush or self.forced_budget_close or self.missing_eos)

    @property
    def has_integrity_failure(self) -> bool:
        return bool(
            self.syntax_errors > 0
            or self.incomplete_arg_errors > 0
            or self.has_unclosed_objects
            or self.has_budget_truncation
            or len(self.unmoved_arcs) > 0
        )


def decode_tokens_with_diagnostics(
    token_ids: Sequence[int],
    vocab: WindowVocab,
    grid: BeatGrid,
    tick_shift: int = 0,
    audio_offset: int = 0,
    bar_offset: int = 0,
    allow_open_carry: bool = False,
    constraint_state: WindowConstraintState | None = None,
) -> DecodeDiagnostics:
    """Decode generated token IDs into a CleanChart with explicit syntax, unclosed-object, and budget diagnostics.

    Unlike silent fallbacks, every malformed argument sequence, unmoved arc, unclosed object on a
    standalone/final window (`allow_open_carry=False`), or forced budget truncation is recorded.
    """
    toks = [vocab.id_to_token[int(i)] for i in token_ids if i not in vocab.struct_ids]
    taps: list[CleanTap] = []
    holds: list[CleanHold] = []
    arctaps: list[CleanArcTap] = []
    arc_segments: list[CleanArcSegment] = []

    active_holds: dict[int, int] = {}
    # color -> (last_tick, x, y, has_moved)
    active_arcs: dict[int, tuple[int, float, float, bool]] = {}
    unmoved_arc_colors: list[int] = []

    bar = -1
    pos = 0
    tpb = vocab.tokenizer.cfg.ticks_per_bar
    i = 0
    n = len(toks)
    syntax_errors = 0
    incomplete_arg_errors = 0
    seen_eos = False
    per_bar_counts: list[int] = []

    def cur_tick() -> int:
        return (max(0, bar) + int(bar_offset)) * tpb + pos

    def tick_to_ms(tk: int) -> int:
        return vocab.tokenizer._tick_to_ms(grid, tk, tick_shift)

    def _inc_bar_toks(cnt: int = 1) -> None:
        if bar >= 0:
            per_bar_counts[bar] += cnt

    while i < n:
        tok = toks[i]
        i += 1
        if tok in ("PAD", "BOS", "CONST_UNK") or tok.startswith("CONST_"):
            continue
        if tok == "EOS":
            seen_eos = True
            break
        if tok == "BAR":
            bar += 1
            pos = 0
            per_bar_counts.append(0)
            continue
        if tok.startswith("POS_"):
            pos = int(tok.split("_")[1])
            _inc_bar_toks(1)
            continue
        if tok.startswith("TAP_"):
            lane = int(tok.split("_")[1])
            taps.append(CleanTap(time=tick_to_ms(cur_tick()), lane=lane))
            _inc_bar_toks(1)
            continue
        if tok.startswith("HOLD_START_"):
            lane = int(tok.split("_")[2])
            active_holds[lane] = cur_tick()
            _inc_bar_toks(1)
            continue
        if tok.startswith("HOLD_END_"):
            lane = int(tok.split("_")[2])
            _inc_bar_toks(1)
            if lane in active_holds:
                s_tk = active_holds.pop(lane)
                s_ms = tick_to_ms(s_tk)
                e_ms = tick_to_ms(cur_tick())
                if e_ms > s_ms:
                    holds.append(CleanHold(start=s_ms, end=e_ms, lane=lane))
                else:
                    syntax_errors += 1
            else:
                syntax_errors += 1
            continue
        if tok == "ARCTAP":
            if i + 1 < n and toks[i].startswith("X_") and toks[i + 1].startswith("Y_"):
                x = vocab.tokenizer.dequantize_x(int(toks[i].split("_")[1]))
                y = vocab.tokenizer.dequantize_y(int(toks[i + 1].split("_")[1]))
                i += 2
                _inc_bar_toks(3)
                arctaps.append(CleanArcTap(time=tick_to_ms(cur_tick()), x=x, y=y))
            else:
                _inc_bar_toks(1)
                syntax_errors += 1
                incomplete_arg_errors += 1
            continue
        if tok.startswith("ARC_START_"):
            color = int(tok.split("_")[2])
            if i + 1 < n and toks[i].startswith("X_") and toks[i + 1].startswith("Y_"):
                x = vocab.tokenizer.dequantize_x(int(toks[i].split("_")[1]))
                y = vocab.tokenizer.dequantize_y(int(toks[i + 1].split("_")[1]))
                i += 2
                _inc_bar_toks(3)
                active_arcs[color] = (cur_tick(), x, y, False)
            else:
                _inc_bar_toks(1)
                syntax_errors += 1
                incomplete_arg_errors += 1
            continue
        if tok.startswith("ARC_MOVE_"):
            color = int(tok.split("_")[2])
            if (
                i + 2 < n
                and toks[i].startswith("EASE_")
                and toks[i + 1].startswith("X_")
                and toks[i + 2].startswith("Y_")
            ):
                easing = toks[i].split("_", 1)[1]
                x2 = vocab.tokenizer.dequantize_x(int(toks[i + 1].split("_")[1]))
                y2 = vocab.tokenizer.dequantize_y(int(toks[i + 2].split("_")[1]))
                i += 3
                _inc_bar_toks(4)
                if color in active_arcs:
                    prev_tk, x1, y1, _ = active_arcs[color]
                    now_tk = cur_tick()
                    t1_ms = tick_to_ms(prev_tk)
                    t2_ms = max(t1_ms, tick_to_ms(now_tk))
                    arc_segments.append(
                        CleanArcSegment(
                            start=t1_ms,
                            end=t2_ms,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            easing=easing,
                            color=color,
                        )
                    )
                    active_arcs[color] = (now_tk, x2, y2, True)
                else:
                    syntax_errors += 1
            else:
                _inc_bar_toks(1)
                syntax_errors += 1
                incomplete_arg_errors += 1
            continue
        if tok.startswith("ARC_END_"):
            color = int(tok.split("_")[2])
            _inc_bar_toks(1)
            if color in active_arcs:
                last_tick, _, _, has_moved = active_arcs.pop(color)
                if has_moved and last_tick != cur_tick():
                    syntax_errors += 1
                if not has_moved:
                    unmoved_arc_colors.append(color)
                    syntax_errors += 1
            else:
                syntax_errors += 1
            continue

        # Unexpected stray argument or control token
        _inc_bar_toks(1)
        syntax_errors += 1

    unclosed_holds = tuple(sorted(active_holds.keys()))
    unclosed_arcs = tuple(sorted(active_arcs.keys()))
    for c, (_, _, _, has_moved) in sorted(active_arcs.items()):
        if (not has_moved) and (not allow_open_carry):
            unmoved_arc_colors.append(c)
    unmoved_arcs = tuple(sorted(set(unmoved_arc_colors)))

    forced_budget_close = False
    forced_budget_bar_flush = False
    forced_budget_eos = False
    forced_final_bar_close = False
    budget_exhausted_bar: int | None = None
    reasons: list[str] = []
    missing_eos = not seen_eos

    if constraint_state is not None:
        cd = constraint_state.get_diagnostics()
        forced_budget_close = bool(cd["forced_budget_close"])
        forced_budget_bar_flush = bool(cd["forced_budget_bar_flush"])
        forced_budget_eos = bool(cd["forced_budget_eos"])
        forced_final_bar_close = bool(cd["forced_final_bar_close"])
        budget_exhausted_bar = cd["budget_exhausted_bar"]  # type: ignore[assignment]
        reasons.extend(str(r) for r in cd["truncation_reasons"])  # type: ignore[union-attr]
        if not bool(cd["finished"]):
            missing_eos = True
    if missing_eos and "missing_eos" not in reasons:
        reasons.append("missing_eos")
    if (not allow_open_carry) and (unclosed_holds or unclosed_arcs) and "unclosed_objects" not in reasons:
        reasons.append("unclosed_objects")
    if incomplete_arg_errors > 0 and "incomplete_arguments" not in reasons:
        reasons.append("incomplete_arguments")

    return DecodeDiagnostics(
        chart=CleanChart(
            audio_offset=audio_offset,
            taps=taps,
            holds=holds,
            arctaps=arctaps,
            arc_segments=arc_segments,
        ),
        syntax_errors=syntax_errors,
        total_tokens=len(token_ids),
        incomplete_arg_errors=incomplete_arg_errors,
        unclosed_holds=unclosed_holds,
        unclosed_arcs=unclosed_arcs,
        unmoved_arcs=unmoved_arcs,
        missing_eos=missing_eos,
        bars_emitted=len(per_bar_counts),
        per_bar_token_counts=tuple(per_bar_counts),
        allow_open_carry=allow_open_carry,
        forced_budget_close=forced_budget_close,
        forced_budget_bar_flush=forced_budget_bar_flush,
        forced_budget_eos=forced_budget_eos,
        forced_final_bar_close=forced_final_bar_close,
        budget_exhausted_bar=budget_exhausted_bar,
        truncation_reasons=tuple(reasons),
    )


def reference_window(
    ch: ChartItem, vocab: WindowVocab, grid: BeatGrid, start_bar: int, num_bars: int,
) -> DecodeDiagnostics:
    """Decode before slicing. Keep real sustain endpoints for connectivity, clip coverage at scoring."""
    end_bar = start_bar + num_bars
    if start_bar < 0 or num_bars <= 0 or end_bar > len(ch.bar_slices):
        raise ValueError(f"{ch.chart_key}: invalid reference window [{start_bar}, {end_bar})")
    tokens = [vocab.bos_id, ch.const_tid, *np.concatenate(ch.bar_slices), vocab.eos_id]
    full = decode_tokens_with_diagnostics(tokens, vocab, grid, ch.tick_shift, ch.audio_offset)
    if full.has_integrity_failure or full.bars_emitted != len(ch.bar_slices):
        raise ValueError(f"{ch.chart_key}: malformed full reference, bars={full.bars_emitted}, "
                         f"syntax={full.syntax_errors}, holds={full.unclosed_holds}, "
                         f"arcs={full.unclosed_arcs}, reasons={full.truncation_reasons}")
    tpb = vocab.tokenizer.cfg.ticks_per_bar
    lo, hi = (vocab.tokenizer._tick_to_ms(grid, b * tpb, ch.tick_shift) for b in (start_bar, end_bar))
    c = full.chart
    # Include the segment ending at lo to identify a continuation starting exactly at lo.
    chart = CleanChart(
        audio_offset=ch.audio_offset,
        taps=[t for t in c.taps if lo <= t.time < hi],
        arctaps=[t for t in c.arctaps if lo <= t.time < hi],
        holds=[h for h in c.holds if h.start < hi and h.end > lo],
        arc_segments=[a for a in c.arc_segments if a.start < hi and a.end >= lo],
    )
    counts = full.per_bar_token_counts[start_bar:end_bar]
    return DecodeDiagnostics(chart, syntax_errors=0, total_tokens=sum(counts) + num_bars + 3,
                             bars_emitted=num_bars, per_bar_token_counts=counts, allow_open_carry=True)


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


@dataclass(frozen=True)
class WindowIntegrityReport:
    """Comprehensive window-level integrity, coverage, and truncation vs rest diagnostic report."""

    window_start_ms: float
    window_end_ms: float
    window_duration_sec: float
    per_bar_token_counts: tuple[int, ...]
    trailing_empty_bars: int
    total_note_objects: int
    onset_count: int
    nps: float
    last_onset_ms: float | None
    last_object_end_ms: float | None
    sustained_coverage_sec: float
    sustained_coverage_ratio: float
    active_audio_duration_sec: float
    max_uncovered_active_sec: float
    trailing_uncovered_active_sec: float
    unclosed_holds: tuple[int, ...]
    unclosed_arcs: tuple[int, ...]
    unmoved_arcs: tuple[int, ...]
    syntax_errors: int
    incomplete_arg_errors: int
    missing_eos: bool
    forced_budget_close: bool
    forced_budget_bar_flush: bool
    forced_budget_eos: bool
    forced_final_bar_close: bool
    budget_exhausted_bar: int | None
    has_budget_truncation: bool
    has_unclosed_objects: bool
    has_integrity_failure: bool
    classification: str
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_start_ms": round(self.window_start_ms, 2),
            "window_end_ms": round(self.window_end_ms, 2),
            "window_duration_sec": round(self.window_duration_sec, 4),
            "per_bar_token_counts": list(self.per_bar_token_counts),
            "trailing_empty_bars": self.trailing_empty_bars,
            "total_note_objects": self.total_note_objects,
            "onset_count": self.onset_count,
            "nps": round(self.nps, 4),
            "last_onset_ms": None if self.last_onset_ms is None else round(self.last_onset_ms, 2),
            "last_object_end_ms": None if self.last_object_end_ms is None else round(self.last_object_end_ms, 2),
            "sustained_coverage_sec": round(self.sustained_coverage_sec, 4),
            "sustained_coverage_ratio": round(self.sustained_coverage_ratio, 4),
            "active_audio_duration_sec": round(self.active_audio_duration_sec, 4),
            "max_uncovered_active_sec": round(self.max_uncovered_active_sec, 4),
            "trailing_uncovered_active_sec": round(self.trailing_uncovered_active_sec, 4),
            "unclosed_holds": list(self.unclosed_holds),
            "unclosed_arcs": list(self.unclosed_arcs),
            "unmoved_arcs": list(self.unmoved_arcs),
            "syntax_errors": self.syntax_errors,
            "incomplete_arg_errors": self.incomplete_arg_errors,
            "missing_eos": self.missing_eos,
            "forced_budget_close": self.forced_budget_close,
            "forced_budget_bar_flush": self.forced_budget_bar_flush,
            "forced_budget_eos": self.forced_budget_eos,
            "forced_final_bar_close": self.forced_final_bar_close,
            "budget_exhausted_bar": self.budget_exhausted_bar,
            "has_budget_truncation": self.has_budget_truncation,
            "has_unclosed_objects": self.has_unclosed_objects,
            "has_integrity_failure": self.has_integrity_failure,
            "classification": self.classification,
            "failure_reasons": list(self.failure_reasons),
        }


def analyze_window_integrity(
    diag: DecodeDiagnostics,
    grid: BeatGrid,
    start_bar: int,
    num_bars: int,
    tick_shift: int = 0,
    acoustic_target: np.ndarray | None = None,
    meta_target: np.ndarray | None = None,
    expected_bars: int | None = None,
    onset_pad_ms: float = 200.0,
) -> WindowIntegrityReport:
    """Analyze window completeness, sustained-object union coverage, and active-audio uncovered gaps.

    Separates genuine budget truncation / unclosed-object failures from legitimate low-NPS
    sustained-arc sections (e.g. `linearaccelerator_2`) and natural musical rests/silence.
    """
    tpb = 96
    shift_beats = float(tick_shift) / 24.0
    t0 = float(grid.beat_to_ms(float(start_bar * 4) - shift_beats))
    t1 = float(grid.beat_to_ms(float((start_bar + num_bars) * 4) - shift_beats))
    dur_sec = max(1e-3, (t1 - t0) / 1000.0)
    chart = diag.chart

    starts = [t for t in _object_starts_ms(chart) if round(t0) <= t < round(t1)]
    in_win_onsets = np.asarray(sorted(set(starts)), dtype=np.float64)
    last_onset_ms = float(in_win_onsets[-1]) if len(in_win_onsets) > 0 else None

    # Union of sustained playable objects (Holds + Playable Arcs)
    sustained_raw: list[tuple[float, float]] = []
    all_end_times: list[float] = list(in_win_onsets.tolist())
    for h in chart.holds:
        a = max(t0, float(h.start))
        b = min(t1, float(h.end))
        if b > a:
            sustained_raw.append((a, b))
        if h.end >= t0 - 5.0 and h.start <= t1 + 5.0:
            all_end_times.append(min(t1, float(h.end)))
    for seg in chart.arc_segments:
        a = max(t0, float(seg.start))
        b = min(t1, float(seg.end))
        if b > a:
            sustained_raw.append((a, b))
        if seg.end >= t0 - 5.0 and seg.start <= t1 + 5.0:
            all_end_times.append(min(t1, float(seg.end)))

    sustained_merged = _merge_intervals(sustained_raw)
    sustained_cov_ms = sum(b - a for a, b in sustained_merged)
    sustained_cov_sec = sustained_cov_ms / 1000.0
    sustained_cov_ratio = min(1.0, sustained_cov_ms / max(1.0, t1 - t0))
    last_obj_end_ms = max(all_end_times) if all_end_times else None

    # Covered intervals including brief perceptual envelope around discrete onsets
    covered_raw = list(sustained_merged)
    for ot in in_win_onsets:
        covered_raw.append((max(t0, float(ot) - onset_pad_ms), min(t1, float(ot) + onset_pad_ms)))
    covered_merged = _merge_intervals(covered_raw)

    # Active (non-silent) audio tick timeline
    n_ticks = num_bars * tpb
    base_tick = start_bar * tpb
    tick_beats = (np.arange(n_ticks + 1, dtype=np.float64) + float(base_tick) - float(tick_shift)) / 24.0
    tick_edges_ms = grid.beats_to_ms_array(tick_beats)
    tick_dt_sec = np.maximum(0.0, np.diff(tick_edges_ms) / 1000.0)
    tick_mid_ms = 0.5 * (tick_edges_ms[:-1] + tick_edges_ms[1:])

    if acoustic_target is not None and meta_target is not None and acoustic_target.shape[0] >= n_ticks:
        ac = acoustic_target[:n_ticks].astype(np.float64, copy=False)
        in_audio = meta_target[:n_ticks, 6] > 0.5
        if np.any(in_audio):
            mel_all = ac[:, 0:64].mean(axis=1)
            mel_valid = mel_all[in_audio]
            mel_peak = float(np.max(mel_valid))
            if mel_peak <= 1e-4:
                active_tick = np.zeros(n_ticks, dtype=bool)
            else:
                # Non-silent threshold relative to clip dynamic range & floor
                mel_p10 = float(np.percentile(mel_valid, 10))
                mel_p90 = float(np.percentile(mel_valid, 90))
                # A tick is audibly active if above low energy floor and not near-zero dead silence
                floor_th = max(1e-3, min(mel_p10 * 0.25, mel_p90 * 0.08))
                active_tick = in_audio & (mel_all > floor_th)
        else:
            active_tick = np.zeros(n_ticks, dtype=bool)
    else:
        active_tick = np.ones(n_ticks, dtype=bool)

    covered_tick = np.zeros(n_ticks, dtype=bool)
    for a, b in covered_merged:
        covered_tick |= (tick_mid_ms >= a) & (tick_mid_ms <= b)

    active_audio_dur = float(tick_dt_sec[active_tick].sum())
    uncovered_active = active_tick & (~covered_tick)

    max_uncov_sec = 0.0
    cur_uncov = 0.0
    for k in range(n_ticks):
        if uncovered_active[k]:
            cur_uncov += float(tick_dt_sec[k])
            if cur_uncov > max_uncov_sec:
                max_uncov_sec = cur_uncov
        else:
            cur_uncov = 0.0

    # Trailing uncovered active audio strictly after last playable object end
    if last_obj_end_ms is None:
        trailing_uncov_sec = active_audio_dur
    else:
        after_last = active_tick & (tick_mid_ms > last_obj_end_ms + onset_pad_ms)
        trailing_uncov_sec = float(tick_dt_sec[after_last].sum())

    # Trailing empty bars
    trailing_empty = 0
    for cnt in reversed(diag.per_bar_token_counts):
        if cnt == 0:
            trailing_empty += 1
        else:
            break

    reasons = list(diag.truncation_reasons)
    bar_mismatch = (expected_bars is not None) and (diag.bars_emitted != int(expected_bars))
    if bar_mismatch and "bar_count_mismatch" not in reasons:
        reasons.append("bar_count_mismatch")

    has_failure = bool(diag.has_integrity_failure or bar_mismatch)
    n_objs = len(starts)
    nps = float(n_objs) / dur_sec

    if diag.has_budget_truncation:
        classification = "budget_truncated"
    elif diag.has_unclosed_objects:
        classification = "unclosed_objects"
    elif diag.syntax_errors > 0 or diag.incomplete_arg_errors > 0 or len(diag.unmoved_arcs) > 0 or bar_mismatch:
        classification = "syntax_or_bar_error"
    elif n_objs == 0 and active_audio_dur < 1.0:
        classification = "silent_rest"
    elif nps < 1.5 and sustained_cov_ratio >= 0.35:
        classification = "sustained_low_nps"
    elif trailing_empty >= 3 and trailing_uncov_sec <= 1.5:
        classification = "natural_trailing_rest"
    else:
        classification = "valid"

    return WindowIntegrityReport(
        window_start_ms=t0,
        window_end_ms=t1,
        window_duration_sec=dur_sec,
        per_bar_token_counts=diag.per_bar_token_counts,
        trailing_empty_bars=trailing_empty,
        total_note_objects=n_objs,
        onset_count=int(len(in_win_onsets)),
        nps=nps,
        last_onset_ms=last_onset_ms,
        last_object_end_ms=last_obj_end_ms,
        sustained_coverage_sec=sustained_cov_sec,
        sustained_coverage_ratio=sustained_cov_ratio,
        active_audio_duration_sec=active_audio_dur,
        max_uncovered_active_sec=max_uncov_sec,
        trailing_uncovered_active_sec=trailing_uncov_sec,
        unclosed_holds=diag.unclosed_holds,
        unclosed_arcs=diag.unclosed_arcs,
        unmoved_arcs=diag.unmoved_arcs,
        syntax_errors=diag.syntax_errors,
        incomplete_arg_errors=diag.incomplete_arg_errors,
        missing_eos=diag.missing_eos,
        forced_budget_close=diag.forced_budget_close,
        forced_budget_bar_flush=diag.forced_budget_bar_flush,
        forced_budget_eos=diag.forced_budget_eos,
        forced_final_bar_close=diag.forced_final_bar_close,
        budget_exhausted_bar=diag.budget_exhausted_bar,
        has_budget_truncation=diag.has_budget_truncation,
        has_unclosed_objects=diag.has_unclosed_objects,
        has_integrity_failure=has_failure,
        classification=classification,
        failure_reasons=tuple(reasons),
    )


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample or greedily select next token IDs from (B, V) logits."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # Keep first token exceeding top_p
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        sampled_sorted = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return sorted_indices.gather(-1, sampled_sorted.unsqueeze(-1)).squeeze(-1)

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _trim_history_bars(hist_bar_lists: Sequence[Sequence[int]], max_hist_toks: int) -> list[int]:
    """Gracefully drop oldest history bars (4 -> 3 -> 2 -> 1 -> 0) until fitting inside max_hist_toks."""
    if not hist_bar_lists or max_hist_toks <= 0:
        return []
    kept = list(hist_bar_lists)
    total = sum(len(bl) for bl in kept)
    while kept and total > max_hist_toks:
        dropped = kept.pop(0)
        total -= len(dropped)
    return [int(t) for bl in kept for t in bl]


def _state_tensors(state):
    if isinstance(state, torch.Tensor):
        yield state
    elif isinstance(state, tuple):
        yield from state
    elif state is not None:
        for field in fields(state):
            yield from _state_tensors(getattr(state, field.name))


class _SamplingGraph:
    """One pinned mask upload and one replay per token, with the caller's CUDA RNG."""

    def __init__(self, processor, logits, temperature, top_p, generator, stream):
        self.processor = processor
        processor._allocate_masks(pin=True)
        self.logits = torch.empty_like(logits)
        self.graph = torch.cuda.CUDAGraph()
        if generator is not None:
            self.graph.register_generator_state(generator)
        current = torch.cuda.current_stream(logits.device)
        stream.wait_stream(current)
        # Sampling has already warmed up for the first three steps. Capturing
        # does not draw a token; extra warmup draws would change the seed stream.
        with torch.cuda.stream(stream):
            self.graph.capture_begin()
            try:
                masks = processor._masks_cpu.to(logits.device, non_blocking=True)
                masked, self.cost = processor.apply_masks(self.logits, masks)
                self.token = _sample_next_token(masked, temperature, top_p, generator)
            finally:
                self.graph.capture_end()
        current.wait_stream(stream)

    def step(self, logits, remaining):
        # The following CPU token read completes the upload before buffer reuse.
        self.processor.prepare_masks(remaining)
        self.logits.copy_(logits)
        self.graph.replay()
        if self.cost is not None:
            self.processor.record_cost(self.cost.clone())
        return self.token


class _DecodeGraph:
    """One CUDA graph per active attention bucket. All state stays local to this batch."""

    def __init__(self, model, memory, enc_keep_mask, cache: DecoderCache, key_valid, step_seg, amp_dtype):
        self.cache = cache
        self.width = 0
        self.stream = torch.cuda.Stream(device=key_valid.device)
        self.model, self.memory, self.enc_keep_mask = model, memory, enc_keep_mask
        self.weights = GraphWeights(model, amp_dtype, ("dec_layers.", "lm_head", "struct_norm", "struct_head"))
        self.key_valid, self.step_seg, self.amp_dtype = key_valid, step_seg, amp_dtype
        self.index = key_valid.new_empty(1, dtype=torch.long)
        self.ids = torch.empty_like(step_seg)
        self.positions = torch.empty_like(step_seg)
        # A masked slot containing an uninitialized NaN can poison attention.
        for (k, v), _ in cache:
            k[:, :, cache.length:].zero_()
            v[:, :, cache.length:].zero_()
        for buffers in (cache.k_echo_bufs, cache.k_echo_loc_bufs, cache.v_mir_bufs):
            for buf in buffers or ():
                if buf is not None:
                    buf[:, :, cache.length:].zero_()

    def _decode(self):
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None, cache_enabled=False):
            return self.model.decode(
                self.ids, self.step_seg, self.memory, enc_keep_mask=self.enc_keep_mask,
                self_attn_mask=self.key_valid[:, None, None, :self.width],
                position_ids=self.positions, past_key_values=self.cache,
                cache_pos=self.cache.length, cache_index=self.index, use_cache=True,
                return_hidden=True, assume_nonneg_q_bars=True,
            )

    def _capture(self):
        current = torch.cuda.current_stream(self.ids.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            # Warm up without advancing the scan state. Writes to the same KV slot are idempotent.
            self.weights.capture_call(self._decode)
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.logits, updated, self.hidden = self.weights.capture_call(self._decode)
                for dst, src in zip(_state_tensors(self.cache.time_state),
                                    _state_tensors(updated.time_state), strict=True):
                    dst.copy_(src)
                if self.cache.cur_struct is not None:
                    self.cache.cur_struct.copy_(updated.cur_struct)
            finally:
                self.graph.capture_end()
        current.wait_stream(self.stream)

    def step(self, ids, positions, pos):
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        self.index.fill_(pos)
        if pos >= self.width:
            self.width = min(self.key_valid.size(1), (pos // 512 + 1) * 512)
            self._capture()
        self.graph.replay()
        self.cache.length = pos + 1
        return self.logits, self.hidden


@torch.no_grad()
def generate_window_batch(
    model: ShirabeModel,
    vocab: WindowVocab,
    acoustic: torch.Tensor | None,
    mert: torch.Tensor | None,
    meta: torch.Tensor | None,
    enc_region_ids: torch.Tensor | None,
    enc_padding_mask: torch.Tensor | None,
    const_ids: torch.Tensor | None,
    prefixes: Sequence[Sequence[int]],
    max_new_tokens: int = 640,
    temperature: float = 0.8,
    top_p: float = 0.9,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    generator: torch.Generator | None = None,
    logits_processor: ConstrainedLogitsProcessor | None = None,
    precomputed_memory: tuple[torch.Tensor, torch.Tensor | None] | EncoderContext | None = None,
    return_allowed_masks: bool = False,
    max_bar_count: int | None = None,
    plan: PlanBatch | None = None,
    ablate_ssm: str = "none",
    disable_mirror_value: bool = False,
    disable_local_echo: bool = False,
    return_eviction_count: bool = False,
):
    """Autoregressively decode a batch of windows (or whole songs) using left-padded prefill + KV cache."""
    if precomputed_memory is not None:
        if plan is not None:
            raise ValueError("Supply the encoded context or a plan, never both")
        device = (precomputed_memory.memory if isinstance(precomputed_memory, EncoderContext)
                  else precomputed_memory[0]).device
    else:
        assert acoustic is not None
        device = acoustic.device
    B = len(prefixes)
    pref_lens = [len(p) for p in prefixes]
    max_pref = max(pref_lens)
    is_whole_song = bool(model.cfg.whole_song)

    # Whole-song RoPE removes fixed dec_pos_emb limit; B==1 ultra-long songs trigger Pre-RoPE KV eviction at max_ctx_tokens
    if is_whole_song:
        steps_limit = max(1, int(max_new_tokens))
        if B == 1:
            kv_alloc_len = min(
                max_pref + steps_limit,
                max(max_pref + 16, int(model.cfg.kv_max_ctx_tokens)),
            )
        else:
            kv_alloc_len = max_pref + steps_limit
    else:
        avail_steps = max(1, model.cfg.max_dec_len - max_pref)
        steps_limit = min(max_new_tokens, avail_steps)
        kv_alloc_len = max_pref + steps_limit

    # Left-pad prefixes so the final position (max_pref - 1) is GEN_START for every batch item
    pref_ids = torch.full((B, max_pref), vocab.pad_id, dtype=torch.long, device=device)
    pref_seg = torch.zeros((B, max_pref), dtype=torch.long, device=device)
    pref_pos = torch.zeros((B, max_pref), dtype=torch.long, device=device)
    key_valid = torch.zeros((B, max_pref), dtype=torch.bool, device=device)

    for b, p in enumerate(prefixes):
        L = len(p)
        pad_n = max_pref - L
        pref_ids[b, pad_n:] = torch.tensor(p, dtype=torch.long, device=device)
        pref_pos[b, pad_n:] = torch.arange(L, dtype=torch.long, device=device)
        pref_seg[b, max_pref - 1] = 1
        key_valid[b, pad_n:] = True

    tril = torch.tril(torch.ones((max_pref, max_pref), dtype=torch.bool, device=device))
    prefill_mask = tril.unsqueeze(0) & key_valid.unsqueeze(1)
    eye = torch.eye(max_pref, dtype=torch.bool, device=device).unsqueeze(0)
    prefill_mask = (prefill_mask | eye).unsqueeze(1)

    allowed_mask = torch.from_numpy(vocab.target_allowed_mask).to(device=device)
    disallowed = ~allowed_mask
    bar_counts = torch.zeros(B, dtype=torch.long, device=device) if (logits_processor is None and max_bar_count is not None) else None

    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        if precomputed_memory is not None:
            encoded = precomputed_memory
        else:
            assert acoustic is not None and mert is not None and meta is not None
            assert enc_region_ids is not None and const_ids is not None
            enc_kwargs: dict[str, Any] = {}
            if is_whole_song:
                enc_kwargs["ablate_ssm"] = ablate_ssm
                enc_kwargs["disable_mirror_value"] = disable_mirror_value
                enc_kwargs["disable_local_echo"] = disable_local_echo
            encoded = model.encode(
                acoustic=acoustic,
                mert=mert,
                meta=meta,
                enc_region_ids=enc_region_ids,
                enc_padding_mask=enc_padding_mask,
                const_ids=const_ids,
                plan=plan,
                **enc_kwargs,
            )
        memory, enc_keep_mask = (encoded, None) if isinstance(encoded, EncoderContext) else encoded
        kv_dtype = amp_dtype if use_amp else (memory.memory if isinstance(memory, EncoderContext) else memory).dtype
        need_evict = bool(is_whole_song and B == 1 and (max_pref + steps_limit) > kv_alloc_len)
        past_kv = model.allocate_static_kv_cache(
            batch_size=B,
            max_seq_len=kv_alloc_len,
            memory=memory,
            dtype=kv_dtype,
            need_eviction=need_evict,
        )
        logits, past_kv = model.decode(
            dec_input_ids=pref_ids,
            dec_segment_ids=pref_seg,
            memory=memory,
            enc_keep_mask=enc_keep_mask,
            self_attn_mask=prefill_mask,
            position_ids=pref_pos,
            past_key_values=past_kv,
            use_cache=True,
            cache_pos=0,
        )

    allowed_mask_buf = (
        torch.zeros((B, steps_limit, vocab.vocab_size), dtype=torch.bool, device=device)
        if return_allowed_masks
        else None
    )

    if logits_processor is not None:
        if return_allowed_masks:
            next_logits, step_allowed = logits_processor.mask_logits(
                logits[:, -1, :], steps_remaining=steps_limit, return_allowed_mask=True
            )
            assert allowed_mask_buf is not None
            allowed_mask_buf[:, 0, :] = step_allowed
        else:
            next_logits = logits_processor.mask_logits(logits[:, -1, :], steps_remaining=steps_limit)
    else:
        next_logits = logits[:, -1, :].masked_fill(disallowed.unsqueeze(0), float("-inf"))
        if allowed_mask_buf is not None:
            allowed_mask_buf[:, 0, :] = allowed_mask.unsqueeze(0)
    next_tok = _sample_next_token(next_logits, temperature=temperature, top_p=top_p, generator=generator)
    if logits_processor is not None:
        logits_processor.step(next_tok.detach().cpu().tolist())

    gen_buf = torch.full((B, steps_limit), vocab.pad_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    cur_pos = torch.tensor(pref_lens, dtype=torch.long, device=device)
    step_seg = torch.ones((B, 1), dtype=torch.long, device=device)
    eos_id = vocab.eos_id
    bar_id = vocab.bar_id

    key_valid_buf = torch.zeros((B, kv_alloc_len), dtype=torch.bool, device=device)
    key_valid_buf[:, :max_pref] = key_valid
    cur_cache_pos = max_pref
    actual_steps = 0
    graph = None
    sampling_graph = None
    use_graph = (device.type == "cuda" and not model.training
                 and steps_limit >= 128 and (not is_whole_song or logits_processor is not None)
                 and os.environ.get("CHARTER_CUDA_GRAPHS", "1") == "1")

    for step in range(steps_limit):
        if bar_counts is not None:
            bar_counts = bar_counts + ((~finished) & (next_tok == bar_id)).long()
            hit_bar_cap = (~finished) & (next_tok == bar_id) & (bar_counts > int(max_bar_count))
            next_tok = torch.where(hit_bar_cap, torch.full_like(next_tok, eos_id), next_tok)

        is_eos = next_tok == eos_id
        active = ~finished
        gen_buf[:, step] = torch.where(active & (~is_eos), next_tok, gen_buf[:, step])
        finished = finished | is_eos
        actual_steps = step + 1

        if step + 1 >= steps_limit:
            break
        if logits_processor is not None:
            if logits_processor.all_finished():
                break
        elif ((step + 1) % 8 == 0) and bool(finished.all().item()):
            break

        # Ultra-long Whole-song Pre-RoPE similarity-aware KV-Cache eviction when reaching static slot cap
        if is_whole_song and cur_cache_pos >= kv_alloc_len:
            assert past_kv is not None and past_kv.tok_bar_buf is not None
            cur_b = max(0, int(past_kv.tok_bar_buf[0, cur_cache_pos - 1].item()))
            new_len = model.evict_kv_cache(
                past_kv,
                key_valid_buf,
                cur_bar=cur_b,
                prefix_len=max_pref,
            )
            cur_cache_pos = new_len
            cur_pos.fill_(new_len)

        k_len = cur_cache_pos + 1
        key_valid_buf[:, cur_cache_pos] = True
        step_mask = key_valid_buf[:, :k_len][:, None, None, :]
        step_in = next_tok.unsqueeze(1)
        step_pos = cur_pos.unsqueeze(1)
        cur_pos = cur_pos + 1

        need_role = (
            logits_processor is not None
            and model.role_head is not None
            and logits_processor.has_pending_roles()
        )
        # In constrained decoding, every active row has emitted BAR at step 0, so q_bars >= 0
        # for all unfinished rows (finished rows' outputs are ignored) -> 0 CPU-GPU syncs across all 6 layers.
        assume_nonneg = bool(is_whole_song and logits_processor is not None)
        whole_song_step_kwargs = {"assume_nonneg_q_bars": assume_nonneg} if is_whole_song else {}
        if use_graph and step >= 3:
            if graph is None:
                graph = _DecodeGraph(model, memory, enc_keep_mask, past_kv, key_valid_buf, step_seg, amp_dtype)
            logits, step_hidden = graph.step(step_in, step_pos, cur_cache_pos)
        else:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, past_kv, step_hidden = model.decode(
                    dec_input_ids=step_in,
                    dec_segment_ids=step_seg,
                    memory=memory,
                    enc_keep_mask=enc_keep_mask,
                    self_attn_mask=step_mask,
                    position_ids=step_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    cache_pos=cur_cache_pos,
                    return_hidden=True,
                    **whole_song_step_kwargs,
                )
        cur_cache_pos += 1

        if need_role and step_hidden is not None:
            assert logits_processor is not None
            logits_processor.resolve_pending_roles(model, step_hidden[:, -1, :])

        rem = steps_limit - (step + 1)
        if (graph is not None and type(logits_processor) is RhythmGuidedLogitsProcessor
                and not logits_processor._has_anti_snowball and not return_allowed_masks):
            if sampling_graph is None:
                sampling_graph = _SamplingGraph(
                    logits_processor, logits[:, -1, :], temperature, top_p, generator, graph.stream,
                )
            next_tok = sampling_graph.step(logits[:, -1, :], rem)
            logits_processor.step(next_tok.detach().cpu().tolist())
            continue
        if logits_processor is not None:
            if return_allowed_masks:
                next_logits, step_allowed = logits_processor.mask_logits(
                    logits[:, -1, :], steps_remaining=rem, return_allowed_mask=True
                )
                assert allowed_mask_buf is not None
                allowed_mask_buf[:, step + 1, :] = step_allowed
            else:
                next_logits = logits_processor.mask_logits(logits[:, -1, :], steps_remaining=rem)
        else:
            next_logits = logits[:, -1, :].masked_fill(disallowed.unsqueeze(0), float("-inf"))
            if bar_counts is not None:
                over_cap = bar_counts >= int(max_bar_count)
                if bool(over_cap.any().item()):
                    next_logits = next_logits.clone()
                    next_logits[over_cap, bar_id] = float("-inf")
            if allowed_mask_buf is not None:
                allowed_mask_buf[:, step + 1, :] = allowed_mask.unsqueeze(0)
        next_tok = _sample_next_token(next_logits, temperature=temperature, top_p=top_p, generator=generator)
        if logits_processor is not None:
            logits_processor.step(next_tok.detach().cpu().tolist())

    gen_cpu = gen_buf[:, :actual_steps].cpu().tolist()
    generated: list[list[int]] = []
    for row in gen_cpu:
        generated.append([int(t) for t in row if t != vocab.pad_id])
    evictions = int(past_kv.eviction_count) if past_kv is not None else 0
    if return_allowed_masks and return_eviction_count:
        assert allowed_mask_buf is not None
        return generated, allowed_mask_buf[:, :actual_steps, :], evictions
    if return_allowed_masks:
        assert allowed_mask_buf is not None
        return generated, allowed_mask_buf[:, :actual_steps, :]
    if return_eviction_count:
        return generated, evictions
    return generated


def compute_dynamic_token_budget(
    num_bars: int,
    song_plan: SongRhythmPlan | None = None,
    sustain_plan: SongSustainPlan | None = None,
    *,
    start_bar: int = 0,
    max_cap: int = 8192,
    has_struct_tokens: bool = False,
) -> int:
    """Compute generous whole-song token budget from actual bar, onset, and sustain counts."""
    lo_t = start_bar * 96
    hi_t = (start_bar + num_bars) * 96
    n_onsets = int(song_plan.hard[lo_t:hi_t].sum()) if song_plan is not None else num_bars * 16
    n_sustains = (
        sum(1 for e in sustain_plan.events if lo_t <= e.start_tick < hi_t)
        if sustain_plan is not None
        else num_bars
    )
    est = num_bars * (16 + int(has_struct_tokens)) + n_onsets * 6 + n_sustains * 36 + 512
    # Allow ultra-long songs (>180 bars) or ultra-dense songs (>140 bars with high token demand)
    # to exceed 8192 smoothly via B=1 Pre-RoPE KV eviction without OOM.
    if num_bars > 180:
        eff_cap = max(max_cap, 24576)
    elif num_bars > 140 and est > 9600:
        eff_cap = max(max_cap, 12288)
    else:
        eff_cap = max_cap
    return int(max(2048, min(eff_cap, est)))


def _split_generated_window_bars(
    gen_tokens: Sequence[int],
    bar_id: int,
    expected_bars: int,
) -> tuple[list[list[int]], bool]:
    """Split a generated window's tokens into per-bar lists aligned to `expected_bars`.

    Returns (bars_list_of_exact_length, exact_bar_count_matched).
    """
    bars: list[list[int]] = []
    cur: list[int] | None = None
    for tid in gen_tokens:
        if tid == bar_id:
            if cur is not None:
                bars.append(cur)
            cur = [bar_id]
        else:
            if cur is None:
                cur = [bar_id, tid]
            else:
                cur.append(tid)
    if cur is not None:
        bars.append(cur)

    exact = len(bars) == expected_bars
    if len(bars) > expected_bars:
        bars = bars[:expected_bars]
    while len(bars) < expected_bars:
        bars.append([bar_id])
    return bars, exact


@torch.no_grad()
def generate_full_chart_tokens(
    model: ShirabeModel,
    vocab: WindowVocab,
    wcfg: WindowConfig,
    acoustic_full: np.ndarray,
    mert_full: np.ndarray,
    meta_full: np.ndarray,
    grid: BeatGrid,
    num_bars: int,
    chart_constant: float,
    device: torch.device,
    tick_shift: int = 0,
    fallback_bpm: float | None = None,
    max_new_tokens: int = 640,
    temperature: float = 0.8,
    top_p: float = 0.9,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    seed: int = 42,
    constraints: DecodingConstraintsConfig | None = None,
    min_chart_ms: int | None = None,
    max_chart_ms: int | None = None,
    start_bar_offset: int = 0,
    clip_bars: int | None = None,
    song_plan: SongRhythmPlan | None = None,
    guidance: RhythmGuidanceConfig | None = None,
    retry_budget: int | None = None,
    retry_min_run: int = 4,
    sustain_plan: SongSustainPlan | None = None,
    raw_onset_scores: np.ndarray | None = None,
    ablate_ssm: str = "none",
    disable_mirror_value: bool = False,
    force_struct_id: int | None = None,
    disable_local_echo: bool = False,
    override_ssm: AudioSSMResult | None = None,
    dynamic_budget: bool = True,
    anti_snowball: AntiSnowballConfig | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Generate full-song or single-clip chart token sequences (sliding-window for V3/V4, single-sequence for whole-song).

    When `clip_bars` is provided, generates only `[start_bar_offset, start_bar_offset + clip_bars)`
    starting from clean neutral empty-hand state and cleanly closing active notes at clip end.

    Returns:
        (full_token_ids, stats) where full_token_ids = [BOS, CONST_*, BAR, ..., EOS].
    """
    is_whole_song = bool(model.cfg.whole_song and model.cfg.enable_global_enc)
    if (ablate_ssm != "none" or disable_mirror_value) and not model.cfg.whole_song:
        raise ValueError("ablate_ssm / disable_mirror_value require a Shirabe-1 model")
    if retry_budget is not None and not is_whole_song:
        if song_plan is None or retry_min_run < 1:
            raise ValueError("Budget retry requires a Strict song plan and a positive retry_min_run")
        if not max_new_tokens < retry_budget <= model.cfg.max_dec_len:
            raise ValueError("retry_budget must exceed max_new_tokens and fit the decoder")
    was_training = model.training
    model.eval()

    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(seed)

    const_tid = vocab.constant_to_token_id(chart_constant)
    if vocab.has_struct_tokens != model.cfg.enable_struct_tokens or vocab.vocab_size != model.cfg.vocab_size:
        raise ValueError("Generation vocabulary mismatch")
    if vocab.has_struct_tokens and constraints is None:
        raise ValueError("STRUCT generation requires constrained decoding")
    tables = ConstraintVocabTables(vocab) if constraints is not None else None
    if tables is not None and vocab.has_struct_tokens:
        tables.echo_min_lag_bars = model.cfg.echo_min_lag_bars
    physics_state = ChartPhysicsState()
    carry_state = CarryState()
    all_bars: list[list[int]] = []
    all_sustain_bindings: dict[str, int] = {}
    total_windows = 0
    exact_bar_windows = 0
    budget_truncated_windows = 0
    window_diagnostics: list[dict[str, object]] = []
    default_bpm = float(fallback_bpm) if fallback_bpm is not None else float(grid.segments[0].bpm)

    if model.cfg.rhythm_conditioned and song_plan is None:
        raise ValueError("Shirabe generation requires a song_plan")
    if model.cfg.sustain_conditioned and sustain_plan is None:
        raise ValueError("Charter Shirabe generation requires a sustain_plan")
    if sustain_plan is not None and sustain_plan.num_ticks != num_bars * 96:
        raise ValueError(
            f"Sustain plan tick length ({sustain_plan.num_ticks}) != num_bars * 96 ({num_bars * 96})"
        )
    if song_plan is not None:
        if (song_plan.grid.segments != grid.segments or song_plan.tick_shift != tick_shift
                or len(song_plan.hard) != num_bars * 96):
            raise ValueError("Song plan must match the audio BeatGrid, shift and length")
        if constraints is None:
            raise ValueError("Strict generation with a song plan requires decoding constraints")
    eff_start = max(0, min(int(start_bar_offset), max(0, num_bars - 1)))
    eff_end = num_bars if clip_bars is None else min(num_bars, eff_start + max(1, int(clip_bars)))

    # --- Shirabe-1 Single-Sequence Whole-Song Direct Generation (zero sliding windows, zero carry seams) ---
    if is_whole_song:
        eff_bars = eff_end - eff_start
        ac_span = acoustic_full[eff_start * 96 : eff_end * 96].astype(np.float32, copy=False)
        me_span = mert_full[eff_start * 48 : eff_end * 48].astype(np.float32, copy=False)
        mt_span = meta_full[eff_start * 96 : eff_end * 96].astype(np.float32, copy=False)
        if len(ac_span) != eff_bars * 96 or len(me_span) != eff_bars * 48 or len(mt_span) != eff_bars * 96:
            raise ValueError(
                f"Whole-song audio span mismatch for [{eff_start}, {eff_end}): "
                f"ac={len(ac_span)}, me={len(me_span)}, mt={len(mt_span)}"
            )

        if override_ssm is not None:
            if override_ssm.num_bars != eff_bars:
                raise ValueError(f"override_ssm num_bars ({override_ssm.num_bars}) != eff_bars ({eff_bars})")
            ssm = override_ssm
        else:
            ssm = compute_audio_ssm(me_span, ac_span, audio_valid_from_meta(mt_span))

        log_bpms = mt_span[:, 0]
        song_bpm = (
            float(150.0 * np.exp(float(np.median(log_bpms))))
            if len(log_bpms) > 0 and np.isfinite(log_bpms).all()
            else default_bpm
        )
        prefix = build_prefix_tokens(vocab, const_tid, song_bpm, [], CarryState())

        reg_arr = np.full(eff_bars * 24, REGION_TARGET, dtype=np.int64)
        pad_arr = np.zeros(eff_bars * 24, dtype=bool)
        ac_t = torch.from_numpy(ac_span[None]).to(device=device)
        me_t = torch.from_numpy(me_span[None]).to(device=device)
        mt_t = torch.from_numpy(mt_span[None]).to(device=device)
        reg_t = torch.from_numpy(reg_arr[None]).to(device=device)
        pad_t = torch.from_numpy(pad_arr[None]).to(device=device)
        const_t = torch.tensor([const_tid], dtype=torch.long, device=device)

        processor: ConstrainedLogitsProcessor | None = None
        if constraints is not None:
            assert tables is not None
            eff_min_ms = min_chart_ms if min_chart_ms is not None else constraints.min_chart_ms
            eff_max_ms = max_chart_ms if max_chart_ms is not None else constraints.max_chart_ms
            win_state = WindowConstraintState(
                force_struct_id=force_struct_id,
                tables=tables,
                grid=grid,
                start_bar=eff_start,
                expected_bars=eff_bars,
                tick_shift=tick_shift,
                is_last_window=True,
                initial_physics=ChartPhysicsState(),
                cfg=constraints,
                min_chart_ms=eff_min_ms,
                max_chart_ms=eff_max_ms,
                sustain_plan=sustain_plan,
                use_role_head=bool(model.cfg.sustain_conditioned and sustain_plan is not None),
            )
            processor = ConstrainedLogitsProcessor([win_state])

        assert song_plan is not None and sustain_plan is not None
        view = song_plan.window(eff_start, eff_bars, left=0, right=0)
        as_tracker: AntiSnowballTracker | None = None
        if constraints is not None:
            if anti_snowball is not None and anti_snowball.enabled:
                assert tables is not None
                as_cfg = AntiSnowballConfig(
                    **{**anti_snowball.__dict__, "base_temperature": float(temperature)}
                )
                as_tracker = AntiSnowballTracker(
                    tables, as_cfg, start_bar=eff_start, s1_matrix=ssm.S1, sp4_matrix=ssm.S_p4
                )
            processor = RhythmGuidedLogitsProcessor(
                [RhythmGuidedWindowState(win_state, view.plan, guidance=guidance)],
                anti_snowball_trackers=[as_tracker] if as_tracker is not None else None,
            )
        s_feat = sustain_plan.window_features(
            eff_start, eff_bars, left=0, right=0, raw_onset_scores=raw_onset_scores
        )
        ssm_3ch = np.stack((ssm.S1_src, ssm.S_lead4_src, ssm.S_trail4_src), axis=-1).astype(np.float32)
        s_max_src = np.maximum(ssm.S1_src, ssm.S_p4_src).astype(np.float32)
        plan_batch = PlanBatch.from_views(
            [view],
            [True],
            device,
            sustain_plans=[s_feat],
            left_offset_ticks=torch.tensor([0], dtype=torch.long),
            bar_offset=torch.tensor([eff_start], dtype=torch.long),
            total_song_bars=torch.tensor([num_bars], dtype=torch.long),
            bar_macro_summary=torch.from_numpy(ssm.bar_macro_summary[None].astype(np.float32)),
            s1_sharp=torch.from_numpy(ssm.S1_sharp[None].astype(np.float32)),
            sp4_sharp=torch.from_numpy(ssm.S_p4_sharp[None].astype(np.float32)),
            ssm_3ch=torch.from_numpy(ssm_3ch[None]),
            s_max_src=torch.from_numpy(s_max_src[None]),
        )

        dyn_budget = compute_dynamic_token_budget(
            eff_bars, song_plan, sustain_plan, start_bar=eff_start, has_struct_tokens=vocab.has_struct_tokens
        )
        eff_limit = max(int(max_new_tokens), dyn_budget) if dynamic_budget else int(max_new_tokens)

        gen_list, kv_evictions = generate_window_batch(
            plan=plan_batch,
            model=model,
            vocab=vocab,
            acoustic=ac_t,
            mert=me_t,
            meta=mt_t,
            enc_region_ids=reg_t,
            enc_padding_mask=pad_t,
            const_ids=const_t,
            prefixes=[prefix],
            max_new_tokens=eff_limit,
            temperature=temperature,
            top_p=top_p,
            amp_dtype=amp_dtype,
            generator=rng_gen,
            logits_processor=processor,
            ablate_ssm=ablate_ssm,
            disable_mirror_value=disable_mirror_value,
            disable_local_echo=disable_local_echo,
            return_eviction_count=True,
        )
        gen_toks = gen_list[0]
        win_bars, exact = _split_generated_window_bars(gen_toks, vocab.bar_id, eff_bars)
        wdiag: dict[str, Any] = {"start_bar": eff_start, "kv_evictions": kv_evictions, "token_budget": eff_limit}
        if processor is not None:
            st0 = processor.states[0]
            wdiag.update(st0.get_diagnostics())
            if isinstance(processor, RhythmGuidedLogitsProcessor):
                wdiag.update(processor.guided_states[0].budget_diagnostics())
                wdiag["C_plan"] = processor.mean_plan_cost(0)
            if st0.sustain is not None:
                all_sustain_bindings.update(st0.sustain.bindings)
            if bool(wdiag.get("has_budget_truncation")):
                budget_truncated_windows = 1
        window_diagnostics.append(wdiag)
        if was_training:
            model.train()
        full_tokens = [vocab.bos_id, const_tid]
        for bl in win_bars:
            full_tokens.extend(bl)
        full_tokens.append(vocab.eos_id)
        return full_tokens, {
            "total_windows": 1,
            "exact_bar_windows": 1 if exact else 0,
            "budget_hit_windows": sum(int(d.get("budget_hit", 0)) for d in window_diagnostics),
            "budget_retry_windows": 0,
            "budget_forced_tap_count": sum(int(d.get("budget_forced_tap_count", 0)) for d in window_diagnostics),
            "budget_truncated_windows": budget_truncated_windows,
            "kv_evictions": kv_evictions,
            "token_budget": eff_limit,
            "num_bars": len(win_bars),
            "num_tokens": len(full_tokens),
            "sustain_bindings": all_sustain_bindings,
            "window_diagnostics": window_diagnostics,
        }

    # Precompute full-song S1/S_p4 once when Layer-1 anti-snowball decoding is enabled on V3/V4 rolling path
    rolling_s1: np.ndarray | None = None
    rolling_sp4: np.ndarray | None = None
    if anti_snowball is not None and anti_snowball.enabled:
        if override_ssm is not None:
            rolling_s1 = override_ssm.S1
            rolling_sp4 = override_ssm.S_p4
        else:
            ac_r = acoustic_full[: num_bars * 96].astype(np.float32, copy=False)
            me_r = mert_full[: num_bars * 48].astype(np.float32, copy=False)
            mt_r = meta_full[: num_bars * 96].astype(np.float32, copy=False)
            if len(ac_r) == num_bars * 96 and len(me_r) == num_bars * 48:
                ssm_r = compute_audio_ssm(me_r, ac_r, audio_valid_from_meta(mt_r))
                rolling_s1 = ssm_r.S1
                rolling_sp4 = ssm_r.S_p4

    for start_bar in range(eff_start, eff_end, wcfg.window_bars):
        exp_bars = min(wcfg.window_bars, eff_end - start_bar)
        is_last = (start_bar + exp_bars) >= eff_end

        ac, me, mt, reg, pmask = slice_audio_window(
            acoustic_full, mert_full, meta_full, num_bars, start_bar, wcfg
        )
        bar_regions = reg[:: wcfg.enc_frames_per_bar]
        win_bpm = estimate_window_bpm(mt, bar_regions, wcfg, fallback_bpm=default_bpm)

        hist_bar_lists = all_bars[-wcfg.history_bars :] if all_bars else []
        # Separate budget: standalone/first window has empty history and gets full max_new_tokens;
        # continuation windows gracefully trim history bar-by-bar (4 -> 3 -> 2 -> 1 -> 0).
        eff_max_new = max_new_tokens
        if hist_bar_lists:
            max_hist_toks = max(64, wcfg.max_dec_len - eff_max_new - 32)
            hist_tokens = _trim_history_bars(hist_bar_lists, max_hist_toks)
        else:
            hist_tokens = []

        prefix = build_prefix_tokens(vocab, const_tid, win_bpm, hist_tokens, carry_state)

        ac_t = torch.from_numpy(ac[None]).to(device=device)
        me_t = torch.from_numpy(me[None]).to(device=device)
        mt_t = torch.from_numpy(mt[None]).to(device=device)
        reg_t = torch.from_numpy(reg[None]).to(device=device)
        pad_t = torch.from_numpy(pmask[None]).to(device=device)
        const_t = torch.tensor([const_tid], dtype=torch.long, device=device)

        def decode_window(limit: int):
            # Each attempt starts from the same incoming physics, prefix and plan.
            processor: ConstrainedLogitsProcessor | None = None
            if constraints is not None:
                assert tables is not None
                eff_min_ms = min_chart_ms if min_chart_ms is not None else constraints.min_chart_ms
                eff_max_ms = max_chart_ms if max_chart_ms is not None else constraints.max_chart_ms
                win_state = WindowConstraintState(
                    force_struct_id=force_struct_id,
                    tables=tables,
                    grid=grid,
                    start_bar=start_bar,
                    expected_bars=exp_bars,
                    tick_shift=tick_shift,
                    is_last_window=is_last,
                    initial_physics=physics_state,
                    cfg=constraints,
                    min_chart_ms=eff_min_ms,
                    max_chart_ms=eff_max_ms,
                    sustain_plan=sustain_plan,
                    use_role_head=bool(model.cfg.sustain_conditioned and sustain_plan is not None),
                )
                processor = ConstrainedLogitsProcessor([win_state])

            plan = None
            if song_plan is not None:
                right_ctx = wcfg.ctx_right_bars + wcfg.window_bars - exp_bars
                view = song_plan.window(start_bar, exp_bars, wcfg.ctx_left_bars, right_ctx)
                as_tr: AntiSnowballTracker | None = None
                if anti_snowball is not None and anti_snowball.enabled:
                    assert tables is not None
                    as_cfg = AntiSnowballConfig(
                        **{**anti_snowball.__dict__, "base_temperature": float(temperature)}
                    )
                    as_tr = AntiSnowballTracker(
                        tables,
                        as_cfg,
                        start_bar=start_bar,
                        s1_matrix=rolling_s1,
                        sp4_matrix=rolling_sp4,
                        history_bar_tokens=hist_bar_lists,
                    )
                processor = RhythmGuidedLogitsProcessor(
                    [RhythmGuidedWindowState(win_state, view.plan, guidance=guidance)],
                    anti_snowball_trackers=[as_tr] if as_tr is not None else None,
                )
                if model.cfg.rhythm_conditioned:
                    s_plans = None
                    if model.cfg.sustain_conditioned:
                        assert sustain_plan is not None
                        s_feat = sustain_plan.window_features(
                            start_bar,
                            exp_bars,
                            wcfg.ctx_left_bars,
                            right_ctx,
                            raw_onset_scores=raw_onset_scores,
                        )
                        s_plans = [s_feat]
                    plan = PlanBatch.from_views(
                        [view], [win_state.must_close_before_eos], device, sustain_plans=s_plans
                    )

            gen_toks = generate_window_batch(
                plan=plan,
                model=model,
                vocab=vocab,
                acoustic=ac_t,
                mert=me_t,
                meta=mt_t,
                enc_region_ids=reg_t,
                enc_padding_mask=pad_t,
                const_ids=const_t,
                prefixes=[prefix],
                max_new_tokens=limit,
                temperature=temperature,
                top_p=top_p,
                amp_dtype=amp_dtype,
                generator=rng_gen,
                logits_processor=processor,
            )[0]

            diag: dict[str, Any] = {"start_bar": start_bar}
            if processor is not None:
                diag.update(processor.states[0].get_diagnostics())
            if isinstance(processor, RhythmGuidedLogitsProcessor):
                diag.update(processor.guided_states[0].budget_diagnostics())
                diag["C_plan"] = processor.mean_plan_cost(0)
            return gen_toks, processor, diag

        rng_before = rng_gen.get_state() if retry_budget is not None else None
        gen_toks, processor, wdiag = decode_window(max_new_tokens)
        if (retry_budget is not None and not wdiag["has_budget_truncation"]
                and wdiag["budget_forced_tap_run"] >= retry_min_run):
            if len(prefix) + retry_budget > model.cfg.max_dec_len:
                raise ValueError(
                    f"Budget retry at bar {start_bar} cannot preserve prefix: "
                    f"{len(prefix)} + {retry_budget} > {model.cfg.max_dec_len}"
                )
            original = dict(wdiag, tokens=gen_toks)
            rng_gen.set_state(rng_before)
            gen_toks, processor, wdiag = decode_window(retry_budget)
            wdiag["retry_from"] = original

        win_bars, exact = _split_generated_window_bars(gen_toks, vocab.bar_id, exp_bars)
        total_windows += 1
        if exact:
            exact_bar_windows += 1
        all_bars.extend(win_bars)

        if processor is not None:
            assert tables is not None
            st0 = processor.states[0]
            window_diagnostics.append(wdiag)
            if bool(wdiag["has_budget_truncation"]):
                budget_truncated_windows += 1
            if st0.sustain is not None:
                all_sustain_bindings.update(st0.sustain.bindings)
            physics_state = st0.physics
            carry_state = physics_state.to_carry_state(tables)
        else:
            flat_win = [t for bl in win_bars for t in bl]
            carry_state = advance_carry_state(carry_state, flat_win, vocab)

    if was_training:
        model.train()

    full_tokens = [vocab.bos_id, const_tid]
    for bl in all_bars:
        full_tokens.extend(bl)
    full_tokens.append(vocab.eos_id)

    stats = {
        "total_windows": total_windows,
        "exact_bar_windows": exact_bar_windows,
        "budget_hit_windows": sum(d["budget_hit"] for d in window_diagnostics),
        "budget_retry_windows": sum("retry_from" in d for d in window_diagnostics),
        "budget_forced_tap_count": sum(d.get("budget_forced_tap_count", 0) for d in window_diagnostics),
        "budget_truncated_windows": budget_truncated_windows,
        "num_bars": len(all_bars),
        "num_tokens": len(full_tokens),
        "sustain_bindings": all_sustain_bindings if sustain_plan is not None else None,
        "window_diagnostics": window_diagnostics,
    }
    return full_tokens, stats
