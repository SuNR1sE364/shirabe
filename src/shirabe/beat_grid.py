"""Musical beat-grid extraction that separates real tempo from SV gimmicks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .aff_parser import TimingEvent


@dataclass(frozen=True)
class BeatSegment:
    start_ms: float
    bpm: float
    start_beat: float
    beats_per_bar: float = 4.0


class BeatGrid:
    """Piecewise-linear monotonic mapping between milliseconds and musical beats."""

    def __init__(self, segments: Sequence[BeatSegment]):
        if not segments:
            raise ValueError("BeatGrid requires at least one BeatSegment")
        for seg in segments:
            if seg.bpm <= 0:
                raise ValueError(f"BeatSegment BPM must be positive, got {seg.bpm}")
        self.segments: tuple[BeatSegment, ...] = tuple(segments)

    def ms_to_beat(self, t_ms: float) -> float:
        seg = self.segments[0]
        for cand in self.segments[1:]:
            if t_ms >= cand.start_ms:
                seg = cand
            else:
                break
        return seg.start_beat + (t_ms - seg.start_ms) * (seg.bpm / 60000.0)

    def beat_to_ms(self, beat: float) -> float:
        seg = self.segments[0]
        for cand in self.segments[1:]:
            if beat >= cand.start_beat:
                seg = cand
            else:
                break
        return seg.start_ms + (beat - seg.start_beat) * (60000.0 / seg.bpm)

    def beats_to_ms_array(self, beats: np.ndarray) -> np.ndarray:
        """Vectorized equivalent of beat_to_ms for float64 beat arrays."""
        b = np.asarray(beats, dtype=np.float64)
        seg_start_beats = np.array([s.start_beat for s in self.segments], dtype=np.float64)
        seg_start_ms = np.array([s.start_ms for s in self.segments], dtype=np.float64)
        seg_bpms = np.array([s.bpm for s in self.segments], dtype=np.float64)
        idx = np.clip(np.searchsorted(seg_start_beats, b, side="right") - 1, 0, len(self.segments) - 1)
        return seg_start_ms[idx] + (b - seg_start_beats[idx]) * (60000.0 / seg_bpms[idx])

    def bpms_at_beats_array(self, beats: np.ndarray) -> np.ndarray:
        """Return instantaneous musical BPM at each beat timestamp."""
        b = np.asarray(beats, dtype=np.float64)
        seg_start_beats = np.array([s.start_beat for s in self.segments], dtype=np.float64)
        seg_bpms = np.array([s.bpm for s in self.segments], dtype=np.float64)
        idx = np.clip(np.searchsorted(seg_start_beats, b, side="right") - 1, 0, len(self.segments) - 1)
        return seg_bpms[idx]

    def to_segments_dicts(self) -> list[dict[str, float]]:
        return [
            {
                "start_ms": float(s.start_ms),
                "bpm": float(s.bpm),
                "start_beat": float(s.start_beat),
                "beats_per_bar": float(s.beats_per_bar),
            }
            for s in self.segments
        ]

    @classmethod
    def from_segments_dicts(cls, items: Sequence[dict[str, float]]) -> "BeatGrid":
        return cls(
            [
                BeatSegment(
                    start_ms=float(it["start_ms"]),
                    bpm=float(it["bpm"]),
                    start_beat=float(it["start_beat"]),
                    beats_per_bar=float(it.get("beats_per_bar", 4.0)),
                )
                for it in items
            ]
        )

    def to_aff_timings(self) -> list[TimingEvent]:
        """Export clean, non-SV Arcaea timing() events (always anchored at t=0)."""
        out: list[TimingEvent] = []
        first = self.segments[0]
        out.append(TimingEvent(time=0, bpm=first.bpm, beats=first.beats_per_bar, group_id=0))
        for seg in self.segments[1:]:
            t_int = max(1, int(round(seg.start_ms)))
            if out and t_int == out[-1].time:
                out[-1] = TimingEvent(
                    time=t_int, bpm=seg.bpm, beats=seg.beats_per_bar, group_id=0
                )
            else:
                out.append(
                    TimingEvent(time=t_int, bpm=seg.bpm, beats=seg.beats_per_bar, group_id=0)
                )
        return out


def _snap_error_score(
    note_times: Sequence[int],
    t0_ms: float,
    bpm: float,
    ticks_per_beat: int,
) -> tuple[float, float]:
    """Return (fraction_within_3ms, mean_abs_error_ms) for a constant-BPM grid."""
    if not note_times:
        return (1.0, 0.0)
    beat_ms = 60000.0 / bpm
    within = 0
    err_sum = 0.0
    for nt in note_times:
        b = (nt - t0_ms) / beat_ms
        err = abs(b - round(b * ticks_per_beat) / ticks_per_beat) * beat_ms
        err_sum += err
        if err <= 3.0:
            within += 1
    return (within / len(note_times), err_sum / len(note_times))


def _is_multi_bpm_str(bpm_str: str | None) -> bool:
    if not bpm_str:
        return False
    return ("-" in bpm_str) or ("~" in bpm_str)


def build_beat_grid(
    main_timings: Sequence[TimingEvent],
    note_times: Sequence[int],
    bpm_base: float | None = None,
    bpm_str: str | None = None,
    ticks_per_beat: int = 24,
    min_sv_segment_ms: int = 80,
) -> tuple[BeatGrid, str]:
    """Construct a clean musical BeatGrid and return (grid, mode_tag).

    Strategy:
      1. If the chart has a single positive timing event -> exact constant grid.
      2. If the manifest specifies a constant musical BPM (`bpm_base`) -> test candidate
         phase anchors from timing events and pick the best-aligned constant grid.
         If that grid fails to align (<92% within 3ms), fall back to filtered multi-segment.
      3. Otherwise (true multi-BPM song) -> filter out zero/negative BPM stops and
         sub-80ms SV spikes, and integrate monotonic musical beats across segments.
    """
    timings = sorted(main_timings, key=lambda x: x.time)
    if not timings:
        if bpm_base and bpm_base > 0:
            return BeatGrid([BeatSegment(0.0, float(bpm_base), 0.0)]), "bpm_base_only"
        raise ValueError("Cannot build BeatGrid: chart has no timing events and no bpm_base")

    pos_timings = [t for t in timings if t.bpm > 0]
    unique_pos_bpms = {round(t.bpm, 2) for t in pos_timings}

    # Case 1: Pure single constant BPM chart
    if len(unique_pos_bpms) == 1 and len(pos_timings) == len(timings):
        t0 = pos_timings[0]
        return (
            BeatGrid([BeatSegment(float(t0.time), t0.bpm, 0.0, t0.beats)]),
            "constant_exact",
        )

    # Case 2: Manifest metadata says constant BPM (multi-timing is likely SV gimmicks)
    if bpm_base and bpm_base > 0 and not _is_multi_bpm_str(bpm_str):
        beat_ms = 60000.0 / bpm_base
        # Candidate anchors: 0ms, and every positive timing's phase mod beat_ms
        candidates = {0.0}
        for t in pos_timings:
            candidates.add(t.time % beat_ms)
        # Also test dominant BPM from positive timings if bpm_base is half/double
        best_score = (-1.0, float("inf"))
        best_t0 = 0.0
        for cand_t0 in candidates:
            frac, mae = _snap_error_score(note_times, cand_t0, bpm_base, ticks_per_beat)
            if (frac > best_score[0] + 1e-6) or (
                abs(frac - best_score[0]) <= 1e-6 and mae < best_score[1]
            ):
                best_score = (frac, mae)
                best_t0 = cand_t0
        if best_score[0] >= 0.92:
            # Anchor at beat 0 = best_t0 (in [0, beat_ms))
            return (
                BeatGrid([BeatSegment(best_t0, float(bpm_base), 0.0, 4.0)]),
                "constant_sv_stripped",
            )

    # Case 3: True multi-BPM (or complex SV chart where constant BPM didn't fit)
    # Filter out bpm <= 0 and ultra-short SV spikes (< min_sv_segment_ms)
    filtered: list[TimingEvent] = []
    for i, ev in enumerate(timings):
        if ev.bpm <= 0:
            continue
        next_t = timings[i + 1].time if i + 1 < len(timings) else None
        if next_t is not None and (next_t - ev.time) < min_sv_segment_ms:
            continue
        if filtered and math.isclose(filtered[-1].bpm, ev.bpm, abs_tol=1e-2):
            continue
        filtered.append(ev)

    if not filtered:
        # All positive segments were shorter than threshold; use bpm_base or first positive
        fallback_bpm = float(bpm_base) if (bpm_base and bpm_base > 0) else pos_timings[0].bpm
        return BeatGrid([BeatSegment(0.0, fallback_bpm, 0.0, 4.0)]), "fallback_positive"

    segments: list[BeatSegment] = []
    cur_beat = 0.0
    prev_ms = float(filtered[0].time)
    prev_bpm = filtered[0].bpm
    segments.append(BeatSegment(prev_ms, prev_bpm, 0.0, filtered[0].beats))

    for ev in filtered[1:]:
        dt = float(ev.time) - prev_ms
        if dt <= 0:
            continue
        cur_beat += dt * (prev_bpm / 60000.0)
        segments.append(BeatSegment(float(ev.time), ev.bpm, cur_beat, ev.beats))
        prev_ms = float(ev.time)
        prev_bpm = ev.bpm

    return BeatGrid(segments), "multi_bpm_filtered"
