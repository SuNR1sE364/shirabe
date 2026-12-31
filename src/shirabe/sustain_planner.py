"""Whole-song Sustain Planner V1/V2 & local onset refinement.

Architecture:
  1. MultiScaleSongEncoder:
     - 96 ticks/bar fine localization stem (Demucs 100d + uncompressed 96 fpb melodic contour diff
       + Meta 8d + frozen Rhythm V3 8-channel probabilities + availability + orig_hard + constant
       + intra-bar tick embeddings).
     - 24 frames/bar local bidirectional Shifted-Window Conformer (4 layers, 16-bar window with
       8-bar shift for O(L*W) scaling up to 284+ bars without wrap-around leakage).
     - 4 frames/bar whole-song global Conformer (2 layers, full-song self-attention capturing
       chorus call-and-response and macro density).
     - Top-down FPN fusion back to 96 ticks/bar fine grid (`enc_96`) and 24 fpb memory (`enc_24`).
  2. Auxiliary per-tick heads on `enc_96`:
     - Arc & Hold & Total occupancy (0/1/2), plus per-kind start/end counts (0/1/2).
  3. Sparse autoregressive trackless/colorless interval decoder (`SustainIntervalDecoder`, 4 layers):
     - Canonical order `(start_tick, kind_id, end_tick)` with `arc=0, hold=1`.
     - Predicts `start_tick / STOP -> kind -> end_tick` via fine-grid pointer attention over
       `enc_96` with conditional relative-duration biases (`dt % 24` + quarter-beat buckets)
       and auxiliary 9-bucket duration supervision covering the 1.5-beat Hold peak.
     - Shared `SustainDecodingFSM` strictly enforces canonical order, 2-hand capacity, min lengths
       (Arc >= 48t, Hold >= 36t / 72t at BPM >= 255), valid end feasibility, and invalid-gap masking.
  4. Shared-encoder local `OnsetRefinementModule`:
     - Predicts `other_onset` (and optional `other_chord`) inside closed plan spans while keeping
       ticks outside plan spans 100% faithful to Rhythm V3 and deterministically zeroing `A(t) == 2`.
     - Inference applies single-hand fast 3-run (`validator.is_single_hand_fast_time_window`) and
       near-duplicate (< 25 ms) conflict suppression before constructing an immutable SongSustainPlan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import threading
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from .arc_combo import calc_arc_interval, export_hold, hold_points, min_plan_hold_ticks
from .audio_features import ACOUSTIC_DIM, MERT_DIM, META_DIM
from .audio_ssm import MACRO_SUMMARY_DIM, SSM_STAGE2_REF_THRESHOLD, audio_valid_from_meta, compute_audio_ssm
from .beat_grid import BeatGrid
from .rhythm_conditioning import MELODY_ACOUSTIC_END, MELODY_ACOUSTIC_START, MELODY_RAW_DIM
from .sustain_plan import PlannedSustain, SongSustainPlan
from .validator import TAP_TOO_NEAR_MS, is_single_hand_fast_time_window

KIND_ARC = 0
KIND_HOLD = 1
KIND_NAMES: tuple[str, str] = ("arc", "hold")
ARC_MIN_TICKS = 48
MIN_PLAN_SUSTAIN_MS = 150

# 9 duration buckets (beats): <2, [2,3), [3,4), [4,6), [6,8), [8,12), [12,16), [16,24), >=24
DURATION_BUCKET_EDGES_BEATS: tuple[float, ...] = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
NUM_DURATION_BUCKETS = len(DURATION_BUCKET_EDGES_BEATS) + 1

# Relative duration bias resolution for end_tick pointer:
# 6 ticks = 1/4 beat, 64 bins cover [0, 16) beats, bin 64 covers >= 16 beats.
DUR_GRID_STEP_TICKS = 6
NUM_DUR_GRID_BINS = 65

# Plan refinement feature dimension (10 plan + 3 raw rhythm = 13)
PLAN_REFINE_CORE_DIM = 10
PLAN_REFINE_INPUT_DIM = 13

# Expanded causal history echo feature dimension:
# 6 raw ([S_arc, E_arc, A_arc, S_hold, A_hold, e_hold]) + 6 gate-modulated (g * raw) + [g, g^2] = 14
ECHO_FEAT_DIM_V2 = 14

# Decoder slot-state conditioning dimension:
# [active_count/2, s0_arc, s0_hold, log1p(s0_rem), s1_arc, s1_hold, log1p(s1_rem)]
SLOT_STATE_DIM = 7

# Refinement region IDs for disaggregated loss/metric auditing
REGION_OUTSIDE = 0
REGION_SOLO_ARC = 1
REGION_SOLO_HOLD = 2
REGION_BOUNDARY_FREE = 3
REGION_DOUBLE_OCC = 4


def duration_ticks_to_bucket(dur_ticks: int | np.ndarray) -> int | np.ndarray:
    """Map interval duration in 24-PPQ ticks to bucket index in [0, 8]."""
    if isinstance(dur_ticks, np.ndarray):
        beats = dur_ticks.astype(np.float64) / 24.0
        return np.searchsorted(
            np.asarray(DURATION_BUCKET_EDGES_BEATS, dtype=np.float64),
            beats,
            side="right",
        ).astype(np.int64)
    beats_f = float(dur_ticks) / 24.0
    for idx, edge in enumerate(DURATION_BUCKET_EDGES_BEATS):
        if beats_f < edge:
            return idx
    return NUM_DURATION_BUCKETS - 1


def _enforce_min_duration(ms_int: np.ndarray, spans: np.ndarray, min_ms: int) -> None:
    """Extend short spans in place. An end at len(ms_int) is unreachable."""
    ends = np.arange(len(ms_int)) + spans
    starts = np.flatnonzero(ends < len(ms_int))
    short = starts[ms_int[ends[starts]] - ms_int[starts] < min_ms]
    spans[short] = np.searchsorted(ms_int, ms_int[short] + min_ms, side="left") - short


def compute_arc_min_ticks(
    ms_int: np.ndarray, *, min_ticks: int = ARC_MIN_TICKS, min_ms: int = MIN_PLAN_SUSTAIN_MS
) -> np.ndarray:
    arc_min = np.full(len(ms_int), int(min_ticks), dtype=np.int64)
    _enforce_min_duration(ms_int, arc_min, min_ms)
    return arc_min


def compute_bpm_and_hold_min_ticks(
    grid: BeatGrid,
    num_ticks: int,
    tick_shift: int = 0,
    *,
    min_ms: int = MIN_PLAN_SUSTAIN_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-tick (chart_ms_int, effective_bpm, min_plan_hold_ticks) matching arc_labels.py."""
    timings = grid.to_aff_timings()
    if not timings:
        raise ValueError("BeatGrid produced empty AFF timings")
    ticks = np.arange(num_ticks, dtype=np.float64)
    ms_float = grid.beats_to_ms_array((ticks - float(tick_shift)) / 24.0)
    # Match Python's round() exactly via np.rint (both round half to even)
    ms_int = np.rint(ms_float).astype(np.int64)
    clamped_ms = np.maximum(0, ms_int)

    t_times = np.asarray([int(t.time) for t in timings], dtype=np.int64)
    t_bpms = np.asarray([float(t.bpm) for t in timings], dtype=np.float64)
    idx = np.clip(np.searchsorted(t_times, clamped_ms, side="right") - 1, 0, len(t_bpms) - 1)
    bpms = t_bpms[idx]

    # Exact float32 threshold check matching arc_combo.min_plan_hold_ticks
    uniq_bpms = np.unique(bpms)
    hold_min = np.full(num_ticks, 36, dtype=np.int64)
    for b in uniq_bpms:
        if min_plan_hold_ticks(float(b)) == 72:
            hold_min[bpms == b] = 72

    # Cross-BPM jump guard: when a Hold crosses an upward timing() BPM transition, 36t/72t
    # spans fewer milliseconds than 3*I(bpm_start) and downgrades to 1-Combo upon AFF export.
    # Advance hold_min[t] to the exact earliest tick whose exported Hold reaches >= 2 combo.
    if len(timings) > 1:
        checked_ticks: set[int] = set()
        for k in range(1, len(timings)):
            t_jump = int(timings[k].time)
            jump_idx = int(np.searchsorted(ms_int, t_jump, side="left"))
            lo_t = max(0, jump_idx - 72)
            for t in range(lo_t, min(num_ticks, jump_idx)):
                if t in checked_ticks:
                    continue
                e_idx = t + int(hold_min[t])
                if e_idx >= num_ticks or int(ms_int[e_idx]) <= t_jump:
                    continue
                checked_ticks.add(t)
                s_raw = int(ms_int[t])
                s_exp, e_exp, bpm_eff = export_hold(s_raw, int(ms_int[e_idx]), grid)
                if len(hold_points(s_exp, e_exp, bpm_eff)) >= 2:
                    continue
                interval = calc_arc_interval(bpm_eff)
                if not math.isfinite(interval):
                    hold_min[t] = num_ticks
                    continue
                target_ms = max(0, s_raw) + math.ceil(3.0 * interval)
                cand = max(e_idx + 1, int(np.searchsorted(ms_int, target_ms - 1, side="left")))
                while cand < num_ticks:
                    se, ee, be = export_hold(s_raw, int(ms_int[cand]), grid)
                    if len(hold_points(se, ee, be)) >= 2:
                        break
                    cand += 1
                hold_min[t] = (cand - t) if cand < num_ticks else num_ticks
    if min_ms > 0:
        _enforce_min_duration(ms_int, hold_min, min_ms)
    return ms_int, bpms, hold_min


def compute_next_invalid_after(valid_mask: np.ndarray) -> np.ndarray:
    """For each tick t, return the smallest index s >= t with valid_mask[s] == False, or num_ticks.

    Matches SongSustainPlan.valid_end_mask(t): valid ends satisfy start_tick < end_tick < stop.
    If valid_mask[t] is False, stop == t.
    """
    n = len(valid_mask)
    stop = np.where(valid_mask, n, np.arange(n, dtype=np.int64))
    np.minimum.accumulate(stop[::-1], out=stop[::-1])
    return stop


class SustainDecodingFSM:
    """Exact canonical-order interval state machine shared by training masks and inference decoding.

    Canonical order: `(start_tick, kind_id, end_tick)` with `arc=0, hold=1`.
    Half-open occupancy `[start_tick, end_tick)` with release-before-start semantics.
    """

    def __init__(
        self,
        num_ticks: int,
        hold_min_ticks: np.ndarray,
        valid_mask: np.ndarray | None = None,
        *,
        arc_only: bool = False,
        arc_min_ticks: np.ndarray | None = None,
    ):
        if num_ticks <= 0:
            raise ValueError(f"num_ticks must be positive, got {num_ticks}")
        if len(hold_min_ticks) != num_ticks:
            raise ValueError(f"hold_min_ticks length {len(hold_min_ticks)} != num_ticks {num_ticks}")
        self.num_ticks = int(num_ticks)
        self.hold_min_ticks = np.asarray(hold_min_ticks, dtype=np.int64)
        self.arc_min_ticks = (
            np.full(num_ticks, ARC_MIN_TICKS, dtype=np.int64)
            if arc_min_ticks is None
            else np.asarray(arc_min_ticks, dtype=np.int64)
        )
        if self.arc_min_ticks.shape != (num_ticks,):
            raise ValueError(f"arc_min_ticks shape {self.arc_min_ticks.shape} != ({num_ticks},)")
        self.valid_mask = (
            np.ones(num_ticks, dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool).copy()
        )
        if len(self.valid_mask) != num_ticks:
            raise ValueError("valid_mask length mismatch")
        self.arc_only = bool(arc_only)
        self.next_invalid_after = compute_next_invalid_after(self.valid_mask)
        # Timing and invalid gaps do not change between events. Only the
        # available prefix, boundary tick and STOP depend on the FSM state.
        ticks = np.arange(self.num_ticks, dtype=np.int64)
        min_span = self.arc_min_ticks if arc_only else np.minimum(self.arc_min_ticks, self.hold_min_ticks)
        self._possible_starts = self.valid_mask & (ticks + min_span < self.next_invalid_after)

        self.events: list[tuple[int, int, int]] = []  # (start_tick, kind_id, end_tick)
        self.slot_ends: list[int] = [-1, -1]
        self.slot_kinds: list[int] = [-1, -1]  # -1 empty, 0 arc, 1 hold

    def min_len(self, start_tick: int, kind_id: int) -> int:
        if kind_id == KIND_ARC:
            return int(self.arc_min_ticks[start_tick])
        if kind_id == KIND_HOLD:
            return int(self.hold_min_ticks[start_tick])
        raise ValueError(f"Invalid kind_id: {kind_id}")

    def legal_end_bounds(self, start_tick: int, kind_id: int) -> tuple[int, int] | None:
        """Return inclusive legal end-tick bounds (lo, hi), or None if (start_tick, kind_id) is illegal."""
        if self.arc_only and kind_id == KIND_HOLD:
            return None
        if not (0 <= start_tick < self.num_ticks) or not self.valid_mask[start_tick]:
            return None
        if self.events:
            ps, pk, pe = self.events[-1]
            if start_tick < ps:
                return None
            if start_tick == ps and kind_id < pk:
                return None
        # Release-before-start: a slot with end <= start_tick is free at start_tick.
        if min(self.slot_ends) > start_tick:
            return None

        lo = start_tick + self.min_len(start_tick, kind_id)
        if self.events:
            ps, pk, pe = self.events[-1]
            if start_tick == ps and kind_id == pk:
                lo = max(lo, pe)
        hi = int(self.next_invalid_after[start_tick]) - 1
        if lo > hi:
            return None
        return lo, hi

    def legal_kinds(self, start_tick: int) -> tuple[bool, bool]:
        """Return (can_arc, can_hold) for start_tick."""
        return (
            self.legal_end_bounds(start_tick, KIND_ARC) is not None,
            self.legal_end_bounds(start_tick, KIND_HOLD) is not None,
        )

    def legal_end_mask(self, start_tick: int, kind_id: int) -> np.ndarray:
        """Return bool mask of shape (num_ticks,) for legal end_tick values."""
        mask = np.zeros(self.num_ticks, dtype=bool)
        bounds = self.legal_end_bounds(start_tick, kind_id)
        if bounds is not None:
            lo, hi = bounds
            mask[lo : hi + 1] = True
        return mask

    def legal_start_mask(self, stop_boundary: int | None = None) -> np.ndarray:
        """Return bool mask of shape (num_ticks + 1,) for legal start_tick + STOP (index num_ticks).

        When `stop_boundary` is supplied (during training with invalid gaps), ticks >= stop_boundary
        and STOP (if stop_boundary < num_ticks) are masked out so loss only compares candidates inside
        the current contiguous valid segment.
        """
        n = self.num_ticks
        mask = np.zeros(n + 1, dtype=bool)
        min_free = min(self.slot_ends)

        if not self.events:
            min_s = 0
        else:
            ps, _, _ = self.events[-1]
            min_s = max(ps, min_free)

        hi_limit = n if stop_boundary is None else min(n, int(stop_boundary))
        if min_s < hi_limit:
            sl = slice(min_s, hi_limit)
            mask[sl] = self._possible_starts[sl]
            # Exact check at boundary tick == prev_start (handles pk==1 forbidding arc & end >= pe)
            if self.events and min_s == self.events[-1][0]:
                ca, ch = self.legal_kinds(min_s)
                mask[min_s] = ca or ch

        # STOP is legal unless truncated by a downstream invalid gap during training supervision.
        if stop_boundary is None or stop_boundary >= n:
            mask[n] = True
        return mask

    def slot_state_features(self) -> np.ndarray:
        """Return 7-dim float32 summary of current slot occupancy evaluated at latest start_tick."""
        feat = np.zeros(SLOT_STATE_DIM, dtype=np.float32)
        if not self.events:
            return feat
        cur_t = self.events[-1][0]
        active = 0
        for s_idx in (0, 1):
            if self.slot_ends[s_idx] > cur_t:
                active += 1
                base = 1 + s_idx * 3
                if self.slot_kinds[s_idx] == KIND_ARC:
                    feat[base] = 1.0
                elif self.slot_kinds[s_idx] == KIND_HOLD:
                    feat[base + 1] = 1.0
                feat[base + 2] = math.log1p(float(self.slot_ends[s_idx] - cur_t) / 24.0)
        feat[0] = active / 2.0
        return feat

    def step(self, start_tick: int, kind_id: int, end_tick: int) -> int:
        """Commit one interval and return its assigned anonymous slot (0 or 1)."""
        bounds = self.legal_end_bounds(start_tick, kind_id)
        if bounds is None:
            raise ValueError(
                f"Illegal sustain start/kind ({start_tick}, {kind_id}) after {self.events[-1] if self.events else None}"
            )
        lo, hi = bounds
        if not (lo <= end_tick <= hi):
            raise ValueError(
                f"Illegal end_tick={end_tick} for ({start_tick}, {kind_id}); legal=[{lo}, {hi}]"
            )
        slot = 0 if self.slot_ends[0] <= start_tick else 1
        self.slot_ends[slot] = int(end_tick)
        self.slot_kinds[slot] = int(kind_id)
        self.events.append((int(start_tick), int(kind_id), int(end_tick)))
        return slot


def build_plan_refine_features(
    num_ticks: int,
    events: Sequence[PlannedSustain],
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-tick (T, 10) plan features, (T,) in_span bool, and (T,) region int8.

    Core feature layout (10 dims):
      0..2: S_arc, E_arc, A_arc
      3..5: S_hold, E_hold, A_hold
      6:    in_any_span (closed span [start_tick, end_tick])
      7:    occ_total / 2.0
      8:    log1p(max_elapsed_beats)
      9:    log1p(min_remaining_beats)
    """
    feat = np.zeros((num_ticks, PLAN_REFINE_CORE_DIM), dtype=np.float32)
    in_span = np.zeros(num_ticks, dtype=bool)
    max_elapsed = np.zeros(num_ticks, dtype=np.float32)
    min_rem = np.full(num_ticks, np.inf, dtype=np.float32)

    for e in events:
        a, b = int(e.start_tick), int(e.end_tick)
        if e.kind == "arc":
            feat[a, 0] += 1.0
            feat[b, 1] += 1.0
            feat[a:b, 2] += 1.0
        else:
            feat[a, 3] += 1.0
            feat[b, 4] += 1.0
            feat[a:b, 5] += 1.0
        in_span[a : b + 1] = True
        ticks = np.arange(a, b + 1, dtype=np.float32)
        el = (ticks - float(a)) / 24.0
        rm = (float(b) - ticks) / 24.0
        sl = slice(a, b + 1)
        max_elapsed[sl] = np.maximum(max_elapsed[sl], el)
        min_rem[sl] = np.minimum(min_rem[sl], rm)

    occ = np.rint(feat[:, 2] + feat[:, 5]).astype(np.int8)
    occ_arc = np.rint(feat[:, 2]).astype(np.int8)
    occ_hold = np.rint(feat[:, 5]).astype(np.int8)

    feat[:, 6] = in_span.astype(np.float32)
    feat[:, 7] = occ.astype(np.float32) / 2.0
    feat[:, 8] = np.log1p(max_elapsed)
    feat[:, 9] = np.where(np.isfinite(min_rem), np.log1p(min_rem), 0.0).astype(np.float32)

    region = np.full(num_ticks, REGION_OUTSIDE, dtype=np.int8)
    region[in_span & (occ == 0)] = REGION_BOUNDARY_FREE
    region[in_span & (occ == 1) & (occ_arc == 1)] = REGION_SOLO_ARC
    region[in_span & (occ == 1) & (occ_hold == 1)] = REGION_SOLO_HOLD
    region[occ >= 2] = REGION_DOUBLE_OCC

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        feat[~vm] = 0.0
    return feat, in_span, region


def build_teacher_forcing_targets(
    plan: SongSustainPlan,
    hold_min_ticks: np.ndarray,
    *,
    arc_only: bool = False,
    other_chord: np.ndarray | None = None,
    train_decoder: bool = True,
) -> dict[str, np.ndarray]:
    """Build exact whole-song targets, FSM masks, and invalid-gap loss masks for training."""
    eff_plan = plan.arc_only() if arc_only else plan
    n = eff_plan.num_ticks
    view = eff_plan.window(0, n)
    valid = view.valid.copy()

    fsm = SustainDecodingFSM(n, hold_min_ticks, valid, arc_only=arc_only)
    events = eff_plan.events
    # M2 only consumes dense occupancy, boundary and refinement targets.
    decoder_events = events if train_decoder else ()
    k = len(decoder_events)

    ev_start = np.zeros(k, dtype=np.int64)
    ev_kind = np.zeros(k, dtype=np.int64)
    ev_end = np.zeros(k, dtype=np.int64)
    ev_dur_bucket = np.zeros(k, dtype=np.int64)
    ev_slot_state = np.zeros((k + 1, SLOT_STATE_DIM), dtype=np.float32)

    start_target = np.zeros(k + 1, dtype=np.int64)
    start_loss_valid = np.zeros(k + 1, dtype=bool)
    start_legal_mask = np.zeros((k + 1, n + 1), dtype=bool)
    kind_legal_mask = np.zeros((k, 2), dtype=bool)
    end_legal_mask = np.zeros((k, n), dtype=bool)

    for i, e in enumerate(decoder_events):
        ev_slot_state[i] = fsm.slot_state_features()
        prev_s = 0 if i == 0 else int(events[i - 1].start_tick)
        stop_bdy = int(fsm.next_invalid_after[prev_s])
        kind_id = KIND_ARC if e.kind == "arc" else KIND_HOLD

        if e.start_tick < stop_bdy:
            s_mask = fsm.legal_start_mask(stop_boundary=stop_bdy)
            if not s_mask[e.start_tick]:
                raise ValueError(
                    f"Ground-truth event {e} failed FSM start legality in {eff_plan.song_id}"
                )
            start_legal_mask[i] = s_mask
            start_loss_valid[i] = True
        else:
            # Crossed an invalid/multi-finger gap: mask L_start_or_stop for this step,
            # but keep the target token valid as conditioning for subsequent steps.
            start_legal_mask[i, e.start_tick] = True
            start_loss_valid[i] = False
        start_target[i] = e.start_tick

        ca, ch = fsm.legal_kinds(e.start_tick)
        kind_legal_mask[i, 0] = ca
        kind_legal_mask[i, 1] = ch
        if not kind_legal_mask[i, kind_id]:
            raise ValueError(f"Ground-truth kind {e.kind} illegal at tick {e.start_tick} in {eff_plan.song_id}")

        e_mask = fsm.legal_end_mask(e.start_tick, kind_id)
        if not e_mask[e.end_tick]:
            raise ValueError(f"Ground-truth end {e.end_tick} illegal for {e} in {eff_plan.song_id}")
        end_legal_mask[i] = e_mask

        ev_start[i] = e.start_tick
        ev_kind[i] = kind_id
        ev_end[i] = e.end_tick
        ev_dur_bucket[i] = int(duration_ticks_to_bucket(e.end_tick - e.start_tick))
        fsm.step(e.start_tick, kind_id, e.end_tick)

    # Final STOP step (index k)
    ev_slot_state[k] = fsm.slot_state_features()
    prev_s = 0 if k == 0 else int(events[-1].start_tick)
    stop_bdy = int(fsm.next_invalid_after[prev_s])
    start_target[k] = n
    if stop_bdy >= n:
        start_legal_mask[k] = fsm.legal_start_mask(stop_boundary=n)
        start_loss_valid[k] = True
    else:
        start_legal_mask[k, n] = True
        start_loss_valid[k] = False

    plan_refine_core, in_span, refine_region = build_plan_refine_features(n, events, valid)
    occ_arc = np.clip(view.A_arc.astype(np.int64), 0, 2)
    occ_hold = np.clip(view.A_hold.astype(np.int64), 0, 2)
    occ_total = np.clip((view.A_arc + view.A_hold).astype(np.int64), 0, 2)
    bdy_s_arc = np.clip(view.S_arc.astype(np.int64), 0, 2)
    bdy_e_arc = np.clip(view.E_arc.astype(np.int64), 0, 2)
    bdy_s_hold = np.clip(view.S_hold.astype(np.int64), 0, 2)
    bdy_e_hold = np.clip(view.E_hold.astype(np.int64), 0, 2)

    refine_mask = in_span & (occ_total < 2) & valid
    refine_target = view.other_onset.astype(np.float32)

    chord_mask = np.zeros(n, dtype=bool)
    chord_target = np.zeros(n, dtype=np.float32)
    if other_chord is not None:
        if len(other_chord) != n:
            raise ValueError(f"other_chord length {len(other_chord)} != num_ticks {n}")
        # Only possible to have >=2 other onsets on free boundary ticks (occ_total == 0) with other_onset == 1.
        chord_mask = refine_mask & (occ_total == 0) & view.other_onset
        chord_target = np.asarray(other_chord, dtype=np.float32)

    return {
        "valid_mask": valid,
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
    }


@dataclass
class SustainPlannerConfig:
    d_model: int = 384
    nhead: int = 6
    dim_feedforward: int = 1536
    local_enc_layers: int = 4
    global_enc_layers: int = 2
    dec_layers: int = 4
    refine_layers: int = 2
    conv_kernel: int = 15
    local_attn_window: int = 384  # 16 bars @ 24 fpb; <= 0 disables windowing (full attention)
    dropout: float = 0.15
    arc_only: bool = False
    enable_decoder: bool = True
    acoustic_dim: int = ACOUSTIC_DIM
    mert_dim: int = MERT_DIM
    meta_dim: int = META_DIM
    rhythm_dim: int = 8
    variant: str = "v1"
    ref_tau: float = 10.0
    echo_feat_dim: int = ECHO_FEAT_DIM_V2
    subtract_committed_echo: bool = False

    def __post_init__(self) -> None:
        if self.variant not in ("v1", "S0-FT", "S1", "S2", "S3"):
            raise ValueError(f"Unknown planner variant: {self.variant}")
        if self.variant != "v1" and not self.enable_decoder:
            raise ValueError("V2 requires the M3 interval decoder")
        if not math.isfinite(self.ref_tau) or self.ref_tau <= 0:
            raise ValueError(f"Invalid history inverse temperature: {self.ref_tau}")
        if self.echo_feat_dim not in (6, ECHO_FEAT_DIM_V2):
            raise ValueError(f"Unsupported echo_feat_dim: {self.echo_feat_dim}")

    @property
    def use_dt(self) -> bool:
        return self.variant in ("S1", "S3")

    @property
    def use_ssm(self) -> bool:
        return self.variant in ("S2", "S3")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SustainPlannerConfig":
        valid = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid}
        # Legacy V2 checkpoints saved before echo_feat_dim was introduced used 6 raw echo channels.
        if "echo_feat_dim" not in filtered and filtered.get("variant", "v1") in ("S2", "S3"):
            filtered["echo_feat_dim"] = 6
        return cls(**filtered)


def planner_audio_structure(
    mert: np.ndarray, acoustic: np.ndarray, meta: np.ndarray, invalid: Sequence[tuple[int, int]],
) -> dict[str, np.ndarray]:
    """Compute on clean features once, before any noise, batching or inference chunking."""
    ssm = compute_audio_ssm(mert, acoustic, audio_valid_from_meta(meta), invalid_intervals=invalid)
    # The 0.45 threshold is calibrated on raw beat_z similarity, not S_p4_src (sharpened).
    p4 = ssm.S_p4.copy()
    p4[:, ssm.invalid_source_bars] = 0
    return {"s1_sharp": ssm.S1_sharp, "bar_macro": ssm.bar_macro_summary, "s_p4": p4}


def expand_echo_features(echo: torch.Tensor) -> torch.Tensor:
    """Deterministically expand 6-ch causal echo (..., T, 6) to 14-ch with E_hold and gate modulation.

    Layout (14 dims):
      0..4:  raw pooled [S_arc, E_arc, A_arc, S_hold, A_hold]
      5:     e_hold_est = relu(A_hold[t-1] - A_hold[t]) (causal falling edge of pooled A_hold)
      6..11: gate * [S_arc, E_arc, A_arc, S_hold, A_hold, e_hold_est]
      12:    gate
      13:    gate^2
    Strictly preserves cursor causality because every operation is applied solely to the already-causal `echo`.
    """
    p = echo[..., :5]
    g = echo[..., 5:6]
    a_hold = echo[..., 4:5]
    a_hold_prev = F.pad(a_hold[..., :-1, :], (0, 0, 1, 0))
    e_hold = (a_hold_prev - a_hold).relu()
    raw6 = torch.cat((p, e_hold), dim=-1)
    return torch.cat((raw6, raw6 * g, g, g * g), dim=-1)


@dataclass
class PlannerHistory:
    """One row per local query bar, all source bars in absolute song coordinates."""

    similarity: torch.Tensor  # (B, local_bars, song_bars), invalid sources already zeroed
    plan: torch.Tensor        # (B, song_ticks, 5), S_arc, E_arc, A_arc, S_hold, A_hold
    first_bar: int = 0

    def project(self, cursor_bar: torch.Tensor, tau: float) -> torch.Tensor:
        """(B,K,T,6) without expanding the 96x5 grid along the source/query product."""
        b, queries, sources = self.similarity.shape
        src = torch.arange(sources, device=self.plan.device)
        query = torch.arange(queries, device=self.plan.device) + self.first_bar
        sim = self.similarity.float()
        eligible = (sim >= SSM_STAGE2_REF_THRESHOLD) & (src < query[:, None])
        # Even for far-future candidates, only bars closed *before* this step are immutable.
        legal = eligible[:, None] & (src < cursor_bar[:, :, None, None])
        scores = sim[:, None].masked_fill(~legal, 0.0)
        peak = scores.amax(dim=-1, keepdim=True)
        weights = ((scores - peak) * tau).exp() * legal
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        gate = (peak - SSM_STAGE2_REF_THRESHOLD).relu() / (1 - SSM_STAGE2_REF_THRESHOLD)
        pooled = torch.bmm(weights.flatten(1, 2), self.plan.reshape(b, sources, 96 * 5))
        pooled = pooled.view(b, -1, queries, 96, 5)
        gate = gate.to(pooled.dtype).unsqueeze(-1).expand(-1, -1, -1, 96, 1)
        return torch.cat((pooled, gate), dim=-1).flatten(2, 3)

    def project_dot(
        self,
        cursor_bar: torch.Tensor,
        tau: float,
        proj_w: torch.Tensor,
        *,
        prev_start: torch.Tensor | None = None,
        prev_kind: torch.Tensor | None = None,
        tick_offset: int = 0,
    ) -> torch.Tensor:
        """Compute echo dot product (6-ch or 14-ch expanded) without materializing huge (B,K,T,C) tensors."""
        b, queries, sources = self.similarity.shape
        src = torch.arange(sources, device=self.plan.device)
        query = torch.arange(queries, device=self.plan.device) + self.first_bar
        sim = self.similarity.float()
        eligible = (sim >= SSM_STAGE2_REF_THRESHOLD) & (src < query[:, None])
        legal = eligible[:, None] & (src < cursor_bar[:, :, None, None])
        scores = sim[:, None].masked_fill(~legal, 0.0)
        peak = scores.amax(dim=-1, keepdim=True)
        weights = ((scores - peak) * tau).exp() * legal
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        gate = (peak - SSM_STAGE2_REF_THRESHOLD).relu() / (1 - SSM_STAGE2_REF_THRESHOLD)  # (b, k, q, 1)
        pooled = torch.bmm(weights.flatten(1, 2), self.plan.reshape(b, sources, 96 * 5))
        k_steps = cursor_bar.size(1)
        pooled = pooled.view(b, k_steps, queries, 96, 5)
        w = proj_w[:, :k_steps].float()
        if w.size(-1) == 6:
            eff_p = w[:, :, None, :5].expand(-1, -1, queries, -1)
            dot5 = torch.einsum("bkqtc,bkc->bkqt", pooled, w[..., :5])
            dotg = gate * w[..., 5:6].unsqueeze(2)
            out = (dot5 + dotg).flatten(2, 3)
        else:
            # 14-ch expanded algebra: fold bar-constant gate into weights so no (B,K,T,14) buffer is allocated
            g = gate  # (b, k, q, 1)
            eff_p = w[:, :, None, :5] + g * w[:, :, None, 6:11]  # (b, k, q, 5)
            eff_eh = w[:, :, None, 5:6] + g * w[:, :, None, 11:12]  # (b, k, q, 1)
            eff_const = g * w[:, :, None, 12:13] + (g * g) * w[:, :, None, 13:14]  # (b, k, q, 1)
            dot5 = torch.einsum("bkqtc,bkqc->bkqt", pooled, eff_p)
            a_h = pooled[..., 4].flatten(2, 3)  # (b, k, T)
            e_h = (F.pad(a_h[..., :-1], (1, 0)) - a_h).relu()
            out = dot5.flatten(2, 3) + e_h * eff_eh.expand(-1, -1, -1, 96).flatten(2, 3) + eff_const.expand(-1, -1, -1, 96).flatten(2, 3)
        if prev_start is not None and prev_kind is not None:
            t_loc = prev_start[:, :k_steps] - tick_offset
            valid = (prev_start[:, :k_steps] >= tick_offset) & (t_loc < queries * 96) & (prev_kind[:, :k_steps] >= 0)
            if valid.any():
                vb, vk = valid.nonzero(as_tuple=True)
                vt = t_loc[vb, vk]
                vq = vt // 96
                vtau = vt % 96
                vc = torch.where(prev_kind[vb, vk] == KIND_HOLD, 3, 0)
                old_v = pooled[vb, vk, vq, vtau, vc]
                delta = (old_v - 1.0).clamp_min(0.0) - old_v
                out = out.clone()
                out[vb, vk, vt] = out[vb, vk, vt] + delta * eff_p[vb, vk, vq, vc]
        return out

    def project_step(self, cursor_bar_int: int | torch.Tensor, tau: float) -> torch.Tensor:
        """Cache the current cursor projection until a visible source changes."""
        if isinstance(cursor_bar_int, torch.Tensor):
            # Graph replay reads the live cursor and plan in device memory.
            return self.project(cursor_bar_int.reshape(1, 1), tau)
        cache_key = (int(cursor_bar_int), float(tau))
        cached = getattr(self, "_step_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        cursor = torch.full((1, 1), cursor_bar_int, dtype=torch.long, device=self.plan.device)
        out = self.project(cursor, tau)
        self._step_cache = (cache_key, out)
        return out

    def commit(self, start: int, kind: int, end: int) -> None:
        """Update the single-song sampling grid only after FSM acceptance (absolute ticks)."""
        if kind == KIND_ARC:
            self.plan[0, start, 0] += 1
            self.plan[0, end, 1] += 1
            self.plan[0, start:end, 2] += 1
        else:
            self.plan[0, start, 3] += 1
            self.plan[0, start:end, 4] += 1
        # A projection only reads bars strictly before its cursor. A new event
        # starting at or beyond it cannot change that projection.
        cached = getattr(self, "_step_cache", None)
        if cached is not None and start < cached[0][0] * 96:
            self._step_cache = None


def _sinusoidal_positions(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class _DepthwiseSeparableResBlock(nn.Module):
    """Lightweight O(T) residual depthwise-separable 1D conv block for 96 fpb fine localization."""

    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        pad = (kernel_size // 2) * dilation
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keep_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        if keep_mask is not None:
            h = h * keep_mask[:, None, :].to(h.dtype)
        h = self.dw(h)
        h = F.glu(self.pw1(h), dim=1)
        h = self.pw2(self.drop(h)).transpose(1, 2)
        out = x + self.drop(h)
        if keep_mask is not None:
            out = out * keep_mask[:, :, None].to(out.dtype)
        return out


class ShiftedWindowConformerBlock(nn.Module):
    """Bidirectional Conformer block supporting global or shifted-window SDPA with strict pad safety."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        conv_kernel: int,
        dropout: float,
        *,
        window_size: int = 0,
        shift_size: int = 0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = float(dropout)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)

        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1_w1 = nn.Linear(d_model, d_ff)
        self.ffn1_w2 = nn.Linear(d_ff, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=d_model,
        )
        self.dw_norm = nn.GroupNorm(8, d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2_w1 = nn.Linear(d_model, d_ff)
        self.ffn2_w2 = nn.Linear(d_ff, d_model)

        self.final_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def _self_attn(self, x: torch.Tensor, keep_mask: torch.Tensor | None, bias: torch.Tensor | None) -> torch.Tensor:
        B, L, D = x.shape
        W = self.window_size
        if W <= 0 or L <= W:
            qkv = self.qkv(x).view(B, L, 3, self.nhead, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            attn_mask = None
            if keep_mask is not None:
                safe_k = keep_mask.clone()
                safe_k[:, 0] = safe_k[:, 0] | (~safe_k.any(dim=1))
                attn_mask = safe_k[:, None, None, :]
            if bias is not None:
                bias = bias.to(q.dtype)
                attn_mask = bias if attn_mask is None else bias.masked_fill(~attn_mask, float("-inf"))
            ao = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
            )
            return self.attn_out(ao.transpose(1, 2).contiguous().view(B, L, D))

        # Non-wrapping shifted-window attention (pad left by shift_size, pad right to multiple of W)
        pad_left = self.shift_size if self.shift_size > 0 else 0
        rem = (L + pad_left) % W
        pad_right = (W - rem) % W
        x_pad = F.pad(x, (0, 0, pad_left, pad_right))
        if keep_mask is None and pad_left == 0 and pad_right == 0:
            L_pad = x_pad.size(1)
            n_win = L_pad // W
            xw = x_pad.view(B * n_win, W, D)
            qkv = self.qkv(xw).view(B * n_win, W, 3, self.nhead, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ao = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
            )
            ao = ao.transpose(1, 2).contiguous().view(B, L_pad, D)
            return self.attn_out(ao)

        if keep_mask is None:
            k_pad = torch.ones((B, L), device=x.device, dtype=torch.bool)
        else:
            k_pad = keep_mask
        k_pad = F.pad(k_pad, (pad_left, pad_right), value=False)

        L_pad = x_pad.size(1)
        n_win = L_pad // W
        xw = x_pad.view(B * n_win, W, D)
        kw = k_pad.view(B * n_win, W)

        qkv = self.qkv(xw).view(B * n_win, W, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        safe_kw = kw.clone()
        safe_kw[:, 0] = safe_kw[:, 0] | (~safe_kw.any(dim=1))
        attn_mask = safe_kw[:, None, None, :]

        ao = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        ao = ao.transpose(1, 2).contiguous().view(B * n_win, W, D)
        ao = ao * kw[:, :, None].to(ao.dtype)
        ao = ao.view(B, L_pad, D)[:, pad_left : pad_left + L, :]
        return self.attn_out(ao)

    def forward(self, x: torch.Tensor, keep_mask: torch.Tensor | None, bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ffn1_w2(self.drop(F.silu(self.ffn1_w1(self.ffn1_norm(x)))))
        x = x + 0.5 * self.drop(h)

        ao = self._self_attn(self.attn_norm(x), keep_mask, bias)
        x = x + self.drop(ao)

        c = self.conv_norm(x).transpose(1, 2)
        if keep_mask is not None:
            c = c * keep_mask[:, None, :].to(c.dtype)
        c = F.glu(self.pw1(c), dim=1)
        c = self.dw(c)
        c = F.silu(self.dw_norm(c))
        c = self.pw2(c).transpose(1, 2)
        if keep_mask is not None:
            c = c * keep_mask[:, :, None].to(c.dtype)
        x = x + self.drop(c)

        h2 = self.ffn2_w2(self.drop(F.silu(self.ffn2_w1(self.ffn2_norm(x)))))
        x = x + 0.5 * self.drop(h2)
        out = self.final_norm(x)
        if keep_mask is not None:
            out = out * keep_mask[:, :, None].to(out.dtype)
        return out


class MultiScaleSongEncoder(nn.Module):
    """96 ticks/bar fine localization -> 24 fpb local Conformer -> 4 fpb global Conformer -> FPN fusion."""

    def __init__(self, cfg: SustainPlannerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        d_fine = d // 2  # 192 when d=384

        # 96 fpb fine branch: acoustic(100) + melody_diff(28) + meta(8) + rhythm(8) + avail(1) + hard(1) = 146
        fine_in_dim = cfg.acoustic_dim + MELODY_RAW_DIM + cfg.meta_dim + cfg.rhythm_dim + 2
        self.fine_norm = nn.LayerNorm(fine_in_dim)
        self.fine_in = nn.Linear(fine_in_dim, d_fine)
        self.sub_tick_emb = nn.Embedding(96, d_fine)
        self.const_proj_fine = nn.Sequential(nn.Linear(1, d_fine), nn.SiLU(), nn.Linear(d_fine, d_fine))
        self.fine_blocks = nn.ModuleList(
            [
                _DepthwiseSeparableResBlock(d_fine, kernel_size=5, dilation=1, dropout=cfg.dropout),
                _DepthwiseSeparableResBlock(d_fine, kernel_size=9, dilation=2, dropout=cfg.dropout),
            ]
        )

        # Downsample 96 -> 24 fpb and fuse MERT (48 -> 24 fpb)
        self.down_96_to_24 = nn.Conv1d(d_fine, d, kernel_size=4, stride=4)
        self.mert_norm = nn.LayerNorm(cfg.mert_dim)
        self.mert_proj = nn.Linear(cfg.mert_dim, d)
        self.mert_down = nn.Conv1d(d, d, kernel_size=2, stride=2)
        self.const_proj_24 = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.fuse_24_norm = nn.LayerNorm(d)

        # 24 fpb local bidirectional Conformer (4 layers, alternating 0 / half-window shift)
        w = int(cfg.local_attn_window)
        self.local_blocks = nn.ModuleList(
            [
                ShiftedWindowConformerBlock(
                    d,
                    cfg.nhead,
                    cfg.dim_feedforward,
                    cfg.conv_kernel,
                    cfg.dropout,
                    window_size=w,
                    shift_size=(w // 2 if (w > 0 and i % 2 == 1) else 0),
                )
                for i in range(cfg.local_enc_layers)
            ]
        )

        # Downsample 24 -> 4 fpb (1 frame/beat) for full-song global self-attention (2 layers)
        self.down_24_to_4 = nn.Conv1d(d, d, kernel_size=6, stride=6)
        self.global_norm_in = nn.LayerNorm(d)
        self.global_blocks = nn.ModuleList(
            [
                ShiftedWindowConformerBlock(
                    d,
                    cfg.nhead,
                    cfg.dim_feedforward,
                    max(7, cfg.conv_kernel // 2 | 1),
                    cfg.dropout,
                    window_size=0,  # Full-song global self-attention
                    shift_size=0,
                )
                for _ in range(cfg.global_enc_layers)
            ]
        )

        # Top-down FPN fusion: 4 -> 24 -> 96
        self.up_4_to_24 = nn.Linear(d, d)
        self.norm_24_out = nn.LayerNorm(d)
        self.fine_to_d = nn.Linear(d_fine, d)
        self.up_24_to_96 = nn.Linear(d, d)
        self.norm_96_fuse = nn.LayerNorm(d)
        self.fine_refine = _DepthwiseSeparableResBlock(d, kernel_size=5, dilation=1, dropout=cfg.dropout)
        if cfg.use_ssm:
            self.ssm_scale = nn.Parameter(torch.zeros(cfg.global_enc_layers, cfg.nhead))
            self.macro_summary_proj = nn.Linear(MACRO_SUMMARY_DIM, d, bias=False)
            nn.init.zeros_(self.macro_summary_proj.weight)

    def forward(
        self,
        acoustic: torch.Tensor,       # (B, T, 100)
        mert: torch.Tensor,           # (B, T//2, 768)
        meta: torch.Tensor,           # (B, T, 8)
        rhythm_8ch: torch.Tensor,     # (B, T, 8)
        rhythm_avail: torch.Tensor,   # (B, T) float/bool
        orig_hard: torch.Tensor,      # (B, T) float/bool
        constant: torch.Tensor,       # (B,) float
        tick_keep: torch.Tensor,      # (B, T) bool
        s1_sharp: torch.Tensor | None = None,
        bar_macro: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (enc_96, enc_24, enc_4, keep_24)."""
        B, T, _ = acoustic.shape
        if T % 96 != 0:
            raise ValueError(f"Whole-song tick length must be a multiple of 96, got {T}")

        mel = acoustic[..., MELODY_ACOUSTIC_START:MELODY_ACOUSTIC_END]
        mel_diff = F.pad(mel[:, 1:] - mel[:, :-1], (0, 0, 1, 0))
        x_fine = torch.cat(
            (
                acoustic,
                mel_diff,
                meta,
                rhythm_8ch,
                rhythm_avail.to(acoustic.dtype).unsqueeze(-1),
                orig_hard.to(acoustic.dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        c_norm = ((constant.float() - 9.0) / 3.0).unsqueeze(-1).to(acoustic.dtype)
        pos96 = torch.arange(T, device=acoustic.device) % 96
        all_keep = bool(tick_keep.all())
        tk_eff = None if all_keep else tick_keep
        h96 = self.fine_in(self.fine_norm(x_fine)) + self.sub_tick_emb(pos96)[None, :, :] + self.const_proj_fine(c_norm)[:, None, :]
        if tk_eff is not None:
            h96 = h96 * tk_eff[:, :, None].to(h96.dtype)
        for blk in self.fine_blocks:
            h96 = blk(h96, tk_eff)

        # 96 -> 24 fpb
        keep_24 = tick_keep.view(B, T // 4, 4).any(dim=-1)
        k24_eff = None if all_keep else keep_24
        h24_ac = self.down_96_to_24(h96.transpose(1, 2)).transpose(1, 2)
        hm = self.mert_proj(self.mert_norm(mert))
        hm = self.mert_down(hm.transpose(1, 2)).transpose(1, 2)
        h24 = self.fuse_24_norm(h24_ac + hm + self.const_proj_24(c_norm)[:, None, :])
        if k24_eff is not None:
            h24 = h24 * k24_eff[:, :, None].to(h24.dtype)
        for blk in self.local_blocks:
            h24 = blk(h24, k24_eff)

        # 24 -> 4 fpb (global full-song attention)
        keep_4 = keep_24.view(B, T // 24, 6).any(dim=-1)
        k4_eff = None if all_keep else keep_4
        h4 = self.down_24_to_4(h24.transpose(1, 2)).transpose(1, 2)
        pe4 = _sinusoidal_positions(h4.size(1), h4.size(2), h4.device, h4.dtype)
        h4 = self.global_norm_in(h4 + pe4[None, :, :])
        if k4_eff is not None:
            h4 = h4 * k4_eff[:, :, None].to(h4.dtype)
        if self.cfg.use_ssm:
            if s1_sharp is None or bar_macro is None:
                raise ValueError("SSM encoder requires s1_sharp and bar_macro")
            s4 = s1_sharp.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
        for i, blk in enumerate(self.global_blocks):
            bias = s4[:, None] * self.ssm_scale[i, :, None, None] if self.cfg.use_ssm else None
            h4 = blk(h4, k4_eff, bias)

        # Top-down FPN fusion back to 24 fpb and 96 fpb
        enc_24 = self.norm_24_out(h24 + self.up_4_to_24(h4.repeat_interleave(6, dim=1)))
        if self.cfg.use_ssm:
            enc_24 = enc_24 + self.macro_summary_proj(bar_macro).repeat_interleave(24, dim=1)
        if k24_eff is not None:
            enc_24 = enc_24 * k24_eff[:, :, None].to(enc_24.dtype)

        enc_96 = self.norm_96_fuse(self.fine_to_d(h96) + self.up_24_to_96(enc_24.repeat_interleave(4, dim=1)))
        enc_96 = self.fine_refine(enc_96, tk_eff)
        return enc_96, enc_24, h4, keep_24


class _IntervalDecoderLayer(nn.Module):
    """Pre-LN causal Transformer decoder layer with cross-attention to whole-song encoder memory."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = float(dropout)

        self.sa_norm = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)

        self.ca_norm = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_w1 = nn.Linear(d_model, d_ff)
        self.ffn_w2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def precompute_cross_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = memory.shape
        ckv = self.ca_kv(memory).view(B, M, 2, self.nhead, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        return ck.transpose(1, 2), cv.transpose(1, 2)

    def forward_step(
        self,
        x_cur: torch.Tensor,          # (B, 1, D)
        sa_k_cache: torch.Tensor | None,
        sa_v_cache: torch.Tensor | None,
        ck: torch.Tensor,             # (B, H, M, Dh)
        cv: torch.Tensor,             # (B, H, M, Dh)
        ca_mask: torch.Tensor | None,
        cache_index: torch.Tensor | None = None,
        cache_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, D = x_cur.shape
        qkv = self.sa_qkv(self.sa_norm(x_cur)).view(B, 1, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if sa_k_cache is not None and sa_v_cache is not None:
            if cache_index is None:
                k = torch.cat((sa_k_cache, k), dim=2)
                v = torch.cat((sa_v_cache, v), dim=2)
            else:
                k = sa_k_cache.index_copy_(2, cache_index, k)
                v = sa_v_cache.index_copy_(2, cache_index, v)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=cache_mask, dropout_p=0.0, is_causal=False)
        x_cur = x_cur + self.sa_out(sa.transpose(1, 2).contiguous().view(B, 1, D))

        cq = self.ca_q(self.ca_norm(x_cur)).view(B, 1, self.nhead, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=ca_mask, dropout_p=0.0, is_causal=False)
        x_cur = x_cur + self.ca_out(ca.transpose(1, 2).contiguous().view(B, 1, D))

        h = self.ffn_w2(F.gelu(self.ffn_w1(self.ffn_norm(x_cur))))
        return x_cur + h, k, v

    def forward(
        self,
        x: torch.Tensor,          # (B, S, D)
        memory: torch.Tensor,     # (B, M, D)
        mem_keep: torch.Tensor | None,   # (B, M) bool
        ca_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        M = memory.size(1)

        # Causal self-attention
        qkv = self.sa_qkv(self.sa_norm(x)).view(B, S, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sa = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True
        )
        x = x + self.drop(self.sa_out(sa.transpose(1, 2).contiguous().view(B, S, D)))

        # Cross-attention to encoder memory
        cq = self.ca_q(self.ca_norm(x)).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        ckv = self.ca_kv(memory).view(B, M, 2, self.nhead, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)
        if ca_mask is None and mem_keep is not None:
            safe_m = mem_keep.clone()
            safe_m[:, 0] = safe_m[:, 0] | (~safe_m.any(dim=1))
            ca_mask = safe_m[:, None, None, :]
        ca = F.scaled_dot_product_attention(
            cq, ck, cv, attn_mask=ca_mask, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        x = x + self.drop(self.ca_out(ca.transpose(1, 2).contiguous().view(B, S, D)))

        # SwiGLU/GELU FFN
        h = self.ffn_w2(self.drop(F.gelu(self.ffn_w1(self.ffn_norm(x)))))
        return x + self.drop(h)


def start_dt_buckets(prev_start: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """BOS=0, simultaneous=1, exact ticks through one bar, then beat phase, >=4 bars=122."""
    prev = prev_start.unsqueeze(-1)
    dt = (ticks - prev).clamp_min(0)
    bucket = torch.where(dt <= 96, dt + 1, 98 + dt % 24)
    return torch.where(prev < 0, 0, torch.where(dt >= 384, 122, bucket))


class SustainIntervalDecoder(nn.Module):
    """Sparse autoregressive interval decoder predicting start_tick/STOP -> kind -> end_tick."""

    def __init__(self, cfg: SustainPlannerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.bos_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.kind_emb = nn.Embedding(2, d)
        self.ev_in_proj = nn.Linear(d * 2 + 3, d)
        self.slot_state_proj = nn.Linear(SLOT_STATE_DIM, d)
        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList(
            [
                _IntervalDecoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # Start / STOP pointer head over enc_96
        self.q_start = nn.Linear(d, d)
        self.k_start = nn.Linear(d, d)
        self.stop_key = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Condition on chosen start_tick -> kind head
        self.start_cond_proj = nn.Linear(d, d)
        self.after_start_norm = nn.LayerNorm(d)
        self.kind_head = nn.Linear(d, 2)

        # Condition on chosen kind -> end_tick pointer + relative duration biases + duration bucket head
        self.after_kind_norm = nn.LayerNorm(d)
        self.q_end = nn.Linear(d, d)
        self.k_end = nn.Linear(d, d)
        self.end_mod24_bias = nn.Linear(d, 24)
        self.end_dur_grid_bias = nn.Linear(d, NUM_DUR_GRID_BINS)
        self.duration_head = nn.Linear(d, NUM_DURATION_BUCKETS)
        if cfg.use_dt:
            self.start_dt_bias = nn.Linear(d, 123)
            nn.init.zeros_(self.start_dt_bias.weight)
            nn.init.zeros_(self.start_dt_bias.bias)
        if cfg.use_ssm:
            fdim = int(cfg.echo_feat_dim)
            self.ref_start = nn.Linear(d, fdim, bias=False)
            self.ref_kind = nn.Linear(fdim, 2, bias=False)
            self.ref_end = nn.Linear(d, fdim, bias=False)
            for proj in (self.ref_start, self.ref_kind, self.ref_end):
                nn.init.zeros_(proj.weight)

    def _eval_rows(self, x: torch.Tensor) -> torch.Tensor:
        """Keep V2 eval GEMMs identical for a teacher-forced song and a one-step prefix.

        CUDA BF16 selects different accumulation kernels for GEMV and GEMM, even at
        384 channels. Pad only the short event axis, never the history grid or audio.
        208 covers the normal 200-event decoding budget plus BOS, aligned to 16.
        """
        if self.training or self.cfg.variant == "v1" or x.size(1) >= 208:
            return x
        return F.pad(x, (0, 0, 0, 208 - x.size(1)))

    def _gather_ticks(self, enc_96: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
        """Gather (B, K, D) vectors from enc_96 (B, T, D) at integer tick indices (B, K)."""
        idx = ticks.clamp(0, enc_96.size(1) - 1)
        return enc_96.gather(1, idx.unsqueeze(-1).expand(-1, -1, enc_96.size(-1)))

    def _echo_features(self, echo: torch.Tensor) -> torch.Tensor:
        return expand_echo_features(echo) if int(self.cfg.echo_feat_dim) == ECHO_FEAT_DIM_V2 else echo

    def _echo_bias(self, head: nn.Linear, hidden: torch.Tensor, echo: torch.Tensor) -> torch.Tensor:
        fdim = head.out_features
        if not self.training and hidden.device.type == "cpu":
            # Avoid CPU BLAS tail kernels reducing narrow outputs differently by row.
            pad_out = (16 - (fdim % 16)) % 16
            weight = F.pad(head.weight, (0, 0, 0, pad_out)) if pad_out else head.weight
            projection = F.linear(hidden, weight)[..., :fdim]
        else:
            projection = head(hidden)
        feat = self._echo_features(echo)
        return (projection[:, :feat.size(1)].unsqueeze(2) * feat).sum(dim=-1)

    def build_step_inputs(
        self,
        enc_96: torch.Tensor,         # (B, T, D)
        ev_start: torch.Tensor,       # (B, K) long
        ev_kind: torch.Tensor,        # (B, K) long
        ev_end: torch.Tensor,         # (B, K) long
        ev_slot_state: torch.Tensor,  # (B, K+1, 7) float
    ) -> torch.Tensor:
        """Build decoder step input sequence of shape (B, K+1, D)."""
        B, K = ev_start.shape
        D = enc_96.size(-1)
        bos = self.bos_emb.to(enc_96.dtype).expand(B, 1, D)
        if K == 0:
            x = bos
        else:
            s_vec = self._gather_ticks(enc_96, ev_start)
            e_vec = self._gather_ticks(enc_96, ev_end)
            dur_beats = (ev_end - ev_start).clamp(min=0).float() / 24.0
            same_prev = torch.zeros((B, K), device=enc_96.device, dtype=torch.float32)
            if K > 1:
                same_prev[:, 1:] = (ev_start[:, 1:] == ev_start[:, :-1]).float()
            scalar = torch.stack(
                (torch.log1p(dur_beats), dur_beats / 16.0, same_prev),
                dim=-1,
            ).to(enc_96.dtype)
            ev_input = self._eval_rows(torch.cat((s_vec, e_vec, scalar), dim=-1))
            ev_rep = self.ev_in_proj(ev_input)[:, :K] + self.kind_emb(ev_kind)
            x = torch.cat((bos, ev_rep), dim=1)

        pe = _sinusoidal_positions(K + 1, D, x.device, x.dtype)
        slots = self.slot_state_proj(self._eval_rows(ev_slot_state.to(x.dtype)))[:, :K + 1]
        x = x + slots + pe[None, :, :]
        return self.in_drop(self.in_norm(x))

    def decode_hidden(
        self,
        step_inputs: torch.Tensor,  # (B, S, D)
        enc_24: torch.Tensor,       # (B, M, D)
        keep_24: torch.Tensor,      # (B, M) bool
    ) -> torch.Tensor:
        h = self._eval_rows(step_inputs)
        ca_mask = None
        if not bool(keep_24.all()):
            safe_m = keep_24.clone()
            safe_m[:, 0] = safe_m[:, 0] | (~safe_m.any(dim=1))
            ca_mask = safe_m[:, None, None, :]
        for layer in self.layers:
            h = layer(h, enc_24, None, ca_mask=ca_mask)
        return self.out_norm(h)[:, :step_inputs.size(1)]

    def precompute_cross_kv(
        self, enc_24: torch.Tensor, keep_24: torch.Tensor | None = None
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor | None]:
        ca_mask = None
        if keep_24 is not None and not bool(keep_24.all()):
            safe_m = keep_24.clone()
            safe_m[:, 0] = safe_m[:, 0] | (~safe_m.any(dim=1))
            ca_mask = safe_m[:, None, None, :]
        kvs = [layer.precompute_cross_kv(enc_24) for layer in self.layers]
        return kvs, ca_mask

    def build_single_step_input(
        self,
        enc_96: torch.Tensor,        # (1, T, D)
        slot_state: torch.Tensor,    # (1, 1, 7)
        pe_row: torch.Tensor,        # (1, 1, D)
        prev_event: tuple[int, int, int, float] | None = None,
    ) -> torch.Tensor:
        """Build the next KV-cache input using the preselected position embedding."""
        if prev_event is None:
            x = self.bos_emb.to(enc_96.dtype)
        else:
            ps, pk, pe, same_prev = prev_event
            s_vec = enc_96[:, ps : ps + 1, :]
            e_vec = enc_96[:, pe : pe + 1, :]
            dur_beats = max(0, pe - ps) / 24.0
            scalar = torch.tensor(
                [[[math.log1p(dur_beats), dur_beats / 16.0, same_prev]]],
                device=enc_96.device,
                dtype=enc_96.dtype,
            )
            ev_input = torch.cat((s_vec, e_vec, scalar), dim=-1)
            x = self.ev_in_proj(ev_input) + self.kind_emb.weight[pk]
        slots = self.slot_state_proj(slot_state.to(x.dtype))
        return self.in_norm(x + slots + pe_row.to(x.dtype))

    def decode_step_cached(
        self,
        step_in_cur: torch.Tensor,  # (B, 1, D)
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        ca_mask: torch.Tensor | None,
        sa_caches: list[tuple[torch.Tensor | None, torch.Tensor | None]],
        cache_index: torch.Tensor | None = None,
        cache_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        h = step_in_cur
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer, (ck, cv), (sk, sv) in zip(self.layers, cross_kvs, sa_caches):
            h, nk, nv = layer.forward_step(h, sk, sv, ck, cv, ca_mask, cache_index, cache_mask)
            new_caches.append((nk, nv))
        return self.out_norm(h), new_caches

    def start_logits_step(
        self,
        h_cur: torch.Tensor,      # (1, 1, D)
        k_start: torch.Tensor,    # (1, T+1, D)
        prev_start_int: int | torch.Tensor,
        history: PlannerHistory | None = None,
        tick_offset: int = 0,
        ticks_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast single-step start logits without 208-row eval padding."""
        q = self.q_start(h_cur).float()
        # CUDA autocast already uses the projected key dtype. Avoid expanding
        # the full song to fp32 and immediately casting it back on every event.
        k = k_start if torch.is_autocast_enabled(k_start.device.type) else k_start.float()
        base = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        if not (self.cfg.use_dt or self.cfg.use_ssm):
            return base
        logits = base[..., :-1]
        if self.cfg.use_dt:
            ticks = ticks_buf if ticks_buf is not None else (
                torch.arange(logits.size(-1), device=logits.device) + tick_offset
            )
            prev_t = (prev_start_int.reshape(1, 1) if isinstance(prev_start_int, torch.Tensor)
                      else torch.full((1, 1), prev_start_int, dtype=torch.long, device=logits.device))
            idx = start_dt_buckets(prev_t, ticks)
            dt_logits = self.start_dt_bias(h_cur).float()
            logits = logits + dt_logits.gather(2, idx)
        if self.cfg.use_ssm:
            if history is None:
                raise ValueError("SSM start pointer requires plan history")
            prev = prev_start_int.clamp_min(0) if isinstance(prev_start_int, torch.Tensor) else max(0, prev_start_int)
            echo = history.project_step(prev // 96, self.cfg.ref_tau)
            if self.cfg.subtract_committed_echo:
                echo = echo.clone()
                cur = history.plan[:, tick_offset : tick_offset + echo.size(2), :]
                echo[..., 0] = (echo[..., 0] - cur[:, None, :, 0]).clamp_min(0.0)
                echo[..., 3] = (echo[..., 3] - cur[:, None, :, 3]).clamp_min(0.0)
            feat = self._echo_features(echo)
            proj = self.ref_start(h_cur).float()
            logits = logits + (proj.unsqueeze(2) * feat).sum(dim=-1)
        return torch.cat((logits, base[..., -1:]), dim=-1)

    def predict_kind_step(
        self,
        h_cur: torch.Tensor,      # (1, 1, D)
        enc_96: torch.Tensor,     # (1, T, D)
        pick_s: int | torch.Tensor,
        history: PlannerHistory | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        s_vec = (enc_96.index_select(1, pick_s) if isinstance(pick_s, torch.Tensor)
                 else enc_96[:, pick_s : pick_s + 1, :])
        h_s = self.after_start_norm(h_cur + self.start_cond_proj(s_vec))
        kind_logits = self.kind_head(h_s).float()
        echo = None
        if self.cfg.use_ssm:
            if history is None:
                raise ValueError("SSM kind/end pointers require plan history")
            echo = history.project_step(pick_s // 96 + history.first_bar, self.cfg.ref_tau)
            # E_hold depends on the previous tick as well as the selected tick.
            if isinstance(pick_s, torch.Tensor):
                pair = torch.cat(((pick_s - 1).clamp_min(0), pick_s))
                selected = self._echo_features(echo.index_select(2, pair))[:, :, -1, :]
            else:
                selected = self._echo_features(echo[:, :, max(0, pick_s - 1) : pick_s + 1, :])[:, :, -1, :]
            kind_logits = kind_logits + self.ref_kind(selected).float()
        return kind_logits, h_s, echo

    def predict_end_step(
        self,
        h_s: torch.Tensor,        # (1, 1, D)
        k_end: torch.Tensor,      # (1, T, D)
        pick_s: int | torch.Tensor,
        pick_k: int | torch.Tensor,
        echo: torch.Tensor | None,
        t_grid_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kind = self.kind_emb(pick_k) if isinstance(pick_k, torch.Tensor) else self.kind_emb.weight[pick_k]
        h_k = self.after_kind_norm(h_s + kind)
        q_e = self.q_end(h_k).float()
        k = k_end if torch.is_autocast_enabled(k_end.device.type) else k_end.float()
        base_end = torch.bmm(q_e, k.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        t_grid = t_grid_buf if t_grid_buf is not None else torch.arange(k_end.size(1), device=k_end.device)[None, None, :]
        dt = (t_grid - pick_s).clamp(min=0)
        mod_idx = dt % 24
        grid_idx = (dt // DUR_GRID_STEP_TICKS).clamp(max=NUM_DUR_GRID_BINS - 1)
        b_mod = self.end_mod24_bias(h_k).float().gather(2, mod_idx)
        b_grid = self.end_dur_grid_bias(h_k).float().gather(2, grid_idx)
        end_logits = base_end + b_mod + b_grid
        if self.cfg.use_ssm:
            if echo is None:
                raise ValueError("SSM end pointer requires the chosen start's echo")
            feat = self._echo_features(echo)
            proj = self.ref_end(h_k).float()
            end_logits = end_logits + (proj.unsqueeze(2) * feat).sum(dim=-1)
        return end_logits

    def start_logits(
        self,
        h_dec: torch.Tensor,     # (B, S, D)
        k_start: torch.Tensor,   # (B, T+1, D) precomputed pointer keys + stop key
        prev_start: torch.Tensor | None = None,  # absolute, -1 for BOS
        history: PlannerHistory | None = None,
        tick_offset: int = 0,
        prev_kind: torch.Tensor | None = None,
    ) -> torch.Tensor:
        steps = h_dec.size(1)
        h_dec = self._eval_rows(h_dec)
        q = self.q_start(h_dec).float()
        k = k_start.float()
        base = torch.bmm(q, k.transpose(1, 2))[:, :steps] / math.sqrt(self.cfg.d_model)
        if not (self.cfg.use_dt or self.cfg.use_ssm):
            return base
        if prev_start is None:
            raise ValueError("V2 start pointer requires prev_start")
        logits = base[..., :-1].float()
        if self.cfg.use_dt:
            ticks = torch.arange(logits.size(-1), device=logits.device) + tick_offset
            idx = start_dt_buckets(prev_start, ticks)
            dt_logits = self.start_dt_bias(h_dec)[:, :steps].float()
            logits = logits + dt_logits.gather(2, idx)
        if self.cfg.use_ssm:
            if history is None:
                raise ValueError("SSM start pointer requires plan history")
            cursor = prev_start.clamp_min(0) // 96
            sub = self.cfg.subtract_committed_echo and prev_kind is not None
            if self.training:
                logits = logits + history.project_dot(
                    cursor,
                    self.cfg.ref_tau,
                    self.ref_start(h_dec),
                    prev_start=prev_start if sub else None,
                    prev_kind=prev_kind if sub else None,
                    tick_offset=tick_offset,
                )
            else:
                echo = history.project(cursor, self.cfg.ref_tau)
                if sub:
                    t_loc = prev_start[:, :steps] - tick_offset
                    valid = (prev_start[:, :steps] >= tick_offset) & (t_loc < echo.size(2)) & (prev_kind[:, :steps] >= 0)
                    if valid.any():
                        echo = echo.clone()
                        vb, vk = valid.nonzero(as_tuple=True)
                        vt = t_loc[vb, vk]
                        vc = torch.where(prev_kind[vb, vk] == KIND_HOLD, 3, 0)
                        echo[vb, vk, vt, vc] = (echo[vb, vk, vt, vc] - 1.0).clamp_min(0.0)
                logits = logits + self._echo_bias(self.ref_start, h_dec, echo)
        # STOP has no tick, no dt bucket and no reference.
        return torch.cat((logits, base[..., -1:]), dim=-1)

    def precompute_keys(self, enc_96: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = enc_96.size(0)
        k_s = self.k_start(enc_96)
        stop_k = self.stop_key.to(k_s.dtype).expand(B, 1, -1)
        k_start_all = torch.cat((k_s, stop_k), dim=1)  # (B, T+1, D)
        k_end = self.k_end(enc_96)                     # (B, T, D)
        return k_start_all, k_end

    def predict_kind(
        self, h_steps: torch.Tensor, enc_96: torch.Tensor, ev_start: torch.Tensor,
        history: PlannerHistory | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        s_vec = self._gather_ticks(enc_96, ev_start)
        steps = h_steps.size(1)
        h_s = self.after_start_norm(h_steps + self.start_cond_proj(self._eval_rows(s_vec))[:, :steps])
        kind_logits = self.kind_head(self._eval_rows(h_s))[:, :steps].float()
        echo = None
        if self.cfg.use_ssm:
            if history is None:
                raise ValueError("SSM kind/end pointers require plan history")
            # Freeze the source horizon at the selected START even for much later candidate ends.
            echo = history.project(ev_start // 96 + history.first_bar, self.cfg.ref_tau)
            feat = self._echo_features(echo)
            fdim = feat.size(-1)
            selected = feat.gather(2, ev_start[:, :, None, None].expand(-1, -1, 1, fdim)).squeeze(2)
            kind_logits = kind_logits + self.ref_kind(self._eval_rows(selected))[:, :steps]
        return kind_logits, h_s, echo

    def predict_end(
        self, h_s: torch.Tensor, k_end: torch.Tensor, ev_start: torch.Tensor, ev_kind: torch.Tensor,
        echo: torch.Tensor | None, history: PlannerHistory | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        steps = h_s.size(1)
        h_k = self._eval_rows(self.after_kind_norm(h_s + self.kind_emb(ev_kind)))
        dur_logits = self.duration_head(h_k)[:, :steps].float()
        q_e = self.q_end(h_k).float()
        base_end = torch.bmm(q_e, k_end.float().transpose(1, 2))[:, :steps] / math.sqrt(self.cfg.d_model)

        t_grid = torch.arange(k_end.size(1), device=k_end.device)[None, None, :]
        dt = (t_grid - ev_start.unsqueeze(-1)).clamp(min=0)
        mod_idx = dt % 24
        grid_idx = (dt // DUR_GRID_STEP_TICKS).clamp(max=NUM_DUR_GRID_BINS - 1)
        b_mod = self.end_mod24_bias(h_k)[:, :steps].float().gather(2, mod_idx)
        b_grid = self.end_dur_grid_bias(h_k)[:, :steps].float().gather(2, grid_idx)
        end_logits = base_end + b_mod + b_grid
        if self.cfg.use_ssm:
            if echo is None:
                raise ValueError("SSM end pointer requires the chosen start's echo")
            if self.training and history is not None:
                end_logits = end_logits + history.project_dot(
                    ev_start // 96 + history.first_bar, self.cfg.ref_tau, self.ref_end(h_k)
                )
            else:
                end_logits = end_logits + self._echo_bias(self.ref_end, h_k, echo)
        return end_logits, dur_logits

    def predict_kind_and_end(
        self,
        h_steps: torch.Tensor,   # (B, K, D) decoder hidden states for steps 0..K-1
        enc_96: torch.Tensor,    # (B, T, D)
        k_end: torch.Tensor,     # (B, T, D)
        ev_start: torch.Tensor,  # (B, K) long
        ev_kind: torch.Tensor,   # (B, K) long
        history: PlannerHistory | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (kind_logits (B,K,2), end_logits (B,K,T), dur_logits (B,K,9))."""
        B, K = ev_start.shape
        T = enc_96.size(1)
        if K == 0:
            empty_k = h_steps.new_zeros((B, 0, 2), dtype=torch.float32)
            empty_e = h_steps.new_zeros((B, 0, T), dtype=torch.float32)
            empty_d = h_steps.new_zeros((B, 0, NUM_DURATION_BUCKETS), dtype=torch.float32)
            return empty_k, empty_e, empty_d

        kind_logits, h_s, echo = self.predict_kind(h_steps, enc_96, ev_start, history)
        end_logits, dur_logits = self.predict_end(h_s, k_end, ev_start, ev_kind, echo, history=history)
        return kind_logits, end_logits, dur_logits


class OnsetRefinementModule(nn.Module):
    """Shared-encoder lightweight bidirectional network refining other_onset inside plan spans."""

    def __init__(self, cfg: SustainPlannerConfig):
        super().__init__()
        d_ref = cfg.d_model // 2  # 192
        self.enc_proj = nn.Linear(cfg.d_model, d_ref)
        self.plan_proj = nn.Linear(PLAN_REFINE_INPUT_DIM, d_ref)
        self.in_norm = nn.LayerNorm(d_ref)
        self.blocks = nn.ModuleList(
            [
                _DepthwiseSeparableResBlock(d_ref, kernel_size=7, dilation=2**i, dropout=cfg.dropout)
                for i in range(cfg.refine_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_ref)
        self.onset_head = nn.Linear(d_ref, 1)
        self.chord_head = nn.Linear(d_ref, 1)

    def forward(
        self,
        enc_96: torch.Tensor,           # (B, T, D)
        plan_refine_core: torch.Tensor, # (B, T, 10)
        orig_hard: torch.Tensor,        # (B, T) float/bool
        rhythm_8ch: torch.Tensor,       # (B, T, 8)
        tick_keep: torch.Tensor,        # (B, T) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (other_onset_logit (B, T), other_chord_logit (B, T)) in float32."""
        plan_in = torch.cat(
            (
                plan_refine_core.to(enc_96.dtype),
                orig_hard.to(enc_96.dtype).unsqueeze(-1),
                rhythm_8ch[..., 0:1].to(enc_96.dtype),
                rhythm_8ch[..., 5:6].to(enc_96.dtype),
            ),
            dim=-1,
        )
        h = self.in_norm(self.enc_proj(enc_96) + self.plan_proj(plan_in))
        h = h * tick_keep[:, :, None].to(h.dtype)
        for blk in self.blocks:
            h = blk(h, tick_keep)
        h = self.out_norm(h)
        onset_logit = self.onset_head(h).squeeze(-1).float()
        chord_logit = self.chord_head(h).squeeze(-1).float()
        return onset_logit, chord_logit


class SustainPlannerModel(nn.Module):
    """Whole-song Sustain Planner V1/V2."""

    def __init__(self, cfg: SustainPlannerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.encoder = MultiScaleSongEncoder(cfg)

        # Auxiliary per-tick occupancy (0/1/2) & boundary (0/1/2) heads
        self.aux_norm = nn.LayerNorm(d)
        self.occ_arc_head = nn.Linear(d, 3)
        self.occ_hold_head = nn.Linear(d, 3)
        self.occ_total_head = nn.Linear(d, 3)
        self.bdy_s_arc_head = nn.Linear(d, 3)
        self.bdy_e_arc_head = nn.Linear(d, 3)
        self.bdy_s_hold_head = nn.Linear(d, 3)
        self.bdy_e_hold_head = nn.Linear(d, 3)

        self.decoder = SustainIntervalDecoder(cfg) if cfg.enable_decoder else None
        self.refiner = OnsetRefinementModule(cfg)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(
        self,
        acoustic: torch.Tensor,
        mert: torch.Tensor,
        meta: torch.Tensor,
        rhythm_8ch: torch.Tensor,
        rhythm_avail: torch.Tensor,
        orig_hard: torch.Tensor,
        constant: torch.Tensor,
        tick_keep: torch.Tensor,
        s1_sharp: torch.Tensor | None = None,
        bar_macro: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(acoustic, mert, meta, rhythm_8ch, rhythm_avail, orig_hard, constant, tick_keep,
                            s1_sharp, bar_macro)

    def forward_auxiliary(self, enc_96: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.aux_norm(enc_96)
        return {
            "occ_arc": self.occ_arc_head(h).float(),
            "occ_hold": self.occ_hold_head(h).float(),
            "occ_total": self.occ_total_head(h).float(),
            "bdy_s_arc": self.bdy_s_arc_head(h).float(),
            "bdy_e_arc": self.bdy_e_arc_head(h).float(),
            "bdy_s_hold": self.bdy_s_hold_head(h).float(),
            "bdy_e_hold": self.bdy_e_hold_head(h).float(),
        }

    def forward_decoder(
        self,
        enc_96: torch.Tensor,
        enc_24: torch.Tensor,
        keep_24: torch.Tensor,
        ev_start: torch.Tensor,
        ev_kind: torch.Tensor,
        ev_end: torch.Tensor,
        ev_slot_state: torch.Tensor,
        history: PlannerHistory | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.decoder is None:
            raise RuntimeError("Interval decoder is disabled on this model (M2 stage)")
        step_in = self.decoder.build_step_inputs(enc_96, ev_start, ev_kind, ev_end, ev_slot_state)
        h_dec = self.decoder.decode_hidden(step_in, enc_24, keep_24)
        k_start, k_end = self.decoder.precompute_keys(enc_96)
        prev_start = F.pad(ev_start, (1, 0), value=-1)
        prev_kind = F.pad(ev_kind, (1, 0), value=-1)
        s_logits = self.decoder.start_logits(h_dec, k_start, prev_start, history, prev_kind=prev_kind)
        k_logits, e_logits, d_logits = self.decoder.predict_kind_and_end(
            h_dec[:, :-1, :], enc_96, k_end, ev_start, ev_kind, history
        )
        return {
            "start_logits": s_logits,
            "kind_logits": k_logits,
            "end_logits": e_logits,
            "dur_logits": d_logits,
        }

    def forward_refine(
        self,
        enc_96: torch.Tensor,
        plan_refine_core: torch.Tensor,
        orig_hard: torch.Tensor,
        rhythm_8ch: torch.Tensor,
        tick_keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.refiner(enc_96, plan_refine_core, orig_hard, rhythm_8ch, tick_keep)

    @staticmethod
    def is_v2_parameter(name: str) -> bool:
        return name.startswith(("encoder.ssm_scale", "encoder.macro_summary_proj.", "decoder.start_dt_bias.",
                                "decoder.ref_start.", "decoder.ref_kind.", "decoder.ref_end."))

    def load_weights_from_checkpoint(self, ckpt: dict[str, Any], *, allow_missing_decoder: bool = False,
                                     warm_start_v2: bool = False) -> dict[str, Any]:
        """Load weights strictly from an M2 or M3 checkpoint, failing loudly on architecture mismatch."""
        src_cfg = SustainPlannerConfig.from_dict(ckpt["model_config"])
        for field in (
            "d_model",
            "nhead",
            "dim_feedforward",
            "local_enc_layers",
            "global_enc_layers",
            "refine_layers",
            "conv_kernel",
            "local_attn_window",
        ):
            if getattr(src_cfg, field) != getattr(self.cfg, field):
                raise ValueError(
                    f"Checkpoint encoder/refiner mismatch on {field}: "
                    f"ckpt={getattr(src_cfg, field)} vs target={getattr(self.cfg, field)}"
                )
        if src_cfg.arc_only != self.cfg.arc_only:
            raise ValueError(
                f"Checkpoint arc_only ({src_cfg.arc_only}) != target arc_only ({self.cfg.arc_only})"
            )

        upgrading = warm_start_v2 and src_cfg.variant == "v1" and self.cfg.variant != "v1"
        if upgrading and not src_cfg.enable_decoder:
            raise ValueError("V2 must warm-start from M3, not M2")
        if not upgrading and src_cfg.variant != self.cfg.variant:
            raise ValueError(f"Planner variant mismatch: {src_cfg.variant} -> {self.cfg.variant}")
        state = ckpt["model"]
        expected_missing = set()
        if upgrading:
            expected_missing = {k for k in self.state_dict() if self.is_v2_parameter(k)}
        elif allow_missing_decoder and self.cfg.enable_decoder and not src_cfg.enable_decoder:
            expected_missing = {k for k in self.state_dict() if k.startswith("decoder.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading planner checkpoint: {unexpected[:10]}")
        if set(missing) != expected_missing:
            raise ValueError(f"Planner checkpoint key mismatch: missing={missing}, allowed={sorted(expected_missing)}")
        return {
            "loaded_from_enable_decoder": src_cfg.enable_decoder,
            "missing_decoder_keys": sum(k.startswith("decoder.") for k in missing),
            "new_v2_keys": sorted(expected_missing) if upgrading else [],
        }


@dataclass(frozen=True)
class PlannerLossConfig:
    start_weight: float = 1.0
    kind_weight: float = 1.0
    end_weight: float = 1.0
    duration_weight: float = 0.3
    occupancy_weight: float = 0.3
    boundary_weight: float = 0.2
    refine_weight: float = 0.5
    other_chord_weight: float = 0.1
    refine_pos_weight: float = 1.0
    boundary_pos_weight: float = 1.0
    block_excess: float = 0.
    hold_balance: float = 0.
    echo_bonus: float = 0.
    early_start_weight: float = 0.
    echo_skip_weight: float = 0.


def _masked_ce_scalar(
    logits: torch.Tensor,      # (..., C)
    targets: torch.Tensor,     # (...)
    valid: torch.Tensor,       # (...) bool
    *,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted mean over valid positions, with no dynamically shaped CUDA gathers."""
    targets = targets.masked_fill(~valid, -100)
    loss = F.cross_entropy(logits.flatten(0, -2), targets.flatten(), weight=class_weight,
                           ignore_index=-100, reduction="sum")
    denom = valid.sum() if class_weight is None else (class_weight[targets.clamp_min(0)] * valid).sum()
    return loss / torch.where(denom > 0, denom, 1)


def block_excess_loss(logits, target, valid, constant):
    """Penalize excess expected occupied hands in valid 16-bar blocks."""
    probs = logits.float().softmax(-1)
    expected = (probs * torch.arange(probs.size(-1), device=logits.device)).sum(-1)
    width = 16 * 96
    def blocks(x):
        return F.pad(x, (0, -x.size(1) % width)).reshape(len(x), -1, width).sum(-1)
    n = blocks(valid.float())
    excess = blocks((expected - target.float()) * valid) / n.clamp_min(1)
    weights = torch.where(constant[:, None] >= 10, 2., 1.)
    return (excess.relu().square() * weights * n).sum() / n.sum().clamp_min(1)


def _causal_echo_hit(batch, rows, ticks, history, channel):
    sim = batch["s_p4"].float()
    bars = torch.arange(sim.size(1), device=sim.device)
    legal = (sim >= .45) & ((bars[:, None] - bars) >= 16)
    if history is not None and channel in ("start", "end"):
        b, q, s = sim.shape
        scores = sim.masked_fill(~legal, 0.0)
        peak = scores.amax(dim=-1, keepdim=True)
        w = ((scores - peak) * 10.0).exp() * legal
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        plan_bars = history.plan.float().reshape(b, s, 96, 5)
        if channel == "start":
            sig = plan_bars[..., 0] + plan_bars[..., 3]
        else:
            a_h = history.plan.float()[..., 4]
            e_h = (F.pad(a_h[..., :-1], (1, 0)) - a_h).relu().reshape(b, s, 96)
            sig = plan_bars[..., 1] + e_h
        pooled = torch.bmm(w, sig).reshape(b, q * 96)
        n_ticks = pooled.size(1)
        return (ticks < n_ticks) & (pooled[rows[0], ticks.clamp_max(n_ticks - 1)] > 0.05)
    strong = legal.any(-1)
    bar = ticks // 96
    return (bar < len(bars)) & strong[rows[0], bar.clamp_max(len(bars) - 1)]


def echo_ce(loss, batch, rows, ticks, bonus, *, history=None, channel=None):
    hit = _causal_echo_hit(batch, rows, ticks, history, channel)
    weights = 1 + bonus * hit.float()
    return (loss * weights).sum() / weights.sum()


def echo_skip_loss(logits, target, rows, batch, history):
    """Penalize probability mass placed strictly AFTER an echo-matched GT start tick (including STOP)."""
    hit = _causal_echo_hit(batch, rows, target, history, "start")
    if not hit.any():
        return logits.new_zeros((), dtype=torch.float32)
    probs = logits[hit].float().softmax(-1)
    cols = torch.arange(logits.size(-1), device=logits.device)
    skip = (probs * (cols > target[hit, None])).sum(-1)
    return skip.square().mean()


def early_start_loss(logits, target, rows, constant, stop_index=None):
    """Penalize probability mass placed strictly before the GT next start tick (excluding STOP)."""
    probs = logits.float().softmax(-1)
    cols = torch.arange(logits.size(-1), device=logits.device)
    early = (probs * (cols < target[:, None])).sum(-1)
    weights = torch.where(constant[rows[0]] >= 10, 2.0, 1.0)
    if stop_index is not None:
        weights = weights * (target < stop_index).float()
    return (early.square() * weights).sum() / weights.sum().clamp_min(1.0)


def compute_planner_loss(
    model: SustainPlannerModel,
    batch: dict[str, Any],
    loss_cfg: PlannerLossConfig,
    *,
    train_decoder: bool = True,
    skip_unused_aux: bool = False,
    compute_metrics: bool = True,
    cached_enc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-task Sustain Planner loss and disaggregated Arc/Hold diagnostics."""
    arc_only = bool(model.cfg.arc_only)
    if cached_enc is not None:
        enc_96, enc_24, keep_24 = cached_enc
    else:
        enc_frozen = not any(p.requires_grad for p in model.encoder.parameters())
        if enc_frozen:
            with torch.no_grad():
                enc_96, enc_24, _, keep_24 = model.encode(
                    batch["acoustic"],
                    batch["mert"],
                    batch["meta"],
                    batch["rhythm_8ch"],
                    batch["rhythm_avail"],
                    batch["orig_hard"],
                    batch["constant"],
                    batch["tick_keep"],
                    batch.get("s1_sharp"),
                    batch.get("bar_macro"),
                )
        else:
            enc_96, enc_24, _, keep_24 = model.encode(
                batch["acoustic"],
                batch["mert"],
                batch["meta"],
                batch["rhythm_8ch"],
                batch["rhythm_avail"],
                batch["orig_hard"],
                batch["constant"],
                batch["tick_keep"],
                batch.get("s1_sharp"),
                batch.get("bar_macro"),
            )

    tick_valid = batch["tick_keep"] & batch["valid_mask"]
    zero = enc_96.new_zeros((), dtype=torch.float32)

    need_aux = (not skip_unused_aux) or (loss_cfg.occupancy_weight > 0.0) or (loss_cfg.boundary_weight > 0.0)
    need_ref = (not skip_unused_aux) or (loss_cfg.refine_weight > 0.0) or (loss_cfg.other_chord_weight > 0.0)

    if need_aux:
        aux_out = model.forward_auxiliary(enc_96)
        bdy_weight = None
        if loss_cfg.boundary_pos_weight != 1.0:
            bdy_weight = torch.tensor(
                [1.0, loss_cfg.boundary_pos_weight, loss_cfg.boundary_pos_weight],
                device=enc_96.device,
                dtype=torch.float32,
            )
        l_occ_arc = _masked_ce_scalar(aux_out["occ_arc"], batch["occ_arc"], tick_valid)
        l_bdy_sa = _masked_ce_scalar(aux_out["bdy_s_arc"], batch["bdy_s_arc"], tick_valid, class_weight=bdy_weight)
        l_bdy_ea = _masked_ce_scalar(aux_out["bdy_e_arc"], batch["bdy_e_arc"], tick_valid, class_weight=bdy_weight)

        if arc_only:
            l_occ_hold = zero
            l_occ = l_occ_arc
            l_bdy_sh = zero
            l_bdy_eh = zero
            l_bdy = 0.5 * (l_bdy_sa + l_bdy_ea)
        else:
            l_occ_hold = _masked_ce_scalar(aux_out["occ_hold"], batch["occ_hold"], tick_valid)
            l_occ_tot = _masked_ce_scalar(aux_out["occ_total"], batch["occ_total"], tick_valid)
            l_occ = (l_occ_arc + l_occ_hold + l_occ_tot) / 3.0
            if loss_cfg.block_excess:
                l_occ = l_occ + loss_cfg.block_excess * block_excess_loss(
                    aux_out["occ_total"], batch["occ_total"], tick_valid, batch["constant"])
            l_bdy_sh = _masked_ce_scalar(aux_out["bdy_s_hold"], batch["bdy_s_hold"], tick_valid, class_weight=bdy_weight)
            l_bdy_eh = _masked_ce_scalar(aux_out["bdy_e_hold"], batch["bdy_e_hold"], tick_valid, class_weight=bdy_weight)
            l_bdy = 0.25 * (l_bdy_sa + l_bdy_ea + l_bdy_sh + l_bdy_eh)
    else:
        l_occ = l_occ_arc = l_occ_hold = l_bdy = l_bdy_sa = l_bdy_ea = l_bdy_sh = l_bdy_eh = zero

    ref_stat_tensors: dict[str, torch.Tensor] = {}
    if need_ref:
        ref_logit, chord_logit = model.forward_refine(
            enc_96,
            batch["plan_refine_core"],
            batch["orig_hard"],
            batch["rhythm_8ch"],
            batch["tick_keep"],
        )
        ref_mask = batch["refine_mask"] & tick_valid
        pw = ref_logit.new_full((), loss_cfg.refine_pos_weight, dtype=torch.float32)
        l_ref = F.binary_cross_entropy_with_logits(
            ref_logit, batch["refine_target"], weight=ref_mask, pos_weight=pw, reduction="sum"
        ) / ref_mask.sum().clamp_min(1)
        chord_mask = batch["chord_mask"] & tick_valid
        if loss_cfg.other_chord_weight > 0.0:
            l_chord = F.binary_cross_entropy_with_logits(
                chord_logit, batch["chord_target"], weight=chord_mask, reduction="sum"
            ) / chord_mask.sum().clamp_min(1)
        else:
            l_chord = chord_logit.sum() * 0.0

        if compute_metrics:
            ref_pred = ref_logit >= 0.0
            ref_tgt = batch["refine_target"] >= 0.5
            reg = batch["refine_region"]
            for name, rid in (
                ("solo_arc", REGION_SOLO_ARC),
                ("solo_hold", REGION_SOLO_HOLD),
                ("bdy_free", REGION_BOUNDARY_FREE),
            ):
                rm = ref_mask & (reg == rid)
                ref_stat_tensors[f"ref_{name}_tp"] = (rm & ref_pred & ref_tgt).sum()
                ref_stat_tensors[f"ref_{name}_fp"] = (rm & ref_pred & ~ref_tgt).sum()
                ref_stat_tensors[f"ref_{name}_fn"] = (rm & ~ref_pred & ref_tgt).sum()
    else:
        l_ref = l_chord = zero

    # 3. Autoregressive interval decoder losses (M3 stage)
    l_start = zero
    l_kind = zero
    l_end = zero
    l_dur = zero
    stat_tensors: dict[str, torch.Tensor] = {
        "occ_loss": l_occ.detach(),
        "occ_arc_loss": l_occ_arc.detach(),
        "occ_hold_loss": l_occ_hold.detach(),
        "bdy_loss": l_bdy.detach(),
        "bdy_arc_loss": (0.5 * (l_bdy_sa + l_bdy_ea)).detach(),
        "bdy_hold_loss": (0.5 * (l_bdy_sh + l_bdy_eh)).detach(),
        "refine_loss": l_ref.detach(),
        "chord_loss": l_chord.detach(),
        **ref_stat_tensors,
    }
    dec_stat_tensors: dict[str, torch.Tensor] = {}

    if train_decoder and model.decoder is not None:
        history = None
        if model.cfg.use_ssm:
            history = PlannerHistory(batch["s_p4"], batch["plan_refine_core"][..., [0, 1, 2, 3, 5]])
        dec_out = model.forward_decoder(
            enc_96,
            enc_24,
            keep_24,
            batch["ev_start"],
            batch["ev_kind"],
            batch["ev_end"],
            batch["ev_slot_state"],
            history,
        )
        # Index valid steps BEFORE masked_fill to avoid allocating full padded (B, K, T) float32 buffers
        s_valid = batch["start_loss_valid"]  # (B, K+1)
        start_rows = s_valid.nonzero(as_tuple=True)
        if start_rows[0].numel():
            s_logits_v = dec_out["start_logits"][start_rows].masked_fill(~batch["start_legal_mask"][start_rows], -1e9)
            s_gt = batch["start_target"][start_rows]
            l_start = F.cross_entropy(s_logits_v, s_gt, reduction="mean")
            if loss_cfg.echo_bonus:
                l_start = echo_ce(F.cross_entropy(s_logits_v, s_gt, reduction="none"), batch,
                                  start_rows, s_gt, loss_cfg.echo_bonus, history=history, channel="start")
            if loss_cfg.early_start_weight:
                l_start = l_start + loss_cfg.early_start_weight * early_start_loss(
                    s_logits_v, s_gt, start_rows, batch["constant"], stop_index=batch["stop_token_index"]
                )
            if loss_cfg.echo_skip_weight and history is not None:
                l_start = l_start + loss_cfg.echo_skip_weight * echo_skip_loss(
                    s_logits_v, s_gt, start_rows, batch, history
                )
            if compute_metrics:
                with torch.no_grad():
                    s_pred = s_logits_v.argmax(dim=-1)
                    is_stop = s_gt == batch["stop_token_index"]
                    is_ev = ~is_stop
                    ev_cnt = is_ev.sum()
                    stop_cnt = is_stop.sum()
                    dec_stat_tensors["start_count"] = ev_cnt.float()
                    dec_stat_tensors["stop_count"] = stop_cnt.float()
                    dec_stat_tensors["start_hits"] = ((s_pred == s_gt) & is_ev).sum().float()
                    dec_stat_tensors["start_tol2_hits"] = (((s_pred - s_gt).abs() <= 2) & is_ev).sum().float()
                    dec_stat_tensors["stop_hits"] = ((s_pred == s_gt) & is_stop).sum().float()

        ev_valid = batch["ev_valid"]  # (B, K)
        event_rows = ev_valid.nonzero(as_tuple=True)
        if event_rows[0].numel():
            if not arc_only:
                k_ambig = ev_valid & (batch["kind_legal_mask"].sum(dim=-1) >= 2)
                kind_rows = k_ambig.nonzero(as_tuple=True)
                if kind_rows[0].numel():
                    k_logits_v = dec_out["kind_logits"][kind_rows].masked_fill(~batch["kind_legal_mask"][kind_rows], -1e9)
                    k_gt = batch["ev_kind"][kind_rows]
                    l_kind = F.cross_entropy(k_logits_v, k_gt, reduction="mean")
                    if loss_cfg.hold_balance:
                        diff = k_logits_v.float().softmax(-1)[:, 1] - (k_gt == 1).float()
                        sums = diff.new_zeros(len(ev_valid)).scatter_add_(0, kind_rows[0], diff)
                        count = k_ambig.sum(1)
                        l_kind = l_kind + loss_cfg.hold_balance * (sums.square() / count.clamp_min(1)).sum() / diff.numel()
                    if compute_metrics:
                        with torch.no_grad():
                            dec_stat_tensors["kind_hits"] = (k_logits_v.argmax(dim=-1) == k_gt).sum().float()
                            dec_stat_tensors["kind_count"] = k_ambig.sum().float()

            e_logits_v = dec_out["end_logits"][event_rows].masked_fill(~batch["end_legal_mask"][event_rows], -1e9)
            e_gt = batch["ev_end"][event_rows]
            e_loss_all = F.cross_entropy(e_logits_v, e_gt, reduction="none")
            l_end = e_loss_all.mean()
            if loss_cfg.echo_bonus:
                l_end = echo_ce(e_loss_all, batch, event_rows, e_gt, loss_cfg.echo_bonus, history=history, channel="end")

            d_logits_v = dec_out["dur_logits"][event_rows]
            d_gt = batch["ev_dur_bucket"][event_rows]
            l_dur = F.cross_entropy(d_logits_v, d_gt, reduction="mean")

            if compute_metrics:
                with torch.no_grad():
                    k_flat = batch["ev_kind"][event_rows]
                    arc_m = k_flat == KIND_ARC
                    hold_m = k_flat == KIND_HOLD
                    arc_cnt = arc_m.sum().float()
                    hold_cnt = hold_m.sum().float()
                    dec_stat_tensors["end_arc_sum"] = torch.where(arc_m, e_loss_all, 0.0).sum()
                    dec_stat_tensors["end_arc_cnt"] = arc_cnt
                    dec_stat_tensors["end_hold_sum"] = torch.where(hold_m, e_loss_all, 0.0).sum()
                    dec_stat_tensors["end_hold_cnt"] = hold_cnt
                    e_pred = e_logits_v.argmax(dim=-1)
                    dec_stat_tensors["end_hits"] = (e_pred == e_gt).sum().float()
                    dec_stat_tensors["end_tol2_hits"] = ((e_pred - e_gt).abs() <= 2).sum().float()
                    dec_stat_tensors["end_count"] = ev_valid.sum().float()
                    dec_stat_tensors["dur_hits"] = (d_logits_v.argmax(dim=-1) == d_gt).sum().float()

    total = (
        loss_cfg.occupancy_weight * l_occ
        + loss_cfg.boundary_weight * l_bdy
        + loss_cfg.refine_weight * l_ref
        + loss_cfg.other_chord_weight * l_chord
    )
    if train_decoder and model.decoder is not None:
        total = (
            total
            + loss_cfg.start_weight * l_start
            + (0.0 if arc_only else loss_cfg.kind_weight * l_kind)
            + loss_cfg.end_weight * l_end
            + loss_cfg.duration_weight * l_dur
        )

    stat_tensors["start_loss"] = l_start.detach()
    stat_tensors["kind_loss"] = l_kind.detach()
    stat_tensors["end_loss"] = l_end.detach()
    stat_tensors["dur_loss"] = l_dur.detach()
    stat_tensors["total_loss"] = total.detach()
    stat_tensors.update(dec_stat_tensors)

    # Single batched GPU->CPU sync instead of 25+ individual .item() stalls
    keys_order = list(stat_tensors.keys())
    vals_list = torch.stack([stat_tensors[k].float() for k in keys_order]).tolist()
    synced = dict(zip(keys_order, vals_list))

    metrics: dict[str, float] = {
        "occ_loss": synced["occ_loss"],
        "occ_arc_loss": synced["occ_arc_loss"],
        "occ_hold_loss": synced["occ_hold_loss"],
        "bdy_loss": synced["bdy_loss"],
        "bdy_arc_loss": synced["bdy_arc_loss"],
        "bdy_hold_loss": synced["bdy_hold_loss"],
        "refine_loss": synced["refine_loss"],
        "chord_loss": synced["chord_loss"],
        "start_loss": synced["start_loss"],
        "kind_loss": synced["kind_loss"],
        "end_loss": synced["end_loss"],
        "end_arc_loss": (
            synced["end_arc_sum"] / synced["end_arc_cnt"] if synced.get("end_arc_cnt", 0.0) > 0 else 0.0
        ),
        "end_hold_loss": (
            synced["end_hold_sum"] / synced["end_hold_cnt"] if synced.get("end_hold_cnt", 0.0) > 0 else 0.0
        ),
        "dur_loss": synced["dur_loss"],
        "start_acc": (synced["start_hits"] / synced["start_count"]) if synced.get("start_count", 0.0) > 0 else 0.0,
        "start_tol2_acc": (
            synced["start_tol2_hits"] / synced["start_count"] if synced.get("start_count", 0.0) > 0 else 0.0
        ),
        "start_count": synced.get("start_count", 0.0),
        "stop_acc": (synced["stop_hits"] / synced["stop_count"]) if synced.get("stop_count", 0.0) > 0 else 0.0,
        "stop_count": synced.get("stop_count", 0.0),
        "kind_acc": (synced["kind_hits"] / synced["kind_count"]) if synced.get("kind_count", 0.0) > 0 else 0.0,
        "kind_count": synced.get("kind_count", 0.0),
        "end_acc": (synced["end_hits"] / synced["end_count"]) if synced.get("end_count", 0.0) > 0 else 0.0,
        "end_tol2_acc": (synced["end_tol2_hits"] / synced["end_count"]) if synced.get("end_count", 0.0) > 0 else 0.0,
        "end_count": synced.get("end_count", 0.0),
        "dur_acc": (synced["dur_hits"] / synced["end_count"]) if synced.get("end_count", 0.0) > 0 else 0.0,
        "total_loss": synced["total_loss"],
    }
    for name in ("solo_arc", "solo_hold", "bdy_free"):
        metrics[f"ref_{name}_tp"] = synced.get(f"ref_{name}_tp", 0.0)
        metrics[f"ref_{name}_fp"] = synced.get(f"ref_{name}_fp", 0.0)
        metrics[f"ref_{name}_fn"] = synced.get(f"ref_{name}_fn", 0.0)
    return total, metrics


def refine_other_onsets_from_probs(
    probs: np.ndarray,
    orig_hard: np.ndarray,
    events: Sequence[PlannedSustain],
    ms_int: np.ndarray,
    *,
    threshold: float = 0.5,
    valid_mask: np.ndarray | None = None,
    enforce_single_hand_fast_run: bool = True,
    min_gap_ms: int = TAP_TOO_NEAR_MS,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Convert per-tick refinement probabilities into legal `other_onsets` with full audit stats.

    Refinement contract:
      - Outside closed plan spans: 100% identical to original Rhythm V3 `orig_hard`.
      - Inside fully occupied ticks (A_arc + A_hold == 2): deterministically 0.
      - Inside single-sustain spans (A == 1) and free boundary ticks (in_span & A == 0):
        selects local peaks >= threshold, suppresses near-duplicate (< min_gap_ms) ticks,
        and greedily removes lowest-probability candidates that would trigger a single-hand
        fast 3-note run (`validator.is_single_hand_fast_time_window`) while A == 1.
    """
    n = len(probs)
    if len(orig_hard) != n or len(ms_int) != n:
        raise ValueError("Length mismatch in refine_other_onsets_from_probs")
    valid = np.ones(n, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)

    occ = np.zeros(n, dtype=np.int8)
    in_span = np.zeros(n, dtype=bool)
    for e in events:
        occ[e.start_tick : e.end_tick] += 1
        in_span[e.start_tick : e.end_tick + 1] = True

    orig_set = {int(t) for t in np.flatnonzero(np.asarray(orig_hard, dtype=bool) & valid)}
    # Outside closed plan spans: never alter Rhythm V3
    selected: set[int] = {t for t in orig_set if not in_span[t]}

    suppressed_double = sorted(t for t in orig_set if in_span[t] and occ[t] >= 2)
    eligible = in_span & (occ < 2) & valid

    # Select candidates above threshold inside eligible ticks, preferring local maxima across
    # adjacent ticks within min_gap_ms to prevent consecutive-tick double triggers.
    cand_ticks = [int(t) for t in np.flatnonzero(eligible & (probs >= threshold))]
    # Sort descending by probability (tie-break by earlier tick) for greedy NMS
    cand_ticks.sort(key=lambda t: (-float(probs[t]), t))

    kept_in_span: list[int] = []
    suppressed_too_near: list[int] = []
    for t in cand_ticks:
        t_ms = int(ms_int[t])
        # Check minimum gap against already kept in-span ticks (and nearby outside ticks when A == 1)
        too_near = any(abs(t_ms - int(ms_int[u])) < min_gap_ms for u in kept_in_span)
        if too_near:
            suppressed_too_near.append(t)
        else:
            kept_in_span.append(t)

    # Enforce single-hand fast 3-note run safety on contiguous A(t) == 1 segments
    suppressed_fast_run: list[int] = []
    if enforce_single_hand_fast_run and kept_in_span:
        # Check each contiguous run where occ == 1; greedily keep highest-prob subset
        # without any fast triplet (dt1, dt2) inside that single-hand span.
        # Include any boundary onset on the exact start tick if it's in kept_in_span (occ==1 at start of solo span).
        kept_set = set(kept_in_span)
        solo_spans: list[tuple[int, int]] = []
        t = 0
        while t < n:
            if occ[t] == 1 and valid[t]:
                s = t
                while t < n and occ[t] == 1 and valid[t]:
                    t += 1
                solo_spans.append((s, t))
            else:
                t += 1

        for s, e_idx in solo_spans:
            span_pts = sorted(u for u in kept_set if s <= u < e_idx)
            if len(span_pts) < 3:
                continue
            # Iteratively drop the lowest-probability participant of any violating triplet
            while True:
                bad_triplet = None
                for i in range(len(span_pts) - 2):
                    u0, u1, u2 = span_pts[i], span_pts[i + 1], span_pts[i + 2]
                    dt1 = int(ms_int[u1]) - int(ms_int[u0])
                    dt2 = int(ms_int[u2]) - int(ms_int[u1])
                    if is_single_hand_fast_time_window(dt1, dt2):
                        bad_triplet = (u0, u1, u2)
                        break
                if bad_triplet is None:
                    break
                drop_u = min(bad_triplet, key=lambda u: (float(probs[u]), u))
                span_pts.remove(drop_u)
                kept_set.discard(drop_u)
                suppressed_fast_run.append(drop_u)
        kept_in_span = sorted(kept_set)

    selected.update(kept_in_span)
    final_other = tuple(sorted(t for t in selected if occ[t] < 2 and valid[t]))

    orig_in_span = {t for t in orig_set if in_span[t]}
    final_in_span = {t for t in final_other if in_span[t]}
    audit = {
        "orig_in_span": len(orig_in_span),
        "final_in_span": len(final_in_span),
        "added_ticks": sorted(final_in_span - orig_in_span),
        "kept_ticks": sorted(final_in_span & orig_in_span),
        "removed_ticks": sorted(orig_in_span - final_in_span),
        "suppressed_double_occ": suppressed_double,
        "suppressed_too_near": sorted(suppressed_too_near),
        "suppressed_fast_run": sorted(suppressed_fast_run),
    }
    return final_other, audit


def _sample_from_logits(
    logits: torch.Tensor,  # 1D float tensor (already masked with -inf for illegal options)
    *,
    temperature: float,
    top_p: float,
    greedy: bool,
    generator: torch.Generator,
) -> tuple[int, float]:
    """Sample one index from masked 1D logits using an isolated generator; returns (idx, prob)."""
    logits_f = logits.float()
    probs_raw = torch.softmax(logits_f, dim=-1)
    if greedy or temperature <= 0.0:
        idx = int(logits_f.argmax().item())
        return idx, float(probs_raw[idx].item())

    scaled = logits_f / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        # Fast exact nucleus filtering: avoid sorting 10k+ zero-probability ticks
        if probs.numel() > 64:
            cand_idx = torch.nonzero(probs > 1e-7, as_tuple=False).squeeze(-1)
            if cand_idx.numel() > 0:
                cand_probs = probs[cand_idx]
                if float(cand_probs.sum().item()) >= float(top_p):
                    sorted_probs, order = torch.sort(cand_probs, descending=True)
                    sorted_idx = cand_idx[order]
                else:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            else:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        else:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum - sorted_probs) < float(top_p)
        keep[0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(filtered, 1, generator=generator).item())
        idx = int(sorted_idx[pick].item())
    else:
        idx = int(torch.multinomial(probs, 1, generator=generator).item())
    return idx, float(probs_raw[idx].item())


@dataclass(frozen=True)
class PlannerSamplingConfig:
    seed: int = 42
    greedy: bool = False
    start_temperature: float = 0.85
    start_top_p: float = 0.90
    kind_temperature: float = 0.80
    end_temperature: float = 0.85
    end_top_p: float = 0.90
    stop_bias: float = 0.0
    hold_bias: float = 0.0
    refine_threshold: float = 0.50
    max_events: int = 200
    enforce_single_hand_fast_run: bool = True
    max_single_pass_bars: int = 144
    chunk_target_bars: int = 96
    chunk_ctx_bars: int = 8

    def summary_str(self) -> str:
        hb_str = f",hb={self.hold_bias:+.2f}" if self.hold_bias != 0.0 else ""
        if self.greedy:
            return f"greedy(ref={self.refine_threshold:.2f},sb={self.stop_bias:+.2f}{hb_str})"
        return (
            f"sample(ts={self.start_temperature:.2f},ps={self.start_top_p:.2f},"
            f"tk={self.kind_temperature:.2f},te={self.end_temperature:.2f},pe={self.end_top_p:.2f},"
            f"sb={self.stop_bias:+.2f}{hb_str},ref={self.refine_threshold:.2f})"
        )


def _plan_song_bar_chunks(
    num_bars: int,
    *,
    max_single_pass_bars: int = 144,
    chunk_target_bars: int = 96,
    chunk_ctx_bars: int = 8,
) -> list[tuple[int, int, int, int]]:
    """Partition long full-version songs (> max_single_pass_bars) into phrase-aligned ~96-bar chunks.

    Arcaea training songs center around ~80-120 bars (p50=102, p95=145). On 4-8 min full-version
    external tracks (180-360 bars), single-pass global decoding dilutes the ~70-90 event budget
    across the whole song. Splitting into balanced ~96-bar chunks snapped to 8-bar phrase boundaries
    (with +/- chunk_ctx_bars bidirectional encoder context) keeps every chunk inside the Planner's
    in-distribution sweet spot while preserving release-before-start continuity across chunk seams.
    """
    if num_bars <= 0:
        raise ValueError(f"num_bars must be positive, got {num_bars}")
    if max_single_pass_bars <= 0 or chunk_target_bars <= 0 or num_bars <= max_single_pass_bars:
        return [(0, num_bars, 0, num_bars)]

    n_chunks = max(
        2,
        int(round(num_bars / float(chunk_target_bars))),
        int(math.ceil(num_bars / float(max_single_pass_bars))),
    )
    cuts = [0]
    min_chunk = 16
    for k in range(1, n_chunks):
        raw = k * num_bars / float(n_chunks)
        snapped = int(round(raw / 8.0)) * 8
        lo = cuts[-1] + min_chunk
        hi = num_bars - min_chunk * (n_chunks - k)
        if lo > hi:
            return [(0, num_bars, 0, num_bars)]
        cuts.append(max(lo, min(hi, snapped)))
    cuts.append(num_bars)

    ctx = max(0, int(chunk_ctx_bars))
    chunks: list[tuple[int, int, int, int]] = []
    for i in range(len(cuts) - 1):
        b0, b1 = cuts[i], cuts[i + 1]
        ctx_b0 = max(0, b0 - ctx)
        ctx_b1 = min(num_bars, b1 + ctx)
        chunks.append((b0, b1, ctx_b0, ctx_b1))
    return chunks


def _song_structure_tensors(
    model: SustainPlannerModel, mert: np.ndarray, acoustic: np.ndarray, meta: np.ndarray,
    invalid: Sequence[tuple[int, int]], device: torch.device,
) -> dict[str, torch.Tensor]:
    if not model.cfg.use_ssm:
        return {}
    arrays = planner_audio_structure(mert, acoustic, meta, invalid)
    return {name: torch.from_numpy(array).unsqueeze(0).to(device) for name, array in arrays.items()}


@torch.inference_mode()
def refine_plan_onsets(
    model: SustainPlannerModel,
    *,
    acoustic: np.ndarray,
    mert: np.ndarray,
    meta: np.ndarray,
    rhythm_8ch: np.ndarray,
    rhythm_avail: np.ndarray,
    orig_hard: np.ndarray,
    constant: float,
    grid: BeatGrid,
    tick_shift: int,
    base_plan: SongSustainPlan,
    threshold: float = 0.50,
    enforce_single_hand_fast_run: bool = True,
    device: str | torch.device = "cuda",
) -> tuple[SongSustainPlan, dict[str, Any]]:
    """Run P1 onset refinement on a fixed interval plan (e.g. Oracle intervals + real Rhythm V3)."""
    dev = torch.device(device)
    n = base_plan.num_ticks
    if n % 96 != 0:
        raise ValueError(f"num_ticks must be a multiple of 96, got {n}")

    ms_int, bpms, _ = compute_bpm_and_hold_min_ticks(grid, n, tick_shift)
    valid = base_plan.window(0, n).valid
    plan_core, _, _ = build_plan_refine_features(n, base_plan.events, valid)

    ac_t = torch.from_numpy(np.asarray(acoustic[:n], dtype=np.float32)).unsqueeze(0).to(dev)
    me_t = torch.from_numpy(np.asarray(mert[: n // 2], dtype=np.float32)).unsqueeze(0).to(dev)
    mt_t = torch.from_numpy(np.asarray(meta[:n], dtype=np.float32)).unsqueeze(0).to(dev)
    r8_t = torch.from_numpy(np.asarray(rhythm_8ch[:n], dtype=np.float32)).unsqueeze(0).to(dev)
    ra_t = torch.from_numpy(np.asarray(rhythm_avail[:n], dtype=np.float32)).unsqueeze(0).to(dev)
    oh_t = torch.from_numpy(np.asarray(orig_hard[:n], dtype=np.float32)).unsqueeze(0).to(dev)
    c_t = torch.tensor([float(constant)], dtype=torch.float32, device=dev)
    tk_t = torch.ones((1, n), dtype=torch.bool, device=dev)
    pc_t = torch.from_numpy(plan_core).unsqueeze(0).to(dev)
    structure = _song_structure_tensors(model, mert[:n // 2], acoustic[:n], meta[:n], base_plan.invalid, dev)

    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        enc_96, _, _, _ = model.encode(ac_t, me_t, mt_t, r8_t, ra_t, oh_t, c_t, tk_t,
                                       structure.get("s1_sharp"), structure.get("bar_macro"))
        ref_logit, chord_logit = model.forward_refine(enc_96, pc_t, oh_t, r8_t, tk_t)

    probs = torch.sigmoid(ref_logit[0]).cpu().numpy()
    chord_probs = torch.sigmoid(chord_logit[0]).cpu().numpy()
    orig_hard_b = np.asarray(orig_hard[:n], dtype=bool)
    final_other, audit = refine_other_onsets_from_probs(
        probs,
        orig_hard_b,
        base_plan.events,
        ms_int,
        threshold=threshold,
        valid_mask=valid,
        enforce_single_hand_fast_run=enforce_single_hand_fast_run,
    )

    intervals = [(e.id, e.kind, e.start_tick, e.end_tick) for e in base_plan.events]
    refined_plan = SongSustainPlan.build(
        intervals,
        bpm_at=lambda t: float(bpms[t]),
        original_onsets=np.flatnonzero(orig_hard_b & valid).tolist(),
        corrections=final_other,
        song_id=base_plan.song_id,
        grid_sig=base_plan.grid_sig,
        constant=float(constant),
        num_ticks=n,
        invalid=base_plan.invalid,
        rhythm_ref=base_plan.rhythm_ref,
        seed=base_plan.seed,
        sampling=f"p1_refine(thr={threshold:.2f})",
    )
    return refined_plan, {
        "audit": audit,
        "probs": probs,
        "chord_probs": chord_probs,
    }


@torch.inference_mode()
def prepare_sustain_planner_cache(
    model: SustainPlannerModel,
    *,
    acoustic: np.ndarray,
    mert: np.ndarray,
    meta: np.ndarray,
    rhythm_8ch: np.ndarray,
    rhythm_avail: np.ndarray,
    orig_hard: np.ndarray,
    constant: float,
    grid: BeatGrid,
    tick_shift: int,
    invalid: tuple[tuple[int, int], ...] = (),
    min_chart_ms: int | None = 0,
    max_chart_ms: int | None = None,
    sampling_cfg: PlannerSamplingConfig | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Precompute song encoding, SSM structure, pointer keys, and decoder cross-attention K/V once across seeds."""
    if model.decoder is None:
        raise RuntimeError("Cannot prepare sampling cache for an M2 model without an interval decoder")
    scfg = sampling_cfg or PlannerSamplingConfig()
    dev = torch.device(device)
    n = int(len(orig_hard))
    if n <= 0 or n % 96 != 0:
        raise ValueError(f"num_ticks must be a positive multiple of 96, got {n}")

    ms_int, bpms, hold_min = compute_bpm_and_hold_min_ticks(grid, n, tick_shift)
    arc_min = compute_arc_min_ticks(ms_int)
    valid = np.ones(n, dtype=bool)
    for a, b in invalid:
        valid[a:b] = False
    fsm_valid = valid.copy()
    if min_chart_ms is not None:
        fsm_valid &= ms_int >= int(min_chart_ms)
    if max_chart_ms is not None:
        fsm_valid &= ms_int <= int(max_chart_ms)

    num_bars = n // 96
    chunks = _plan_song_bar_chunks(
        num_bars,
        max_single_pass_bars=scfg.max_single_pass_bars,
        chunk_target_bars=scfg.chunk_target_bars,
        chunk_ctx_bars=scfg.chunk_ctx_bars,
    )
    ac_full = np.asarray(acoustic[:n], dtype=np.float32)
    me_full = np.asarray(mert[: n // 2], dtype=np.float32)
    mt_full = np.asarray(meta[:n], dtype=np.float32)
    r8_full = np.asarray(rhythm_8ch[:n], dtype=np.float32)
    ra_full = np.asarray(rhythm_avail[:n], dtype=np.float32)
    oh_full = np.asarray(orig_hard[:n], dtype=np.float32)
    c_t = torch.tensor([float(constant)], dtype=torch.float32, device=dev)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    structure = _song_structure_tensors(model, me_full, ac_full, mt_full, invalid, dev)

    chunk_data: list[dict[str, Any]] = []
    for b0, b1, ctx_b0, ctx_b1 in chunks:
        ctx_t0, ctx_t1 = ctx_b0 * 96, ctx_b1 * 96
        local_n = ctx_t1 - ctx_t0
        ac_t = torch.from_numpy(ac_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        me_t = torch.from_numpy(me_full[ctx_t0 // 2 : ctx_t1 // 2]).unsqueeze(0).to(dev)
        mt_t = torch.from_numpy(mt_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        r8_t = torch.from_numpy(r8_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        ra_t = torch.from_numpy(ra_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        oh_t = torch.from_numpy(oh_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        tk_t = torch.ones((1, local_n), dtype=torch.bool, device=dev)
        s1 = macro = None
        if model.cfg.use_ssm:
            ctx = slice(ctx_b0, ctx_b1)
            s1 = structure["s1_sharp"][:, ctx, ctx]
            macro = structure["bar_macro"][:, ctx]
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            enc_96, enc_24, _, keep_24 = model.encode(ac_t, me_t, mt_t, r8_t, ra_t, oh_t, c_t, tk_t, s1, macro)
            k_start, k_end = model.decoder.precompute_keys(enc_96)
            cross_kvs, ca_mask = model.decoder.precompute_cross_kv(enc_24, keep_24)
        store_cpu = len(chunks) > 1
        chunk_data.append(
            {
                "bounds": (b0, b1, ctx_b0, ctx_b1),
                "enc_96": enc_96.detach().cpu() if store_cpu else enc_96,
                "k_start": k_start.detach().cpu() if store_cpu else k_start,
                "k_end": k_end.detach().cpu() if store_cpu else k_end,
                "cross_kvs": [(ck.detach().cpu(), cv.detach().cpu()) for ck, cv in cross_kvs] if store_cpu else cross_kvs,
                "ca_mask": ca_mask.detach().cpu() if (store_cpu and ca_mask is not None) else ca_mask,
                "store_cpu": store_cpu,
            }
        )
    return {
        "n": n,
        "ms_int": ms_int,
        "bpms": bpms,
        "hold_min": hold_min,
        "arc_min": arc_min,
        "valid": valid,
        "fsm_valid": fsm_valid,
        "chunks": chunks,
        "chunk_data": chunk_data,
        "structure": structure,
        "oh_full": oh_full,
        "r8_full": r8_full,
        "amp_dtype": amp_dtype,
        "device": dev,
    }


_planner_resources = threading.local()


def _planner_capture_resources(device):
    # Each chunk replays decode -> kind -> end serially. Reuse its scratch
    # space for later chunks on the same stream, never across caller streams.
    if not hasattr(_planner_resources, "streams"):
        _planner_resources.streams = {}
    current = torch.cuda.current_stream(device)
    streams = _planner_resources.streams
    if current not in streams:
        with torch.cuda.device(device):
            streams[current] = torch.cuda.Stream(device=device), torch.cuda.MemPool()
    return streams[current]


class _PlannerGraphs:
    """Fixed buffers for one chunk. CPU sampling and FSM decisions stay in their original order."""

    def __init__(self, decoder, enc, cross_kvs, ca_mask, k_start, k_end, history, tick_offset, positions, amp):
        self.decoder, self.enc, self.cross_kvs, self.ca_mask = decoder, enc, cross_kvs, ca_mask
        self.k_start, self.k_end, self.history, self.offset = k_start, k_end, history, tick_offset
        self.amp = amp
        capacity = positions.size(0) - 1
        self.positions = positions
        # Transfer the step index, previous absolute tick, local event, duration
        # features and seven slot features together. All indices are exact fp32 integers.
        self.event = torch.zeros(8 + SLOT_STATE_DIM, dtype=torch.float32, pin_memory=True)
        self.event_np = self.event.numpy()
        self.stream, self.pool = _planner_capture_resources(enc.device)
        self.graphs = {}
        self.grid = torch.arange(enc.size(1), device=enc.device)
        self.ticks = self.grid + tick_offset
        self.slots = torch.arange(capacity, device=enc.device)
        self.start, self.kind = (self.slots.new_empty(1) for _ in range(2))
        self.kvs = [(k.new_zeros(1, k.size(1), capacity, k.size(-1)),
                     v.new_zeros(1, v.size(1), capacity, v.size(-1))) for k, v in cross_kvs]

    def _run(self, fn):
        key = fn.__name__
        if key not in self.graphs:
            current = torch.cuda.current_stream(self.enc.device)
            self.stream.wait_stream(current)
            # Casts from a surrounding autocast cache can expire between replays.
            with torch.cuda.stream(self.stream), torch.amp.autocast(
                "cuda", dtype=self.amp, enabled=self.amp is not None, cache_enabled=False
            ):
                # Warmup only overwrites the current KV slot. No random draws or commits.
                fn()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=self.pool.id)
                try:
                    output = fn()
                finally:
                    graph.capture_end()
            current.wait_stream(self.stream)
            self.graphs[key] = graph, output
        graph, output = self.graphs[key]
        graph.replay()
        return output

    def _decode(self):
        event = self.event.to(self.enc.device, non_blocking=True)
        index, prev, start, end, kind = event[:5].long().split(1)
        keep = (self.slots <= index).view(1, 1, 1, -1)
        # Same event representation as build_single_step_input, but all gathers
        # and projections now replay on device. BOS uses the exact first-step input.
        features = torch.cat((self.enc.index_select(1, start), self.enc.index_select(1, end),
                              event[5:8].to(self.enc.dtype).view(1, 1, 3)), dim=-1)
        x = self.decoder.ev_in_proj(features) + self.decoder.kind_emb(kind)
        slots = self.decoder.slot_state_proj(event[8:].to(x.dtype).view(1, 1, -1))
        pe = self.positions.index_select(0, index).to(x.dtype)
        step_input = torch.where(index == 0, self.bos, self.decoder.in_norm(x + slots + pe))
        h, _ = self.decoder.decode_step_cached(
            step_input, self.cross_kvs, self.ca_mask, self.kvs, index, keep,
        )
        with torch.amp.autocast("cuda", dtype=self.amp, enabled=self.amp is not None and self.decoder.cfg.variant != "v1"):
            scores = self.decoder.start_logits_step(h, self.k_start, prev, self.history, self.offset, self.ticks)
        return h, scores.float()

    def _predict_kind(self):
        return self.decoder.predict_kind_step(self.hidden, self.enc, self.start, self.history)

    def _predict_end(self):
        return self.decoder.predict_end_step(
            self.after_start, self.k_end, self.start, self.kind, self.echo, self.grid[None, None, :],
        )

    def decode(self, step_idx, prev_abs, prev_event, slots):
        # The preceding start-score read synchronizes consumption of the last upload.
        self.event_np[:2] = step_idx, prev_abs
        if prev_event is None:
            with torch.amp.autocast("cuda", dtype=self.amp, enabled=self.amp is not None):
                self.bos = self.decoder.build_single_step_input(
                    self.enc, torch.from_numpy(slots).view(1, 1, -1).to(self.enc.device),
                    self.positions[:1].unsqueeze(0),
                )
        else:
            start, kind, end, same = prev_event
            beats = (end - start) / 24.0
            self.event_np[2:8] = start, end, kind, math.log1p(beats), beats / 16.0, same
        self.event_np[8:] = slots
        self.hidden, scores = self._run(self._decode)
        return scores

    def predict_kind(self, pick_s):
        self.start.fill_(pick_s)
        scores, self.after_start, self.echo = self._run(self._predict_kind)
        return scores

    def predict_end(self, pick_k):
        self.kind.fill_(pick_k)
        return self._run(self._predict_end)


@torch.inference_mode()
def sample_sustain_plan(
    model: SustainPlannerModel,
    *,
    acoustic: np.ndarray,
    mert: np.ndarray,
    meta: np.ndarray,
    rhythm_8ch: np.ndarray,
    rhythm_avail: np.ndarray,
    orig_hard: np.ndarray,
    constant: float,
    grid: BeatGrid,
    tick_shift: int,
    song_id: str,
    grid_sig: str,
    rhythm_ref: str = "",
    invalid: tuple[tuple[int, int], ...] = (),
    min_chart_ms: int | None = 0,
    max_chart_ms: int | None = None,
    sampling_cfg: PlannerSamplingConfig | None = None,
    device: str | torch.device = "cuda",
    precomputed: dict[str, Any] | None = None,
) -> tuple[SongSustainPlan, dict[str, Any]]:
    """Autoregressively sample a whole-song SongSustainPlan + local onset refinement (P2)."""
    if model.decoder is None:
        raise RuntimeError("Cannot sample intervals from an M2 model without an interval decoder")
    scfg = sampling_cfg or PlannerSamplingConfig()
    cache = precomputed if precomputed is not None else prepare_sustain_planner_cache(
        model,
        acoustic=acoustic,
        mert=mert,
        meta=meta,
        rhythm_8ch=rhythm_8ch,
        rhythm_avail=rhythm_avail,
        orig_hard=orig_hard,
        constant=constant,
        grid=grid,
        tick_shift=tick_shift,
        invalid=invalid,
        min_chart_ms=min_chart_ms,
        max_chart_ms=max_chart_ms,
        sampling_cfg=scfg,
        device=device,
    )
    dev = cache["device"]
    n = cache["n"]
    ms_int = cache["ms_int"]
    bpms = cache["bpms"]
    hold_min = cache["hold_min"]
    arc_min = cache["arc_min"]
    valid = cache["valid"]
    fsm_valid = cache["fsm_valid"]
    chunks = cache["chunks"]
    chunk_data = cache["chunk_data"]
    structure = cache["structure"]
    oh_full = cache["oh_full"]
    r8_full = cache["r8_full"]
    amp_dtype = cache["amp_dtype"]

    ev_starts: list[int] = []
    ev_kinds: list[int] = []
    ev_ends: list[int] = []
    ev_confs: list[float] = []
    hit_max_events = False
    committed = torch.zeros((1, n, 5), device=dev) if model.cfg.use_ssm else None
    pe_table = _sinusoidal_positions(
        int(scfg.max_events) + 1, model.cfg.d_model, dev, amp_dtype if amp_dtype is not None else torch.float32
    )
    n_dec_layers = len(model.decoder.layers)

    for c_idx, cd in enumerate(chunk_data):
        b0, b1, ctx_b0, ctx_b1 = cd["bounds"]
        ctx_t0, ctx_t1 = ctx_b0 * 96, ctx_b1 * 96
        local_n = ctx_t1 - ctx_t0
        own_s = (b0 - ctx_b0) * 96
        own_e = (b1 - ctx_b0) * 96
        end_lim = min(local_n, own_e + 1)

        local_fsm_valid = np.zeros(local_n, dtype=bool)
        local_fsm_valid[own_s:end_lim] = fsm_valid[ctx_t0 + own_s : ctx_t0 + end_lim]

        enc_96 = cd["enc_96"].to(dev) if cd["store_cpu"] else cd["enc_96"]
        k_start = cd["k_start"].to(dev) if cd["store_cpu"] else cd["k_start"]
        k_end = cd["k_end"].to(dev) if cd["store_cpu"] else cd["k_end"]
        cross_kvs = (
            [(ck.to(dev), cv.to(dev)) for ck, cv in cd["cross_kvs"]] if cd["store_cpu"] else cd["cross_kvs"]
        )
        ca_mask = cd["ca_mask"].to(dev) if (cd["store_cpu"] and cd["ca_mask"] is not None) else cd["ca_mask"]

        history = None
        if committed is not None:
            ctx = slice(ctx_b0, ctx_b1)
            history = PlannerHistory(structure["s_p4"][:, ctx], committed, ctx_b0)

        fsm = SustainDecodingFSM(
            local_n, hold_min[ctx_t0:ctx_t1], local_fsm_valid,
            arc_only=model.cfg.arc_only, arc_min_ticks=arc_min[ctx_t0:ctx_t1],
        )
        gen = torch.Generator(device="cpu").manual_seed(int(scfg.seed) + c_idx * 10007)

        sa_caches: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * n_dec_layers
        prev_event: tuple[int, int, int, float] | None = None
        prev_c_start: int | None = None
        ticks_buf = torch.arange(local_n, device=dev) + ctx_t0
        t_grid_buf = torch.arange(local_n, device=dev)[None, None, :]
        graphs = None
        if dev.type == "cuda" and not model.training and os.environ.get("CHARTER_CUDA_GRAPHS", "1") == "1":
            graphs = _PlannerGraphs(model.decoder, enc_96, cross_kvs, ca_mask, k_start, k_end, history,
                                    ctx_t0, pe_table, amp_dtype)

        for step_idx in range(int(scfg.max_events)):
            prev_abs = ev_starts[-1] if ev_starts else -1
            slots = fsm.slot_state_features()
            if graphs is not None:
                start_scores = graphs.decode(step_idx, prev_abs, prev_event, slots)
            else:
                ss_t = torch.from_numpy(slots).view(1, 1, -1).to(dev)
                pe_row = pe_table[step_idx : step_idx + 1].unsqueeze(0)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    step_in_cur = model.decoder.build_single_step_input(enc_96, ss_t, pe_row, prev_event)
                    h_cur, sa_caches = model.decoder.decode_step_cached(step_in_cur, cross_kvs, ca_mask, sa_caches)
                with torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None and model.cfg.variant != "v1"
                ):
                    start_scores = model.decoder.start_logits_step(
                        h_cur, k_start, prev_abs, history, ctx_t0, ticks_buf=ticks_buf
                    )

            s_mask_np = fsm.legal_start_mask()
            if own_s > 0:
                s_mask_np[:own_s] = False
            if own_e < local_n:
                s_mask_np[own_e:local_n] = False
            s_logits = start_scores[0, 0].float().cpu()
            if scfg.stop_bias != 0.0:
                s_logits[local_n] = s_logits[local_n] + float(scfg.stop_bias)
            s_logits = s_logits.masked_fill(~torch.from_numpy(s_mask_np), float("-inf"))
            pick_s, p_start = _sample_from_logits(
                s_logits,
                temperature=scfg.start_temperature,
                top_p=scfg.start_top_p,
                greedy=scfg.greedy,
                generator=gen,
            )
            if pick_s == local_n:
                break

            ca, ch = fsm.legal_kinds(pick_s)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                if graphs is not None:
                    kind_scores = graphs.predict_kind(pick_s)
                else:
                    kind_scores, h_s, echo = model.decoder.predict_kind_step(h_cur, enc_96, pick_s, history)
                k_logits = kind_scores[0, 0].float().cpu()
            if scfg.hold_bias != 0.0 and not model.cfg.arc_only:
                k_logits = k_logits.clone()
                k_logits[KIND_HOLD] = k_logits[KIND_HOLD] + float(scfg.hold_bias)
            k_mask_t = torch.tensor([ca, ch], dtype=torch.bool)
            if not bool(k_mask_t.any()):
                raise RuntimeError(f"FSM allowed start_tick={pick_s} with zero legal kinds")
            k_logits = k_logits.masked_fill(~k_mask_t, float("-inf"))
            pick_k, p_kind = _sample_from_logits(
                k_logits,
                temperature=scfg.kind_temperature,
                top_p=1.0,
                greedy=scfg.greedy,
                generator=gen,
            )

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                if graphs is not None:
                    e_logits_t = graphs.predict_end(pick_k)
                else:
                    e_logits_t = model.decoder.predict_end_step(h_s, k_end, pick_s, pick_k, echo, t_grid_buf=t_grid_buf)
            e_mask_np = fsm.legal_end_mask(pick_s, pick_k)
            e_logits = e_logits_t[0, 0].cpu().masked_fill(~torch.from_numpy(e_mask_np), float("-inf"))
            pick_e, p_end = _sample_from_logits(
                e_logits,
                temperature=scfg.end_temperature,
                top_p=scfg.end_top_p,
                greedy=scfg.greedy,
                generator=gen,
            )

            fsm.step(pick_s, pick_k, pick_e)
            if history is not None:
                history.commit(pick_s + ctx_t0, pick_k, pick_e + ctx_t0)
            same_prev = 1.0 if (prev_c_start is not None and pick_s == prev_c_start) else 0.0
            prev_event = (pick_s, pick_k, pick_e, same_prev)
            prev_c_start = pick_s
            ev_starts.append(pick_s + ctx_t0)
            ev_kinds.append(pick_k)
            ev_ends.append(pick_e + ctx_t0)
            conf = float(max(0.0, min(1.0, (p_start * p_kind * p_end) ** (1.0 / 3.0))))
            ev_confs.append(conf)
        else:
            hit_max_events = True

    # Build provisional PlannedSustain objects across the whole song to feed the shared OnsetRefinementModule
    provisional_events: list[PlannedSustain] = []
    slot_ends_tmp = [-1, -1]
    for i, (s, k_id, e, conf) in enumerate(zip(ev_starts, ev_kinds, ev_ends, ev_confs)):
        slot = 0 if slot_ends_tmp[0] <= s else 1
        slot_ends_tmp[slot] = e
        prefix = "pa" if k_id == KIND_ARC else "ph"
        provisional_events.append(PlannedSustain(f"{prefix}{i}", KIND_NAMES[k_id], s, e, slot, conf))

    plan_core, _, _ = build_plan_refine_features(n, provisional_events, valid)
    probs = np.zeros(n, dtype=np.float32)
    chord_probs = np.zeros(n, dtype=np.float32)
    for cd in chunk_data:
        b0, b1, ctx_b0, ctx_b1 = cd["bounds"]
        ctx_t0, ctx_t1 = ctx_b0 * 96, ctx_b1 * 96
        local_n = ctx_t1 - ctx_t0
        own_s = (b0 - ctx_b0) * 96
        own_e = (b1 - ctx_b0) * 96
        enc_dev = cd["enc_96"].to(dev) if cd["store_cpu"] else cd["enc_96"]
        pc_t = torch.from_numpy(plan_core[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        oh_t = torch.from_numpy(oh_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        r8_t = torch.from_numpy(r8_full[ctx_t0:ctx_t1]).unsqueeze(0).to(dev)
        tk_t = torch.ones((1, local_n), dtype=torch.bool, device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            ref_logit, chord_logit = model.forward_refine(enc_dev, pc_t, oh_t, r8_t, tk_t)
        probs[b0 * 96 : b1 * 96] = torch.sigmoid(ref_logit[0, own_s:own_e]).cpu().numpy()
        chord_probs[b0 * 96 : b1 * 96] = torch.sigmoid(chord_logit[0, own_s:own_e]).cpu().numpy()

    orig_hard_b = np.asarray(orig_hard[:n], dtype=bool)
    final_other, audit = refine_other_onsets_from_probs(
        probs,
        orig_hard_b,
        provisional_events,
        ms_int,
        threshold=scfg.refine_threshold,
        valid_mask=valid,
        enforce_single_hand_fast_run=scfg.enforce_single_hand_fast_run,
    )

    intervals = [(e.id, e.kind, e.start_tick, e.end_tick) for e in provisional_events]
    built = SongSustainPlan.build(
        intervals,
        bpm_at=lambda t: float(bpms[t]),
        original_onsets=np.flatnonzero(orig_hard_b & valid).tolist(),
        corrections=final_other,
        song_id=song_id,
        grid_sig=grid_sig,
        constant=float(constant),
        num_ticks=n,
        invalid=invalid,
        rhythm_ref=rhythm_ref,
        seed=int(scfg.seed),
        sampling=scfg.summary_str(),
    )
    # Attach exact per-event confidences while preserving SongSustainPlan canonical invariants
    conf_by_id = {e.id: e.confidence for e in provisional_events}
    final_plan = SongSustainPlan(
        song_id=built.song_id,
        grid_sig=built.grid_sig,
        constant=built.constant,
        num_ticks=built.num_ticks,
        events=tuple(
            PlannedSustain(e.id, e.kind, e.start_tick, e.end_tick, e.slot, conf_by_id[e.id])
            for e in built.events
        ),
        other_onsets=built.other_onsets,
        invalid=built.invalid,
        rhythm_ref=built.rhythm_ref,
        seed=built.seed,
        sampling=built.sampling,
        version=built.version,
    )
    diag = {
        "num_events": len(final_plan.events),
        "num_arcs": sum(e.kind == "arc" for e in final_plan.events),
        "num_holds": sum(e.kind == "hold" for e in final_plan.events),
        "hit_max_events": hit_max_events,
        "num_chunks": len(chunks),
        "chunk_bars": [[b0, b1] for b0, b1, _, _ in chunks],
        "audit": audit,
        "probs": probs,
        "chord_probs": chord_probs,
    }
    return final_plan, diag


# ---------------------------------------------------------------------------
# Planner Evaluation Metrics (Interval IoU Matching, Occupancy & Refinement)
# ---------------------------------------------------------------------------


def _interval_iou(a1: int, b1: int, a2: int, b2: int) -> float:
    inter = max(0, min(b1, b2) - max(a1, a2))
    if inter <= 0:
        return 0.0
    union = (b1 - a1) + (b2 - a2) - inter
    return float(inter) / float(max(1, union))


def match_sustain_intervals(
    pred_events: Sequence[PlannedSustain],
    gt_events: Sequence[PlannedSustain],
    *,
    kind: str | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """One-to-one maximum total time-IoU matching between predicted and ground-truth intervals.

    When `kind` is None, matches across same-kind pairs (arc<->arc, hold<->hold).
    Reports exact & +-2 tick boundary F1, matched IoU, recall/precision, and length distribution.
    """
    preds = [e for e in pred_events if kind is None or e.kind == kind]
    gts = [e for e in gt_events if kind is None or e.kind == kind]
    n_p, n_g = len(preds), len(gts)

    pred_beats = sum((e.end_tick - e.start_tick) / 24.0 for e in preds)
    gt_beats = sum((e.end_tick - e.start_tick) / 24.0 for e in gts)

    matched_ious: list[float] = []
    exact_hits = 0
    tol2_hits = 0
    start_exact = 0
    start_tol2 = 0
    end_exact = 0
    end_tol2 = 0
    iou_ge_thr = 0

    if n_p > 0 and n_g > 0:
        iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
        for i, pe in enumerate(preds):
            for j, ge in enumerate(gts):
                if pe.kind != ge.kind:
                    continue
                iou_mat[i, j] = _interval_iou(pe.start_tick, pe.end_tick, ge.start_tick, ge.end_tick)
        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        for i, j in zip(row_ind, col_ind):
            iou = float(iou_mat[i, j])
            if iou <= 0.0:
                continue
            matched_ious.append(iou)
            pe, ge = preds[i], gts[j]
            ds = abs(pe.start_tick - ge.start_tick)
            de = abs(pe.end_tick - ge.end_tick)
            if iou >= iou_threshold:
                iou_ge_thr += 1
            if ds == 0:
                start_exact += 1
            if ds <= 2:
                start_tol2 += 1
            if de == 0:
                end_exact += 1
            if de <= 2:
                end_tol2 += 1
            if ds == 0 and de == 0:
                exact_hits += 1
            if ds <= 2 and de <= 2:
                tol2_hits += 1

    def _f1(tp: int) -> tuple[float, float, float]:
        if n_p == 0 and n_g == 0:
            return 1.0, 1.0, 1.0
        prec = tp / n_p if n_p > 0 else 0.0
        rec = tp / n_g if n_g > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    p_ex, r_ex, f1_ex = _f1(exact_hits)
    p_t2, r_t2, f1_t2 = _f1(tol2_hits)
    p_iou, r_iou, f1_iou = _f1(iou_ge_thr)

    pred_lens = [(e.end_tick - e.start_tick) / 24.0 for e in preds]
    gt_lens = [(e.end_tick - e.start_tick) / 24.0 for e in gts]
    return {
        "pred_count": n_p,
        "gt_count": n_g,
        "pred_beats": pred_beats,
        "gt_beats": gt_beats,
        "matched_nonzero": len(matched_ious),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "iou_hits": iou_ge_thr,
        "iou_prec": p_iou,
        "iou_rec": r_iou,
        "iou_f1": f1_iou,
        "exact_hits": exact_hits,
        "exact_prec": p_ex,
        "exact_rec": r_ex,
        "exact_f1": f1_ex,
        "tol2_hits": tol2_hits,
        "tol2_prec": p_t2,
        "tol2_rec": r_t2,
        "tol2_f1": f1_t2,
        "start_exact_hits": start_exact,
        "start_tol2_hits": start_tol2,
        "end_exact_hits": end_exact,
        "end_tol2_hits": end_tol2,
        "missed": n_g - iou_ge_thr,
        "false_positive": n_p - iou_ge_thr,
        "pred_mean_beats": float(np.mean(pred_lens)) if pred_lens else 0.0,
        "gt_mean_beats": float(np.mean(gt_lens)) if gt_lens else 0.0,
        "pred_hold_1p5_count": sum(1 for e in preds if e.kind == "hold" and (e.end_tick - e.start_tick) == 36),
        "gt_hold_1p5_count": sum(1 for e in gts if e.kind == "hold" and (e.end_tick - e.start_tick) == 36),
    }


def evaluate_plan_against_gt(
    pred_plan: SongSustainPlan,
    gt_plan: SongSustainPlan,
    orig_hard: np.ndarray,
    *,
    arc_only: bool = False,
) -> dict[str, Any]:
    """Comprehensive whole-song evaluation of a predicted SongSustainPlan against Ground Truth."""
    eff_gt = gt_plan.arc_only() if arc_only else gt_plan
    n = eff_gt.num_ticks
    if pred_plan.num_ticks != n:
        raise ValueError("pred_plan and gt_plan tick counts differ")

    pv = pred_plan.window(0, n)
    gv = eff_gt.window(0, n)
    valid = gv.valid
    oh = np.asarray(orig_hard[:n], dtype=bool)

    # Occupancy confusion matrices (3x3: rows=gt 0/1/2, cols=pred 0/1/2)
    def _conf3(gt_arr: np.ndarray, pr_arr: np.ndarray) -> list[list[int]]:
        mat = np.zeros((3, 3), dtype=np.int64)
        g_v = np.clip(gt_arr[valid], 0, 2)
        p_v = np.clip(pr_arr[valid], 0, 2)
        for gv_i in (0, 1, 2):
            gm = g_v == gv_i
            for pv_i in (0, 1, 2):
                mat[gv_i, pv_i] = int((gm & (p_v == pv_i)).sum())
        return mat.tolist()

    occ_gt_tot = gv.A_arc + gv.A_hold
    occ_pr_tot = pv.A_arc + pv.A_hold
    occ_conf_tot = _conf3(occ_gt_tot, occ_pr_tot)
    occ_conf_arc = _conf3(gv.A_arc, pv.A_arc)
    occ_conf_hold = _conf3(gv.A_hold, pv.A_hold)

    # Combination counts on predicted and ground-truth plans
    def _combo_stats(view, events):
        double_arc = int(((view.A_arc == 2) & valid).sum())
        double_hold = int(((view.A_hold == 2) & valid).sum())
        arc_hold = int(((view.A_arc == 1) & (view.A_hold == 1) & valid).sum())
        handoff = int((((view.S_arc + view.S_hold) > 0) & ((view.E_arc + view.E_hold) > 0) & valid).sum())
        by_start: dict[int, list[PlannedSustain]] = {}
        for e in events:
            by_start.setdefault(e.start_tick, []).append(e)
        staggered = sum(
            1 for evs in by_start.values() if len(evs) == 2 and evs[0].end_tick != evs[1].end_tick
        )
        return {
            "double_arc_beats": double_arc / 24.0,
            "double_hold_beats": double_hold / 24.0,
            "arc_hold_beats": arc_hold / 24.0,
            "handoff_ticks": handoff,
            "staggered_pairs": staggered,
        }

    # Onset refinement evaluation (using gt_plan's regions when comparing P1, or pred_plan's own span for outside fidelity)
    pred_in_span = np.zeros(n, dtype=bool)
    for e in pred_plan.events:
        pred_in_span[e.start_tick : e.end_tick + 1] = True
    outside_diff = int(((~pred_in_span) & valid & (pv.other_onset != oh)).sum())

    # Evaluate other_onset accuracy partitioned by GT sustain regions
    gt_in_span = np.zeros(n, dtype=bool)
    for e in eff_gt.events:
        gt_in_span[e.start_tick : e.end_tick + 1] = True
    region_masks = {
        "outside": (~gt_in_span) & valid,
        "solo_arc": gt_in_span & (gv.A_arc == 1) & (gv.A_hold == 0) & valid,
        "solo_hold": gt_in_span & (gv.A_hold == 1) & (gv.A_arc == 0) & valid,
        "boundary_free": gt_in_span & (occ_gt_tot == 0) & valid,
        "double_occ": (occ_gt_tot >= 2) & valid,
    }
    refine_by_region: dict[str, dict[str, int]] = {}
    for rname, rmask in region_masks.items():
        pr_o = pv.other_onset & rmask
        gt_o = gv.other_onset & rmask
        orig_o = oh & rmask
        refine_by_region[rname] = {
            "ticks": int(rmask.sum()),
            "tp": int((pr_o & gt_o).sum()),
            "fp": int((pr_o & ~gt_o).sum()),
            "fn": int((~pr_o & gt_o).sum()),
            "orig_tp": int((orig_o & gt_o).sum()),
            "orig_fp": int((orig_o & ~gt_o).sum()),
            "orig_fn": int((~orig_o & gt_o).sum()),
            "added_vs_orig": int((pr_o & ~orig_o).sum()),
            "removed_vs_orig": int((~pr_o & orig_o).sum()),
        }

    return {
        "all": match_sustain_intervals(pred_plan.events, eff_gt.events, kind=None),
        "arc": match_sustain_intervals(pred_plan.events, eff_gt.events, kind="arc"),
        "hold": match_sustain_intervals(pred_plan.events, eff_gt.events, kind="hold"),
        "gt_is_empty": len(eff_gt.events) == 0,
        "pred_is_empty": len(pred_plan.events) == 0,
        "occ_conf_total": occ_conf_tot,
        "occ_conf_arc": occ_conf_arc,
        "occ_conf_hold": occ_conf_hold,
        "pred_combos": _combo_stats(pv, pred_plan.events),
        "gt_combos": _combo_stats(gv, eff_gt.events),
        "outside_rhythm_diff": outside_diff,
        "refine_by_region": refine_by_region,
    }
