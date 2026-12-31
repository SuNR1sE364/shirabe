"""Stage 4 constrained decoding state machine & real-time LogitsProcessor.

Enforces three orthogonal classes of constraints during autoregressive window decoding:
1. Grammar legality (ARC_START -> X -> Y, ARC_MOVE -> EASE -> X -> Y, ARCTAP -> X -> Y,
   strictly increasing POS_p within each BAR, no stray arguments or empty POS blocks).
2. Exact window bar counting (exactly `expected_bars` BAR tokens per window, EOS only
   after all expected bars are emitted, plus step-budget protection against truncation).
3. Physical & Arcade Alpha AdeFaultDetector legality (no TapTooNear < 25ms, no TileTap,
   no TileTapHold, no TileHold, no ShortHold, no TileArc, no zero-length stationary
   ShortArc, no TileArcTap < 0.055, and real-time active hand limit <= max_hands).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
import torch

from .aff_parser import easing_factors
from .arc_combo import export_hold, f32
from .beat_grid import BeatGrid
from .dataset import CarryState, WindowVocab
from .sustain_guard import SustainGuard
from .sustain_plan import SongSustainPlan
from .validator import (
    ARC_COLOR_SWITCH_MS,
    ARC_COLOR_SWITCH_RADIUS,
    ARC_GROUND_HALF_WIDTH,
    ARC_GROUND_MAX_Y,
    ARCTAP_ON_ARC_RADIUS,
    DUAL_ARC_ROTATION_MIN_DIST,
    MAX_DUAL_ARC_ROTATION_DEG,
    MAX_PLAYABLE_Y,
    arc_density_fault,
    arc_ground_conflict,
    MAX_SAME_TICK_ZERO_ARCS,
    MIN_ARCTAP_DIST,
    SINGLE_HAND_FAST_MAX_DT_MS,
    SINGLE_HAND_FAST_MS,
    SINGLE_HAND_FAST_SPAN_MS,
    SINGLE_HAND_SPAN_DIST,
    SINGLE_HAND_STEP_DIST,
    TAP_TOO_NEAR_MS,
    ground_conflict,
    is_single_hand_fast_time_window,
    is_single_hand_fast_triplet,
    lane_to_arc_x,
    prune_arc_history,
    segment_hits_ground_box,
)


def _point_to_seg_dist2_for_y(
    x_val: float | np.ndarray,
    y_vals: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> np.ndarray:
    """Squared Euclidean distance from points (x_val, y_vals) to segment [(x1, y1), (x2, y2)]."""
    dx = x2 - x1
    dy = y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-12:
        return (x_val - x1) ** 2 + (y_vals - y1) ** 2
    t = ((x_val - x1) * dx + (y_vals - y1) * dy) / seg_len2
    t = np.clip(t, 0.0, 1.0)
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return (x_val - proj_x) ** 2 + (y_vals - proj_y) ** 2


def _point_to_var_end_seg_dist2(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float | np.ndarray,
    y2_vals: np.ndarray,
) -> np.ndarray:
    """Squared distance from fixed point (px, py) to segments [(x1, y1), (x2, y2)] for each y2 in y2_vals."""
    dx = x2 - x1
    dy = y2_vals - y1
    seg_len2 = dx * dx + dy * dy
    safe_len2 = np.where(seg_len2 > 1e-12, seg_len2, 1.0)
    t = np.where(seg_len2 > 1e-12, ((px - x1) * dx + (py - y1) * dy) / safe_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return (px - proj_x) ** 2 + (py - proj_y) ** 2


def _var_end_seg_hits_ground_box(
    x1: float,
    y1: float,
    x2: float | np.ndarray,
    y2_vals: np.ndarray,
    lane: int,
    *,
    half_width: float = ARC_GROUND_HALF_WIDTH,
    max_y: float = ARC_GROUND_MAX_Y,
) -> np.ndarray:
    """Boolean mask over y2_vals where segment [(x1, y1), (x2, y2)] hits lane's low-Y box."""
    lx = lane_to_arc_x(lane)
    x_lo = lx - half_width - 1e-9
    x_hi = lx + half_width + 1e-9
    y_hi = max_y + 1e-9
    dx = x2 - x1
    vertical = np.abs(dx) <= 1e-12
    safe_dx = np.where(vertical, 1.0, dx)
    t1, t2 = (x_lo - x1) / safe_dx, (x_hi - x1) / safe_dx
    u_lo = np.where(vertical, 0.0, np.maximum(0.0, np.minimum(t1, t2)))
    u_hi = np.where(vertical, 1.0, np.minimum(1.0, np.maximum(t1, t2)))
    intersects = np.where(vertical, x_lo <= x1 <= x_hi, u_lo <= u_hi)
    y_a = y1 + (y2_vals - y1) * u_lo
    y_b = y1 + (y2_vals - y1) * u_hi
    return intersects & (np.minimum(y_a, y_b) <= y_hi)


@dataclass(frozen=True)
class DecodingConstraintsConfig:
    """Configuration switches for constrained autoregressive decoding."""

    enforce_bar_count: bool = True
    enforce_syntax: bool = True  # Only disables masking when all three switches are False
    enforce_physics: bool = True
    max_hands: int | None = 2  # None disables hand limit; set 4 for --allow-multifinger
    tap_too_near_ms: int = TAP_TOO_NEAR_MS
    min_arctap_dist: float = MIN_ARCTAP_DIST  # 0.45: matches validator CloseArcTapFault
    arc_color_switch_ms: int = ARC_COLOR_SWITCH_MS  # 100ms guard against mid-arc color switch
    arc_color_switch_radius: float = ARC_COLOR_SWITCH_RADIUS  # 0.25
    arctap_on_arc_radius: float = ARCTAP_ON_ARC_RADIUS  # 0.35: blocks ArcTap on interior of active playable arc
    arc_ground_half_width: float = ARC_GROUND_HALF_WIDTH  # 0.25: lane half-width for low-Arc ground exclusion
    arc_ground_max_y: float = ARC_GROUND_MAX_Y  # 0.45: blocks low-altitude Arc over ground Tap/Hold
    single_hand_fast_ms: int = SINGLE_HAND_FAST_MS  # 90ms: blocks active Arc/Hold + >=3 fast notes (0 disables)
    single_hand_fast_span_ms: int = SINGLE_HAND_FAST_SPAN_MS  # 180ms mixed-subdivision 3-note span
    single_hand_fast_max_dt_ms: int = SINGLE_HAND_FAST_MAX_DT_MS  # 105ms max step inside mixed-subdivision span
    single_hand_step_dist: float | None = SINGLE_HAND_STEP_DIST
    single_hand_span_dist: float | None = SINGLE_HAND_SPAN_DIST
    max_same_tick_arc_moves: int = MAX_SAME_TICK_ZERO_ARCS
    max_dual_arc_rotation_deg: float | None = MAX_DUAL_ARC_ROTATION_DEG
    block_short_curved_arcs: bool = True
    close_open_on_final_window: bool = True
    min_chart_ms: int | None = 0  # Hard lower bound in chart ms (blocks negative timestamps / pre-audio notes)
    max_chart_ms: int | None = None  # Hard upper bound in chart ms (blocks notes beyond audible end)
    max_y: float | None = MAX_PLAYABLE_Y


@dataclass
class DualArcRotationState:
    """Synchronized cumulative relative rotation angle of active blue+red dual arcs."""

    last_angle: float | None = None
    min_angle: float = 0.0
    max_angle: float = 0.0
    synced_ms: int = -10**9
    overlap_start_ms: int = -10**9

    def copy(self) -> "DualArcRotationState":
        return DualArcRotationState(
            last_angle=self.last_angle,
            min_angle=self.min_angle,
            max_angle=self.max_angle,
            synced_ms=self.synced_ms,
            overlap_start_ms=self.overlap_start_ms,
        )


@dataclass
class ActiveArcInfo:
    """State of a currently active playable arc of one color."""

    last_ms: int
    x_bin: int
    y_bin: int
    has_moved: bool = False
    same_tick_moves: int = 0
    start_ms: int = -10**9  # Chain start ms (carry-in arcs stay < any cur_ms)
    last_tick: int = -10**9
    recent_segs: list[tuple[int, int, float, float, float, float, str]] = field(default_factory=list)
    mid_arctaps: list[tuple[int, float, float]] = field(default_factory=list)
    mid_ground_taps: list[tuple[int, int]] = field(default_factory=list)  # (time_ms, lane)
    mid_closed_holds: list[tuple[int, int, int]] = field(default_factory=list)  # (start_ms, end_ms, lane)

    def copy(self) -> "ActiveArcInfo":
        return ActiveArcInfo(
            last_ms=self.last_ms,
            x_bin=self.x_bin,
            y_bin=self.y_bin,
            has_moved=self.has_moved,
            same_tick_moves=self.same_tick_moves,
            start_ms=self.start_ms,
            last_tick=self.last_tick,
            recent_segs=list(self.recent_segs),
            mid_arctaps=list(self.mid_arctaps),
            mid_ground_taps=list(self.mid_ground_taps),
            mid_closed_holds=list(self.mid_closed_holds),
        )


@dataclass
class ChartPhysicsState:
    """Cross-window continuous physical state (holds, arcs, and recent lane timestamps)."""

    active_holds: dict[int, int] = field(default_factory=dict)  # lane -> start_ms
    last_hold_end_ms: dict[int, int] = field(
        default_factory=lambda: {1: -10**9, 2: -10**9, 3: -10**9, 4: -10**9}
    )
    last_tap_ms: dict[int, int] = field(
        default_factory=lambda: {1: -10**9, 2: -10**9, 3: -10**9, 4: -10**9}
    )
    active_arcs: dict[int, ActiveArcInfo] = field(default_factory=dict)  # color -> ActiveArcInfo
    recent_arctaps: list[tuple[int, float, float]] = field(default_factory=list)  # (time_ms, x, y)
    recent_arc_ends: dict[int, list[tuple[int, float, float]]] = field(default_factory=dict)  # color -> [(end_ms, x, y)]
    recent_single_notes: list[tuple[int, float, float, int | None]] = field(default_factory=list)  # (t, x, y, hold_lane)

    sustain_ids: dict[tuple[str, int], str] = field(default_factory=dict)
    arc_history: dict[int, list[tuple[int, int, bool]]] = field(default_factory=dict)
    dual_arc_rot: DualArcRotationState = field(default_factory=DualArcRotationState)
    # When one arc ends at `end_ms` while the opposite arc's `last_ms < end_ms`, keep a snapshot
    # until the opposite arc advances past `end_ms` so its closing overlap segment stays <= 360 deg.
    last_dual_arc_end: tuple[int, int, DualArcRotationState] | None = None
    pending_ended_arc_rot: tuple[int, ActiveArcInfo, int, DualArcRotationState] | None = None

    def copy(self) -> "ChartPhysicsState":
        last = self.last_dual_arc_end
        pend = self.pending_ended_arc_rot
        return ChartPhysicsState(
            active_holds=dict(self.active_holds),
            sustain_ids=dict(self.sustain_ids),
            arc_history={k: v.copy() for k, v in self.arc_history.items()},
            dual_arc_rot=self.dual_arc_rot.copy(),
            last_dual_arc_end=(last[0], last[1], last[2].copy()) if last else None,
            pending_ended_arc_rot=(
                (pend[0], pend[1].copy(), pend[2], pend[3].copy()) if pend is not None else None
            ),
            last_hold_end_ms=dict(self.last_hold_end_ms),
            last_tap_ms=dict(self.last_tap_ms),
            active_arcs={c: info.copy() for c, info in self.active_arcs.items()},
            recent_arctaps=list(self.recent_arctaps),
            recent_arc_ends={c: list(v) for c, v in self.recent_arc_ends.items()},
            recent_single_notes=list(self.recent_single_notes),
        )

    def to_carry_state(self, tables: "ConstraintVocabTables") -> CarryState:
        """Convert active holds/arcs into WindowVocab's CarryState for the next window prefix."""
        holds = tuple(sorted(self.active_holds.keys()))
        arcs = tuple(
            (c, int(tables.x_bin_to_tid[info.x_bin]), int(tables.y_bin_to_tid[info.y_bin]))
            for c, info in sorted(self.active_arcs.items())
        )
        return CarryState(active_holds=holds, active_arcs=arcs)


class ConstraintVocabTables:
    """Precomputed token-ID lookup arrays for fast per-step mask construction."""

    def __init__(self, vocab: WindowVocab):
        self.vocab = vocab
        self.has_struct_tokens = vocab.has_struct_tokens
        self.struct_ids = vocab.struct_ids
        self.struct_id_to_index = vocab.struct_id_to_index
        self.struct_index_to_id = vocab.struct_index_to_id
        self.struct_loc_ids = vocab.struct_loc_ids
        self.struct_new_id = vocab.struct_new_id
        self.struct_echo_far_id = vocab.struct_echo_far_id
        self.struct_echo_var_id = vocab.struct_echo_var_id
        self.echo_min_lag_bars = 16
        self.vocab_size = vocab.vocab_size
        tok = vocab.tokenizer
        self.ticks_per_bar = tok.cfg.ticks_per_bar
        self.num_x_bins = tok.cfg.num_x_bins
        self.num_y_bins = tok.cfg.num_y_bins

        self.bar_id = vocab.bar_id
        self.eos_id = vocab.eos_id
        self.arctap_id = vocab.token_to_id["ARCTAP"]

        self.pos_to_tid = np.array(
            [vocab.token_to_id[f"POS_{p}"] for p in range(self.ticks_per_bar)], dtype=np.int64
        )
        self.tid_to_pos: dict[int, int] = {int(tid): p for p, tid in enumerate(self.pos_to_tid)}

        self.tap_lane_to_tid: dict[int, int] = {
            lane: vocab.token_to_id[f"TAP_{lane}"] for lane in (1, 2, 3, 4)
        }
        self.tid_to_tap_lane: dict[int, int] = {tid: lane for lane, tid in self.tap_lane_to_tid.items()}

        self.hold_start_lane_to_tid: dict[int, int] = {
            lane: vocab.token_to_id[f"HOLD_START_{lane}"] for lane in (1, 2, 3, 4)
        }
        self.tid_to_hold_start_lane: dict[int, int] = {
            tid: lane for lane, tid in self.hold_start_lane_to_tid.items()
        }

        self.hold_end_lane_to_tid: dict[int, int] = {
            lane: vocab.token_to_id[f"HOLD_END_{lane}"] for lane in (1, 2, 3, 4)
        }
        self.tid_to_hold_end_lane: dict[int, int] = {
            tid: lane for lane, tid in self.hold_end_lane_to_tid.items()
        }

        self.arc_start_color_to_tid: dict[int, int] = {
            c: vocab.token_to_id[f"ARC_START_{c}"] for c in (0, 1)
        }
        self.tid_to_arc_start_color: dict[int, int] = {
            tid: c for c, tid in self.arc_start_color_to_tid.items()
        }

        self.arc_move_color_to_tid: dict[int, int] = {
            c: vocab.token_to_id[f"ARC_MOVE_{c}"] for c in (0, 1)
        }
        self.tid_to_arc_move_color: dict[int, int] = {
            tid: c for c, tid in self.arc_move_color_to_tid.items()
        }

        self.arc_end_color_to_tid: dict[int, int] = {
            c: vocab.token_to_id[f"ARC_END_{c}"] for c in (0, 1)
        }
        self.tid_to_arc_end_color: dict[int, int] = {
            tid: c for c, tid in self.arc_end_color_to_tid.items()
        }

        self.ease_tids = np.array(sorted(vocab.ease_ids), dtype=np.int64)
        self.tid_to_ease: dict[int, str] = {
            int(tid): vocab.id_to_token[int(tid)][5:] for tid in self.ease_tids
        }
        self.x_bin_to_tid = np.array(
            [vocab.token_to_id[f"X_{i}"] for i in range(self.num_x_bins)], dtype=np.int64
        )
        self.y_bin_to_tid = np.array(
            [vocab.token_to_id[f"Y_{i}"] for i in range(self.num_y_bins)], dtype=np.int64
        )
        self.tid_to_x_bin: dict[int, int] = {int(tid): i for i, tid in enumerate(self.x_bin_to_tid)}
        self.tid_to_y_bin: dict[int, int] = {int(tid): i for i, tid in enumerate(self.y_bin_to_tid)}

        self.x_bin_values = np.array(
            [tok.dequantize_x(i) for i in range(self.num_x_bins)], dtype=np.float64
        )
        self.y_bin_values = np.array(
            [tok.dequantize_y(i) for i in range(self.num_y_bins)], dtype=np.float64
        )
        # Exact .2f exported AFF coordinates (preserves mirror symmetry around 0.50)
        self.x_aff_values = np.array(
            [float(f"{v:.2f}") for v in self.x_bin_values], dtype=np.float64
        )
        self.y_aff_values = np.array(
            [float(f"{v:.2f}") for v in self.y_bin_values], dtype=np.float64
        )

        self.ground_blocked = {
            lane: np.array([[ground_conflict(lane, x, y) for y in self.y_aff_values]
                            for x in self.x_aff_values], dtype=bool)
            for lane in range(1, 5)
        }

        # Reusable static boolean masks
        self.ease_mask = np.zeros(self.vocab_size, dtype=bool)
        self.ease_mask[self.ease_tids] = True

        self.straight_ease_mask = np.zeros(self.vocab_size, dtype=bool)
        s_tid = vocab.token_to_id.get("EASE_s")
        if s_tid is not None:
            self.straight_ease_mask[int(s_tid)] = True
        else:
            self.straight_ease_mask[:] = self.ease_mask

        self.all_x_mask = np.zeros(self.vocab_size, dtype=bool)
        self.all_x_mask[self.x_bin_to_tid] = True

        self.all_y_mask = np.zeros(self.vocab_size, dtype=bool)
        self.all_y_mask[self.y_bin_to_tid] = True


class WindowConstraintState:
    """Per-sample finite-state machine enforcing syntax, bar count, and physics in one window."""

    def __init__(
        self,
        tables: ConstraintVocabTables,
        grid: BeatGrid,
        start_bar: int,
        expected_bars: int,
        tick_shift: int = 0,
        is_last_window: bool = False,
        initial_physics: ChartPhysicsState | None = None,
        cfg: DecodingConstraintsConfig | None = None,
        min_chart_ms: int | None = None,
        max_chart_ms: int | None = None,
        precomputed_tick_ms: np.ndarray | None = None,
        precomputed_next_window_ms: int | None = None,
        sustain_plan: SongSustainPlan | None = None,
        use_role_head: bool = False,
        echo_min_lag_bars: int | None = None,
        force_struct_id: int | None = None,
    ):
        if expected_bars <= 0:
            raise ValueError(f"expected_bars must be positive, got {expected_bars}")
        self.tables = tables
        self.echo_min_lag_bars = tables.echo_min_lag_bars if echo_min_lag_bars is None else echo_min_lag_bars
        self.force_struct_id = force_struct_id
        self.struct_history: list[int] = []
        if force_struct_id is not None and force_struct_id not in tables.struct_ids:
            raise ValueError(f"Invalid force_struct_id: {force_struct_id}")
        self.grid = grid
        self.start_bar = int(start_bar)
        self.expected_bars = int(expected_bars)
        self.tick_shift = int(tick_shift)
        self.is_last_window = bool(is_last_window)
        self.cfg = cfg or DecodingConstraintsConfig()
        eff_min_ms = min_chart_ms if min_chart_ms is not None else self.cfg.min_chart_ms
        eff_max_ms = max_chart_ms if max_chart_ms is not None else self.cfg.max_chart_ms
        self.min_chart_ms: int | None = int(eff_min_ms) if eff_min_ms is not None else None
        self.max_chart_ms: int | None = int(eff_max_ms) if eff_max_ms is not None else None
        self.physics: ChartPhysicsState = (
            initial_physics.copy() if initial_physics is not None else ChartPhysicsState()
        )

        # Grammar sub-state
        self.expect: str = "NEED_BAR"
        self.pending_color: int = 0
        self.pending_x_bin: int = 0
        self.pending_ease: str = "s"
        self._pending_arc_move_relaxed: bool = False
        self._pending_xy: np.ndarray | None = None
        self._xy_relaxation: tuple[bool, bool] | None = None
        self._pending_arc_rot_relaxed: bool = False
        self.arc_move_relaxed_count = 0

        # Bar & tick tracking
        self.bars_emitted: int = 0
        self.last_pos: int = -1
        self.events_at_cur_pos: int = 0

        # Current-tick instantaneous event counters
        self.cur_tick_taps: int = 0
        self.cur_tick_tap_lanes: set[int] = set()
        self.cur_tick_arctaps: list[tuple[float, float]] = []
        self.cur_tick_arc_started: set[int] = set()
        self.cur_tick_arc_starts: dict[int, tuple[float, float]] = {}
        self.cur_tick_arc_moved: set[int] = set()
        self.cur_tick_arc_ends: dict[int, ActiveArcInfo] = {}
        self.cur_tick_arc_snap_segs: dict[int, list[tuple[float, float, float, float]]] = {}

        # Explicit budget, closure, and per-bar token consumption diagnostics
        self.steps_limit_initial: int | None = None
        self.steps_taken: int = 0
        self.forced_budget_close: bool = False
        self.forced_budget_bar_flush: bool = False
        self.forced_budget_eos: bool = False
        self.forced_final_bar_close: bool = False
        self.first_close_guard: dict[str, int | str] | None = None
        self.budget_exhausted_bar: int | None = None
        self.truncation_reasons: list[str] = []
        self.per_bar_token_counts: list[int] = [0] * self.expected_bars
        self._pending_mask_reasons: tuple[str, ...] = ()
        self._pending_mask_bar: int | None = None

        # Precompute exact millisecond timestamp for every (bar_in_window, pos) in this window
        tpb = tables.ticks_per_bar
        tok = tables.vocab.tokenizer
        if precomputed_tick_ms is not None:
            self._tick_ms_table = precomputed_tick_ms
        else:
            ticks = np.arange(self.expected_bars * tpb) + self.start_bar * tpb
            beats = (ticks - self.tick_shift) / tok.cfg.ticks_per_beat
            self._tick_ms_table = np.rint(grid.beats_to_ms_array(beats)).astype(np.int64).reshape(-1, tpb)
        if precomputed_next_window_ms is not None:
            self._next_window_first_tick_ms = int(precomputed_next_window_ms)
        else:
            self._next_window_first_tick_ms = tok._tick_to_ms(
                grid, (self.start_bar + self.expected_bars) * tpb, self.tick_shift
            )

        self.sustain = (
            SustainGuard(
                self,
                sustain_plan,
                use_role_head=use_role_head,
            )
            if sustain_plan is not None
            else None
        )

        # Precompute [min_valid_pos, max_valid_pos] within each bar respecting [min_chart_ms, max_chart_ms]
        # (-1 if bar has zero legal ticks within bounds)
        self._bar_min_valid_pos = np.full(self.expected_bars, 0, dtype=np.int64)
        self._bar_max_valid_pos = np.full(self.expected_bars, tpb - 1, dtype=np.int64)
        if self.min_chart_ms is not None or self.max_chart_ms is not None:
            for b in range(self.expected_bars):
                row = self._tick_ms_table[b]
                ok = np.ones(tpb, dtype=bool)
                if self.min_chart_ms is not None:
                    ok &= row >= self.min_chart_ms
                if self.max_chart_ms is not None:
                    ok &= row <= self.max_chart_ms
                valid_ps = np.nonzero(ok)[0]
                if len(valid_ps) > 0:
                    self._bar_min_valid_pos[b] = int(valid_ps[0])
                    self._bar_max_valid_pos[b] = int(valid_ps[-1])
                else:
                    self._bar_min_valid_pos[b] = -1
                    self._bar_max_valid_pos[b] = -1

        # Final valid (tick, ms) across the window for O(1) end-of-song arc_density_fault closure feasibility
        self._final_valid_tick: int = -1
        self._final_valid_ms: int = -10**9
        for bi in range(self.expected_bars - 1, -1, -1):
            mp = int(self._bar_max_valid_pos[bi])
            if mp >= 0:
                self._final_valid_tick = (self.start_bar + bi) * tpb + mp
                self._final_valid_ms = int(self._tick_ms_table[bi, mp])
                break

    @property
    def finished(self) -> bool:
        return self.expect == "FINISHED"

    def _cur_tick(self):
        return (self.start_bar + self.bars_emitted - 1)*96 + self.last_pos

    def _cur_ms(self) -> int:
        if self.bars_emitted <= 0 or self.last_pos < 0:
            return -10**9
        b_idx = min(self.bars_emitted - 1, self.expected_bars - 1)
        return int(self._tick_ms_table[b_idx, self.last_pos])

    def _active_hands_now(self) -> int:
        return (
            len(self.physics.active_holds)
            + len(self.physics.active_arcs)
            + self.cur_tick_taps
            + len(self.cur_tick_arctaps)
        )

    def _reset_cur_pos_state(self) -> None:
        self.events_at_cur_pos = 0
        self.cur_tick_taps = 0
        self.cur_tick_tap_lanes.clear()
        self.cur_tick_arctaps.clear()
        self.cur_tick_arc_started.clear()
        self.cur_tick_arc_starts.clear()
        self.cur_tick_arc_moved.clear()
        self.cur_tick_arc_ends.clear()
        self.cur_tick_arc_snap_segs.clear()

    def _record_single_note(self, cur_ms: int, x: float, y: float, hold_lane: int | None = None) -> None:
        keep_span = max(int(self.cfg.single_hand_fast_span_ms), 2 * int(self.cfg.single_hand_fast_ms), 200)
        self.physics.recent_single_notes = [
            rec for rec in self.physics.recent_single_notes if (cur_ms - rec[0]) <= keep_span
        ]
        self.physics.recent_single_notes.append((cur_ms, x, y, hold_lane))

    def extract_sustain_fast_pair(
        self,
        start_ms: int,
        target_ms: int,
        *,
        exclude_hold_lane: int | None = None,
        extra_note: tuple[int, float, float, int | None] | None = None,
    ) -> tuple[int, float, float, int, float, float] | None:
        """Return the last two single-hand notes inside [start_ms, target_ms) if target_ms enters a fast triplet window."""
        if not self.cfg.enforce_physics or self.cfg.single_hand_fast_ms <= 0:
            return None
        notes = self.physics.recent_single_notes
        if extra_note is not None:
            notes = [*notes, extra_note]
        if not notes:
            return None
        pts: list[tuple[int, float, float]] = []
        last_t = -10**12
        for t, x, y, hl in notes:
            if t < start_ms or t >= target_ms:
                continue
            if exclude_hold_lane is not None and hl == exclude_hold_lane and t == start_ms:
                continue
            if t != last_t:
                pts.append((t, x, y))
                last_t = t
        if len(pts) < 2:
            return None
        (t0, x0, y0), (t1, x1, y1) = pts[-2], pts[-1]
        if not is_single_hand_fast_time_window(
            t1 - t0,
            target_ms - t1,
            fast_ms=int(self.cfg.single_hand_fast_ms),
            span_ms=int(self.cfg.single_hand_fast_span_ms),
            max_dt_ms=int(self.cfg.single_hand_fast_max_dt_ms),
        ):
            return None
        return (t0, x0, y0, t1, x1, y1)

    def _single_hand_fast_pairs(self) -> list[tuple[int, float, float, int, float, float]]:
        """Return active-sustain (t0,x0,y0, t1,x1,y1) pairs whose next note at cur_ms is in the fast window."""
        if (
            not self.cfg.enforce_physics
            or self.cfg.single_hand_fast_ms <= 0
            or (not self.physics.active_arcs and not self.physics.active_holds)
            or not self.physics.recent_single_notes
        ):
            return []
        cur_ms = self._cur_ms()
        pairs: list[tuple[int, float, float, int, float, float]] = []
        for info in self.physics.active_arcs.values():
            pair = self.extract_sustain_fast_pair(info.start_ms, cur_ms)
            if pair is not None:
                pairs.append(pair)
        for h_lane, h_start in self.physics.active_holds.items():
            pair = self.extract_sustain_fast_pair(h_start, cur_ms, exclude_hold_lane=h_lane)
            if pair is not None:
                pairs.append(pair)
        return pairs

    def _violates_single_hand_fast_run(
        self,
        x2: float,
        y2: float,
        pairs: Sequence[tuple[int, float, float, int, float, float]],
    ) -> bool:
        cur_ms = self._cur_ms()
        for t0, x0, y0, t1, x1, y1 in pairs:
            bad, _, _ = is_single_hand_fast_triplet(
                t0, x0, y0, t1, x1, y1, cur_ms, x2, y2,
                fast_ms=int(self.cfg.single_hand_fast_ms),
                span_ms=int(self.cfg.single_hand_fast_span_ms),
                max_dt_ms=int(self.cfg.single_hand_fast_max_dt_ms),
                step_dist_thresh=self.cfg.single_hand_step_dist,
                span_dist_thresh=self.cfg.single_hand_span_dist,
            )
            if bad:
                return True
        return False

    def _has_arctap_spatial_constraints(self) -> bool:
        if not self.cfg.enforce_physics:
            return False
        if self.cfg.max_y is not None:
            return True
        cur_ms = self._cur_ms()
        if self.cur_tick_arctaps:
            return True
        if cur_ms in self.physics.active_holds.values() or any(
            self.physics.last_tap_ms[lane] == cur_ms for lane in range(1, 5)
        ):
            return True
        if self.cfg.arctap_on_arc_radius > 0 and any(
            cur_ms > info.start_ms for info in self.physics.active_arcs.values()
        ):
            return True
        if self._single_hand_fast_pairs():
            return True
        return False

    def _playable_y_bins(self) -> np.ndarray:
        if self.cfg.enforce_physics and self.cfg.max_y is not None:
            return self.tables.y_aff_values <= float(self.cfg.max_y) + 1e-9
        return np.ones(self.tables.num_y_bins, dtype=bool)

    def _coordinate_candidates(self, x_bin: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Broadcast all X candidates against Y for the X decision, or use one row for Y."""
        x = self.tables.x_aff_values
        y_mask = self._playable_y_bins()
        if x_bin is None:
            return np.broadcast_to(y_mask, (len(x), len(y_mask))).copy(), x[:, None]
        return y_mask, x[x_bin]

    def _valid_y_bins_for_arctap(self, x_bin: int | None) -> np.ndarray:
        """Return boolean mask over num_y_bins of Y bins not colliding with cur_tick ArcTaps or active Arc interiors."""
        valid, x_val = self._coordinate_candidates(x_bin)
        if not self.cfg.enforce_physics:
            return valid
        y_vals = self.tables.y_aff_values
        cur_ms = self._cur_ms()
        for lane, blocked in self.tables.ground_blocked.items():
            if self.physics.last_tap_ms[lane] == cur_ms or self.physics.active_holds.get(lane) == cur_ms:
                valid &= ~(blocked if x_bin is None else blocked[x_bin])
        if self.cur_tick_arctaps:
            min_d2 = (float(self.cfg.min_arctap_dist) - 1e-9) ** 2
            for px, py in self.cur_tick_arctaps:
                dx2 = (x_val - px) ** 2
                valid &= (dx2 + (y_vals - py) ** 2) >= min_d2
        if self.cfg.arctap_on_arc_radius > 0 and self.physics.active_arcs:
            rad2 = float(self.cfg.arctap_on_arc_radius) ** 2
            for color, info in self.physics.active_arcs.items():
                if cur_ms <= info.start_ms:
                    continue
                ax = float(self.tables.x_aff_values[info.x_bin])
                ay = float(self.tables.y_aff_values[info.y_bin])
                dx2 = (x_val - ax) ** 2
                valid &= (dx2 + (y_vals - ay) ** 2) >= rad2
                for sx1, sy1, sx2, sy2 in self.cur_tick_arc_snap_segs.get(color, ()):
                    dist2 = _point_to_seg_dist2_for_y(x_val, y_vals, sx1, sy1, sx2, sy2)
                    valid &= dist2 >= rad2
        sh_pairs = self._single_hand_fast_pairs()
        step_dist = self.cfg.single_hand_step_dist
        span_dist = self.cfg.single_hand_span_dist
        if sh_pairs and step_dist is None and span_dist is None:
            valid[:] = False
            return valid
        for _, x0, y0, _, x1, y1 in sh_pairs:
            d01 = math.hypot(x1 - x0, y1 - y0)
            d12 = np.hypot(x_val - x1, y_vals - y1)
            if step_dist is not None:
                valid &= np.maximum(d01, d12) <= step_dist + 1e-9
            if span_dist is not None:
                d02 = np.hypot(x_val - x0, y_vals - y0)
                valid &= np.maximum(np.maximum(d01, d12), d02) <= span_dist + 1e-9
        return valid

    def _can_emit_any_arctap_coord(self) -> bool:
        if (self.cfg.enforce_physics
                and self.cfg.single_hand_step_dist is None and self.cfg.single_hand_span_dist is None
                and self._single_hand_fast_pairs()):
            return False
        if not self._has_arctap_spatial_constraints():
            return True
        for xi in range(self.tables.num_x_bins):
            if self._valid_y_bins_for_arctap(xi).any():
                return True
        return False

    def _inherited_dual_arc_rot_for_start(self, color: int, cur_ms: int) -> DualArcRotationState | None:
        other = self.physics.active_arcs.get(1 - color)
        if other is None:
            return None
        pend = self.physics.pending_ended_arc_rot
        if pend and pend[0] == color and cur_ms <= pend[2] + 5:
            rot = pend[3].copy()
            a0, a1 = (pend[1], other) if color == 0 else (other, pend[1])
            self._advance_dual_arc_rot(rot, a0, a1, end_cap_ms=pend[2])
            return rot
        last = self.physics.last_dual_arc_end
        if last and cur_ms <= last[color] + 5 and other.start_ms <= last[1 - color] + 5:
            return last[2].copy()
        return None

    def _valid_y_bins_for_arc_start(
        self, color: int, x_bin: int | None, *, enforce_rotation: bool = True,
    ) -> np.ndarray:
        valid, x_val = self._coordinate_candidates(x_bin)
        cur_ms = self._cur_ms()
        if enforce_rotation and self.cfg.enforce_physics and (self.cfg.max_dual_arc_rotation_deg or 0) > 0:
            rot = self._inherited_dual_arc_rot_for_start(color, cur_ms)
            if rot is not None and rot.last_angle is not None:
                valid &= self._dual_arc_rotation_allowed_y(
                    color, x_val, self.tables.y_aff_values, cur_ms,
                    other=self.physics.active_arcs[1 - color], rot=rot, end_cap_ms=None, starting=True,
                )
        # Same-color restart within official ConnectArcs bounds (|dt| <= 9ms, |dx| < 0.1, float32(y1)==float32(y2))
        # would merge two distinct arcs into one chain after AFF export.
        end = self.cur_tick_arc_ends.get(color)
        if end is not None:
            if x_bin is None:
                valid[end.x_bin, end.y_bin] = False
            elif x_bin == end.x_bin:
                valid[end.y_bin] = False
        for end_ms, ex, ey in self.physics.recent_arc_ends.get(color, ()):
            if 0 <= (cur_ms - end_ms) <= 9:
                near_x = np.abs(x_val.astype(np.float32).astype(np.float64) - f32(ex)) < 0.1
                valid &= ~(near_x & (np.abs(self.tables.y_aff_values - ey) < 1e-6))
        # Prohibit mid-arc color switch when any opposite-color chain ended recently nearby.
        # recent_arc_ends only records finished chains (ARC_END), so forked arcs branching off
        # an ongoing arc are never affected.
        if self.cfg.enforce_physics and self.cfg.arc_color_switch_radius > 0:
            opp = 1 - color
            r2 = (float(self.cfg.arc_color_switch_radius) + 1e-9) ** 2
            for end_ms, ex, ey in self.physics.recent_arc_ends.get(opp, ()):
                dt = cur_ms - end_ms
                if 0 <= dt <= self.cfg.arc_color_switch_ms:
                    dx2 = (x_val - ex) ** 2
                    valid &= (dx2 + (self.tables.y_aff_values - ey) ** 2) > r2
        # Prohibit low-altitude ARC_START over any active Hold or a 3I +1ms extended Hold still covering cur_ms
        if self.cfg.enforce_physics and self.cfg.arc_ground_half_width > 0:
            hw = float(self.cfg.arc_ground_half_width)
            max_y = float(self.cfg.arc_ground_max_y)
            occ_lanes = set(self.physics.active_holds.keys())
            for lane, he in self.physics.last_hold_end_ms.items():
                if cur_ms < he:
                    occ_lanes.add(lane)
            for h_lane in occ_lanes:
                valid &= (np.abs(x_val - lane_to_arc_x(h_lane)) > hw + 1e-9) | (self.tables.y_aff_values > max_y + 1e-9)
        return valid

    def _valid_y_bins_for_arc_move(
        self,
        color: int,
        x_bin: int | None,
        enforce_arctap_clear: bool = True,
        enforce_rotation: bool = True,
    ) -> np.ndarray:
        """Return boolean mask over num_y_bins for legal ARC_MOVE_{color} Y coordinates."""
        valid, x_val = self._coordinate_candidates(x_bin)
        if color not in self.physics.active_arcs:
            return valid
        info = self.physics.active_arcs[color]
        cur_ms = self._cur_ms()
        # Prevent landing an ARC_MOVE endpoint (e.g. a 0ms head snap) within official ConnectArcs
        # bounds of a recently ended same-color chain, which would steal the following segment
        # onto the previous chain upon AFF export and orphan the new head.
        for end_ms, ex, ey in self.physics.recent_arc_ends.get(color, ()):
            if 0 <= (cur_ms - end_ms) <= 9:
                near_x = np.abs(x_val.astype(np.float32).astype(np.float64) - f32(ex)) < 0.1
                valid &= ~(near_x & (np.abs(self.tables.y_aff_values - ey) < 1e-6))
        if not self.cfg.enforce_physics:
            return valid
        # Prevent degenerate zero-duration stationary arc (ShortArcFault)
        if cur_ms <= info.last_ms:
            if x_bin is None:
                valid[info.x_bin, info.y_bin] = False
            elif x_bin == info.x_bin:
                valid[info.y_bin] = False

        x1 = float(self.tables.x_aff_values[info.x_bin])
        y1 = float(self.tables.y_aff_values[info.y_bin])
        x2 = x_val
        y2_vals = self.tables.y_aff_values

        # Dual-arc cumulative relative rotation guard (<= max_dual_arc_rotation_deg, default 360 deg),
        # applied independently of ArcTap/ground relaxation and covering both timed moves, 0ms snaps,
        # and asynchronous tails overlapping a recently ended opposite-color arc.
        if (
            enforce_rotation
            and self.cfg.max_dual_arc_rotation_deg is not None
            and self.cfg.max_dual_arc_rotation_deg > 0
            and valid.any()
        ):
            if (1 - color) in self.physics.active_arcs:
                valid &= self._dual_arc_rotation_allowed_y(
                    color, x2, y2_vals, cur_ms,
                    other=self.physics.active_arcs[1 - color],
                    rot=self.physics.dual_arc_rot,
                    end_cap_ms=None,
                )
            pend = self.physics.pending_ended_arc_rot
            if valid.any() and pend is not None and pend[0] == (1 - color) and info.last_ms < pend[2]:
                valid &= self._dual_arc_rotation_allowed_y(
                    color, x2, y2_vals, cur_ms,
                    other=pend[1],
                    rot=pend[3],
                    end_cap_ms=pend[2],
                )

        if not enforce_arctap_clear:
            return valid

        if self.cfg.arctap_on_arc_radius > 0:
            rad2 = (float(self.cfg.arctap_on_arc_radius) + 1e-6) ** 2
            # Prevent the interpolated arc segment from passing through already-emitted interior ArcTaps
            if cur_ms > info.last_ms and info.mid_arctaps:
                span = float(cur_ms - info.last_ms)
                for at_t, ax, ay in info.mid_arctaps:
                    if not (info.last_ms < at_t < cur_ms):
                        continue
                    p = (at_t - info.last_ms) / span
                    px, py = easing_factors(self.pending_ease, p)
                    ix = x1 + (x2 - x1) * px
                    dx2 = (ix - ax) ** 2
                    iy = y1 + (y2_vals - y1) * py
                    valid &= (dx2 + (iy - ay) ** 2) >= rad2

            # Reverse-order guard: if an ArcTap was already emitted at cur_ms before ARC_MOVE
            if cur_ms > info.start_ms and self.cur_tick_arctaps:
                for ax, ay in self.cur_tick_arctaps:
                    if cur_ms == info.last_ms:
                        valid &= _point_to_var_end_seg_dist2(ax, ay, x1, y1, x2, y2_vals) >= rad2
                    else:
                        dx2 = (x2 - ax) ** 2
                        valid &= (dx2 + (y2_vals - ay) ** 2) >= rad2

        # Low-altitude Arc vs ground Tap/Hold exclusion (|ax - lane_x| <= hw and y <= max_y)
        if self.cfg.arc_ground_half_width > 0:
            hw = float(self.cfg.arc_ground_half_width)
            max_y = float(self.cfg.arc_ground_max_y)
            # 1. Interior ground Taps emitted strictly inside (info.last_ms, cur_ms)
            if cur_ms > info.last_ms and info.mid_ground_taps:
                span = float(cur_ms - info.last_ms)
                for tap_t, lane in info.mid_ground_taps:
                    if not (info.last_ms < tap_t < cur_ms):
                        continue
                    p = (tap_t - info.last_ms) / span
                    px, py = easing_factors(self.pending_ease, p)
                    ix = x1 + (x2 - x1) * px
                    iy = y1 + (y2_vals - y1) * py
                    valid &= (np.abs(ix - lane_to_arc_x(lane)) > hw + 1e-9) | (iy > max_y + 1e-9)

            # 2. Reverse-order ground Taps emitted at cur_ms before ARC_MOVE (only when cur_ms > start_ms)
            if cur_ms > info.start_ms and self.cur_tick_tap_lanes:
                for lane in self.cur_tick_tap_lanes:
                    if cur_ms == info.last_ms:
                        valid &= ~_var_end_seg_hits_ground_box(
                            x1, y1, x2, y2_vals, lane, half_width=hw, max_y=max_y
                        )
                    else:
                        valid &= (np.abs(x2 - lane_to_arc_x(lane)) > hw + 1e-9) | (y2_vals > max_y + 1e-9)

            # 3. Active Holds and Holds that closed during (info.last_ms, cur_ms]
            hold_spans: list[tuple[int, int, int, bool]] = [
                (h_start, cur_ms, h_lane, True) for h_lane, h_start in self.physics.active_holds.items()
            ]
            hold_spans.extend(
                (hs, he, hl, False) for hs, he, hl in info.mid_closed_holds if he > info.last_ms
            )
            if hold_spans:
                span_ms = cur_ms - info.last_ms
                for h_start, h_end, lane, still_active in hold_spans:
                    if cur_ms == info.last_ms:
                        if still_active or (h_start <= cur_ms < h_end):
                            valid &= ~_var_end_seg_hits_ground_box(
                                x1, y1, x2, y2_vals, lane, half_width=hw, max_y=max_y
                            )
                        continue
                    lo = max(h_start, info.last_ms)
                    hi = min(h_end, cur_ms)
                    if lo > hi or (lo == hi and not still_active):
                        continue
                    lx = lane_to_arc_x(lane)
                    if lo == hi:
                        # Reverse-order HOLD_START at cur_ms
                        valid &= (np.abs(x2 - lx) > hw + 1e-9) | (y2_vals > max_y + 1e-9)
                        continue
                    ov_span = hi - lo
                    n_steps = max(16, min(64, ov_span // 10 + 1))
                    sample_ts = [lo + (ov_span * k) / n_steps for k in range(n_steps)]
                    if still_active or hi < h_end:
                        sample_ts.append(float(hi))
                    elif ov_span > 1:
                        sample_ts.append(float(hi - 1))
                    span_f = float(span_ms)
                    for st in sample_ts:
                        p = (st - info.last_ms) / span_f
                        px, py = easing_factors(self.pending_ease, p)
                        ix = x1 + (x2 - x1) * px
                        iy = y1 + (y2_vals - y1) * py
                        valid &= (np.abs(ix - lx) > hw + 1e-9) | (iy > max_y + 1e-9)
        return valid

    def _eval_active_arc_at(self, info: ActiveArcInfo, t_ms: float) -> tuple[float, float]:
        """Evaluate an active arc's (x, y) at `t_ms` using recent committed segments or current anchor."""
        for s_ms, e_ms, sx1, sy1, sx2, sy2, sease in reversed(info.recent_segs):
            if s_ms <= t_ms <= e_ms:
                if e_ms <= s_ms:
                    return (sx2, sy2)
                px, py = easing_factors(sease, (t_ms - s_ms) / float(e_ms - s_ms))
                return (sx1 + (sx2 - sx1) * px, sy1 + (sy2 - sy1) * py)
        return (
            float(self.tables.x_aff_values[info.x_bin]),
            float(self.tables.y_aff_values[info.y_bin]),
        )

    def _advance_dual_arc_rot(
        self,
        rot: DualArcRotationState,
        a0: ActiveArcInfo,
        a1: ActiveArcInfo,
        *,
        end_cap_ms: int | None = None,
    ) -> None:
        """Advance a DualArcRotationState up to min(a0.last_ms, a1.last_ms, end_cap_ms)."""
        if rot.overlap_start_ms < -10**8:
            rot.overlap_start_ms = max(a0.start_ms, a1.start_ms)
        new_sync = min(a0.last_ms, a1.last_ms)
        if end_cap_ms is not None:
            new_sync = min(new_sync, int(end_cap_ms))
        t_lo = max(rot.overlap_start_ms, rot.synced_ms)
        if new_sync < t_lo:
            return
        ts_set = set()
        if rot.last_angle is None or new_sync != rot.synced_ms:
            ov_lo = rot.overlap_start_ms
            first_g = ov_lo + ((max(0, t_lo - ov_lo) + 19) // 20) * 20
            ts_set = set(range(first_g, new_sync + 1, 20))
            ts_set.add(t_lo)
            ts_set.add(new_sync)
            for seg_arr in (a0.recent_segs, a1.recent_segs):
                for s_ms, e_ms, *_ in seg_arr:
                    if t_lo <= s_ms <= new_sync:
                        ts_set.add(s_ms)
                    if t_lo <= e_ms <= new_sync:
                        ts_set.add(e_ms)
        min_dist = DUAL_ARC_ROTATION_MIN_DIST
        for t in sorted(ts_set):
            p0 = self._eval_active_arc_at(a0, float(t))
            p1 = self._eval_active_arc_at(a1, float(t))
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            if math.hypot(dx, dy) < min_dist:
                continue
            ang = math.atan2(dy, dx)
            if rot.last_angle is None:
                rot.last_angle = rot.min_angle = rot.max_angle = ang
            else:
                d = ang - rot.last_angle
                while d > math.pi:
                    d -= 2.0 * math.pi
                while d < -math.pi:
                    d += 2.0 * math.pi
                rot.last_angle += d
                if rot.last_angle < rot.min_angle:
                    rot.min_angle = rot.last_angle
                if rot.last_angle > rot.max_angle:
                    rot.max_angle = rot.last_angle
        # Always include final anchor pair at new_sync (captures 0ms snaps at new_sync)
        p0_end = (float(self.tables.x_aff_values[a0.x_bin]), float(self.tables.y_aff_values[a0.y_bin]))
        p1_end = (float(self.tables.x_aff_values[a1.x_bin]), float(self.tables.y_aff_values[a1.y_bin]))
        if a0.last_ms == new_sync and a1.last_ms == new_sync:
            dx = p1_end[0] - p0_end[0]
            dy = p1_end[1] - p0_end[1]
            if math.hypot(dx, dy) >= min_dist:
                ang = math.atan2(dy, dx)
                if rot.last_angle is None:
                    rot.last_angle = rot.min_angle = rot.max_angle = ang
                else:
                    d = ang - rot.last_angle
                    while d > math.pi:
                        d -= 2.0 * math.pi
                    while d < -math.pi:
                        d += 2.0 * math.pi
                    rot.last_angle += d
                    if rot.last_angle < rot.min_angle:
                        rot.min_angle = rot.last_angle
                    if rot.last_angle > rot.max_angle:
                        rot.max_angle = rot.last_angle
        rot.synced_ms = new_sync

    def _sync_dual_arc_rotation(self) -> None:
        """Advance persistent dual-arc rotation state up to min(arc0.last_ms, arc1.last_ms)."""
        if 0 not in self.physics.active_arcs or 1 not in self.physics.active_arcs:
            self.physics.dual_arc_rot = DualArcRotationState()
            return
        self._advance_dual_arc_rot(
            self.physics.dual_arc_rot,
            self.physics.active_arcs[0],
            self.physics.active_arcs[1],
        )

    def _dual_arc_rotation_allowed_y(
        self,
        color: int,
        x2: float | np.ndarray,
        y2_vals: np.ndarray,
        cur_ms: int,
        *,
        other: ActiveArcInfo,
        rot: DualArcRotationState,
        end_cap_ms: int | None,
        starting: bool = False,
    ) -> np.ndarray:
        """Vectorized mask over y2_vals rejecting moves (timed or 0ms snap) that push dual-arc rotation > max_deg."""
        shape = np.broadcast_shapes(np.shape(x2), y2_vals.shape)
        # 5 deg lookahead margin accounts for alternating blue/red segment ordering vs synced validation
        max_rad = math.radians(max(1.0, float(self.cfg.max_dual_arc_rotation_deg) - 5.0))
        if rot.last_angle is not None:
            # Never reject non-worsening moves if already in (max_deg - 5, max_deg], preventing unnecessary relaxation
            hard_rad = math.radians(float(self.cfg.max_dual_arc_rotation_deg) - 0.5)
            cur_span = float(rot.max_angle - rot.min_angle)
            if cur_span > max_rad:
                max_rad = min(hard_rad, cur_span + 1e-6)
        min_dist2 = DUAL_ARC_ROTATION_MIN_DIST ** 2

        initialized = rot.last_angle is not None
        cur_ang = np.full(shape, rot.last_angle if initialized else 0.0, dtype=np.float64)
        min_ang = np.full(shape, rot.min_angle if initialized else np.inf, dtype=np.float64)
        max_ang = np.full(shape, rot.max_angle if initialized else -np.inf, dtype=np.float64)
        sign = 1.0 if color == 1 else -1.0  # vector is always P_red - P_blue

        def _step_vec(dx, dy) -> None:
            good = (dx * dx + dy * dy) >= min_dist2
            ang = np.arctan2(dy, dx)
            # Match validator.py / _advance_dual_arc_rot closed [-pi, +pi] wrapping exactly (keeps +pi as +pi, not -pi!)
            raw_d = ang - cur_ang
            delta = (raw_d + math.pi) % (2.0 * math.pi) - math.pi
            delta = np.where((delta == -math.pi) & (raw_d > 0.0), math.pi, delta)
            updated = cur_ang + delta
            if not initialized:
                updated = np.where(min_ang == np.inf, ang, updated)
            np.copyto(cur_ang, updated, where=good)
            np.minimum(min_ang, cur_ang, out=min_ang, where=good)
            np.maximum(max_ang, cur_ang, out=max_ang, where=good)

        if starting:
            if other.last_ms == cur_ms:
                ox, oy = self.tables.x_aff_values[other.x_bin], self.tables.y_aff_values[other.y_bin]
            else:
                ox, oy = self._eval_active_arc_at(other, float(cur_ms))
            _step_vec(sign * (x2 - ox), sign * (y2_vals - oy))
            return (max_ang - min_ang) <= max_rad

        info = self.physics.active_arcs[color]
        overlap_lo = rot.overlap_start_ms if rot.overlap_start_ms > -10**8 else max(info.start_ms, other.start_ms)
        t_lo = max(overlap_lo, rot.synced_ms)
        t_hi = min(cur_ms, end_cap_ms) if end_cap_ms is not None else cur_ms

        x1 = float(self.tables.x_aff_values[info.x_bin])
        y1 = float(self.tables.y_aff_values[info.y_bin])

        if cur_ms > info.last_ms and t_hi > t_lo:
            seg_span = float(max(1, cur_ms - info.last_ms))
            first_g = overlap_lo + ((max(0, t_lo - overlap_lo) + 19) // 20) * 20
            ts_set = set(range(first_g, t_hi + 1, 20))
            ts_set.add(t_lo)
            ts_set.add(t_hi)
            if t_lo <= info.last_ms <= t_hi:
                ts_set.add(info.last_ms)
            for seg_arr in (info.recent_segs, other.recent_segs):
                for s_ms, e_ms, *_ in seg_arr:
                    if t_lo <= s_ms <= t_hi:
                        ts_set.add(s_ms)
                    if t_lo <= e_ms <= t_hi:
                        ts_set.add(e_ms)
            for st in sorted(ts_set):
                ox, oy = self._eval_active_arc_at(other, float(st))
                if st <= info.last_ms:
                    cx, cy = self._eval_active_arc_at(info, float(st))
                    dx = sign * (cx - ox)
                    dy = sign * (cy - oy)
                else:
                    p = (st - info.last_ms) / seg_span
                    px, py = easing_factors(self.pending_ease, p)
                    cx = x1 + (x2 - x1) * px
                    cy_vec = y1 + (y2_vals - y1) * py
                    dx = sign * (cx - ox)
                    dy = sign * (cy_vec - oy)
                _step_vec(dx, dy)
        elif cur_ms == info.last_ms and (end_cap_ms is None or cur_ms <= end_cap_ms):
            # 0ms snap: interpolate straight across snap path at cur_ms
            ox, oy = self._eval_active_arc_at(other, float(cur_ms))
            for u in (0.25, 0.5, 0.75, 1.0):
                cx = x1 + (x2 - x1) * u
                cy_vec = y1 + (y2_vals - y1) * u
                dx = sign * (cx - ox)
                dy = sign * (cy_vec - oy)
                _step_vec(dx, dy)

        return (max_ang - min_ang) <= max_rad

    def _has_ground_arctap_conflict(self, lane: int, cur_ms: int) -> bool:
        return any(
            t == cur_ms and ground_conflict(lane, x, y) for t, x, y in self.physics.recent_arctaps
        )

    def _has_low_arc_ground_conflict(self, lane: int, cur_ms: int, *, include_start: bool) -> bool:
        """Check if any active Arc's current anchor (or cur-tick snap) lies low over `lane`."""
        if self.cfg.arc_ground_half_width <= 0 or not self.physics.active_arcs:
            return False
        hw = float(self.cfg.arc_ground_half_width)
        max_y = float(self.cfg.arc_ground_max_y)
        for color, info in self.physics.active_arcs.items():
            if include_start:
                if cur_ms < info.start_ms:
                    continue
            else:
                if cur_ms <= info.start_ms:
                    continue
            ax = float(self.tables.x_aff_values[info.x_bin])
            ay = float(self.tables.y_aff_values[info.y_bin])
            if arc_ground_conflict(lane, ax, ay, half_width=hw, max_y=max_y):
                return True
            for sx1, sy1, sx2, sy2 in self.cur_tick_arc_snap_segs.get(color, ()):
                if segment_hits_ground_box(sx1, sy1, sx2, sy2, lane, half_width=hw, max_y=max_y):
                    return True
        return False

    def _can_emit_tap(
        self,
        lane: int,
        cur_ms: int,
        sh_pairs: Sequence[tuple[int, float, float, int, float, float]],
    ) -> bool:
        if not self.cfg.enforce_physics:
            return True
        if lane in self.physics.active_holds:
            return False
        if self._has_ground_arctap_conflict(lane, cur_ms):
            return False
        if self._has_low_arc_ground_conflict(lane, cur_ms, include_start=False):
            return False
        # TileTapHoldFault checks s <= tt <= e (inclusive of hold end!)
        if cur_ms <= self.physics.last_hold_end_ms[lane]:
            return False
        # TileTapFault (dt==0) & TapTooNearFault (dt < tap_too_near_ms)
        if (cur_ms - self.physics.last_tap_ms[lane]) < self.cfg.tap_too_near_ms:
            return False
        return not (sh_pairs and self._violates_single_hand_fast_run(lane_to_arc_x(lane), 0.0, sh_pairs))

    def _can_emit_hold_start(
        self,
        lane: int,
        cur_ms: int,
        sh_pairs: Sequence[tuple[int, float, float, int, float, float]],
    ) -> bool:
        if not self.cfg.enforce_physics:
            return True
        if lane in self.physics.active_holds:
            return False
        if self._has_ground_arctap_conflict(lane, cur_ms):
            return False
        if self._has_low_arc_ground_conflict(lane, cur_ms, include_start=True):
            return False
        # TileHoldFault checks start_next <= end_prev (inclusive!)
        if cur_ms <= self.physics.last_hold_end_ms[lane]:
            return False
        # TileTapHoldFault checks s <= tap <= e (cannot start hold on top of tap!)
        if cur_ms <= self.physics.last_tap_ms[lane]:
            return False
        return not (sh_pairs and self._violates_single_hand_fast_run(lane_to_arc_x(lane), 0.0, sh_pairs))

    def free_ground_lanes_at_cur_pos(self, *, for_hold: bool = True) -> tuple[int, ...]:
        """Return physically legal ground lanes (1..4) at the current POS, ignoring budget and hand cap."""
        cur_ms = self._cur_ms()
        sh_pairs = self._single_hand_fast_pairs() if self.cfg.enforce_physics else []
        checker = self._can_emit_hold_start if for_hold else self._can_emit_tap
        return tuple(lane for lane in (1, 2, 3, 4) if checker(lane, cur_ms, sh_pairs))

    def _blocks_arc_end_color_switch(self, color: int, has_future_tick: bool) -> bool:
        if (
            not self.cfg.enforce_physics
            or self.cfg.arc_color_switch_radius <= 0
            or not has_future_tick
            or color not in self.physics.active_arcs
        ):
            return False
        opp_start = self.cur_tick_arc_starts.get(1 - color)
        if opp_start is None:
            return False
        info = self.physics.active_arcs[color]
        ex = float(self.tables.x_aff_values[info.x_bin])
        ey = float(self.tables.y_aff_values[info.y_bin])
        return math.hypot(ex - opp_start[0], ey - opp_start[1]) <= self.cfg.arc_color_switch_radius + 1e-9

    def _window_has_valid_tick_after_window(self) -> bool:
        if self.is_last_window:
            return False
        if self.max_chart_ms is None:
            return True
        return self._next_window_first_tick_ms <= self.max_chart_ms

    @property
    def must_close_before_eos(self) -> bool:
        """True when open holds/arcs cannot legally carry across a window boundary and must close here."""
        return bool(self.cfg.close_open_on_final_window and (not self._window_has_valid_tick_after_window()))

    @property
    def budget_hit(self) -> bool:
        return self.steps_limit_initial is not None and self.steps_taken >= self.steps_limit_initial

    @property
    def has_budget_truncation(self) -> bool:
        return bool(self.forced_budget_bar_flush or self.forced_budget_close or (not self.finished))

    def get_diagnostics(self) -> dict[str, object]:
        """Return structured budget, closure, carry, and per-bar token diagnostics for this window."""
        unclosed_holds = tuple(sorted(self.physics.active_holds.keys()))
        unclosed_arcs = tuple(sorted(self.physics.active_arcs.keys()))
        unmoved_arcs = tuple(
            sorted(c for c, info in self.physics.active_arcs.items() if not info.has_moved)
        )
        reasons = list(self.truncation_reasons)
        if not self.finished and "missing_eos" not in reasons:
            reasons.append("missing_eos")
        if self.must_close_before_eos and (unclosed_holds or unclosed_arcs) and "unclosed_on_final_window" not in reasons:
            reasons.append("unclosed_on_final_window")
        return {
            "is_last_window": self.is_last_window,
            "must_close_before_eos": self.must_close_before_eos,
            "finished": self.finished,
            "bars_emitted": self.bars_emitted,
            "expected_bars": self.expected_bars,
            "steps_taken": self.steps_taken,
            "steps_limit_initial": self.steps_limit_initial,
            "budget_hit": self.budget_hit,
            "forced_budget_close": self.forced_budget_close,
            "forced_budget_bar_flush": self.forced_budget_bar_flush,
            "forced_budget_eos": self.forced_budget_eos,
            "forced_final_bar_close": self.forced_final_bar_close,
            "first_close_guard": self.first_close_guard,
            "arc_move_relaxed_count": self.arc_move_relaxed_count,
            "budget_exhausted_bar": self.budget_exhausted_bar,
            "has_budget_truncation": self.has_budget_truncation,
            "truncation_reasons": tuple(reasons),
            "unclosed_holds": unclosed_holds,
            "unclosed_arcs": unclosed_arcs,
            "unmoved_arcs": unmoved_arcs,
            "per_bar_token_counts": tuple(self.per_bar_token_counts),
        }

    def _add_truncation_reason(self, reason: str, b_idx: int | None = None) -> None:
        if reason not in self.truncation_reasons:
            self.truncation_reasons.append(reason)
        if b_idx is not None and self.budget_exhausted_bar is None:
            if reason in ("budget_forced_closure", "budget_exhausted_bar_flush", "budget_forced_eos"):
                self.budget_exhausted_bar = int(b_idx)

    def _commit_pending_mask_reasons(self) -> None:
        if not self._pending_mask_reasons:
            return
        b_idx = self._pending_mask_bar
        for reason in self._pending_mask_reasons:
            if reason in ("budget_forced_closure", "final_bar_close_guard") and self.first_close_guard is None:
                self.first_close_guard = dict(reason=reason, bar=self.bars_emitted - 1,
                                              last_pos=self.last_pos, token_index=self.steps_taken)
            if reason == "budget_forced_closure":
                self.forced_budget_close = True
                self._add_truncation_reason(reason, b_idx)
            elif reason == "budget_exhausted_bar_flush":
                self.forced_budget_bar_flush = True
                self._add_truncation_reason(reason, b_idx)
            elif reason == "budget_forced_eos":
                self.forced_budget_eos = True
                self._add_truncation_reason(reason, b_idx)
            elif reason == "final_bar_close_guard":
                self.forced_final_bar_close = True
            else:
                self._add_truncation_reason(reason, b_idx)
        self._pending_mask_reasons = ()
        self._pending_mask_bar = None

    def _next_bar_has_valid_tick(self, b_idx: int) -> bool:
        """Return True if at least one tick strictly after bar `b_idx` lies within the song & max_chart_ms."""
        for k in range(b_idx + 1, self.expected_bars):
            if int(self._bar_max_valid_pos[k]) >= 0:
                return True
        return self._window_has_valid_tick_after_window()

    def _has_future_valid_tick_in_song(self, b_idx: int, pos: int) -> bool:
        """Return True if there exists a legal tick strictly later in ms than (b_idx, pos) within bounds."""
        if self._next_bar_has_valid_tick(b_idx):
            return True
        max_p = int(self._bar_max_valid_pos[b_idx])
        if pos < 0:
            return max_p >= 0
        if pos >= max_p:
            return False
        return int(self._tick_ms_table[b_idx, max_p]) > int(self._tick_ms_table[b_idx, pos])

    def _compute_closure_requirements(
        self,
    ) -> tuple[int, int, int, int, bool, int]:
        """Return (n_holds, n_moved_arcs, n_unmoved_arcs, close_event_toks, needs_pos, max_required_ms)."""
        n_open_holds = len(self.physics.active_holds)
        n_unmoved_arcs = len(self.physics.active_arcs.keys() - self.cur_tick_arc_moved)
        n_moved_arcs = len(self.physics.active_arcs) - n_unmoved_arcs
        # Each unmoved arc needs ARC_MOVE(4) + ARC_END(1) = 5; moved arc needs ARC_END(1); hold needs HOLD_END(1)
        close_event_toks = n_open_holds + n_moved_arcs + 5 * n_unmoved_arcs
        if close_event_toks == 0:
            return (0, 0, 0, 0, False, -10**9)

        req_ms_list: list[int] = [int(s_ms) for s_ms in self.physics.active_holds.values()]
        for color, info in self.physics.active_arcs.items():
            if color not in self.cur_tick_arc_moved:
                req_ms_list.append(int(info.last_ms))
        max_required_ms = max(req_ms_list) if req_ms_list else -10**9
        cur_ms = self._cur_ms()
        needs_pos = (self.last_pos < 0) or (req_ms_list and cur_ms <= max_required_ms)
        return (
            n_open_holds,
            n_moved_arcs,
            n_unmoved_arcs,
            close_event_toks,
            bool(needs_pos),
            max_required_ms,
        )

    def _min_tail_for_state(
        self,
        bars_needed: int,
        n_holds: int,
        n_moved_arcs: int,
        n_unmoved_arcs: int,
        needs_pos: bool,
    ) -> int:
        """Minimum remaining steps required from a READY state to emit all closures, remaining BARs, and EOS."""
        base_tail = (bars_needed * self.bar_cost + 1) if self.cfg.enforce_bar_count else 1
        if not self.must_close_before_eos:
            return base_tail
        close_toks = n_holds + n_moved_arcs + 5 * n_unmoved_arcs
        pos_tok = 1 if (close_toks > 0 and needs_pos) else 0
        return base_tail + close_toks + pos_tok

    def _fits_budget(self, steps_remaining: int, tok_cost: int, required_tail: int) -> bool:
        if not self.cfg.enforce_bar_count:
            return (steps_remaining - tok_cost) >= max(1, required_tail)
        return (steps_remaining - tok_cost) >= required_tail

    def probe_allowed_mask(self, steps_remaining: int) -> np.ndarray:
        """Compute an allowed mask without mutating diagnostic or pending-guard fields."""
        saved = (
            self.steps_limit_initial,
            self._pending_mask_reasons,
            self._pending_mask_bar,
            self._pending_arc_move_relaxed,
            self._pending_arc_rot_relaxed,
            self._pending_xy,
            self._xy_relaxation,
        )
        try:
            return self.get_allowed_mask(steps_remaining)
        finally:
            (
                self.steps_limit_initial,
                self._pending_mask_reasons,
                self._pending_mask_bar,
                self._pending_arc_move_relaxed,
                self._pending_arc_rot_relaxed,
                self._pending_xy,
                self._xy_relaxation,
            ) = saved

    def _mask_continuation(self) -> np.ndarray:
        """Compute legal next-token mask for mandatory multi-token argument continuations."""
        tb = self.tables
        if self.expect == "ARC_MOVE_EASE":
            if (
                self.cfg.enforce_physics
                and self.cfg.block_short_curved_arcs
                and self.pending_color in self.physics.active_arcs
            ):
                info = self.physics.active_arcs[self.pending_color]
                dt_ms = self._cur_ms() - info.last_ms
                dt_ticks = self._cur_tick() - info.last_tick
                if dt_ms > 0 and (dt_ms < 75 or dt_ticks < 6):
                    return tb.straight_ease_mask.copy()
            return tb.ease_mask.copy()

        if self.expect == "ARC_START_X":
            mask = np.zeros(tb.vocab_size, dtype=bool)
            for rotation in (True, False):
                self._pending_xy = self._valid_y_bins_for_arc_start(
                    self.pending_color, None, enforce_rotation=rotation,
                )
                mask[tb.x_bin_to_tid] = self._pending_xy.any(axis=1)
                if mask.any():
                    self._pending_arc_rot_relaxed = not rotation
                    self._xy_relaxation = (False, not rotation)
                    return mask
            raise ValueError(f"No legal ArcStart X coordinate: {self.get_diagnostics()}")

        if self.expect == "ARC_START_Y":
            relaxed = self._pending_arc_rot_relaxed
            if self._pending_xy is not None and self._xy_relaxation == (False, relaxed):
                valid_y = self._pending_xy[self.pending_x_bin]
            else:
                valid_y = self._valid_y_bins_for_arc_start(
                    self.pending_color, self.pending_x_bin, enforce_rotation=not relaxed,
                )
            if not valid_y.any() and not relaxed:
                valid_y = self._valid_y_bins_for_arc_start(
                    self.pending_color, self.pending_x_bin, enforce_rotation=False,
                )
                self._pending_arc_rot_relaxed = True
            if not valid_y.any():
                raise ValueError("No legal ArcStart Y coordinate")
            mask = np.zeros(tb.vocab_size, dtype=bool)
            mask[tb.y_bin_to_tid[valid_y]] = True
            return mask

        if self.expect == "ARC_MOVE_X":
            self._pending_arc_move_relaxed = False
            self._pending_arc_rot_relaxed = False
            mask = np.zeros(tb.vocab_size, dtype=bool)
            # Selecting X changes no physics. Retain the grid at the accepted
            # relaxation level so Y need not replay the entire rotation history.
            for clear, rotation in ((True, True), (False, True), (False, False)):
                self._pending_xy = self._valid_y_bins_for_arc_move(
                    self.pending_color, None, enforce_arctap_clear=clear, enforce_rotation=rotation,
                )
                mask[tb.x_bin_to_tid] = self._pending_xy.any(axis=1)
                if mask.any():
                    self._pending_arc_move_relaxed = not clear
                    self._pending_arc_rot_relaxed = not rotation
                    self._xy_relaxation = (not clear, not rotation)
                    return mask
            raise ValueError(f"No legal ArcMove X coordinate: {self.get_diagnostics()}")

        if self.expect == "ARC_MOVE_Y":
            # Teacher-forced replay can commit X without requesting its mask.
            relaxation = (self._pending_arc_move_relaxed, self._pending_arc_rot_relaxed)
            if self._pending_xy is not None and self._xy_relaxation == relaxation:
                valid_y = self._pending_xy[self.pending_x_bin]
            else:
                valid_y = self._valid_y_bins_for_arc_move(
                    self.pending_color,
                    self.pending_x_bin,
                    enforce_arctap_clear=not self._pending_arc_move_relaxed,
                    enforce_rotation=not self._pending_arc_rot_relaxed,
                )
            if not valid_y.any():
                self._pending_arc_move_relaxed = True
                valid_y = self._valid_y_bins_for_arc_move(
                    self.pending_color,
                    self.pending_x_bin,
                    enforce_arctap_clear=False,
                    enforce_rotation=not self._pending_arc_rot_relaxed,
                )
            if not valid_y.any():
                self._pending_arc_rot_relaxed = True
                valid_y = self._valid_y_bins_for_arc_move(
                    self.pending_color,
                    self.pending_x_bin,
                    enforce_arctap_clear=False,
                    enforce_rotation=False,
                )
            mask = np.zeros(tb.vocab_size, dtype=bool)
            mask[tb.y_bin_to_tid[valid_y]] = True
            if not mask.any():
                raise ValueError("No legal ArcMove Y coordinate")
            return mask

        if self.expect == "ARCTAP_X":
            if not self._has_arctap_spatial_constraints():
                return tb.all_x_mask.copy()
            mask = np.zeros(tb.vocab_size, dtype=bool)
            self._pending_xy = self._valid_y_bins_for_arctap(None)
            mask[tb.x_bin_to_tid] = self._pending_xy.any(axis=1)
            if not mask.any():
                raise ValueError("No legal ArcTap X coordinate")
            return mask

        if self.expect == "ARCTAP_Y":
            valid_y = (self._pending_xy[self.pending_x_bin] if self._pending_xy is not None
                       else self._valid_y_bins_for_arctap(self.pending_x_bin))
            mask = np.zeros(tb.vocab_size, dtype=bool)
            mask[tb.y_bin_to_tid[valid_y]] = True
            if not mask.any():
                raise ValueError("No legal ArcTap Y coordinate")
            return mask

        raise ValueError(f"Unknown decoder state: {self.expect!r}")

    def _mask_budget_guards(
        self,
        *,
        steps_remaining: int,
        b_idx: int,
        min_valid_pos: int,
        max_valid_pos: int,
        bars_needed: int,
        base_tail: int,
        has_open_to_close: bool,
        min_close_tail: int,
        max_req_ms: int,
    ) -> np.ndarray | None:
        """Handle budget-exhaustion forced closure, bar/EOS flush, and out-of-bounds bar skipping."""
        tb = self.tables

        # 3.0. Priority budget-exhaustion closure guard (runs BEFORE plain BAR/EOS flush!)
        if steps_remaining < min_close_tail:
            raise ValueError(f"Insufficient budget: remaining={steps_remaining}, need={min_close_tail}, bar={b_idx}")
        if has_open_to_close and steps_remaining == min_close_tail:
            mask = np.zeros(tb.vocab_size, dtype=bool)
            self._pending_mask_bar = b_idx
            self._pending_mask_reasons = ("budget_forced_closure",)
            # (a) Emit immediately closable holds/arcs at current legal POS first
            if min_valid_pos >= 0 and min_valid_pos <= self.last_pos <= max_valid_pos:
                cur_ms = self._cur_ms()
                for lane, s_ms in self.physics.active_holds.items():
                    if cur_ms > s_ms:
                        mask[tb.hold_end_lane_to_tid[lane]] = True
                for color, info in self.physics.active_arcs.items():
                    if color in self.cur_tick_arc_moved:
                        mask[tb.arc_end_color_to_tid[color]] = True
                    elif cur_ms > info.last_ms and steps_remaining >= base_tail + 5:
                        mask[tb.arc_move_color_to_tid[color]] = True
                if mask.any():
                    return mask

            # (b) Otherwise advance to a strictly later legal POS in this bar that satisfies closing
            if min_valid_pos >= 0 and max_valid_pos >= 0:
                start_p = max(self.last_pos + 1, min_valid_pos)
                if start_p <= max_valid_pos:
                    bar_ms = self._tick_ms_table[b_idx]
                    valid_close_ps = [
                        p for p in range(start_p, max_valid_pos + 1) if int(bar_ms[p]) > max_req_ms
                    ]
                    if valid_close_ps:
                        mask[tb.pos_to_tid[valid_close_ps]] = True
                        return mask

            # (c) No later closing POS remains in this bar -> advance to next bar if it has valid ticks
            if bars_needed > 0 and self._next_bar_has_valid_tick(b_idx):
                mask[tb.bar_id] = True
                return mask

            raise ValueError(f"Cannot close objects at bar={b_idx} pos={self.last_pos} remaining={steps_remaining}")

        # 3.1. Strict step-budget guard: guarantee exact remaining BARs + EOS fit inside steps_limit
        if self.cfg.enforce_bar_count and steps_remaining <= base_tail:
            mask = np.zeros(tb.vocab_size, dtype=bool)
            self._pending_mask_bar = b_idx
            if bars_needed > 0:
                self._pending_mask_reasons = ("budget_exhausted_bar_flush",)
                mask[tb.bar_id] = True
            else:
                self._pending_mask_reasons = ("budget_forced_eos",)
                mask[tb.eos_id] = True
            return mask

        # If this entire bar lies outside [min_chart_ms, max_chart_ms], emit no POS/events — skip cleanly to BAR/EOS.
        if min_valid_pos < 0 or max_valid_pos < 0:
            mask = np.zeros(tb.vocab_size, dtype=bool)
            if (not self.cfg.enforce_bar_count) or (self.bars_emitted < self.expected_bars):
                mask[tb.bar_id] = True
            else:
                mask[tb.eos_id] = True
            return mask

        return None

    def _mask_ready_events(
        self,
        mask: np.ndarray,
        *,
        steps_remaining: int,
        b_idx: int,
        bars_needed: int,
        n_holds: int,
        n_moved_arcs: int,
        n_unmoved_arcs: int,
        needs_pos_for_close: bool,
        min_tail: int,
    ) -> None:
        """Populate `mask` with legal note/sustain events at the current POS."""
        tb = self.tables
        cur_ms = self._cur_ms()
        has_future_tick = self._has_future_valid_tick_in_song(b_idx, self.last_pos)
        can_add_hand = (
            (not self.cfg.enforce_physics)
            or (self.cfg.max_hands is None)
            or (self._active_hands_now() < self.cfg.max_hands)
        )

        # HOLD_END_1..4 (cost 1; closing a hold reduces closure tail by >= 1 when must_close)
        for lane in (1, 2, 3, 4):
            if not self.cfg.enforce_physics:
                if self._fits_budget(steps_remaining, 1, min_tail):
                    mask[tb.hold_end_lane_to_tid[lane]] = True
            elif lane in self.physics.active_holds and cur_ms > self.physics.active_holds[lane]:
                tail_after = self._min_tail_for_state(
                    bars_needed, max(0, n_holds - 1), n_moved_arcs, n_unmoved_arcs, needs_pos_for_close
                )
                if self._fits_budget(steps_remaining, 1, tail_after):
                    mask[tb.hold_end_lane_to_tid[lane]] = True

        # ARC_MOVE_0..1 (cost 4: ARC_MOVE + EASE + X + Y; continues an already-active arc)
        for color in (0, 1):
            if not self.cfg.enforce_physics:
                if self._fits_budget(steps_remaining, 4, min_tail):
                    mask[tb.arc_move_color_to_tid[color]] = True
            elif color in self.physics.active_arcs:
                info = self.physics.active_arcs[color]
                if arc_density_fault(
                    self.physics.arc_history.get(color, ()),
                    self._cur_tick(),
                    cur_ms == info.last_ms,
                    time_ms=cur_ms,
                ):
                    continue
                if cur_ms > info.last_ms or info.same_tick_moves < self.cfg.max_same_tick_arc_moves:
                    if color not in self.cur_tick_arc_moved:
                        # Moving an unmoved arc converts 5-token closure cost to 1-token closure cost
                        rem_unmoved_needs_pos = any(
                            (c != color) and (c not in self.cur_tick_arc_moved) and (cur_ms <= a.last_ms)
                            for c, a in self.physics.active_arcs.items()
                        )
                        holds_need_pos = any(cur_ms <= s_ms for s_ms in self.physics.active_holds.values())
                        tail_after = self._min_tail_for_state(
                            bars_needed,
                            n_holds,
                            n_moved_arcs + 1,
                            max(0, n_unmoved_arcs - 1),
                            holds_need_pos or rem_unmoved_needs_pos,
                        )
                    else:
                        tail_after = min_tail
                    if self._fits_budget(steps_remaining, 4, tail_after):
                        mask[tb.arc_move_color_to_tid[color]] = True

        # ARC_END_0..1 (cost 1; requires a segment committed at this POS)
        for color in (0, 1):
            if color in self.cur_tick_arc_moved:
                if self._blocks_arc_end_color_switch(color, has_future_tick):
                    continue
                tail_after = self._min_tail_for_state(
                    bars_needed, n_holds, max(0, n_moved_arcs - 1), n_unmoved_arcs, needs_pos_for_close
                )
                if self._fits_budget(steps_remaining, 1, tail_after):
                    mask[tb.arc_end_color_to_tid[color]] = True

        # New hand-consuming events: ARC_START, TAP, HOLD_START, ARCTAP
        if not can_add_hand:
            return

        sh_pairs = self._single_hand_fast_pairs() if self.cfg.enforce_physics else []

        # ARC_START_0..1 (cost 3; requires a future valid tick + reserved closure budget if must_close)
        arc_tail_after = self._min_tail_for_state(
            bars_needed, n_holds, n_moved_arcs, n_unmoved_arcs + 1, True
        )
        if self._fits_budget(steps_remaining, 3, arc_tail_after) and has_future_tick:
            for color in (0, 1):
                if (
                    (not self.cfg.enforce_physics)
                    or (color not in self.physics.active_arcs and color not in self.cur_tick_arc_started)
                ):
                    if (
                        self.cfg.enforce_physics
                        and self.must_close_before_eos
                        and self._final_valid_tick >= 0
                        and arc_density_fault(
                            self.physics.arc_history.get(color, ()),
                            self._final_valid_tick,
                            False,
                            time_ms=self._final_valid_ms,
                        )
                    ):
                        continue
                    mask[tb.arc_start_color_to_tid[color]] = True

        # TAP_1..4 (cost 1)
        if self._fits_budget(steps_remaining, 1, min_tail):
            for lane in (1, 2, 3, 4):
                if self._can_emit_tap(lane, cur_ms, sh_pairs):
                    mask[tb.tap_lane_to_tid[lane]] = True

        # HOLD_START_1..4 (cost 1; requires a future valid tick + reserved closure budget if must_close)
        hold_tail_after = self._min_tail_for_state(
            bars_needed, n_holds + 1, n_moved_arcs, n_unmoved_arcs, True
        )
        if self._fits_budget(steps_remaining, 1, hold_tail_after) and has_future_tick:
            for lane in (1, 2, 3, 4):
                if self._can_emit_hold_start(lane, cur_ms, sh_pairs):
                    mask[tb.hold_start_lane_to_tid[lane]] = True

        # ARCTAP (cost 3: ARCTAP + X + Y)
        if self._fits_budget(steps_remaining, 3, min_tail) and self._can_emit_any_arctap_coord():
            mask[tb.arctap_id] = True

    def _mask_time_progression(
        self,
        mask: np.ndarray,
        *,
        steps_remaining: int,
        b_idx: int,
        min_valid_pos: int,
        max_valid_pos: int,
        bars_needed: int,
        n_holds: int,
        n_moved_arcs: int,
        n_unmoved_arcs: int,
        has_open_to_close: bool,
        at_effective_final_bar: bool,
    ) -> None:
        """Populate `mask` with legal POS/BAR/EOS transitions from READY."""
        # Disallow advancing immediately after an empty POS unless no event was legal at this POS
        can_leave_pos = (self.last_pos < 0) or (self.events_at_cur_pos > 0) or (not mask.any())
        if not can_leave_pos:
            return

        # Inductive end-of-song density closure guard: if a currently moved arc cannot legally emit
        # any future non-snap ARC_MOVE before the final valid tick, force ARC_END at this POS.
        if (
            self.cfg.enforce_physics
            and self.must_close_before_eos
            and self._final_valid_tick >= 0
            and self.cur_tick_arc_moved
        ):
            for color in self.cur_tick_arc_moved:
                if color in self.physics.active_arcs and mask[self.tables.arc_end_color_to_tid[color]]:
                    if arc_density_fault(
                        self.physics.arc_history.get(color, ()),
                        self._final_valid_tick,
                        False,
                        time_ms=self._final_valid_ms,
                    ):
                        return

        tb = self.tables

        # POS_q strictly greater than last_pos and within [min_valid_pos, max_valid_pos]
        start_p = max(self.last_pos + 1, min_valid_pos)
        if start_p <= max_valid_pos:
            # Leaving the current tick invalidates every 1-token ARC_END.
            after_pos = self._min_tail_for_state(
                bars_needed, n_holds, 0, n_moved_arcs + n_unmoved_arcs, False
            )
            if self._fits_budget(steps_remaining, 1 if has_open_to_close else 2, after_pos):
                mask[tb.pos_to_tid[start_p : max_valid_pos + 1]] = True

        # On effective final bar, block leaving via BAR or EOS while holds/arcs remain open
        block_exit_for_close = at_effective_final_bar and has_open_to_close
        if block_exit_for_close:
            self._pending_mask_bar = b_idx
            self._pending_mask_reasons = ("final_bar_close_guard",)

        # BAR: allowed only while bars_emitted < expected_bars (when enforce_bar_count=True)
        # Note: emitting BAR resets last_pos to -1, so any still-open holds/arcs will require a POS in the next bar.
        if (not self.cfg.enforce_bar_count) or (self.bars_emitted < self.expected_bars):
            bar_tail_after = self._min_tail_for_state(
                max(0, bars_needed - 1),
                n_holds,
                0,
                n_unmoved_arcs + n_moved_arcs,
                bool(has_open_to_close),
            )
            if self._fits_budget(steps_remaining, self.bar_cost, bar_tail_after) and not block_exit_for_close:
                mask[tb.bar_id] = True

        # EOS: allowed only once all expected_bars have been emitted
        if (not self.cfg.enforce_bar_count) or (self.bars_emitted >= self.expected_bars):
            if not block_exit_for_close:
                mask[tb.eos_id] = True

    @property
    def bar_cost(self) -> int:
        return 1 + int(self.tables.has_struct_tokens)

    def _struct_mask(self) -> np.ndarray:
        tb = self.tables
        mask = np.zeros(tb.vocab_size, dtype=bool)
        mask[list(tb.struct_ids)] = True
        b = self.start_bar + self.bars_emitted - 1
        if b < self.echo_min_lag_bars:
            mask[tb.struct_echo_far_id] = False
        for lag, tid in tb.struct_loc_ids.items():
            if b < lag or self.struct_history[-lag:] == [tid] * lag:
                mask[tid] = False
        if self.force_struct_id is not None:
            if not mask[self.force_struct_id]:
                raise ValueError(f"Illegal forced STRUCT {self.force_struct_id} at bar {b}")
            mask[:] = False
            mask[self.force_struct_id] = True
        return mask

    def get_allowed_mask(self, steps_remaining: int) -> np.ndarray:
        """Compute boolean mask of shape (vocab_size,) of legal next token IDs."""
        tb = self.tables
        if self.steps_limit_initial is None:
            self.steps_limit_initial = int(steps_remaining)
        self._pending_mask_reasons = ()
        self._pending_mask_bar = None

        if self.expect == "FINISHED":
            mask = np.zeros(tb.vocab_size, dtype=bool)
            mask[tb.eos_id] = True
            return mask

        if tb.has_struct_tokens and self.expect in ("NEED_BAR", "NEED_STRUCT"):
            need = (self.expected_bars - self.bars_emitted) * self.bar_cost + 1 + int(self.expect == "NEED_STRUCT")
            if steps_remaining < need:
                raise ValueError(f"Insufficient budget: remaining={steps_remaining}, need={need}")
            if self.expect == "NEED_STRUCT":
                return self._struct_mask()

        if not tb.has_struct_tokens and not self.cfg.enforce_syntax and not self.cfg.enforce_bar_count and not self.cfg.enforce_physics:
            return tb.vocab.target_allowed_mask.copy()

        # 1. Mandatory start-of-window BAR
        if self.expect == "NEED_BAR":
            mask = np.zeros(tb.vocab_size, dtype=bool)
            mask[tb.bar_id] = True
            return mask

        # 2. Mandatory multi-token argument continuations (never interrupted)
        if self.expect != "READY":
            return self._mask_continuation()

        # 3. READY state: choose between events at current POS, advancing POS, BAR, or EOS
        bars_needed = max(0, self.expected_bars - self.bars_emitted) if self.cfg.enforce_bar_count else 0
        base_tail = (bars_needed * self.bar_cost + 1) if self.cfg.enforce_bar_count else 1

        b_idx = min(max(0, self.bars_emitted - 1), self.expected_bars - 1)
        min_valid_pos = int(self._bar_min_valid_pos[b_idx])
        max_valid_pos = int(self._bar_max_valid_pos[b_idx])

        # Compute global in-window closure requirements BEFORE any BAR/EOS flush guard.
        must_close = self.must_close_before_eos
        n_holds, n_moved_arcs, n_unmoved_arcs, close_event_toks, needs_pos_for_close, max_req_ms = (
            self._compute_closure_requirements()
        )
        has_open_to_close = must_close and (close_event_toks > 0)
        min_close_tail = self._min_tail_for_state(
            bars_needed, n_holds, n_moved_arcs, n_unmoved_arcs, needs_pos_for_close
        )
        at_effective_final_bar = (
            must_close
            and (self.bars_emitted >= 1)
            and (not self._next_bar_has_valid_tick(b_idx))
        )

        guard_mask = self._mask_budget_guards(
            steps_remaining=steps_remaining,
            b_idx=b_idx,
            min_valid_pos=min_valid_pos,
            max_valid_pos=max_valid_pos,
            bars_needed=bars_needed,
            base_tail=base_tail,
            has_open_to_close=has_open_to_close,
            min_close_tail=min_close_tail,
            max_req_ms=max_req_ms,
        )
        if guard_mask is not None:
            if self.sustain is not None:
                self.sustain.apply(self, guard_mask)
                if not guard_mask.any():
                    raise ValueError(f"Sustain plan exceeds budget at tick {self._cur_tick()}")
            return guard_mask

        mask = np.zeros(tb.vocab_size, dtype=bool)
        if min_valid_pos <= self.last_pos <= max_valid_pos:
            self._mask_ready_events(
                mask,
                steps_remaining=steps_remaining,
                b_idx=b_idx,
                bars_needed=bars_needed,
                n_holds=n_holds,
                n_moved_arcs=n_moved_arcs,
                n_unmoved_arcs=n_unmoved_arcs,
                needs_pos_for_close=needs_pos_for_close,
                min_tail=max(base_tail, min_close_tail),
            )

        if self.sustain is not None:
            self.sustain.mask_events(self, mask)

        self._mask_time_progression(
            mask,
            steps_remaining=steps_remaining,
            b_idx=b_idx,
            min_valid_pos=min_valid_pos,
            max_valid_pos=max_valid_pos,
            bars_needed=bars_needed,
            n_holds=n_holds,
            n_moved_arcs=n_moved_arcs,
            n_unmoved_arcs=n_unmoved_arcs,
            has_open_to_close=has_open_to_close,
            at_effective_final_bar=at_effective_final_bar,
        )

        if self.sustain is not None:
            self.sustain.mask_time(self, mask)
        if not mask.any():
            raise ValueError(f"No legal action at bar={b_idx} pos={self.last_pos} remaining={steps_remaining}")

        return mask

    def _step_continuation(self, tid: int) -> None:
        """Advance state machine by one argument token inside a multi-token event."""
        tb = self.tables

        if self.expect == "ARCTAP_X":
            if tid not in tb.tid_to_x_bin:
                raise ValueError(f"Expected ARCTAP_X token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            self.pending_x_bin = tb.tid_to_x_bin[tid]
            self.expect = "ARCTAP_Y"
            return

        if self.expect == "ARCTAP_Y":
            if tid not in tb.tid_to_y_bin:
                raise ValueError(f"Expected ARCTAP_Y token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            y_bin = tb.tid_to_y_bin[tid]
            x_val = float(tb.x_aff_values[self.pending_x_bin])
            y_val = float(tb.y_aff_values[y_bin])
            self.cur_tick_arctaps.append((x_val, y_val))
            cur_ms = self._cur_ms()
            self.physics.recent_arctaps = [
                rec for rec in self.physics.recent_arctaps if rec[0] == cur_ms
            ]
            self.physics.recent_arctaps.append((cur_ms, x_val, y_val))
            self._record_single_note(cur_ms, x_val, y_val, None)
            for info in self.physics.active_arcs.values():
                if cur_ms > info.last_ms:
                    info.mid_arctaps.append((cur_ms, x_val, y_val))
            self.events_at_cur_pos += 1
            self.expect = "READY"
            return

        if self.expect == "ARC_START_X":
            if tid not in tb.tid_to_x_bin:
                raise ValueError(f"Expected ARC_START_X token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            self.pending_x_bin = tb.tid_to_x_bin[tid]
            self.expect = "ARC_START_Y"
            return

        if self.expect == "ARC_START_Y":
            if tid not in tb.tid_to_y_bin:
                raise ValueError(f"Expected ARC_START_Y token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            y_bin = tb.tid_to_y_bin[tid]
            cur_ms = self._cur_ms()
            inherited = self._inherited_dual_arc_rot_for_start(self.pending_color, cur_ms)
            self._pending_arc_rot_relaxed = False
            self.physics.active_arcs[self.pending_color] = ActiveArcInfo(
                last_ms=cur_ms,
                x_bin=self.pending_x_bin,
                y_bin=y_bin,
                has_moved=False,
                same_tick_moves=(
                    self.cur_tick_arc_ends[self.pending_color].same_tick_moves
                    if self.pending_color in self.cur_tick_arc_ends else 0
                ),
                start_ms=cur_ms,
                last_tick=self._cur_tick(),
            )
            if len(self.physics.active_arcs) == 1:
                last = self.physics.last_dual_arc_end
                if last and cur_ms > last[self.pending_color] + 5:
                    self.physics.last_dual_arc_end = None
            else:
                self.physics.dual_arc_rot = inherited or DualArcRotationState(overlap_start_ms=cur_ms)
                self.physics.pending_ended_arc_rot = None
                self.physics.last_dual_arc_end = None
                self._sync_dual_arc_rotation()
            self.cur_tick_arc_started.add(self.pending_color)
            self.cur_tick_arc_starts[self.pending_color] = (
                float(tb.x_aff_values[self.pending_x_bin]),
                float(tb.y_aff_values[y_bin]),
            )
            self.cur_tick_arc_moved.discard(self.pending_color)
            self.events_at_cur_pos += 1
            self._pending_arc_rot_relaxed = False
            self.expect = "READY"
            return

        if self.expect == "ARC_MOVE_EASE":
            if tid not in tb.vocab.ease_ids:
                raise ValueError(f"Expected ARC_MOVE_EASE token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            self.pending_ease = tb.tid_to_ease[tid]
            self.expect = "ARC_MOVE_X"
            return

        if self.expect == "ARC_MOVE_X":
            if tid not in tb.tid_to_x_bin:
                raise ValueError(f"Expected ARC_MOVE_X token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            self.pending_x_bin = tb.tid_to_x_bin[tid]
            self.expect = "ARC_MOVE_Y"
            return

        if self.expect == "ARC_MOVE_Y":
            if tid not in tb.tid_to_y_bin:
                raise ValueError(f"Expected ARC_MOVE_Y token, got token_id={tid} ({tb.vocab.id_to_token[tid]!r})")
            y_bin = tb.tid_to_y_bin[tid]
            cur_ms = self._cur_ms()
            if self._pending_arc_move_relaxed:
                self.arc_move_relaxed_count += 1
            self.cur_tick_arc_moved.add(self.pending_color)
            prev = self.physics.active_arcs.get(self.pending_color)
            t = self._cur_tick()
            is_snap = prev is not None and cur_ms == prev.last_ms
            history = self.physics.arc_history.get(self.pending_color, ())
            self.physics.arc_history[self.pending_color] = prune_arc_history(history, t, cur_ms) + [
                (t, cur_ms, is_snap)
            ]
            same_tick_moves = (
                (prev.same_tick_moves + 1) if (prev is not None and cur_ms <= prev.last_ms) else 0
            )
            new_segs = list(prev.recent_segs) if prev is not None else []
            if prev is not None:
                px1 = float(tb.x_aff_values[prev.x_bin])
                py1 = float(tb.y_aff_values[prev.y_bin])
                px2 = float(tb.x_aff_values[self.pending_x_bin])
                py2 = float(tb.y_aff_values[y_bin])
                if cur_ms == prev.last_ms:
                    self.cur_tick_arc_snap_segs.setdefault(self.pending_color, []).append((px1, py1, px2, py2))
                else:
                    new_segs.append((prev.last_ms, cur_ms, px1, py1, px2, py2, self.pending_ease))
                    if len(new_segs) > 16:
                        new_segs = new_segs[-16:]
            self.physics.active_arcs[self.pending_color] = ActiveArcInfo(
                last_ms=cur_ms,
                x_bin=self.pending_x_bin,
                y_bin=y_bin,
                has_moved=True,
                same_tick_moves=same_tick_moves,
                start_ms=prev.start_ms if prev is not None else -10**9,
                last_tick=t,
                recent_segs=new_segs,
                mid_arctaps=[] if (prev is None or cur_ms > prev.last_ms) else list(prev.mid_arctaps),
                mid_ground_taps=[] if (prev is None or cur_ms > prev.last_ms) else list(prev.mid_ground_taps),
                mid_closed_holds=(
                    [h for h in prev.mid_closed_holds if h[1] > cur_ms]
                    if (prev is not None and cur_ms > prev.last_ms)
                    else (list(prev.mid_closed_holds) if prev is not None else [])
                ),
            )
            if len(self.physics.active_arcs) == 2:
                self._sync_dual_arc_rotation()
            pend = self.physics.pending_ended_arc_rot
            if pend is not None and pend[0] == (1 - self.pending_color):
                p_col, p_arc, p_end_ms, p_rot = pend
                act = self.physics.active_arcs[self.pending_color]
                a0, a1 = (act, p_arc) if self.pending_color == 0 else (p_arc, act)
                self._advance_dual_arc_rot(p_rot, a0, a1, end_cap_ms=p_end_ms)
                if cur_ms > p_end_ms + 5:
                    self.physics.pending_ended_arc_rot = None
                else:
                    self.physics.pending_ended_arc_rot = (p_col, p_arc, p_end_ms, p_rot)
            self.events_at_cur_pos += 1
            self._pending_arc_move_relaxed = False
            self._pending_arc_rot_relaxed = False
            self.expect = "READY"
            return

        raise ValueError(f"Unknown continuation state {self.expect!r} for token_id={tid}")

    def _step_ready(self, tid: int) -> None:
        """Advance state machine by one top-level token from NEED_BAR or READY."""
        tb = self.tables

        if tid == tb.eos_id:
            self.expect = "FINISHED"
            return

        if tid == tb.bar_id:
            self.bars_emitted += 1
            self.last_pos = -1
            self._reset_cur_pos_state()
            self.expect = "NEED_STRUCT" if tb.has_struct_tokens else "READY"
            return

        if tid in tb.tid_to_pos:
            self.last_pos = tb.tid_to_pos[tid]
            self._reset_cur_pos_state()
            self.expect = "READY"
            return

        if tid in tb.tid_to_tap_lane:
            lane = tb.tid_to_tap_lane[tid]
            cur_ms = self._cur_ms()
            self.physics.last_tap_ms[lane] = cur_ms
            self._record_single_note(cur_ms, lane_to_arc_x(lane), 0.0, None)
            self.cur_tick_taps += 1
            self.cur_tick_tap_lanes.add(lane)
            for info in self.physics.active_arcs.values():
                if cur_ms > info.last_ms:
                    info.mid_ground_taps.append((cur_ms, lane))
            self.events_at_cur_pos += 1
            self.expect = "READY"
            return

        if tid in tb.tid_to_hold_start_lane:
            lane = tb.tid_to_hold_start_lane[tid]
            cur_ms = self._cur_ms()
            self.physics.active_holds[lane] = cur_ms
            self._record_single_note(cur_ms, lane_to_arc_x(lane), 0.0, lane)
            self.events_at_cur_pos += 1
            self.expect = "READY"
            return

        if tid in tb.tid_to_hold_end_lane:
            lane = tb.tid_to_hold_end_lane[tid]
            h_start = self.physics.active_holds.pop(lane, None)
            cur_ms = self._cur_ms()
            if h_start is not None and h_start >= 0:
                _, exp_end, _ = export_hold(h_start, cur_ms, self.grid)
            else:
                exp_end = cur_ms
            self.physics.last_hold_end_ms[lane] = exp_end
            if h_start is not None:
                for info in self.physics.active_arcs.values():
                    if exp_end > info.last_ms:
                        info.mid_closed_holds.append((h_start, exp_end, lane))
            self.events_at_cur_pos += 1
            self.expect = "READY"
            return

        if tid == tb.arctap_id:
            self.expect = "ARCTAP_X"
            return

        if tid in tb.tid_to_arc_start_color:
            self.pending_color = tb.tid_to_arc_start_color[tid]
            self.expect = "ARC_START_X"
            return

        if tid in tb.tid_to_arc_move_color:
            self.pending_color = tb.tid_to_arc_move_color[tid]
            self.expect = "ARC_MOVE_EASE"
            return

        if tid in tb.tid_to_arc_end_color:
            color = tb.tid_to_arc_end_color[tid]
            if color in self.physics.active_arcs:
                ended = self.physics.active_arcs.pop(color)
                self.cur_tick_arc_ends[color] = ended
                cur_ms = self._cur_ms()
                keep_ms = max(int(self.cfg.arc_color_switch_ms), 10)
                hist = [
                    rec for rec in self.physics.recent_arc_ends.get(color, ())
                    if (cur_ms - rec[0]) <= keep_ms
                ]
                hist.append((
                    cur_ms,
                    float(tb.x_aff_values[ended.x_bin]),
                    float(tb.y_aff_values[ended.y_bin]),
                ))
                self.physics.recent_arc_ends[color] = hist
                other_col = 1 - color
                if other_col in self.physics.active_arcs:
                    self.physics.pending_ended_arc_rot = (
                        color, ended.copy(), cur_ms, self.physics.dual_arc_rot.copy()
                    )
                    self.physics.last_dual_arc_end = None
                else:
                    pend = self.physics.pending_ended_arc_rot
                    self.physics.last_dual_arc_end = None
                    if pend and pend[0] == other_col and cur_ms <= pend[2] + 5:
                        rot = pend[3].copy()
                        a0, a1 = (ended, pend[1]) if color == 0 else (pend[1], ended)
                        self._advance_dual_arc_rot(rot, a0, a1, end_cap_ms=min(cur_ms, pend[2]))
                        times = (cur_ms, pend[2]) if color == 0 else (pend[2], cur_ms)
                        self.physics.last_dual_arc_end = (*times, rot)
                    self.physics.pending_ended_arc_rot = None
                self.physics.dual_arc_rot = DualArcRotationState()
            self.cur_tick_arc_moved.discard(color)
            self.events_at_cur_pos += 1
            self.expect = "READY"
            return

        raise ValueError(f"Unexpected token_id={tid} ({tb.vocab.id_to_token[tid]!r}) in constrained decoder")

    def step(self, token_id: int) -> None:
        """Advance state machine by one committed generated token ID."""
        if self.expect == "FINISHED":
            return

        self._commit_pending_mask_reasons()
        self.steps_taken += 1

        tb = self.tables
        tid = int(token_id)

        if self.expect == "NEED_STRUCT":
            if not 0 <= tid < tb.vocab_size or not self._struct_mask()[tid]:
                raise ValueError(f"Illegal STRUCT token {tid}")
            self.struct_history.append(tid)
            self.expect = "READY"
            return
        if tid in tb.struct_ids:
            raise ValueError("Unexpected STRUCT token")
        if tid != tb.bar_id and tid != tb.eos_id and 1 <= self.bars_emitted <= self.expected_bars:
            self.per_bar_token_counts[self.bars_emitted - 1] += 1

        if self.expect not in ("NEED_BAR", "READY"):
            self._step_continuation(tid)
            if self.expect == "READY":
                self._pending_xy = None
                self._xy_relaxation = None
        else:
            if self.sustain is not None:
                self.sustain.commit(self, tid)
            self._step_ready(tid)


class ConstrainedLogitsProcessor:
    """Batched LogitsProcessor wrapping one WindowConstraintState per batch item."""

    def __init__(self, states: Sequence[WindowConstraintState]):
        if not states:
            raise ValueError("ConstrainedLogitsProcessor requires at least one state")
        self.states: list[WindowConstraintState] = list(states)
        self.vocab_size = self.states[0].tables.vocab_size

    def get_allowed_mask_tensor(self, device: torch.device, steps_remaining: int) -> torch.Tensor:
        """Return (B, V) boolean tensor where True means token is legal at this step."""
        bsz = len(self.states)
        allowed_np = np.empty((bsz, self.vocab_size), dtype=bool)
        for i, st in enumerate(self.states):
            allowed_np[i] = st.get_allowed_mask(steps_remaining=steps_remaining)
        return torch.from_numpy(allowed_np).to(device=device)

    def mask_logits(
        self,
        logits: torch.Tensor,
        steps_remaining: int,
        return_allowed_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply per-item legal token masks on (B, V) logits."""
        bsz = len(self.states)
        if logits.shape[0] != bsz:
            raise ValueError(f"Batch size mismatch: logits={logits.shape[0]}, states={bsz}")
        allowed = self.get_allowed_mask_tensor(logits.device, steps_remaining=steps_remaining)
        masked = logits.masked_fill(~allowed, float("-inf"))
        if return_allowed_mask:
            return masked, allowed
        return masked

    def step(self, next_tokens: Sequence[int]) -> None:
        if len(next_tokens) != len(self.states):
            raise ValueError(f"Token count mismatch: {len(next_tokens)} vs {len(self.states)}")
        for st, tid in zip(self.states, next_tokens):
            st.step(int(tid))

    def all_finished(self) -> bool:
        return all(st.finished for st in self.states)

    def has_pending_roles(self) -> bool:
        return any(st.sustain is not None and st.sustain.pending_role is not None for st in self.states)

    def resolve_pending_roles(self, model, step_hidden: torch.Tensor) -> None:
        """Resolve any deferred ambiguous sustain START bindings via model.role_head."""
        pending_indices = [
            i for i, st in enumerate(self.states)
            if st.sustain is not None and st.sustain.pending_role is not None
        ]
        if not pending_indices:
            return
        with torch.no_grad():
            sel_h = step_hidden[pending_indices]
            role_logits = model.predict_role_logits(sel_h).float().detach().cpu().numpy()
        for row_idx, batch_idx in enumerate(pending_indices):
            st = self.states[batch_idx]
            assert st.sustain is not None
            st.sustain.resolve_pending_role(st, role_logits[row_idx])
