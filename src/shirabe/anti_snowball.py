"""Layer-1 inference-only decoupled anti-snowball decoding for Arcaea Charter.

Motivation (582 >=9.0 official charts & 20-song Shirabe GPU audit):
  - Autoregressive charters at default `T=0.8, top_p=0.9` suffer from a 3-link
    short-range repetition loop (L1 exact repeat 2x GT, >=4-bar runs 5-8x GT,
    especially verbatim same-direction copies when rhythm repeats but audio changes).
  - Global `T=1.0, top_p=1.0` eliminates the loop completely, but degrades local
    structural quality (`H<0.5`, `0ms Snap`, `ArcBt`) by flattening event-type
    probabilities (`TAP` vs `HOLD_START` vs `ARCTAP` vs `ARC_START`).

Solution:
  - Keep event-type / structural distributions strictly unchanged via
    exact logsumexp-preserving group re-tempering.
  - Selectively soften ONLY spatial placement groups (`TAP_1..4`, `HOLD_START_1..4`,
    `ARC_START_0/1`, and `X_0..48` for `ARCTAP`/`ARC_START`) at lag=1 risk points
    (low audio similarity `S1[b, b-1]` or active repeat run `bar b-1 ~ bar b-2`),
    applying targeted lag=1 penalties to verbatim same-orientation copies AND
    (conditionally ONLY on low-audio-sim or active repeat runs) lag=1 mirror copies
    to stop `A-M(A)-A-M(A)` ping-pong while keeping legitimate high-sim 2-bar mirrors,
    center-symmetric tokens, and lag>=4 echoes untouched.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .constrained_decoding import ConstraintVocabTables, WindowConstraintState


@dataclass(frozen=True)
class AntiSnowballConfig:
    """Configuration for Layer-1 decoupled anti-snowball placement decoding."""

    enabled: bool = False
    # Base sampling temperature passed to `_sample_next_token` (used to preserve exact group logsumexp)
    base_temperature: float = 0.8
    # Audio-SSM S1[b, b-1] thresholds (beat_z scale from audio_ssm.py)
    low_audio_sim_thresh: float = 0.35
    high_audio_sim_thresh: float = 0.45
    # Consecutive-bar coarse F1 threshold on (b-1, b-2) to detect an active repeat run
    prev_run_sim_thresh: float = 0.60
    # Number of initial spatial placement decisions per bar treated as bar-start (TOK0)
    tok0_count: int = 2
    # Placement-group effective temperatures when triggered
    tok0_place_temp: float = 1.10
    mid_place_temp: float = 0.98
    # Logit penalties (in raw logit space, before division by base_temperature) applied to
    # the exact lag=1 same-orientation token at the matching tick `pos`
    same_penalty_low_aud: float = 0.90
    same_penalty_active_run: float = 1.25
    same_penalty_high_aud: float = 0.25
    # Additional mild penalty when bar b-1 was specifically a SAME-direction repeat of b-2
    same_run_extra_penalty: float = 0.30
    # Conditional lag=1 mirror penalties (0 on fresh high-audio-sim bars to preserve 2-bar A->M(A),
    # positive on low-audio-sim & active repeat runs to prevent A-M(A)-A-M(A) ping-pong escape)
    mirror_penalty_low_aud: float = 0.70
    mirror_penalty_active_run: float = 1.15
    mirror_penalty_high_aud: float = 0.0
    # Spatial scope controls
    penalize_arc_color: bool = True
    penalize_sky_x: bool = True
    sky_x_band_bins: int = 2
    skip_center_x: bool = True
    # Long-range chorus echo protection (uses Audio-SSM S_p4 matrix when supplied):
    # On bars with a strong earlier cross-section 4-bar phrase match (`max_{k <= b - min_lag} S_p4[b, k] >= thresh`),
    # lock placement temperature to `base_temperature` and skip non-echo softening/penalties so
    # Whole-song mode preserves full chorus echo fidelity — UNLESS an active local multi-lag cycle fuse triggers.
    long_echo_protect_thresh: float = 0.45
    long_echo_min_lag: int = 16
    # Multi-lag (lag in {1, 2, 4}) cycle breaker & symmetric-chord snowball escape (strictly mirror-equivariant):
    # Preserves first 2-bar `A-B -> M(A)-M(B)` and first 4-bar `A4 -> M(A4)` phrase duals, while cutting
    # 3rd-cycle self-reinforcing loops (and symmetric-double spam inside active repeat cycles).
    enable_multilag: bool = True
    lag2_cycle_sim_thresh: float = 0.58
    lag4_cycle_sim_thresh: float = 0.58
    lag2_same_penalty: float = 1.15
    lag2_mirror_penalty: float = 1.05
    lag4_same_penalty: float = 1.15
    lag4_mirror_penalty: float = 1.05
    penalize_symmetric_in_cycle: bool = True
    # Optional decoupled placement temperature calibration on NON-echo bars (exact logsumexp-invariant):
    # Softens spatial choices (`TAP_1..4`, `HOLD_START_1..4`, `ARC_START_0/1`, `X` for ARCTAP/ARC)
    # and optionally arc geometry (`Y`, `EASE`) without distorting event-type/structural probabilities.
    non_echo_place_temp: float | None = None
    non_echo_arc_geom_temp: float | None = None
    # Optional mild sub-bar 2-step anti-oscillation penalties on non-echo bars (mirror-equivariant)
    subbar_tap_osc_penalty: float = 0.0
    subbar_arc_osc_penalty: float = 0.0
    subbar_max_gap_ticks: int = 48

    def __post_init__(self) -> None:
        if self.base_temperature <= 0.0:
            raise ValueError(f"base_temperature must be > 0, got {self.base_temperature}")
        if self.tok0_place_temp <= 0.0 or self.mid_place_temp <= 0.0:
            raise ValueError("tok0_place_temp and mid_place_temp must be > 0")
        if self.tok0_count < 0 or self.sky_x_band_bins < 0:
            raise ValueError("tok0_count and sky_x_band_bins must be >= 0")
        if self.non_echo_place_temp is not None and self.non_echo_place_temp <= 0.0:
            raise ValueError(f"non_echo_place_temp must be > 0, got {self.non_echo_place_temp}")
        if self.non_echo_arc_geom_temp is not None and self.non_echo_arc_geom_temp <= 0.0:
            raise ValueError(f"non_echo_arc_geom_temp must be > 0, got {self.non_echo_arc_geom_temp}")
        if self.long_echo_min_lag < 1 or self.subbar_max_gap_ticks < 1:
            raise ValueError("long_echo_min_lag and subbar_max_gap_ticks must be >= 1")

    @classmethod
    def decoupled_place_calibration(
        cls,
        *,
        base_temperature: float = 0.8,
        place_temp: float = 0.90,
        arc_geom_temp: float | None = 0.90,
        subbar_tap_osc_penalty: float = 0.0,
        subbar_arc_osc_penalty: float = 0.0,
        long_echo_protect_thresh: float = 0.45,
        long_echo_min_lag: int = 16,
        enable_lag1_penalties: bool = False,
        enable_multilag: bool = True,
    ) -> "AntiSnowballConfig":
        """Echo-protected decoupled spatial placement temperature calibration preset (Shirabe-1).

        Keeps structural/event-type logits and strong cross-section chorus echo bars strictly at
        `base_temperature`, while gently softening non-echo spatial placement groups and (when
        `enable_lag1_penalties=True`) breaking lag-{1,2,4} snowball loops.
        """
        if enable_lag1_penalties:
            return cls(
                enabled=True,
                base_temperature=float(base_temperature),
                long_echo_protect_thresh=float(long_echo_protect_thresh),
                long_echo_min_lag=int(long_echo_min_lag),
                enable_multilag=bool(enable_multilag),
                non_echo_place_temp=float(place_temp),
                non_echo_arc_geom_temp=(float(arc_geom_temp) if arc_geom_temp is not None else None),
                subbar_tap_osc_penalty=float(subbar_tap_osc_penalty),
                subbar_arc_osc_penalty=float(subbar_arc_osc_penalty),
            )
        return cls(
            enabled=True,
            base_temperature=float(base_temperature),
            tok0_place_temp=float(base_temperature),
            mid_place_temp=float(base_temperature),
            same_penalty_low_aud=0.0,
            same_penalty_active_run=0.0,
            same_penalty_high_aud=0.0,
            same_run_extra_penalty=0.0,
            mirror_penalty_low_aud=0.0,
            mirror_penalty_active_run=0.0,
            mirror_penalty_high_aud=0.0,
            enable_multilag=False,
            lag2_same_penalty=0.0,
            lag2_mirror_penalty=0.0,
            lag4_same_penalty=0.0,
            lag4_mirror_penalty=0.0,
            penalize_symmetric_in_cycle=False,
            long_echo_protect_thresh=float(long_echo_protect_thresh),
            long_echo_min_lag=int(long_echo_min_lag),
            non_echo_place_temp=float(place_temp),
            non_echo_arc_geom_temp=(float(arc_geom_temp) if arc_geom_temp is not None else None),
            subbar_tap_osc_penalty=float(subbar_tap_osc_penalty),
            subbar_arc_osc_penalty=float(subbar_arc_osc_penalty),
        )


def _coarse_x3(x_bin: int) -> int:
    if x_bin <= 20:
        return 0
    if x_bin >= 28:
        return 2
    return 1


def _set_f1(a: set, b: set) -> float:
    den = len(a) + len(b)
    return 0.0 if den == 0 else (2.0 * len(a & b)) / float(den)


class _BarRecord:
    """Compact causal summary of placement events emitted inside one bar."""

    __slots__ = ("pos_taps", "pos_holds", "pos_arc_cols", "pos_arctap_x", "pos_arc_start_x", "coarse_norm", "coarse_mir")

    def __init__(self) -> None:
        self.pos_taps: dict[int, set[int]] = defaultdict(set)
        self.pos_holds: dict[int, set[int]] = defaultdict(set)
        self.pos_arc_cols: dict[int, set[int]] = defaultdict(set)
        self.pos_arctap_x: dict[int, set[int]] = defaultdict(set)
        self.pos_arc_start_x: dict[int, set[int]] = defaultdict(set)
        self.coarse_norm: set[tuple] = set()
        self.coarse_mir: set[tuple] = set()


class AntiSnowballTracker:
    """Per-song causal tracker of emitted bars for Layer-1 decoupled anti-snowball decoding."""

    def __init__(
        self,
        tables: ConstraintVocabTables,
        cfg: AntiSnowballConfig,
        *,
        start_bar: int = 0,
        s1_matrix: np.ndarray | None = None,
        sp4_matrix: np.ndarray | None = None,
        history_bar_tokens: Sequence[Sequence[int]] | None = None,
    ):
        self.tables = tables
        self.cfg = cfg
        self.start_bar = int(start_bar)
        self.s1_matrix = s1_matrix
        self.sp4_matrix = sp4_matrix

        self._bar_records: dict[int, _BarRecord] = {}
        self._bar_run_info: dict[int, tuple[float, bool]] = {}  # bar -> (best_f1_with_prev, is_same_dir)

        # Precompute token group index arrays & x/y/ease lookups
        tb = tables
        self._tap_tids = tuple(tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4))
        self._hold_tids = tuple(tb.hold_start_lane_to_tid[l] for l in (1, 2, 3, 4))
        self._arc_col_tids = tuple(tb.arc_start_color_to_tid[c] for c in (0, 1))
        self._x_tids = tuple(int(t) for t in tb.x_bin_to_tid)
        self._y_tids = tuple(int(t) for t in tb.y_bin_to_tid)
        self._ease_tids = tuple(int(t) for t in tb.ease_tids)
        self._max_x_bin = int(tb.num_x_bins) - 1
        self._center_x_bin = self._max_x_bin // 2

        # Live cursor state inside current generating window
        self._cur_bar: int = self.start_bar - 1
        self._cur_pos: int = 0
        self._bar_place_rank: int = 0
        self._pending_x_kind: str = ""  # "ARCTAP" | "ARC_START" | "ARC_MOVE" | ""
        self._pending_arc_color: int = -1
        # Recent causal sub-bar tap & per-color arc coordinate histories (strictly mirror-equivariant)
        self._recent_taps: list[tuple[int, int]] = []  # (abs_tick, lane_1to4)
        self._arc_x_hist: dict[int, list[tuple[int, int]]] = {0: [], 1: []}  # color -> [(abs_tick, x_bin)]

        self._floor_ids = {tid for tid, y in zip(self._y_tids, tb.y_bin_values) if y <= 0.05}
        self._heights: dict[int, list[bool]] = {}
        self._await_y = False
        # Diagnostics
        self.echo_protected_steps: int = 0
        self.echo_fuse_broken_steps: int = 0
        self.multilag_penalties_applied: int = 0
        self.subbar_penalties_applied: int = 0

        # Pre-seed history bars (for V4 16-bar continuation windows)
        if history_bar_tokens:
            n_hist = len(history_bar_tokens)
            base_b = self.start_bar - n_hist
            for offset, bar_toks in enumerate(history_bar_tokens):
                self._ingest_history_bar(base_b + offset, bar_toks)

    def _track_height(self, bar: int, tid: int) -> None:
        if tid == self.tables.arctap_id:
            self._await_y = True
        elif tid == self.tables.bar_id:
            self._await_y = False
        elif self._await_y and tid in self.tables.tid_to_y_bin:
            self._heights.setdefault(bar, []).append(tid in self._floor_ids)
            self._await_y = False

    def _ingest_history_bar(self, global_bar: int, bar_toks: Sequence[int]) -> None:
        tb = self.tables
        rec = _BarRecord()
        pos = 0
        pending = ""
        pending_col = -1
        for raw_tid in bar_toks:
            tid = int(raw_tid)
            self._track_height(global_bar, tid)
            if tid == tb.bar_id:
                pos = 0
                pending = ""
                continue
            if tid in tb.tid_to_pos:
                pos = tb.tid_to_pos[tid]
                pending = ""
                continue
            if tid in tb.tid_to_tap_lane:
                lane = tb.tid_to_tap_lane[tid]
                rec.pos_taps[pos].add(lane)
                side = 0 if lane <= 2 else 1
                rec.coarse_norm.add((pos, "TAP", side))
                rec.coarse_mir.add((pos, "TAP", 1 - side))
                pending = ""
            elif tid in tb.tid_to_hold_start_lane:
                lane = tb.tid_to_hold_start_lane[tid]
                rec.pos_holds[pos].add(lane)
                side = 0 if lane <= 2 else 1
                rec.coarse_norm.add((pos, "HOLD", side))
                rec.coarse_mir.add((pos, "HOLD", 1 - side))
                pending = ""
            elif tid == tb.arctap_id:
                pending = "ARCTAP"
            elif tid in tb.tid_to_arc_start_color:
                c = tb.tid_to_arc_start_color[tid]
                rec.pos_arc_cols[pos].add(c)
                pending = "ARC_START"
                pending_col = c
            elif tid in tb.tid_to_x_bin and pending in ("ARCTAP", "ARC_START"):
                xb = tb.tid_to_x_bin[tid]
                cx = _coarse_x3(xb)
                if pending == "ARCTAP":
                    rec.pos_arctap_x[pos].add(xb)
                    rec.coarse_norm.add((pos, "ARCTAP", cx))
                    rec.coarse_mir.add((pos, "ARCTAP", 2 - cx))
                else:
                    rec.pos_arc_start_x[pos].add(xb)
                    rec.coarse_norm.add((pos, "ARC", pending_col, cx))
                    rec.coarse_mir.add((pos, "ARC", 1 - pending_col, 2 - cx))
                pending = ""
            elif tid in tb.tid_to_arc_move_color:
                pending = "ARC_MOVE"
            elif tid not in tb.tid_to_y_bin and tid not in tb.tid_to_ease:
                pending = ""

        self._bar_records[global_bar] = rec
        self._update_bar_run_info(global_bar)

    def _pair_coarse_sim(self, b_ref: int, b_cur: int) -> tuple[float, bool]:
        """Return `(max_coarse_f1, is_same_orientation)` between two completed bars."""
        rec_ref = self._bar_records.get(b_ref)
        rec_cur = self._bar_records.get(b_cur)
        if rec_ref is None or rec_cur is None:
            return (0.0, False)
        if len(rec_ref.coarse_norm) < 2 or len(rec_cur.coarse_norm) < 2:
            return (0.0, False)
        fn = _set_f1(rec_ref.coarse_norm, rec_cur.coarse_norm)
        fm = _set_f1(rec_ref.coarse_mir, rec_cur.coarse_norm)
        return (max(fn, fm), fn >= fm - 1e-6)

    def _update_bar_run_info(self, b: int) -> None:
        self._bar_run_info[b] = self._pair_coarse_sim(b - 1, b)

    def step(self, tid: int) -> None:
        """Advance causal bar tracker with the committed token ID."""
        tb = self.tables
        tid = int(tid)
        if tid in tb.struct_ids:
            return
        self._track_height(self._cur_bar, tid)
        if tid == tb.bar_id:
            if self._cur_bar >= self.start_bar:
                self._update_bar_run_info(self._cur_bar)
            self._cur_bar += 1
            self._cur_pos = 0
            self._bar_place_rank = 0
            self._pending_x_kind = ""
            self._pending_arc_color = -1
            self._bar_records[self._cur_bar] = _BarRecord()
            return

        if self._cur_bar < self.start_bar:
            return
        rec = self._bar_records[self._cur_bar]

        if tid in tb.tid_to_pos:
            self._cur_pos = tb.tid_to_pos[tid]
            self._pending_x_kind = ""
            return

        pos = self._cur_pos
        abs_tk = self._cur_bar * 96 + pos
        if tid in tb.tid_to_tap_lane:
            lane = tb.tid_to_tap_lane[tid]
            rec.pos_taps[pos].add(lane)
            side = 0 if lane <= 2 else 1
            rec.coarse_norm.add((pos, "TAP", side))
            rec.coarse_mir.add((pos, "TAP", 1 - side))
            self._recent_taps.append((abs_tk, lane))
            if len(self._recent_taps) > 8:
                self._recent_taps.pop(0)
            self._bar_place_rank += 1
            self._pending_x_kind = ""
        elif tid in tb.tid_to_hold_start_lane:
            lane = tb.tid_to_hold_start_lane[tid]
            rec.pos_holds[pos].add(lane)
            side = 0 if lane <= 2 else 1
            rec.coarse_norm.add((pos, "HOLD", side))
            rec.coarse_mir.add((pos, "HOLD", 1 - side))
            self._bar_place_rank += 1
            self._pending_x_kind = ""
        elif tid == tb.arctap_id:
            self._pending_x_kind = "ARCTAP"
        elif tid in tb.tid_to_arc_start_color:
            c = tb.tid_to_arc_start_color[tid]
            rec.pos_arc_cols[pos].add(c)
            self._bar_place_rank += 1
            self._pending_x_kind = "ARC_START"
            self._pending_arc_color = c
            self._arc_x_hist[c] = []
        elif tid in tb.tid_to_arc_end_color:
            c = tb.tid_to_arc_end_color[tid]
            self._arc_x_hist[c] = []
            self._pending_x_kind = ""
            self._pending_arc_color = -1
        elif tid in tb.tid_to_x_bin and self._pending_x_kind in ("ARCTAP", "ARC_START", "ARC_MOVE"):
            xb = tb.tid_to_x_bin[tid]
            cx = _coarse_x3(xb)
            if self._pending_x_kind == "ARCTAP":
                rec.pos_arctap_x[pos].add(xb)
                rec.coarse_norm.add((pos, "ARCTAP", cx))
                rec.coarse_mir.add((pos, "ARCTAP", 2 - cx))
                self._bar_place_rank += 1
            elif self._pending_x_kind == "ARC_START":
                rec.pos_arc_start_x[pos].add(xb)
                rec.coarse_norm.add((pos, "ARC", self._pending_arc_color, cx))
                rec.coarse_mir.add((pos, "ARC", 1 - self._pending_arc_color, 2 - cx))
                if self._pending_arc_color in (0, 1):
                    self._arc_x_hist[self._pending_arc_color] = [(abs_tk, xb)]
            else:  # ARC_MOVE
                if self._pending_arc_color in (0, 1):
                    h = self._arc_x_hist[self._pending_arc_color]
                    h.append((abs_tk, xb))
                    if len(h) > 8:
                        h.pop(0)
            self._pending_x_kind = ""
        elif tid in tb.tid_to_arc_move_color:
            self._pending_x_kind = "ARC_MOVE"
            self._pending_arc_color = tb.tid_to_arc_move_color[tid]
        elif tid not in tb.tid_to_y_bin and tid not in tb.tid_to_ease:
            self._pending_x_kind = ""

    def _audio_sim_prev1(self, cur_bar: int) -> float | None:
        if self.s1_matrix is None:
            return None
        prev_bar = cur_bar - 1
        if prev_bar < 0 or cur_bar >= self.s1_matrix.shape[0] or prev_bar >= self.s1_matrix.shape[1]:
            return None
        val = float(self.s1_matrix[cur_bar, prev_bar])
        return val if np.isfinite(val) else None

    def _is_long_range_echo_bar(self, cur_bar: int) -> bool:
        """Return True iff `cur_bar` has a strong earlier phrase match in `sp4_matrix` (lag >= min_lag)."""
        if self.sp4_matrix is None:
            return False
        min_lag = int(self.cfg.long_echo_min_lag)
        if cur_bar < min_lag or cur_bar >= self.sp4_matrix.shape[0]:
            return False
        hi_col = min(cur_bar - min_lag + 1, self.sp4_matrix.shape[1])
        if hi_col <= 0:
            return False
        row = self.sp4_matrix[cur_bar, :hi_col]
        if row.size == 0:
            return False
        m = float(np.nanmax(row))
        return np.isfinite(m) and m >= float(self.cfg.long_echo_protect_thresh)

    @staticmethod
    def _retemper_group_inplace(
        row_logits: torch.Tensor,
        group_tids: Sequence[int],
        penalties: dict[int, float],
        *,
        base_temp: float,
        target_temp: float,
    ) -> bool:
        """Apply exact logsumexp-preserving group re-tempering and per-token penalties.

        Invariant:
          Let Z = logsumexp_{k in G_allowed}(l_k / base_temp).
          After modifying l_k -> l'_k for k in G_allowed,
          logsumexp_{k in G_allowed}(l'_k / base_temp) == Z exactly!
          Thus total group probability P(G) vs all other tokens outside G is 100% preserved.
        """
        idx = torch.tensor(group_tids, dtype=torch.long, device=row_logits.device)
        vals = row_logits.index_select(0, idx).float()
        finite_mask = torch.isfinite(vals)
        if int(finite_mask.sum().item()) < 2:
            return False

        # Apply penalties only to allowed tokens; if all allowed tokens receive identical penalty,
        # skip penalty (only re-tempering applies).
        has_pen = False
        pen_vec = torch.zeros_like(vals)
        if penalties:
            for pos_i, tid in enumerate(group_tids):
                p = penalties.get(tid, 0.0)
                if p != 0.0 and bool(finite_mask[pos_i].item()):
                    pen_vec[pos_i] = p
                    has_pen = True

        if (not has_pen) and abs(target_temp - base_temp) < 1e-6:
            return False

        # Exact group logsumexp at base_temp
        base_scaled = torch.where(finite_mask, vals / base_temp, torch.full_like(vals, float("-inf")))
        z_orig = torch.logsumexp(base_scaled, dim=0)

        new_scaled = torch.where(
            finite_mask,
            (vals - pen_vec) / target_temp,
            torch.full_like(vals, float("-inf")),
        )
        z_new = torch.logsumexp(new_scaled, dim=0)
        adj_vals = torch.where(
            finite_mask,
            (new_scaled - z_new + z_orig) * base_temp,
            vals,
        ).to(dtype=row_logits.dtype)
        row_logits.index_copy_(0, idx, adj_vals)
        return True

    def apply_to_row(
        self,
        row_logits: torch.Tensor,
        base_state: WindowConstraintState,
    ) -> None:
        """In-place decoupled anti-snowball & echo-protected placement calibration after FSM masking."""
        cfg = self.cfg
        if not cfg.enabled or base_state.finished:
            return
        cur_bar = self._cur_bar
        if cur_bar < self.start_bar:
            return

        has_decoupled = (
            cfg.non_echo_place_temp is not None
            or cfg.non_echo_arc_geom_temp is not None
            or cfg.subbar_tap_osc_penalty > 0.0
            or cfg.subbar_arc_osc_penalty > 0.0
        )
        prev_rec = self._bar_records.get(cur_bar - 1)
        rec_l2 = self._bar_records.get(cur_bar - 2) if cfg.enable_multilag else None
        rec_l4 = self._bar_records.get(cur_bar - 4) if cfg.enable_multilag else None
        if prev_rec is None and rec_l2 is None and rec_l4 is None and not has_decoupled:
            return

        expect = base_state.expect
        if expect == "NEED_STRUCT":
            return
        if expect not in (
            "READY",
            "ARCTAP_X",
            "ARCTAP_Y",
            "ARC_START_X",
            "ARC_START_Y",
            "ARC_MOVE_EASE",
            "ARC_MOVE_X",
            "ARC_MOVE_Y",
        ):
            return

        pos = self._cur_pos
        abs_tk = cur_bar * 96 + pos
        is_long_echo = self._is_long_range_echo_bar(cur_bar)
        prev_run_f1, prev_run_is_same = self._bar_run_info.get(cur_bar - 1, (0.0, False))
        active_run_l1 = (prev_rec is not None) and (prev_run_f1 >= cfg.prev_run_sim_thresh)

        # Multi-lag (lag=2, lag=4) cycle detection:
        # - Preserves first 2+2 mirror phrase dual (`A-B -> M(A)-M(B)`) and first 4+4 phrase dual (`A4 -> M(A4)`),
        # - Triggers full cycle breaker as soon as a 2-bar or 4-bar pattern enters a 3rd repetition or repeats
        #   an already locally repetitive source block.
        active_run_l2 = False
        l2_same_pen = 0.0
        l2_mir_pen = 0.0
        if cfg.enable_multilag and rec_l2 is not None and (cfg.lag2_same_penalty > 0.0 or cfg.lag2_mirror_penalty > 0.0):
            f1_13, same_13 = self._pair_coarse_sim(cur_bar - 3, cur_bar - 1)
            if f1_13 >= cfg.lag2_cycle_sim_thresh:
                f1_24, _ = self._pair_coarse_sim(cur_bar - 4, cur_bar - 2)
                if f1_24 >= cfg.lag2_cycle_sim_thresh:
                    # 2 full cycles (A-B-A-B) already completed -> break 3rd cycle in both orientations
                    active_run_l2 = True
                    l2_same_pen = float(cfg.lag2_same_penalty)
                    l2_mir_pen = float(cfg.lag2_mirror_penalty)
                elif same_13:
                    # Verbatim same-orientation `A - B - A` (not a mirror dual): discourage verbatim `B`, leave `M(B)` open
                    l2_same_pen = 0.85 * float(cfg.lag2_same_penalty)
                else:
                    # Legitimate 2+2 mirror dual `A - B - M(A)`: only gently nudge away from verbatim `B`, leave `M(B)` untouched
                    l2_same_pen = 0.50 * float(cfg.lag2_same_penalty)

        active_run_l4 = False
        l4_same_pen = 0.0
        l4_mir_pen = 0.0
        if cfg.enable_multilag and rec_l4 is not None and (cfg.lag4_same_penalty > 0.0 or cfg.lag4_mirror_penalty > 0.0):
            f1_15, _ = self._pair_coarse_sim(cur_bar - 5, cur_bar - 1)
            if f1_15 >= cfg.lag4_cycle_sim_thresh:
                f1_48, _ = self._pair_coarse_sim(cur_bar - 8, cur_bar - 4)
                f1_45, _ = self._pair_coarse_sim(cur_bar - 5, cur_bar - 4)
                f1_46, _ = self._pair_coarse_sim(cur_bar - 6, cur_bar - 4)
                if (
                    f1_48 >= cfg.lag4_cycle_sim_thresh
                    or f1_45 >= cfg.prev_run_sim_thresh
                    or f1_46 >= cfg.lag2_cycle_sim_thresh
                ):
                    active_run_l4 = True
                    l4_same_pen = float(cfg.lag4_same_penalty)
                    l4_mir_pen = float(cfg.lag4_mirror_penalty)

        active_cycle = active_run_l1 or active_run_l2 or active_run_l4

        # Cross-section chorus echo protection: keep strong chorus echoes strictly at base_temperature
        # UNLESS an active local repeat cycle fuse (`active_cycle`) has triggered!
        has_any_cycle_pen = (
            cfg.same_penalty_active_run > 0.0
            or cfg.mirror_penalty_active_run > 0.0
            or cfg.lag2_same_penalty > 0.0
            or cfg.lag4_same_penalty > 0.0
        )
        if is_long_echo:
            if not (active_cycle and has_any_cycle_pen):
                self.echo_protected_steps += 1
                return
            self.echo_fuse_broken_steps += 1

        sim1 = self._audio_sim_prev1(cur_bar) if prev_rec is not None else None
        low_aud = (sim1 is not None) and (sim1 < cfg.low_audio_sim_thresh)
        high_aud = (sim1 is not None) and (sim1 >= cfg.high_audio_sim_thresh)

        # Compute targeted lag=1 same-direction & conditional mirror penalties (only when prev_rec exists)
        if prev_rec is None:
            same_pen = 0.0
            mir_pen = 0.0
        elif active_run_l1:
            same_pen = cfg.same_penalty_active_run + (cfg.same_run_extra_penalty if prev_run_is_same else 0.0)
            mir_pen = cfg.mirror_penalty_active_run
        elif low_aud:
            same_pen = cfg.same_penalty_low_aud
            mir_pen = cfg.mirror_penalty_low_aud
        elif high_aud:
            same_pen = cfg.same_penalty_high_aud
            mir_pen = cfg.mirror_penalty_high_aud
        else:
            same_pen = 0.5 * (cfg.same_penalty_low_aud + cfg.same_penalty_high_aud)
            mir_pen = 0.5 * (cfg.mirror_penalty_low_aud + cfg.mirror_penalty_high_aud)

        lag_sources: list[tuple[_BarRecord, float, float, bool]] = []
        if prev_rec is not None and (same_pen > 0.0 or mir_pen > 0.0):
            lag_sources.append((prev_rec, float(same_pen), float(mir_pen), False))
        if rec_l2 is not None and (l2_same_pen > 0.0 or l2_mir_pen > 0.0):
            lag_sources.append((rec_l2, float(l2_same_pen), float(l2_mir_pen), True))
        if rec_l4 is not None and (l4_same_pen > 0.0 or l4_mir_pen > 0.0):
            lag_sources.append((rec_l4, float(l4_same_pen), float(l4_mir_pen), True))

        pen_sym = bool(cfg.penalize_symmetric_in_cycle and active_cycle)
        is_tok0 = self._bar_place_rank < cfg.tok0_count
        tb = self.tables
        eff_long_echo = is_long_echo and not active_cycle
        base_place_t = (
            float(cfg.non_echo_place_temp)
            if (cfg.non_echo_place_temp is not None and not eff_long_echo)
            else float(cfg.base_temperature)
        )
        base_geom_t = (
            float(cfg.non_echo_arc_geom_temp)
            if (cfg.non_echo_arc_geom_temp is not None and not eff_long_echo)
            else float(cfg.base_temperature)
        )

        def _pick_place_temp(has_pen: bool) -> float:
            if eff_long_echo:
                return float(cfg.base_temperature)
            if is_tok0 and (active_cycle or low_aud):
                return max(float(cfg.tok0_place_temp), base_place_t)
            if active_cycle or (low_aud and has_pen):
                return max(float(cfg.mid_place_temp), base_place_t)
            return base_place_t

        if expect == "READY":
            # 1) TAP_1..4 group (lag in {1,2,4} + optional sub-bar 2-step ping-pong penalty)
            tap_pens: dict[int, float] = {}
            used_multilag = False
            for src_rec, s_p, m_p, is_ml in lag_sources:
                src_taps = src_rec.pos_taps.get(pos)
                if not src_taps:
                    continue
                for lane in src_taps:
                    mir_lane = 5 - lane
                    if mir_lane not in src_taps:
                        if s_p > 0.0:
                            tid_s = tb.tap_lane_to_tid[lane]
                            tap_pens[tid_s] = max(tap_pens.get(tid_s, 0.0), s_p)
                            used_multilag = used_multilag or is_ml
                        if m_p > 0.0:
                            tid_m = tb.tap_lane_to_tid[mir_lane]
                            tap_pens[tid_m] = max(tap_pens.get(tid_m, 0.0), m_p)
                            used_multilag = used_multilag or is_ml
                    elif pen_sym and len(src_taps) < 4:
                        sym_p = 0.5 * (s_p + m_p)
                        if sym_p > 0.0:
                            tid_s = tb.tap_lane_to_tid[lane]
                            tap_pens[tid_s] = max(tap_pens.get(tid_s, 0.0), sym_p)
                            used_multilag = used_multilag or is_ml
            sub_tap_hit = False
            if (not eff_long_echo) and cfg.subbar_tap_osc_penalty > 0.0 and len(self._recent_taps) >= 2:
                prev_distinct: list[tuple[int, int]] = []
                for tk_p, ln_p in reversed(self._recent_taps):
                    if tk_p < abs_tk and (not prev_distinct or tk_p < prev_distinct[-1][0]):
                        prev_distinct.append((tk_p, ln_p))
                        if len(prev_distinct) == 2:
                            break
                if len(prev_distinct) == 2:
                    (_, ln1), (tk2, ln2) = prev_distinct[0], prev_distinct[1]
                    if (abs_tk - tk2) <= cfg.subbar_max_gap_ticks and ln1 != ln2:
                        tid_osc = tb.tap_lane_to_tid[ln2]
                        tap_pens[tid_osc] = tap_pens.get(tid_osc, 0.0) + float(cfg.subbar_tap_osc_penalty)
                        sub_tap_hit = True
            tap_temp = _pick_place_temp(bool(tap_pens))
            if self._retemper_group_inplace(
                row_logits, self._tap_tids, tap_pens, base_temp=cfg.base_temperature, target_temp=tap_temp
            ):
                if used_multilag:
                    self.multilag_penalties_applied += 1
                if sub_tap_hit:
                    self.subbar_penalties_applied += 1

            # 2) HOLD_START_1..4 group
            hold_pens: dict[int, float] = {}
            used_ml_h = False
            for src_rec, s_p, m_p, is_ml in lag_sources:
                src_holds = src_rec.pos_holds.get(pos)
                if not src_holds:
                    continue
                for lane in src_holds:
                    mir_lane = 5 - lane
                    if mir_lane not in src_holds:
                        if s_p > 0.0:
                            tid_s = tb.hold_start_lane_to_tid[lane]
                            hold_pens[tid_s] = max(hold_pens.get(tid_s, 0.0), s_p)
                            used_ml_h = used_ml_h or is_ml
                        if m_p > 0.0:
                            tid_m = tb.hold_start_lane_to_tid[mir_lane]
                            hold_pens[tid_m] = max(hold_pens.get(tid_m, 0.0), m_p)
                            used_ml_h = used_ml_h or is_ml
                    elif pen_sym and len(src_holds) < 4:
                        sym_p = 0.5 * (s_p + m_p)
                        if sym_p > 0.0:
                            tid_s = tb.hold_start_lane_to_tid[lane]
                            hold_pens[tid_s] = max(hold_pens.get(tid_s, 0.0), sym_p)
                            used_ml_h = used_ml_h or is_ml
            hold_temp = _pick_place_temp(bool(hold_pens))
            if self._retemper_group_inplace(
                row_logits, self._hold_tids, hold_pens, base_temp=cfg.base_temperature, target_temp=hold_temp
            ):
                if used_ml_h:
                    self.multilag_penalties_applied += 1

            # 3) ARC_START_0/1 group (color only — preserves total ARC_START prob!)
            if cfg.penalize_arc_color or (abs(base_place_t - cfg.base_temperature) > 1e-6):
                col_pens: dict[int, float] = {}
                used_ml_c = False
                if cfg.penalize_arc_color:
                    for src_rec, s_p, m_p, is_ml in lag_sources:
                        src_cols = src_rec.pos_arc_cols.get(pos)
                        if src_cols and len(src_cols) == 1:
                            c_only = next(iter(src_cols))
                            if s_p > 0.0:
                                tid_c = tb.arc_start_color_to_tid[c_only]
                                col_pens[tid_c] = max(col_pens.get(tid_c, 0.0), s_p)
                                used_ml_c = used_ml_c or is_ml
                            if m_p > 0.0:
                                tid_mc = tb.arc_start_color_to_tid[1 - c_only]
                                col_pens[tid_mc] = max(col_pens.get(tid_mc, 0.0), m_p)
                                used_ml_c = used_ml_c or is_ml
                col_temp = _pick_place_temp(bool(col_pens))
                if self._retemper_group_inplace(
                    row_logits, self._arc_col_tids, col_pens, base_temp=cfg.base_temperature, target_temp=col_temp
                ):
                    if used_ml_c:
                        self.multilag_penalties_applied += 1

        elif expect in ("ARCTAP_X", "ARC_START_X"):
            x_pens: dict[int, float] = {}
            used_ml_x = False
            if cfg.penalize_sky_x and lag_sources:
                band = cfg.sky_x_band_bins
                for src_rec, s_p, m_p, is_ml in lag_sources:
                    prev_xs = (
                        src_rec.pos_arctap_x.get(pos)
                        if expect == "ARCTAP_X"
                        else src_rec.pos_arc_start_x.get(pos)
                    )
                    if not prev_xs:
                        continue
                    for xb in prev_xs:
                        if cfg.skip_center_x and abs(xb - self._center_x_bin) <= 1:
                            continue
                        mir_xb = self._max_x_bin - xb
                        is_sym_pair = any(abs(ox - mir_xb) <= 1 for ox in prev_xs)
                        if is_sym_pair and not pen_sym:
                            continue
                        eff_s = (0.5 * (s_p + m_p)) if is_sym_pair else s_p
                        eff_m = (0.5 * (s_p + m_p)) if is_sym_pair else m_p
                        for d in range(-band, band + 1):
                            weight = 1.0 - (abs(d) / float(band + 1))
                            if eff_s > 0.0:
                                nx = xb + d
                                if 0 <= nx <= self._max_x_bin:
                                    tid_x = int(tb.x_bin_to_tid[nx])
                                    x_pens[tid_x] = max(x_pens.get(tid_x, 0.0), eff_s * weight)
                                    used_ml_x = used_ml_x or is_ml
                            if eff_m > 0.0:
                                mx = mir_xb + d
                                if 0 <= mx <= self._max_x_bin:
                                    tid_mx = int(tb.x_bin_to_tid[mx])
                                    x_pens[tid_mx] = max(x_pens.get(tid_mx, 0.0), eff_m * weight)
                                    used_ml_x = used_ml_x or is_ml

            x_temp = _pick_place_temp(bool(x_pens))
            if (cfg.penalize_sky_x or abs(x_temp - cfg.base_temperature) > 1e-6) and self._retemper_group_inplace(
                row_logits, self._x_tids, x_pens, base_temp=cfg.base_temperature, target_temp=x_temp
            ):
                if used_ml_x:
                    self.multilag_penalties_applied += 1

        elif expect == "ARC_MOVE_X":
            x_pens = {}
            sub_arc_hit = False
            if (not eff_long_echo) and cfg.subbar_arc_osc_penalty > 0.0 and self._pending_arc_color in (0, 1):
                hist = self._arc_x_hist[self._pending_arc_color]
                if len(hist) >= 2:
                    tk1, x1 = hist[-1]
                    _, x2 = hist[-2]
                    if (abs_tk - tk1) > 0 and (abs_tk - tk1) <= cfg.subbar_max_gap_ticks and abs(x1 - x2) >= 2:
                        for d in (-1, 0, 1):
                            nx = x2 + d
                            if 0 <= nx <= self._max_x_bin:
                                w = 1.0 if d == 0 else 0.5
                                x_pens[int(tb.x_bin_to_tid[nx])] = float(cfg.subbar_arc_osc_penalty) * w
                        sub_arc_hit = True
            if self._retemper_group_inplace(
                row_logits, self._x_tids, x_pens, base_temp=cfg.base_temperature, target_temp=base_place_t
            ):
                if sub_arc_hit:
                    self.subbar_penalties_applied += 1

        elif expect == "ARCTAP_Y":
            recent = (self._heights.get(b, ()) for b in (cur_bar - 2, cur_bar - 1))
            if all(sum(flags) > 0.4 * len(flags) for flags in recent):
                self._retemper_group_inplace(
                    row_logits, self._y_tids, {tid: 0.45 for tid in self._floor_ids},
                    base_temp=cfg.base_temperature, target_temp=cfg.base_temperature
                )
        elif expect in ("ARC_START_Y", "ARC_MOVE_Y"):
            if abs(base_geom_t - cfg.base_temperature) > 1e-6:
                self._retemper_group_inplace(
                    row_logits, self._y_tids, {}, base_temp=cfg.base_temperature, target_temp=base_geom_t
                )

        elif expect == "ARC_MOVE_EASE":
            if abs(base_geom_t - cfg.base_temperature) > 1e-6:
                self._retemper_group_inplace(
                    row_logits, self._ease_tids, {}, base_temp=cfg.base_temperature, target_temp=base_geom_t
                )
