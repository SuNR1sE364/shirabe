"""Zero-training Stage-1-guided constrained decoding for ShirabeModel.

Locks new chart onsets (TAP / ARCTAP / HOLD_START / ARC_START) onto the musically
snapped ticks from a WindowRhythmPlan while allowing Stage-2/3 to freely design
patterns, coordinates, arc bends (ARC_MOVE), and hold/arc releases.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from .constrained_decoding import (
    ConstrainedLogitsProcessor,
    WindowConstraintState,
)
from .rhythm_plan import PlannedOnset, WindowRhythmPlan
from .validator import arc_density_fault, lane_to_arc_x

if TYPE_CHECKING:
    from .anti_snowball import AntiSnowballTracker


@dataclass(frozen=True)
class RhythmGuidanceConfig:
    """Controls how Stage-1 WindowRhythmPlan guides Stage-2/3 decoding."""

    lock_onsets: bool = True
    allow_arc_accent: bool = False
    allow_inter_onset_sustain: bool = True


class RhythmGuidedWindowState:
    """Wraps WindowConstraintState with Stage-1 rhythm locking and soft logit hints."""

    def __init__(
        self,
        base_state: WindowConstraintState,
        plan: WindowRhythmPlan,
        guidance: RhythmGuidanceConfig | None = None,
    ):
        if plan.num_bars != base_state.expected_bars:
            raise ValueError(
                f"Rhythm plan bars ({plan.num_bars}) != window expected_bars ({base_state.expected_bars})"
            )
        self.base = base_state
        self.plan = plan
        self.guidance = guidance or RhythmGuidanceConfig()
        self.tables = base_state.tables

        self.plan_by_bar: list[dict[int, PlannedOnset]] = plan.by_bar()
        self.plan_positions_by_bar: list[list[int]] = [sorted(d) for d in self.plan_by_bar]
        ordered_onsets = sorted(
            (
                (o.bar - plan.start_bar, o.pos, int(o.time_ms))
                for o in plan.onsets
                if 0 <= (o.bar - plan.start_bar) < plan.num_bars
            ),
            key=lambda x: (x[0], x[1]),
        )
        self._plan_times_ms: list[int] = [t for _, _, t in ordered_onsets]
        self._plan_time_index: dict[tuple[int, int], int] = {
            (b, p): idx for idx, (b, p, _) in enumerate(ordered_onsets)
        }

        # Precompute token-class boolean masks
        tb = self.tables
        v = tb.vocab_size
        self._new_onset_mask = np.zeros(v, dtype=bool)
        for tid in tb.tap_lane_to_tid.values():
            self._new_onset_mask[tid] = True
        for tid in tb.hold_start_lane_to_tid.values():
            self._new_onset_mask[tid] = True
        for tid in tb.arc_start_color_to_tid.values():
            self._new_onset_mask[tid] = True
        self._new_onset_mask[tb.arctap_id] = True

        self._sustain_mask = np.zeros(v, dtype=bool)
        for tid in tb.hold_end_lane_to_tid.values():
            self._sustain_mask[tid] = True
        for tid in tb.arc_move_color_to_tid.values():
            self._sustain_mask[tid] = True
        for tid in tb.arc_end_color_to_tid.values():
            self._sustain_mask[tid] = True

        self._hold_start_tids = np.array(list(tb.hold_start_lane_to_tid.values()), dtype=np.int64)
        self._arc_start_tids = np.array(list(tb.arc_start_color_to_tid.values()), dtype=np.int64)
        self._tap_tids = np.array(list(tb.tap_lane_to_tid.values()), dtype=np.int64)

        if plan.start_bar != base_state.start_bar:
            raise ValueError("Rhythm plan start does not match window")
        self.remaining = np.zeros((plan.num_bars, tb.ticks_per_bar), dtype=np.int64)
        for onset in plan.onsets:
            b, p = onset.bar - plan.start_bar, onset.pos
            if not (0 <= b < plan.num_bars and 0 <= p < tb.ticks_per_bar
                    and base_state._bar_min_valid_pos[b] <= p <= base_state._bar_max_valid_pos[b]):
                raise ValueError(f"Planned tick outside legal interval: {onset}")
            self.remaining[b, p] = 1
        if base_state.sustain is not None:
            lo = plan.start_bar * tb.ticks_per_bar
            view = base_state.sustain.view
            hi = lo + self.remaining.size
            if not view.valid[lo:hi].all():
                raise ValueError("Sustain window crosses masked supervision")
            if not np.array_equal(self.remaining.ravel(), view.hard[lo:hi]):
                raise ValueError("Strict onsets differ from sustain heads plus other_onset")
        self.remaining = self.remaining.ravel()[::-1].cumsum()[::-1].reshape(self.remaining.shape)

        # Current-tick tracking
        self.cur_tick_new_onsets: int = 0
        self.plan_fallback_count: int = 0
        # Mask queries can be repeated. Commit only on the first new onset of each planned tick.
        self._pending_budget = None
        self._forced_run = 0
        self._longest_forced_run = 0
        self._forced_taps = 0
        self._min_slack = None
        self._restrictions = []

    def budget_diagnostics(self) -> dict:
        return {
            "budget_hit": self.base.budget_hit,
            "budget_forced_tap_count": self._forced_taps,
            "budget_forced_tap_run": self._longest_forced_run,
            "first_budget_restricted_bar": self._restrictions[0]["bar"] if self._restrictions else None,
            "remaining_budget_slack": self._min_slack,
            "budget_restrictions": list(self._restrictions),
        }

    @property
    def finished(self) -> bool:
        return self.base.finished

    def _next_planned_pos(self, b_idx: int, cur_pos: int) -> int | None:
        for p in self.plan_positions_by_bar[b_idx]:
            if p > cur_pos:
                return p
        return None

    def get_allowed_mask(self, steps_remaining: int) -> np.ndarray:
        st, tb = self.base, self.tables
        self._pending_budget = None
        base = st.get_allowed_mask(steps_remaining)
        self.base_mask = base
        if not self.guidance.lock_onsets or st.finished:
            return base
        max_hands = st.cfg.max_hands if st.cfg.enforce_physics else None
        sh_distances = [d for d in (st.cfg.single_hand_step_dist, st.cfg.single_hand_span_dist) if d is not None]
        sh_disp_thresh = min(sh_distances) + 1e-9 if sh_distances else None

        def _next_onset_ms_after(bar_idx: int, pos_idx: int, incl_cur: bool) -> int | None:
            if incl_cur:
                o = self.plan_by_bar[bar_idx].get(pos_idx)
                if o is not None:
                    return int(o.time_ms)
            idx = self._plan_time_index.get((bar_idx, pos_idx))
            if idx is not None:
                return self._plan_times_ms[idx + 1] if (idx + 1) < len(self._plan_times_ms) else None
            # pos_idx is not a planned tick (e.g. NEED_BAR or inter-onset POS): find first planned tick after it
            for kb in range(bar_idx, self.plan.num_bars):
                for kp in self.plan_positions_by_bar[kb]:
                    if kb > bar_idx or kp > pos_idx:
                        return int(self.plan_by_bar[kb][kp].time_ms)
            return None

        def _sustain_blocked_for_target(
            start_ms: int,
            target_ms: int,
            *,
            exclude_hold_lane: int | None = None,
            extra_note: tuple[int, float, float, int | None] | None = None,
        ) -> bool:
            """Return True if sustain covering start_ms already has a fast pair that blocks every coordinate for target_ms."""
            pair = st.extract_sustain_fast_pair(
                start_ms,
                target_ms,
                exclude_hold_lane=exclude_hold_lane,
                extra_note=extra_note,
            )
            if pair is None:
                return False
            _, x0, y0, _, x1, y1 = pair
            return sh_disp_thresh is None or math.hypot(x1 - x0, y1 - y0) > sh_disp_thresh

        def _nonfinal_release_reserve(
            active_holds_map: dict[int, int],
            active_arcs_map: dict[int, int],  # color -> start_ms
            moved_arcs: set[int],
            target_ms: int | None,
            allow_moved_end: bool,
            extra_note: tuple[int, float, float, int | None] | None = None,
        ) -> int:
            if target_ms is None:
                return 0
            cost = 0
            rem_holds = 0
            rem_moved = 0
            rem_unmoved = 0
            for hl, hs in active_holds_map.items():
                if _sustain_blocked_for_target(hs, target_ms, exclude_hold_lane=hl, extra_note=extra_note):
                    cost += 1
                else:
                    rem_holds += 1
            for c, a_start in active_arcs_map.items():
                is_mv = allow_moved_end and (c in moved_arcs)
                if _sustain_blocked_for_target(a_start, target_ms, extra_note=extra_note):
                    cost += 1 if is_mv else 5
                elif is_mv:
                    rem_moved += 1
                else:
                    rem_unmoved += 1
            if max_hands is not None and (rem_holds + rem_moved + rem_unmoved) >= max_hands:
                cost += 1 if (rem_holds > 0 or rem_moved > 0) else 5
            return cost

        if st.expect in ("NEED_BAR", "NEED_STRUCT"):
            total_onsets = int(self.remaining[max(0, st.bars_emitted - 1), 0])
            minimum = (st.expected_bars - st.bars_emitted) * st.bar_cost + 1 + 2 * total_onsets
            minimum += int(st.expect == "NEED_STRUCT")
            _, _, _, cost0, _, _ = st._compute_closure_requirements()
            if st.must_close_before_eos:
                minimum += cost0 + int(cost0 > 0 and not self.plan.onsets)
            else:
                first_ms = self._plan_times_ms[0] if self._plan_times_ms else None
                arc_starts0 = {c: info.start_ms for c, info in st.physics.active_arcs.items()}
                minimum += _nonfinal_release_reserve(st.physics.active_holds, arc_starts0, set(), first_ms, False)
            if steps_remaining < minimum:
                raise ValueError(f"Infeasible plan: need >= {minimum}, remaining={steps_remaining}")
            return base
        if st.expect != "READY":
            return base  # complete compound event already reserved at its head

        b, p = st.bars_emitted - 1, st.last_pos
        planned = p in self.plan_by_bar[b]
        due = planned and not self.cur_tick_new_onsets and not (
            self.guidance.allow_arc_accent and st.cur_tick_arc_moved
        )
        future = int(self.remaining[b, max(p, 0)]) - int(planned)
        # Each future onset needs POS + at least one TAP. A closure can share
        # that POS, even across BAR. Reprice every candidate after committing it.
        tail = (st.expected_bars - st.bars_emitted) * st.bar_cost + 1 + 2 * future
        spare = steps_remaining - tail
        holds, moved, unmoved, close, needs_pos, _ = st._compute_closure_requirements()
        active = bool(close)
        final = st.must_close_before_eos
        cur_ms = st._cur_ms()
        target_ms_now = _next_onset_ms_after(b, p, incl_cur=due)
        target_ms_future = _next_onset_ms_after(b, p, incl_cur=False)
        cur_holds = st.physics.active_holds
        cur_arcs = {c: info.start_ms for c, info in st.physics.active_arcs.items()}
        cur_moved = st.cur_tick_arc_moved

        if final:
            # The closure reserve already pays for releasing blocked sustains.
            # Release actions must also leave one token for the due onset.
            reserve = close + int(needs_pos and not future)
        else:
            close = 0
            reserve = _nonfinal_release_reserve(cur_holds, cur_arcs, cur_moved, target_ms_now, True)
        mask = base.copy()
        if not planned:
            mask[self._new_onset_mask] = False
        else:
            if final:
                if spare < 1 + reserve:
                    mask[self._tap_tids] = False
                if spare < 3 + reserve:
                    mask[tb.arctap_id] = False
                if spare < 1 + close + 1 + int(not future):
                    mask[self._hold_start_tids] = False
                if spare < 3 + close + 5 + int(not future):
                    mask[self._arc_start_tids] = False
            else:
                for lane, tid in tb.tap_lane_to_tid.items():
                    if not mask[tid]:
                        continue
                    r_after = _nonfinal_release_reserve(
                        cur_holds, cur_arcs, cur_moved, target_ms_future, True,
                        extra_note=(cur_ms, lane_to_arc_x(lane), 0.0, None),
                    )
                    if spare < 1 + r_after:
                        mask[tid] = False
                if mask[tb.arctap_id]:
                    # Worst-case displaced ArcTap must still leave enough budget to close any triggered sustain
                    r_after_at = _nonfinal_release_reserve(
                        cur_holds, cur_arcs, cur_moved, target_ms_future, True,
                        extra_note=(cur_ms, 100.0, 100.0, None),
                    )
                    if spare < 3 + r_after_at:
                        mask[tb.arctap_id] = False
                for lane, tid in tb.hold_start_lane_to_tid.items():
                    if not mask[tid]:
                        continue
                    h_after = {**cur_holds, lane: cur_ms}
                    r_after = _nonfinal_release_reserve(
                        h_after, cur_arcs, cur_moved, target_ms_future, True,
                        extra_note=(cur_ms, lane_to_arc_x(lane), 0.0, lane),
                    )
                    if spare < 1 + r_after:
                        mask[tid] = False
                for color, tid in tb.arc_start_color_to_tid.items():
                    if not mask[tid]:
                        continue
                    a_after = {**cur_arcs, color: cur_ms}
                    r_after = _nonfinal_release_reserve(cur_holds, a_after, cur_moved, target_ms_future, True)
                    if spare < 3 + r_after:
                        mask[tid] = False

        for lane, tid in tb.hold_end_lane_to_tid.items():
            if not mask[tid]:
                continue
            if final:
                r_after = reserve - 1
            else:
                h_after = {k: v for k, v in cur_holds.items() if k != lane}
                r_after = _nonfinal_release_reserve(h_after, cur_arcs, cur_moved, target_ms_now, True)
            if spare < 1 + r_after + int(due):
                mask[tid] = False
        for color, tid in tb.arc_end_color_to_tid.items():
            if not mask[tid]:
                continue
            if final:
                r_after = reserve - 1
            else:
                a_after = {k: v for k, v in cur_arcs.items() if k != color}
                m_after = cur_moved - {color}
                r_after = _nonfinal_release_reserve(cur_holds, a_after, m_after, target_ms_now, True)
            if spare < 1 + r_after + int(due):
                mask[tid] = False
        for color, tid in tb.arc_move_color_to_tid.items():
            if not mask[tid]:
                continue
            first_move = color not in cur_moved
            due_after = due and not self.guidance.allow_arc_accent
            if final:
                move_after = reserve - (4 if first_move else 0)
            else:
                t_after = target_ms_now if due_after else target_ms_future
                move_after = _nonfinal_release_reserve(cur_holds, cur_arcs, cur_moved | {color}, t_after, True)
            if spare < 4 + move_after + int(due_after):
                mask[tid] = False

        mask[tb.pos_to_tid] = False
        mask[tb.bar_id] = mask[tb.eos_id] = False
        if not due and (p < 0 or st.events_at_cur_pos or not mask.any()):
            nxt = self._next_planned_pos(b, p)
            bar_tick0 = (st.start_bar + b) * tb.ticks_per_bar
            if st.sustain is not None:
                # Mandatory stops must bypass the voluntary ARC_MOVE density filter.
                cur_tick = bar_tick0 + p
                stop_tick = bar_tick0 + (tb.ticks_per_bar if nxt is None else nxt)
                for (kind, ch), uid in st.physics.sustain_ids.items():
                    end_tick = st.sustain.by_id[uid].end_tick
                    if cur_tick < end_tick < stop_tick:
                        stop_tick = end_tick
                    if kind == "arc" and uid in st.sustain.needs_mid_move:
                        arc = st.physics.active_arcs.get(ch)
                        if arc is not None and arc.last_ms <= arc.start_ms:
                            deadline = st.sustain.mid_move_deadline[uid]
                            if cur_tick < deadline < stop_tick:
                                stop_tick = deadline
                if stop_tick < bar_tick0 + tb.ticks_per_bar:
                    nxt = stop_tick - bar_tick0
            later_close = (
                (holds + 5 * (moved + unmoved))
                if final
                else _nonfinal_release_reserve(cur_holds, cur_arcs, set(), target_ms_future, False)
            )
            if nxt is None:
                if spare >= later_close + int(final and later_close > 0 and not future):
                    mask[tb.bar_id] = base[tb.bar_id]
                    mask[tb.eos_id] = base[tb.eos_id]
                stop = tb.ticks_per_bar
            else:
                if spare >= later_close:
                    mask[tb.pos_to_tid[nxt]] = base[tb.pos_to_tid[nxt]]
                stop = nxt
            extra_event = 0 if final else (1 if holds else 4)
            if active and self.guidance.allow_inter_onset_sustain and spare >= 1 + later_close + extra_event:
                bar_ms_row = st._tick_ms_table[b]
                has_unplanned_hold = bool(holds) and (
                    st.sustain is None
                    or any(("hold", l) not in st.physics.sustain_ids for l in cur_holds)
                )
                if cur_arcs and not has_unplanned_hold:
                    # Strictly restrict voluntary interior ARC_MOVE ticks to standard musical
                    # subdivisions (16th=6t or 12th=8t) with >=6t & >=65ms spacing and passing
                    # both 1-beat and 500ms anti-twitch density guards.
                    valid_grid_qs: list[int] = []
                    fallback_qs: list[int] = []
                    for q in range(p + 1, stop):
                        tid_q = tb.pos_to_tid[q]
                        if not base[tid_q]:
                            continue
                        q_tick = bar_tick0 + q
                        q_ms = int(bar_ms_row[q])
                        density_ok = any(
                            not arc_density_fault(
                                st.physics.arc_history.get(c, ()), q_tick, False, time_ms=q_ms
                            )
                            for c in cur_arcs
                        )
                        if not density_ok:
                            continue
                        fallback_qs.append(q)
                        if (q % 6 != 0) and (q % 8 != 0):
                            continue
                        spacing_ok = any(
                            (q_tick - st.physics.active_arcs[c].last_tick >= 6)
                            and (q_ms - st.physics.active_arcs[c].last_ms >= 65)
                            and (
                                not arc_density_fault(
                                    st.physics.arc_history.get(c, ()), q_tick, False, time_ms=q_ms
                                )
                            )
                            for c in cur_arcs
                        )
                        if spacing_ok:
                            valid_grid_qs.append(q)
                    chosen_qs = valid_grid_qs
                    if not chosen_qs and fallback_qs and (not mask.any()):
                        # Only unlock non-grid interior tick if an unclosed arc has zero other legal exits
                        chosen_qs = [fallback_qs[-1]]
                    for q in chosen_qs:
                        mask[tb.pos_to_tid[q]] = True
                else:
                    for q in range(p + 1, stop):
                        tid_q = tb.pos_to_tid[q]
                        if base[tid_q]:
                            mask[tid_q] = True

        if not mask.any():
            raise ValueError(
                f"Infeasible plan at bar={st.start_bar+b} pos={p} due={due} future={future} "
                f"remaining={steps_remaining} physics={st.physics} diagnostics={st.get_diagnostics()}"
            )
        if due and mask[self._new_onset_mask].any():
            slack = spare - reserve - 1  # after committing the cheapest onset, a single Tap
            lost = []
            # ARC_START + MOVE + END + separate closing POS costs at most 8 more
            # tokens than Tap. Only near this bound can budget mask an onset type.
            max_extra = 8
            if slack < max_extra:
                # At a planned tick the unrestricted new-onset choices are precisely
                # the physical mask. Probe without mutating base pending guard flags.
                physical = st.probe_allowed_mask(steps_remaining + max_extra)
                lost = [tb.vocab.id_to_token[i] for i in np.flatnonzero(
                    physical & self._new_onset_mask & ~mask)]
            only_taps = bool(lost) and all(int(i) in tb.tid_to_tap_lane for i in np.flatnonzero(mask))
            self._pending_budget = (slack, lost, only_taps)
        return mask

    def step(self, token_id: int) -> None:
        tb = self.tables
        tid = int(token_id)
        prev_expect = self.base.expect
        pending, self._pending_budget = self._pending_budget, None
        if pending is not None and self._new_onset_mask[tid]:
            slack, lost, forced = pending
            self._min_slack = slack if self._min_slack is None else min(slack, self._min_slack)
            self._forced_run = self._forced_run + 1 if forced else 0
            self._longest_forced_run = max(self._longest_forced_run, self._forced_run)
            self._forced_taps += int(forced)
            if lost:
                self._restrictions.append(dict(
                    bar=self.base.start_bar + self.base.bars_emitted - 1, pos=self.base.last_pos,
                    time_ms=self.base._cur_ms(), slack=slack, forced_tap=forced, removed=lost,
                ))

        if prev_expect in ("NEED_BAR", "READY"):
            if tid == tb.bar_id or tid in tb.tid_to_pos:
                self.cur_tick_new_onsets = 0
            elif (
                tid in tb.tid_to_tap_lane
                or tid in tb.tid_to_hold_start_lane
            ):
                self.cur_tick_new_onsets += 1
        elif prev_expect in ("ARC_START_Y", "ARCTAP_Y") and tid in tb.tid_to_y_bin:
            self.cur_tick_new_onsets += 1
        self.base.step(tid)


class RhythmGuidedLogitsProcessor(ConstrainedLogitsProcessor):
    """Drop-in ConstrainedLogitsProcessor applying Stage-1 rhythm locking + soft hints."""

    def __init__(
        self,
        guided_states: Sequence[RhythmGuidedWindowState],
        anti_snowball_trackers: Sequence[AntiSnowballTracker | None] | None = None,
        *,
        track_plan_cost: bool = True,
    ):
        if not guided_states:
            raise ValueError("RhythmGuidedLogitsProcessor requires at least one state")
        self.guided_states: list[RhythmGuidedWindowState] = list(guided_states)
        super().__init__([gs.base for gs in self.guided_states])
        if anti_snowball_trackers is not None:
            if len(anti_snowball_trackers) != len(self.guided_states):
                raise ValueError(
                    f"anti_snowball_trackers len ({len(anti_snowball_trackers)}) != states ({len(self.guided_states)})"
                )
            self.anti_snowball_trackers: list[AntiSnowballTracker | None] = list(anti_snowball_trackers)
        else:
            self.anti_snowball_trackers = [None] * len(self.guided_states)
        self._has_anti_snowball: bool = any(tr is not None for tr in self.anti_snowball_trackers)
        self.track_plan_cost: bool = bool(track_plan_cost)
        self.plan_costs: list[torch.Tensor] = []
        self._stacked_costs: torch.Tensor | None = None
        # Both masks go to the same device on every step. Transfer them together.
        self._allocate_masks(pin=False)

    def _allocate_masks(self, *, pin: bool):
        self._masks_cpu = torch.empty((2 if self.track_plan_cost else 1, len(self.guided_states), self.vocab_size),
                                      dtype=torch.bool, pin_memory=pin)
        self._allowed_np = self._masks_cpu[0].numpy()
        self._base_np = self._masks_cpu[1].numpy() if self.track_plan_cost else None

    def mean_plan_cost(self, index: int) -> float:
        if not self.track_plan_cost:
            raise RuntimeError("mean_plan_cost requested with track_plan_cost=False")
        steps = self.states[index].steps_taken
        if self._stacked_costs is None:
            self._stacked_costs = torch.stack(self.plan_costs)
        return float(self._stacked_costs[:steps, index].mean())

    def prepare_masks(self, steps_remaining: int) -> torch.Tensor:
        allowed_np = self._allowed_np
        base_np = self._base_np
        for i, gs in enumerate(self.guided_states):
            try:
                allowed_np[i] = gs.get_allowed_mask(steps_remaining=steps_remaining)
            except ValueError as exc:
                exc.add_note(f"Rhythm-guided batch row={i}, start_bar={gs.base.start_bar}")
                raise
            if base_np is not None:
                base_np[i] = gs.base_mask

        return self._masks_cpu

    @staticmethod
    def apply_masks(logits: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        allowed = masks[0]
        cost = None
        if masks.size(0) == 2:
            base = masks[1]
            raw = logits.detach().float()
            cost = (
                raw.masked_fill(~base, -torch.inf).logsumexp(-1)
                - raw.masked_fill(~allowed, -torch.inf).logsumexp(-1)
            )
        return logits.masked_fill(~allowed, float("-inf")), cost

    def record_cost(self, cost: torch.Tensor) -> None:
        self._stacked_costs = None
        self.plan_costs.append(cost)

    def mask_logits(
        self,
        logits: torch.Tensor,
        steps_remaining: int,
        return_allowed_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz = len(self.guided_states)
        if logits.shape[0] != bsz:
            raise ValueError(f"Batch size mismatch: logits={logits.shape[0]}, states={bsz}")
        masks = self.prepare_masks(steps_remaining).to(device=logits.device)
        masked, cost = self.apply_masks(logits, masks)
        if cost is not None:
            self.record_cost(cost)
        if self._has_anti_snowball:
            masked = masked.clone()
            for i, (gs, tr) in enumerate(zip(self.guided_states, self.anti_snowball_trackers)):
                if tr is not None:
                    tr.apply_to_row(masked[i], gs.base)
        if return_allowed_mask:
            return masked, masks[0]
        return masked

    def step(self, next_tokens: Sequence[int]) -> None:
        if len(next_tokens) != len(self.guided_states):
            raise ValueError(f"Token count mismatch: {len(next_tokens)} vs {len(self.guided_states)}")
        for gs, tr, tid in zip(self.guided_states, self.anti_snowball_trackers, next_tokens):
            it = int(tid)
            gs.step(it)
            if tr is not None:
                tr.step(it)

    def all_finished(self) -> bool:
        return all(gs.finished for gs in self.guided_states)
