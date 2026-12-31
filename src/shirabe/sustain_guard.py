"""Optional V4 interval constraints on top of the existing physical FSM."""

from bisect import bisect_right
from collections import defaultdict

import numpy as np

from .arc_combo import generate_arc_judge_points, min_plan_hold_ticks
from .validator import arc_density_fault, prune_arc_history


class SustainGuard:
    def __init__(self, state, plan, *, use_role_head: bool = False):
        if state.start_bar < 0 or (state.start_bar + state.expected_bars) * 96 > plan.num_ticks:
            raise ValueError("Sustain plan does not cover window")
        self.plan = plan
        self.use_role_head = bool(use_role_head)
        self.timings = state.grid.to_aff_timings()
        self.heads = defaultdict(list)
        for e in plan.events:
            self.heads[e.start_tick].append(e)
        self.view = plan.window(0, plan.num_ticks)
        self.required = np.flatnonzero(self.view.hard | (self.view.E_arc + self.view.E_hold > 0))
        self.started = set()
        self.other = False
        self.bindings = {}
        self.actual_ends: dict[str, int] = {}
        # When use_role_head=True and >=2 distinct role candidates exist at a START token,
        # commit() defers binding to pending_role so the model's role_head resolves it
        # using the exact post-START decoder hidden state before the next mask query.
        self.pending_role: tuple[str, int, list[tuple[int, str | None]]] | None = None
        self.mid_move_deadline: dict[str, int] = {}
        self.needs_mid_move: set[str] = set()
        lo = state.start_bar * 96
        for e in plan.events:
            s_ms = round(state.grid.beat_to_ms((e.start_tick - state.tick_shift) / 24))
            e_ms = round(state.grid.beat_to_ms((e.end_tick - state.tick_shift) / 24))
            bpm = next(x.bpm for x in reversed(self.timings) if x.time <= max(s_ms, 0))
            hold_thresh = min_plan_hold_ticks(bpm)
            if e.kind == "hold":
                if e.end_tick - e.start_tick < hold_thresh:
                    raise ValueError(f"Hold below threshold: {e.id}")
            elif e.kind == "arc":
                # At BPM >= 255, a 2-beat (48t) planned Arc has D < 3I; a single segment would
                # downgrade to 1-Combo under official rules unless it has >=1 interior ARC_MOVE.
                pts = generate_arc_judge_points(
                    max(0, s_ms),
                    max(0, e_ms),
                    is_void=False,
                    no_input=False,
                    is_connected=False,
                    has_solid_next=False,
                    bpm=bpm,
                )
                if sum(k for _, k in pts) < 2:
                    self.needs_mid_move.add(e.id)
                    for k in range(e.end_tick - 1, e.start_tick, -1):
                        ms = round(state.grid.beat_to_ms((k - state.tick_shift) / 24))
                        if max(0, s_ms) < max(0, ms) < max(0, e_ms):
                            self.mid_move_deadline[e.id] = k
                            break
                    else:
                        raise ValueError(f"No interior millisecond for {e} ({s_ms=} {e_ms=})")

            if e.start_tick < lo:
                keys = [k for k, uid in state.physics.sustain_ids.items() if uid == e.id]
                if keys:
                    if len(keys) != 1 or keys[0][0] != e.kind or lo > e.end_tick:
                        raise ValueError(f"Invalid carry binding for {e.id}: keys={keys}, lo={lo}, end={e.end_tick}")
                    self.bindings[e.id] = keys[0][1]
                elif lo <= e.end_tick:
                    raise ValueError(f"Missing carry binding for {e.id}")
        self.by_id = {e.id: e for e in plan.events}

    def pending(self, t):
        return [e for e in self.heads.get(t, ()) if e.id not in self.started]

    def legal_role_candidates(self, st, kind: str) -> list[tuple[int, str | None]]:
        """Return distinct legal (class_id, plan_id_or_None) role choices at current tick.

        class_id: 0 = slot 0 planned, 1 = slot 1 planned, 2 = local autonomous.
        Identical simultaneous intervals (same start & end) are deduplicated canonically.
        """
        t = st._cur_tick()
        pend = self.pending(t)
        same_kind = [e for e in pend if e.kind == kind]
        cands: list[tuple[int, str | None]] = []
        seen_ends: set[int] = set()
        for e in same_kind:
            if e.end_tick not in seen_ends:
                seen_ends.add(e.end_tick)
                cands.append((e.slot, e.id))
        # A local autonomous sustain is legal on any other_onset tick (including as the
        # 2nd note of a chord after self.other is already True) whenever capacity permits.
        if self.view.other_onset[t]:
            active_now = len(st.physics.active_holds) + len(st.physics.active_arcs)
            rem_planned = len(pend)
            max_h = st.cfg.max_hands if st.cfg.max_hands is not None else 2
            has_hand_room = (active_now + rem_planned + 1) <= max_h
            if kind == "hold":
                needed_holds = sum(e.kind == "hold" for e in pend)
                free_lanes = len(st.free_ground_lanes_at_cur_pos())
                has_lane_room = free_lanes >= (needed_holds + 1)
            else:
                has_lane_room = True
            if has_hand_room and has_lane_room:
                cands.append((2, None))
        return cands

    def resolve_pending_role(self, st, role_logits_3: np.ndarray) -> None:
        """Bind a deferred ambiguous START token using 3-class role_head logits."""
        if self.pending_role is None:
            return
        kind, channel, cands = self.pending_role
        self.pending_role = None
        _, best_uid = max(cands, key=lambda item: float(role_logits_3[item[0]]))
        if best_uid is None:
            self.other = True
        else:
            self.started.add(best_uid)
            self.bindings[best_uid] = channel
            st.physics.sustain_ids[kind, channel] = best_uid

    def commit(self, st, tid):
        if st.expect not in ("READY", "NEED_BAR"):
            return
        if self.pending_role is not None:
            raise RuntimeError(f"Unresolved pending role binding before token {tid}: {self.pending_role}")
        tb = st.tables
        if tid == tb.bar_id or tid in tb.tid_to_pos:
            self.other = False
            return
        for kind, mapping in (("hold", tb.tid_to_hold_end_lane), ("arc", tb.tid_to_arc_end_color)):
            if tid in mapping:
                ch = mapping[tid]
                uid = st.physics.sustain_ids.pop((kind, ch), None)
                if uid is not None:
                    if kind == "hold":
                        self.actual_ends[uid] = st._cur_tick()
                    else:
                        arc_obj = st.physics.active_arcs.get(ch)
                        if arc_obj is not None:
                            self.actual_ends[uid] = (
                                round(st.grid.ms_to_beat(arc_obj.last_ms) * 24) + st.tick_shift
                            )
                        else:
                            self.actual_ends[uid] = st._cur_tick()
                return
        for kind, mapping in (("hold", tb.tid_to_hold_start_lane), ("arc", tb.tid_to_arc_start_color)):
            if tid in mapping:
                channel = mapping[tid]
                pending = self.pending(st._cur_tick())
                if self.use_role_head:
                    cands = self.legal_role_candidates(st, kind)
                    if not cands:
                        raise ValueError(f"No legal role candidate for {kind} token {tid} at {st._cur_tick()}")
                    if len(cands) == 1:
                        _, uid = cands[0]
                        if uid is None:
                            self.other = True
                        else:
                            self.started.add(uid)
                            self.bindings[uid] = channel
                            st.physics.sustain_ids[kind, channel] = uid
                    else:
                        self.pending_role = (kind, channel, cands)
                    return
                if pending:
                    e = pending[0]
                    if e.kind != kind:
                        raise ValueError(f"Expected {e}, got token {tid}")
                    self.started.add(e.id)
                    self.bindings[e.id] = channel
                    st.physics.sustain_ids[kind, channel] = e.id
                else:
                    self.other = True
                return
        if tid == tb.arctap_id or tid in tb.tid_to_tap_lane:
            self.other = True

    def _cap_deadline_for_local_count(self, st, nxt: int, count: int, upper: int) -> int:
        """Return latest tick <= upper before any future required tick would exceed 2 hands."""
        deadline = upper
        if st.must_close_before_eos:
            deadline = min(deadline, (st.start_bar + st.expected_bars) * 96 - 1)
        for r_idx in range(nxt, len(self.required)):
            future = int(self.required[r_idx])
            if future > deadline:
                break
            used = int(self.view.A_arc[future] + self.view.A_hold[future]) + int(
                self.view.other_onset[future]
            )
            if count + used > 2:
                deadline = min(deadline, future - 1)
                break
        return deadline

    @staticmethod
    def _tick_to_ms(st, tick: int) -> int:
        return round(st.grid.beat_to_ms((tick - st.tick_shift) / 24))

    def _analyze(self, st):
        if self.pending_role is not None:
            raise RuntimeError(f"SustainGuard called with unresolved pending_role={self.pending_role}")
        tb, physics, t = st.tables, st.physics, st._cur_tick()
        at_pos = st.last_pos >= 0
        bar = t - st.last_pos
        nxt = bisect_right(self.required, t)
        limit = int(self.required[nxt]) if nxt < len(self.required) else self.plan.num_ticks
        if at_pos and (t >= self.plan.num_ticks or not self.view.valid[t]):
            raise ValueError(f"Invalid sustain tick {t}")
        pending = self.pending(t) if at_pos else []
        other_due = at_pos and bool(self.view.other_onset[t]) and not self.other
        due = []
        local = []
        blocked_tids = []
        cur_ms = st._cur_ms() if at_pos else -10**9
        for kind, active, ends in (
            ("hold", physics.active_holds, tb.hold_end_lane_to_tid),
            ("arc", physics.active_arcs, tb.arc_end_color_to_tid),
        ):
            for channel, obj in active.items():
                uid = physics.sustain_ids.get((kind, channel))
                if uid is not None:
                    e = self.by_id[uid]
                    e_end = e.end_tick
                    limit = min(limit, e_end)
                    if t < e_end or not at_pos:
                        blocked_tids.append(ends[channel])
                        if kind == "arc":
                            if uid in self.needs_mid_move and obj.last_ms <= obj.start_ms:
                                mid_dl = self.mid_move_deadline[uid]
                                limit = min(limit, mid_dl)
                                if at_pos and cur_ms >= self._tick_to_ms(st, e_end):
                                    blocked_tids.append(tb.arc_move_color_to_tid[channel])
                                elif at_pos and t == mid_dl:
                                    due.append(tb.arc_move_color_to_tid[channel])
                            elif at_pos:
                                # Block optional interior ARC_MOVE if step is micro-short (<6t or <65ms, non-snap)
                                # or would prevent the mandatory closing move at e_end.
                                if cur_ms > obj.last_ms and (
                                    (t - obj.last_tick < 6) or (cur_ms - obj.last_ms < 65)
                                ):
                                    blocked_tids.append(tb.arc_move_color_to_tid[channel])
                                else:
                                    hist = physics.arc_history.get(channel, ())
                                    next_hist = prune_arc_history(hist, t, cur_ms) + [(t, cur_ms, cur_ms == obj.last_ms)]
                                    if arc_density_fault(next_hist, e_end, False, time_ms=self._tick_to_ms(st, e_end)):
                                        blocked_tids.append(tb.arc_move_color_to_tid[channel])
                    else:
                        if t != e_end:
                            raise ValueError(f"Missed planned tail {e} (end={e_end})")
                        due.append(
                            ends[channel]
                            if kind == "hold" or channel in st.cur_tick_arc_moved
                            else tb.arc_move_color_to_tid[channel]
                        )
                    continue
                start_ms = obj if kind == "hold" else obj.start_ms
                start = round(st.grid.ms_to_beat(start_ms) * 24) + st.tick_shift
                bpm = next(x.bpm for x in reversed(self.timings) if x.time <= max(start_ms, 0))
                threshold = min_plan_hold_ticks(bpm)
                if kind == "arc":
                    # A high-BPM independent single segment may stay single beyond 48t.
                    threshold = max(48, threshold) if not obj.has_moved else 48
                    if at_pos and t - start >= 48 and channel in st.cur_tick_arc_moved:
                        blocked_tids.append(tb.arc_move_color_to_tid[channel])
                item_lim = start + threshold - 1
                limit = min(limit, item_lim)
                local.append((kind, channel, item_lim))

        # Reserve enough hands for the next plan change. End local objects
        # one tick earlier when a flush tail would create a pseudo-three-hand.
        if nxt < len(self.required):
            future = int(self.required[nxt])
            used = int(self.view.A_arc[future] + self.view.A_hold[future]) + int(
                self.view.other_onset[future]
            )
            if local and len(local) + used > 2 and future > t + 1:
                limit = min(limit, future - 1)
            if future == t + 1 and len(local) + used > 2:
                limit = t

        # Inductive density guard: if a local arc already moved at t and has no density-legal
        # move tick left before its deadline, force ARC_END at t rather than leaving it unclosable.
        if at_pos and local:
            for kind, channel, item_lim in local:
                if kind == "arc" and channel in st.cur_tick_arc_moved:
                    horizon = self._cap_deadline_for_local_count(st, nxt, len(local), item_lim)
                    hist = physics.arc_history.get(channel, ())
                    if not any(
                        not arc_density_fault(hist, k, False, time_ms=self._tick_to_ms(st, k))
                        for k in range(t + 1, horizon + 1)
                    ):
                        limit = min(limit, t)

        return tb, physics, t, at_pos, bar, nxt, limit, pending, other_due, due, local, blocked_tids

    def mask_events(self, st, mask):
        """Apply sustain event-level constraints before time-progression checks `not mask.any()`."""
        tb, physics, t, at_pos, bar, nxt, limit, pending, other_due, due, local, blocked_tids = self._analyze(st)
        for tid in blocked_tids:
            mask[tid] = False
        if due:
            allowed = mask[due].copy()
            mask[:] = False
            mask[due] = allowed
            return
        if not at_pos:
            return
        # Physical mask already excludes every just-released lane, including for taps.
        needed = sum(e.kind == "hold" for e in pending)
        free = st.free_ground_lanes_at_cur_pos()
        if len(free) < needed and not local:
            raise ValueError(f"TileHoldFault at {t}: need {needed} free lanes, have {free}")
        starts = {"arc": tb.arc_start_color_to_tid, "hold": tb.hold_start_lane_to_tid}
        for kind, tokens in starts.items():
            if (
                pending
                and (kind != pending[0].kind or len(free) < needed)
                or not pending
                and not self.view.other_onset[t]
            ):
                mask[list(tokens.values())] = False
        if pending or not self.view.other_onset[t]:
            mask[tb.arctap_id] = False
            mask[list(tb.tap_lane_to_tid.values())] = False

        # Local sustain feasibility: never start a local hold/arc that cannot legally close
        # before capacity or arc_density_fault deadlines.
        if not pending and self.view.other_onset[t]:
            bpm_now = next(x.bpm for x in reversed(self.timings) if x.time <= max(st._cur_ms(), 0))
            hold_thresh = min_plan_hold_ticks(bpm_now)
            arc_thresh = max(48, hold_thresh)
            hold_deadline = self._cap_deadline_for_local_count(st, nxt, len(local) + 1, t + hold_thresh - 1)
            arc_deadline = self._cap_deadline_for_local_count(st, nxt, len(local) + 1, t + arc_thresh - 1)
            # Block local autonomous Holds when capacity would forcibly truncate them below 1/16 beat (6t).
            if hold_deadline < t + 6:
                mask[list(tb.hold_start_lane_to_tid.values())] = False
            if arc_deadline <= t:
                mask[list(tb.arc_start_color_to_tid.values())] = False
            else:
                for color, tid in tb.arc_start_color_to_tid.items():
                    if mask[tid]:
                        hist = physics.arc_history.get(color, ())
                        if not any(
                            not arc_density_fault(hist, k, False, time_ms=self._tick_to_ms(st, k))
                            for k in range(t + 1, arc_deadline + 1)
                        ):
                            mask[tid] = False

    def mask_time(self, st, mask):
        """Apply sustain time-progression bounds after `_mask_time_progression`."""
        tb, physics, t, at_pos, bar, nxt, limit, pending, other_due, due, local, _ = self._analyze(st)
        if due:
            allowed = mask[due].copy()
            mask[:] = False
            mask[due] = allowed
            return
        # Never step across a head, tail, independent onset or autonomous deadline.
        if pending or other_due:
            limit = t
        if limit < bar + 96:
            mask[tb.pos_to_tid[max(0, limit - bar + 1) :]] = False
            mask[tb.bar_id] = mask[tb.eos_id] = False
        if not physics.active_arcs and not local:
            mask[tb.pos_to_tid[: max(0, limit - bar)]] = False

    def apply(self, st, mask):
        self.mask_events(st, mask)
        self.mask_time(st, mask)
