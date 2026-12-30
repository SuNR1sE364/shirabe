"""Arcaea chart fault detector & physical playability validator.

Ports the core fault rules and Arc-coordinate geometry from Arcade Alpha's
`AdeFaultDetector` (`Arcade.Aff.Faults`) and `Arcade.Gameplay.ArcAlgorithm`, plus
two-hand simultaneity diagnostics for model evaluation and post-processing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math

from .aff_parser import AffChart, ArcEvent, interpolate_arc

# Arcade.Gameplay.ArcAlgorithm geometry constants
TAP_TOO_NEAR_MS = 25
MIN_GROUND_ARCTAP_DIST = 0.45

# Project playability rules enforced alongside Arcade Alpha faults
MAX_PLAYABLE_Y = 1.0
MIN_ARCTAP_DIST = 0.45
ARC_COLOR_SWITCH_MS = 100
ARC_COLOR_SWITCH_RADIUS = 0.25
ARCTAP_ON_ARC_RADIUS = 0.35
ARC_GROUND_HALF_WIDTH = 0.25
ARC_GROUND_MAX_Y = 0.45
MAX_SAME_TICK_ZERO_ARCS = 1
MAX_BEAT_SNAPS = 4
MAX_BEAT_SEGMENTS = 8
ARC_TWITCH_WINDOW_MS = 500
MAX_ARC_MOVES_PER_500MS = 4
MAX_DUAL_ARC_ROTATION_DEG = 360.0
DUAL_ARC_ROTATION_MIN_DIST = 0.15


def _norm_arc_hist_item(item) -> tuple[int, int | None, bool]:
    if len(item) == 2:
        return int(item[0]), None, bool(item[1])
    return int(item[0]), int(item[1]), bool(item[2])


def prune_arc_history(
    history,
    tick: int,
    time_ms: int | None = None,
) -> list[tuple[int, int, bool]] | list[tuple[int, bool]]:
    """Keep entries inside either the 1-beat tick window or the 500ms twitch window."""
    out = []
    for item in history:
        t, ms, z = _norm_arc_hist_item(item)
        keep_tick = t > tick - 24
        keep_ms = (time_ms is not None and ms is not None and ms > time_ms - ARC_TWITCH_WINDOW_MS)
        if keep_tick or keep_ms:
            out.append((t, ms, z) if ms is not None else (t, z))
    return out


def arc_density_fault(history, tick: int, snap: bool, *, time_ms: int | None = None) -> bool:
    """Reject dense 1-beat bursts, repeated snap zigzags, and >4 non-snap moves in 500ms."""
    # Count both overlapping windows in one pass. Only a new snap can
    # complete the alternating five-segment pattern.
    beat_count = 1
    snaps = int(bool(snap))
    flags = []
    moves = 1
    cutoff = time_ms - ARC_TWITCH_WINDOW_MS if time_ms is not None and not snap else None
    for item in history:
        t, ms, z = _norm_arc_hist_item(item)
        if t > tick - 24:
            beat_count += 1
            snaps += z
            if snap:
                flags.append(z)
        if cutoff is not None and not z and ms is not None and ms > cutoff:
            moves += 1
    return (beat_count > MAX_BEAT_SEGMENTS or snaps > MAX_BEAT_SNAPS
            or moves > MAX_ARC_MOVES_PER_500MS
            or (bool(snap) and flags[-4:] == [True, False, True, False]))


def arc_density_hits(chart):
    from .beat_grid import BeatGrid, BeatSegment

    segs = []
    for t in sorted(chart.timings, key=lambda t: t.time):
        if t.group_id == 0 and t.bpm > 0:
            prev = segs[-1] if segs else None
            beat = prev.start_beat + (t.time - prev.start_ms) * prev.bpm / 60000 if prev else 0.0
            segs.append(BeatSegment(t.time, t.bpm, beat))
    if not segs:
        return
    grid = BeatGrid(segs)
    main_timing_times = {t.time for t in chart.timings if t.group_id == 0 and t.time > 0}
    hidden = {g.group_id for g in chart.timing_groups if g.is_noinput}
    playable = [a for a in sorted(chart.arcs, key=lambda a: (a.end, a.start)) if not a.is_skyline and a.group_id not in hidden]
    by_color_start: dict[tuple[int, int], list[ArcEvent]] = {}
    for a in playable:
        if a.end > a.start:
            by_color_start.setdefault((a.color, a.start), []).append(a)

    def _is_collinear_timing_split_prefix(a: ArcEvent) -> bool:
        if a.end <= a.start or a.easing != "s" or a.end not in main_timing_times:
            return False
        for nxt in by_color_start.get((a.color, a.end), ()):
            if nxt.easing != "s" or nxt.end <= nxt.start:
                continue
            if abs(nxt.x1 - a.x2) > 1e-3 or abs(nxt.y1 - a.y2) > 1e-3:
                continue
            total_dt = nxt.end - a.start
            if total_dt <= 0:
                continue
            frac = (a.end - a.start) / total_dt
            pred_x = a.x1 + (nxt.x2 - a.x1) * frac
            pred_y = a.y1 + (nxt.y2 - a.y1) * frac
            if abs(pred_x - a.x2) <= 0.015 and abs(pred_y - a.y2) <= 0.015:
                return True
        return False

    recent = {}
    for a in playable:
        if _is_collinear_timing_split_prefix(a):
            continue
        t = round(grid.ms_to_beat(a.end) * 24)
        history = recent.setdefault(a.color, [])
        snap = a.start == a.end
        if arc_density_fault(history, t, snap, time_ms=a.end):
            yield a
        recent[a.color] = prune_arc_history(history, t, a.end) + [(t, a.end, snap)]


def dual_arc_rotation_hits(
    chart: AffChart,
    max_deg: float = MAX_DUAL_ARC_ROTATION_DEG,
    min_dist: float = DUAL_ARC_ROTATION_MIN_DIST,
    sample_step_ms: int = 20,
) -> list[tuple[int, int, int, float]]:
    """Detect continuous blue+red dual-arc overlaps rotating beyond `max_deg`.

    Returns list of `(start_ms, end_ms, first_exceed_ms, span_deg)` tuples.
    """
    hidden = {g.group_id for g in chart.timing_groups if g.is_noinput}
    by_col: dict[int, list[ArcEvent]] = {0: [], 1: []}
    for a in chart.arcs:
        if a.is_skyline or a.group_id in hidden or a.color not in by_col or a.end <= a.start:
            continue
        by_col[a.color].append(a)
    b_arcs = sorted(by_col[0], key=lambda x: (x.start, x.end))
    r_arcs = sorted(by_col[1], key=lambda x: (x.start, x.end))
    if not b_arcs or not r_arcs:
        return []

    # Build maximal contiguous time intervals where both blue and red are active
    def _merge_spans(arr: list[ArcEvent], gap_tol: int = 5) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for a in arr:
            if spans and a.start <= spans[-1][1] + gap_tol:
                spans[-1] = (spans[-1][0], max(spans[-1][1], a.end))
            else:
                spans.append((a.start, a.end))
        return spans

    b_spans = _merge_spans(b_arcs)
    r_spans = _merge_spans(r_arcs)
    overlaps: list[tuple[int, int]] = []
    bi = ri = 0
    while bi < len(b_spans) and ri < len(r_spans):
        lo = max(b_spans[bi][0], r_spans[ri][0])
        hi = min(b_spans[bi][1], r_spans[ri][1])
        if hi > lo:
            overlaps.append((lo, hi))
        if b_spans[bi][1] <= r_spans[ri][1]:
            bi += 1
        else:
            ri += 1

    if not overlaps:
        return []

    def _pos_at(arr: list[ArcEvent], t: float) -> tuple[float, float] | None:
        # Linear scan from current overlap is tiny; binary/index not needed for typical chart sizes
        for a in arr:
            if a.start <= t <= a.end:
                return interpolate_arc(a, t)
        return None

    hits: list[tuple[int, int, int, float]] = []
    tol_deg = max_deg + 1.0
    for lo, hi in overlaps:
        b_sub = [a for a in b_arcs if a.end >= lo and a.start <= hi]
        r_sub = [a for a in r_arcs if a.end >= lo and a.start <= hi]
        ts_set = set(range(lo, hi + 1, sample_step_ms))
        ts_set.add(lo)
        ts_set.add(hi)
        for a in b_sub:
            if lo <= a.start <= hi:
                ts_set.add(a.start)
            if lo <= a.end <= hi:
                ts_set.add(a.end)
        for a in r_sub:
            if lo <= a.start <= hi:
                ts_set.add(a.start)
            if lo <= a.end <= hi:
                ts_set.add(a.end)

        last_ang: float | None = None
        min_ang = 0.0
        max_ang = 0.0
        first_exceed: int | None = None
        for t in sorted(ts_set):
            pb = _pos_at(b_sub, float(t))
            pr = _pos_at(r_sub, float(t))
            if pb is None or pr is None:
                continue
            dx = pr[0] - pb[0]
            dy = pr[1] - pb[1]
            if math.hypot(dx, dy) < min_dist:
                continue
            ang = math.atan2(dy, dx)
            if last_ang is None:
                last_ang = min_ang = max_ang = ang
            else:
                delta = ang - last_ang
                while delta > math.pi:
                    delta -= 2.0 * math.pi
                while delta < -math.pi:
                    delta += 2.0 * math.pi
                last_ang += delta
                if last_ang < min_ang:
                    min_ang = last_ang
                if last_ang > max_ang:
                    max_ang = last_ang
                if first_exceed is None and math.degrees(max_ang - min_ang) > tol_deg:
                    first_exceed = int(t)
        if first_exceed is not None:
            hits.append((lo, hi, first_exceed, math.degrees(max_ang - min_ang)))
    return hits


# Single-hand fast 3-note run bounds.
SINGLE_HAND_FAST_MS = 90
SINGLE_HAND_FAST_SPAN_MS = 180
SINGLE_HAND_FAST_MAX_DT_MS = 105
SINGLE_HAND_MIN_DT_MS = 20
SINGLE_HAND_STEP_DIST: float | None = None
SINGLE_HAND_SPAN_DIST: float | None = None
SINGLE_HAND_END_MARGIN_MS = 5


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance from point (px, py) to line segment [(x1, y1), (x2, y2)]."""
    dx = x2 - x1
    dy = y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / seg_len2
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _build_playable_arc_chains(playable_arcs: list[ArcEvent]) -> list[tuple[int, list[ArcEvent]]]:
    """Group same-color connected playable arcs into continuous chains."""
    chains: list[tuple[int, list[ArcEvent]]] = []
    for color in (0, 1):
        segs = sorted((a for a in playable_arcs if a.color == color), key=lambda a: (a.start, a.end))
        cur: list[ArcEvent] = []
        for seg in segs:
            if not cur:
                cur = [seg]
            else:
                prev = cur[-1]
                if abs(seg.start - prev.end) <= 2 and math.hypot(seg.x1 - prev.x2, seg.y1 - prev.y2) <= 0.05:
                    cur.append(seg)
                else:
                    chains.append((color, cur))
                    cur = [seg]
        if cur:
            chains.append((color, cur))
    return chains


def is_single_hand_fast_time_window(
    dt1: int,
    dt2: int,
    *,
    fast_ms: int = SINGLE_HAND_FAST_MS,
    span_ms: int = SINGLE_HAND_FAST_SPAN_MS,
    max_dt_ms: int = SINGLE_HAND_FAST_MAX_DT_MS,
) -> bool:
    """Return True if two consecutive inter-note gaps fall inside the single-hand fast 3-run window."""
    if fast_ms <= 0:
        return False
    if dt1 < SINGLE_HAND_MIN_DT_MS or dt2 < SINGLE_HAND_MIN_DT_MS:
        return False
    eff_span = span_ms if fast_ms == SINGLE_HAND_FAST_MS else 2 * fast_ms
    eff_max_dt = max_dt_ms if fast_ms == SINGLE_HAND_FAST_MS else max(fast_ms, round(fast_ms * (105.0 / 90.0)))
    return (dt1 <= fast_ms and dt2 <= fast_ms) or (
        (dt1 + dt2) <= eff_span and max(dt1, dt2) <= eff_max_dt
    )


def is_single_hand_fast_triplet(
    t0: int,
    x0: float,
    y0: float,
    t1: int,
    x1: float,
    y1: float,
    t2: int,
    x2: float,
    y2: float,
    *,
    fast_ms: int = SINGLE_HAND_FAST_MS,
    span_ms: int = SINGLE_HAND_FAST_SPAN_MS,
    max_dt_ms: int = SINGLE_HAND_FAST_MAX_DT_MS,
    step_dist_thresh: float | None = SINGLE_HAND_STEP_DIST,
    span_dist_thresh: float | None = SINGLE_HAND_SPAN_DIST,
) -> tuple[bool, float, float]:
    """Return (is_violation, max_step_dist, span_dist) for a 3-note single-hand triplet."""
    if not is_single_hand_fast_time_window(
        t1 - t0, t2 - t1, fast_ms=fast_ms, span_ms=span_ms, max_dt_ms=max_dt_ms
    ):
        return False, 0.0, 0.0
    d01 = math.hypot(x1 - x0, y1 - y0)
    d12 = math.hypot(x2 - x1, y2 - y1)
    d02 = math.hypot(x2 - x0, y2 - y0)
    max_step = max(d01, d12)
    max_span = max(d01, d12, d02)
    if step_dist_thresh is None and span_dist_thresh is None:
        return True, max_step, max_span
    is_large = (
        (step_dist_thresh is not None and max_step > step_dist_thresh + 1e-9)
        or (span_dist_thresh is not None and max_span > span_dist_thresh + 1e-9)
    )
    return is_large, max_step, max_span


def ground_conflict(lane: int, x: float, y: float) -> bool:
    return math.hypot(x - lane_to_arc_x(lane), y) < MIN_GROUND_ARCTAP_DIST - 1e-9


def arc_ground_conflict(
    lane: int,
    x: float,
    y: float,
    *,
    half_width: float = ARC_GROUND_HALF_WIDTH,
    max_y: float = ARC_GROUND_MAX_Y,
) -> bool:
    """Return True if an Arc point (x, y) projects onto ground `lane` at low altitude."""
    return abs(x - lane_to_arc_x(lane)) <= half_width + 1e-9 and y <= max_y + 1e-9


def segment_hits_ground_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    lane: int,
    *,
    half_width: float = ARC_GROUND_HALF_WIDTH,
    max_y: float = ARC_GROUND_MAX_Y,
) -> bool:
    """Exact Liang-Barsky intersection of line segment [(x1, y1), (x2, y2)] with lane low-Y box."""
    lx = lane_to_arc_x(lane)
    x_lo = lx - half_width - 1e-9
    x_hi = lx + half_width + 1e-9
    y_hi = max_y + 1e-9
    u_lo, u_hi = 0.0, 1.0
    dx = x2 - x1
    if abs(dx) <= 1e-12:
        if x1 < x_lo or x1 > x_hi:
            return False
    else:
        t1 = (x_lo - x1) / dx
        t2 = (x_hi - x1) / dx
        if t1 > t2:
            t1, t2 = t2, t1
        u_lo = max(u_lo, t1)
        u_hi = min(u_hi, t2)
        if u_lo > u_hi:
            return False
    y_a = y1 + (y2 - y1) * u_lo
    y_b = y1 + (y2 - y1) * u_hi
    return min(y_a, y_b) <= y_hi


def _arc_seg_overlaps_hold_box(
    seg: ArcEvent,
    h_start: int,
    h_end: int,
    c_end: int,
    lane: int,
    *,
    half_width: float = ARC_GROUND_HALF_WIDTH,
    max_y: float = ARC_GROUND_MAX_Y,
) -> tuple[bool, int, float, float]:
    """Check if playable Arc segment `seg` enters ground `lane`'s low-Y box during Hold [h_start, h_end)."""
    if seg.end == seg.start:
        if h_start <= seg.start < h_end and seg.start < c_end:
            if segment_hits_ground_box(seg.x1, seg.y1, seg.x2, seg.y2, lane, half_width=half_width, max_y=max_y):
                return True, seg.start, seg.x1, seg.y1
        return False, 0, 0.0, 0.0
    lo = max(h_start, seg.start)
    hi = min(h_end, seg.end)
    if lo >= hi:
        return False, 0, 0.0, 0.0
    lx = lane_to_arc_x(lane)
    if (
        min(seg.y1, seg.y2) > max_y + 1e-9
        or max(seg.x1, seg.x2) < lx - half_width - 1e-9
        or min(seg.x1, seg.x2) > lx + half_width + 1e-9
    ):
        return False, 0, 0.0, 0.0
    # Sample [lo, hi) densely; include exact hi only when strictly before both Hold end and Arc chain end.
    span = hi - lo
    n_steps = max(16, min(64, span // 10 + 1))
    sample_ts = [lo + (span * k) / n_steps for k in range(n_steps)]
    if hi < h_end and hi < c_end:
        sample_ts.append(float(hi))
    elif span > 1:
        sample_ts.append(float(hi - 1))
    for st in sample_ts:
        ix, iy = interpolate_arc(seg, st)
        if arc_ground_conflict(lane, ix, iy, half_width=half_width, max_y=max_y):
            return True, int(round(st)), ix, iy
    return False, 0, 0.0, 0.0


def lane_to_arc_x(lane: int) -> float:
    """Exact ground-lane center mapped into Arc X coordinates: 1->-0.25, 2->0.25, 3->0.75, 4->1.25."""
    return -0.75 + 0.5 * lane


@dataclass(frozen=True)
class ChartFault:
    kind: str
    severity: str  # "error" | "warning"
    time_ms: int
    detail: str


@dataclass
class ValidationReport:
    faults: list[ChartFault] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    error_count: int = 0
    warning_count: int = 0
    max_simultaneous_hands: int = 0
    three_hand_events: int = 0

    def finalize(self) -> "ValidationReport":
        c = Counter(f.kind for f in self.faults)
        self.counts = dict(sorted(c.items()))
        self.error_count = sum(1 for f in self.faults if f.severity == "error")
        self.warning_count = sum(1 for f in self.faults if f.severity == "warning")
        return self


def validate_aff(
    chart: AffChart,
    check_cross_timing: bool = True,
    tap_too_near_ms: int = TAP_TOO_NEAR_MS,
    audio_duration_ms: float | None = None,
    single_hand_fast_ms: int = SINGLE_HAND_FAST_MS,
    max_y: float | None = MAX_PLAYABLE_Y,
    max_same_tick_zero_arcs: int | None = MAX_SAME_TICK_ZERO_ARCS,
    max_dual_arc_rotation_deg: float | None = MAX_DUAL_ARC_ROTATION_DEG,
) -> ValidationReport:
    """Validate an AffChart against Arcade Alpha AdeFaultDetector rules, audio bounds, and hand constraints."""
    report = ValidationReport()
    noinput_groups = {tg.group_id for tg in chart.timing_groups if tg.is_noinput}

    taps = [t for t in chart.taps if t.group_id not in noinput_groups]
    holds = [h for h in chart.holds if h.group_id not in noinput_groups]
    arcs = [a for a in chart.arcs if a.group_id not in noinput_groups]
    main_timing_times = sorted({t.time for t in chart.timings if t.group_id == 0 and t.time > 0})
    audio_offset = int(chart.audio_offset)

    # 0. Audio time-bound checks (AudioOutOfBoundsFault)
    def _check_bounds(kind_label: str, start_ms: int, end_ms: int) -> None:
        if start_ms < 0 or end_ms < 0:
            report.faults.append(
                ChartFault(
                    "AudioOutOfBoundsFault",
                    "error",
                    min(start_ms, end_ms),
                    f"{kind_label} has negative chart timestamp [{start_ms}, {end_ms}]ms",
                )
            )
            return
        if audio_duration_ms is not None:
            start_aud = start_ms + audio_offset
            end_aud = end_ms + audio_offset
            if start_aud < 0:
                report.faults.append(
                    ChartFault(
                        "AudioOutOfBoundsFault",
                        "error",
                        start_ms,
                        f"{kind_label} starts before audio start (audio_t={start_aud}ms < 0)",
                    )
                )
            if end_aud > float(audio_duration_ms) + 1e-6:
                report.faults.append(
                    ChartFault(
                        "AudioOutOfBoundsFault",
                        "error",
                        end_ms,
                        f"{kind_label} exceeds audio duration (audio_t={end_aud}ms > {audio_duration_ms:.1f}ms)",
                    )
                )

    for tap in taps:
        _check_bounds(f"Tap(lane={tap.lane})", tap.time, tap.time)
    for h in holds:
        _check_bounds(f"Hold(lane={h.lane})", h.start, h.end)
    for a in arcs:
        if a.is_skyline:
            if a.arctaps:
                _check_bounds("Skyline", a.start, a.end)
                for at_t in a.arctaps:
                    _check_bounds("ArcTap", at_t, at_t)
        else:
            _check_bounds(f"Arc(color={a.color})", a.start, a.end)

    # 1. Tap faults: TileTapFault & TapTooNearFault
    taps_by_lane: dict[int, list[int]] = {}
    for tap in taps:
        taps_by_lane.setdefault(tap.lane, []).append(tap.time)
    for lane, times in taps_by_lane.items():
        times.sort()
        for i in range(1, len(times)):
            dt = times[i] - times[i - 1]
            if dt == 0:
                report.faults.append(
                    ChartFault("TileTapFault", "error", times[i], f"Duplicate tap on lane {lane}")
                )
            elif dt < tap_too_near_ms:
                report.faults.append(
                    ChartFault(
                        "TapTooNearFault",
                        "error",
                        times[i],
                        f"Lane {lane} taps only {dt}ms apart (<{tap_too_near_ms}ms)",
                    )
                )

    # 2. Hold faults: ShortHoldFault, TileHoldFault, TileTapHoldFault, CrossTimingFault
    holds_by_lane: dict[int, list[tuple[int, int]]] = {}
    for h in holds:
        if h.end <= h.start:
            report.faults.append(
                ChartFault("ShortHoldFault", "error", h.start, f"Hold lane {h.lane} end<=start ({h.end}<={h.start})")
            )
            continue
        holds_by_lane.setdefault(h.lane, []).append((h.start, h.end))
        if check_cross_timing:
            for tt in main_timing_times:
                if h.start < tt < h.end:
                    report.faults.append(
                        ChartFault("CrossTimingFault", "warning", h.start, f"Hold lane {h.lane} crosses timing {tt}")
                    )
                    break

    for lane, segs in holds_by_lane.items():
        segs.sort()
        for i in range(1, len(segs)):
            if segs[i][0] <= segs[i - 1][1]:
                report.faults.append(
                    ChartFault(
                        "TileHoldFault",
                        "error",
                        segs[i][0],
                        f"Overlapping holds on lane {lane}: {segs[i-1]} vs {segs[i]}",
                    )
                )
        # Check taps falling inside holds on the same lane
        lane_taps = taps_by_lane.get(lane, [])
        for s, e in segs:
            for tt in lane_taps:
                if s <= tt <= e:
                    report.faults.append(
                        ChartFault(
                            "TileTapHoldFault",
                            "error",
                            tt,
                            f"Tap at {tt}ms overlaps hold [{s},{e}] on lane {lane}",
                        )
                    )

    # 3. Arc & ArcTap faults
    for arc in arc_density_hits(chart):
        report.faults.append(ChartFault("ArcDensityFault", "error", arc.end,
            f"Arc color {arc.color} exceeds one-beat/500ms segment limits or repeats zigzags"))
    if max_dual_arc_rotation_deg is not None and max_dual_arc_rotation_deg > 0:
        for lo, hi, exc_ms, span_deg in dual_arc_rotation_hits(chart, max_deg=max_dual_arc_rotation_deg):
            report.faults.append(ChartFault(
                "DualArcRotationFault", "error", exc_ms,
                f"Dual arcs rotate {span_deg:.1f}deg over [{lo},{hi}]ms (limit {max_dual_arc_rotation_deg:.0f}deg)",
            ))
    if max_same_tick_zero_arcs is not None and max_same_tick_zero_arcs > 0:
        zero_arcs = Counter((a.color, a.start) for a in arcs if not a.is_skyline and a.start == a.end)
        for (color, start), count in sorted(zero_arcs.items()):
            if count > max_same_tick_zero_arcs:
                report.faults.append(ChartFault(
                    "RepeatedSameTickArcMoveFault", "error", start,
                    f"Arc color {color} has {count} zero-duration segments at {start}ms "
                    f"(limit {max_same_tick_zero_arcs})",
                ))
    playable_arcs: list[ArcEvent] = []
    playable_by_color: dict[int, list[tuple[int, int]]] = {}
    arctap_points: list[tuple[int, float, float]] = []

    for a in arcs:
        if a.is_skyline:
            if a.arctaps:
                if a.end <= a.start:
                    report.faults.append(
                        ChartFault(
                            "ZeroTimeArcTapFault",
                            "error",
                            a.start,
                            f"Skyline with arctaps has zero/negative duration ({a.start}->{a.end})",
                        )
                    )
                for at_t in a.arctaps:
                    if at_t < a.start or at_t > a.end:
                        report.faults.append(
                            ChartFault(
                                "ArcTapOutOfRangeFault",
                                "error",
                                at_t,
                                f"ArcTap {at_t} outside skyline [{a.start},{a.end}]",
                            )
                        )
                    ax, ay = interpolate_arc(a, float(at_t))
                    if max_y is not None and ay > max_y + 1e-4:
                        report.faults.append(ChartFault(
                            "OutOfBoundsYFault", "error", at_t, f"ArcTap y={ay:.5f} exceeds {max_y}",
                        ))
                    arctap_points.append((at_t, ax, ay))
            continue

        # Playable arc
        if max_y is not None and max(a.y1, a.y2) > max_y + 1e-4:
            report.faults.append(ChartFault(
                "OutOfBoundsYFault", "error", a.start if a.y1 > max_y + 1e-4 else a.end,
                f"Arc color {a.color} y={a.y1:.5f}->{a.y2:.5f} exceeds {max_y}",
            ))
        if a.end < a.start:
            report.faults.append(
                ChartFault("ShortArcFault", "error", a.start, f"Arc end<start ({a.start}->{a.end})")
            )
            continue
        if a.end == a.start and math.hypot(a.x2 - a.x1, a.y2 - a.y1) < 1e-4:
            report.faults.append(
                ChartFault(
                    "ShortArcFault",
                    "error",
                    a.start,
                    f"Zero-length stationary playable arc at ({a.x1:.2f},{a.y1:.2f})",
                )
            )
            continue
        playable_arcs.append(a)
        if a.end > a.start:
            playable_by_color.setdefault(a.color, []).append((a.start, a.end))
            if check_cross_timing:
                for tt in main_timing_times:
                    if a.start < tt < a.end:
                        report.faults.append(
                            ChartFault("CrossTimingFault", "warning", a.start, f"Arc color {a.color} crosses timing {tt}")
                        )
                        break

    for color, segs in playable_by_color.items():
        segs.sort()
        for i in range(1, len(segs)):
            if segs[i][0] < segs[i - 1][1] - 2:
                report.faults.append(
                    ChartFault(
                        "TileArcFault",
                        "error",
                        segs[i][0],
                        f"Overlapping playable arcs color {color}: {segs[i-1]} vs {segs[i]}",
                    )
                )

    # Project playability rule: prohibit mid-arc color switch (ended chain -> opposite-color start nearby)
    # Only checks chain endpoints vs opposite-color chain starts, so forked/merged arcs remain unaffected.
    playable_chains = _build_playable_arc_chains(playable_arcs)
    for c1, segs1 in playable_chains:
        end_seg = segs1[-1]
        for c2, segs2 in playable_chains:
            if c1 == c2:
                continue
            start_seg = segs2[0]
            dt = start_seg.start - end_seg.end
            if -2 <= dt <= ARC_COLOR_SWITCH_MS:
                dist = math.hypot(start_seg.x1 - end_seg.x2, start_seg.y1 - end_seg.y2)
                if dist <= ARC_COLOR_SWITCH_RADIUS + 1e-9:
                    report.faults.append(
                        ChartFault(
                            "ArcColorSwitchFault",
                            "error",
                            start_seg.start,
                            f"Arc color switch {c1}->{c2} at {end_seg.end}->{start_seg.start}ms "
                            f"({end_seg.x2:.2f},{end_seg.y2:.2f})->({start_seg.x1:.2f},{start_seg.y1:.2f}) dist={dist:.3f}",
                        )
                    )

    # Project playability rule: prohibit ArcTap placed on interior of playable arc (start < t < end)
    for at_t, ax, ay in arctap_points:
        for color, segs in playable_chains:
            c_start = segs[0].start
            c_end = segs[-1].end
            if not (c_start < at_t < c_end):
                continue
            for seg in segs:
                if seg.start <= at_t <= seg.end:
                    if seg.end == seg.start:
                        dist = _point_to_segment_dist(ax, ay, seg.x1, seg.y1, seg.x2, seg.y2)
                    else:
                        ix, iy = interpolate_arc(seg, float(at_t))
                        dist = math.hypot(ax - ix, ay - iy)
                    if dist < ARCTAP_ON_ARC_RADIUS - 1e-9:
                        report.faults.append(
                            ChartFault(
                                "ArcTapOnArcFault",
                                "error",
                                at_t,
                                f"ArcTap ({ax:.2f},{ay:.2f}) falls on interior of arc color {color} "
                                f"[{c_start},{c_end}]ms (dist={dist:.3f})",
                            )
                        )
                        break

    # Project playability rule: prohibit low-altitude playable Arc overlapping ground Tap/Hold
    # (|ax - lane_x| <= 0.25 and y <= 0.45):
    #   - Tap: blocked on strict interior (c_start < t < c_end); allowed at t == c_start and t == c_end.
    #   - Hold: blocked at head & body whenever [h.start, h.end) overlaps [c_start, c_end)
    #     (blocks h.start == c_start and interior sweeps; allows h.start == c_end and h.end == c_start).
    for tap in taps:
        if tap.lane not in (1, 2, 3, 4):
            continue
        for color, segs in playable_chains:
            c_start = segs[0].start
            c_end = segs[-1].end
            if not (c_start < tap.time < c_end):
                continue
            for seg in segs:
                if seg.start <= tap.time <= seg.end:
                    if seg.end == seg.start:
                        hit = segment_hits_ground_box(seg.x1, seg.y1, seg.x2, seg.y2, tap.lane)
                        ix, iy = seg.x1, seg.y1
                    else:
                        ix, iy = interpolate_arc(seg, float(tap.time))
                        hit = arc_ground_conflict(tap.lane, ix, iy)
                    if hit:
                        report.faults.append(
                            ChartFault(
                                "GroundOnArcFault",
                                "error",
                                tap.time,
                                f"Tap lane {tap.lane} overlaps low arc color {color} [{c_start},{c_end}]ms "
                                f"at ({ix:.2f},{iy:.2f})",
                            )
                        )
                        break

    for h in holds:
        if h.end <= h.start or h.lane not in (1, 2, 3, 4):
            continue
        for color, segs in playable_chains:
            c_start = segs[0].start
            c_end = segs[-1].end
            if h.start >= c_end or h.end <= c_start:
                continue
            for seg in segs:
                hit, hit_t, ix, iy = _arc_seg_overlaps_hold_box(seg, h.start, h.end, c_end, h.lane)
                if hit:
                    report.faults.append(
                        ChartFault(
                            "GroundOnArcFault",
                            "error",
                            hit_t,
                            f"Hold lane {h.lane} [{h.start},{h.end}] overlaps low arc color {color} "
                            f"[{c_start},{c_end}]ms at {hit_t}ms ({ix:.2f},{iy:.2f})",
                        )
                    )
                    break

    sky_by_time = {}
    for t, x, y in arctap_points:
        sky_by_time.setdefault(t, []).append((x, y))
    ground = [(p.time, p.lane, "Tap") for p in taps]
    ground.extend((h.start, h.lane, "Hold") for h in holds)
    for t, lane, kind in ground:
        for x, y in sky_by_time.get(t, ()):
            if ground_conflict(lane, x, y):
                report.faults.append(ChartFault(
                    "TapArcTapConflictFault", "error", t,
                    f"{kind} lane {lane} conflicts with ArcTap ({x:.2f}, {y:.2f}) at {t}ms",
                ))

    # TileArcTapFault (<0.05) and CloseArcTapFault (<MIN_ARCTAP_DIST) for same-timestamp pairs
    arctap_points.sort(key=lambda p: (p[0], p[1], p[2]))
    idx = 0
    n_at = len(arctap_points)
    while idx < n_at:
        t_cur = arctap_points[idx][0]
        end_idx = idx + 1
        while end_idx < n_at and arctap_points[end_idx][0] == t_cur:
            end_idx += 1
        for i in range(idx, end_idx):
            _, x1, y1 = arctap_points[i]
            for j in range(i + 1, end_idx):
                _, x2, y2 = arctap_points[j]
                dist = math.hypot(x2 - x1, y2 - y1)
                if dist < 0.05:
                    report.faults.append(
                        ChartFault(
                            "TileArcTapFault",
                            "error",
                            t_cur,
                            f"Overlapping ArcTaps at {t_cur}ms ({x1:.2f},{y1:.2f}) vs ({x2:.2f},{y2:.2f})",
                        )
                    )
                elif dist < MIN_ARCTAP_DIST - 1e-9:
                    report.faults.append(
                        ChartFault(
                            "CloseArcTapFault",
                            "error",
                            t_cur,
                            f"Close same-time ArcTaps at {t_cur}ms ({x1:.2f},{y1:.2f}) vs ({x2:.2f},{y2:.2f}) dist={dist:.3f}",
                        )
                    )
        idx = end_idx

    # Project playability rule: prohibit >=3 fast single-hand notes during active Arc or Hold
    if single_hand_fast_ms > 0:
        sh_notes_by_t: dict[int, list[tuple[str, float, float, int | None]]] = {}
        for tap in taps:
            sh_notes_by_t.setdefault(tap.time, []).append((f"L{tap.lane}", lane_to_arc_x(tap.lane), 0.0, None))
        for h in holds:
            if h.end > h.start:
                sh_notes_by_t.setdefault(h.start, []).append((f"H{h.lane}", lane_to_arc_x(h.lane), 0.0, h.lane))
        for at_t, ax, ay in arctap_points:
            sh_notes_by_t.setdefault(at_t, []).append((f"AT({ax:.2f},{ay:.2f})", ax, ay, None))
        sorted_sh_times = sorted(sh_notes_by_t)

        def _check_single_hand_sustain(
            sustain_label: str,
            s_start: int,
            s_end: int,
            pts: list[tuple[int, str, float, float]],
        ) -> None:
            for k in range(len(pts) - 2):
                t0, l0, x0, y0 = pts[k]
                t1, l1, x1, y1 = pts[k + 1]
                t2, l2, x2, y2 = pts[k + 2]
                bad, max_step, max_span = is_single_hand_fast_triplet(
                    t0, x0, y0, t1, x1, y1, t2, x2, y2, fast_ms=single_hand_fast_ms
                )
                if bad:
                    report.faults.append(
                        ChartFault(
                            "SingleHandFastRunFault",
                            "error",
                            t2,
                            f"{sustain_label}[{s_start},{s_end}] single-hand fast 3-run "
                            f"{t0}:{l0}->{t1}:{l1}->{t2}:{l2} "
                            f"(dt={t1-t0}/{t2-t1}ms, step={max_step:.3f}, span={max_span:.3f})",
                        )
                    )

        for color, segs in playable_chains:
            cs, ce = segs[0].start, segs[-1].end
            pts = [
                (t, sh_notes_by_t[t][0][0], sh_notes_by_t[t][0][1], sh_notes_by_t[t][0][2])
                for t in sorted_sh_times
                if cs <= t < ce - SINGLE_HAND_END_MARGIN_MS
            ]
            _check_single_hand_sustain(f"Arc{color}", cs, ce, pts)

        for h in holds:
            if h.end <= h.start:
                continue
            pts = []
            for t in sorted_sh_times:
                if h.start <= t < h.end - SINGLE_HAND_END_MARGIN_MS:
                    others = [e for e in sh_notes_by_t[t] if not (e[3] == h.lane and t == h.start)]
                    if others:
                        pts.append((t, others[0][0], others[0][1], others[0][2]))
            _check_single_hand_sustain(f"Hold{h.lane}", h.start, h.end, pts)

    # 4. Two-hand simultaneity diagnostic (check active hands at every discrete instant)
    # Count simultaneous: active holds (strictly inside [start, end)), active playable arcs
    # (strictly inside [start, end)), plus instantaneous taps & arctaps at timestamp t.
    instants: dict[int, int] = {}
    for tap in taps:
        instants[tap.time] = instants.get(tap.time, 0) + 1
    for at_t, _, _ in arctap_points:
        instants[at_t] = instants.get(at_t, 0) + 1
    for h in holds:
        if h.end > h.start:
            instants.setdefault(h.start, 0)
    for a in arcs:
        if not a.is_skyline and a.end > a.start:
            instants.setdefault(a.start, 0)

    # Sweep active intervals (use small 10ms interior margin on ends to avoid false positives on handoff)
    hold_intervals = [(h.start, h.end) for h in holds if h.end > h.start]
    arc_intervals = [(a.start, a.end, a.color) for a in arcs if not a.is_skyline and a.end > a.start]

    max_hands = 0
    three_hand = 0
    for t, tap_at_cnt in instants.items():
        active_holds = sum(1 for s, e in hold_intervals if s <= t < e - 10)
        # Count distinct active arc colors at t
        active_arc_colors = {c for s, e, c in arc_intervals if s <= t < e - 10}
        # Note: taps/arctaps at exact hold/arc start are already separate objects
        total_hands = tap_at_cnt + active_holds + len(active_arc_colors)
        if total_hands > max_hands:
            max_hands = total_hands
        if total_hands > 2:
            three_hand += 1

    report.max_simultaneous_hands = max_hands
    report.three_hand_events = three_hand
    return report.finalize()
