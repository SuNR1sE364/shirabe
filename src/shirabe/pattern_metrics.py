"""Fixed hand-pattern, single-hand speed limit, and horizontal layout diagnostics.

Provides reusable, AFF-level pattern and layout metrics covering:
1. Double-start 16th-note stream / trill rates (excluding mid-stream segments).
2. Unified Arc + Hold single-hand fast 3-note runs
   (sharing exact thresholds with `SingleHandFastRunFault`).
3. Sky-note center bias, 0/0.5/1 three-point concentration, distinct X diversity,
   230 ms center-continuation rate, arc head/tail center rates, and short-arc/hold counts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any

from .aff_parser import AffChart, ArcEvent, interpolate_arc
from .cleaner import clean_chart
from .postprocess import analyze_sustain_ends, arc_chains
from .validator import (
    MAX_PLAYABLE_Y,
    SINGLE_HAND_END_MARGIN_MS,
    SINGLE_HAND_FAST_MAX_DT_MS,
    SINGLE_HAND_FAST_MS,
    SINGLE_HAND_FAST_SPAN_MS,
    SINGLE_HAND_SPAN_DIST,
    SINGLE_HAND_STEP_DIST,
    _build_playable_arc_chains,
    is_single_hand_fast_triplet,
    lane_to_arc_x,
)


@dataclass(frozen=True)
class SingleHandFastRunHit:
    sustain_kind: str  # "arc" | "hold"
    sustain_id: int  # arc color (0/1) or hold lane (1..4)
    sustain_start: int
    sustain_end: int
    times: tuple[int, int, int]
    labels: tuple[str, str, str]
    max_step_dist: float
    span_dist: float


def build_playable_arc_chains(
    playable_arcs: list[ArcEvent],
) -> list[tuple[int, list[ArcEvent]]]:
    """Group same-color connected playable arcs into continuous chains across ARC_MOVE junctions."""
    return _build_playable_arc_chains(playable_arcs)


def find_single_hand_fast_runs(
    chart: AffChart,
    *,
    fast_ms: int = SINGLE_HAND_FAST_MS,
    span_ms: int = SINGLE_HAND_FAST_SPAN_MS,
    max_dt_ms: int = SINGLE_HAND_FAST_MAX_DT_MS,
    step_dist_thresh: float | None = SINGLE_HAND_STEP_DIST,
    span_dist_thresh: float | None = SINGLE_HAND_SPAN_DIST,
    t_min: int | None = None,
    t_max: int | None = None,
) -> list[SingleHandFastRunHit]:
    """Detect all active Arc/Hold strict-interior single-hand fast 3-note runs."""
    if fast_ms <= 0:
        return []
    noinput = {tg.group_id for tg in chart.timing_groups if tg.is_noinput}
    taps = [t for t in chart.taps if t.group_id not in noinput]
    holds = [h for h in chart.holds if h.group_id not in noinput and h.end > h.start]
    arcs = [a for a in chart.arcs if a.group_id not in noinput]
    playable_arcs = [
        a for a in arcs if not a.is_skyline
        and (a.end > a.start or (a.end == a.start and math.hypot(a.x2 - a.x1, a.y2 - a.y1) >= 1e-4))
    ]
    chains = build_playable_arc_chains(playable_arcs)

    # Collect discrete single-hand note events: (kind, label, x, y, hold_lane_or_none)
    notes_by_t: dict[int, list[tuple[str, str, float, float, int | None]]] = defaultdict(list)
    for tap in taps:
        if t_min is not None and (tap.time < t_min or tap.time >= t_max):
            continue
        notes_by_t[tap.time].append(("TAP", f"L{tap.lane}", lane_to_arc_x(tap.lane), 0.0, None))
    for h in holds:
        if t_min is not None and (h.start < t_min or h.start >= t_max):
            continue
        notes_by_t[h.start].append(("HOLD", f"H{h.lane}", lane_to_arc_x(h.lane), 0.0, h.lane))
    for a in arcs:
        if a.is_skyline and a.arctaps:
            for at_t in a.arctaps:
                if t_min is not None and (at_t < t_min or at_t >= t_max):
                    continue
                ax, ay = interpolate_arc(a, float(at_t))
                notes_by_t[at_t].append(("AT", f"AT({ax:.2f},{ay:.2f})", ax, ay, None))

    sorted_times = sorted(notes_by_t)
    hits: list[SingleHandFastRunHit] = []

    def _scan_points(
        sustain_kind: str,
        sustain_id: int,
        s_start: int,
        s_end: int,
        pts: list[tuple[int, str, float, float]],
    ) -> None:
        for i in range(len(pts) - 2):
            t0, l0, x0, y0 = pts[i]
            t1, l1, x1, y1 = pts[i + 1]
            t2, l2, x2, y2 = pts[i + 2]
            ok, max_step, max_span = is_single_hand_fast_triplet(
                t0, x0, y0, t1, x1, y1, t2, x2, y2,
                fast_ms=fast_ms,
                span_ms=span_ms,
                max_dt_ms=max_dt_ms,
                step_dist_thresh=step_dist_thresh,
                span_dist_thresh=span_dist_thresh,
            )
            if ok:
                hits.append(
                    SingleHandFastRunHit(
                        sustain_kind=sustain_kind,
                        sustain_id=sustain_id,
                        sustain_start=s_start,
                        sustain_end=s_end,
                        times=(t0, t1, t2),
                        labels=(l0, l1, l2),
                        max_step_dist=max_step,
                        span_dist=max_span,
                    )
                )

    # 1. Active playable Arc chains (strictly covering t < end - margin)
    for color, segs in chains:
        cs, ce = segs[0].start, segs[-1].end
        if t_min is not None and (ce <= t_min or cs >= t_max):
            continue
        pts: list[tuple[int, str, float, float]] = []
        for t in sorted_times:
            if cs <= t < ce - SINGLE_HAND_END_MARGIN_MS:
                ev = notes_by_t[t][0]
                pts.append((t, ev[1], ev[2], ev[3]))
        _scan_points("arc", color, cs, ce, pts)

    # 2. Active Holds (strictly covering t < end - margin; exclude the hold itself)
    for h in holds:
        hs, he = h.start, h.end
        if t_min is not None and (he <= t_min or hs >= t_max):
            continue
        pts = []
        for t in sorted_times:
            if hs <= t < he - SINGLE_HAND_END_MARGIN_MS:
                others = [e for e in notes_by_t[t] if not (e[0] == "HOLD" and e[4] == h.lane)]
                if others:
                    ev = others[0]
                    pts.append((t, ev[1], ev[2], ev[3]))
        _scan_points("hold", h.lane, hs, he, pts)

    return hits


DOUBLE_TYPES = ("TT", "ST", "SS", "HT", "HS", "HH", "AT", "AS", "AH", "AA")


def analyze_chart_patterns(
    chart: AffChart,
    bpm: float | None = None,
    *,
    t_min: int | None = None,
    t_max: int | None = None,
    include_onset_multiplicity: bool = False,
) -> dict[str, Any]:
    """Compute fixed hand-pattern, single-hand fast-run, and center/layout diagnostics for one chart/window."""
    eff_bpm = float(bpm) if bpm and bpm > 0 else (
        float(chart.timings[0].bpm) if chart.timings and chart.timings[0].bpm > 0 else 160.0
    )
    def _in_win(t: int) -> bool:
        return (t_min is None or t_min <= t) and (t_max is None or t < t_max)

    clean = clean_chart(chart)
    chains = arc_chains(clean)
    tails = [tail for tail in analyze_sustain_ends(clean, chains) if _in_win(tail.end)]
    arc_tails = [a for a in tails if a.kind == "arc"]
    hold_tails = [h for h in tails if h.kind == "hold"]
    pseudo3_arc = sum(a.pseudo3 for a in arc_tails)
    pseudo3_hold = sum(h.pseudo3 for h in hold_tails)

    events_by_t: dict[int, list[tuple[str, float, float]]] = defaultdict(list)
    for tap in clean.taps:
        if _in_win(tap.time):
            events_by_t[tap.time].append(("TAP", lane_to_arc_x(tap.lane), 0.0))
    win_holds = [h for h in clean.holds if _in_win(h.start)]
    for h in win_holds:
        events_by_t[h.start].append(("HOLD", lane_to_arc_x(h.lane), 0.0))

    skies: list[tuple[int, float, float]] = []
    y_over_1 = sum(_in_win(a.start) and max(a.y1, a.y2) > MAX_PLAYABLE_Y + 1e-4 for a in clean.arc_segments)
    for at in clean.arctaps:
        if _in_win(at.time):
            rx, ry = round(at.x, 2), round(at.y, 2)
            events_by_t[at.time].append(("AT", rx, ry))
            skies.append((at.time, rx, ry))
            y_over_1 += int(at.y > MAX_PLAYABLE_Y + 1e-4)

    win_chains_head = [(c[0].color, c) for c in chains if _in_win(c[0].start)]
    win_chains_tail = [(c[0].color, c) for c in chains if _in_win(c[-1].end)]
    for _, segs in win_chains_head:
        s0 = segs[0]
        events_by_t[s0.start].append(("ARC_S", round(s0.x1, 2), round(s0.y1, 2)))

    kinds = {"TAP": "T", "HOLD": "H", "AT": "S", "ARC_S": "A"}
    pairs = Counter("".join(sorted(kinds[k] for k, _, _ in events))
                    for events in events_by_t.values() if len(events) == 2)
    doubles = sum(pairs.values())
    instant = pairs["TT"] + pairs["ST"] + pairs["SS"]
    double_heads = 0

    # 1. Double-start 16th-note runs (maximal runs => excludes mid-stream segments)
    times = sorted(events_by_t)
    sixteenth_ms = 60000.0 / eff_bpm / 4.0
    tol = sixteenth_ms * 0.25

    runs_16th = 0
    runs_16th_4plus = 0
    dbl_any_16th = 0
    dbl_inst_16th = 0
    dbl_trill_16th = 0
    dbl_trill_4plus = 0

    i = 0
    while i < len(times):
        run = [times[i]]
        j = i + 1
        while j < len(times) and abs((times[j] - run[-1]) - sixteenth_ms) <= tol:
            run.append(times[j])
            j += 1
        if len(run) >= 3:
            runs_16th += 1
            if len(run) >= 4:
                runs_16th_4plus += 1
            evs0 = events_by_t[run[0]]
            inst0 = [e for e in evs0 if e[0] in ("TAP", "AT")]
            double_heads += int(len(evs0) == 2)
            if len(evs0) >= 2:
                dbl_any_16th += 1
            if len(inst0) >= 2:
                dbl_inst_16th += 1
                # Rigorous trill check: following notes are single Tap/ArcTap with alternating/moving positions
                next_ok = all(
                    len(events_by_t[t]) == 1 and events_by_t[t][0][0] in ("TAP", "AT")
                    for t in run[1:3]
                )
                if next_ok:
                    p1 = events_by_t[run[1]][0]
                    p2 = events_by_t[run[2]][0]
                    # Check alternating/non-stationary interaction after the double start
                    moved = math.hypot(p2[1] - p1[1], p2[2] - p1[2]) > 0.05
                    if moved:
                        dbl_trill_16th += 1
                        if len(run) >= 4 and len(events_by_t[run[3]]) == 1 and events_by_t[run[3]][0][0] in ("TAP", "AT"):
                            dbl_trill_4plus += 1
        i = j

    # 2. Single-hand fast 3-note runs (Arc + Hold unified)
    sh_hits = find_single_hand_fast_runs(chart, t_min=t_min, t_max=t_max)
    sh_arc = sum(1 for h in sh_hits if h.sustain_kind == "arc")
    sh_hold = sum(1 for h in sh_hits if h.sustain_kind == "hold")

    # 3. Sky center bias, 0/0.5/1 concentration, distinct X, 230ms center continuation, arc head/tail center
    def _is_center(x: float) -> bool:
        return abs(x - 0.5) < 1e-6

    def _is_three(x: float) -> bool:
        return abs(x) < 1e-6 or abs(x - 0.5) < 1e-6 or abs(x - 1.0) < 1e-6

    sky_total = len(skies)
    sky_c = (sum(1 for _, x, _ in skies if _is_center(x)) / sky_total) if sky_total else None
    sky_three = (sum(1 for _, x, _ in skies if _is_three(x)) / sky_total) if sky_total else None
    sky_distinct_x = len({x for _, x, _ in skies})

    solo_skies = [(t, x, y) for t, x, y in sorted(skies) if len(events_by_t[t]) == 1]
    sky_solo_total = len(solo_skies)
    sky_solo_c = (sum(1 for _, x, _ in solo_skies if _is_center(x)) / sky_solo_total) if sky_solo_total else None

    # 230ms center-continuation rate on solo skies
    center_rep_num = 0
    center_rep_den = 0
    for k in range(1, len(solo_skies)):
        pt, px, _ = solo_skies[k - 1]
        ct, cx, _ = solo_skies[k]
        if _is_center(px) and 0 < (ct - pt) <= 230:
            center_rep_den += 1
            if _is_center(cx):
                center_rep_num += 1
    sky_center_repeat_230ms = (center_rep_num / center_rep_den) if center_rep_den else None

    n_heads = len(win_chains_head)
    head_c = (sum(1 for _, segs in win_chains_head if _is_center(round(segs[0].x1, 2))) / n_heads) if n_heads else None
    n_tails = len(win_chains_tail)
    tail_c = (sum(1 for _, segs in win_chains_tail if _is_center(round(segs[-1].x2, 2))) / n_tails) if n_tails else None
    short_arcs = sum(1 for _, segs in win_chains_head if (segs[-1].end - segs[0].start) <= 150)

    return dict(
        bpm=round(eff_bpm, 2),
        onset_ticks=len(times),
        double_ticks=doubles,
        instant_double_ticks=instant,
        long_pair_ticks=doubles - instant,
        outside_heads_double_ticks=doubles - double_heads,
        total_notes=sum(map(len, events_by_t.values())),
        notes_in_double=2 * doubles,
        double_rate=doubles / len(times) if times else None,
        **{f"double_{kind}": pairs[kind] for kind in DOUBLE_TYPES},
        **({"onset_multiplicity": {t: len(events_by_t[t]) for t in times}} if include_onset_multiplicity else {}),
        pseudo3_arc=pseudo3_arc,
        pseudo3_hold=pseudo3_hold,
        pseudo3_total=pseudo3_arc + pseudo3_hold,
        flush_arc_rate=sum(a.flush for a in arc_tails) / len(arc_tails) if arc_tails else None,
        flush_hold_rate=sum(h.flush for h in hold_tails) / len(hold_tails) if hold_tails else None,
        arc_chains=n_heads,
        short_arcs=short_arcs,
        holds=len(win_holds),
        no_hold=int(len(win_holds) == 0),
        runs_16th=runs_16th,
        runs_16th_4plus=runs_16th_4plus,
        dbl_any_16th=dbl_any_16th,
        dbl_inst_16th=dbl_inst_16th,
        dbl_trill_16th=dbl_trill_16th,
        dbl_trill_4plus=dbl_trill_4plus,
        dbl_any_rate=(dbl_any_16th / runs_16th) if runs_16th else None,
        dbl_trill_rate=(dbl_trill_16th / runs_16th) if runs_16th else None,
        single_hand_fast_arc=sh_arc,
        single_hand_fast_hold=sh_hold,
        single_hand_fast_total=len(sh_hits),
        sky_total=sky_total,
        sky_c=sky_c,
        sky_solo_c=sky_solo_c,
        sky_center_repeat_230ms=sky_center_repeat_230ms,
        sky_three_pct=sky_three,
        sky_distinct_x=sky_distinct_x,
        head_c=head_c,
        tail_c=tail_c,
        y_over_1=y_over_1,
    )


def analyze_sustains(chart: AffChart, grid, *, plan=None, bindings=None, tick_shift=0):
    """Score a reparsed AFF, using its output timing and the source musical grid."""
    from itertools import combinations
    import numpy as np
    from .arc_combo import JudgeChart
    from .validator import arc_density_hits

    judge = JudgeChart(chart)
    tick = lambda t: round(grid.ms_to_beat(t) * 24) + tick_shift
    chains = [[chart.arcs[i] for i in ids] for ids in judge.chains()]
    chains = [c for c in chains if c[-1].end > c[0].start]
    holds = [h for h in chart.holds if h.group_id not in judge.noinput and h.end > h.start]
    hold_combos = [len(judge.hold(h)) for h in holds]
    lens = [tick(c[-1].end) - tick(c[0].start) for c in chains]
    onsets = {a.time for a in chart.taps if a.group_id not in judge.noinput}
    onsets.update(t for a in chart.arcs if a.group_id not in judge.noinput for t in a.arctaps)
    onsets.update(h.start for h in holds)
    onsets.update(c[0].start for c in chains)
    bends = [a for c in chains for a in c[:-1]]
    segments = [a for c in chains for a in c]
    singles = Counter()
    for i in judge.order:
        if sum(n for _, n in judge.arc(i)) == 1:
            singles["connected" if judge.prev[i] or judge.next[i] else "isolated"] += 1

    def ratio(num, den):
        return num / den if den else None

    def sizes(lengths):
        return dict(
            count=len(lengths),
            beats=sum(lengths) / 24,
            p25_50_75_90=np.percentile(np.asarray(lengths) / 24, [25, 50, 75, 90]).tolist()
            if lengths
            else None,
        )

    def overlap(a, b, c, d):
        return a < d and c < b

    pairs = exact = near = 0
    for c, d in combinations(chains, 2):
        if c[0].color == d[0].color or c[0].start != d[0].start or c[-1].end != d[-1].end:
            continue
        if tick(c[-1].end) - tick(c[0].start) < 48:
            continue
        pairs += 1
        exact += len(c) == len(d) and all(
            (a.start, a.end, a.easing) == (b.start, b.end, b.easing)
            and abs(a.x1 + b.x1 - 1) < 1e-5
            and abs(a.x2 + b.x2 - 1) < 1e-5
            and a.y1 == b.y1
            and a.y2 == b.y2
            for a, b in zip(c, d)
        )
        matches = 0
        samples = range(c[0].start, c[-1].end, 10)
        for t in samples:
            x, y = interpolate_arc(next(a for a in c if a.end > t), t)
            u, v = interpolate_arc(next(a for a in d if a.end > t), t)
            matches += math.hypot(x + u - 1, y - v) < 0.075
        near += matches >= 0.8 * len(samples)

    buckets = {
        k: []
        for k in (
            "one_lt_half",
            "one_half_one",
            "one_one_1.5",
            "one_ge_1.5",
            "multi_lt_1.5",
            "multi_1.5",
            "multi_1.5_2",
            "multi_ge_2",
        )
    }
    regions = {"mixed": [], "no_plan_arc": []}
    for h, n in zip(holds, hold_combos):
        dt = tick(h.end) - tick(h.start)
        if n == 1:
            tag = (
                "one_lt_half"
                if dt < 12
                else "one_half_one"
                if dt < 24
                else "one_one_1.5"
                if dt < 36
                else "one_ge_1.5"
            )
        else:
            tag = (
                "multi_lt_1.5"
                if dt < 36
                else "multi_1.5"
                if dt == 36
                else "multi_1.5_2"
                if dt < 48
                else "multi_ge_2"
            )
        buckets[tag].append(dt)
        if plan is not None:
            mixed = any(
                e.kind == "arc" and overlap(e.start_tick, e.end_tick, tick(h.start), tick(h.end))
                for e in plan.events
            )
            regions["mixed" if mixed else "no_plan_arc"].append(dt)
    paired = [(a, b) for a, b in combinations(holds, 2) if overlap(a.start, a.end, b.start, b.end)]
    result = dict(
        arc=sizes(lens),
        single_isolated=singles["isolated"],
        single_connected=singles["connected"],
        share_2=ratio(sum(x for x in lens if x >= 48), sum(lens)),
        share_4=ratio(sum(x for x in lens if x >= 96), sum(lens)),
        long_pairs=pairs,
        exact_mirror=ratio(exact, pairs),
        near_mirror=ratio(near, pairs),
        off_onset=ratio(sum(a.end not in onsets for a in bends), len(bends)),
        middle_y=ratio(sum(0.25 < a.y2 < 0.75 for a in bends), len(bends)),
        easing=dict(Counter(a.easing for a in segments)),
        burst=ratio(sum(1 for _ in arc_density_hits(chart)), len(segments)),
        micro=ratio(sum(tick(a.end) - tick(a.start) in (1, 2) for a in segments), len(segments)),
        holds={k: sizes(v) for k, v in buckets.items()},
        no_hold=int(not holds),
        double_hold=len(paired),
        staggered=sum(a.start == b.start and a.end != b.end for a, b in paired),
        arc_hold=sum(overlap(c[0].start, c[-1].end, h.start, h.end) for c in chains for h in holds),
    )
    if plan is not None:
        from .arc_combo import export_hold

        ms = lambda t: round(grid.beat_to_ms((t - tick_shift) / 24))
        result["hold_regions"] = {k: sizes(v) for k, v in regions.items()}
        for kind in ("arc", "hold"):
            expected = [e for e in plan.events if e.kind == kind]
            actual_ms = (
                [(c[0].start, c[-1].end, c[0].color, 0) for c in chains]
                if kind == "arc"
                else [(h.start, h.end, h.lane, n) for h, n in zip(holds, hold_combos)]
            )

            def _exp_ms(e):
                a_m, b_m = ms(e.start_tick), ms(e.end_tick)
                if kind == "hold":
                    a_m, b_m, _ = export_hold(a_m, b_m, grid)
                return max(0, a_m), max(0, b_m)

            times = Counter((a, b) for a, b, _, _ in actual_ms)
            target = Counter(_exp_ms(e) for e in expected)
            result[kind + "_exact"] = ratio(sum((times & target).values()), len(expected))
            if bindings is not None:
                matched = [
                    n
                    for e in expected
                    for a, b, channel, n in actual_ms
                    if (a, b, channel) == (*_exp_ms(e), bindings[e.id])
                ]
                result[kind + "_binding"] = ratio(len(matched), len(expected))
                if kind == "hold":
                    result["hold_downgrade"] = ratio(sum(n < 2 for n in matched), len(matched))
    return result
