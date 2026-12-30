"""Release sustains early at pseudo-three-hand or color-switch conflicts, preserving all onsets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
import math
from typing import Literal

from .aff_parser import interpolate_arc
from .beat_grid import BeatGrid
from .cleaner import (
    CleanArcSegment, CleanArcTap, CleanChart, CleanHold, CleanTap, is_arc_connected, sort_clean_chart,
)
from .validator import (
    ARC_COLOR_SWITCH_MS, ARC_COLOR_SWITCH_RADIUS,
    ARCTAP_ON_ARC_RADIUS, MIN_ARCTAP_DIST, TAP_TOO_NEAR_MS,
    SINGLE_HAND_END_MARGIN_MS, SINGLE_HAND_FAST_MAX_DT_MS, SINGLE_HAND_SPAN_DIST, SINGLE_HAND_STEP_DIST,
    _point_to_segment_dist,
    ground_conflict, is_single_hand_fast_triplet, lane_to_arc_x,
)


@dataclass(frozen=True)
class PseudoThreeHandPostprocessConfig:
    enabled: bool = True
    trim_beats: float = 0.25
    short_mode: Literal["downgrade", "halve"] = "downgrade"
    end_tol_ms: int = 2

    def __post_init__(self) -> None:
        if self.trim_beats <= 0 or self.end_tol_ms < 0 or self.short_mode not in ("downgrade", "halve"):
            raise ValueError(f"Invalid pseudo-three-hand configuration: {self}")


@dataclass
class PseudoThreeHandPostprocessStats:
    arc_pseudo3_found: int = 0
    hold_pseudo3_found: int = 0
    arcs_trimmed: int = 0
    holds_trimmed: int = 0
    arcs_downgraded_to_arctap: int = 0
    holds_downgraded_to_tap: int = 0
    arcs_halved: int = 0
    holds_halved: int = 0
    arcs_downgrade_blocked_halved: int = 0
    holds_downgrade_blocked_halved: int = 0
    cuts_clamped_to_previous_ms: int = 0
    arcs_unchanged: int = 0
    holds_unchanged: int = 0
    arcs_restart_conflicts_trimmed: int = 0
    protected_conflicts: int = 0


ArcChain = list[CleanArcSegment]


def arc_chains(chart: CleanChart) -> list[ArcChain]:
    """Keep simultaneous snaps in file order, including isolated snaps for round trips."""
    chains: list[ArcChain] = []
    for seg in sorted(chart.arc_segments, key=lambda a: (a.color, a.start, a.end)):
        if not chains or not is_arc_connected(chains[-1][-1], seg):
            chains.append([])
        chains[-1].append(seg)
    return chains


@dataclass(frozen=True)
class SustainEnd:
    kind: Literal["arc", "hold"]
    index: int
    start: int
    end: int
    flush: bool
    pseudo3: bool


def analyze_sustain_ends(chart: CleanChart, chains: list[ArcChain], tol: int = 2) -> list[SustainEnd]:
    """Classify all tails against the original timeline before editing any of them."""
    arcs = [(i, c[0].start, c[-1].end, c[0].color) for i, c in enumerate(chains)
            if c[-1].end > c[0].start]
    holds = [(i, h.start, h.end, None) for i, h in enumerate(chart.holds) if h.end > h.start]
    sustains = arcs + holds
    onsets = Counter(t.time for t in chart.taps)
    onsets.update(a.time for a in chart.arctaps)
    onsets.update(s for _, s, _, _ in sustains)
    exempt = {i for i, _, e, color in arcs
              if any(j != i and c == color and abs(s - e) <= tol for j, s, _, c in arcs)}

    result = []
    for i, start, end, color in sustains:
        if color is not None and i in exempt:
            continue
        lo, hi = end - tol, end + tol
        # A very short sustain can also start in the tolerance window. Count it once.
        new = sum(onsets[t] for t in range(lo, hi + 1)) - int(start >= lo)
        others = sum(
            s < lo and (e > hi or (lo <= e <= hi and (c is None or j not in exempt)))
            for j, s, e, c in sustains if (j, c) != (i, color)
        )
        result.append(SustainEnd("arc" if color is not None else "hold", i, start, end,
                                 new > 0, new + others >= 2))
    return result


def _round_x(x: float) -> float:
    # Resolve half-cent ties in integer hundredths so mirror pairs round in opposite directions.
    return round(round(x * 100, 10)) / 100


def _cut_arc(chain: ArcChain, cut: int) -> ArcChain:
    kept = []
    for seg in chain:
        if seg.start >= cut:
            break
        if seg.end > cut:
            x, y = interpolate_arc(seg, cut)
            kept.append(replace(seg, end=cut, x2=_round_x(x), y2=round(y, 2), easing="s"))
            break
        kept.append(seg)
    while kept:
        a = kept[-1]
        if a.start != a.end or math.hypot(a.x2 - a.x1, a.y2 - a.y1) >= 1e-4:
            break
        kept.pop()
    return kept if any(a.end > a.start for a in kept) else []


def _color_switch_conflict_start(chain: ArcChain, chain_idx: int, chains: list[ArcChain]) -> int | None:
    """Earliest opposite-color head within the validator's time and distance limits."""
    end = chain[-1]
    return min((
        other[0].start for j, other in enumerate(chains)
        if j != chain_idx and other and other[0].color != end.color
        and -2 <= other[0].start - end.end <= ARC_COLOR_SWITCH_MS
        and math.hypot(other[0].x1 - end.x2, other[0].y1 - end.y2) <= ARC_COLOR_SWITCH_RADIUS + 1e-9
    ), default=None)


def _safe_cut_arc(chains: list[ArcChain], i: int, cut: int) -> ArcChain:
    original = chains[i]
    # Always interpolate from the original curve. Moving the cut can expose an earlier head.
    while cut > original[0].start and (kept := _cut_arc(original, cut)):
        conflict = _color_switch_conflict_start(kept, i, chains)
        if conflict is None:
            return kept
        cut = min(cut - 1, conflict - ARC_COLOR_SWITCH_MS - 1)
    return []


def _can_tap(h: CleanHold, taps: list[CleanTap], arctaps: list[CleanArcTap], holds: list[CleanHold]) -> bool:
    return not (
        any(t.lane == h.lane and abs(t.time - h.start) < TAP_TOO_NEAR_MS for t in taps)
        or any(o is not h and o.lane == h.lane and o.start <= h.start <= o.end for o in holds)
        or any(
            a.time == h.start and ground_conflict(h.lane, a.x, a.y) for a in arctaps
        )
    )


def _creates_fast_run(at: CleanArcTap, taps: list[CleanTap], arctaps: list[CleanArcTap],
                      holds: list[CleanHold], chains: list[ArcChain], *,
                      step_dist_thresh: float | None = SINGLE_HAND_STEP_DIST,
                      span_dist_thresh: float | None = SINGLE_HAND_SPAN_DIST) -> bool:
    """An Arc head becomes an instantaneous note and can complete a fast one-hand run."""
    t = at.time
    active = [(h.start, h.end, h.lane) for h in holds if h.start <= t < h.end - SINGLE_HAND_END_MARGIN_MS]
    active.extend((c[0].start, c[-1].end, None) for c in chains
                  if c and c[0].start <= t < c[-1].end - SINGLE_HAND_END_MARGIN_MS)
    for start, end, lane in active:
        lo = max(start, t - 2 * SINGLE_HAND_FAST_MAX_DT_MS)
        hi = min(end - SINGLE_HAND_END_MARGIN_MS, t + 2 * SINGLE_HAND_FAST_MAX_DT_MS + 1)
        points = [(p.time, lane_to_arc_x(p.lane), 0.0) for p in taps if lo <= p.time < hi]
        points.extend((h.start, lane_to_arc_x(h.lane), 0.0) for h in holds
                      if lo <= h.start < hi and (h.start, h.lane) != (start, lane))
        points.extend((p.time, p.x, p.y) for p in arctaps if lo <= p.time < hi)
        points.append((t, at.x, at.y))
        # Match the validator's first note at each timestamp.
        by_time = {}
        for point in points:
            by_time.setdefault(point[0], point)
        points = [by_time[ms] for ms in sorted(by_time)]
        for a, b, c in zip(points, points[1:], points[2:]):
            if t in (a[0], b[0], c[0]) and is_single_hand_fast_triplet(
                *a, *b, *c, step_dist_thresh=step_dist_thresh, span_dist_thresh=span_dist_thresh,
            )[0]:
                return True
    return False


def _can_arctap(at: CleanArcTap, taps: list[CleanTap], arctaps: list[CleanArcTap],
                chains: list[ArcChain], holds: list[CleanHold]) -> bool:
    t, x, y = at.time, at.x, at.y
    if any(a.time == t and math.hypot(a.x - x, a.y - y) < MIN_ARCTAP_DIST - 1e-9 for a in arctaps):
        return False
    if any(p.time == t and ground_conflict(p.lane, x, y) for p in taps):
        return False
    if any(h.start == t and ground_conflict(h.lane, x, y) for h in holds):
        return False
    for chain in chains:
        if not chain or not chain[0].start < t < chain[-1].end:
            continue
        for seg in chain:
            if seg.start <= t <= seg.end:
                if seg.start == seg.end:
                    dist = _point_to_segment_dist(x, y, seg.x1, seg.y1, seg.x2, seg.y2)
                else:
                    ix, iy = interpolate_arc(seg, t)
                    dist = math.hypot(ix - x, iy - y)
                if dist < ARCTAP_ON_ARC_RADIUS - 1e-9:
                    return False
    return True


def postprocess_pseudo_three_hands(
    chart: CleanChart, grid: BeatGrid, cfg: PseudoThreeHandPostprocessConfig | None = None,
    *, sustain_plan=None, bindings=None, tick_shift=0,
) -> tuple[CleanChart, PseudoThreeHandPostprocessStats]:
    cfg = cfg or PseudoThreeHandPostprocessConfig()
    stats = PseudoThreeHandPostprocessStats()
    chains = arc_chains(chart)
    protected = set()
    if sustain_plan is not None:
        from .sustain_check import check_sustains
        protected = check_sustains(chart, grid, sustain_plan, bindings, tick_shift)
    if not cfg.enabled:
        return chart, stats
    tails = analyze_sustain_ends(chart, chains, cfg.end_tol_ms)
    taps, arctaps = list(chart.taps), list(chart.arctaps)
    holds = dict(enumerate(chart.holds))
    short = []
    for tail in tails:
        if not tail.pseudo3:
            continue
        if (tail.kind, tail.index) in protected:
            stats.protected_conflicts += 1
            continue
        i, start, e = tail.index, tail.start, tail.end
        cut = round(grid.beat_to_ms(grid.ms_to_beat(e) - cfg.trim_beats))
        if cut >= e:
            cut = e - 1
            stats.cuts_clamped_to_previous_ms += 1
        if tail.kind == "hold":
            stats.hold_pseudo3_found += 1
            if cut > start:
                holds[i] = replace(holds[i], end=cut)
                stats.holds_trimmed += 1
                continue
        else:
            stats.arc_pseudo3_found += 1
            if kept := _safe_cut_arc(chains, i, cut):
                chains[i] = kept
                stats.arcs_trimmed += 1
                continue
        short.append(tail)

    # Process in onset order so collision checks see the final shape of earlier sustains.
    def priority(tail: SustainEnd) -> tuple[int, str, int, float, float]:
        if tail.kind == "hold":
            return tail.start, tail.kind, tail.end, 0., 0.
        head = chains[tail.index][0]
        # A color swap and horizontal reflection preserve the head's color-relative X.
        x = head.x1 if head.color == 0 else 1 - head.x1
        return tail.start, tail.kind, tail.end, _round_x(x), round(head.y1, 2)

    downgrade = cfg.short_mode == "downgrade"
    for (start, kind, e, _, _), group in groupby(sorted(short, key=priority), key=priority):
        indices = [tail.index for tail in group]
        mid = start + max(1, (e - start) // 2)
        if kind == "hold":
            for i in indices:
                h = holds[i]
                if downgrade and _can_tap(h, taps, arctaps, list(holds.values())):
                    taps.append(CleanTap(start, h.lane))
                    del holds[i]
                    stats.holds_downgraded_to_tap += 1
                elif mid >= e:
                    stats.holds_unchanged += 1
                else:
                    holds[i] = replace(h, end=mid)
                    if downgrade:
                        stats.holds_downgrade_blocked_halved += 1
                    else:
                        stats.holds_halved += 1
            continue

        # Mirror-related heads must see the same coverage, even if one is halved.
        tied = len(indices) > 1
        active = chains.copy() if tied else chains
        existing = arctaps.copy() if tied else arctaps
        for i in indices:
            head = active[i][0]
            at = CleanArcTap(start, _round_x(head.x1), round(head.y1, 2))
            too_close = tied and abs(2 * at.x - 1) < MIN_ARCTAP_DIST - 1e-9
            others = [c for j, c in enumerate(active) if j != i and c]
            if (downgrade and not too_close and _can_arctap(at, taps, existing, others, list(holds.values()))
                    and not _creates_fast_run(at, taps, existing, list(holds.values()), others)):
                arctaps.append(at)
                chains[i] = []
                stats.arcs_downgraded_to_arctap += 1
            elif mid >= e or not (kept := _safe_cut_arc(active, i, mid)):
                stats.arcs_unchanged += 1
            else:
                chains[i] = kept
                if downgrade:
                    stats.arcs_downgrade_blocked_halved += 1
                else:
                    stats.arcs_halved += 1

    # Same-color restarts are exempt from pseudo3, but their old tails can still
    # conflict with a later opposite-color head. Preserve the restart and both onsets.
    classified = {tail.index for tail in tails if tail.kind == "arc"}
    for i, chain in enumerate(chains):
        if ("arc", i) in protected or not chain or i in classified or chain[-1].end <= chain[0].start:
            continue
        conflict = _color_switch_conflict_start(chain, i, chains)
        if conflict is not None and (kept := _safe_cut_arc(chains, i, conflict - ARC_COLOR_SWITCH_MS - 1)):
            chains[i] = kept
            stats.arcs_restart_conflicts_trimmed += 1

    result = replace(chart, taps=taps, arctaps=arctaps,
                     holds=list(holds.values()),
                     arc_segments=[seg for chain in chains for seg in chain])
    sort_clean_chart(result)
    if sustain_plan is not None:
        check_sustains(result, grid, sustain_plan, bindings, tick_shift)
    return result, stats
