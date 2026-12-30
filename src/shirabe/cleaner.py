"""Clean raw AffChart into canonical gameplay-only representation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .aff_parser import AffChart, interpolate_arc


@dataclass(frozen=True)
class CleanTap:
    time: int
    lane: int  # 1..4


@dataclass(frozen=True)
class CleanHold:
    start: int
    end: int
    lane: int  # 1..4


@dataclass(frozen=True)
class CleanArcTap:
    time: int
    x: float
    y: float


@dataclass(frozen=True)
class CleanArcSegment:
    start: int
    end: int
    x1: float
    y1: float
    x2: float
    y2: float
    easing: str
    color: int  # 0 (blue) or 1 (red)
    source_chain: str | None = None


@dataclass
class CleanStats:
    dropped_noinput_taps: int = 0
    dropped_noinput_holds: int = 0
    dropped_noinput_arcs: int = 0
    dropped_6k_taps: int = 0
    dropped_6k_holds: int = 0
    dropped_special_color_arcs: int = 0
    dropped_deco_skylines: int = 0
    dropped_overlapping_arcs: int = 0
    dropped_invalid_holds: int = 0
    kept_taps: int = 0
    kept_holds: int = 0
    kept_arctaps: int = 0
    kept_arc_segments: int = 0


@dataclass
class CleanChart:
    audio_offset: int
    taps: list[CleanTap] = field(default_factory=list)
    holds: list[CleanHold] = field(default_factory=list)
    arctaps: list[CleanArcTap] = field(default_factory=list)
    arc_segments: list[CleanArcSegment] = field(default_factory=list)
    stats: CleanStats = field(default_factory=CleanStats)

    def all_event_times(self) -> list[int]:
        times: list[int] = []
        times.extend(t.time for t in self.taps)
        for h in self.holds:
            times.append(h.start)
            times.append(h.end)
        times.extend(at.time for at in self.arctaps)
        for a in self.arc_segments:
            times.append(a.start)
            times.append(a.end)
        return times


def _resolve_same_color_overlaps(
    segs: list[CleanArcSegment],
    tolerance_ms: int = 2,
) -> tuple[list[CleanArcSegment], int]:
    """Keep a single clean non-overlapping stream per color (blue/red).

    Zero-length snaps (start == end) are allowed at the boundary of adjacent
    segments of the same color.
    """
    # Preserve file order for simultaneous snap moves. Sorting by X/Y breaks
    # connected chains when two zero-duration segments reverse direction.
    segs_sorted = sorted(segs, key=lambda a: (a.start, a.end))
    kept: list[CleanArcSegment] = []
    dropped = 0
    active_end = -10**9

    for seg in segs_sorted:
        if seg.start == seg.end:
            # Vertical/horizontal snap segment: valid if it sits at/after active_end - tol
            if seg.start < active_end - tolerance_ms:
                dropped += 1
                continue
            kept.append(seg)
            active_end = max(active_end, seg.end)
        else:
            if seg.start < active_end - tolerance_ms:
                dropped += 1
                continue
            kept.append(seg)
            active_end = seg.end

    return kept, dropped


def clean_chart(chart: AffChart, *, source_chains: dict[int, str] | None = None) -> CleanChart:
    """Strip visual-only gimmicks and normalize gameplay events."""
    noinput_groups = {tg.group_id for tg in chart.timing_groups if tg.is_noinput}
    stats = CleanStats()

    taps: list[CleanTap] = []
    for tap in chart.taps:
        if tap.group_id in noinput_groups:
            stats.dropped_noinput_taps += 1
            continue
        if tap.lane not in (1, 2, 3, 4):
            stats.dropped_6k_taps += 1
            continue
        taps.append(CleanTap(time=tap.time, lane=tap.lane))

    holds: list[CleanHold] = []
    for hold in chart.holds:
        if hold.group_id in noinput_groups:
            stats.dropped_noinput_holds += 1
            continue
        if hold.lane not in (1, 2, 3, 4):
            stats.dropped_6k_holds += 1
            continue
        if hold.end <= hold.start:
            stats.dropped_invalid_holds += 1
            continue
        holds.append(CleanHold(start=hold.start, end=hold.end, lane=hold.lane))

    arctaps: list[CleanArcTap] = []
    playable_by_color: dict[int, list[CleanArcSegment]] = {0: [], 1: []}

    for i, arc in enumerate(chart.arcs):
        if arc.group_id in noinput_groups:
            stats.dropped_noinput_arcs += 1
            continue
        if arc.is_skyline:
            if not arc.arctaps:
                stats.dropped_deco_skylines += 1
                continue
            for at_t in arc.arctaps:
                ax, ay = interpolate_arc(arc, float(at_t))
                arctaps.append(CleanArcTap(time=at_t, x=ax, y=ay))
            continue

        # Playable arc
        if arc.color not in (0, 1):
            stats.dropped_special_color_arcs += 1
            continue
        if arc.end < arc.start:
            continue
        playable_by_color[arc.color].append(
            CleanArcSegment(
                start=arc.start,
                end=arc.end,
                x1=arc.x1,
                y1=arc.y1,
                x2=arc.x2,
                y2=arc.y2,
                easing=arc.easing,
                color=arc.color,
                source_chain=source_chains[i] if source_chains is not None else None,
            )
        )

    arc_segments: list[CleanArcSegment] = []
    for color in (0, 1):
        kept, dropped = _resolve_same_color_overlaps(playable_by_color[color])
        arc_segments.extend(kept)
        stats.dropped_overlapping_arcs += dropped

    # Deduplicate exact duplicate taps / arctaps that sometimes occur across timinggroups
    taps = list(set(taps))
    holds = list(set(holds))
    stats.kept_taps = len(taps)
    stats.kept_holds = len(holds)
    stats.kept_arctaps = len(arctaps)
    stats.kept_arc_segments = len(arc_segments)

    result = CleanChart(
        audio_offset=chart.audio_offset,
        taps=taps,
        holds=holds,
        arctaps=arctaps,
        arc_segments=arc_segments,
        stats=stats,
    )
    sort_clean_chart(result)
    return result


def sort_clean_chart(chart: CleanChart) -> None:
    """Canonical order with stable same-color snap ordering."""
    chart.taps.sort(key=lambda t: (t.time, t.lane))
    chart.holds.sort(key=lambda h: (h.start, h.lane, h.end))
    chart.arctaps.sort(key=lambda a: (a.time, round(a.x, 3), round(a.y, 3)))
    chart.arc_segments.sort(key=lambda a: (a.start, a.color, a.end))


def mirror_clean_chart(chart: CleanChart) -> CleanChart:
    """Exact horizontal mirror augmentation (lane 1<->4, 2<->3, x -> 1-x, blue <-> red)."""
    mirrored = CleanChart(
        audio_offset=chart.audio_offset,
        taps=[CleanTap(time=t.time, lane=5 - t.lane) for t in chart.taps],
        holds=[CleanHold(start=h.start, end=h.end, lane=5 - h.lane) for h in chart.holds],
        arctaps=[CleanArcTap(time=a.time, x=round(1.0 - a.x, 14), y=a.y) for a in chart.arctaps],
        arc_segments=[
            CleanArcSegment(
                start=a.start,
                end=a.end,
                x1=round(1.0 - a.x1, 14),
                y1=a.y1,
                x2=round(1.0 - a.x2, 14),
                y2=a.y2,
                easing=a.easing,
                color=1 - a.color,
                source_chain=a.source_chain,
            )
            for a in chart.arc_segments
        ],
        stats=chart.stats,
    )
    sort_clean_chart(mirrored)
    return mirrored


def is_arc_connected(prev: CleanArcSegment, nxt: CleanArcSegment, time_tol_ms: int = 2) -> bool:
    """Return True if nxt continues directly from prev's endpoint."""
    if prev.color != nxt.color:
        return False
    if prev.source_chain is not None or nxt.source_chain is not None:
        return prev.source_chain == nxt.source_chain
    if abs(nxt.start - prev.end) > time_tol_ms:
        return False
    return math.hypot(nxt.x1 - prev.x2, nxt.y1 - prev.y2) <= 0.03


def clean_basic_actions(chart: AffChart, labels: dict) -> CleanChart:
    """Replace confirmed visual oscillations only. Invalid windows remain masked in the dataset."""
    from dataclasses import replace
    centers = {c["ids"][0]: c for c in labels["chains"] if c["centerline"]}
    remove = {i for c in centers.values() for i in c["ids"][1:]}
    shared = set(map(tuple, labels["shared_arctaps"]))
    source = {i: c["id"] for c in labels["chains"] for i in c["ids"]}
    arcs, sources = [], {}
    for i, a in enumerate(chart.arcs):
        if i in remove:
            continue
        if i in centers:
            a = replace(a, **centers[i]["centerline"])
        if a.arctaps:
            a = replace(a, arctaps=tuple(t for k, t in enumerate(a.arctaps) if (i, k) not in shared))
        if i in source:
            sources[len(arcs)] = source[i]
        arcs.append(a)
    return clean_chart(replace(chart, arcs=arcs), source_chains=sources)
