"""Translate an exact chart interval to model windows and back, without audio shifts."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math

from shirabe.aff_parser import AffChart
from shirabe.beat_grid import build_beat_grid
from shirabe.validator import validate_aff


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    first_bar: int
    bars: int


def region(chart: AffChart, start: int, bars: int, duration_ms: float) -> Region | None:
    timings = sorted(chart.timings, key=lambda t: t.time)
    if not timings or timings[0].time != 0:
        raise ValueError("主时间组必须有 timing(0,...)")
    if any(t.bpm <= 0 or t.beats <= 0 for t in timings):
        raise ValueError("暂不支持停顿、反向或无小节线的 Timing")
    if any(b.time - a.time < 80 for a, b in zip(timings, timings[1:])):
        raise ValueError("Timing 间距小于 80 ms，无法可靠区分变速和 SV")
    if bars == 0 and start == -1:
        return None
    if start < 0 or bars <= 0:
        raise ValueError("起点应为非负谱面毫秒，小节数必须为正整数")
    # Integrate fractional measures, including meter changes. The model itself
    # always decodes whole four-beat windows, independent of editor meter.
    left = float(bars)
    cursor = float(start)
    for i, t in enumerate(timings):
        until = timings[i + 1].time if i + 1 < len(timings) else math.inf
        if until <= cursor:
            continue
        bar_ms = 60000 * t.beats / t.bpm
        count = min(left, (until - cursor) / bar_ms)
        cursor += count * bar_ms
        left -= count
        if left <= 0:
            break
    end = round(cursor)
    if end <= start or end + chart.audio_offset > duration_ms + 1:
        raise ValueError(f"区间 [{start}, {end}) 超出音频，检查小节数和 AudioOffset")
    grid, _ = build_beat_grid(timings, note_times=[])
    first = math.floor(grid.ms_to_beat(start) / 4)
    last = math.ceil(grid.ms_to_beat(end) / 4)
    return Region(start, end, first, last - first)


def retained(chart: AffChart, span: Region | None) -> AffChart:
    if span is None:
        return replace(chart, taps=[], holds=[], arcs=[])
    lo, hi = span.start, span.end

    def keep(note):
        if note.start >= hi or (note.start < lo and note.end <= lo):
            if not any(lo <= at < hi for at in getattr(note, "arctaps", ())):
                return True
        if lo <= note.start < hi and note.end <= hi and all(
            lo <= at < hi for at in getattr(note, "arctaps", ())
        ):
            return False
        raise ValueError(f"已有长物件跨越边界 ({note.start}–{note.end} ms)，请调整起点或小节数")

    return replace(chart, taps=[t for t in chart.taps if not lo <= t.time < hi],
                   holds=list(filter(keep, chart.holds)), arcs=list(filter(keep, chart.arcs)))


def select_result(generated: AffChart, outside: AffChart, span: Region | None,
                  duration_ms: float) -> AffChart:
    if generated.audio_offset != outside.audio_offset:
        raise ValueError("生成结果 AudioOffset 与工程不一致")
    result = generated
    if span is not None:
        lo, hi = span.start, span.end
        result = replace(generated,
                         taps=[t for t in generated.taps if lo <= t.time < hi],
                         holds=[h for h in generated.holds if lo <= h.start < hi and h.end <= hi],
                         arcs=[a for a in generated.arcs if lo <= a.start < hi and a.end <= hi
                               and all(lo <= at < hi for at in a.arctaps)])
    if not (result.taps or result.holds or any(not a.is_skyline or a.arctaps for a in result.arcs)):
        raise ValueError("区间内没有生成可玩物件，保留原谱")
    merged = replace(outside, taps=outside.taps + result.taps, holds=outside.holds + result.holds,
                     arcs=outside.arcs + result.arcs)

    def errors(chart):
        report = validate_aff(chart, audio_duration_ms=duration_ms)
        return Counter(f for f in report.faults if f.severity == "error")

    new_errors = errors(merged) - errors(outside)
    if new_errors:
        raise ValueError(f"合并后检谱失败: {list(new_errors)}")
    return result


def event_rows(chart: AffChart):
    for tap in chart.taps:
        yield ("T", tap.time, tap.lane)
    for hold in chart.holds:
        yield ("H", hold.start, hold.end, hold.lane)
    for a in chart.arcs:
        yield ("A", a.start, a.end, a.x1, a.x2, a.easing, a.y1, a.y2,
               a.color, int(a.is_skyline), *a.arctaps)

