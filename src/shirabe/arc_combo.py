"""Arcaea 7.3.1c: single-precision timing, connectivity and judge points."""

import math
import struct
from bisect import bisect_left, bisect_right
from collections import defaultdict

from .aff_parser import AffChart, ArcEvent, HoldEvent


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def c_trunc_i32(x: float) -> int:
    return 0 if math.isnan(x) else math.trunc(x)


def calc_arc_interval(bpm: float, density_factor: float = 1.0) -> float:
    abs_bpm = abs(f32(bpm))
    factor = max(f32(density_factor), 1.0)
    if abs_bpm == 0.0:
        return math.inf
    divisor = f32(1.0) if abs_bpm >= f32(255.0) else f32(2.0)
    return f32(f32(f32(f32(60000.0) / abs_bpm) / divisor) / factor)


def generate_arc_judge_points(
    t1: int,
    t2: int,
    *,
    is_void: bool,
    no_input: bool,
    is_connected: bool,
    has_solid_next: bool,
    bpm: float,
    density_factor: float = 1.0,
) -> list[tuple[int, int]]:
    """返回 [(timestamp_ms, combo_kind), ...]，总物量 = sum(kind for _, kind in points)。"""
    if is_void or no_input:
        return []
    interval = calc_arc_interval(bpm, density_factor)
    duration = t2 - t1
    start_i = 0 if is_connected else 1
    count = 0 if math.isinf(interval) else c_trunc_i32(f32(float(duration) / interval))
    points: list[tuple[int, int]] = []

    if start_i < count:
        for i in range(start_i, count):
            t = c_trunc_i32(f32(f32(float(t1)) + f32(interval * f32(float(i)))))
            if t < t2:
                points.append((t, 1))

    if not points and duration != 0:
        t = c_trunc_i32(f32(f32(float(t1)) + f32(f32(float(duration)) * f32(0.5))))
        points.append((t, 1))

    if has_solid_next and not math.isinf(interval):
        c1 = c_trunc_i32(f32(float(duration) / interval))
        c2 = c_trunc_i32(f32(float(duration - 2) / interval))
        if c1 - 1 == c2 and len(points) >= 2:
            points.pop()
            last_t, _ = points[-1]
            points[-1] = (last_t, 2)

    return points


def min_plan_hold_ticks(bpm: float) -> int:
    return 72 if abs(f32(bpm)) >= 255 else 36


def hold_points(start: int, end: int, bpm: float, factor=1.0, *, no_input=False):
    return generate_arc_judge_points(
        start,
        end,
        bpm=bpm,
        density_factor=factor,
        no_input=no_input,
        is_connected=False,
        has_solid_next=False,
        is_void=False,
    )


def connects(a: ArcEvent, b: ArcEvent) -> bool:
    return (
        a.is_skyline == b.is_skyline
        and abs(a.end - b.start) <= 9
        and abs(f32(a.x2) - f32(b.x1)) < 0.1
        and f32(a.y2) == f32(b.y1)
    )


class JudgeChart:
    """Indices are AFF list offsets, independent of stable engine ordering."""

    def __init__(self, chart: AffChart):
        self.chart = chart
        self.factor = max(1.0, f32(chart.timing_point_density_factor or 1))
        self.noinput = {g.group_id for g in chart.timing_groups if g.is_noinput}
        self.timings = defaultdict(list)
        for t in sorted(chart.timings, key=lambda t: t.time):
            self.timings[t.group_id].append(t)
        self.order = sorted(range(len(chart.arcs)), key=lambda i: (chart.arcs[i].start, chart.arcs[i].end))
        self.prev = [[] for _ in chart.arcs]
        self.next = [[] for _ in chart.arcs]
        starts = [chart.arcs[i].start for i in self.order]
        for pos, i in enumerate(self.order):
            a = chart.arcs[i]
            lo = bisect_left(starts, a.end - 9, pos + 1)
            for j in self.order[lo : bisect_right(starts, a.end + 9, lo)]:
                b = chart.arcs[j]
                if connects(a, b) and (a.group_id in self.noinput) == (b.group_id in self.noinput):
                    self.prev[j].append(i)
                    self.next[i].append(j)

    def timing(self, note):
        ts = self.timings[note.group_id]
        if not ts:
            raise ValueError(f"No timing in group {note.group_id}: {note}")
        idx = bisect_right(ts, note.start, key=lambda t: t.time)
        return ts[max(0, idx - 1)].bpm, idx < len(ts) and ts[idx].time < note.end

    def hold(self, h: HoldEvent):
        return hold_points(
            h.start, h.end, self.timing(h)[0], self.factor, no_input=h.group_id in self.noinput
        )

    def arc(self, i: int):
        a = self.chart.arcs[i]
        return generate_arc_judge_points(
            a.start,
            a.end,
            bpm=self.timing(a)[0],
            density_factor=self.factor,
            is_void=a.is_skyline,
            no_input=a.group_id in self.noinput,
            is_connected=bool(self.prev[i]),
            has_solid_next=bool(self.next[i]),
        )

    def chains(self):
        """Follow same-color edges only. Prefer exact endpoints, then stable order."""
        ends = {}
        chains = []
        for i in self.order:
            a = self.chart.arcs[i]
            if a.is_skyline or a.group_id in self.noinput:
                continue
            candidates = [j for j in self.prev[i] if j in ends and self.chart.arcs[j].color == a.color]
            if candidates:
                tail = min(
                    candidates,
                    key=lambda j: (abs(self.chart.arcs[j].end - a.start), abs(self.chart.arcs[j].x2 - a.x1)),
                )
                chain = ends.pop(tail)
            else:
                chain = []
                chains.append(chain)
            chain.append(i)
            ends[i] = chain
        return chains


def export_hold(start, end, grid):
    """Project to the output timeline. Tick duration is measured before clamping."""
    ticks = round(grid.ms_to_beat(end) * 24) - round(grid.ms_to_beat(start) * 24)
    start, end = max(0, start), max(0, end)
    bpm = next(t.bpm for t in reversed(grid.to_aff_timings()) if t.time <= start)
    if ticks == min_plan_hold_ticks(bpm) and len(hold_points(start, end, bpm)) == 1:
        corrected = start + math.ceil(3 * calc_arc_interval(bpm))
        if corrected == end + 1:
            end = corrected
    return start, end, bpm
