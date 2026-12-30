"""Raw AFF evidence and aligned basic-action supervision, before token compression."""

from collections import Counter, defaultdict
from dataclasses import asdict

from .aff_parser import interpolate_arc
from .arc_combo import JudgeChart, export_hold, hold_points, min_plan_hold_ticks
from .sustain_plan import SongSustainPlan


def _combo(points):
    return sum(kind for _, kind in points)


def _unsafe(spans, singles):
    """Scan both timelines before resolving overlaps. Ends release before heads."""
    changes = Counter()
    for a, b in spans:
        if b > a:
            changes[a] += 1
            changes[b] -= 1
    active = 0
    for t in sorted(changes.keys() | singles.keys()):
        active += changes[t]
        if active + singles[t] > 2:
            yield t


def _expand(reasons, spans, n):
    """Mask entire connected contaminated regions, including both boundary ticks."""
    result = []
    for a, b, reason in sorted(reasons + [(a, b, "") for a, b in spans]):
        a, b = max(0, a), min(n - 1, b)
        if a > b:
            continue
        if result and result[-1][1] >= a:
            result[-1][1] = max(result[-1][1], b)
            if reason:
                result[-1][2].add(reason)
        else:
            result.append([a, b, {reason} if reason else set()])
    return [(a, b + 1, sorted(r)) for a, b, r in result if r]


def extract_labels(chart, grid, shift, n, key, grid_sig, constant):
    judge = JudgeChart(chart)
    tick = lambda ms: round(grid.ms_to_beat(ms) * 24) + shift
    time = lambda t: round(grid.beat_to_ms((t - shift) / 24))
    bpm_at = lambda t: next(x.bpm for x in reversed(grid.to_aff_timings()) if x.time <= max(0, time(t)))
    raw_arcs, holds, chains = [], [], []
    reasons, spans, objects = [], [], []
    singles = Counter(t.time for t in chart.taps if t.group_id not in judge.noinput)
    for tap in chart.taps:
        if tap.group_id not in judge.noinput and tap.lane not in (1, 2, 3, 4):
            reasons.append((tick(tap.time), tick(tap.time), "outside_four_lanes"))
    motion = judge.chains()
    heads = Counter((chart.arcs[c[0]].start, chart.arcs[c[0]].x1, chart.arcs[c[0]].y1) for c in motion)
    shared = []
    snaps = defaultdict(list)
    for i, a in enumerate(chart.arcs):
        pts = judge.arc(i)
        bpm, cross = judge.timing(a)
        raw_arcs.append(
            dict(
                id=i,
                **asdict(a),
                bpm=bpm,
                cross_timing=cross,
                points=pts,
                raw_combo=_combo(pts),
                next=judge.next[i],
                prev=judge.prev[i],
                noinput=a.group_id in judge.noinput,
            )
        )
        if a.group_id in judge.noinput:
            continue
        if a.is_skyline:
            for j, t in enumerate(a.arctaps):
                x, y = interpolate_arc(a, t)
                point = (t, round(x, 6), round(y, 6))
                if heads[point]:
                    heads[point] -= 1
                    shared.append((i, j))
                else:
                    singles[t] += 1
        elif a.start == a.end:
            snaps[a.color, a.start].append(i)
    knots = []
    for (color, t), ids in snaps.items():
        if len(ids) > 1:
            reasons.append((tick(t), tick(t), "same_tick_knot"))
            knots.append({"time": t, "color": color, "ids": ids})

    for ids in motion:
        first, last = chart.arcs[ids[0]], chart.arcs[ids[-1]]
        a, b = tick(first.start), tick(last.end)
        combo = sum(raw_arcs[i]["raw_combo"] for i in ids)
        beats = grid.ms_to_beat(last.end) - grid.ms_to_beat(first.start)
        row = {
            "id": f"a{ids[0]}",
            "ids": ids,
            "color": first.color,
            "start_tick": a,
            "end_tick": b,
            "raw_combo": combo,
            "cross_48": (beats >= 2) != (b - a >= 48),
            "centerline": None,
            "base_ids": ids,
            "eligible": combo >= 2 and b - a >= 48,
        }
        chains.append(row)
        if first.color not in (0, 1):
            reasons.append((a, b, "special_color"))
        if last.end <= first.start or a == b:
            reasons.append((a, b, "isolated_snap"))
        if last.end > first.start:
            spans.append((first.start, last.end))
            objects.append(("arc", row))
        if a < 0 or b >= n:
            reasons.append((a, b, "outside_grid"))

    for i, h in enumerate(chart.holds):
        pts = judge.hold(h)
        bpm, cross = judge.timing(h)
        a, b = tick(h.start), tick(h.end)
        s, e, out_bpm = export_hold(time(a), time(b), grid)
        noinput = h.group_id in judge.noinput
        row = dict(
            id=f"h{i}",
            **asdict(h),
            bpm=bpm,
            cross_timing=cross,
            noinput=noinput,
            points=pts,
            raw_combo=_combo(pts),
            start_tick=a,
            end_tick=b,
            export_start=s,
            export_end=e,
            out_bpm=out_bpm,
            delta_ms=e - max(0, time(b)),
            clamped=time(a) < 0,
            export_combo=len(hold_points(s, e, out_bpm)),
            eligible=b - a >= min_plan_hold_ticks(out_bpm),
            planned=False,
        )
        holds.append(row)
        if noinput or h.end <= h.start:
            continue
        if h.lane not in (1, 2, 3, 4):
            reasons.append((a, b, "outside_four_lanes"))
        if a < 0 or b >= n or b <= a or row["eligible"] != (row["export_combo"] >= 2):
            reasons.append((a, b, "output_boundary"))
        spans.append((h.start, h.end))
        objects.append(("hold", row))

    projected = [(tick(a), tick(b)) for a, b in spans]
    instants = Counter(tick(t) for t in singles.elements())
    reasons.extend((tick(t), tick(t), "multifinger") for t in _unsafe(spans, singles))
    reasons.extend((t, t, "multifinger_grid") for t in _unsafe(projected, instants))
    occupied = {}
    last_arc = {}
    for kind, obj in sorted(objects, key=lambda x: x[1]["start_tick"]):
        k = kind, obj["lane" if kind == "hold" else "color"]
        a, b = obj["start_tick"], obj["end_tick"]
        if occupied.get(k, -1) > a or (kind == "hold" and occupied.get(k) == a):
            reasons.append((a, b, "overlap"))
        if kind == "arc":
            # Once projected, separate chains can accidentally connect again.
            if k in last_arc:
                prev = last_arc[k]
                tail = chart.arcs[prev["ids"][-1]]
                head = chart.arcs[obj["ids"][0]]
                if (
                    abs(time(prev["end_tick"]) - time(a)) <= 9
                    and abs(round(tail.x2 * 24) - round(head.x1 * 24)) <= 2
                    and round(tail.y2 * 20) == round(head.y1 * 20)
                ):
                    reasons.append((prev["start_tick"], b, "quantized_chain_collision"))
            last_arc[k] = obj
        occupied[k] = max(b, occupied.get(k, -1))
    blocked = _expand(reasons, projected, n)
    invalid = tuple((a, b) for a, b, _ in blocked)
    intervals = []
    other = set(instants)
    for kind, obj in objects:
        a, b = obj["start_tick"], obj["end_tick"]
        obj["valid"] = 0 <= a <= b < n and not any(x <= b and y > a for x, y in invalid)
        obj["planned"] = obj["valid"] and obj["eligible"]
        if obj["planned"]:
            intervals.append((obj["id"], kind, a, b))
        elif obj["valid"]:
            other.add(a)
    plan = SongSustainPlan.build(
        intervals,
        song_id=key.rsplit("_", 1)[0],
        grid_sig=grid_sig,
        constant=constant,
        num_ticks=n,
        invalid=invalid,
        bpm_at=bpm_at,
        original_onsets=other,
        corrections=other,
        rhythm_ref=f"rhythm/{key}.npz",
    )
    return {
        "key": key,
        "density_factor": chart.timing_point_density_factor,
        "arcs": raw_arcs,
        "chains": chains,
        "shared_arctaps": shared,
        "knots": knots,
        "holds": holds,
        "blocked": blocked,
    }, plan
