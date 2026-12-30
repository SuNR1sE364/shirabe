"""Check bindings twice, on basic actions and independently reparsed AFF."""

from collections import Counter

from .aff_parser import parse_aff_text
from .arc_combo import JudgeChart, export_hold
from .postprocess import arc_chains
from .tokenizer import clean_chart_to_aff_text


def check_sustains(chart, grid, plan, bindings, tick_shift=0):
    if bindings is None or set(bindings) != {e.id for e in plan.events}:
        raise ValueError("Missing or unexpected sustain ID bindings")
    ms = lambda t: round(grid.beat_to_ms((t - tick_shift) / 24))

    # Compare other_onsets in millisecond space so ultra-high-BPM SV segments (< 1 ms/tick,
    # where ms -> tick is non-injective) do not spuriously fail roundtrip tick checks.
    expected_other_ms = {ms(t) for t in plan.other_onsets}
    protected = set()
    other_ms = {t.time for t in chart.taps + chart.arctaps}
    items = [("arc", i, c[0].start, c[-1].end, c[0].color) for i, c in enumerate(arc_chains(chart))]
    items.extend(("hold", i, h.start, h.end, h.lane) for i, h in enumerate(chart.holds))

    matched_spans: dict[tuple[str, int, int, int], str] = {}
    expected = {}
    for e in plan.events:
        k = e.kind, ms(e.start_tick), ms(e.end_tick), bindings[e.id]
        if k in expected:
            raise ValueError(f"Duplicate binding {k}")
        expected[k] = e.id
    remaining = expected.copy()
    for kind, i, a, b, track in items:
        if remaining.pop((kind, a, b, track), None) is not None:
            protected.add((kind, i))
            matched_spans[(kind, a, b, track)] = expected[(kind, a, b, track)]
        else:
            other_ms.add(a)
    if remaining or other_ms != expected_other_ms:
        raise ValueError(
            f"Plan mismatch: missing={remaining}, other_ms={other_ms ^ expected_other_ms}"
        )

    aff = parse_aff_text(clean_chart_to_aff_text(chart, grid), source="sustain roundtrip")
    judge = JudgeChart(aff)
    exported = Counter()
    onset_ms = {x.time for x in aff.taps}
    onset_ms.update(t for a in aff.arcs for t in a.arctaps)
    for ids in judge.chains():
        head, tail = aff.arcs[ids[0]], aff.arcs[ids[-1]]
        onset_ms.add(head.start)
        if sum(k for i in ids for _, k in judge.arc(i)) >= 2:
            exported["arc", head.start, tail.end, head.color] += 1
    for h in aff.holds:
        onset_ms.add(h.start)
        if len(judge.hold(h)) >= 2:
            exported["hold", h.start, h.end, h.lane] += 1
    for (kind, a, b, track), uid in matched_spans.items():
        if kind == "hold":
            a, b, _ = export_hold(a, b, grid)
        if exported[kind, max(0, a), max(0, b), track] != 1:
            raise ValueError(f"AFF lost, merged or downgraded {uid} ({kind}, {a}, {b}, {track})")
    expected_onset_ms = {max(0, t) for t in other_ms}.union(max(0, ms(e.start_tick)) for e in plan.events)
    if onset_ms != expected_onset_ms:
        raise ValueError(f"AFF onset mismatch after sustain export: diff={onset_ms ^ expected_onset_ms}")
    return protected
