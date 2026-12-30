"""Unit tests for strict .aff parsing, cleaning, beat grid, mirroring, and tokenization."""

from __future__ import annotations

import math
import pytest

from shirabe.aff_parser import AffParseError, interpolate_arc, parse_aff_text, serialize_aff
from shirabe.beat_grid import BeatGrid, BeatSegment, build_beat_grid
from shirabe.cleaner import (
    CleanArcSegment,
    CleanArcTap,
    CleanChart,
    CleanHold,
    CleanTap,
    clean_chart,
    mirror_clean_chart,
)
from shirabe.dataset import WindowVocab
from shirabe.eval_metrics import decode_tokens_with_diagnostics
from shirabe.tokenizer import (
    ArcaeaTokenizer,
    clean_chart_to_aff,
    clean_chart_to_aff_text,
    merge_stationary_arc_segments,
)
from shirabe.validator import lane_to_arc_x, validate_aff


SAMPLE_AFF = """\
AudioOffset:0
-
timing(0,120.00,4.00);
(0,1);
(500,4);
hold(1000,2000,2);
arc(1000,1500,0.00,0.50,si,1.00,1.00,0,none,false);
arc(1500,1500,0.50,1.00,s,1.00,0.00,0,none,false);
arc(1500,2000,1.00,0.75,b,0.00,1.00,0,none,false);
arc(2000,2500,0.00,1.00,s,1.00,1.00,0,none,true)[arctap(2000),arctap(2250),arctap(2500)];
timinggroup(noinput){
  timing(0,120.00,4.00);
  arc(0,500,-10.00,10.00,s,5.00,5.00,0,none,true);
};
scenecontrol(0,trackhide);
"""


def test_parse_strict_rejects_unknown_line() -> None:
    bad = "AudioOffset:0\n-\ntiming(0,120.00,4.00);\nbogus_event(1,2,3);\n"
    with pytest.raises(AffParseError):
        parse_aff_text(bad)


def test_easing_interpolation() -> None:
    chart = parse_aff_text(SAMPLE_AFF)
    si_arc = chart.arcs[0]
    x_mid, y_mid = interpolate_arc(si_arc, 1250.0)
    assert math.isclose(x_mid, 0.50 * math.sin(math.pi / 4), abs_tol=1e-6)
    assert math.isclose(y_mid, 1.00, abs_tol=1e-6)


def test_clean_tokenize_roundtrip_and_mirror() -> None:
    aff = parse_aff_text(SAMPLE_AFF)
    cleaned = clean_chart(aff)
    assert cleaned.stats.dropped_noinput_arcs == 1
    assert len(cleaned.taps) == 2
    assert len(cleaned.holds) == 1
    assert len(cleaned.arctaps) == 3
    assert len(cleaned.arc_segments) == 3

    grid, mode = build_beat_grid(
        [t for t in aff.timings if t.group_id == 0],
        cleaned.all_event_times(),
        bpm_base=120.0,
        bpm_str="120",
    )
    assert mode == "constant_exact"

    tok = ArcaeaTokenizer()
    ids, shift = tok.encode(cleaned, grid, chart_constant=9.5)
    decoded = tok.decode(ids, grid, shift, audio_offset=0)

    assert len(decoded.taps) == 2
    assert len(decoded.holds) == 1
    assert len(decoded.arctaps) == 3
    assert len(decoded.arc_segments) == 3
    # Verify middle arctap interpolated to (0.50, 1.00) at 2250ms
    mid_at = [a for a in decoded.arctaps if a.time == 2250][0]
    assert math.isclose(mid_at.x, 0.50, abs_tol=1e-4)
    assert math.isclose(mid_at.y, 1.00, abs_tol=1e-4)

    # Verify algebraic token-space mirroring matches chart-space mirroring
    mirrored_ids_tok = tok.mirror_token_ids(ids)
    mirrored_ids_chart, _ = tok.encode(mirror_clean_chart(cleaned), grid, chart_constant=9.5)
    assert mirrored_ids_tok == mirrored_ids_chart

    # Verify detokenized .aff re-parses and validates cleanly
    aff_out = clean_chart_to_aff_text(decoded, grid)
    reparsed = parse_aff_text(aff_out)
    assert len(reparsed.taps) == 2
    assert len(reparsed.holds) == 1
    assert sum(len(a.arctaps) for a in reparsed.arcs) == 3
    assert validate_aff(reparsed).error_count == 0


def test_mirror_canonical_order_with_simultaneous_notes() -> None:
    aff_text = """\
AudioOffset:0
-
timing(0,120.00,4.00);
(0,1);
(0,4);
hold(500,1000,1);
hold(500,1000,4);
arc(1000,1500,0.00,0.25,s,1.00,1.00,0,none,false);
arc(1000,1500,1.00,0.75,s,1.00,1.00,1,none,false);
arc(2000,2001,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(2000)];
arc(2000,2001,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(2000)];
"""
    aff = parse_aff_text(aff_text)
    cleaned = clean_chart(aff)
    grid, _ = build_beat_grid(aff.timings, cleaned.all_event_times(), bpm_base=120.0, bpm_str="120")
    tok = ArcaeaTokenizer()
    ids, _ = tok.encode(cleaned, grid, chart_constant=8.0)
    assert tok.mirror_token_ids(ids) == tok.encode(mirror_clean_chart(cleaned), grid, chart_constant=8.0)[0]


def test_validator_detects_arcade_alpha_faults() -> None:
    assert [lane_to_arc_x(i) for i in (1, 2, 3, 4)] == [-0.25, 0.25, 0.75, 1.25]

    faulty = """\
AudioOffset:0
-
timing(0,120.00,4.00);
(100,1);
(110,1);
hold(500,1000,2);
(750,2);
arc(1500,1500,0.50,0.50,s,1.00,1.00,0,none,false);
arc(2000,2000,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(2000)];
"""
    rep = validate_aff(parse_aff_text(faulty))
    assert rep.counts["TapTooNearFault"] == 1
    assert rep.counts["TileTapHoldFault"] == 1
    assert rep.counts["ShortArcFault"] == 1
    assert rep.counts["ZeroTimeArcTapFault"] == 1
    assert rep.error_count == 4


def test_detokenizer_merges_stationary_arcs_collinear_skylines_lead_in_and_cross_timing() -> None:
    """Verify detokenizer stationary-arc merge, collinear skyline merge, lead-in trace, and cross-timing split."""
    grid = BeatGrid(
        [
            BeatSegment(start_ms=0.0, bpm=150.0, start_beat=0.0, beats_per_bar=4.0),
            BeatSegment(start_ms=1600.0, bpm=200.0, start_beat=4.0, beats_per_bar=4.0),
        ]
    )
    chart = CleanChart(
        audio_offset=0,
        taps=[CleanTap(time=400, lane=1), CleanTap(time=800, lane=4)],
        holds=[CleanHold(start=2000, end=2600, lane=2)],
        arctaps=[
            CleanArcTap(time=400, x=0.00, y=1.00),
            CleanArcTap(time=600, x=0.25, y=1.00),
            CleanArcTap(time=800, x=0.50, y=1.00),
            CleanArcTap(time=1000, x=0.75, y=1.00),
        ],
        arc_segments=[
            CleanArcSegment(start=1000, end=1200, x1=0.50, y1=0.50, x2=0.50, y2=0.50, easing="b", color=0),
            CleanArcSegment(start=1200, end=1400, x1=0.50, y1=0.50, x2=0.50, y2=0.50, easing="b", color=0),
            CleanArcSegment(start=1400, end=1800, x1=0.50, y1=0.50, x2=0.50, y2=0.50, easing="b", color=0),
        ],
    )

    merged = merge_stationary_arc_segments(chart.arc_segments)
    assert len(merged) == 1
    assert merged[0].start == 1000 and merged[0].end == 1800

    aff = clean_chart_to_aff(
        chart,
        grid,
        merge_stationary_arcs=True,
        add_lead_in_traces=True,
        split_cross_timing=True,
    )
    reparsed = parse_aff_text(serialize_aff(aff))
    vrep = validate_aff(reparsed, check_cross_timing=True)
    assert vrep.error_count == 0
    assert vrep.warning_count == 0, f"Unexpected warnings: {vrep.faults}"

    playable = [a for a in reparsed.arcs if not a.is_skyline]
    assert len(playable) == 2
    assert playable[0].end == 1600 and playable[1].start == 1600

    at_skylines = [a for a in reparsed.arcs if a.is_skyline and a.arctaps]
    assert len(at_skylines) == 1
    assert len(at_skylines[0].arctaps) == 4

    lead_traces = [a for a in reparsed.arcs if a.is_skyline and not a.arctaps]
    assert len(lead_traces) == 1
    assert lead_traces[0].end == 1000
    assert math.isclose(lead_traces[0].x2, 0.50, abs_tol=1e-3)
    assert math.isclose(lead_traces[0].y2, 0.50, abs_tol=1e-3)


def test_token_tick_to_aff_timing_roundtrip_submillisecond() -> None:
    """Verify token tick -> CleanChart -> AffChart conversion agrees within <0.6ms at non-integer beat ms."""
    grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=172.0, start_beat=0.0, beats_per_bar=4.0)])
    vocab = WindowVocab(ArcaeaTokenizer())
    test_ticks = [60 * 96 + p for p in (0, 6, 12, 24, 42, 54, 72, 84, 90)]
    toks = [vocab.bos_id, vocab.constant_to_token_id(10.0), vocab.bar_id]
    for idx, tk in enumerate(test_ticks):
        toks.extend([vocab.token_to_id[f"POS_{tk % 96}"], vocab.token_to_id[f"TAP_{(idx % 4) + 1}"]])
    toks.append(vocab.eos_id)
    diag = decode_tokens_with_diagnostics(toks, vocab, grid, tick_shift=0, audio_offset=1022, bar_offset=60)
    assert not diag.has_integrity_failure
    reparsed = parse_aff_text(serialize_aff(clean_chart_to_aff(diag.chart, grid)))
    aff_times = sorted(t.time for t in reparsed.taps)
    expected_ms = [grid.beat_to_ms(tk / 24.0) for tk in test_ticks]
    assert len(aff_times) == len(expected_ms)
    max_err_ms = max(abs(a - e) for a, e in zip(aff_times, expected_ms))
    assert max_err_ms < 0.6, f"Timing roundtrip error exceeded 0.6ms: {max_err_ms}"
