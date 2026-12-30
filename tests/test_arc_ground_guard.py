"""Bidirectional tests for low-altitude Arc vs ground Tap/Hold exclusion (GroundOnArcFault)
and enlarged ARCTAP_ON_ARC_RADIUS (0.35).
"""

import pytest

from shirabe.aff_parser import AffChart, ArcEvent, HoldEvent, TapEvent, TimingEvent
from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.cleaner import CleanArcSegment, CleanChart, CleanTap, mirror_clean_chart
from shirabe.constrained_decoding import (
    ConstraintVocabTables,
    WindowConstraintState,
)
from shirabe.dataset import WindowVocab
from shirabe.tokenizer import clean_chart_to_aff
from shirabe.validator import (
    ARC_GROUND_HALF_WIDTH,
    ARC_GROUND_MAX_Y,
    ARCTAP_ON_ARC_RADIUS,
    validate_aff,
)

V = WindowVocab()
TB = ConstraintVocabTables(V)
GRID = BeatGrid([BeatSegment(0.0, 120.0, 0.0)])  # 500 ms/beat, 2000 ms/bar


def _chart(*, taps=(), holds=(), arcs=()) -> AffChart:
    return AffChart(
        audio_offset=0,
        timings=[TimingEvent(0, 120.0, 4.0)],
        taps=list(taps),
        holds=list(holds),
        arcs=list(arcs),
    )


def _arc(start, end, x1, y1, x2, y2, color=0, easing="s") -> ArcEvent:
    return ArcEvent(start, end, x1, x2, easing, y1, y2, color, "none", False, "false", ())


def _sky(t, x, y) -> ArcEvent:
    return ArcEvent(t, t + 1, x, x, "s", y, y, 0, "none", True, "true", (t,))


def test_validator_low_arc_vs_tap_boundaries_and_box():
    # Low Arc sliding along y=0.00 across lane 2 (center 0.25, [0.00, 0.50]) from 0..1000ms
    low_arc = _arc(0, 1000, 0.25, 0.00, 0.75, 0.00, color=1)

    # 1. Tap strictly inside (t=500, arc at x=0.50, y=0.00 -> |0.50-0.25|=0.25 <= 0.25) -> FAULT
    rep_mid = validate_aff(_chart(taps=[TapEvent(500, 2)], arcs=[low_arc]))
    assert rep_mid.counts.get("GroundOnArcFault") == 1

    # 2. Tap at t == start (t=0, lane 2) -> ALLOWED per spec ("t == start 只拦截 Hold 不拦截 Tap")
    rep_start = validate_aff(_chart(taps=[TapEvent(0, 2)], arcs=[low_arc]))
    assert rep_start.counts.get("GroundOnArcFault", 0) == 0

    # 3. Tap at t == end (t=1000, lane 3 at x=0.75) -> ALLOWED per spec ("t == end 放行")
    rep_end = validate_aff(_chart(taps=[TapEvent(1000, 3)], arcs=[low_arc]))
    assert rep_end.counts.get("GroundOnArcFault", 0) == 0

    # 4. High Arc (y=0.50 > 0.45) over lane 2 -> ALLOWED
    high_arc = _arc(0, 1000, 0.25, 0.50, 0.25, 0.50, color=1)
    assert validate_aff(_chart(taps=[TapEvent(500, 2)], arcs=[high_arc])).counts.get("GroundOnArcFault", 0) == 0

    # 5. Low Arc in non-overlapping lane (lane 4 at x=1.25 while arc at x=0.25) -> ALLOWED
    assert validate_aff(_chart(taps=[TapEvent(500, 4)], arcs=[_arc(0, 1000, 0.25, 0.00, 0.25, 0.00)])).counts.get("GroundOnArcFault", 0) == 0


def test_validator_low_arc_vs_hold_start_body_and_end():
    low_arc = _arc(500, 1500, 0.25, 0.00, 0.25, 0.00, color=0)

    # 1. Hold starting at t == arc.start (500ms) on lane 2 -> FAULT
    rep_start = validate_aff(_chart(holds=[HoldEvent(500, 1000, 2)], arcs=[low_arc]))
    assert rep_start.counts.get("GroundOnArcFault") == 1

    # 2. Hold starting at t == arc.end (1500ms) on lane 2 -> ALLOWED
    rep_end = validate_aff(_chart(holds=[HoldEvent(1500, 2000, 2)], arcs=[low_arc]))
    assert rep_end.counts.get("GroundOnArcFault", 0) == 0

    # 3. Hold ending at t == arc.start (500ms) on lane 2 -> ALLOWED
    rep_before = validate_aff(_chart(holds=[HoldEvent(0, 500, 2)], arcs=[low_arc]))
    assert rep_before.counts.get("GroundOnArcFault", 0) == 0

    # 4. Low Arc sweeping horizontally across an active Hold body on lane 2 -> FAULT
    sweep_arc = _arc(0, 1000, 1.25, 0.00, -0.25, 0.00, color=1)
    rep_sweep = validate_aff(_chart(holds=[HoldEvent(200, 800, 2)], arcs=[sweep_arc]))
    assert rep_sweep.counts.get("GroundOnArcFault") == 1

    # 5. High Arc sweeping horizontally across active Hold body on lane 2 (y=0.50) -> ALLOWED
    high_sweep = _arc(0, 1000, 1.25, 0.50, -0.25, 0.50, color=1)
    rep_high = validate_aff(_chart(holds=[HoldEvent(200, 800, 2)], arcs=[high_sweep]))
    assert rep_high.counts.get("GroundOnArcFault", 0) == 0


def test_validator_mirror_symmetry_and_enlarged_arctap_radius():
    assert ARCTAP_ON_ARC_RADIUS == pytest.approx(0.35)
    assert ARC_GROUND_HALF_WIDTH == pytest.approx(0.25)
    assert ARC_GROUND_MAX_Y == pytest.approx(0.45)

    # Mirror symmetry for GroundOnArcFault
    c = CleanChart(
        0,
        taps=[CleanTap(500, 2)],
        arc_segments=[CleanArcSegment(0, 1000, 0.42, 0.00, 0.42, 0.00, "s", 1)],
    )
    assert validate_aff(clean_chart_to_aff(c, GRID)).counts.get("GroundOnArcFault") == 1
    assert validate_aff(clean_chart_to_aff(mirror_clean_chart(c), GRID)).counts.get("GroundOnArcFault") == 1

    # Enlarged ARCTAP_ON_ARC_RADIUS=0.35: dist=0.30 blocked, dist=0.40 allowed
    arc = _arc(0, 1000, 0.50, 0.50, 0.50, 0.50, color=0)
    assert validate_aff(_chart(arcs=[arc, _sky(500, 0.50, 0.80)])).counts.get("ArcTapOnArcFault") == 1
    assert validate_aff(_chart(arcs=[arc, _sky(500, 0.50, 0.90)])).counts.get("ArcTapOnArcFault", 0) == 0


def test_fsm_blocks_low_arc_start_hold_and_allows_tap_at_start():
    # Canonical order: ARC_START_0 at (0.25, 0.00) -> HOLD_START_2 blocked, TAP_2 allowed!
    st = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    x_l2 = V.token_to_id[f"X_{V.tokenizer.quantize_x(0.25)}"]
    y_0 = V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.00)}"]
    for tid in (V.bar_id, V.token_to_id["POS_0"], TB.arc_start_color_to_tid[0], x_l2, y_0):
        st.step(tid)
    m = st.get_allowed_mask(100)
    assert not m[TB.hold_start_lane_to_tid[2]], "t == arc.start must block Hold on same low lane"
    assert m[TB.hold_start_lane_to_tid[3]], "Hold on clear lane 3 must remain allowed"
    assert m[TB.tap_lane_to_tid[2]], "t == arc.start must allow Tap on same lane"

    # Reverse order: active Hold on lane 2 -> ARC_START at x=0.25 must mask out y <= 0.45
    st2 = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    for tid in (V.bar_id, V.token_to_id["POS_0"], TB.hold_start_lane_to_tid[2], TB.arc_start_color_to_tid[0], x_l2):
        st2.step(tid)
    m_y = st2.get_allowed_mask(100)
    assert not m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.00)}"]]
    assert not m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.45)}"]]
    assert m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.50)}"]]


def test_fsm_blocks_arc_move_sweeping_low_over_mid_tap_and_hold_body():
    x_l2 = V.token_to_id[f"X_{V.tokenizer.quantize_x(0.25)}"]
    y_0 = V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.00)}"]
    y_50 = V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.50)}"]

    # 1a. Active Arc anchored low at (0.25, 0.00) must directly block interior TAP_2 at POS_24
    st_low = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    for tid in (V.bar_id, V.token_to_id["POS_0"], TB.arc_start_color_to_tid[0], x_l2, y_0, V.token_to_id["POS_24"]):
        st_low.step(tid)
    m_low = st_low.get_allowed_mask(100)
    assert not m_low[TB.tap_lane_to_tid[2]], "Interior Tap under unmoved low Arc anchor must be blocked"
    assert m_low[TB.tap_lane_to_tid[4]], "Tap on clear lane 4 must remain allowed"

    # 1b. Arc starts high at (0.25, 0.50) -> TAP_2 allowed at POS_24 -> ARC_MOVE at POS_48 must not dive low over TAP_2
    st = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    for tid in (
        V.bar_id,
        V.token_to_id["POS_0"],
        TB.arc_start_color_to_tid[0],
        x_l2,
        y_50,
        V.token_to_id["POS_24"],
        TB.tap_lane_to_tid[2],
        V.token_to_id["POS_48"],
        TB.arc_move_color_to_tid[0],
        V.token_to_id["EASE_s"],
        x_l2,
    ):
        st.step(tid)
    m_y = st.get_allowed_mask(100)
    # At midpoint p=0.5, iy = 0.5 * (0.50 + y2); needs iy > 0.45 => y2 > 0.40 (so y2=0.40 blocked, y2=0.45 allowed)
    assert not m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.00)}"]]
    assert not m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.40)}"]]
    assert m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.45)}"]]
    assert m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(1.00)}"]]

    # 2. Hold on lane 2 [POS_12, POS_36] (closed before ARC_MOVE at POS_48) + horizontal sweep L4 -> L1
    st_h = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    x_l4 = V.token_to_id[f"X_{V.tokenizer.quantize_x(1.25)}"]
    x_l1 = V.token_to_id[f"X_{V.tokenizer.quantize_x(-0.25)}"]
    for tid in (
        V.bar_id,
        V.token_to_id["POS_0"],
        TB.arc_start_color_to_tid[1],
        x_l4,
        y_0,
        V.token_to_id["POS_12"],
        TB.hold_start_lane_to_tid[2],
        V.token_to_id["POS_36"],
        TB.hold_end_lane_to_tid[2],
        V.token_to_id["POS_48"],
        TB.arc_move_color_to_tid[1],
        V.token_to_id["EASE_s"],
        x_l1,
    ):
        st_h.step(tid)
    m_yh = st_h.get_allowed_mask(100)
    assert not m_yh[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.00)}"]]
    assert not m_yh[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.50)}"]]
    assert m_yh[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.95)}"]]


def test_fsm_arctap_on_arc_radius_035():
    st = WindowConstraintState(TB, GRID, 0, 1, is_last_window=True)
    x_mid = V.token_to_id[f"X_{V.tokenizer.quantize_x(0.50)}"]
    y_mid = V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.50)}"]
    for tid in (
        V.bar_id,
        V.token_to_id["POS_0"],
        TB.arc_start_color_to_tid[0],
        x_mid,
        y_mid,
        V.token_to_id["POS_24"],
        TB.arc_move_color_to_tid[0],
        V.token_to_id["EASE_s"],
        x_mid,
        y_mid,
        TB.arctap_id,
        x_mid,
    ):
        st.step(tid)
    m_y = st.get_allowed_mask(100)
    assert not m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.80)}"]], "dist=0.30 < 0.35 must be blocked"
    assert m_y[V.token_to_id[f"Y_{V.tokenizer.quantize_y(0.90)}"]], "dist=0.40 >= 0.35 must be allowed"
