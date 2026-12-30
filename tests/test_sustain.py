"""V4 Phase 0 regression tests. Synthetic AFFs do not require a local corpus."""

import math
from dataclasses import replace

import numpy as np
import pytest

from shirabe.aff_parser import (
    AffChart,
    ArcEvent,
    HoldEvent,
    TapEvent,
    TimingEvent,
    TimingGroupMeta,
)
from shirabe.arc_combo import (
    JudgeChart,
    calc_arc_interval,
    connects,
    generate_arc_judge_points,
    hold_points,
    min_plan_hold_ticks,
)
from shirabe.arc_labels import extract_labels
from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.cleaner import (
    CleanArcSegment,
    CleanChart,
    CleanHold,
    CleanTap,
    clean_basic_actions,
)
from shirabe.constrained_decoding import (
    ConstraintVocabTables,
    WindowConstraintState,
)
from shirabe.dataset import WindowVocab
from shirabe.pattern_metrics import analyze_sustains
from shirabe.postprocess import postprocess_pseudo_three_hands
from shirabe.sustain_check import check_sustains
from shirabe.sustain_plan import SongSustainPlan
from shirabe.tokenizer import clean_chart_to_aff
from shirabe.validator import arc_density_fault, validate_aff

GRID = BeatGrid([BeatSegment(0, 120, 0)])
TIMING = TimingEvent(0, 120, 4)
ARC = ArcEvent(0, 750, 0.0, 0.0, "s", 1.0, 1.0, 0, "none", False, "false")
TABLES = ConstraintVocabTables(WindowVocab())


def test_arc_density_beat_and_time_windows_are_independent():
    # Both lower boundaries are exclusive. The oldest move can be outside
    # the beat but still count in the 500ms window.
    moves = [(20, 650, False), (30, 750, False), (40, 900, False)]
    assert not arc_density_fault([(10, 500, False), *moves], 48, False, time_ms=1000)
    assert arc_density_fault([(10, 501, False), *moves], 48, False, time_ms=1000)
    assert not arc_density_fault([(10, 501, False), *moves], 48, True, time_ms=1000)
    tail = [(32, False), (36, True), (40, False)]
    assert not arc_density_fault([(24, True), *tail], 48, True)
    assert arc_density_fault([(25, True), *tail], 48, True)
    assert not arc_density_fault([(25, True), *tail], 48, False)


def plan(intervals=(), other=(), bpm=120, n=96):
    return SongSustainPlan.build(
        intervals,
        song_id="test",
        grid_sig="test",
        num_ticks=n,
        constant=10,
        original_onsets=other,
        corrections=other,
        bpm_at=lambda t: bpm,
    )


@pytest.mark.parametrize("bpm,ticks", [(0, 36), (-120, 36), (254.999, 36), (255, 72), (-256, 72)])
def test_interval(bpm, ticks):
    assert min_plan_hold_ticks(bpm) == ticks
    assert calc_arc_interval(bpm, 0.25) == calc_arc_interval(bpm)
    if bpm:
        assert calc_arc_interval(bpm, 2) == pytest.approx(60000 / abs(bpm) / (4 if ticks == 36 else 2))
    else:
        assert math.isinf(calc_arc_interval(bpm))
        assert hold_points(10, 2010, bpm) == [(1010, 1)]


def test_judge_points_and_connections():
    def pts(end, connected=False, solid=False):
        return generate_arc_judge_points(
            0, end, bpm=120, is_void=False, no_input=False, is_connected=connected, has_solid_next=solid
        )

    assert pts(0, True) == []
    assert pts(249) == [(124, 1)]
    assert pts(680) == [(250, 1)]
    assert pts(750, solid=True) == pts(751, solid=True) == [(250, 2)]
    assert pts(752, solid=True) == [(250, 1), (500, 1)]
    assert pts(500, True) == [(0, 1), (250, 1)]
    assert hold_points(0, 750, 120) == [(250, 1), (500, 1)]
    b = replace(ARC, start=759, end=759, x1=0.099, color=1)
    assert connects(ARC, b)
    assert not connects(ARC, replace(b, start=760))
    assert not connects(ARC, replace(b, x1=0.1))
    assert not connects(ARC, replace(b, y1=0.99))
    assert not connects(ARC, replace(b, is_skyline=True))
    j = JudgeChart(AffChart(timings=[TIMING], arcs=[ARC, b, replace(b, end=1259)]))
    assert j.prev[1] == [0] and j.chains() == [[0], [1, 2]]
    assert j.arc(0) == [(250, 2)] and j.arc(1) == []


def test_hold_timing_change_and_noinput():
    h = HoldEvent(1000, 1750, 2, 1)
    aff = AffChart(
        timings=[TIMING, TimingEvent(1000, -120, 4, 1), TimingEvent(1250, 240, 4, 1)],
        timing_groups=[TimingGroupMeta(0, ()), TimingGroupMeta(1, ())],
    )
    j = JudgeChart(aff)
    assert j.timing(h) == (-120, True)
    assert j.hold(h) == [(1250, 1), (1500, 1)]
    assert j.timing(replace(h, start=1250)) == (240, False)
    aff.timing_groups[1] = TimingGroupMeta(1, ("noinput",))
    assert JudgeChart(aff).hold(h) == []


@pytest.mark.parametrize("bpm,duration", [(172, 523), (256, 703)])
def test_export_cliff_and_collision(bpm, duration):
    grid = BeatGrid([BeatSegment(0, bpm, 0)])
    c = CleanChart(0, holds=[CleanHold(0, duration, 1)], taps=[CleanTap(-1, 2)])
    a = clean_chart_to_aff(c, grid)
    assert a.holds[0].end == duration + 1 and a.taps[0].time == 0
    assert len(JudgeChart(a).hold(a.holds[0])) == 2
    c.taps.append(CleanTap(duration + 1, 1))
    with pytest.raises(ValueError, match="TileTapHoldFault"):
        clean_chart_to_aff(c, grid)


def test_raw_multifinger_mask_and_shared_head():
    c = AffChart(
        timings=[TIMING], holds=[HoldEvent(0, 1000, 1), HoldEvent(500, 1500, 2)], taps=[TapEvent(700, 4)]
    )
    labels, p = extract_labels(c, GRID, 0, 96, "toy_2", "grid", 10.0)
    assert p.invalid == ((0, 73),) and not p.events
    assert not p.window(0, 96).valid[0:73].any() and not p.other_onsets
    assert all(h["raw_combo"] == 3 for h in labels["holds"])
    c = AffChart(
        timings=[TIMING],
        arcs=[
            replace(ARC, end=1000),
            replace(ARC, end=1000, color=1, x1=1.0, x2=1.0),
            replace(ARC, is_skyline=True, arctaps=(0,)),
        ],
    )
    labels, p = extract_labels(c, GRID, 0, 96, "toy_2", "grid", 10.0)
    assert not p.invalid and len(p.events) == 2
    assert len(c.arcs[2].arctaps) == 1 and not clean_basic_actions(c, labels).arctaps


def test_plan_contract_and_carry(tmp_path):
    p = plan(
        [("b", "hold", 0, 48), ("a", "arc", 0, 96), ("c", "hold", 48, 100)], other=(1, 48, 99, 125), n=192
    )
    assert [e.id for e in p.events] == ["a", "b", "c"]
    assert p.other_onsets == (99, 125)
    assert p.arc_only().other_onsets == (0, 48, 99, 125)
    v = p.window(48, 120, {"a": {"color": 0, "xy": (0.25, 0.5), "last_move_tick": 24}, "b": {"lane": 1}})
    assert (v.E_hold[0], v.S_hold[0], v.A_hold[0], v.A_arc[0]) == (1, 1, 1, 1)
    assert v.carry[0].remaining_beats == v.carry[0].elapsed_beats == 2
    assert v.carry[1].remaining_beats == 0
    assert v.mirror().carry[1].lane == 4 and v.mirror().carry[0].xy == (0.75, 0.5)
    assert v.mirror().mirror().carry == v.carry
    assert not v.S_arc.flags.writeable
    p.save(tmp_path / "x.json")
    assert SongSustainPlan.load(tmp_path / "x.json") == p.mirror()
    assert not plan().events
    masked = replace(plan(), invalid=((12, 24),))
    assert masked.valid_end_mask(10).sum() == 1
    assert not masked.valid_end_mask(12).any()
    assert masked.valid_end_mask(24)[25]
    with pytest.raises(ValueError):
        replace(p, events=p.events[::-1])
    with pytest.raises(ValueError):
        plan([("a", "hold", 0, 36)], bpm=255)
    with pytest.raises(ValueError):
        plan([("a", "arc", 0, 47)])
    with pytest.raises(ValueError):
        plan([("a", "hold", 0, 48), ("b", "hold", 0, 48), ("c", "hold", 1, 50)])


def state(p=None, grid=GRID, bar=0, physics=None):
    tb = ConstraintVocabTables(WindowVocab())
    return WindowConstraintState(tb, grid, bar, 1, sustain_plan=p, initial_physics=physics)


def emit(st, *names):
    for name in names:
        tid = st.tables.vocab.token_to_id[name]
        assert st.get_allowed_mask(1000)[tid], name
        st.step(tid)


def test_hold_reservation_tail_lock_and_independent_onset():
    st = state(plan([("a", "hold", 0, 36), ("b", "hold", 36, 72)], (0,)))
    tb = st.tables
    emit(st, "BAR", "POS_0", "HOLD_START_1")
    assert not st.get_allowed_mask(1000)[tb.pos_to_tid[36]]
    emit(st, "TAP_2", "POS_36")
    assert np.flatnonzero(st.get_allowed_mask(1000)).tolist() == [tb.hold_end_lane_to_tid[1]]
    emit(st, "HOLD_END_1")
    assert not st.get_allowed_mask(1000)[tb.hold_start_lane_to_tid[1]]
    emit(st, "HOLD_START_2", "POS_72", "HOLD_END_2", "EOS")
    assert st.sustain.bindings == {"a": 1, "b": 2}


def test_carry_and_local_deadlines():
    p = plan([("a", "hold", 0, 96)], n=192)
    st = state(p)
    emit(st, "BAR", "POS_0", "HOLD_START_4", "EOS")
    nxt = state(p, bar=1, physics=st.physics)
    emit(nxt, "BAR", "POS_0", "HOLD_END_4", "EOS")
    for bpm, limit in ((120, 35), (255, 71)):
        st = state(plan(other=(0,)), BeatGrid([BeatSegment(0, bpm, 0)]))
        emit(st, "BAR", "POS_0", "HOLD_START_2")
        mask = st.get_allowed_mask(1000)
        assert mask[st.tables.pos_to_tid[limit]] and not mask[st.tables.pos_to_tid[limit + 1]]
        emit(st, f"POS_{limit}", "HOLD_END_2", "EOS")


def test_density_guard_both_directions():
    a = AffChart(
        timings=[TIMING],
        arcs=[replace(ARC, start=t, end=t + d, x2=0.5) for t in (0, 125, 250) for d in (0, 125)],
    )
    assert validate_aff(a).counts["ArcDensityFault"] == 1
    assert not validate_aff(replace(a, arcs=a.arcs[:4])).counts.get("ArcDensityFault")
    st = state()
    emit(st, "BAR", "POS_0")
    tb = st.tables
    x, y = [next(iter(t)) for t in (tb.tid_to_x_bin, tb.tid_to_y_bin)]
    for tok in (tb.arc_start_color_to_tid[0], x, y):
        st.step(tok)
    st.physics.arc_history[0] = [(-12, True), (-6, False), (-6, True), (0, False)]
    assert not st.get_allowed_mask(1000)[tb.arc_move_color_to_tid[0]]


def test_postprocess_protect_and_verify():
    c = CleanChart(0, holds=[CleanHold(0, 750, 1)], taps=[CleanTap(750, 2), CleanTap(750, 3)])
    p = plan([("h", "hold", 0, 36)], (36,))
    final, stats = postprocess_pseudo_three_hands(c, GRID, sustain_plan=p, bindings={"h": 1})
    assert final.holds == c.holds and stats.protected_conflicts == 1
    with pytest.raises(ValueError, match="Plan mismatch"):
        postprocess_pseudo_three_hands(c, GRID, sustain_plan=p, bindings={"h": 2})
    metrics = analyze_sustains(clean_chart_to_aff(c, GRID), GRID, plan=p, bindings={"h": 1})
    assert metrics["hold_binding"] == 1 and metrics["hold_downgrade"] == 0
    assert metrics["holds"]["multi_1.5"]["count"] == 1
    c = replace(
        c,
        holds=[],
        arc_segments=[CleanArcSegment(0, 1000, 0, 1, 0.5, 1, "s", 0)],
        taps=[CleanTap(1000, 2), CleanTap(1000, 3)],
    )
    p = plan([("a", "arc", 0, 48)], (48,))
    final, stats = postprocess_pseudo_three_hands(c, GRID, sustain_plan=p, bindings={"a": 0})
    assert stats.protected_conflicts == 1 and final.arc_segments == c.arc_segments


def test_slot_demand_and_future_reservation():
    p = plan([("a", "hold", 12, 48), ("b", "hold", 12, 60)], other=(0,))
    st = state(p)
    tb = st.tables
    emit(st, "BAR", "POS_0", "HOLD_START_1")
    assert not st.get_allowed_mask(1000)[tb.pos_to_tid[12]]
    emit(st, "POS_11", "HOLD_END_1", "POS_12")
    st.physics.last_hold_end_ms.update({1: 250, 2: 250, 3: 250})
    with pytest.raises(ValueError, match="TileHoldFault"):
        st.get_allowed_mask(1000)
    st.physics.last_hold_end_ms[3] = 0
    emit(st, "HOLD_START_3", "HOLD_START_4", "POS_48", "HOLD_END_3", "POS_60", "HOLD_END_4", "EOS")


def test_planned_arc_motion_and_local_arc_wall():
    st = state(plan([("blue", "arc", 0, 48)]))
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "POS_48")
    assert list(np.flatnonzero(st.get_allowed_mask(1000))) == [st.tables.arc_move_color_to_tid[0]]
    emit(st, "ARC_MOVE_0", "EASE_s", "X_24", "Y_24", "ARC_END_0", "EOS")
    assert st.sustain.bindings == {"blue": 0}
    st = state(plan(other=(0,)))
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24")
    assert not st.get_allowed_mask(1000)[st.tables.pos_to_tid[48]]


def test_non_planned_modification_keeps_onsets():
    c = CleanChart(0, holds=[CleanHold(0, 500, 1)], taps=[CleanTap(500, 2), CleanTap(500, 3)])
    final, stats = postprocess_pseudo_three_hands(c, GRID, sustain_plan=plan(other=(0, 24)), bindings={})
    assert stats.holds_trimmed == 1 and final.holds[0].end < 500


def test_explicit_source_chain_survives_legacy_distance():
    chart = AffChart(
        timings=[TIMING], arcs=[replace(ARC, end=500), replace(ARC, start=500, end=1000, x1=0.08)]
    )
    evidence, p = extract_labels(chart, GRID, 0, 96, "toy_2", "grid", 10.0)
    assert len(p.events) == 1
    from shirabe.postprocess import arc_chains

    assert len(arc_chains(clean_basic_actions(chart, evidence))) == 1


def test_cache_replay_and_soft_scores(tmp_path):
    from shirabe.rhythm_plan import SongRhythmPlan

    raw = np.full((200, 8), 0.2, np.float32)
    aligned = raw[:96]
    path = tmp_path / "cache.npz"
    np.savez(
        path,
        grid_sig="grid",
        audio_offset=0,
        tick_shift=0,
        phase=0.0,
        aligned=aligned,
        scores=raw,
        peak_indices=np.array([0]),
        constant=10.0,
        threshold=0.5,
        density_scale=1.0,
        hard=np.arange(96) == 0,
        heads=("onset", "tap", "arctap", "hold", "arc", "chord", "hold_end", "arc_end"),
    )
    song = SongRhythmPlan.from_cache(path, GRID, "grid", 1, 2000)
    p = plan([("a", "arc", 0, 48), ("b", "hold", 0, 36)], other=(1, 45))
    corrected = song.with_sustains(p)
    assert np.flatnonzero(corrected.hard).tolist() == [0, 45]
    assert np.array_equal(corrected.probabilities, aligned)
    with pytest.raises(ValueError, match="grid mismatch"):
        SongRhythmPlan.from_cache(path, GRID, "different", 1, 2000)


def test_rhythm_guided_sustain_integration():
    from shirabe.rhythm_guided_decoding import RhythmGuidedWindowState
    from shirabe.rhythm_plan import SongRhythmPlan

    p = plan([("h", "hold", 0, 36)], (0, 48))
    base = state(p)
    song = SongRhythmPlan(GRID, 0, 0, 2000, np.zeros(96, bool), np.ones(96, bool), 10.0)
    with pytest.raises(ValueError, match="Strict onsets"):
        RhythmGuidedWindowState(base, song.window(0, 1).plan)
    st = RhythmGuidedWindowState(base, song.with_sustains(p).window(0, 1).plan)
    emit(st, "BAR", "POS_0", "HOLD_START_1", "TAP_2", "POS_36", "HOLD_END_1", "POS_48", "TAP_3", "EOS")
    assert st.finished


def test_negative_start_ms_local_hold_no_stop_iteration():
    from shirabe.constrained_decoding import DecodingConstraintsConfig

    neg_grid = BeatGrid([BeatSegment(0, 155, 0)])
    p = SongSustainPlan.build(
        (),
        song_id="neg",
        grid_sig="sig",
        num_ticks=96,
        constant=10.0,
        original_onsets=(0,),
        corrections=(0,),
        bpm_at=lambda t: 155.0,
    )
    st = WindowConstraintState(
        TABLES,
        neg_grid,
        0,
        1,
        tick_shift=1,
        is_last_window=True,
        cfg=DecodingConstraintsConfig(min_chart_ms=-100),
        sustain_plan=p,
    )
    emit(st, "BAR", "POS_0", "HOLD_START_1")
    # Next mask query evaluates local hold BPM with start_ms < 0; must not raise StopIteration.
    mask = st.get_allowed_mask(1000)
    assert mask[st.tables.pos_to_tid[12]]


def test_high_bpm_48t_planned_arc_forces_interior_move_and_preserves_combo():
    fast_grid = BeatGrid([BeatSegment(0, 280, 0)])
    p = SongSustainPlan.build(
        [("a_fast", "arc", 0, 48)],
        song_id="fast",
        grid_sig="sig",
        num_ticks=96,
        constant=11.0,
        original_onsets=(),
        corrections=(),
        bpm_at=lambda t: 280.0,
    )
    st = WindowConstraintState(TABLES, fast_grid, 0, 1, is_last_window=True, sustain_plan=p)
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24")
    # Must NOT allow jumping directly to POS_48 before emitting an interior positive-duration move.
    mask = st.get_allowed_mask(1000)
    assert not mask[st.tables.pos_to_tid[48]]
    assert mask[st.tables.pos_to_tid[24]]
    assert mask[st.tables.pos_to_tid[47]]
    # Even if stationary across POS_24 -> POS_48, clean_chart_to_aff must NOT merge into a 1-Combo segment.
    emit(st, "POS_24", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24", "POS_48", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24", "ARC_END_0", "EOS")
    chart = CleanChart(
        0,
        arc_segments=[
            CleanArcSegment(0, 214, 0.0, 1.0, 0.0, 1.0, "s", 0),
            CleanArcSegment(214, 429, 0.0, 1.0, 0.0, 1.0, "s", 0),
        ],
    )
    check_sustains(chart, fast_grid, p, {"a_fast": 0})


def test_merge_stationary_preserves_non_zigzag_density():
    from shirabe.tokenizer import merge_stationary_arc_segments

    segs = [
        CleanArcSegment(0, 81, 0.0, 1.0, 0.0, 1.0, "s", 0),
        CleanArcSegment(81, 81, 0.0, 1.0, 0.5, 1.0, "s", 0),
        CleanArcSegment(81, 162, 0.5, 1.0, 0.5, 1.0, "s", 0),
        CleanArcSegment(162, 162, 0.5, 1.0, 1.0, 1.0, "s", 0),
        CleanArcSegment(162, 243, 1.0, 1.0, 1.0, 1.0, "s", 0),
        CleanArcSegment(243, 324, 1.0, 1.0, 1.0, 1.0, "s", 0),
        CleanArcSegment(324, 324, 1.0, 1.0, 0.5, 1.0, "s", 0),
    ]
    g = BeatGrid([BeatSegment(0, 185, 0)])
    merged = merge_stationary_arc_segments(segs, grid=g)
    aff = clean_chart_to_aff(CleanChart(0, arc_segments=merged), g)
    assert validate_aff(aff).counts.get("ArcDensityFault", 0) == 0


def test_same_color_9ms_connect_and_multi_recent_color_switch_guard():
    fast_grid = BeatGrid([BeatSegment(0, 280, 0)])
    st = WindowConstraintState(TABLES, fast_grid, 0, 1, is_last_window=True)
    # Color 1 ends at (0.5, 1.0) at tick 12 (107ms), then another color 1 chain runs at (1.0, 1.0) tick 14..18 (125..161ms)
    emit(st, "BAR", "POS_0", "ARC_START_1", "X_24", "Y_24", "POS_12", "ARC_MOVE_1", "EASE_s", "X_24", "Y_24", "ARC_END_1")
    # 1 tick later (dt = 9ms <= 9ms): restarting same color 1 at (0.5, 1.0) must be blocked to prevent ConnectArcs merge.
    emit(st, "POS_13", "ARC_START_1")
    y_mask_same = st._valid_y_bins_for_arc_start(1, 24)
    assert not y_mask_same[24]
    # Start color 1 elsewhere (X=1.0 -> bin 36) and end at tick 18 (161ms), still within 100ms of tick 12 (107ms).
    emit(st, "X_36", "Y_24", "POS_18", "ARC_MOVE_1", "EASE_s", "X_36", "Y_24", "ARC_END_1")
    # At tick 20 (179ms, 72ms after first color 1 end at 107ms), color 0 must STILL avoid (0.5, 1.0)!
    emit(st, "POS_20", "ARC_START_0")
    y_mask_opp = st._valid_y_bins_for_arc_start(0, 24)
    assert not y_mask_opp[24]


def test_density_exhausted_local_arc_start_blocked_before_deadline():
    p = plan(other=(24, 26))
    st = state(p)
    emit(st, "BAR", "POS_24")
    # Saturate color 0 history so tick 25 triggers arc_density_fault (8 segments in (1, 25])
    st.physics.arc_history[0] = [(k, False) for k in range(16, 24)]
    # Start a local hold so 1 local sustain is already active; starting a 2nd local arc at 24 must close by 25.
    emit(st, "HOLD_START_1")
    mask = st.get_allowed_mask(1000)
    # Color 0 cannot legally move at tick 25 -> local ARC_START_0 must be blocked; color 1 remains legal.
    assert not mask[st.tables.arc_start_color_to_tid[0]]
    assert mask[st.tables.arc_start_color_to_tid[1]]


def test_arc_500ms_anti_twitch_validator_and_decoder():
    # At 200 BPM (1 beat = 300ms), 5 non-snap moves in 450ms (<=500ms) must trigger ArcDensityFault
    # even though only 3 segments land inside any single 1-beat window.
    t200 = TimingEvent(0, 200.0, 4.0)
    arcs_5 = [
        replace(ARC, start=i * 90, end=(i + 1) * 90, x1=0.25 if i % 2 == 0 else 0.75, x2=0.75 if i % 2 == 0 else 0.25)
        for i in range(5)
    ]
    assert validate_aff(AffChart(timings=[t200], arcs=arcs_5)).counts.get("ArcDensityFault", 0) >= 1
    assert validate_aff(AffChart(timings=[t200], arcs=arcs_5[:4])).counts.get("ArcDensityFault", 0) == 0

    # Decoder blocks 5th non-snap ARC_MOVE within 500ms, while still allowing a 0ms snap.
    g200 = BeatGrid([BeatSegment(0, 200.0, 0)])
    st = WindowConstraintState(TABLES, g200, 0, 2, is_last_window=True)
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24")
    for p, xb in ((6, "X_24"), (12, "X_12"), (18, "X_24"), (24, "X_12")):
        emit(st, f"POS_{p}", "ARC_MOVE_0", "EASE_s", xb, "Y_24")
    # Tick 30 is 375ms (<500ms since tick 6 @ 75ms): 5th non-snap ARC_MOVE_0 must be blocked
    emit(st, "POS_30")
    assert not st.get_allowed_mask(1000)[st.tables.arc_move_color_to_tid[0]]


def test_short_curved_arc_move_locked_to_straight_ease():
    # At 200 BPM, dt=3 ticks (37.5ms < 75ms) must lock ARC_MOVE_EASE strictly to EASE_s.
    g200 = BeatGrid([BeatSegment(0, 200.0, 0)])
    st = WindowConstraintState(TABLES, g200, 0, 2, is_last_window=True)
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "POS_3", "ARC_MOVE_0")
    mask_short = st.get_allowed_mask(1000)
    assert np.flatnonzero(mask_short).tolist() == [TABLES.vocab.token_to_id["EASE_s"]]

    # At dt=12 ticks (150ms >= 75ms), curved easings remain allowed.
    st2 = WindowConstraintState(TABLES, g200, 0, 2, is_last_window=True)
    emit(st2, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "POS_12", "ARC_MOVE_0")
    mask_long = st2.get_allowed_mask(1000)
    assert mask_long[TABLES.vocab.token_to_id["EASE_siso"]] and mask_long[TABLES.vocab.token_to_id["EASE_s"]]


def test_voluntary_inter_onset_arc_pos_blocks_micro_offgrid_ticks():
    from shirabe.rhythm_guided_decoding import RhythmGuidanceConfig, RhythmGuidedWindowState
    from shirabe.rhythm_plan import SongRhythmPlan

    g200 = BeatGrid([BeatSegment(0, 200.0, 0)])
    hard = np.zeros(96 * 2, dtype=bool)
    hard[[0, 48]] = True
    song = SongRhythmPlan(g200, 0, 0, 9000, hard, np.ones_like(hard, dtype=np.float32), 10.0)
    st = WindowConstraintState(TABLES, g200, 0, 2, is_last_window=True)
    gw = RhythmGuidedWindowState(st, song.window(0, 2).plan, guidance=RhythmGuidanceConfig(lock_onsets=True))
    for tok_name in ("BAR", "POS_0", "ARC_START_0", "X_12", "Y_24"):
        gw.step(TABLES.vocab.token_to_id[tok_name])
    mask = gw.get_allowed_mask(500)
    # Off-grid micro ticks (1, 2, 3, 5, 7) must be blocked; 6t (75ms >= 65ms) and 8t (100ms) are legal.
    for q in (1, 2, 3, 4, 5, 7, 9, 10, 11):
        assert not mask[TABLES.pos_to_tid[q]], f"Expected off-grid POS_{q} to be blocked"
    assert mask[TABLES.pos_to_tid[6]] and mask[TABLES.pos_to_tid[8]] and mask[TABLES.pos_to_tid[12]]


def test_dual_arc_rotation_360_guard_and_validator():
    # Construct a 540-deg (1.5 full turn) continuous blue+red counter-rotation -> must fail DualArcRotationFault.
    t120 = TimingEvent(0, 120.0, 4.0)
    pts_b = [(0.0, 0.5), (0.5, 1.0), (1.0, 0.5), (0.5, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 0.5)]
    pts_r = [(1.0, 0.5), (0.5, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 0.5), (0.5, 0.0), (0.0, 0.5)]
    arcs_540 = []
    for i in range(6):
        t0, t1 = i * 250, (i + 1) * 250
        arcs_540.append(ArcEvent(t0, t1, pts_b[i][0], pts_b[i + 1][0], "s", pts_b[i][1], pts_b[i + 1][1], 0, "none", False, "false"))
        arcs_540.append(ArcEvent(t0, t1, pts_r[i][0], pts_r[i + 1][0], "s", pts_r[i][1], pts_r[i + 1][1], 1, "none", False, "false"))
    assert validate_aff(AffChart(timings=[t120], arcs=arcs_540)).counts.get("DualArcRotationFault", 0) == 1
    # First 4 steps = exactly 360 deg -> legal
    assert validate_aff(AffChart(timings=[t120], arcs=arcs_540[:8])).counts.get("DualArcRotationFault", 0) == 0

    # Decoder real-time guard: after rotating 270 deg + blue moving to left (315 deg),
    # moving red to right (completing 360 deg > 355 deg safety margin) must be blocked, while unwinding stays legal.
    g120 = BeatGrid([BeatSegment(0, 120.0, 0)])
    st = WindowConstraintState(TABLES, g120, 0, 2, is_last_window=True)
    # x_bin: 0.0->12, 0.5->24, 1.0->36; y_bin: 0.0->4, 0.5->14, 1.0->24
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_14", "ARC_START_1", "X_36", "Y_14")
    seq_steps = [
        (12, "X_24", "Y_24", "X_24", "Y_4"),   # 90 deg
        (24, "X_36", "Y_14", "X_12", "Y_14"),  # 180 deg
        (36, "X_24", "Y_4", "X_24", "Y_24"),   # 270 deg
    ]
    for pos, bx, by, rx, ry in seq_steps:
        emit(st, f"POS_{pos}", "ARC_MOVE_0", "EASE_s", bx, by, "ARC_MOVE_1", "EASE_s", rx, ry)
    # Blue advances to left (0.0, 0.5) -> relative angle reaches 315 deg (still legal)
    emit(st, "POS_48", "ARC_MOVE_0", "EASE_s", "X_12", "Y_14", "ARC_MOVE_1", "EASE_s")
    # Red completing the 360-deg full turn to right X_36 Y_14 exceeds 355-deg decoder safety margin -> blocked
    valid_y_cw = st._valid_y_bins_for_arc_move(1, 36, enforce_arctap_clear=True, enforce_rotation=True)
    assert not valid_y_cw[14], "Completing/exceeding 360 deg full turn should be blocked"
    # Red staying on top-left X_12 Y_24 unwinds rotation -> legal!
    valid_y_ccw = st._valid_y_bins_for_arc_move(1, 12, enforce_arctap_clear=True, enforce_rotation=True)
    assert valid_y_ccw[24], "Unwinding rotation counter-clockwise should stay legal"
    for probe in (
        lambda x: st._valid_y_bins_for_arc_move(1, x, enforce_arctap_clear=True, enforce_rotation=True),
        lambda x: st._valid_y_bins_for_arc_start(0, x),
        st._valid_y_bins_for_arctap,
    ):
        grid = probe(None)
        np.testing.assert_array_equal(grid, np.stack([probe(x) for x in range(st.tables.num_x_bins)]))


def test_hold_3i_1ms_export_extension_blocks_ground_on_arc_at_same_tick():
    # A 1.5-beat (36t) Hold ending at 52311ms is extended by +1ms to 52312ms by export_hold (3I guard).
    # When HOLD_END_2 precedes ARC_MOVE_1 at the same tick, the decoder must still block low-Y (0.50, 0.00)
    # over lane 2 at 52311ms so exported AFF has zero GroundOnArcFault.
    g238 = BeatGrid([BeatSegment(0.0, 238.0, 0.0)])
    st = WindowConstraintState(TABLES, g238, 51, 2, is_last_window=True)
    emit(st, "BAR", "POS_48", "ARC_START_1", "X_24", "Y_24", "HOLD_START_2")
    emit(st, "POS_72", "ARC_MOVE_1", "EASE_siso", "X_36", "Y_14")
    emit(st, "POS_84", "HOLD_END_2", "ARC_MOVE_1", "EASE_sosi")
    assert st.physics.last_hold_end_ms[2] == st._cur_ms() + 1
    valid_y = st._valid_y_bins_for_arc_move(1, 24, enforce_arctap_clear=True)
    assert not valid_y[4], "Low Y=0.0 (bin 4) at X=0.50 over 3I-extended Hold lane 2 must be blocked"
    assert valid_y[24], "High Y=1.0 (bin 24) over Hold lane 2 must remain legal"


def test_dual_arc_rotation_carries_over_same_tick_end_move_restart() -> None:
    """ARC_END_1 -> ARC_MOVE_0 -> ARC_START_1 at the same tick must preserve cumulative dual-arc rotation."""
    from shirabe.beat_grid import BeatGrid
    from shirabe.constrained_decoding import (
        ConstraintVocabTables,
        DecodingConstraintsConfig,
        WindowConstraintState,
    )
    from shirabe.dataset import WindowVocab

    vocab = WindowVocab()
    tb = ConstraintVocabTables(vocab)
    grid = BeatGrid.from_segments_dicts([{"start_ms": 0.0, "bpm": 200.0, "start_beat": 0.0, "beats_per_bar": 4.0}])
    st = WindowConstraintState(
        tb,
        grid,
        start_bar=0,
        expected_bars=2,
        tick_shift=0,
        is_last_window=True,
        cfg=DecodingConstraintsConfig(max_dual_arc_rotation_deg=360.0),
    )

    def _emit(names: list[str]) -> None:
        for nm in names:
            st.step(vocab.token_to_id[nm])

    # Build ~180 deg rotation on [POS_0 .. POS_24], then end arc 1, move arc 0, and restart arc 1 at POS_24
    _emit([
        "BAR",
        "POS_0", "ARC_START_0", "X_12", "Y_24", "ARC_START_1", "X_36", "Y_4",
        "POS_12", "ARC_MOVE_0", "EASE_s", "X_36", "Y_24", "ARC_MOVE_1", "EASE_s", "X_12", "Y_4",
        "POS_24", "ARC_MOVE_1", "EASE_s", "X_12", "Y_24", "ARC_END_1",
        "ARC_MOVE_0", "EASE_s", "X_36", "Y_4",
        "ARC_START_1", "X_12", "Y_24",
    ])
    rot = st.physics.dual_arc_rot
    assert rot.last_angle is not None
    assert (rot.max_angle - rot.min_angle) > 0.5, "Cumulative rotation must carry over across <=5ms restart"


def test_dual_arc_rotation_exact_pi_crossing_blocks_over360() -> None:
    """Symmetric exact +pi crossing (0 -> +180 -> +360) must be blocked before triggering rot_relax >360 deg."""
    from shirabe.beat_grid import BeatGrid
    from shirabe.constrained_decoding import (
        ConstraintVocabTables,
        DecodingConstraintsConfig,
        WindowConstraintState,
    )
    from shirabe.dataset import WindowVocab

    vocab = WindowVocab()
    tb = ConstraintVocabTables(vocab)
    grid = BeatGrid.from_segments_dicts([{"start_ms": 0.0, "bpm": 205.0, "start_beat": 0.0, "beats_per_bar": 4.0}])
    st = WindowConstraintState(
        tb,
        grid,
        start_bar=0,
        expected_bars=2,
        tick_shift=0,
        is_last_window=True,
        cfg=DecodingConstraintsConfig(max_dual_arc_rotation_deg=360.0),
    )

    def _emit(names: list[str]) -> None:
        for nm in names:
            _ = st.get_allowed_mask(200)
            st.step(vocab.token_to_id[nm])

    # 4-quadrant continuous rotation (+180 -> +270 -> +360 -> +450 -> +540 = 360 deg span):
    # Y_14 completes the full 360 deg (> 355 deg guard) and MUST be blocked, while Y_24 (~315 deg) stays legal.
    _emit([
        "BAR",
        "POS_0",  "ARC_START_0", "X_30", "Y_14", "ARC_START_1", "X_18", "Y_14",
        "POS_12", "ARC_MOVE_0", "EASE_s", "X_24", "Y_20", "ARC_MOVE_1", "EASE_s", "X_24", "Y_8",
        "POS_24", "ARC_MOVE_0", "EASE_s", "X_18", "Y_14", "ARC_MOVE_1", "EASE_s", "X_30", "Y_14",
        "POS_36", "ARC_MOVE_0", "EASE_s", "X_24", "Y_8",  "ARC_MOVE_1", "EASE_s", "X_24", "Y_20",
        "POS_48", "ARC_MOVE_0", "EASE_s", "X_30", "Y_14", "ARC_MOVE_1", "EASE_s", "X_18",
    ])
    mask_y = st.get_allowed_mask(200)
    assert not bool(mask_y[vocab.token_to_id["Y_14"]]), "Full 360 deg rotation must be rejected at Y_14"
    assert bool(mask_y[vocab.token_to_id["Y_24"]]), "Safe 315 deg rotation at Y_24 must remain legal"
    assert not st._pending_arc_rot_relaxed
    # Also verify `_pending_arc_rot_relaxed` always resets after committing ARC_MOVE_Y
    st._pending_arc_rot_relaxed = True
    st.step(vocab.token_to_id["Y_24"])
    assert not st._pending_arc_rot_relaxed
