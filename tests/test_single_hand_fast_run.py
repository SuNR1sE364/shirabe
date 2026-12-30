"""Regression tests for unified Arc + Hold SingleHandFastRunFault (validator + constrained decoder)."""

from __future__ import annotations

import pytest

from shirabe.aff_parser import AffChart, ArcEvent, HoldEvent, TapEvent, TimingEvent
from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.constrained_decoding import (
    ConstraintVocabTables,
    DecodingConstraintsConfig,
    WindowConstraintState,
)
from shirabe.dataset import WindowVocab
from shirabe.pattern_metrics import find_single_hand_fast_runs
from shirabe.rhythm_guided_decoding import RhythmGuidanceConfig, RhythmGuidedWindowState
from shirabe.rhythm_plan import PlannedOnset, WindowRhythmPlan
from shirabe.validator import is_single_hand_fast_triplet, validate_aff

import numpy as np


def _arc(
    start: int,
    end: int,
    x1: float,
    x2: float,
    color: int,
    y1: float = 1.0,
    y2: float = 1.0,
    easing: str = "s",
) -> ArcEvent:
    return ArcEvent(
        start=start, end=end, x1=x1, x2=x2, easing=easing, y1=y1, y2=y2,
        color=color, fx="none", is_skyline=False, skyline_raw="false",
    )


def _sky_at(t: int, x: float, y: float = 1.0) -> ArcEvent:
    return ArcEvent(
        start=t, end=t + 10, x1=x, x2=x, easing="s", y1=y, y2=y,
        color=0, fx="none", is_skyline=True, skyline_raw="true", arctaps=[t],
    )


def _chart(
    bpm: float = 180.0,
    taps: list[TapEvent] | None = None,
    holds: list[HoldEvent] | None = None,
    arcs: list[ArcEvent] | None = None,
) -> AffChart:
    return AffChart(
        audio_offset=0,
        timings=[TimingEvent(time=0, bpm=bpm, beats=4.0)],
        taps=taps or [],
        holds=holds or [],
        arcs=arcs or [],
    )


class TestSingleHandFastRunValidator:
    """Verify exact positive and negative boundaries on validator.validate_aff."""

    def test_blocks_arc_ground_displaced_3run(self):
        # BPM 181, dt=83/83ms, L1 -> L2 -> L1 during active red arc
        ch = _chart(
            bpm=181.0,
            taps=[TapEvent(271, 1), TapEvent(354, 2), TapEvent(437, 1)],
            arcs=[_arc(105, 602, 1.0, 1.0, 1)],
        )
        rep = validate_aff(ch)
        assert rep.counts.get("SingleHandFastRunFault", 0) == 1

    def test_blocks_across_arc_move_junction_and_single_displacement(self):
        # 2-segment arc (270->513->757), note 2 lands right on junction 513
        segs = [
            _arc(270, 513, 1.0, 0.75, 1),
            _arc(513, 757, 0.75, 1.0, 1),
        ]
        ch_all_mv = _chart(
            bpm=185.0,
            taps=[TapEvent(432, 2), TapEvent(513, 3), TapEvent(594, 2)],
            arcs=segs,
        )
        assert validate_aff(ch_all_mv).counts.get("SingleHandFastRunFault", 0) == 1

        # stationary first step then single large displacement (L3 -> L3 -> L2)
        ch_one_mv = _chart(
            bpm=185.0,
            taps=[TapEvent(432, 3), TapEvent(513, 3), TapEvent(594, 2)],
            arcs=segs,
        )
        assert validate_aff(ch_one_mv).counts.get("SingleHandFastRunFault", 0) == 1

    def test_blocks_ground_sky_ground_and_arc_start(self):
        # L1 -> AT(0.25,1.0) -> L1 at 86/86ms
        ch_sky = _chart(
            bpm=174.0,
            taps=[TapEvent(786, 1), TapEvent(958, 1)],
            arcs=[
                _arc(96, 1476, 1.0, 1.0, 1),
                _sky_at(872, 0.25, 1.0),
            ],
        )
        assert validate_aff(ch_sky).counts.get("SingleHandFastRunFault", 0) == 1

        # t0 == arc.start, L4 -> L3 -> L2 at 88/89ms
        ch_start = _chart(
            bpm=170.0,
            taps=[TapEvent(2823, 4), TapEvent(2911, 3), TapEvent(3000, 2)],
            arcs=[_arc(2823, 3088, 0.0, 0.0, 0)],
        )
        assert validate_aff(ch_start).counts.get("SingleHandFastRunFault", 0) == 1

    def test_blocks_active_hold_fast_run(self):
        # H2[45, 719] with L3->L4->L3->L4->AT at 84ms
        ch = _chart(
            bpm=178.0,
            holds=[HoldEvent(45, 719, 2)],
            taps=[TapEvent(45, 3), TapEvent(130, 4), TapEvent(214, 3), TapEvent(298, 4)],
            arcs=[_sky_at(382, 1.0, 1.0)],
        )
        rep = validate_aff(ch)
        assert rep.counts.get("SingleHandFastRunFault", 0) == 3

    def test_blocks_low_bpm_32nd_and_mixed_subdivisions(self):
        # 90 BPM 32nd notes (84+83ms), AT(0.50)->AT(0.88)->AT(0.75)
        ch_slow = _chart(
            bpm=90.0,
            arcs=[
                _arc(500, 2000, 0.0, 0.0, 0),
                _sky_at(1000, 0.50, 1.0),
                _sky_at(1084, 0.88, 1.0),
                _sky_at(1167, 0.75, 1.0),
            ],
        )
        assert validate_aff(ch_slow).counts.get("SingleHandFastRunFault", 0) == 1

        # mixed subdivision 92+47ms = 139ms <= 180ms
        ch_mixed_sky = _chart(
            bpm=216.0,
            arcs=[
                _arc(111, 667, 0.0, 0.0, 0),
                _sky_at(389, 0.25, 1.0),
                _sky_at(481, 0.75, 1.0),
                _sky_at(528, 0.25, 1.0),
            ],
        )
        assert validate_aff(ch_mixed_sky).counts.get("SingleHandFastRunFault", 0) == 1

        ch_mixed_ground = _chart(
            bpm=216.0,
            taps=[TapEvent(481, 2), TapEvent(528, 2)],
            arcs=[
                _arc(111, 806, 0.0, 0.0, 0),
                _sky_at(389, 1.00, 1.0),
            ],
        )
        assert validate_aff(ch_mixed_ground).counts.get("SingleHandFastRunFault", 0) == 1

    def test_default_and_legacy_thresholds(self):
        # Short runs tested both at 160 BPM (94ms) and stress-tested at 185 BPM (81ms)
        for dt in (94, 81):
            # 1. Stationary ground 3-jack (L4->L4->L4)
            ch_stat = _chart(
                bpm=185.0,
                taps=[TapEvent(1000, 4), TapEvent(1000 + dt, 4), TapEvent(1000 + 2 * dt, 4)],
                arcs=[_arc(800, 2000, 0.0, 0.0, 0)],
            )
            assert validate_aff(ch_stat).counts.get("SingleHandFastRunFault", 0) == int(dt == 81)
            assert not find_single_hand_fast_runs(ch_stat, step_dist_thresh=0.20, span_dist_thresh=0.35)

            # 2. small drift (0.96 -> 0.91 -> 0.84)
            ch_small = _chart(
                bpm=185.0,
                arcs=[
                    _arc(800, 2000, 0.0, 0.0, 0),
                    _sky_at(1000, 0.96),
                    _sky_at(1000 + dt, 0.91),
                    _sky_at(1000 + 2 * dt, 0.84),
                ],
            )
            assert validate_aff(ch_small).counts.get("SingleHandFastRunFault", 0) == int(dt == 81)
            assert not find_single_hand_fast_runs(ch_small, step_dist_thresh=0.20, span_dist_thresh=0.35)

            # 3. widest allowed drift (0.16 -> 0.32 -> 0.50: step=0.18, span=0.34)
            ch_wide = _chart(
                bpm=185.0,
                arcs=[
                    _arc(800, 2000, 1.0, 1.0, 1),
                    _sky_at(1000, 0.16),
                    _sky_at(1000 + dt, 0.32),
                    _sky_at(1000 + 2 * dt, 0.50),
                ],
            )
            assert validate_aff(ch_wide).counts.get("SingleHandFastRunFault", 0) == int(dt == 81)
            assert not find_single_hand_fast_runs(ch_wide, step_dist_thresh=0.20, span_dist_thresh=0.35)

        # 180 BPM: 0.00 -> 0.05 -> 0.10 at 83/83ms
        ch_aeth = _chart(
            bpm=180.0,
            arcs=[
                _arc(93000, 94500, 1.0, 1.0, 1),
                _sky_at(93666, 0.00),
                _sky_at(93750, 0.05),
                _sky_at(93833, 0.10),
            ],
        )
        assert validate_aff(ch_aeth).counts["SingleHandFastRunFault"] == 1

    def test_allows_slow_16ths_2note_burst_8th_plus_32nd_and_pseudo_3hand_at_arc_end(self):
        # 1. Slow 16th (143ms)
        ch_slow = _chart(
            bpm=105.0,
            taps=[TapEvent(1000, 2), TapEvent(1143, 1), TapEvent(1286, 2)],
            arcs=[_arc(800, 1600, 1.0, 1.0, 1)],
        )
        assert validate_aff(ch_slow).counts.get("SingleHandFastRunFault", 0) == 0

        # 2. Fast 2-note displaced burst (only 2 notes, not 3)
        ch_two = _chart(
            bpm=185.0,
            taps=[TapEvent(1000, 1), TapEvent(1081, 2), TapEvent(1281, 1)],
            arcs=[_arc(800, 1600, 1.0, 1.0, 1)],
        )
        assert validate_aff(ch_two).counts.get("SingleHandFastRunFault", 0) == 0

        # 3. 8th + 32nd (135ms + 45ms = 180ms, max_dt = 135 > 105)
        ch_8_32 = _chart(
            bpm=220.0,
            taps=[TapEvent(1000, 1), TapEvent(1135, 2), TapEvent(1180, 1)],
            arcs=[_arc(800, 1600, 1.0, 1.0, 1)],
        )
        assert validate_aff(ch_8_32).counts.get("SingleHandFastRunFault", 0) == 0

        # 4. pseudo-3-hand: 3rd note lands right on arc.end (16483)
        ch_p3 = _chart(
            bpm=182.0,
            arcs=[
                _arc(16318, 16401, 0.0, 0.0, 0),
                _arc(16401, 16483, 0.0, 0.0, 0),
                _sky_at(16318, 1.00, 0.0),
                _sky_at(16401, 0.50, 0.5),
                _sky_at(16483, 0.00, 0.0),
            ],
        )
        assert validate_aff(ch_p3).counts.get("SingleHandFastRunFault", 0) == 0


class TestSingleHandFastRunDecoder:
    """Verify real-time constrained decoding masks, early-release escape, carry, and toggle."""

    @pytest.mark.parametrize("final", [False, True])
    @pytest.mark.parametrize("sustain", ["arc", "hold"])
    def test_stationary_run_releases_sustain_under_tight_strict_plan(self, final, sustain):
        v = WindowVocab()
        tb = ConstraintVocabTables(v)
        # 180 BPM => 16th = 6 ticks = 83.33ms (<= 90ms)
        grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=180.0, start_beat=0.0, beats_per_bar=4.0)])
        cfg = DecodingConstraintsConfig(max_hands=2, close_open_on_final_window=True)

        onsets = tuple(
            PlannedOnset(0, p, round(grid.beat_to_ms(p / 24.0)), round(grid.beat_to_ms(p / 24.0)), 0.0, 1.0, 0.5, 0.5, 0.1, 0.5, 0.5)
            for p in (0, 6, 12)
        )
        plan = WindowRhythmPlan(
            start_bar=0, num_bars=1, constant=10.0, threshold=0.5, density_scale=1.0, phase_shift_ms=0.0,
            onsets=onsets, hold_end_grid=np.zeros((1, 96), dtype=np.float32), arc_end_grid=np.zeros((1, 96), dtype=np.float32),
        )
        base = WindowConstraintState(tb, grid, start_bar=0, expected_bars=1, is_last_window=final, cfg=cfg)
        st = RhythmGuidedWindowState(base, plan, RhythmGuidanceConfig(lock_onsets=True))

        x1 = v.token_to_id[f"X_{v.tokenizer.quantize_x(1.0)}"]
        y1 = v.token_to_id[f"Y_{v.tokenizer.quantize_y(1.0)}"]
        es = v.token_to_id["EASE_s"]

        sustain_start = ([tb.arc_start_color_to_tid[1], x1, y1] if sustain == "arc"
                         else [tb.hold_start_lane_to_tid[2]])
        release = ([tb.arc_move_color_to_tid[1], es, x1, y1, tb.arc_end_color_to_tid[1]]
                   if sustain == "arc" else [tb.hold_end_lane_to_tid[2]])
        tap = tb.tap_lane_to_tid[3]
        setup = [
            v.bar_id, v.token_to_id["POS_0"], *sustain_start, tap,
            v.token_to_id["POS_6"], tap, v.token_to_id["POS_12"],
        ]
        steps_rem = len(setup) + len(release) + 2  # release, due tap, EOS
        for tid in setup:
            assert st.get_allowed_mask(steps_rem)[tid], v.id_to_token[tid]
            st.step(tid)
            steps_rem -= 1

        mask = st.get_allowed_mask(100)
        assert not mask[list(tb.tap_lane_to_tid.values())].any()
        assert not mask[list(tb.hold_start_lane_to_tid.values())].any()
        assert not mask[tb.arctap_id]
        for tid in [*release, tap, v.eos_id]:
            assert st.get_allowed_mask(steps_rem)[tid], v.id_to_token[tid]
            st.step(tid)
            steps_rem -= 1
        assert st.finished and steps_rem == 0

    @pytest.mark.parametrize("step,span", [(None, None), (0.20, 0.35), (None, 0.35), (0.20, None)])
    def test_stationary_arctap_coordinates(self, step, span):
        v = WindowVocab()
        tb = ConstraintVocabTables(v)
        grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=180.0, start_beat=0.0, beats_per_bar=4.0)])
        cfg = DecodingConstraintsConfig(single_hand_step_dist=step, single_hand_span_dist=span)
        st = WindowConstraintState(tb, grid, start_bar=0, expected_bars=1, is_last_window=True, cfg=cfg)
        x = v.tokenizer.quantize_x(0.50)
        y = v.tokenizer.quantize_y(1.00)
        at = [tb.arctap_id, tb.x_bin_to_tid[x], tb.y_bin_to_tid[y]]
        setup = [
            v.bar_id, v.token_to_id["POS_0"], tb.hold_start_lane_to_tid[2], *at,
            v.token_to_id["POS_6"], *at, v.token_to_id["POS_12"],
        ]
        for tid in setup:
            assert st.get_allowed_mask(100)[tid]
            st.step(tid)

        legacy = step is not None or span is not None
        assert bool(st.get_allowed_mask(100)[tb.arctap_id]) == legacy
        if not legacy:
            assert not st._valid_y_bins_for_arctap(x).any()
            end = tb.hold_end_lane_to_tid[2]
            assert st.get_allowed_mask(100)[end]
            st.step(end)
        for tid in at:
            assert st.get_allowed_mask(100)[tid]
            st.step(tid)

    def test_cross_window_carry_and_disable_switch(self):
        v = WindowVocab()
        tb = ConstraintVocabTables(v)
        grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=180.0, start_beat=0.0, beats_per_bar=4.0)])

        # Window 0 ends with active Hold1 and two fast notes at POS_84 (L3) and POS_90 (L4)
        st0 = WindowConstraintState(tb, grid, start_bar=0, expected_bars=1, is_last_window=False)
        for tid in [
            v.bar_id,
            v.token_to_id["POS_84"], tb.hold_start_lane_to_tid[1], tb.tap_lane_to_tid[3],
            v.token_to_id["POS_90"], tb.tap_lane_to_tid[4],
            v.eos_id,
        ]:
            assert st0.get_allowed_mask(100)[tid]
            st0.step(tid)

        # Window 1 inherits initial_physics: POS_0 is 6 ticks (83.3ms) after POS_90 of bar 0!
        st1 = WindowConstraintState(tb, grid, start_bar=1, expected_bars=1, is_last_window=True, initial_physics=st0.physics)
        for tid in [v.bar_id, v.token_to_id["POS_0"]]:
            assert st1.get_allowed_mask(100)[tid]
            st1.step(tid)
        m_en = st1.get_allowed_mask(100)
        assert not m_en[tb.tap_lane_to_tid[3]], "Cross-window carry must still block displaced 3rd tap"
        assert m_en[tb.hold_end_lane_to_tid[1]]

        # Setting single_hand_fast_ms=0 disables the constraint (legacy replay compatibility)
        st_off = WindowConstraintState(
            tb, grid, start_bar=1, expected_bars=1, is_last_window=True,
            initial_physics=st0.physics, cfg=DecodingConstraintsConfig(single_hand_fast_ms=0),
        )
        for tid in [v.bar_id, v.token_to_id["POS_0"]]:
            st_off.step(tid)
        assert st_off.get_allowed_mask(100)[tb.tap_lane_to_tid[3]]


@pytest.mark.parametrize("name", ["sky_only", "mixed", "ground"])
def test_right_angle_arc_runs(name):
    start = 1000
    arcs = [_arc(800, 1075, 0.0, 0.0, 0), _arc(1075, 1075, 0.0, 0.25, 0),
            _arc(1075, 1600, 0.25, 0.25, 0)]
    taps = []
    if name == "sky_only":
        times = [start + dt for dt in (0, 83, 167, 250, 333)]
        arcs.extend(_sky_at(t, 0.75, 1.00) for t in times)
    elif name == "mixed":
        times = [start, 1075, 1150]
        taps = [TapEvent(t, 3) for t in times[:2]]
        arcs.append(_sky_at(times[2], 0.75, 0.00))
    else:
        times = [start, 1075, 1150]
        taps = [TapEvent(t, 1) for t in times]
    chart = _chart(taps=taps, arcs=arcs)
    report = validate_aff(chart)
    assert report.error_count == len(times) - 2
    assert report.counts["SingleHandFastRunFault"] == len(times) - 2
    assert len(find_single_hand_fast_runs(chart)) == len(times) - 2


@pytest.mark.parametrize("color", [0, 1])
@pytest.mark.parametrize("bend_at_start", [False, True])
def test_same_tick_arc_move_limit(color, bend_at_start):
    v = WindowVocab()
    tb = ConstraintVocabTables(v)
    grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=180.0, start_beat=0.0, beats_per_bar=4.0)])
    st = WindowConstraintState(tb, grid, start_bar=0, expected_bars=1, is_last_window=True)
    x0, x1 = (0.75, 1.0) if color == 1 else (0.25, 0.0)
    x = tb.x_bin_to_tid[v.tokenizer.quantize_x(x0)]
    bend_x = tb.x_bin_to_tid[v.tokenizer.quantize_x(x1)]
    y = tb.y_bin_to_tid[v.tokenizer.quantize_y(1.0)]
    move = tb.arc_move_color_to_tid[color]
    ease = v.token_to_id["EASE_s"]
    end = tb.arc_end_color_to_tid[color]

    setup = [v.bar_id, v.token_to_id["POS_0"], tb.arc_start_color_to_tid[color], x, y]
    if not bend_at_start:
        setup.extend([v.token_to_id["POS_6"], move, ease, x, y])
    for tid in [*setup, move, ease, bend_x, y]:
        assert st.get_allowed_mask(100)[tid], v.id_to_token[tid]
        st.step(tid)
    assert not st.get_allowed_mask(100)[move]
    assert st.get_allowed_mask(100)[end]

    bend_ms = 0 if bend_at_start else 83
    arcs = [_arc(bend_ms, bend_ms, x0, x1, color)]
    if not bend_at_start:
        arcs.insert(0, _arc(0, bend_ms, x0, x0, color))
    assert validate_aff(_chart(arcs=arcs)).error_count == 0
    jitter = _chart(arcs=[*arcs, _arc(bend_ms, bend_ms, x1, x0, color)])
    fault, = validate_aff(jitter).faults
    assert (fault.kind, fault.severity, fault.time_ms) == ("RepeatedSameTickArcMoveFault", "error", bend_ms)
    for limit in (None, 0, 2):
        assert validate_aff(jitter, max_same_tick_zero_arcs=limit).error_count == 0


def test_fast_triplet_stationary_legacy_thresholds():
    points = (0, 1.25, 0.0, 81, 1.25, 0.0, 162, 1.25, 0.0)
    assert is_single_hand_fast_triplet(*points) == (True, 0.0, 0.0)
    assert is_single_hand_fast_triplet(*points, step_dist_thresh=0.20, span_dist_thresh=0.35) == (
        False, 0.0, 0.0,
    )
