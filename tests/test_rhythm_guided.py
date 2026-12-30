"""Unit tests for Stage-1 RhythmV3 grid snapping and Stage-3 rhythm-guided constrained decoding."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.constrained_decoding import (
    ChartPhysicsState,
    ConstraintVocabTables,
    DecodingConstraintsConfig,
    WindowConstraintState,
)
from shirabe.dataset import WindowVocab
from shirabe.eval_metrics import analyze_window_integrity, reference_window
from shirabe.rhythm_guided_decoding import (
    RhythmGuidanceConfig,
    RhythmGuidedLogitsProcessor,
    RhythmGuidedWindowState,
)
from shirabe.rhythm_plan import (
    PlannedOnset,
    SongRhythmPlan,
    WindowRhythmPlan,
    estimate_global_phase_shift_ms,
)
from shirabe.tokenizer import ArcaeaTokenizer


def _const_grid(bpm: float = 172.0) -> BeatGrid:
    return BeatGrid([BeatSegment(start_ms=0.0, bpm=bpm, start_beat=0.0, beats_per_bar=4.0)])


def test_phase_shift_and_musical_grid_snapping() -> None:
    grid = _const_grid(172.0)
    beat_ms = 60000.0 / 172.0
    audio_offset = 1000
    true_shift_ms = 8.0

    # Simulate 2 bars of 8th-note peaks shifted by +8ms, quantized to 10ms frames
    true_beats = [b * 0.5 for b in range(16)]
    frame_indices = np.array(
        [int(round((b * beat_ms + audio_offset + true_shift_ms) / 10.0)) for b in true_beats],
        dtype=np.int64,
    )
    est = estimate_global_phase_shift_ms(frame_indices * 10.0, grid=grid, audio_offset_ms=audio_offset)
    assert abs(est - true_shift_ms) <= 2.5

    max_f = int(frame_indices.max()) + 200
    scores = np.zeros((max_f, 8), dtype=np.float32)
    scores[frame_indices, 0] = 0.92
    scores[frame_indices, 5] = 0.75
    raw = {
        "scores": scores,
        "peak_indices": frame_indices,
        "constant": 10.0,
        "threshold": 0.70,
        "density_scale": 1.20,
    }
    song = SongRhythmPlan.from_raw(raw, grid, audio_offset, num_bars=2)
    plan = song.window(0, 2).plan
    assert len(plan.onsets) == 16
    # Every onset must snap cleanly onto exact 8th-note ticks (0, 12, 24, ..., 84) with zero tick-1/13 jitter
    expected_pos = [0, 12, 24, 36, 48, 60, 72, 84] * 2
    assert [o.pos for o in plan.onsets] == expected_pos

    np.testing.assert_array_equal(np.flatnonzero(song.hard), np.arange(0, 192, 12))


def test_rhythm_guided_state_locks_onsets_and_allows_sustain_closure() -> None:
    vocab = WindowVocab(ArcaeaTokenizer())
    tables = ConstraintVocabTables(vocab)
    grid = _const_grid(160.0)
    beat_ms = 60000.0 / 160.0

    # Bar 0 has onsets at POS 0 and POS 48; Bar 1 is empty
    onsets = (
        PlannedOnset(0, 0, 0, 0, 0.0, 0.95, 0.7, 0.4, 0.8, 0.2, 0.85),
        PlannedOnset(0, 48, int(round(2 * beat_ms)), int(round(2 * beat_ms)), 0.0, 0.92, 0.8, 0.3, 0.1, 0.1, 0.20),
    )
    hold_end = np.zeros((2, 96), dtype=np.float32)
    hold_end[0, 24] = 0.90
    arc_end = np.zeros((2, 96), dtype=np.float32)
    plan = WindowRhythmPlan(
        start_bar=0,
        num_bars=2,
        constant=10.0,
        threshold=0.7,
        density_scale=1.2,
        phase_shift_ms=0.0,
        onsets=onsets,
        hold_end_grid=hold_end,
        arc_end_grid=arc_end,
    )

    base = WindowConstraintState(
        tables=tables,
        grid=grid,
        start_bar=0,
        expected_bars=2,
        is_last_window=True,
        initial_physics=ChartPhysicsState(),
        cfg=DecodingConstraintsConfig(max_hands=2),
    )
    guided = RhythmGuidedWindowState(base, plan, RhythmGuidanceConfig(lock_onsets=True))
    proc = RhythmGuidedLogitsProcessor([guided])

    # Step 1: must emit BAR
    m0 = guided.get_allowed_mask(steps_remaining=100)
    assert m0[tables.bar_id] and m0.sum() == 1
    proc.step([tables.bar_id])

    # Step 2: after BAR with no active holds/arcs, ONLY POS_0 is allowed
    m1 = guided.get_allowed_mask(steps_remaining=99)
    assert m1[tables.pos_to_tid[0]] and m1.sum() == 1
    proc.step([int(tables.pos_to_tid[0])])

    # Step 3: at planned POS_0 before any new onset, cannot leave (POS/BAR blocked), new onsets allowed
    m2 = guided.get_allowed_mask(steps_remaining=98)
    assert not m2[tables.bar_id]
    assert not m2[tables.pos_to_tid[48]]
    assert m2[tables.hold_start_lane_to_tid[1]]

    logits = torch.zeros((1, vocab.vocab_size), dtype=torch.float32)
    masked_logits = proc.mask_logits(logits, steps_remaining=98)
    assert torch.isfinite(masked_logits[0, tables.hold_start_lane_to_tid[1]])
    assert torch.isinf(masked_logits[0, tables.bar_id])
    proc.step([tables.hold_start_lane_to_tid[1]])

    # Step 4: after 1 new onset with active hold, leaving is allowed -> POS_48 AND musical inter ticks (e.g. POS_24)
    m3 = guided.get_allowed_mask(steps_remaining=97)
    assert m3[tables.pos_to_tid[48]]
    assert m3[tables.pos_to_tid[24]]
    assert m3[tables.pos_to_tid[13]]  # all legal sustain ticks
    assert not m3[tables.bar_id]  # cannot skip POS_48!
    proc.step([int(tables.pos_to_tid[24])])

    # Step 5: at intermediate non-planned POS_24 -> NO new onsets allowed, ONLY HOLD_END_1
    m4 = guided.get_allowed_mask(steps_remaining=96)
    assert m4[tables.hold_end_lane_to_tid[1]]
    assert not m4[tables.tap_lane_to_tid[2]]
    assert not m4[tables.arctap_id]
    proc.step([tables.hold_end_lane_to_tid[1]])

    # Step 6: hold is closed -> ONLY POS_48 allowed next
    m5 = guided.get_allowed_mask(steps_remaining=95)
    assert m5[tables.pos_to_tid[48]] and m5.sum() == 1
    proc.step([int(tables.pos_to_tid[48])])

    # Step 7: place TAP_2 at POS_48 -> now BAR (bar 1) is the ONLY leave token
    proc.step([tables.tap_lane_to_tid[2]])
    m6 = guided.get_allowed_mask(steps_remaining=93)
    assert m6[tables.bar_id]
    assert not m6[tables.eos_id]
    proc.step([tables.bar_id])

    # Step 8: Bar 1 is empty and no active holds/arcs -> ONLY EOS allowed
    m7 = guided.get_allowed_mask(steps_remaining=92)
    assert m7[tables.eos_id] and m7.sum() == 1
    proc.step([tables.eos_id])
    assert proc.all_finished()
    assert guided.plan_fallback_count == 0


def test_full_chart_reference_right_and_left_carry() -> None:
    v = WindowVocab()
    grid = BeatGrid([BeatSegment(start_ms=0, bpm=123, beats_per_bar=4, start_beat=0)])
    bars = [
        "BAR POS_0 HOLD_START_1 ARC_START_0 X_0 Y_0",
        "BAR POS_0 HOLD_END_1 ARC_MOVE_0 EASE_s X_1 Y_1 TAP_2",
        "BAR POS_0 ARC_MOVE_0 EASE_s X_2 Y_2 ARC_END_0 TAP_3",
    ]
    ch = SimpleNamespace(
        chart_key="cross",
        audio_offset=0,
        tick_shift=24,
        const_tid=v.const_unk_id,
        bar_slices=[np.array([v.token_to_id[t] for t in b.split()]) for b in bars],
    )
    for i, objects in enumerate([2, 1, 1]):
        diag = reference_window(ch, v, grid, i, 1)
        report = analyze_window_integrity(diag, grid, i, 1, ch.tick_shift, expected_bars=1)
        assert not report.has_integrity_failure
        assert report.total_note_objects == objects
        assert report.onset_count == 1
        assert report.nps == pytest.approx(objects * 123 / 240)
        if i < 2:
            assert report.sustained_coverage_ratio == pytest.approx(1, abs=0.001)
    ch.bar_slices = ch.bar_slices[:1]
    with pytest.raises(ValueError, match="malformed full reference"):
        reference_window(ch, v, grid, 0, 1)


def test_nonfinal_window_reserves_hand_release_budget_for_hold_plus_arc_and_dual_arc() -> None:
    """Regression test for croiX non-final window deadlock when both hands hold sustains near budget cap."""
    v = WindowVocab()
    tb = ConstraintVocabTables(v)
    grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=195.0, start_beat=0.0, beats_per_bar=4.0)])
    x1 = v.token_to_id[f"X_{v.tokenizer.quantize_x(1.0)}"]
    x0 = v.token_to_id[f"X_{v.tokenizer.quantize_x(0.0)}"]
    y1 = v.token_to_id[f"Y_{v.tokenizer.quantize_y(1.0)}"]
    es = v.token_to_id["EASE_s"]

    def _make_state():
        onsets = tuple(
            PlannedOnset(0, p, round(grid.beat_to_ms(p / 24.0)), round(grid.beat_to_ms(p / 24.0)), 0.0, 1.0, 0.5, 0.5, 0.3, 0.3, 0.3)
            for p in (0, 24, 48, 72)
        )
        plan = WindowRhythmPlan(
            start_bar=0, num_bars=1, constant=10.0, threshold=0.5, density_scale=1.0, phase_shift_ms=0.0,
            onsets=onsets, hold_end_grid=np.zeros((1, 96), dtype=np.float32), arc_end_grid=np.zeros((1, 96), dtype=np.float32),
        )
        cfg = DecodingConstraintsConfig(max_hands=2, close_open_on_final_window=True)
        base = WindowConstraintState(tb, grid, start_bar=0, expected_bars=1, is_last_window=False, cfg=cfg)
        return RhythmGuidedWindowState(base, plan, RhythmGuidanceConfig(lock_onsets=True))

    # Case 1: Hold 2 active at POS_0; at POS_24 (future=2, tail=5), ARC_START_1 leaves both hands full
    # and needs +1 release token (HOLD_END_2) before POS_48 can emit a TAP.
    # So spare=3 (rem=8) MUST block ARC_START_1, while spare=4 (rem=9) allows it and finishes cleanly!
    st1 = _make_state()
    for tid in [v.bar_id, v.token_to_id["POS_0"], tb.hold_start_lane_to_tid[2], v.token_to_id["POS_24"]]:
        st1.step(tid)
    assert not st1.get_allowed_mask(steps_remaining=8)[tb.arc_start_color_to_tid[1]]
    assert st1.get_allowed_mask(steps_remaining=9)[tb.arc_start_color_to_tid[1]]

    rem = 9
    for tid in [
        tb.arc_start_color_to_tid[1], x1, y1,  # rem: 9 -> 6
        v.token_to_id["POS_48"],               # rem: 6 -> 5 (both hands full, due=True, future=1)
        tb.hold_end_lane_to_tid[2],            # rem: 5 -> 4 (releases hand 1!)
        tb.tap_lane_to_tid[1],                 # rem: 4 -> 3
        v.token_to_id["POS_72"],               # rem: 3 -> 2
        tb.tap_lane_to_tid[3],                 # rem: 2 -> 1
        v.eos_id,                              # rem: 1 -> 0
    ]:
        m = st1.get_allowed_mask(steps_remaining=rem)
        assert m[tid], f"Token {v.id_to_token[tid]} unexpectedly blocked at rem={rem}"
        st1.step(tid)
        rem -= 1
    assert st1.finished and rem == 0

    # Case 2: Arc 0 active at POS_0 (no Hold!); at POS_24 (future=2, tail=5), ARC_START_1 locks both hands
    # in unmoved arcs and requires +5 release tokens (ARC_MOVE+ARC_END) before POS_48 can emit a TAP.
    # So spare=7 (rem=12) MUST block ARC_START_1, while spare=8 (rem=13) allows it and finishes cleanly!
    st2 = _make_state()
    for tid in [v.bar_id, v.token_to_id["POS_0"], tb.arc_start_color_to_tid[0], x0, y1, v.token_to_id["POS_24"]]:
        st2.step(tid)
    assert not st2.get_allowed_mask(steps_remaining=12)[tb.arc_start_color_to_tid[1]]
    assert st2.get_allowed_mask(steps_remaining=13)[tb.arc_start_color_to_tid[1]]

    rem = 13
    for tid in [
        tb.arc_start_color_to_tid[1], x1, y1,  # rem: 13 -> 10
        v.token_to_id["POS_48"],               # rem: 10 -> 9
        tb.arc_move_color_to_tid[0], es, x0, y1,  # rem: 9 -> 5
        tb.arc_end_color_to_tid[0],            # rem: 5 -> 4
        tb.tap_lane_to_tid[1],                 # rem: 4 -> 3
        v.token_to_id["POS_72"],               # rem: 3 -> 2
        tb.tap_lane_to_tid[2],                 # rem: 2 -> 1
        v.eos_id,                              # rem: 1 -> 0
    ]:
        m = st2.get_allowed_mask(steps_remaining=rem)
        assert m[tid], f"Dual-arc token {v.id_to_token[tid]} unexpectedly blocked at rem={rem}"
        st2.step(tid)
        rem -= 1
    assert st2.finished and rem == 0

    # Case 3: Exact croiX pos=90 scenario — Hold 2 covers a fast displaced pair (L4 -> L1 at 77ms),
    # and Hold 1 is also active. At POS_90 (due=True, future=0, rem=3 => spare=2), ONLY HOLD_END_2
    # resolves SingleHandFastRunFault; HOLD_END_1 MUST be blocked so budget cannot strand Hold 2!
    onsets3 = tuple(
        PlannedOnset(0, p, round(grid.beat_to_ms(p / 24.0)), round(grid.beat_to_ms(p / 24.0)), 0.0, 1.0, 0.5, 0.5, 0.3, 0.3, 0.3)
        for p in (0, 6, 12, 18)
    )
    plan3 = WindowRhythmPlan(
        start_bar=0, num_bars=1, constant=10.0, threshold=0.5, density_scale=1.0, phase_shift_ms=0.0,
        onsets=onsets3, hold_end_grid=np.zeros((1, 96), dtype=np.float32), arc_end_grid=np.zeros((1, 96), dtype=np.float32),
    )
    base3 = WindowConstraintState(
        tb, grid, start_bar=0, expected_bars=1, is_last_window=False,
        cfg=DecodingConstraintsConfig(max_hands=2, close_open_on_final_window=True),
    )
    st3 = RhythmGuidedWindowState(base3, plan3, RhythmGuidanceConfig(lock_onsets=True))
    for tid in [
        v.bar_id,
        v.token_to_id["POS_0"], tb.hold_start_lane_to_tid[2],
        v.token_to_id["POS_6"], tb.hold_start_lane_to_tid[4],
        v.token_to_id["POS_12"], tb.hold_end_lane_to_tid[4], tb.hold_start_lane_to_tid[1],
        v.token_to_id["POS_18"],
    ]:
        st3.step(tid)
    m3 = st3.get_allowed_mask(steps_remaining=3)
    assert not m3[tb.hold_end_lane_to_tid[1]], "HOLD_END_1 leaves Hold 2 blocking SingleHandFastRun with insufficient budget"
    assert m3[tb.hold_end_lane_to_tid[2]], "HOLD_END_2 must remain legal to release Hold 2"
    rem = 3
    for tid in [tb.hold_end_lane_to_tid[2], tb.tap_lane_to_tid[3], v.eos_id]:
        assert st3.get_allowed_mask(steps_remaining=rem)[tid]
        st3.step(tid)
        rem -= 1
    assert st3.finished and rem == 0
