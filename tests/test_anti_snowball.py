"""Unit tests for Layer-1 decoupled anti-snowball placement decoding."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from shirabe.anti_snowball import AntiSnowballConfig, AntiSnowballTracker
from shirabe.constrained_decoding import ConstraintVocabTables
from shirabe.dataset import WindowVocab


@dataclass
class _StubBaseState:
    expect: str = "READY"
    finished: bool = False


def _make_tables() -> tuple[WindowVocab, ConstraintVocabTables]:
    vocab = WindowVocab()
    return vocab, ConstraintVocabTables(vocab)


def _group_prob(logits: torch.Tensor, tids: list[int], temp: float) -> float:
    probs = torch.softmax(logits.float() / temp, dim=-1)
    return float(probs[tids].sum().item())


def test_exact_event_type_group_mass_invariance() -> None:
    """Logsumexp-preserving re-tempering MUST keep P(TAP), P(HOLD), P(ARCTAP), P(ARC_START) strictly unchanged."""
    vocab, tb = _make_tables()
    s1 = np.zeros((4, 4), dtype=np.float32)
    s1[1, 0] = 0.10  # low audio sim -> triggers both tok0 temp softening & lag1 same penalty
    cfg = AntiSnowballConfig(
        enabled=True,
        base_temperature=0.8,
        tok0_place_temp=1.10,
        same_penalty_low_aud=1.0,
    )
    tr = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1)

    # Emit bar 0: POS_0 TAP_1 HOLD_START_2 ARC_START_0 X_12 Y_24
    for tid in [
        tb.bar_id,
        tb.pos_to_tid[0],
        tb.tap_lane_to_tid[1],
        tb.hold_start_lane_to_tid[2],
        tb.arc_start_color_to_tid[0],
        tb.x_bin_to_tid[12],
        tb.y_bin_to_tid[24],
        tb.bar_id,
        tb.pos_to_tid[0],
    ]:
        tr.step(tid)

    rng = torch.Generator().manual_seed(123)
    raw = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    allowed = (
        [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
        + [tb.hold_start_lane_to_tid[l] for l in (1, 2, 3, 4)]
        + [tb.arc_start_color_to_tid[0], tb.arc_start_color_to_tid[1]]
        + [tb.arctap_id]
    )
    raw[allowed] = torch.randn(len(allowed), generator=rng) * 1.5

    before_tap = _group_prob(raw, [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)], 0.8)
    before_hold = _group_prob(raw, [tb.hold_start_lane_to_tid[l] for l in (1, 2, 3, 4)], 0.8)
    before_arc = _group_prob(raw, [tb.arc_start_color_to_tid[0], tb.arc_start_color_to_tid[1]], 0.8)
    before_at = _group_prob(raw, [tb.arctap_id], 0.8)
    before_tap1 = _group_prob(raw, [tb.tap_lane_to_tid[1]], 0.8)
    before_novel = _group_prob(raw, [tb.tap_lane_to_tid[2], tb.tap_lane_to_tid[3]], 0.8)

    adj = raw.clone()
    tr.apply_to_row(adj, _StubBaseState(expect="READY"))  # type: ignore[arg-type]

    # Exact event-type invariance (< 1e-5)
    assert abs(_group_prob(adj, [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)], 0.8) - before_tap) < 1e-5
    assert abs(_group_prob(adj, [tb.hold_start_lane_to_tid[l] for l in (1, 2, 3, 4)], 0.8) - before_hold) < 1e-5
    assert abs(_group_prob(adj, [tb.arc_start_color_to_tid[0], tb.arc_start_color_to_tid[1]], 0.8) - before_arc) < 1e-5
    assert abs(_group_prob(adj, [tb.arctap_id], 0.8) - before_at) < 1e-5

    # Forbidden tokens stay strictly -inf
    forbidden_mask = ~torch.isfinite(raw)
    assert torch.isinf(adj[forbidden_mask]).all() and (adj[forbidden_mask] < 0).all()

    # On low-audio-sim, verbatim same TAP_1 drops while truly novel lanes (2, 3) rise!
    after_tap1 = _group_prob(adj, [tb.tap_lane_to_tid[1]], 0.8)
    after_novel = _group_prob(adj, [tb.tap_lane_to_tid[2], tb.tap_lane_to_tid[3]], 0.8)
    assert after_tap1 < before_tap1
    assert after_novel > before_novel


def test_mirror_equivariance() -> None:
    """Mirroring history + logits produces exact mirrored adjusted logits."""
    vocab, tb = _make_tables()
    base_n = len(vocab.tokenizer.id_to_token)
    mir_lut = [int(vocab.tokenizer.mirror_token_ids([t])[0]) if t < base_n else t for t in range(tb.vocab_size)]
    mir_idx = torch.tensor(mir_lut, dtype=torch.long)

    s1 = np.full((4, 4), 0.15, dtype=np.float32)
    cfg = AntiSnowballConfig(enabled=True, base_temperature=0.8)

    hist_seq = [
        tb.bar_id,
        tb.pos_to_tid[0], tb.tap_lane_to_tid[1],
        tb.pos_to_tid[24], tb.arctap_id, tb.x_bin_to_tid[10], tb.y_bin_to_tid[24],
        tb.bar_id,
        tb.pos_to_tid[24], tb.arctap_id,
    ]
    mir_seq = [mir_lut[t] for t in hist_seq]

    tr1 = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1)
    tr2 = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1)
    for t in hist_seq:
        tr1.step(t)
    for t in mir_seq:
        tr2.step(t)

    rng = torch.Generator().manual_seed(7)
    x_tids = [int(t) for t in tb.x_bin_to_tid]
    raw1 = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw1[x_tids] = torch.randn(len(x_tids), generator=rng)
    raw2 = raw1[mir_idx].clone()

    tr1.apply_to_row(raw1, _StubBaseState(expect="ARCTAP_X"))  # type: ignore[arg-type]
    tr2.apply_to_row(raw2, _StubBaseState(expect="ARCTAP_X"))  # type: ignore[arg-type]

    assert torch.allclose(raw1[mir_idx][x_tids], raw2[x_tids], atol=1e-5)


def test_active_run_snowball_escalation_and_history_preseed() -> None:
    """When history bars b-2 and b-1 already repeated, bar b gets stronger anti-snowball penalty."""
    vocab, tb = _make_tables()
    s1 = np.full((6, 6), 0.55, dtype=np.float32)  # even with high audio sim, active run escalates!
    cfg = AntiSnowballConfig(
        enabled=True,
        base_temperature=0.8,
        same_penalty_high_aud=0.20,
        same_penalty_active_run=1.20,
        same_run_extra_penalty=0.40,
    )

    bar_a = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[1], tb.pos_to_tid[24], tb.tap_lane_to_tid[2]]
    bar_diff = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[4], tb.pos_to_tid[48], tb.tap_lane_to_tid[3]]

    # Tracker 1: fresh history (bar_diff -> bar_a)
    tr_fresh = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1, history_bar_tokens=[bar_diff, bar_a])
    # Tracker 2: active same-repeat run (bar_a -> bar_a)
    tr_run = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1, history_bar_tokens=[bar_a, bar_a])

    for tr in (tr_fresh, tr_run):
        tr.step(tb.bar_id)
        tr.step(tb.pos_to_tid[0])

    raw = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    taps = [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
    raw[taps] = torch.tensor([2.0, 1.0, 1.0, 1.0])

    l_fresh = raw.clone()
    l_run = raw.clone()
    tr_fresh.apply_to_row(l_fresh, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    tr_run.apply_to_row(l_run, _StubBaseState(expect="READY"))  # type: ignore[arg-type]

    p_fresh = _group_prob(l_fresh, [tb.tap_lane_to_tid[1]], 0.8)
    p_run = _group_prob(l_run, [tb.tap_lane_to_tid[1]], 0.8)
    assert p_run < p_fresh - 0.15


def test_center_x_and_symmetric_doubles_not_penalized() -> None:
    """Self-symmetric center X (x=0.50) and symmetric doubles (TAP_1+TAP_4) must not be penalized."""
    vocab, tb = _make_tables()
    s1 = np.zeros((4, 4), dtype=np.float32)
    cfg = AntiSnowballConfig(
        enabled=True,
        base_temperature=0.8,
        tok0_place_temp=0.8,  # disable temp change to isolate penalty behavior
        mid_place_temp=0.8,
        same_penalty_low_aud=1.5,
    )
    tr = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1)
    center_x = tb.x_bin_to_tid[24]
    for tid in [
        tb.bar_id,
        tb.pos_to_tid[0], tb.tap_lane_to_tid[1], tb.tap_lane_to_tid[4],
        tb.pos_to_tid[24], tb.arctap_id, center_x, tb.y_bin_to_tid[24],
        tb.bar_id,
        tb.pos_to_tid[0],
    ]:
        tr.step(tid)

    raw_tap = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    taps = [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
    raw_tap[taps] = torch.tensor([2.0, 1.0, 1.0, 2.0])
    adj_tap = raw_tap.clone()
    tr.apply_to_row(adj_tap, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert torch.allclose(adj_tap[taps], raw_tap[taps])

    tr.step(tb.pos_to_tid[24])
    tr.step(tb.arctap_id)
    raw_x = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    xs = [int(t) for t in tb.x_bin_to_tid]
    raw_x[xs] = torch.linspace(-1.0, 1.0, len(xs))
    adj_x = raw_x.clone()
    tr.apply_to_row(adj_x, _StubBaseState(expect="ARCTAP_X"))  # type: ignore[arg-type]
    assert torch.allclose(adj_x[xs], raw_x[xs])


def test_conditional_mirror_penalty_preserves_hiaud_breaks_pingpong() -> None:
    """High-audio fresh bars leave lag=1 mirror unpenalized; active A->M(A) runs penalize ping-pong."""
    vocab, tb = _make_tables()
    s1_hi = np.full((6, 6), 0.60, dtype=np.float32)
    cfg = AntiSnowballConfig(
        enabled=True,
        base_temperature=0.8,
        tok0_place_temp=0.8,
        mid_place_temp=0.8,
        same_penalty_high_aud=0.25,
        mirror_penalty_high_aud=0.0,
        same_penalty_active_run=1.25,
        mirror_penalty_active_run=1.15,
    )
    bar_a = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[1], tb.pos_to_tid[24], tb.tap_lane_to_tid[2]]
    bar_ma = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[4], tb.pos_to_tid[24], tb.tap_lane_to_tid[3]]
    bar_diff = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[2], tb.pos_to_tid[48], tb.tap_lane_to_tid[3]]

    # 1) Fresh high-aud bar after bar_a: mirror TAP_4 strictly rises (not penalized), TAP_1 drops
    tr_hi = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1_hi, history_bar_tokens=[bar_diff, bar_a])
    tr_hi.step(tb.bar_id)
    tr_hi.step(tb.pos_to_tid[0])
    taps = [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
    raw = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw[taps] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    adj_hi = raw.clone()
    tr_hi.apply_to_row(adj_hi, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert _group_prob(adj_hi, [tb.tap_lane_to_tid[4]], 0.8) > _group_prob(raw, [tb.tap_lane_to_tid[4]], 0.8)
    assert _group_prob(adj_hi, [tb.tap_lane_to_tid[1]], 0.8) < _group_prob(raw, [tb.tap_lane_to_tid[1]], 0.8)

    # 2) Active ping-pong run (bar_a -> bar_ma): BOTH TAP_4 (same) and TAP_1 (ping-pong mirror) drop,
    #    while fresh lanes TAP_2/TAP_3 rise!
    tr_pp = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1_hi, history_bar_tokens=[bar_a, bar_ma])
    tr_pp.step(tb.bar_id)
    tr_pp.step(tb.pos_to_tid[0])
    adj_pp = raw.clone()
    tr_pp.apply_to_row(adj_pp, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert _group_prob(adj_pp, [tb.tap_lane_to_tid[4]], 0.8) < 0.15
    assert _group_prob(adj_pp, [tb.tap_lane_to_tid[1]], 0.8) < 0.15
    assert _group_prob(adj_pp, [tb.tap_lane_to_tid[2], tb.tap_lane_to_tid[3]], 0.8) > 0.70


def test_long_range_echo_protection_and_decoupled_place_calibration() -> None:
    """Strong lag>=4 chorus echo bars stay bit-identical at base_temperature while non-echo bars calibrate cleanly."""
    vocab, tb = _make_tables()
    B = 8
    s1 = np.zeros((B, B), dtype=np.float32)
    sp4 = np.zeros((B, B), dtype=np.float32)
    # Bar 6 strongly echoes bar 1 (lag=5 >= 4, sim=0.72 >= 0.45); bar 5 has NO long-range echo
    sp4[6, 1] = 0.72
    cfg = AntiSnowballConfig.decoupled_place_calibration(
        base_temperature=0.8,
        place_temp=0.95,
        arc_geom_temp=0.95,
        subbar_tap_osc_penalty=0.5,
        subbar_arc_osc_penalty=0.5,
        long_echo_protect_thresh=0.45,
        long_echo_min_lag=4,
        enable_lag1_penalties=False,
    )
    tr = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1, sp4_matrix=sp4)

    # Walk bars 0..5 with distinct patterns so bar 5 is NOT an active lag=1 repeat run,
    # ending inside bar 5 with a 2-step tap oscillation: TAP_1 -> TAP_2 -> (next READY)
    for b in range(6):
        tr.step(tb.bar_id)
        if b % 2 == 0:
            tr.step(tb.pos_to_tid[0])
            tr.step(tb.tap_lane_to_tid[3])
            tr.step(tb.pos_to_tid[12])
            tr.step(tb.tap_lane_to_tid[4])
        else:
            tr.step(tb.pos_to_tid[0])
            tr.step(tb.tap_lane_to_tid[1])
            tr.step(tb.pos_to_tid[12])
            tr.step(tb.tap_lane_to_tid[2])
    tr.step(tb.pos_to_tid[24])

    taps = [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
    raw_ready = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw_ready[taps] = torch.tensor([3.0, 1.0, 1.0, 1.0])
    raw_ready[tb.arctap_id] = 2.0

    # Bar 5 (non-echo): softens placement + penalizes 2-step ping-pong TAP_1 while preserving P(TAP) & P(ARCTAP)
    adj_b5 = raw_ready.clone()
    p_tap_before = _group_prob(raw_ready, taps, 0.8)
    p_at_before = _group_prob(raw_ready, [tb.arctap_id], 0.8)
    tr.apply_to_row(adj_b5, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert abs(_group_prob(adj_b5, taps, 0.8) - p_tap_before) < 1e-5
    assert abs(_group_prob(adj_b5, [tb.arctap_id], 0.8) - p_at_before) < 1e-5
    assert _group_prob(adj_b5, [tb.tap_lane_to_tid[1]], 0.8) < _group_prob(raw_ready, [tb.tap_lane_to_tid[1]], 0.8)

    # Bar 6 (strong chorus echo): bit-identical to raw_ready (protected!)
    tr.step(tb.bar_id)
    tr.step(tb.pos_to_tid[0])
    adj_b6 = raw_ready.clone()
    tr.apply_to_row(adj_b6, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert torch.equal(adj_b6, raw_ready)
    assert tr.echo_protected_steps >= 1

    # Sub-bar ARC_MOVE_X oscillation & mirror equivariance on non-echo bar 7
    base_n = len(vocab.tokenizer.id_to_token)
    mir_lut = [int(vocab.tokenizer.mirror_token_ids([t])[0]) if t < base_n else t for t in range(tb.vocab_size)]
    mir_idx = torch.tensor(mir_lut, dtype=torch.long)

    seq_arc = [
        tb.bar_id,
        tb.pos_to_tid[0], tb.arc_start_color_to_tid[0], tb.x_bin_to_tid[12], tb.y_bin_to_tid[24],
        tb.pos_to_tid[12], tb.arc_move_color_to_tid[0], int(tb.ease_tids[0]), tb.x_bin_to_tid[36], tb.y_bin_to_tid[4],
        tb.pos_to_tid[24], tb.arc_move_color_to_tid[0], int(tb.ease_tids[0]),
    ]
    tr_a = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1, sp4_matrix=sp4)
    tr_b = AntiSnowballTracker(tb, cfg, start_bar=0, s1_matrix=s1, sp4_matrix=sp4)
    for t in seq_arc:
        tr_a.step(t)
        tr_b.step(mir_lut[t])
    xs = [int(t) for t in tb.x_bin_to_tid]
    raw_x1 = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw_x1[xs] = torch.linspace(-1.0, 2.0, len(xs))
    raw_x2 = raw_x1[mir_idx].clone()
    tr_a.apply_to_row(raw_x1, _StubBaseState(expect="ARC_MOVE_X"))  # type: ignore[arg-type]
    tr_b.apply_to_row(raw_x2, _StubBaseState(expect="ARC_MOVE_X"))  # type: ignore[arg-type]
    assert torch.allclose(raw_x1[mir_idx][xs], raw_x2[xs], atol=1e-5)
    assert tr_a.subbar_penalties_applied >= 1


def test_multilag_cycle_breaker_echo_fuse_and_symmetric_equivariance() -> None:
    """Verify:
      1. Default `long_echo_min_lag=16` ignores short `lag=4..8` pseudo-echoes and protects only `lag>=16`.
      2. First 2+2 mirror dual `A - B - M(A) -> M(B)` leaves `M(B)` unpenalized, while 3rd cycle `A-B-A-B -> ...`
         breaks both orientations AND breaks the `is_long_echo` fuse if trapped inside a chorus section.
      3. Symmetric doubles (`TAP_1+4`, `ARCTAP X_12+36`) are penalized inside active cycles while staying
         100% mirror-equivariant.
    """
    vocab, tb = _make_tables()
    base_n = len(vocab.tokenizer.id_to_token)
    mir_lut = [int(vocab.tokenizer.mirror_token_ids([t])[0]) if t < base_n else t for t in range(tb.vocab_size)]
    mir_idx = torch.tensor(mir_lut, dtype=torch.long)

    B = 24
    s1 = np.full((B, B), 0.55, dtype=np.float32)
    sp4 = np.zeros((B, B), dtype=np.float32)
    # Short lag=4 high S_p4 at bar 6 (must NOT count as long-range chorus echo under default min_lag=16!)
    sp4[6, 2] = 0.72
    # True cross-section lag=18 chorus echo at bar 20 & bar 22
    sp4[20, 2] = 0.75
    sp4[22, 4] = 0.75

    cfg = AntiSnowballConfig.decoupled_place_calibration(
        base_temperature=0.8,
        place_temp=0.90,
        arc_geom_temp=0.90,
        enable_lag1_penalties=True,
    )
    assert cfg.long_echo_min_lag == 16

    bar_a = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[1], tb.pos_to_tid[24], tb.tap_lane_to_tid[2]]
    bar_b = [tb.bar_id, tb.pos_to_tid[0], tb.tap_lane_to_tid[2], tb.pos_to_tid[48], tb.tap_lane_to_tid[4]]
    bar_ma = [mir_lut[t] for t in bar_a]
    bar_mb = [mir_lut[t] for t in bar_b]

    # Case 1: bar 6 has lag=4 S_p4=0.72 -> NOT protected under min_lag=16
    tr_short = AntiSnowballTracker(tb, cfg, start_bar=5, s1_matrix=s1, sp4_matrix=sp4, history_bar_tokens=[bar_a])
    tr_short.step(tb.bar_id)  # bar 5
    tr_short.step(tb.pos_to_tid[0])
    tr_short.step(tb.tap_lane_to_tid[3])
    tr_short.step(tb.bar_id)  # bar 6
    tr_short.step(tb.pos_to_tid[0])
    taps = [tb.tap_lane_to_tid[l] for l in (1, 2, 3, 4)]
    raw_u = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw_u[taps] = torch.tensor([2.0, 1.0, 1.0, 1.0])
    adj_b6 = raw_u.clone()
    tr_short.apply_to_row(adj_b6, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert tr_short.echo_protected_steps == 0
    assert not torch.equal(adj_b6, raw_u)

    # Case 2: First 2+2 mirror dual `[A, B, M(A)]` -> at bar 3 (completing `M(B)`), mirror of B (`TAP_3` at pos 0) is NOT penalized!
    cfg_no_t = AntiSnowballConfig(enabled=True, base_temperature=0.8, tok0_place_temp=0.8, mid_place_temp=0.8)
    tr_dual = AntiSnowballTracker(tb, cfg_no_t, start_bar=3, s1_matrix=s1, history_bar_tokens=[bar_a, bar_b, bar_ma])
    tr_dual.step(tb.bar_id)
    tr_dual.step(tb.pos_to_tid[0])
    raw_eq = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    raw_eq[taps] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    adj_dual = raw_eq.clone()
    tr_dual.apply_to_row(adj_dual, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    # bar_b had TAP_2 at pos 0, bar_ma had TAP_4 at pos 0 -> mirror of bar_b at pos 0 is TAP_3, which must rise!
    assert _group_prob(adj_dual, [tb.tap_lane_to_tid[3]], 0.8) > _group_prob(raw_eq, [tb.tap_lane_to_tid[3]], 0.8)

    # Case 3: 3rd cycle `[A, B, M(A), M(B)]` at bar 22 (even WITH true lag=18 chorus echo sp4[22,4]=0.75!)
    #         Echo fuse MUST break and penalize BOTH `TAP_1` and `TAP_4` (from lag=2 `M(A)` / `A`)!
    tr_cyc = AntiSnowballTracker(
        tb, cfg, start_bar=22, s1_matrix=s1, sp4_matrix=sp4, history_bar_tokens=[bar_a, bar_b, bar_ma, bar_mb]
    )
    tr_cyc.step(tb.bar_id)  # bar 22
    tr_cyc.step(tb.pos_to_tid[0])
    adj_cyc = raw_eq.clone()
    tr_cyc.apply_to_row(adj_cyc, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert tr_cyc.echo_fuse_broken_steps >= 1
    assert tr_cyc.multilag_penalties_applied >= 1
    assert _group_prob(adj_cyc, [tb.tap_lane_to_tid[1]], 0.8) < 0.20
    assert _group_prob(adj_cyc, [tb.tap_lane_to_tid[4]], 0.8) < 0.20

    # Case 4: Symmetric chord (`TAP_1+4` & `ARCTAP X_12+36`) snowball run -> penalized & strictly mirror-equivariant
    bar_sym = [
        tb.bar_id,
        tb.pos_to_tid[0], tb.tap_lane_to_tid[1], tb.tap_lane_to_tid[4],
        tb.pos_to_tid[24], tb.arctap_id, tb.x_bin_to_tid[12], tb.y_bin_to_tid[24],
        tb.arctap_id, tb.x_bin_to_tid[36], tb.y_bin_to_tid[24],
    ]
    mir_bar_sym = [mir_lut[t] for t in bar_sym]
    tr_s1 = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1, history_bar_tokens=[bar_sym, bar_sym])
    tr_s2 = AntiSnowballTracker(tb, cfg, start_bar=2, s1_matrix=s1, history_bar_tokens=[mir_bar_sym, mir_bar_sym])
    for tr in (tr_s1, tr_s2):
        tr.step(tb.bar_id)
        tr.step(tb.pos_to_tid[0])
    rng = torch.Generator().manual_seed(99)
    r1 = torch.full((tb.vocab_size,), float("-inf"), dtype=torch.float32)
    r1[taps] = torch.randn(4, generator=rng)
    r2 = r1[mir_idx].clone()
    p14_before = _group_prob(r1, [tb.tap_lane_to_tid[1], tb.tap_lane_to_tid[4]], 0.8)
    tr_s1.apply_to_row(r1, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    tr_s2.apply_to_row(r2, _StubBaseState(expect="READY"))  # type: ignore[arg-type]
    assert _group_prob(r1, [tb.tap_lane_to_tid[1], tb.tap_lane_to_tid[4]], 0.8) < p14_before - 0.10
    assert torch.allclose(r1[mir_idx][taps], r2[taps], atol=1e-5)
