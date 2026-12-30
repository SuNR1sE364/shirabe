"""Planner Phase 3 unit & integration tests (P3 calibration, perturbation, V4->V4 warmstart, E2E dual-seed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
import torch

from shirabe.aff_parser import parse_aff_text, serialize_aff
from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.constrained_decoding import (
    ConstraintVocabTables,
    DecodingConstraintsConfig,
    WindowConstraintState,
)
from shirabe.dataset import (
    ArcaeaWindowDataset,
    AugmentationConfig,
    ChartItem,
    WindowConfig,
    WindowVocab,
    compute_other_onset_mask,
    split_tokens_by_bars,
)
from shirabe.eval_metrics import decode_tokens_with_diagnostics, generate_full_chart_tokens
from shirabe.model import ShirabeModel, ModelConfig
from shirabe.postprocess import PseudoThreeHandPostprocessConfig, postprocess_pseudo_three_hands
from shirabe.rhythm_guided_decoding import RhythmGuidanceConfig
from shirabe.rhythm_plan import SongRhythmPlan
from shirabe.sustain_check import check_sustains
from shirabe.sustain_plan import SongSustainPlan
from shirabe.tokenizer import clean_chart_to_aff
from shirabe.validator import MAX_PLAYABLE_Y, validate_aff
from shirabe.x_calibration import (
    ArcCalibrationConfig,
    XCalibrationConfig,
    build_arc_calibration_tables,
    build_x_calibration_tables,
    compute_v4_training_loss,
)

GRID_150 = BeatGrid([BeatSegment(0.0, 150.0, 0.0)])


def _tiny_v4_cfg(vocab: WindowVocab, wcfg: WindowConfig) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        d_model=64,
        nhead=4,
        enc_layers=2,
        dec_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        rhythm_conditioned=True,
        sustain_conditioned=True,
        melody_96_dim=32,
        ctx_left_bars=wcfg.ctx_left_bars,
        max_enc_len=wcfg.total_enc_frames,
        max_dec_len=wcfg.max_dec_len,
    )


def test_load_v4_into_v4_warmstart_and_mismatch():
    vocab = WindowVocab()
    wcfg = WindowConfig(
        window_bars=4, history_bars=1, ctx_left_bars=1, ctx_right_bars=1,
        max_dec_len=512, rhythm_conditioned=True, sustain_conditioned=True,
    )
    m1 = ShirabeModel(_tiny_v4_cfg(vocab, wcfg))
    with torch.no_grad():
        m1.rhythm.sustain_enc_proj.weight.fill_(0.05)  # type: ignore[union-attr]
    ckpt = {
        "vocab_tokens": vocab.id_to_token,
        "model_config": m1.cfg.to_dict(),
        "model": m1.state_dict(),
    }

    m2 = ShirabeModel(_tiny_v4_cfg(vocab, wcfg))
    notes = m2.load_v4_into_v4(ckpt, vocab.id_to_token)
    assert notes["source"] == "v4_checkpoint"
    assert torch.allclose(m2.rhythm.sustain_enc_proj.weight, m1.rhythm.sustain_enc_proj.weight)  # type: ignore[union-attr]

    # Rejects structural mismatch (d_model differs)
    bad_cfg = ModelConfig.from_dict({**m1.cfg.to_dict(), "d_model": 96})
    m_bad = ShirabeModel(bad_cfg)
    with pytest.raises(ValueError, match="V4 -> V4 config mismatch"):
        m_bad.load_v4_into_v4(ckpt, vocab.id_to_token)


def test_p3_markov_center_repeat_and_local_hold_excess_calibration():
    vocab = WindowVocab()
    x_cfg = XCalibrationConfig(
        smooth_eps=0.12, smooth_sigma=1.5, dist_weight=1.0,
        center_repeat_weight=2.0, center_exit_weight=1.6,
    )
    arc_cfg = ArcCalibrationConfig(local_hold_excess_weight=1.5)
    x_tbl = build_x_calibration_tables(vocab, x_cfg, "cpu")
    arc_tbl = build_arc_calibration_tables(vocab, arc_cfg, "cpu")

    at_id = vocab.token_to_id["ARCTAP"]
    tap1 = vocab.token_to_id["TAP_1"]
    h1 = vocab.token_to_id["HOLD_START_1"]
    x_center = vocab.token_to_id["X_24"]  # 0.50
    x_left = vocab.token_to_id["X_12"]    # 0.00
    y_top = vocab.token_to_id["Y_24"]

    # Sequence 0: center -> left -> center -> left (GT exits center 100%, gt_rep = 0.0)
    # Sequence 1: center -> center -> center -> center (GT stays center 100%, gt_rep = 1.0)
    seq0 = [vocab.gen_start_id, vocab.bar_id, vocab.token_to_id["POS_0"], at_id, x_center, y_top,
            vocab.token_to_id["POS_12"], at_id, x_left, y_top,
            vocab.token_to_id["POS_24"], at_id, x_center, y_top,
            vocab.token_to_id["POS_36"], at_id, x_left, y_top,
            vocab.token_to_id["POS_48"], tap1,
            vocab.token_to_id["POS_54"], tap1,
            vocab.token_to_id["POS_60"], tap1,
            vocab.token_to_id["POS_66"], tap1]
    seq1 = [vocab.gen_start_id, vocab.bar_id, vocab.token_to_id["POS_0"], at_id, x_center, y_top,
            vocab.token_to_id["POS_12"], at_id, x_center, y_top,
            vocab.token_to_id["POS_24"], at_id, x_center, y_top,
            vocab.token_to_id["POS_36"], at_id, x_center, y_top,
            vocab.token_to_id["POS_48"], h1,
            vocab.token_to_id["POS_54"], h1,
            vocab.token_to_id["POS_60"], h1,
            vocab.token_to_id["POS_66"], h1]
    dec_in = torch.tensor([seq0[:-1], seq1[:-1]], dtype=torch.long)
    labels = torch.tensor([seq0[1:], seq1[1:]], dtype=torch.long)

    # Mark independent other_onset predictions (the 4 taps in seq0 and 4 holds in seq1)
    oth0 = compute_other_onset_mask(labels[0].numpy(), vocab, 0, {})
    oth1 = compute_other_onset_mask(labels[1].numpy(), vocab, 0, {})
    other_mask = torch.tensor(np.stack([oth0, oth1], axis=0), dtype=torch.bool)
    assert int(oth0.sum()) == 8 and int(oth1.sum()) == 8  # 4 arctaps + 4 taps/holds

    # Biased logits strongly preferring X_24 (center) and HOLD_START_1 everywhere
    logits = torch.zeros((2, dec_in.size(1), vocab.vocab_size), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        logits[:, :, x_center] = 5.0
        logits[:, :, h1] = 4.0

    # Row 0 alone (gt exits center + gt has 0 local holds) MUST incur strong excess penalties
    loss0, aux0 = compute_v4_training_loss(
        logits[:1], dec_in[:1], labels[:1], None, 0.0, x_cfg, x_tbl, arc_cfg, arc_tbl,
        other_onset_mask=other_mask[:1],
    )
    assert aux0["center_repeat_loss"].item() > 0.5
    assert aux0["local_hold_excess_loss"].item() > 0.5
    loss0.backward()
    assert logits.grad is not None and logits.grad[0].abs().sum().item() > 0

    # Row 1 alone (gt stays at center 100%, gt has 50% holds -> center_repeat_loss MUST be 0!)
    logits1 = logits[1:2].detach().clone().requires_grad_(True)
    _, aux1 = compute_v4_training_loss(
        logits1, dec_in[1:2], labels[1:2], None, 0.0, x_cfg, x_tbl, arc_cfg, arc_tbl,
        other_onset_mask=other_mask[1:2],
    )
    assert aux1["center_repeat_loss"].item() == pytest.approx(0.0, abs=1e-6)


def test_sustain_guard_blocks_sub_sixteenth_forced_local_hold():
    vocab = WindowVocab()
    tb = ConstraintVocabTables(vocab)
    # Two planned holds start at tick 4 -> local hold started at tick 0 would be forced closed at tick 3 (< 6t)
    p = SongSustainPlan.build(
        [("h0", "hold", 4, 48), ("h1", "hold", 4, 60)],
        bpm_at=lambda t: 150.0, original_onsets=[0], corrections=[0],
        song_id="s", grid_sig="g", constant=10.0, num_ticks=96,
    )
    st = WindowConstraintState(tb, GRID_150, 0, 1, is_last_window=True, sustain_plan=p)
    st.step(vocab.bar_id)
    st.step(tb.pos_to_tid[0])
    mask = st.get_allowed_mask(1000)
    # Local HOLD_START must be blocked (< 6t horizon), while TAP remains legal
    assert not any(mask[tid] for tid in tb.hold_start_lane_to_tid.values())
    assert any(mask[tid] for tid in tb.tap_lane_to_tid.values())


def test_p3_dataset_context_mixing_preserves_target_and_perturbs_context(tmp_path: Path):
    vocab = WindowVocab()
    wcfg = WindowConfig(
        window_bars=2, history_bars=1, ctx_left_bars=1, ctx_right_bars=1,
        max_dec_len=512, rhythm_conditioned=True, sustain_conditioned=True,
    )
    num_bars = 6
    n_ticks = num_bars * 96
    # Build minimal valid tokens: 6 bars, bar 2..3 has a tap at POS_0
    toks = [vocab.bos_id, vocab.constant_to_token_id(10.0)]
    for b in range(num_bars):
        toks.append(vocab.bar_id)
        if b == 2:
            toks.extend([vocab.token_to_id["POS_0"], vocab.token_to_id["TAP_1"]])
    toks.append(vocab.eos_id)
    const_tid, bar_slices, carry = split_tokens_by_bars(np.asarray(toks, dtype=np.int32), vocab)

    feat_path = tmp_path / "toy_2.safetensors"
    save_file(
        {
            "acoustic": np.zeros((n_ticks, 100), dtype=np.float32),
            "mert": np.zeros((n_ticks // 2, 768), dtype=np.float32),
            "meta": np.zeros((n_ticks, 8), dtype=np.float32),
        },
        str(feat_path),
    )

    sustain_dir = tmp_path / "sustain"
    pred_dir = tmp_path / "pred"
    sustain_dir.mkdir()
    pred_dir.mkdir()
    # Oracle plan: only tap at bar 2 pos 0 (tick 192)
    gt_plan = SongSustainPlan.build(
        [], bpm_at=lambda t: 150.0, original_onsets=[192], corrections=[192],
        song_id="toy", grid_sig="g", constant=10.0, num_ticks=n_ticks,
    )
    gt_plan.save(sustain_dir / "toy_2.plan.json")
    (sustain_dir / "toy_2.labels.json").write_text(json.dumps({"chains": [], "holds": [], "arcs": []}), encoding="utf-8")

    # Pred plan: puts a planned Arc in LEFT context (bar 1: ticks 96..144) and RIGHT context (bar 4: ticks 384..432),
    # PLUS a conflicting Arc inside target bar 2 (ticks 192..240) that MUST NOT leak into target ticks!
    pred_plan = SongSustainPlan.build(
        [("pa0", "arc", 96, 144), ("pa1", "arc", 192, 240), ("pa2", "arc", 384, 432)],
        bpm_at=lambda t: 150.0, original_onsets=[192], corrections=[],
        song_id="toy", grid_sig="g", constant=10.0, num_ticks=n_ticks,
    )
    pred_plan.save(pred_dir / "toy_2.plan.json")

    ch = ChartItem(
        chart_key="toy_2", song_id="toy", diff_class=2, diff_name="Future", split="train",
        chart_constant=10.0, bpm_base=150.0, num_bars=num_bars, tick_shift=0, audio_offset=0,
        audio_duration_sec=10.0, audio_path=None, feature_path=feat_path,
        grid_segments=[{"start_ms": 0.0, "bpm": 150.0, "start_beat": 0.0}],
        const_tid=const_tid, bar_slices=bar_slices, carry_before_bar=carry,
    )
    aug = AugmentationConfig(
        mirror_prob=0.0, random_bar_jitter=False, audio_noise_std=0.0,
        feature_drop_prob=0.0, time_mask_num=0, standalone_empty_carry_prob=0.0,
        p3_ctx_pred_prob=1.0, p3_raw_onset_noise_std=0.0, p3_raw_onset_drop_prob=0.0, p3_raw_onset_fp_prob=0.0,
    )
    ds = ArcaeaWindowDataset(
        [ch], vocab=vocab, wcfg=wcfg, training=True, aug_cfg=aug,
        sustain_dir=sustain_dir, pred_sustain_dir=pred_dir,
    )
    # Window index 1 corresponds to start_bar=2 (left ctx=bar 1, target=bars 2..3, right ctx=bar 4)
    item = ds[1]
    sf = item["sustain_plan"]
    # Left ctx (bar 1, ticks 0..95) MUST reflect pred_plan's pa0 (S_arc at 0, A_arc on 0..47)
    assert sf[0, 0] == 1.0 and sf[:48, 2].sum() == 48.0
    # Right ctx (bar 4, ticks 288..383) MUST reflect pred_plan's pa2 (S_arc at 288)
    assert sf[288, 0] == 1.0 and sf[288:336, 2].sum() == 48.0
    # Target window (bars 2..3, ticks 96..287) MUST stay 100% Oracle (no pa1 leak, exact other_onset at 96!)
    assert sf[96:288, 0].sum() == 0.0 and sf[96:288, 2].sum() == 0.0
    assert sf[96, 7] == 1.0 and item["rhythm_plan"][96, 0] == 1.0


def test_v4_generate_full_chart_tokens_rolling_carry_and_dual_seed():
    """End-to-end V4 rolling across 2 windows with cross-boundary Arc+Hold carry & independent placement seeds."""
    torch.manual_seed(0)
    vocab = WindowVocab()
    wcfg = WindowConfig(
        window_bars=2, history_bars=1, ctx_left_bars=1, ctx_right_bars=1,
        max_dec_len=512, rhythm_conditioned=True, sustain_conditioned=True,
    )
    model = ShirabeModel(_tiny_v4_cfg(vocab, wcfg)).eval()

    num_bars = 4
    n_ticks = num_bars * 96
    # Planned Arc [144, 240) crosses window boundary bar 2 (tick 192); planned Hold [24, 72) in win 0
    s_plan = SongSustainPlan.build(
        [("ph0", "hold", 24, 72), ("pa0", "arc", 144, 240)],
        bpm_at=lambda t: 150.0,
        original_onsets=[0, 96, 288, 336],
        corrections=[0, 96, 288, 336],
        song_id="e2e", grid_sig="g", constant=10.0, num_ticks=n_ticks,
    )
    dur_ms = num_bars * 4 * 60000.0 / 150.0
    song_r = SongRhythmPlan(
        GRID_150, 0, 0, dur_ms, np.zeros(n_ticks, dtype=bool), np.ones(n_ticks, dtype=bool), 10.0
    ).with_sustains(s_plan)

    ac = np.zeros((n_ticks, 100), dtype=np.float32)
    me = np.zeros((n_ticks // 2, 768), dtype=np.float32)
    mt = np.zeros((n_ticks, 8), dtype=np.float32)
    raw_sc = np.full(n_ticks, 0.25, dtype=np.float32)
    dcfg = DecodingConstraintsConfig(max_y=MAX_PLAYABLE_Y, max_hands=2, min_chart_ms=0, max_chart_ms=round(dur_ms))

    outputs = []
    for c_seed in (42, 123):
        toks, stats = generate_full_chart_tokens(
            model=model, vocab=vocab, wcfg=wcfg,
            acoustic_full=ac, mert_full=me, meta_full=mt,
            grid=GRID_150, num_bars=num_bars, chart_constant=10.0,
            device=torch.device("cpu"), tick_shift=0, fallback_bpm=150.0,
            max_new_tokens=256, temperature=1.0, top_p=0.95, amp_dtype=None,
            seed=c_seed, constraints=dcfg, song_plan=song_r,
            guidance=RhythmGuidanceConfig(lock_onsets=True),
            sustain_plan=s_plan, raw_onset_scores=raw_sc,
        )
        assert stats["exact_bar_windows"] == 2 and stats["total_windows"] == 2
        bindings = stats["sustain_bindings"]
        assert bindings is not None and set(bindings) == {"ph0", "pa0"}
        diag = decode_tokens_with_diagnostics(toks, vocab, GRID_150, tick_shift=0, audio_offset=0)
        assert not diag.has_integrity_failure
        chart, _ = postprocess_pseudo_three_hands(
            diag.chart, GRID_150, PseudoThreeHandPostprocessConfig(),
            sustain_plan=s_plan, bindings=bindings, tick_shift=0,
        )
        check_sustains(chart, GRID_150, s_plan, bindings, tick_shift=0)
        aff = clean_chart_to_aff(chart, GRID_150, max_chart_ms=round(dur_ms))
        rep = validate_aff(parse_aff_text(serialize_aff(aff)), check_cross_timing=True, max_y=MAX_PLAYABLE_Y)
        assert rep.error_count == 0 and rep.three_hand_events == 0
        outputs.append(toks)
    assert outputs[0] != outputs[1]


def test_arc_density_ignores_collinear_timing_split_prefix():
    """Splitting a legal 4-seg/500ms straight arc across a main timing() boundary must not trip ArcDensityFault,
    while an actual bend at the timing boundary still triggers ArcDensityFault."""
    from shirabe.aff_parser import AffChart, ArcEvent, TimingEvent

    # 4 straight segments in 500ms (120 BPM = 6 ticks / 125ms each), with 4th segment straddling timing @ 450ms
    timings = [TimingEvent(0, 120.0, 4.0, 0), TimingEvent(450, 200.0, 4.0, 0)]
    base_arcs = [
        ArcEvent(0, 125, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", False, "false"),
        ArcEvent(125, 250, 0.5, 0.0, "s", 1.0, 1.0, 0, "none", False, "false"),
        ArcEvent(250, 375, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", False, "false"),
    ]
    # Collinear split of [375..500] (0.50 -> 0.00) at timing 450: xm = 0.50 - 0.50 * 75/125 = 0.20
    collinear = base_arcs + [
        ArcEvent(375, 450, 0.5, 0.20, "s", 1.0, 1.0, 0, "none", False, "false"),
        ArcEvent(450, 500, 0.20, 0.0, "s", 1.0, 1.0, 0, "none", False, "false"),
    ]
    rep_ok = validate_aff(AffChart(audio_offset=0, timings=timings, arcs=collinear), max_y=MAX_PLAYABLE_Y)
    assert rep_ok.counts.get("ArcDensityFault", 0) == 0

    # Real bend at 450 (0.5 -> 0.0 -> 0.5) adds a 5th non-snap move in 500ms -> must trigger ArcDensityFault!
    bent = base_arcs + [
        ArcEvent(375, 450, 0.5, 0.0, "s", 1.0, 1.0, 0, "none", False, "false"),
        ArcEvent(450, 500, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", False, "false"),
    ]
    rep_bad = validate_aff(AffChart(audio_offset=0, timings=timings, arcs=bent), max_y=MAX_PLAYABLE_Y)
    assert rep_bad.counts.get("ArcDensityFault", 0) >= 1


def test_long_song_planner_chunking_partition_and_sampling():
    """Verify phrase-aligned chunking on long songs (> max_single_pass_bars) produces valid seam-safe plans."""
    from shirabe.sustain_planner import (
        PlannerSamplingConfig,
        SustainPlannerConfig,
        SustainPlannerModel,
        _plan_song_bar_chunks,
        sample_sustain_plan,
    )

    # 1. Songs <= 144 bars stay single-pass; long songs split into phrase-aligned ~96-bar chunks with +-8b ctx
    assert _plan_song_bar_chunks(120) == [(0, 120, 0, 120)]
    assert _plan_song_bar_chunks(144) == [(0, 144, 0, 144)]
    c198 = _plan_song_bar_chunks(198)
    assert c198 == [(0, 96, 0, 104), (96, 198, 88, 198)]
    c356 = _plan_song_bar_chunks(356)
    assert c356 == [
        (0, 88, 0, 96),
        (88, 176, 80, 184),
        (176, 264, 168, 272),
        (264, 356, 256, 356),
    ]
    # Disabled when max_single_pass_bars == 0
    assert _plan_song_bar_chunks(356, max_single_pass_bars=0) == [(0, 356, 0, 356)]

    # 2. End-to-end tiny planner sampling across 2 chunks (num_bars=32, max_single_pass_bars=20, target=16, ctx=4)
    torch.manual_seed(7)
    pcfg = SustainPlannerConfig(
        d_model=24, nhead=2, dim_feedforward=48,
        local_enc_layers=1, global_enc_layers=1, dec_layers=1, refine_layers=1,
        conv_kernel=5, local_attn_window=64, dropout=0.0,
    )
    model = SustainPlannerModel(pcfg).eval()
    num_bars = 32
    n = num_bars * 96
    ac = np.zeros((n, 100), dtype=np.float32)
    me = np.zeros((n // 2, 768), dtype=np.float32)
    mt = np.zeros((n, 8), dtype=np.float32)
    r8 = np.zeros((n, 8), dtype=np.float32)
    ra = np.ones(n, dtype=bool)
    orig = np.zeros(n, dtype=bool)
    orig[::24] = True

    scfg = PlannerSamplingConfig(
        seed=42, max_events=6, stop_bias=-2.0,
        max_single_pass_bars=20, chunk_target_bars=16, chunk_ctx_bars=4,
    )
    plan, diag = sample_sustain_plan(
        model,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=orig,
        constant=10.0, grid=GRID_150, tick_shift=0, song_id="long_test", grid_sig="g",
        sampling_cfg=scfg, device="cpu",
    )
    assert diag["num_chunks"] == 2
    assert diag["chunk_bars"] == [[0, 16], [16, 32]]
    # Every event is strictly within [0, n) and never crosses the chunk seam 16*96=1536
    seam = 16 * 96
    for e in plan.events:
        assert 0 <= e.start_tick < e.end_tick < n
        assert not (e.start_tick < seam < e.end_tick)
    # Deterministic replay
    plan2, _ = sample_sustain_plan(
        model,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=orig,
        constant=10.0, grid=GRID_150, tick_shift=0, song_id="long_test", grid_sig="g",
        sampling_cfg=scfg, device="cpu",
    )
    assert plan.events == plan2.events and plan.other_onsets == plan2.other_onsets
