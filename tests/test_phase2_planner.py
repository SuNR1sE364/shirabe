"""Planner Phase 2 unit & integration tests (Sustain Planner V1, FSM, refinement, tail flex)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from shirabe.beat_grid import BeatGrid, BeatSegment
from shirabe.cleaner import CleanArcSegment, CleanChart, CleanTap
from shirabe.constrained_decoding import ConstraintVocabTables, WindowConstraintState
from shirabe.dataset import WindowVocab
from shirabe.pattern_metrics import analyze_sustains
from shirabe.rhythm_plan import align_rhythm_raw_to_grid
from shirabe.sustain_check import check_sustains
from shirabe.sustain_plan import PlannedSustain, SongSustainPlan
from shirabe.sustain_planner import (
    KIND_ARC,
    KIND_HOLD,
    PlannerLossConfig,
    PlannerSamplingConfig,
    SustainDecodingFSM,
    SustainPlannerConfig,
    SustainPlannerModel,
    build_teacher_forcing_targets,
    compute_bpm_and_hold_min_ticks,
    compute_planner_loss,
    duration_ticks_to_bucket,
    evaluate_plan_against_gt,
    match_sustain_intervals,
    refine_other_onsets_from_probs,
    refine_plan_onsets,
    sample_sustain_plan,
)
from shirabe.tokenizer import clean_chart_to_aff
from shirabe.cli.train_sustain_planner import (
    LengthBucketBatchSampler,
    PlannerChartMeta,
    collate_planner_batch,
    compute_chart_sampling_weights,
)

GRID_150 = BeatGrid([BeatSegment(0, 150.0, 0.0)])
GRID_260 = BeatGrid([BeatSegment(0, 260.0, 0.0)])


def _make_plan(intervals=(), other=(), invalid=(), bpm=150.0, n=384):
    return SongSustainPlan.build(
        intervals,
        bpm_at=lambda t: bpm,
        original_onsets=other,
        corrections=other,
        song_id="toy",
        grid_sig="sig",
        constant=10.0,
        num_ticks=n,
        invalid=invalid,
    )


def _tiny_cfg(*, arc_only: bool = False, enable_decoder: bool = True) -> SustainPlannerConfig:
    return SustainPlannerConfig(
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        local_enc_layers=2,
        global_enc_layers=1,
        dec_layers=2,
        refine_layers=2,
        conv_kernel=7,
        local_attn_window=32,  # small window to actively test shifted-window boundary
        dropout=0.0,
        arc_only=arc_only,
        enable_decoder=enable_decoder,
    )


def _dummy_song_item(
    plan: SongSustainPlan,
    grid: BeatGrid,
    *,
    arc_only: bool = False,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    n = plan.num_ticks
    _, _, hold_min = compute_bpm_and_hold_min_ticks(grid, n, 0)
    targets = build_teacher_forcing_targets(plan, hold_min, arc_only=arc_only)
    orig_hard = np.zeros(n, dtype=bool)
    for t in plan.other_onsets:
        orig_hard[t] = True
    return {
        "chart_key": f"toy_{seed}",
        "chart_constant": 10.0,
        "num_ticks": n,
        "num_events": len(targets["ev_start"]),
        "acoustic": rng.normal(0.0, 0.1, (n, 100)).astype(np.float32),
        "mert": rng.normal(0.0, 0.1, (n // 2, 768)).astype(np.float32),
        "meta": np.zeros((n, 8), dtype=np.float32),
        "rhythm_8ch": rng.uniform(0.0, 1.0, (n, 8)).astype(np.float32),
        "rhythm_avail": np.ones(n, dtype=bool),
        "orig_hard": orig_hard,
        **targets,
    }


@pytest.mark.parametrize("arc_only", [False, True])
def test_start_mask_matches_legal_kinds_across_gaps_and_bpm_changes(arc_only):
    ticks = np.arange(384)
    valid = (ticks < 178) | (ticks >= 204)
    hold_min = np.where(ticks < 100, 36, 72)
    fsm = SustainDecodingFSM(len(ticks), hold_min, valid, arc_only=arc_only)
    for event in (None, (12, KIND_ARC, 78), (12, KIND_ARC, 96), (215, KIND_ARC, 300)):
        if event:
            fsm.step(*event)
        expected = np.array([any(fsm.legal_kinds(int(t))) for t in ticks])
        np.testing.assert_array_equal(fsm.legal_start_mask()[:-1], expected)
        np.testing.assert_array_equal(fsm.legal_start_mask(275)[:-1], expected & (ticks < 275))


def test_fsm_canonical_order_capacity_thresholds_and_empty():
    # Standard BPM < 255: Hold >= 36t, Arc >= 48t
    hold_min = np.full(192, 36, dtype=np.int64)
    fsm = SustainDecodingFSM(192, hold_min)
    s_mask = fsm.legal_start_mask()
    assert s_mask[192]  # STOP legal on step 0 (empty plan)
    assert s_mask[155]  # 155 + 36 = 191 < 192 -> Hold fits
    assert not s_mask[156]  # 156 + 36 = 192 -> out of bounds, no legal end

    # Commit Hold at [24, 72)
    assert fsm.legal_end_bounds(24, KIND_HOLD) == (60, 191)
    assert fsm.legal_end_bounds(24, KIND_ARC) == (72, 191)
    fsm.step(24, KIND_HOLD, 72)

    # Canonical order: after Hold at 24, Arc at 24 is forbidden; Hold at 24 requires end >= 72
    assert fsm.legal_kinds(24) == (False, True)
    assert fsm.legal_end_bounds(24, KIND_HOLD) == (72, 191)
    with pytest.raises(ValueError):
        fsm.step(24, KIND_ARC, 96)
    with pytest.raises(ValueError):
        fsm.step(24, KIND_HOLD, 60)

    # Second simultaneous Hold [24, 96) fills both hands
    fsm.step(24, KIND_HOLD, 96)
    s_mask2 = fsm.legal_start_mask()
    assert not s_mask2[:72].any()  # Must wait until earliest release at 72
    assert s_mask2[72]  # Same-tick handoff at 72 is legal!
    fsm.step(72, KIND_ARC, 120)
    assert len(fsm.events) == 3

    # High BPM >= 255: Hold requires >= 72t, Arc still 48t
    hold_min_fast = np.full(192, 72, dtype=np.int64)
    fsm_fast = SustainDecodingFSM(192, hold_min_fast)
    assert fsm_fast.legal_end_bounds(120, KIND_ARC) == (168, 191)
    assert fsm_fast.legal_end_bounds(120, KIND_HOLD) is None  # 120 + 72 = 192 >= 192

    # arc_only forbids all Holds
    fsm_arc = SustainDecodingFSM(192, hold_min, arc_only=True)
    assert fsm_arc.legal_kinds(0) == (True, False)
    assert not fsm_arc.legal_start_mask()[144]  # 144 + 48 = 192 out of bounds
    assert fsm_arc.legal_start_mask()[143]


def test_invalid_gap_loss_masking_and_teacher_forcing():
    # Two valid events separated by a multi-finger gap [144, 192), plus a tail gap [336, 384)
    p = _make_plan(
        [("a0", "arc", 24, 96), ("h1", "hold", 216, 264)],
        other=(48, 228),
        invalid=((144, 192), (336, 384)),
        n=384,
    )
    _, _, hold_min = compute_bpm_and_hold_min_ticks(GRID_150, 384, 0)
    t = build_teacher_forcing_targets(p, hold_min, arc_only=False)
    m2 = build_teacher_forcing_targets(p, hold_min, arc_only=False, train_decoder=False)
    assert m2["ev_start"].size == 0
    assert m2["start_legal_mask"].shape == (1, 385)
    for key in ("valid_mask", "occ_total", "bdy_e_hold", "plan_refine_core", "refine_mask", "refine_target"):
        np.testing.assert_array_equal(m2[key], t[key])

    # Step 0 (a0 at 24): no gap between 0 and 24 -> valid start loss, candidates stop before 144 (including STOP)
    assert t["start_loss_valid"][0]
    assert t["start_legal_mask"][0, 24]
    assert not t["start_legal_mask"][0, 144:].any()
    assert not t["end_legal_mask"][0, 144:].any()
    assert t["end_legal_mask"][0, 96]

    # Step 1 (h1 at 216): crossed gap [144, 192) -> start_loss_valid MUST be False!
    assert not t["start_loss_valid"][1]
    # Yet h1 itself is inside valid span [192, 336), so end_legal_mask covers [252, 335]
    assert t["end_legal_mask"][1, 264] and not t["end_legal_mask"][1, 336:].any()

    # Step 2 (STOP): tail gap [336, 384) lies after h1 -> STOP loss MUST be masked!
    assert not t["start_loss_valid"][2]

    # Refine mask excludes invalid regions and ticks outside closed spans
    assert not t["refine_mask"][144:192].any()
    assert not t["refine_mask"][336:384].any()
    assert t["refine_mask"][48] and t["refine_target"][48] == 1.0
    assert t["refine_mask"][228] and t["refine_target"][228] == 1.0

    # Duration bucket check: 1.5 beats = 36t -> bucket 0; 2.0 beats = 48t -> bucket 1; 24 beats -> bucket 8
    assert duration_ticks_to_bucket(36) == 0
    assert duration_ticks_to_bucket(48) == 1
    assert duration_ticks_to_bucket(24 * 24) == 8


def test_multiscale_model_m2_to_m3_warmstart_and_collate():
    torch.manual_seed(0)
    # Mix a 2-bar empty plan and a 5-bar multi-event plan in the same batch!
    p_empty = _make_plan((), other=(12, 48), n=192)
    p_full = _make_plan(
        [("a0", "arc", 24, 120), ("h0", "hold", 24, 72), ("h1", "hold", 120, 192)],
        other=(84, 144, 300),
        n=480,
    )
    items = [_dummy_song_item(p_empty, GRID_150, seed=1), _dummy_song_item(p_full, GRID_150, seed=2)]
    batch = collate_planner_batch(items)
    assert batch["stop_token_index"] == 480
    # Song 0 (empty, nt=192) STOP target is remapped to 480 and legal mask at column 480 is True
    assert batch["start_target"][0, 0].item() == 480
    assert batch["start_legal_mask"][0, 0, 480].item() is True
    assert not batch["start_legal_mask"][0, 0, 192:480].any()

    # Stage M2 training step
    m2_cfg = _tiny_cfg(arc_only=False, enable_decoder=False)
    m2 = SustainPlannerModel(m2_cfg)
    loss_cfg = PlannerLossConfig()
    loss_m2, aux_m2 = compute_planner_loss(m2, batch, loss_cfg, train_decoder=False)
    assert torch.isfinite(loss_m2) and aux_m2["start_loss"] == 0.0
    loss_m2.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m2.encoder.parameters())

    # Warm-start M3 from M2 checkpoint
    m2_ckpt = {"model": m2.state_dict(), "model_config": m2_cfg.to_dict()}
    m3_cfg = _tiny_cfg(arc_only=False, enable_decoder=True)
    m3 = SustainPlannerModel(m3_cfg)
    info = m3.load_weights_from_checkpoint(m2_ckpt, allow_missing_decoder=True)
    assert info["loaded_from_enable_decoder"] is False and info["missing_decoder_keys"] > 0

    # Refusing mismatched arc_only warm-start (zero silent fallback)
    m3_arc = SustainPlannerModel(_tiny_cfg(arc_only=True, enable_decoder=True))
    with pytest.raises(ValueError, match="arc_only"):
        m3_arc.load_weights_from_checkpoint(m2_ckpt, allow_missing_decoder=True)

    # Stage M3 joint forward + backward (includes empty song and multi-event song)
    loss_m3, aux_m3 = compute_planner_loss(m3, batch, loss_cfg, train_decoder=True)
    assert torch.isfinite(loss_m3) and aux_m3["start_loss"] > 0 and aux_m3["end_loss"] > 0
    loss_m3.backward()
    assert m3.decoder is not None
    assert m3.decoder.stop_key.grad is not None and torch.isfinite(m3.decoder.stop_key.grad).all()


def test_onset_refinement_rules_and_single_hand_fast_run():
    # At 200 BPM, 6 ticks (1/16th) = 75 ms -> 3 consecutive 16th notes in a single-sustain span
    # form a single-hand fast 3-run (dt1=75ms <= 90ms, dt2=75ms <= 90ms).
    grid_200 = BeatGrid([BeatSegment(0, 200.0, 0.0)])
    n = 192
    ms_int, _, _ = compute_bpm_and_hold_min_ticks(grid_200, n, 0)
    events = (
        PlannedSustain("a0", "arc", 0, 96, 0),    # [0, 96) solo arc on [0, 48), double occ on [48, 96)
        PlannedSustain("h0", "hold", 48, 96, 1),  # overlaps [48, 96) -> A(t) == 2
    )
    orig_hard = np.zeros(n, dtype=bool)
    orig_hard[[60, 120, 150]] = True  # 60 is inside double occ; 120 & 150 are outside plan spans

    probs = np.zeros(n, dtype=np.float32)
    # Fast 3-run inside solo arc [0, 48): ticks 12 (0.95), 18 (0.60), 24 (0.90) -> must drop tick 18!
    probs[12] = 0.95
    probs[18] = 0.60
    probs[24] = 0.90
    # Near-duplicate inside solo arc: ticks 36 (0.85) and 37 (0.70, 12.5ms apart) -> must drop tick 37!
    probs[36] = 0.85
    probs[37] = 0.70
    # High probability inside double_occ [48, 96) -> deterministically ignored!
    probs[60] = 0.99
    probs[72] = 0.99

    final_other, audit = refine_other_onsets_from_probs(probs, orig_hard, events, ms_int, threshold=0.5)
    assert 120 in final_other and 150 in final_other  # outside plan spans untouched
    assert 60 not in final_other and 72 not in final_other  # double occ forced 0
    assert 60 in audit["suppressed_double_occ"]
    assert 12 in final_other and 24 in final_other and 18 not in final_other
    assert 18 in audit["suppressed_fast_run"]
    assert 36 in final_other and 37 not in final_other
    assert 37 in audit["suppressed_too_near"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("variant", ["v1", "S1", "S2", "S3"])
def test_planner_graph_replays_chunked_events_and_preserves_rng(monkeypatch, variant):
    torch.manual_seed(1337)
    rng = np.random.default_rng(12)
    n = 32 * 96
    model = SustainPlannerModel(replace(_tiny_cfg(), variant=variant, echo_feat_dim=14)).cuda().eval()
    meta = np.zeros((n, 8), dtype=np.float32)
    meta[:, 6] = 1
    inputs = dict(
        acoustic=rng.standard_normal((n, 100), dtype=np.float32),
        mert=rng.standard_normal((n // 2, 768), dtype=np.float32), meta=meta,
        rhythm_8ch=rng.random((n, 8), dtype=np.float32), rhythm_avail=np.ones(n, dtype=bool),
        orig_hard=np.arange(n) % 24 == 0, constant=10.0, grid=GRID_150, tick_shift=0,
        song_id="chunked", grid_sig="test", device="cuda",
        sampling_cfg=PlannerSamplingConfig(seed=72, stop_bias=-40, max_events=12,
                                          max_single_pass_bars=24, chunk_target_bars=16, chunk_ctx_bars=1),
    )
    monkeypatch.setenv("SHIRABE_CUDA_GRAPHS", "0")
    expected, _ = sample_sustain_plan(model, **inputs)
    assert len(expected.events) >= 2
    monkeypatch.setenv("SHIRABE_CUDA_GRAPHS", "1")
    actual, _ = sample_sustain_plan(model, **inputs)
    assert actual == expected


def test_sample_sustain_plan_determinism_and_valid_contract():
    torch.manual_seed(123)
    n = 288
    ac = np.random.default_rng(0).normal(0.0, 0.2, (n, 100)).astype(np.float32)
    me = np.random.default_rng(1).normal(0.0, 0.2, (n // 2, 768)).astype(np.float32)
    mt = np.zeros((n, 8), dtype=np.float32)
    r8 = np.random.default_rng(2).uniform(0.0, 1.0, (n, 8)).astype(np.float32)
    ra = np.ones(n, dtype=bool)
    oh = np.zeros(n, dtype=bool)
    oh[::24] = True

    model_joint = SustainPlannerModel(_tiny_cfg(arc_only=False, enable_decoder=True)).eval()
    scfg = PlannerSamplingConfig(seed=77, greedy=False, max_events=8)
    p1, _ = sample_sustain_plan(
        model_joint,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=oh,
        constant=10.2, grid=GRID_260, tick_shift=0, song_id="fast_song", grid_sig="g1",
        sampling_cfg=scfg, device="cpu",
    )
    p2, _ = sample_sustain_plan(
        model_joint,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=oh,
        constant=10.2, grid=GRID_260, tick_shift=0, song_id="fast_song", grid_sig="g1",
        sampling_cfg=scfg, device="cpu",
    )
    assert p1 == p2  # Exact deterministic reproducibility with same plan seed
    for e in p1.events:
        if e.kind == "hold":
            assert e.end_tick - e.start_tick >= 72  # BPM=260 >= 255 threshold enforced by FSM

    # Arc-only model never emits any Hold
    model_arc = SustainPlannerModel(_tiny_cfg(arc_only=True, enable_decoder=True)).eval()
    p_arc, _ = sample_sustain_plan(
        model_arc,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=oh,
        constant=10.0, grid=GRID_150, tick_shift=0, song_id="arc_song", grid_sig="g2",
        sampling_cfg=PlannerSamplingConfig(seed=99, greedy=False, max_events=6), device="cpu",
    )
    assert all(e.kind == "arc" for e in p_arc.events)

    # P1 refinement preserves exact intervals while refining only in-span other_onsets
    gt_plan = _make_plan([("a0", "arc", 24, 120)], other=(48, 200), n=n)
    p1_ref, _ = refine_plan_onsets(
        model_joint,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=oh,
        constant=10.0, grid=GRID_150, tick_shift=0, base_plan=gt_plan, threshold=0.5, device="cpu",
    )
    assert p1_ref.events == gt_plan.events
    # Outside span [24, 120]: oh[::24] ticks like 0, 144, 168, 192, 216, 240, 264 must remain untouched
    for t_out in (0, 144, 168, 192, 216, 240, 264):
        assert t_out in p1_ref.other_onsets


def test_interval_matching_and_evaluation_metrics():
    gt = _make_plan([("a0", "arc", 24, 120), ("h0", "hold", 144, 180)], other=(48, 240), n=288)
    pred = _make_plan([("pa0", "arc", 25, 121), ("ph0", "hold", 144, 180)], other=(48, 240), n=288)
    m = match_sustain_intervals(pred.events, gt.events)
    assert m["exact_hits"] == 1 and m["tol2_hits"] == 2 and m["tol2_f1"] == pytest.approx(1.0)
    assert m["pred_hold_1p5_count"] == 1 and m["gt_hold_1p5_count"] == 1

    orig_hard = np.zeros(288, dtype=bool)
    orig_hard[[48, 240]] = True
    ev = evaluate_plan_against_gt(pred, gt, orig_hard)
    assert ev["outside_rhythm_diff"] == 0
    assert not ev["gt_is_empty"] and not ev["pred_is_empty"]
    assert ev["refine_by_region"]["solo_arc"]["tp"] == 1


def test_tier_sampling_weights_and_length_bucket_sampler():
    charts = []
    specs = [("s1", 10.0), ("s2", 10.4), ("s3", 11.2), ("s4", 9.3), ("s5", 7.0)]
    for i, (sid, c) in enumerate(specs):
        charts.append(
            PlannerChartMeta(
                chart_key=f"{sid}_2", song_id=sid, diff_class=2, split="train",
                chart_constant=c, num_bars=60 + i * 50, tick_shift=0, audio_offset=0,
                grid_sig="g", grid_segments=[], feature_path=None, plan_path=None, rhythm_cache_path=None,  # type: ignore[arg-type]
            )
        )
    tiers = [
        {"name": "t1", "min": 9.7, "max": 10.6, "ratio": 0.55},
        {"name": "t2", "min": 10.6001, "max": 20.0, "ratio": 0.20},
        {"name": "t3", "min": 9.0, "max": 9.6999, "ratio": 0.15},
        {"name": "t4", "min": 0.0, "max": 8.9999, "ratio": 0.10},
    ]
    w, report = compute_chart_sampling_weights(charts, tier_ratios=tiers, max_song_weight_ratio=0.0)
    assert w[0] + w[1] == pytest.approx(0.55)
    assert w[2] == pytest.approx(0.20)
    assert w[3] == pytest.approx(0.15)
    assert w[4] == pytest.approx(0.10)
    assert report["mode"] == "tier_ratios"

    sampler = LengthBucketBatchSampler([c.num_bars for c in charts], batch_size=4, max_batch_bars=320, shuffle=False)
    batches = list(sampler)
    for b in batches:
        max_len = max(charts[i].num_bars for i in b)
        assert max_len * len(b) <= 320 or len(b) == 1


def test_align_rhythm_raw_to_grid_matches_cache_convention():
    raw = {
        "scores": np.full((300, 8), 0.35, dtype=np.float32),
        "heads": ("onset", "tap", "arctap", "hold", "arc", "chord", "hold_end", "arc_end"),
        "peak_indices": np.array([0, 40, 80], dtype=np.int64),
        "constant": 10.0,
        "threshold": 0.5,
        "density_scale": 1.0,
    }
    aligned, avail, hard, phase, song_plan = align_rhythm_raw_to_grid(
        raw, GRID_150, 0, 2, tick_shift=0, duration_ms=3000.0
    )
    assert aligned.shape == (192, 8) and avail.shape == (192,) and hard.shape == (192,)
    assert np.allclose(aligned[avail], 0.35)
    assert song_plan.probabilities is not None and np.array_equal(song_plan.probabilities, aligned)
    assert hard[0] and hard[24] and hard[48]


def test_phase2_edge_bug1_negative_ms_starts_masked():
    """Bug #1: tick_shift > 0 yields negative ms ticks; sample_sustain_plan must mask them from FSM."""
    torch.manual_seed(7)
    n = 288
    tick_shift = 96
    grid = BeatGrid([BeatSegment(0, 180.0, 0.0)])
    ms_int, _, _ = compute_bpm_and_hold_min_ticks(grid, n, tick_shift)
    assert (ms_int[:tick_shift] < 0).all() and ms_int[tick_shift] == 0

    ac = np.zeros((n, 100), dtype=np.float32)
    me = np.zeros((n // 2, 768), dtype=np.float32)
    mt = np.zeros((n, 8), dtype=np.float32)
    r8 = np.full((n, 8), 0.2, dtype=np.float32)
    ra = np.ones(n, dtype=bool)
    oh = np.zeros(n, dtype=bool)
    oh[tick_shift::24] = True

    model = SustainPlannerModel(_tiny_cfg(arc_only=False, enable_decoder=True)).eval()
    plan, _ = sample_sustain_plan(
        model,
        acoustic=ac, mert=me, meta=mt, rhythm_8ch=r8, rhythm_avail=ra, orig_hard=oh,
        constant=10.0, grid=grid, tick_shift=tick_shift, song_id="shift_song", grid_sig="g",
        min_chart_ms=0,
        sampling_cfg=PlannerSamplingConfig(seed=11, stop_bias=-5.0, max_events=6),
        device="cpu",
    )
    assert len(plan.events) > 0
    assert all(ms_int[e.start_tick] >= 0 for e in plan.events)
    assert all(ms_int[t] >= 0 for t in plan.other_onsets)


def test_phase2_edge_bug2_cross_bpm_jump_hold_min_ticks():
    """Bug #2: Hold crossing an upward BPM transition (200 -> 400 BPM) must not downgrade to 1-Combo."""
    from shirabe.arc_combo import export_hold, hold_points

    # Beat 0..0.5 (12 ticks) at 200 BPM = 150 ms; beat >= 0.5 at 400 BPM (150 ms/beat)
    grid = BeatGrid([BeatSegment(0.0, 200.0, 0.0), BeatSegment(150.0, 400.0, 0.5)])
    n = 192
    ms_int, _, hold_min = compute_bpm_and_hold_min_ticks(grid, n, 0)
    # Naive 36t ends at 150 + 150 = 300 ms < 3 * I(200) = 450 ms -> 1-Combo downgrade!
    s36, e36, b36 = export_hold(int(ms_int[0]), int(ms_int[36]), grid)
    assert len(hold_points(s36, e36, b36)) == 1
    # Exact cross-BPM minimum is 60t (12t @ 200 BPM + 48t @ 400 BPM = 450 ms -> 2 Combo)
    assert hold_min[0] == 60
    s60, e60, b60 = export_hold(int(ms_int[0]), int(ms_int[60]), grid)
    assert len(hold_points(s60, e60, b60)) >= 2
    s59, e59, b59 = export_hold(int(ms_int[0]), int(ms_int[59]), grid)
    assert len(hold_points(s59, e59, b59)) == 1

    fsm = SustainDecodingFSM(n, hold_min)
    assert fsm.legal_end_bounds(0, KIND_HOLD) == (60, 191)


def test_phase2_edge_bug3_non_injective_sv_ms_roundtrip():
    """Bug #3: Ultra-high-BPM SV (< 1 ms/tick) has non-injective ms->tick; check_sustains compares in ms."""
    grid_sv = BeatGrid([BeatSegment(0.0, 4000.0, 0.0)])  # 0.625 ms/tick
    ms = lambda t: round(grid_sv.beat_to_ms(t / 24.0))
    tick = lambda m: round(grid_sv.ms_to_beat(m) * 24.0)
    # Find a tick whose ms->tick roundtrip collides with a neighbor
    colliding = next(t for t in range(1, 96) if tick(ms(t)) != t)
    p = SongSustainPlan.build(
        [], bpm_at=lambda t: 4000.0, original_onsets=[colliding], corrections=[colliding],
        song_id="sv", grid_sig="g", constant=10.0, num_ticks=96,
    )
    chart_ok = CleanChart(0, taps=[CleanTap(ms(colliding), 1)])
    check_sustains(chart_ok, grid_sv, p, {})

    chart_bad = CleanChart(0, taps=[CleanTap(ms(colliding) + 5, 1)])
    with pytest.raises(ValueError, match="Plan mismatch"):
        check_sustains(chart_bad, grid_sv, p, {})

    # Also verify analyze_sustains arc_exact / arc_binding on a colliding SV start tick
    p_arc = SongSustainPlan.build(
        [("pa0", "arc", colliding, colliding + 48)], bpm_at=lambda t: 4000.0,
        song_id="sv", grid_sig="g", constant=10.0, num_ticks=192,
    )
    mid_ms = ms(colliding + 24)
    c_arc = CleanChart(
        0,
        arc_segments=[
            CleanArcSegment(ms(colliding), mid_ms, 0.0, 1.0, 0.5, 1.0, "s", 0),
            CleanArcSegment(mid_ms, ms(colliding + 48), 0.5, 1.0, 0.0, 1.0, "s", 0),
        ],
    )
    aff_sv = clean_chart_to_aff(c_arc, grid_sv)
    met_sv = analyze_sustains(aff_sv, grid_sv, plan=p_arc, bindings={"pa0": 0})
    assert met_sv["arc_exact"] == 1.0 and met_sv["arc_binding"] == 1.0


def test_phase2_edge_bug4_short_tail_window_feature_alignment():
    """Bug #4: Short final window (< 16 bars) extends right context so PlanBatch tensors stay 480 frames."""
    from shirabe.rhythm_conditioning import PlanBatch
    from shirabe.rhythm_plan import SongRhythmPlan

    num_bars = 24
    n = num_bars * 96
    p = _make_plan([("a0", "arc", 16 * 96, 16 * 96 + 96)], other=(17 * 96,), bpm=150.0, n=n)
    raw_hard = np.zeros(n, dtype=bool)
    raw_hard[16 * 96] = True
    song_r = SongRhythmPlan(
        GRID_150, 0, 0, num_bars * 4 * 60000.0 / 150.0, raw_hard, np.ones(n, dtype=bool), 10.0
    ).with_sustains(p)

    cur_bar, win_bars, window_bars, ctx_l, ctx_r = 16, 8, 16, 2, 2
    right_ctx = ctx_r + (window_bars - win_bars)
    view = song_r.window(cur_bar, win_bars, ctx_l, right_ctx)
    sfeat = p.window_features(cur_bar, win_bars, ctx_l, right_ctx)
    pb = PlanBatch.from_views([view], [True], torch.device("cpu"), sustain_plans=[sfeat])
    assert view.plan.num_bars == win_bars
    assert pb.rhythm_plan.shape[1] == (ctx_l + window_bars + ctx_r) * 96
    assert pb.sustain_plan is not None and pb.sustain_plan.shape[1] == (ctx_l + window_bars + ctx_r) * 96


def test_phase2_edge_bug5_needs_mid_move_after_bar_and_0ms_snap_connect_guard():
    """Bug #5A/5B: needs_mid_move blocks skipping to e_max after BAR; ARC_MOVE blocks 0ms ConnectArcs merge."""
    vocab = WindowVocab()
    tb = ConstraintVocabTables(vocab)

    # 5A: BPM=280 48t planned Arc crossing bar 0 -> bar 1: [88, 136), e_max = bar 1 pos 40
    grid_280 = BeatGrid([BeatSegment(0.0, 280.0, 0.0)])
    p_fast = SongSustainPlan.build(
        [("pa0", "arc", 88, 136)], bpm_at=lambda t: 280.0,
        song_id="fast", grid_sig="g", constant=10.0, num_ticks=192,
    )
    st = WindowConstraintState(tb, grid_280, 0, 2, is_last_window=True, sustain_plan=p_fast)
    assert st.sustain is not None and "pa0" in st.sustain.needs_mid_move
    for tok in ("BAR", "POS_88", "ARC_START_0", "X_12", "Y_24", "BAR"):
        tid = vocab.token_to_id[tok]
        assert st.get_allowed_mask(1000)[tid], tok
        st.step(tid)
    # Just after BAR (at_pos=False): jumping straight to POS_40 (e_max) MUST be forbidden; POS_39 allowed
    m_bar = st.get_allowed_mask(1000)
    assert not m_bar[tb.pos_to_tid[40]]
    assert m_bar[tb.pos_to_tid[39]]
    st.step(tb.pos_to_tid[39])
    # At e_max - 1 (POS_39) with no interior move yet, ARC_MOVE_0 MUST be mandatory
    assert np.flatnonzero(st.get_allowed_mask(1000)).tolist() == [tb.arc_move_color_to_tid[0]]

    # 5B: Same-color back-to-back arcs at tick 48; 0ms head snap must NOT land on previous chain tail
    p_handoff = SongSustainPlan.build(
        [("pa0", "arc", 0, 48), ("pa1", "arc", 48, 96)], bpm_at=lambda t: 180.0,
        song_id="handoff", grid_sig="g", constant=10.0, num_ticks=192,
    )
    grid_180 = BeatGrid([BeatSegment(0.0, 180.0, 0.0)])
    st2 = WindowConstraintState(tb, grid_180, 0, 2, is_last_window=True, sustain_plan=p_handoff)
    # Finish pa0 at tick 48 at (X_12=0.00, Y_24=1.00)
    for tok in ("BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "POS_48", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24", "ARC_END_0"):
        tid = vocab.token_to_id[tok]
        assert st2.get_allowed_mask(1000)[tid], tok
        st2.step(tid)
    # Start pa1 at tick 48 at (X_12=0.00, Y_23=0.95); Y_24=1.00 must be blocked for ARC_START_0
    st2.step(vocab.token_to_id["ARC_START_0"])
    st2.step(vocab.token_to_id["X_12"])
    assert not st2.get_allowed_mask(1000)[vocab.token_to_id["Y_24"]]
    st2.step(vocab.token_to_id["Y_23"])
    # Now do a 0ms head snap at tick 48 to X_12 (0.00) or X_14 (0.08, |dx|<0.1): Y_24 (1.00) MUST be blocked!
    st2.step(vocab.token_to_id["ARC_MOVE_0"])
    st2.step(vocab.token_to_id["EASE_s"])
    st2.step(vocab.token_to_id["X_14"])  # x=0.08, |0.08 - 0.00| < 0.1
    m_snap_y = st2.get_allowed_mask(1000)
    assert not m_snap_y[vocab.token_to_id["Y_24"]]
    assert m_snap_y[vocab.token_to_id["Y_22"]]
