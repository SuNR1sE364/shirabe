import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from shirabe.anti_snowball import AntiSnowballConfig, AntiSnowballTracker
from shirabe.constrained_decoding import ConstraintVocabTables, WindowConstraintState
from shirabe.dataset import WindowVocab, compute_causal_struct_labels, mask_invalid_tick_labels
import numpy as np

from shirabe.model import ShirabeModel, build_mirror_tok_lut
from shirabe.rhythm_guided_decoding import RhythmGuidedWindowState, RhythmGuidanceConfig
from shirabe.rhythm_plan import PlannedOnset, WindowRhythmPlan
from test_rhythm_guided import _const_grid
from test_whole_song import _make_tiny_ws_inputs, _tiny_model_cfg


def test_height_temperature_and_history():
    tb = ConstraintVocabTables(WindowVocab())
    cfg = AntiSnowballConfig.decoupled_place_calibration(place_temp=0.9)
    tracker = AntiSnowballTracker(tb, cfg)
    raw = torch.linspace(-1, 1, tb.vocab_size)
    low, high = tb.y_bin_to_tid[[0, -1]]

    def adjusted(expect="ARCTAP_Y"):
        result = raw.clone()
        tracker.apply_to_row(result, SimpleNamespace(expect=expect, finished=False))
        return result

    bar = [tb.bar_id, tb.arctap_id, tb.x_bin_to_tid[5], low]
    for _ in range(2):
        for tid in bar:
            tracker.step(tid)
        assert torch.equal(adjusted(), raw)
        assert not torch.equal(adjusted("ARC_START_Y"), raw)
    tracker.step(tb.bar_id)
    result = adjusted()
    assert (result[low] - result[high]).item() == pytest.approx(
        (raw[low] - raw[high]).item() - 0.45
    )
    assert torch.allclose((raw / 0.8).logsumexp(0), (result / 0.8).logsumexp(0))
    tracker = AntiSnowballTracker(tb, cfg, start_bar=2, history_bar_tokens=[bar, bar])
    tracker.step(tb.bar_id)
    assert torch.equal(adjusted(), result)
    tracker.step(tb.bar_id)
    assert torch.equal(adjusted(), raw)


def test_variable_tempo_grid_fusion():
    import numpy as np

    from shirabe.beat_grid import BeatGrid, BeatSegment
    from shirabe.rhythm_plan import align_rhythm_raw_to_grid, fuse_grid_onsets

    grid = BeatGrid([BeatSegment(0, 120, 0), BeatSegment(32000, 150, 64)])
    raw = {
        "scores": np.zeros((3400, 8), np.float32),
        "peak_indices": np.array([], dtype=int),
        "threshold": 0.7,
        "density_scale": 1.0,
        "constant": 10.0,
    }
    raw["scores"][[50, 3240], 0] = [0.68, 0.88]
    r8, available, hard, _, _ = align_rhythm_raw_to_grid(raw, grid, 0, 17)
    assert r8[24, 0] == pytest.approx(0.68)
    sim = np.zeros((17, 17), np.float32)
    ssm = SimpleNamespace(
        S_p4=sim,
        S1=sim,
        invalid_source_bars=np.zeros(17, bool),
        bar_energy=np.zeros(17),
    )
    hard[::12] = True
    hard[24] = False
    hard[16 * 96 + 24] = True
    p, h = fuse_grid_onsets(r8, available, hard, 0.7, ssm)
    assert np.array_equal(p, r8) and np.array_equal(h, hard)
    sim[0, 16] = sim[16, 0] = 0.8
    r8[48, 0] = 0.99
    p, h = fuse_grid_onsets(r8, available, hard, 0.7, ssm)
    assert h[24] and p[24, 0] == pytest.approx(0.78)
    assert p[48, 0] == r8[48, 0] and p[16 * 96 + 48, 0] == 0
    assert np.array_equal(p[96:-96], r8[96:-96])
    assert np.array_equal(p[:, 1:], r8[:, 1:])
    assert abs(h.sum() - hard.sum()) < 0.01 * hard.sum()
    ssm.bar_energy[16] = 3
    assert np.array_equal(fuse_grid_onsets(r8, available, hard, 0.7, ssm)[0], r8)


def test_planner_ultra_high_bpm_min_sustain_ms():
    from shirabe.beat_grid import BeatGrid, BeatSegment
    from shirabe.sustain_planner import (
        KIND_ARC, SustainDecodingFSM, compute_arc_min_ticks, compute_bpm_and_hold_min_ticks,
    )

    n = 1920
    for bpm, expected_hold in ((200, 36), (300, 72)):
        ms, _, hold = compute_bpm_and_hold_min_ticks(BeatGrid([BeatSegment(0, bpm, 0)]), n)
        assert np.all(compute_arc_min_ticks(ms) == 48)
        assert np.all(hold == expected_hold)

    ms, _, hold = compute_bpm_and_hold_min_ticks(BeatGrid([BeatSegment(0, 7680, 0)]), n)
    arc = compute_arc_min_ticks(ms)
    for spans in (arc, hold):
        ends = np.arange(n) + spans
        valid = ends < n
        assert np.all(ms[ends[valid]] - ms[valid] >= 150)
        assert np.all(ms[np.minimum(ends, n) - 1] - ms < 150)

    fsm = SustainDecodingFSM(n, hold, arc_only=True, arc_min_ticks=arc)
    # 48 ticks span 15.625 ms, so rounded endpoints can differ by 15 or 16 ms.
    start = 2
    mask = fsm.legal_end_mask(start, KIND_ARC)
    assert ms[start + 48] - ms[start] == 15 and not mask[start + 48]
    end = start + arc[start]
    assert ms[end] - ms[start] == 150 and mask[end] and not mask[end - 1]
    assert not fsm.legal_start_mask()[n - 100]


def test_planner_block_calibration_and_echo():
    from shirabe.sustain_planner import block_excess_loss, early_start_loss, echo_ce

    n = 16 * 96
    logits = torch.zeros(1, n + 1, 3, requires_grad=True)
    valid = torch.ones(1, n + 1, dtype=torch.bool)
    truth = torch.full_like(valid, 2, dtype=torch.long)
    truth[0, -1] = 0
    loss = block_excess_loss(logits, truth, valid, torch.tensor([10.7]))
    assert loss.item() == pytest.approx(2 / (n + 1))
    loss.backward()
    assert not logits.grad[0, :n].any()
    valid[0, -1] = False
    assert block_excess_loss(logits, truth, valid, torch.tensor([10.7])) == 0
    sim = torch.eye(17)[None]
    sim[0, 0, 16] = 0.45
    sim[0, 16, 0] = 0.45
    # Strictly causal: bar 16 has past source bar 0 (boosted), bar 0 and STOP (17*96) are not boosted.
    value = echo_ce(
        torch.tensor([1.0, 2.0, 1.0]),
        {"s_p4": sim},
        (torch.zeros(3, dtype=torch.long),),
        torch.tensor([0, 16 * 96, 17 * 96]),
        0.5,
    )
    assert value.item() == pytest.approx(5 / 3.5)
    # Early start penalty: uniform over 4 ticks with target=2 => early mass = 0.5 => squared = 0.25.
    s_logits = torch.zeros(2, 4, requires_grad=True)
    es = early_start_loss(
        s_logits,
        torch.tensor([2, 0]),
        (torch.tensor([0, 1]),),
        torch.tensor([10.7, 9.0]),
    )
    assert es.item() == pytest.approx((2.0 * 0.25 + 1.0 * 0.0) / 3.0)
    es.backward()
    assert s_logits.grad[0, :2].sum().item() > 0
    assert s_logits.grad[0, 2:].sum().item() < 0


def test_subtract_committed_echo_equivalence():
    from shirabe.sustain_planner import (
        KIND_ARC,
        PlannerHistory,
        SustainPlannerConfig,
        SustainPlannerModel,
    )

    torch.manual_seed(0)
    cfg = SustainPlannerConfig(
        variant="S2",
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        local_enc_layers=1,
        global_enc_layers=1,
        dec_layers=1,
        refine_layers=1,
        dropout=0.0,
        subtract_committed_echo=True,
    )
    model = SustainPlannerModel(cfg).eval()
    with torch.no_grad():
        model.decoder.ref_start.weight.fill_(0.5)
    bars = 18
    T = bars * 96
    sim = torch.zeros(1, bars, bars)
    sim[0, 17, 1] = 0.85
    # Past bar 1 has 1 arc at tick 96+24; bar 17 commits 1 arc at tick 17*96+24.
    plan_tf = torch.zeros(1, T, 5)
    plan_tf[0, 96 + 24, 0] = 1.0
    plan_tf[0, 17 * 96 + 24, 0] = 1.0
    h_dec = torch.ones(1, 2, 64)
    k_start = torch.randn(1, T + 1, 64)
    prev_start = torch.tensor([[-1, 17 * 96 + 24]])
    prev_kind = torch.tensor([[-1, KIND_ARC]])

    hist_tf = PlannerHistory(sim, plan_tf)
    model.train()
    out_train = model.decoder.start_logits(h_dec, k_start, prev_start, hist_tf, prev_kind=prev_kind)
    model.eval()
    out_eval = model.decoder.start_logits(h_dec, k_start, prev_start, hist_tf, prev_kind=prev_kind)

    plan_step = torch.zeros(1, T, 5)
    plan_step[0, 96 + 24, 0] = 1.0
    plan_step[0, 17 * 96 + 24, 0] = 1.0
    hist_step = PlannerHistory(sim, plan_step)
    out_step = model.decoder.start_logits_step(h_dec[:, 1:2], k_start, 17 * 96 + 24, hist_step)

    # On legal ticks >= prev_start (17*96+24), train, eval, and single-step must match exactly.
    t0 = 17 * 96 + 24
    assert torch.allclose(out_train[:, 1, t0:], out_eval[:, 1, t0:], atol=1e-4)
    assert torch.allclose(out_eval[:, 1, t0:], out_step[:, 0, t0:], atol=1e-4)
    # Committed echo subtraction must reduce logit at t0 compared to an un-committed tick.
    plan_empty = torch.zeros(1, T, 5)
    plan_empty[0, 96 + 24, 0] = 1.0
    out_uncommitted = model.decoder.start_logits_step(
        h_dec[:, 1:2], k_start, 17 * 96 + 24, PlannerHistory(sim, plan_empty)
    )
    assert out_step[0, 0, t0].item() < out_uncommitted[0, 0, t0].item() - 0.1


def _struct_model(head=False):
    return ShirabeModel(replace(
        _tiny_model_cfg(), vocab_size=357, enable_struct_tokens=True,
        enable_local_echo=True, echo_min_lag_bars=16,
        enable_struct_head=head,
    )).eval()


def test_struct_warm_start_and_mirror():
    old = WindowVocab()
    v = WindowVocab(include_struct_tokens=True)
    assert v.id_to_token[:350] == old.id_to_token
    assert v.struct_index_to_id == tuple(range(350, 357))
    assert v.target_allowed_mask[350:].all()
    assert torch.equal(build_mirror_tok_lut(v)[350:], torch.arange(350, 357))
    source = ShirabeModel(_tiny_model_cfg())
    ckpt = dict(model=source.state_dict(), model_config=source.cfg.to_dict(), vocab_tokens=old.id_to_token)
    model = _struct_model()
    model.load_v1_into_v1_1(ckpt, v.id_to_token)
    assert model.lm_head.weight is model.tok_emb.weight
    for name, value in ckpt["model"].items():
        assert torch.equal(model.state_dict()[name][:len(value)], value)
    assert model.tok_emb.weight[350:].count_nonzero(dim=1).all()
    with pytest.raises(ValueError):
        model.load_v1_into_v1_1(dict(ckpt, vocab_tokens=old.id_to_token[::-1]), v.id_to_token)
    for bad in ({"extra": torch.zeros(1)}, {"tok_emb.weight": torch.zeros(1)}):
        with pytest.raises(ValueError):
            model.load_v1_into_v1_1(dict(ckpt, model={**ckpt["model"], **bad}), v.id_to_token)
    with torch.no_grad():
        model.dec_layers[2].alpha_loc_dir.fill_(1)
    with pytest.raises(ValueError):
        model.load_v1_into_v1_1(ckpt, v.id_to_token)
    hot = dict(model=model.state_dict(), model_config=model.cfg.to_dict(), vocab_tokens=v.id_to_token)
    target = _struct_model()
    target.load_v1_into_v1_1(hot, v.id_to_token)
    assert all(torch.equal(vv, target.state_dict()[k]) for k, vv in hot["model"].items())


@torch.no_grad()
@pytest.mark.parametrize("size", [350, 357])
def test_struct_head_warm_start(size):
    v = WindowVocab(include_struct_tokens=True)
    source = _struct_model() if size == 357 else ShirabeModel(_tiny_model_cfg()).eval()
    cfg = source.cfg.to_dict()
    del cfg["enable_struct_head"]
    ckpt = dict(model=source.state_dict(), model_config=cfg, vocab_tokens=v.id_to_token[:size])
    model = _struct_model(head=True)
    info = model.load_v1_into_v1_1(ckpt, v.id_to_token)
    assert info["new_tokens"] == 357 - size
    assert model.lm_head.weight is model.tok_emb.weight
    assert torch.equal(model.tok_emb.weight[:size], source.tok_emb.weight)
    assert model.struct_head[0].weight.count_nonzero()
    assert not model.struct_head[2].weight.any() and not model.struct_head[2].bias.any()
    if size == 350:
        rows = model.tok_emb.weight[350:]
        norm = source.tok_emb.weight[v.bar_id].norm()
        torch.testing.assert_close(rows @ rows.T, torch.eye(7) * norm.square(), atol=1e-7, rtol=1e-5)
    else:
        assert len(info["new_keys"]) == 6
        inp = _make_tiny_ws_inputs(num_bars=3)
        ids = torch.tensor([[v.bar_id, 350, v.bar_id, 351]])
        args = [inp[k] for k in ("acoustic", "mert", "meta", "enc_region_ids", "enc_padding_mask", "const_ids")]
        def run(m):
            return m.decode(ids, torch.ones_like(ids), m.encode(*args, plan=inp["plan"]))[0]
        assert torch.equal(run(source), run(model))
        model.struct_head[2].bias.fill_(1.)
        hot = dict(ckpt, model=model.state_dict(), model_config=model.cfg.to_dict())
        target = _struct_model(head=True)
        assert not target.load_v1_into_v1_1(hot, v.id_to_token)["new_keys"]
        assert torch.equal(run(model), run(target))
        with pytest.raises(ValueError):
            source.load_v1_into_v1_1(hot, v.id_to_token)
        model.struct_head[2].bias.zero_()

    state = ckpt["model"].copy()
    del state["dec_norm.weight"]
    for bad in (state, {**state, "unknown": torch.zeros(1)},
                {**ckpt["model"], "struct_head.0.weight": model.struct_head[0].weight},
                {**ckpt["model"], "dec_norm.weight": torch.ones(1)}):
        with pytest.raises(ValueError):
            model.load_v1_into_v1_1(dict(ckpt, model=bad), v.id_to_token)
    for param, value in ((model.struct_head[2].weight, 1), (model.struct_head[2].bias, 1),
                         (model.struct_head[0].weight, 0)):
        saved = param.clone()
        param.fill_(value)
        with pytest.raises(ValueError, match="initialization"):
            model.load_v1_into_v1_1(ckpt, v.id_to_token)
        param.copy_(saved)


@torch.no_grad()
def test_struct_head_causal_features_and_logits():
    model = _struct_model(head=True)
    model.struct_head[2].weight.normal_()
    data = _make_tiny_ws_inputs(num_bars=20, batch_size=2)
    plan = data["plan"]
    args = [data[k] for k in ("acoustic", "mert", "meta", "enc_region_ids", "enc_padding_mask", "const_ids")]
    plan.s_max_src.fill_(1)
    plan.s_max_src[0, 0, 0] = plan.s_max_src[0, 16, 16] = 0
    plan.s1_sharp[:, 17] = torch.arange(20) / 20
    plan.sp4_sharp[:, 17] = torch.arange(20) / 40
    plan.sp4_sharp[:, 17, :2] = torch.tensor([.9, .35])
    ctx = model.encode(*args, plan=plan)
    feats = ctx.struct_bar_feats
    assert feats.shape == (2, 20, 22)
    assert not feats[:, 0, :12].any() and not feats[0, :17, 8:11].any()
    torch.testing.assert_close(feats[0, 17, :12], torch.tensor(
        [0, .75, .65, .45, 0, .375, .325, .225, .05, .35, 1., 17/19]))
    assert feats[1, 17, 9].item() == pytest.approx(.9)
    for mode in ("off", "zero"):
        zero = model.encode(*args, plan=plan, ablate_ssm=mode).struct_bar_feats
        assert not zero[..., :11].any() and not zero[..., 12:].any()
        assert torch.equal(zero[..., 11], feats[..., 11])
    assert not model.encode(*args, plan=replace(plan, bar_macro_summary=None)).struct_bar_feats[..., 12:].any()
    with pytest.raises(ValueError, match="sp4_sharp"):
        model.encode(*args, plan=replace(plan, sp4_sharp=plan.sp4_sharp[:, :-1]))

    changed = copy.deepcopy(plan)
    for matrix in (changed.s1_sharp, changed.sp4_sharp, changed.s_max_src):
        matrix[:, 18:, :] = 0
        matrix[:, :, 18:] = 0
    changed.bar_macro_summary[:, 18:] += 10
    altered = model.encode(*args, plan=changed).struct_bar_feats
    assert torch.equal(feats[:, :18], altered[:, :18])
    # Hold the bidirectional audio backbone fixed to isolate the nonzero STRUCT residual.
    ids = torch.tensor([[data["vocab"].bar_id, 350] * 20] * 2)
    seg = torch.ones_like(ids)
    before = model.decode(ids, seg, ctx)[0]
    after = model.decode(ids, seg, replace(ctx, struct_bar_feats=altered))[0]
    assert torch.equal(before[..., :350], after[..., :350])
    assert torch.equal(before[:, :36], after[:, :36])
    assert not torch.equal(before[:, 36:, 350:], after[:, 36:, 350:])


def test_struct_causality_invalid_and_mirror():
    v = WindowVocab(include_struct_tokens=True)
    bar = [v.bar_id]
    for pos in (0, 24, 48):
        bar.extend([v.token_to_id[f"POS_{pos}"], v.token_to_id["TAP_1"]])
    bars = [bar, v.tokenizer.mirror_token_ids(bar), bar]
    sim = np.ones((3, 3))
    labels = compute_causal_struct_labels(bars, v, sim)
    assert labels[1] == v.struct_loc_ids[1]
    assert compute_causal_struct_labels(bars[:2] + [[v.bar_id]], v, sim)[:2] == labels[:2]
    assert compute_causal_struct_labels(bars, v, sim, [(4, 5)])[:2] == [v.struct_new_id]*2
    masked = mask_invalid_tick_labels(np.array([v.bar_id]), np.ones(1), np.array([350]), v, 0, [(4, 5)])
    assert masked[0] == -100


@pytest.mark.parametrize("lag", [1, 2, 4, 8])
def test_struct_loop(lag):
    tb = ConstraintVocabTables(WindowVocab(include_struct_tokens=True))
    st = WindowConstraintState(tb, _const_grid(), 0, 2*lag+1)
    for b in range(2*lag+1):
        st.step(tb.bar_id)
        assert st.expect == "NEED_STRUCT"
        mask = st.get_allowed_mask(100)
        assert mask[tb.struct_new_id] and mask[tb.struct_echo_far_id] == (b >= 16)
        assert mask[tb.struct_loc_ids[lag]] == (lag <= b < 2*lag)
        st.step(tb.struct_loc_ids[lag] if lag <= b < 2*lag else tb.struct_new_id)
        assert st.expect == "READY"


@pytest.mark.parametrize("bars", [2, 180])
def test_struct_budget(bars):
    tb = ConstraintVocabTables(WindowVocab(include_struct_tokens=True))
    st = WindowConstraintState(tb, _const_grid(), 0, bars)
    zeros = np.zeros((bars, 96), dtype=np.float32)
    plan = WindowRhythmPlan(start_bar=0, num_bars=bars, constant=10, threshold=.7, density_scale=1,
                            phase_shift_ms=0, onsets=(PlannedOnset(0, 0, 0, 0, 0, .95, .7, .4, .8, .2, .85),),
                            hold_end_grid=zeros, arc_end_grid=zeros)
    guided = RhythmGuidedWindowState(st, plan, RhythmGuidanceConfig(lock_onsets=True))
    seq = [tb.bar_id, tb.struct_new_id, tb.vocab.token_to_id["POS_0"], tb.vocab.token_to_id["TAP_1"]]
    seq += [tb.bar_id, tb.struct_new_id]*(bars-1) + [tb.eos_id]
    with pytest.raises(ValueError):
        guided.get_allowed_mask(len(seq)-1)
    for i, tid in enumerate(seq):
        assert guided.get_allowed_mask(len(seq)-i)[tid]
        guided.step(tid)


@pytest.mark.parametrize("head", [False, True])
@torch.no_grad()
def test_struct_dual_echo_kv(head):
    model = _struct_model(head)
    if head:
        model.struct_head[2].weight.normal_(std=.1)
    model.set_reference_fp32(True)
    for layer in model.dec_layers[2:]:
        for name in ("alpha_dir", "alpha_mir", "alpha_loc_dir", "alpha_loc_mir"):
            getattr(layer, name).fill_(.5)
    inp = _make_tiny_ws_inputs(num_bars=24)
    inp["plan"].ssm_3ch.fill_(.8)
    inp["plan"].s_max_src.fill_(.8)
    ctx = model.encode(inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"],
                       inp["enc_padding_mask"], inp["const_ids"], plan=inp["plan"])
    v = WindowVocab(include_struct_tokens=True)
    ids = torch.tensor([[t for b in range(24) for t in
                         (v.bar_id, 350 + max(0, b-17), v.token_to_id["POS_0"], v.token_to_id["TAP_1"])]])
    seg = torch.ones_like(ids)
    full = model.decode(ids, seg, ctx)[0]
    assert torch.isfinite(full).all()
    off = model.decode(ids, seg, replace(ctx, disable_local_echo=True))[0]
    torch.testing.assert_close(full[:, :74], off[:, :74], atol=0, rtol=0)
    assert not torch.allclose(full[:, 74:76], off[:, 74:76])
    for layer in model.dec_layers[2:]:
        layer.alpha_dir.zero_()
        layer.alpha_mir.zero_()
    far_off = model.decode(ids, seg, ctx)[0]
    torch.testing.assert_close(full[:, :89], far_off[:, :89], atol=0, rtol=0)
    assert not torch.allclose(full[:, 90:92], far_off[:, 90:92])
    for layer in model.dec_layers[2:]:
        layer.alpha_dir.fill_(.5)
        layer.alpha_mir.fill_(.5)
    cache = model.allocate_static_kv_cache(1, ids.size(1)+4, ctx, dtype=torch.float32)
    for i in range(ids.size(1)):
        step, cache = model.decode(ids[:, i:i+1], seg[:, i:i+1], ctx, past_key_values=cache,
                                   cache_pos=i, use_cache=True)
        torch.testing.assert_close(step, full[:, i:i+1], atol=1e-4, rtol=0)
    before = cache.k_echo_loc_bufs[2].clone()
    valid = torch.ones(1, ids.size(1)+4, dtype=torch.bool)
    n = model.evict_kv_cache(cache, valid, 23, 0, target_keep=32, keep_recent_bars=2)
    assert n < ids.size(1) and cache.cur_struct.item() == 6
    assert torch.equal(cache.k_echo_loc_bufs[2][:, :, n-4:n], before[:, :, 92:96])
    chunk_cache = copy.deepcopy(cache, {id(ctx): ctx})
    extra = ids[:, -2:]
    chunk, _ = model.decode(extra, seg[:, -2:], ctx, past_key_values=chunk_cache, cache_pos=n, use_cache=True)
    for i in range(2):
        step, cache = model.decode(extra[:, i:i+1], seg[:, :1], ctx, past_key_values=cache,
                                   cache_pos=n+i, use_cache=True)
        torch.testing.assert_close(step, chunk[:, i:i+1], atol=1e-4, rtol=0)
    assert torch.isfinite(step).all() and cache.cur_struct.item() == 6
    assert cache.k_echo_loc_bufs[2].shape == cache.k_echo_bufs[2].shape


def test_struct_forced_mask_and_causal_far():
    v = WindowVocab(include_struct_tokens=True)
    tb = ConstraintVocabTables(v)
    st = WindowConstraintState(tb, _const_grid(), 0, 1, force_struct_id=v.struct_echo_var_id)
    st.step(v.bar_id)
    assert np.flatnonzero(st.get_allowed_mask(2)).tolist() == [v.struct_echo_var_id]
    with pytest.raises(ValueError):
        st.get_allowed_mask(1)
    bar = [v.bar_id]
    for pos in (0, 24, 48):
        bar.extend([v.token_to_id[f"POS_{pos}"], v.token_to_id["TAP_1"]])
    bar.extend([v.token_to_id["POS_72"], v.token_to_id["TAP_1"]])
    bars = [bar] + [[v.bar_id]] * 15 + [bar]
    s = np.ones((17, 17))
    assert compute_causal_struct_labels(bars, v, s)[-1] == v.struct_echo_far_id
    assert compute_causal_struct_labels(bars, v, s, [(0, 1)])[-1] == v.struct_new_id
    bars[-1] = bar.copy()
    bars[-1][4] = v.token_to_id["TAP_2"]
    bars[-1][6] = v.token_to_id["TAP_2"]
    assert compute_causal_struct_labels(bars, v, s)[-1] == v.struct_echo_var_id


def _phase2_stream(pattern):
    v = WindowVocab(include_struct_tokens=True)
    ids = [v.bar_id, v.struct_new_id]
    events = []
    for j, kind in enumerate(pattern):
        ids.append(v.token_to_id[f"POS_{5*j}"])
        events.append(len(ids))
        if kind in "ASD":
            ids.extend([v.token_to_id["ARCTAP"], v.token_to_id["X_17"], v.token_to_id["Y_16"]])
            if kind == "S":
                ids.extend([v.token_to_id["ARCTAP"], v.token_to_id["X_25"], v.token_to_id["Y_16"]])
        if kind not in "AS":
            ids.append(v.token_to_id["TAP_"+("2" if kind == "D" else kind)])
    y = np.array(ids+[v.eos_id])
    return v, np.r_[v.pad_id, y[:-1]], y, events


@pytest.mark.parametrize("pattern,trigger", [("1A2A1", False), ("121", True)])
def test_phase2_timeline(pattern, trigger):
    from shirabe.x_calibration import build_subbar_loop_targets, SUBBAR_GROUP_TAP
    from shirabe.model import build_mirror_tok_lut
    v, dec, y, events = _phase2_stream(pattern)
    lut = build_mirror_tok_lut(v).numpy()
    def targets(d, l):
        return build_subbar_loop_targets(d, np.ones_like(l), l, v)
    a, b = targets(dec, y), targets(lut[dec], lut[y])
    np.testing.assert_array_equal(a["subbar_group"], b["subbar_group"])
    np.testing.assert_array_equal(a["subbar_y_loop"], b["subbar_y_loop"])
    i = events[-1]
    assert (a["subbar_group"][i] == SUBBAR_GROUP_TAP) == trigger
    if trigger:
        assert a["subbar_target_idx"][i] == 0 and b["subbar_target_idx"][i] == 3
        assert a["subbar_y_loop"][i] == 1


@pytest.mark.parametrize("pattern,factor", [("11A21", 1.9), ("1A"*8, 1.45), ("121", 1.), ("1A"*5, 1.)])
def test_phase2_local_weights(pattern, factor):
    from shirabe.dataset import apply_interaction_token_weights
    from shirabe.model import build_mirror_tok_lut
    v, _, y, events = _phase2_stream(pattern)
    def weights(labels):
        return apply_interaction_token_weights(np.ones(len(y)), labels, v, np.zeros(96, bool),
                                               short_sg_weight=1.9, long_sg_weight=1.45, struct_loss_weight=1.5)
    expected = np.ones(len(y))
    expected[1] = 1.5
    for j, i in enumerate(events):
        if pattern[j] == "A":
            expected[i:i+3] = factor
        elif "A" in pattern[max(0,j-1):j+2]:
            expected[i] = factor
    np.testing.assert_array_equal(weights(y), expected)
    np.testing.assert_array_equal(weights(build_mirror_tok_lut(v).numpy()[y]), expected)


def test_phase2_conditional_loss():
    from shirabe import x_calibration as cal
    from shirabe.model import build_mirror_tok_lut
    v, dec, y, events = _phase2_stream("1A2D1S")
    lut = build_mirror_tok_lut(v)
    def mask(d, l, active=None):
        return cal.build_arctap_fast_single_mask(d, np.ones_like(l), l, v, active_sustain_mask=active)
    fast = mask(dec, y)
    np.testing.assert_array_equal(np.flatnonzero(fast), [events[1]+1])
    np.testing.assert_array_equal(mask(lut.numpy()[dec], lut.numpy()[y]), fast)
    assert not mask(dec, y, np.arange(96) == 5).any()
    cfg = cal.XCalibrationConfig(dist_min_count=1, floor_y_excess_weight=2.,
                                 fast_single_dist_weight=1., fast_single_3pt_excess_weight=2.4)
    arc = cal.ArcCalibrationConfig()
    xt = cal.build_x_calibration_tables(v, cfg)
    at = cal.build_arc_calibration_tables(v, arc)
    logits = torch.zeros(1, len(y), v.vocab_size)
    logits[..., v.token_to_id["Y_4"]] = 3.
    logits[..., v.token_to_id["X_24"]] = 4.
    logits.requires_grad_()
    def loss(z, d, l):
        return cal.compute_v4_training_loss(z, torch.tensor(d)[None], torch.tensor(l)[None], None,
            0., cfg, xt, arc, at, tok_bar=torch.zeros(1,len(y),dtype=torch.long), chunk_bars=16,
            arctap_fast_single_mask=torch.tensor(fast)[None])
    total, aux = loss(logits, dec, y)
    mirrored, other = loss(logits[..., lut], lut.numpy()[dec], lut.numpy()[y])
    assert torch.equal(total, mirrored)
    assert aux["arctap_fast_single_count"] == 1
    for k in ("arctap_fast_single_dist_loss", "arctap_fast_single_3pt_excess_loss", "arctap_floor_y_excess_loss"):
        assert aux[k] > 0 and torch.equal(aux[k], other[k])
    aux["arctap_floor_y_excess_loss"].backward()
    assert logits.grad[0, events[1]+2, v.token_to_id["Y_4"]] > 0
    y[y == v.token_to_id["Y_16"]] = v.token_to_id["Y_4"]
    assert loss(logits, dec, y)[1]["arctap_floor_y_excess_loss"] == 0
    with pytest.raises(ValueError):
        loss(logits[:, :-1], dec, y)


def test_phase2_overload():
    from shirabe.dataset import apply_bar_repeat_history_corrupt, CarryState, IGNORE_INDEX, advance_carry_state
    v = WindowVocab(include_struct_tokens=True)
    bars = [np.array([v.bar_id, v.struct_loc_ids[2], v.token_to_id["POS_0"], v.token_to_id[f"TAP_{i}"],
                      v.token_to_id["POS_6"], v.token_to_id[f"TAP_{i}"]]) for i in range(1,5)]
    d = np.concatenate(bars)
    y = np.r_[d[1:], v.eos_id]
    carry = CarryState(active_arcs=((0, v.token_to_id["X_17"], v.token_to_id["Y_16"]),))
    out, labels, roles, legal, other, count = apply_bar_repeat_history_corrupt(
        d, y, y.copy(), np.ones((len(y), 2), bool), np.ones(len(y), bool), prefix_len=0,
        carry_before_bars=[carry]*4, vocab=v, prob=1., mirror_ratio=0.,
        rng=np.random.default_rng(1), bar_repeat_overload_only=True)
    assert count == 1
    for i in (6,12):
        assert out[i] == v.bar_id and out[i+1] == v.struct_loc_ids[1]
        np.testing.assert_array_equal(out[i+2:i+6], bars[0][2:])
        assert (labels[i:i+5] == IGNORE_INDEX).all() and not other[i:i+5].any()
        assert (roles[i:i+6] == IGNORE_INDEX).all() and not legal[i:i+6].any()
    assert advance_carry_state(carry, out[:18], v) == advance_carry_state(carry, d[:18], v) == carry
    assert labels[18] == out[19] == v.struct_new_id
    np.testing.assert_array_equal(out[20:], d[20:])


def test_struct_ce_and_recall():
    from shirabe.cli.train import struct_ce_loss, evaluate_teacher_forcing
    v = WindowVocab(include_struct_tokens=True)
    labels = torch.tensor([[350, 351, 352, 353, 354, 355, 355, 356, -100, v.bar_id]])
    logits = torch.zeros(1, labels.size(1), 357)
    logits[0, torch.arange(8), [350, 352, 352, 350, 354, 355, 356, 356]] = 2.
    logits.requires_grad_()
    weights = torch.arange(1, 8).float()
    loss = struct_ce_loss(logits, labels, weights)
    expected = torch.nn.functional.cross_entropy(logits[0, :8, 350:], labels[0, :8]-350,
                                                 weight=weights, label_smoothing=.02)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert not logits.grad[..., :350].any() and not logits.grad[:, 8:].any()
    assert logits.grad[:, :8, 350:].abs().sum() > 0
    assert struct_ce_loss(logits, torch.full_like(labels, -100), None) == 0
    with pytest.raises(ValueError):
        struct_ce_loss(logits[..., :-1], labels, weights)

    class Fixed(torch.nn.Module):
        cfg = SimpleNamespace(rhythm_conditioned=False)

        def forward(self, **kwargs):
            return logits

    batch = dict.fromkeys(("acoustic", "mert", "meta", "enc_region_ids", "enc_padding_mask",
                           "dec_input_ids", "dec_segment_ids", "const_ids", "labels"), labels)
    metrics = evaluate_teacher_forcing(Fixed(), [batch], v, torch.device("cpu"), None)
    assert metrics["val_acc_struct"] == 5/8
    assert metrics["val_struct_macro_recall"] == pytest.approx(4.5/7)
    assert metrics["val_struct_far_recall"] == .5
    assert metrics["val_struct_loc_recall"] == .75
    assert metrics["val_struct_pred_new"] == 2 and metrics["val_struct_pred_loc_1"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Graph replay")
@pytest.mark.parametrize("amp", [None, torch.float16])
@torch.inference_mode()
def test_struct_head_cuda_graph(amp):
    from shirabe.eval_metrics import _DecodeGraph
    from shirabe.rhythm_conditioning import PlanBatch
    model = _struct_model(head=True).cuda()
    model.struct_head[2].weight.normal_(std=.1)
    data = _make_tiny_ws_inputs(num_bars=6)
    plan = PlanBatch.from_batch(vars(data["plan"]), "cuda")
    ctx = model.encode(*(data[k].cuda() for k in (
        "acoustic", "mert", "meta", "enc_region_ids", "enc_padding_mask", "const_ids")), plan=plan)
    ids = torch.tensor([[t for i in range(6) for t in (data["vocab"].bar_id, 350+i)]], device="cuda")
    seg = torch.ones_like(ids)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    valid[:, :2] = True
    def prefill():
        cache = model.allocate_static_kv_cache(1, ids.size(1), ctx, dtype=amp or torch.float32)
        return model.decode(ids[:, :2], seg[:, :2], ctx, past_key_values=cache, cache_pos=0, use_cache=True)[1]

    with torch.amp.autocast("cuda", dtype=amp, enabled=amp is not None):
        cache = prefill()
        if amp is None:
            full = model.decode(ids, seg, ctx)[0]
        else:
            eager = prefill()
    graph = _DecodeGraph(model, ctx, None, cache, valid, seg[:, :1], amp)
    if amp is not None:
        assert "model.struct_head.2.weight" in graph.weights.casts
    for i in range(2, ids.size(1)):
        valid[:, i] = True
        actual, _ = graph.step(ids[:, i:i+1], torch.full_like(ids[:, :1], i), i)
        if amp is None:
            expected = full[:, i:i+1]
        else:
            with torch.amp.autocast("cuda", dtype=amp):
                expected, eager = model.decode(ids[:, i:i+1], seg[:, i:i+1], ctx, past_key_values=eager,
                                               cache_pos=i, use_cache=True, assume_nonneg_q_bars=True)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)

def test_rhythm_guided_unlocks_planned_sustain_tail_when_arc_density_full():
    from shirabe.rhythm_plan import SongRhythmPlan
    from test_sustain import BeatGrid, BeatSegment, TABLES, arc_density_fault, emit, plan

    # reverenced_flower bar 43, shifted to local ticks.
    grid = BeatGrid([BeatSegment(0, 173, 0)])
    sustains = plan([("pa42", "arc", 0, 54), ("ph43", "hold", 12, 48)], bpm=173)
    base = WindowConstraintState(TABLES, grid, 0, 1, is_last_window=True, sustain_plan=sustains)
    song = SongRhythmPlan(grid, 0, 0, 1400, np.zeros(96, bool), np.ones(96, bool), 10.0)
    st = RhythmGuidedWindowState(base, song.with_sustains(sustains).window(0, 1).plan)
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "POS_12", "HOLD_START_4")
    for pos in (18, 24, 36, 42):
        emit(st, f"POS_{pos}", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24")

    history = base.physics.arc_history[0]
    assert arc_density_fault(history, 48, False, time_ms=round(grid.beat_to_ms(48 / 24)))
    assert not arc_density_fault(history, 54, False, time_ms=round(grid.beat_to_ms(54 / 24)))
    assert st.get_allowed_mask(1000)[TABLES.pos_to_tid[48]]
    emit(st, "POS_48", "HOLD_END_4")


def test_ultra_high_bpm_arc_mid_move_deadline():
    from test_sustain import BeatGrid, BeatSegment, TABLES, SongSustainPlan, emit, CleanChart, CleanArcSegment, check_sustains

    grid = BeatGrid([BeatSegment(99.7, 7680, 0)])
    plan = SongSustainPlan.build(
        [("pa34", "arc", 0, 48)], song_id="fast", grid_sig="sig", num_ticks=96,
        constant=11.0, original_onsets=(), corrections=(), bpm_at=lambda t: 7680.,
    )
    st = WindowConstraintState(TABLES, grid, 0, 1, is_last_window=True, sustain_plan=plan)
    dl = st.sustain.mid_move_deadline["pa34"]
    mid = round(grid.beat_to_ms(dl / 24))
    assert dl < 47 and 100 < mid < 115
    assert round(grid.beat_to_ms(47 / 24)) == round(grid.beat_to_ms(2)) == 115
    emit(st, "BAR", "POS_0", "ARC_START_0", "X_12", "Y_24")
    assert not st.get_allowed_mask(1000)[TABLES.pos_to_tid[47]]
    emit(st, f"POS_{dl}", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24",
         "POS_48", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24", "ARC_END_0", "EOS")
    chart = CleanChart(0, arc_segments=[
        CleanArcSegment(a, b, 0., 1., 0., 1., "s", 0) for a, b in [(100, mid), (mid, 115)]
    ])
    check_sustains(chart, grid, plan, {"pa34": 0})

    with pytest.raises(ValueError, match="No interior millisecond.*pa34"):
        WindowConstraintState(TABLES, BeatGrid([BeatSegment(0, 120000, 0)]),
                              0, 1, is_last_window=True, sustain_plan=plan)


@pytest.mark.parametrize("both", [False, True])
def test_dual_arc_rotation_reconnect_single_and_both(both):
    from test_sustain import GRID, TABLES, CleanChart, CleanArcSegment, clean_chart_to_aff
    from shirabe.validator import dual_arc_rotation_hits

    st = WindowConstraintState(TABLES, GRID, 0, 1, is_last_window=True)
    ids = TABLES.vocab.token_to_id

    def step(*names):
        for name in names:
            st.step(ids[name])

    step("BAR", "POS_0", "ARC_START_0", "X_12", "Y_24", "ARC_START_1", "X_24", "Y_14")
    path = [(12, 24), (12, 4), (36, 4), (36, 24), (24, 24)]
    segments = []
    for i, ((x, y), (u, v)) in enumerate(zip(path, path[1:]), 1):
        step(f"POS_{12*i}", "ARC_MOVE_0", "EASE_s", f"X_{u}", f"Y_{v}",
             "ARC_MOVE_1", "EASE_s", "X_24", "Y_14")
        segments.append(CleanArcSegment(
            250*(i-1), 250*i, TABLES.x_aff_values[x], TABLES.y_aff_values[y],
            TABLES.x_aff_values[u], TABLES.y_aff_values[v], "s", 0,
        ))
    rot = st.physics.dual_arc_rot
    assert np.degrees(rot.max_angle - rot.min_angle) == pytest.approx(315)
    step("ARC_END_0")
    if both:
        step("ARC_END_1")
        assert st.physics.copy().last_dual_arc_end == (1000, 1000, rot)
        step("ARC_START_1", "X_27", "Y_14")
    step("ARC_START_0")
    unrestricted = st._valid_y_bins_for_arc_start(0, None, enforce_rotation=False)
    assert unrestricted[0].any() and unrestricted[20, 8]
    assert not st.get_allowed_mask(1000)[ids["X_0"]]
    step("X_20")
    assert not st.get_allowed_mask(1000)[ids["Y_8"]]
    assert st.get_allowed_mask(1000)[ids["Y_24"]]
    step("Y_24")
    new = st.physics.dual_arc_rot
    assert new.synced_ms == rot.synced_ms == 1000
    assert new.min_angle == rot.min_angle and new.last_angle > rot.last_angle
    red = .62 if both else .5
    segments.extend([
        CleanArcSegment(0, 1000, .5, .5, .5, .5, "s", 1),
        CleanArcSegment(1000, 1250, red, .5, red, .5, "s", 1),
        CleanArcSegment(1000, 1250, .33, 1.0, .33, 1.0, "s", 0),
    ])
    assert not dual_arc_rotation_hits(clean_chart_to_aff(CleanChart(0, arc_segments=segments), GRID))


def test_planner_v25_strict_causality_and_zero_bias():
    from shirabe.sustain_planner import PlannerHistory, PlannerSamplingConfig

    cfg = PlannerSamplingConfig()
    assert cfg.stop_bias == cfg.hold_bias == 0.0
    sim = torch.ones(1, 4, 4)
    plan = torch.zeros(1, 384, 5)
    plan[:, 96:] = 1
    hist = PlannerHistory(sim, plan)
    early = hist.project_step(1, 1.)
    late = hist.project_step(2, 1.)
    assert not early[..., :5].any()
    assert torch.equal(early[:, :, :192], late[:, :, :192])
    assert late[:, :, 192:, :5].any()
    assert torch.equal(hist.project(torch.tensor([[1, 2]]), 1.), torch.cat([early, late], 1))

def test_public_configs_and_legacy_model_config_compat():
    import yaml
    from shirabe import CONFIG_DIR
    from shirabe.model import ModelConfig
    from shirabe.sustain_planner import SustainPlannerConfig

    for name, expect_struct in (("Shirabe-1.yaml", False), ("Shirabe-1.1.yaml", True)):
        cfg = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
        assert "train" not in cfg
        mcfg = ModelConfig.from_dict(cfg["model"])
        assert mcfg.whole_song is True
        assert mcfg.enable_struct_tokens is expect_struct
        assert mcfg.enable_struct_head is expect_struct
        assert mcfg.enable_local_echo is expect_struct
        if expect_struct:
            assert mcfg.local_echo_lags == (1, 2, 4, 8)
            assert mcfg.local_echo_pos_tol == 6

    for name, expect_sub in (("Shirabe-1-planner.yaml", False), ("Shirabe-1.1-planner.yaml", True)):
        cfg = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
        assert "train" not in cfg
        pcfg = SustainPlannerConfig.from_dict(cfg["model"])
        assert pcfg.subtract_committed_echo is expect_sub

    legacy = ModelConfig.from_dict({
        "rhythm_conditioned": True,
        "sustain_conditioned": True,
        "whole_song_v5": True,
        "v5_enable_global_enc": True,
        "v5_enable_ssm_bias": True,
        "v5_enable_mirror_value": True,
        "v5_echo_min_lag_bars": 16,
        "v5_1_enable_struct_tokens": True,
        "v5_1_enable_struct_head": True,
        "v5_1_enable_local_echo": True,
        "v5_1_local_echo_lags": [1, 2, 4, 8],
        "v5_1_local_echo_pos_tol": 6,
    })
    assert legacy.whole_song is True
    assert legacy.enable_struct_tokens is True
    assert legacy.enable_struct_head is True
    assert legacy.enable_local_echo is True
    assert legacy.local_echo_lags == (1, 2, 4, 8)
    assert legacy.echo_min_lag_bars == 16