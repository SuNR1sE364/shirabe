"""Shirabe-1 whole-song unit & regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from shirabe.audio_ssm import (
    MACRO_SUMMARY_DIM,
    SSM_SHARPEN_FLOOR,
    audio_valid_from_meta,
    bars_overlapping_invalid,
    compute_audio_ssm,
    compute_window_pair_audio_sim,
    sharpen_ssm,
)


def _make_synthetic_song(
    num_bars: int,
    seed: int = 0,
    dtype=np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mert = rng.standard_normal((num_bars * 48, 768)).astype(dtype)
    ac = rng.standard_normal((num_bars * 96, 100)).astype(dtype)
    return mert, ac


def test_audio_ssm_determinism_symmetry_and_mirror_invariance():
    mert, ac = _make_synthetic_song(16, seed=7)
    # Plant a repeated 4-bar chorus at bars [2,6) and [10,14)
    mert[10 * 48 : 14 * 48] = mert[2 * 48 : 6 * 48]
    ac[10 * 96 : 14 * 96] = ac[2 * 96 : 6 * 96]

    r1 = compute_audio_ssm(mert, ac)
    r2 = compute_audio_ssm(mert.copy(), ac.copy())

    for field in ("S1", "S_lead4", "S_trail4", "S_p4", "S1_sharp", "S_p4_src", "bar_macro_summary"):
        a = getattr(r1, field)
        b = getattr(r2, field)
        assert np.array_equal(a, b), f"Non-deterministic output for {field}"
        assert np.isfinite(a).all(), f"Non-finite values in {field}"

    for mat in (r1.S1, r1.S_lead4, r1.S_trail4, r1.S_p4, r1.S1_sharp, r1.S_p4_sharp):
        assert np.allclose(mat, mat.T, atol=1e-6)
    assert np.allclose(np.diag(r1.S1), 1.0, atol=1e-5)
    assert r1.bar_macro_summary.shape == (16, MACRO_SUMMARY_DIM)


def test_audio_ssm_padding_and_zero_norm_isolation():
    mert_base, ac_base = _make_synthetic_song(12, seed=11)
    mert_base[6 * 48 : 10 * 48] = mert_base[1 * 48 : 5 * 48]
    ac_base[6 * 96 : 10 * 96] = ac_base[1 * 96 : 5 * 96]
    base = compute_audio_ssm(mert_base, ac_base)

    # Append 2 padded garbage bars (audio_valid=False) + 2 zero-norm silent bars (audio_valid=True)
    B_ext = 16
    mert_ext = np.zeros((B_ext * 48, 768), dtype=np.float32)
    ac_ext = np.zeros((B_ext * 96, 100), dtype=np.float32)
    mert_ext[: 12 * 48] = mert_base
    ac_ext[: 12 * 96] = ac_base
    # Huge garbage inside padded bars [12, 14) must be completely ignored
    mert_ext[12 * 48 : 14 * 48] = 9999.0
    ac_ext[12 * 96 : 14 * 96] = -9999.0
    # Bars [14, 16) are exact zeros with audio_valid=True (zero-norm silent bars)
    av_ext = np.ones(B_ext * 96, dtype=bool)
    av_ext[12 * 96 : 14 * 96] = False

    ext = compute_audio_ssm(mert_ext, ac_ext, audio_valid=av_ext)
    assert ext.bar_audio_valid[:12].all()
    assert not ext.bar_audio_valid[12:].any()

    # Exact preservation on real bars [0, 12)
    assert np.allclose(ext.S1[:12, :12], base.S1, atol=1e-5)
    assert np.allclose(ext.S_lead4[:12, :12], base.S_lead4, atol=1e-5)
    assert np.allclose(ext.S_trail4[:12, :12], base.S_trail4, atol=1e-5)
    assert np.allclose(ext.S_p4[:12, :12], base.S_p4, atol=1e-5)
    assert np.allclose(ext.bar_energy[:12], base.bar_energy, atol=1e-5)

    # Padded and zero-norm bars must have strictly zero similarity everywhere
    for mat in (ext.S1, ext.S_lead4, ext.S_trail4, ext.S_p4, ext.S1_sharp, ext.S_p4_src):
        assert np.all(mat[12:, :] == 0.0)
        assert np.all(mat[:, 12:] == 0.0)


def test_audio_ssm_border_blur_free_lead4_and_trail4():
    mert, ac = _make_synthetic_song(20, seed=19)
    # Chorus 1 = [4, 8), Chorus 2 = [12, 16), surrounding bridges/outros are independent noise
    mert[12 * 48 : 16 * 48] = mert[4 * 48 : 8 * 48]
    ac[12 * 96 : 16 * 96] = ac[4 * 96 : 8 * 96]

    res = compute_audio_ssm(mert, ac)

    # Chorus bar 0 (12 vs 4): S_lead4 locks at full strength with zero bridge bleed
    assert res.S_lead4[12, 4] > 0.999
    assert res.S_trail4[12, 4] < 0.50  # trailing 3 bars are unrelated bridge

    # Chorus last bar (15 vs 7): S_trail4 locks at full strength with zero outro bleed
    assert res.S_trail4[15, 7] > 0.999
    assert res.S_lead4[15, 7] < 0.50   # leading 3 bars are unrelated outro

    # Interior bars of a 4-bar repeat retain >= 3/4 alignment (max(lead4, trail4) ~ 0.75)
    assert res.S_p4[13, 5] > 0.70 and res.S_p4[14, 6] > 0.70
    assert compute_window_pair_audio_sim(res.S1, res.bar_audio_valid, 4, 12, 4) > 0.999

    # For an 8-bar chorus, every single bar is 100% covered by lead4 or trail4
    mert8, ac8 = _make_synthetic_song(24, seed=29)
    mert8[14 * 48 : 22 * 48] = mert8[2 * 48 : 10 * 48]
    ac8[14 * 96 : 22 * 96] = ac8[2 * 96 : 10 * 96]
    res8 = compute_audio_ssm(mert8, ac8)
    for o in range(8):
        assert res8.S_p4[14 + o, 2 + o] > 0.999


def test_audio_ssm_invalid_ticks_source_masking():
    mert, ac = _make_synthetic_song(16, seed=23)
    mert[10 * 48 : 14 * 48] = mert[2 * 48 : 6 * 48]
    ac[10 * 96 : 14 * 96] = ac[2 * 96 : 6 * 96]

    # Invalid multi-finger interval overlaps bar 3 (ticks 288..383) and bar 4 (384..479)
    inv_intervals = [(300, 420)]
    inv_bars = bars_overlapping_invalid(16, inv_intervals)
    assert np.array_equal(np.flatnonzero(inv_bars), np.array([3, 4]))

    res = compute_audio_ssm(mert, ac, invalid_intervals=inv_intervals)
    assert np.array_equal(res.invalid_source_bars, inv_bars)

    # Source columns 3 and 4 strictly zeroed in *_src views
    for mat in (res.S1_src, res.S_lead4_src, res.S_trail4_src, res.S_p4_src):
        assert np.all(mat[:, 3:5] == 0.0)
    # Non-masked source bar 2 still hits query bar 10
    assert res.S1_src[10, 2] > 0.99
    assert res.S_lead4_src[10, 2] > 0.99
    # Bidirectional audio-only sharp view keeps bars 3 and 4 intact (audio itself is valid)
    assert res.S1_sharp[11, 3] > 0.99


def test_audio_ssm_short_songs_degenerate_and_macro_energy_foresight():
    # Edge cases: 1, 2, 3 bars and all-zero song
    for B in (1, 2, 3):
        mert, ac = _make_synthetic_song(B, seed=B + 100)
        res = compute_audio_ssm(mert, ac)
        assert res.S1.shape == (B, B)
        assert res.bar_macro_summary.shape == (B, MACRO_SUMMARY_DIM)
        assert np.isfinite(res.S1).all()
        assert np.isfinite(res.bar_macro_summary).all()

    zero_res = compute_audio_ssm(np.zeros((4 * 48, 768), np.float32), np.zeros((4 * 96, 100), np.float32))
    assert not zero_res.bar_audio_valid.any()
    assert np.all(zero_res.S1 == 0.0)
    assert np.isfinite(zero_res.bar_macro_summary).all()

    # Macro summary foresight: Chorus 1 [4,8) quieter than Chorus 2 [12,16) with same direction
    mert, ac = _make_synthetic_song(20, seed=31)
    # Use a shared motif vector with positive scaling so z-scored direction matches while amplitude grows
    mert[12 * 48 : 16 * 48] = mert[4 * 48 : 8 * 48]
    ac[4 * 96 : 8 * 96] *= 0.6
    ac[12 * 96 : 16 * 96] = ac[4 * 96 : 8 * 96] * 3.0

    res = compute_audio_ssm(mert, ac)
    ms = res.bar_macro_summary
    # Chorus 1 bar 4: sees louder future chorus at bar 12 -> fut_energy_diff > 0
    assert ms[4, 5] > 0.85   # max_fut_p4
    assert ms[4, 6] > 0.5    # fut_energy_diff > 0
    assert ms[4, 7] >= 0.25  # fut_repeat_cnt >= 1/4
    # Chorus 2 bar 12: sees quieter past chorus at bar 4 -> past_energy_diff > 0
    assert ms[12, 1] > 0.85  # max_past_p4
    assert ms[12, 2] > 0.5   # past_energy_diff > 0
    assert ms[12, 3] >= 0.25  # past_repeat_cnt >= 1/4
    # rel_pos endpoints & energy_rank bounds
    assert ms[0, 8] == pytest.approx(0.0)
    assert ms[-1, 8] == pytest.approx(1.0)
    assert (ms[:, 9] >= 0.0).all() and (ms[:, 9] <= 1.0).all()
    assert ms[12, 9] > ms[4, 9]


def _toks(vocab, names: list[str]) -> list[int]:
    return [vocab.token_to_id[name] for name in names]


def _make_tiny_v5_inputs(
    num_bars: int = 8,
    batch_size: int = 1,
    seed: int = 123,
    *,
    ctx_left: int = 0,
    with_ssm: bool = True,
):
    import torch
    from shirabe.dataset import REGION_LEFT_CTX, REGION_TARGET, WindowVocab
    from shirabe.rhythm_conditioning import PlanBatch
    from shirabe.sustain_plan import SUSTAIN_FEATURE_DIM

    rng = np.random.default_rng(seed)
    vocab = WindowVocab()
    total_bars = ctx_left + num_bars
    T96 = total_bars * 96
    T48 = total_bars * 48
    T24 = total_bars * 24

    ac = rng.standard_normal((batch_size, T96, 100)).astype(np.float32) * 0.2
    me = rng.standard_normal((batch_size, T48, 768)).astype(np.float32) * 0.2
    mt = np.zeros((batch_size, T96, 8), dtype=np.float32)
    mt[..., 6] = 1.0  # in_audio valid

    # Plant strong repeated chorus when long enough
    if total_bars >= 10:
        ac[:, 6 * 96 : 10 * 96] = ac[:, 1 * 96 : 5 * 96]
        me[:, 6 * 48 : 10 * 48] = me[:, 1 * 48 : 5 * 48]

    reg_bars = np.full(total_bars, REGION_TARGET, dtype=np.int64)
    if ctx_left > 0:
        reg_bars[:ctx_left] = REGION_LEFT_CTX
    enc_region_ids = torch.from_numpy(np.repeat(reg_bars, 24)[None].repeat(batch_size, axis=0))
    enc_padding_mask = torch.zeros((batch_size, T24), dtype=torch.bool)
    const_ids = torch.full((batch_size,), vocab.token_to_id["CONST_100"], dtype=torch.long)

    # Build a rich syntactically valid multi-bar decoder sequence
    bar_tok = vocab.bar_id
    seq_rows = []
    seg_rows = []
    for _ in range(batch_size):
        prefix = [
            vocab.bos_id,
            vocab.token_to_id["CONST_100"],
            vocab.token_to_id["BPM_5"],
            vocab.hist_start_id,
            vocab.carry_start_id,
            vocab.gen_start_id,
        ]
        body: list[int] = []
        for b in range(num_bars):
            body.append(bar_tok)
            if b % 2 == 0:
                body.extend(_toks(vocab, ["POS_0", "TAP_1", "ARCTAP", "X_12", "Y_24", "POS_48", "HOLD_START_2"]))
                body.extend(_toks(vocab, ["POS_72", "HOLD_END_2", "TAP_4"]))
            else:
                body.extend(
                    _toks(
                        vocab,
                        [
                            "POS_0",
                            "ARC_START_0",
                            "X_8",
                            "Y_20",
                            "POS_24",
                            "ARC_MOVE_0",
                            "EASE_s",
                            "X_20",
                            "Y_12",
                            "POS_48",
                            "ARC_MOVE_0",
                            "EASE_si",
                            "X_32",
                            "Y_24",
                            "ARC_END_0",
                            "POS_72",
                            "ARCTAP",
                            "X_36",
                            "Y_20",
                        ],
                    )
                )
        body.append(vocab.eos_id)
        full = prefix + body
        seq_rows.append(full[:-1])
        seg = [0] * (len(prefix) - 1) + [1] * (len(full) - len(prefix))
        seg_rows.append(seg)

    dec_in = torch.tensor(seq_rows, dtype=torch.long)
    dec_seg = torch.tensor(seg_rows, dtype=torch.long)

    rhythm_plan = torch.zeros((batch_size, T96, 9), dtype=torch.float32)
    rhythm_plan[:, ::24, 0] = 1.0
    tick_ms = torch.arange(T96, dtype=torch.float32)[None].expand(batch_size, -1) * 15.0
    tick_valid = torch.ones((batch_size, T96), dtype=torch.bool)
    plan_available = torch.ones((batch_size, T96), dtype=torch.bool)
    target_tick_mask = torch.zeros((batch_size, T96), dtype=torch.bool)
    target_tick_mask[:, ctx_left * 96 :] = True
    must_close = torch.ones((batch_size,), dtype=torch.bool)
    sustain_plan = torch.zeros((batch_size, T96, SUSTAIN_FEATURE_DIM), dtype=torch.float32)
    sustain_plan[..., 6] = 1.0

    ssm_kwargs = {
        "left_offset_ticks": torch.full((batch_size,), ctx_left * 96, dtype=torch.long),
        "bar_offset": torch.zeros((batch_size,), dtype=torch.long),
        "total_song_bars": torch.full((batch_size,), total_bars, dtype=torch.long),
    }
    if with_ssm:
        macros, s1s, sp4s, s3s, smaxs = [], [], [], [], []
        for bi in range(batch_size):
            r = compute_audio_ssm(me[bi], ac[bi], audio_valid_from_meta(mt[bi]))
            macros.append(r.bar_macro_summary)
            s1s.append(r.S1_sharp)
            sp4s.append(r.S_p4_sharp)
            s3s.append(np.stack((r.S1_src, r.S_lead4_src, r.S_trail4_src), axis=-1))
            smaxs.append(np.maximum(r.S1_src, r.S_p4_src))
        ssm_kwargs.update(
            bar_macro_summary=torch.from_numpy(np.stack(macros, axis=0).astype(np.float32)),
            s1_sharp=torch.from_numpy(np.stack(s1s, axis=0).astype(np.float32)),
            sp4_sharp=torch.from_numpy(np.stack(sp4s, axis=0).astype(np.float32)),
            ssm_3ch=torch.from_numpy(np.stack(s3s, axis=0).astype(np.float32)),
            s_max_src=torch.from_numpy(np.stack(smaxs, axis=0).astype(np.float32)),
        )

    plan = PlanBatch(
        rhythm_plan=rhythm_plan,
        tick_ms=tick_ms,
        tick_valid=tick_valid,
        plan_available=plan_available,
        target_tick_mask=target_tick_mask,
        must_close_before_eos=must_close,
        sustain_plan=sustain_plan,
        **ssm_kwargs,
    )
    return {
        "vocab": vocab,
        "acoustic": torch.from_numpy(ac),
        "mert": torch.from_numpy(me),
        "meta": torch.from_numpy(mt),
        "enc_region_ids": enc_region_ids,
        "enc_padding_mask": enc_padding_mask,
        "const_ids": const_ids,
        "dec_in": dec_in,
        "dec_seg": dec_seg,
        "plan": plan,
    }


def _tiny_model_cfg(
    *,
    whole_song_v5: bool = True,
    v5_enable_global_enc: bool = True,
    v5_enable_ssm_bias: bool = True,
    v5_enable_mirror_value: bool = True,
    ctx_left_bars: int = 0,
    max_enc_len: int = 480,
    max_dec_len: int = 1024,
):
    from shirabe.model import ModelConfig

    return ModelConfig(
        vocab_size=350,
        pad_id=0,
        d_model=64,
        nhead=4,
        enc_layers=2,
        dec_layers=4,
        dim_feedforward=128,
        dropout=0.0,
        max_enc_len=max_enc_len,
        max_dec_len=max_dec_len,
        rhythm_conditioned=True,
        sustain_conditioned=True,
        melody_96_dim=32,
        ctx_left_bars=ctx_left_bars,
        whole_song_v5=whole_song_v5,
        v5_enable_global_enc=v5_enable_global_enc,
        v5_enable_ssm_bias=v5_enable_ssm_bias,
        v5_enable_mirror_value=v5_enable_mirror_value,
        v5_enc_window_frames=192,
        v5_global_enc_layers=2,
        v5_global_max_full_bars=180,
        v5_global_window_frames=128,
        v5_cross_window_bars=8,
        v5_mirror_bottleneck=32,
        v5_mirror_start_layer=2,
    )


def test_v5_load_v4_into_v5_whitelist_step0_parity_and_nonzero_mirror_grads():
    import torch
    from shirabe.dataset import WindowVocab
    from shirabe.model import ShirabeModel

    torch.manual_seed(17)
    vocab = WindowVocab()

    # 1. V4 -> V5 (rope_align) -> V5 (full) whitelist validation
    v4_cfg = _tiny_model_cfg(
        whole_song_v5=False,
        v5_enable_global_enc=False,
        v5_enable_ssm_bias=False,
        v5_enable_mirror_value=False,
        ctx_left_bars=2,
    )
    v4_model = ShirabeModel(v4_cfg).eval()
    v4_ckpt = {
        "model": v4_model.state_dict(),
        "model_config": v4_cfg.to_dict(),
        "vocab_tokens": vocab.id_to_token,
    }

    s1a_cfg = _tiny_model_cfg(
        whole_song_v5=True,
        v5_enable_global_enc=False,
        v5_enable_ssm_bias=False,
        v5_enable_mirror_value=False,
        ctx_left_bars=2,
    )
    s1a_model = ShirabeModel(s1a_cfg).eval()
    notes_1a = s1a_model.load_v4_into_v5(v4_ckpt, vocab.id_to_token)
    assert notes_1a["source_kind"] == "v4"
    assert set(notes_1a["dropped_keys"]) == {"dec_pos_emb.weight", "rhythm.bar_emb.weight"}
    assert "rhythm.phrase_bar_emb.weight" in notes_1a["new_keys"]
    assert "rhythm.song_progress_proj.weight" in notes_1a["new_keys"]

    # Unknown extra key in checkpoint must raise loudly (strict whitelist)
    bad_ckpt = {
        "model": {**v4_ckpt["model"], "rogue_weight": torch.zeros(1)},
        "model_config": v4_cfg.to_dict(),
        "vocab_tokens": vocab.id_to_token,
    }
    with pytest.raises(ValueError, match="Unexpected dropped source keys"):
        ShirabeModel(s1a_cfg).load_v4_into_v5(bad_ckpt, vocab.id_to_token)

    # 2. rope_align -> full V5: Step-0 outputs must match bit-for-bit (zero-init invariance)
    s1a_ckpt = {
        "model": s1a_model.state_dict(),
        "model_config": s1a_cfg.to_dict(),
        "vocab_tokens": vocab.id_to_token,
    }
    full_cfg = _tiny_model_cfg(
        whole_song_v5=True,
        v5_enable_global_enc=True,
        v5_enable_ssm_bias=True,
        v5_enable_mirror_value=True,
        ctx_left_bars=2,
    )
    full_model = ShirabeModel(full_cfg).eval()
    notes_1b = full_model.load_v4_into_v5(s1a_ckpt, vocab.id_to_token)
    assert notes_1b["source_kind"] == "v5"
    assert notes_1b["dropped_keys"] == []

    inp = _make_tiny_v5_inputs(num_bars=10, batch_size=1, seed=55, ctx_left=2, with_ssm=True)
    with torch.no_grad():
        logits_1a = s1a_model(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["dec_in"], inp["dec_seg"], inp["const_ids"], plan=inp["plan"],
        )
        logits_1b = full_model(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["dec_in"], inp["dec_seg"], inp["const_ids"], plan=inp["plan"],
        )
    max_diff = float((logits_1a - logits_1b).abs().max().item())
    assert max_diff < 1e-5, f"Step-0 rope_align->full parity violated: max_diff={max_diff}"

    # 3. Single backward pass at Step 0 must yield non-zero gradients on alpha_mir and new gates;
    #    after one optimizer step, mir_down/mir_up must also receive non-zero gradients (no double-zero deadlock).
    full_model.train()
    opt = torch.optim.SGD(full_model.parameters(), lr=1e-2)
    opt.zero_grad()
    out0 = full_model(
        inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
        inp["dec_in"], inp["dec_seg"], inp["const_ids"], plan=inp["plan"],
    )
    loss0 = out0.pow(2).mean()
    loss0.backward()
    for i in range(full_cfg.v5_mirror_start_layer, full_cfg.dec_layers):
        layer = full_model.dec_layers[i]
        assert layer.alpha_mir is not None and layer.alpha_mir.grad is not None
        assert float(layer.alpha_mir.grad.abs().sum().item()) > 0.0
    assert float(full_model.up_4_to_24.weight.grad.abs().sum().item()) > 0.0
    assert float(full_model.macro_summary_proj.weight.grad.abs().sum().item()) > 0.0
    for layer in full_model.dec_layers:
        assert float(layer.global_cross_gate.grad.abs().sum().item()) > 0.0
        assert float(layer.ssm_bias_proj.weight.grad.abs().sum().item()) > 0.0
    opt.step()

    opt.zero_grad()
    out1 = full_model(
        inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
        inp["dec_in"], inp["dec_seg"], inp["const_ids"], plan=inp["plan"],
    )
    out1.pow(2).mean().backward()
    for i in range(full_cfg.v5_mirror_start_layer, full_cfg.dec_layers):
        layer = full_model.dec_layers[i]
        assert float(layer.mir_down.weight.grad.abs().sum().item()) > 0.0
        assert float(layer.mir_up.weight.grad.abs().sum().item()) > 0.0


def test_v5_mirror_view_value_involution_equivariance_and_ablation():
    import torch
    from shirabe.dataset import WindowVocab
    from shirabe.model import ShirabeModel, build_mirror_tok_lut

    vocab = WindowVocab()
    lut = build_mirror_tok_lut(vocab)
    assert lut.shape == (vocab.vocab_size,)
    assert torch.equal(lut[lut], torch.arange(vocab.vocab_size))
    # Verify exact lane, arc color, and X coordinate flips
    assert lut[vocab.token_to_id["TAP_1"]] == vocab.token_to_id["TAP_4"]
    assert lut[vocab.token_to_id["TAP_2"]] == vocab.token_to_id["TAP_3"]
    assert lut[vocab.token_to_id["HOLD_START_1"]] == vocab.token_to_id["HOLD_START_4"]
    assert lut[vocab.token_to_id["ARC_START_0"]] == vocab.token_to_id["ARC_START_1"]
    nx = vocab.tokenizer.cfg.num_x_bins
    for i in range(nx):
        assert lut[vocab.token_to_id[f"X_{i}"]] == vocab.token_to_id[f"X_{nx - 1 - i}"]

    # Mirror equivariance on token sequence
    torch.manual_seed(29)
    cfg = _tiny_model_cfg(whole_song_v5=True, v5_enable_global_enc=True, v5_enable_ssm_bias=True, v5_enable_mirror_value=True)
    model = ShirabeModel(cfg).eval()
    inp = _make_tiny_v5_inputs(num_bars=10, batch_size=1, seed=91)
    dec_in = inp["dec_in"]
    mir_dec_in = lut[dec_in]
    # Under mirror augmentation, e_mir(mir_dec_in) == tok_emb(dec_in) * sqrt(d)
    assert torch.equal(lut[mir_dec_in], dec_in)

    # Activate non-zero alpha_mir on Layers 2-3
    with torch.no_grad():
        for i in range(cfg.v5_mirror_start_layer, cfg.dec_layers):
            model.dec_layers[i].alpha_mir.fill_(0.6)

        logits_full = model(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            dec_in, inp["dec_seg"], inp["const_ids"], plan=inp["plan"], disable_mirror_value=False,
        )
        logits_ablate = model(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            dec_in, inp["dec_seg"], inp["const_ids"], plan=inp["plan"], disable_mirror_value=True,
        )
        assert float((logits_full - logits_ablate).abs().max().item()) > 1e-4

        # Disabling mirror_value must equal zeroing alpha_mir bit-for-bit, with identical KV cache shape
        for i in range(cfg.v5_mirror_start_layer, cfg.dec_layers):
            model.dec_layers[i].alpha_mir.zero_()
        logits_zero_alpha = model(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            dec_in, inp["dec_seg"], inp["const_ids"], plan=inp["plan"], disable_mirror_value=False,
        )
        assert torch.allclose(logits_ablate, logits_zero_alpha, atol=1e-6)

        ctx_on = model.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"], disable_mirror_value=False,
        )
        ctx_off = model.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"], disable_mirror_value=True,
        )
        kv_on = model.allocate_static_kv_cache(1, 128, ctx_on)
        kv_off = model.allocate_static_kv_cache(1, 128, ctx_off)
        assert kv_on[2][0][1].shape == kv_off[2][0][1].shape


@pytest.mark.parametrize("num_bars", [12, 36])
def test_v5_causality_and_full_vs_chunk_vs_static_kv_cache_parity(num_bars: int):
    """Covers both short-window (<=32b) and long-song (>32b block-sparse) cross-attention paths."""
    import torch
    from shirabe.model import ShirabeModel

    torch.manual_seed(42 + num_bars)
    cfg = _tiny_model_cfg(whole_song_v5=True, v5_enable_global_enc=True, v5_enable_ssm_bias=True, v5_enable_mirror_value=True)
    model = ShirabeModel(cfg).eval()
    model.set_reference_fp32(True)

    # Set non-zero weights on EVERY V5 bias/gate so all branches actively contribute
    with torch.no_grad():
        torch.nn.init.normal_(model.macro_summary_proj.weight, std=0.1)
        torch.nn.init.normal_(model.up_4_to_24.weight, std=0.1)
        for gl in model.global_enc_layers:
            gl.ssm_scale.uniform_(-0.3, 0.3)
        for dl in model.dec_layers:
            torch.nn.init.normal_(dl.cross_rel_bar_emb.weight, std=0.1)
            torch.nn.init.normal_(dl.cross_global_bias_proj.weight, std=0.1)
            dl.global_cross_gate.uniform_(0.2, 0.5)
            torch.nn.init.normal_(dl.ssm_bias_proj.weight, std=0.2)
            torch.nn.init.normal_(dl.lag_bias_emb.weight, std=0.1)
            torch.nn.init.normal_(dl.period_bias_proj.weight, std=0.1)
            dl.pos_ssm_scale.uniform_(-0.2, 0.2)
            if dl.alpha_mir is not None:
                dl.alpha_mir.uniform_(0.2, 0.5)
            if dl.alpha_dir is not None:
                dl.alpha_dir.uniform_(0.2, 0.5)
            if dl.echo_gate_proj is not None:
                torch.nn.init.normal_(dl.echo_gate_proj.weight, std=0.1)
                torch.nn.init.normal_(dl.echo_gate_proj.bias, std=0.1)

    inp = _make_tiny_v5_inputs(num_bars=num_bars, batch_size=1, seed=77 + num_bars)
    dec_in = inp["dec_in"][:, :96]  # multi-bar prefix + target slice
    dec_seg = inp["dec_seg"][:, :96]
    L = dec_in.size(1)

    with torch.no_grad():
        ctx = model.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )

        # 1. Full Teacher-Forcing forward
        logits_full, _ = model.decode(dec_in, dec_seg, ctx, use_cache=False)

        # 2. Strict causality: mutate tokens strictly after split_t -> prefix [0..split_t] must be identical
        split_t = 40
        dec_in_mut = dec_in.clone()
        dec_in_mut[:, split_t + 1 :] = inp["vocab"].token_to_id["TAP_3"]
        logits_mut, _ = model.decode(dec_in_mut, dec_seg, ctx, use_cache=False)
        causality_diff = float((logits_full[:, : split_t + 1] - logits_mut[:, : split_t + 1]).abs().max().item())
        assert causality_diff < 1e-5, f"Causality leak detected: diff={causality_diff}"

        # 3. Single-step static KV-Cache parity (prefill first 6 tokens, then 1 token per step)
        kv = model.allocate_static_kv_cache(1, L + 4, ctx, dtype=torch.float32)
        pref_n = 6
        lo_p, kv = model.decode(dec_in[:, :pref_n], dec_seg[:, :pref_n], ctx, past_key_values=kv, use_cache=True, cache_pos=0)
        step_outs = [lo_p]
        for t in range(pref_n, L):
            pos_t = torch.tensor([[t]], dtype=torch.long)
            lo_t, kv = model.decode(
                dec_in[:, t : t + 1], dec_seg[:, t : t + 1], ctx,
                position_ids=pos_t, past_key_values=kv, use_cache=True, cache_pos=t,
            )
            step_outs.append(lo_t)
        logits_step = torch.cat(step_outs, dim=1)
        step_diff = float((logits_full - logits_step).abs().max().item())
        assert step_diff < 1e-4, f"Full vs static single-step KV-Cache mismatch ({num_bars}b): max_diff={step_diff}"

        # 4. Multi-token chunked KV-Cache parity (prefill 6, then chunks of 18)
        kv_c = model.allocate_static_kv_cache(1, L + 4, ctx, dtype=torch.float32)
        lo_c0, kv_c = model.decode(dec_in[:, :pref_n], dec_seg[:, :pref_n], ctx, past_key_values=kv_c, use_cache=True, cache_pos=0)
        chunk_outs = [lo_c0]
        cur = pref_n
        while cur < L:
            nxt = min(L, cur + 18)
            pos_c = torch.arange(cur, nxt, dtype=torch.long).unsqueeze(0)
            lo_c, kv_c = model.decode(
                dec_in[:, cur:nxt], dec_seg[:, cur:nxt], ctx,
                position_ids=pos_c, past_key_values=kv_c, use_cache=True, cache_pos=cur,
            )
            chunk_outs.append(lo_c)
            cur = nxt
        logits_chunk = torch.cat(chunk_outs, dim=1)
        chunk_diff = float((logits_full - logits_chunk).abs().max().item())
        assert chunk_diff < 1e-4, f"Full vs chunked KV-Cache mismatch ({num_bars}b): max_diff={chunk_diff}"


def test_v5_pre_rope_similarity_kv_eviction_and_ultralong_global_window():
    import torch
    from shirabe.model import ShirabeModel

    torch.manual_seed(101)
    cfg = _tiny_model_cfg(whole_song_v5=True, v5_enable_global_enc=True, v5_enable_ssm_bias=True, v5_enable_mirror_value=True)
    # Trigger ultra-long 4fpb W_4 windowing (> max_full_bars) and tight KV eviction cap
    cfg.v5_global_max_full_bars = 12
    cfg.v5_global_window_frames = 32  # 8 bars * 4 fpb
    cfg.v5_kv_max_ctx_tokens = 96
    cfg.v5_kv_target_keep = 70
    cfg.v5_kv_keep_recent_bars = 2

    model = ShirabeModel(cfg).eval()
    # 16 bars > v5_global_max_full_bars (12) exercises Global4fpbRoPEEncoderLayer W_4 window path
    inp = _make_tiny_v5_inputs(num_bars=16, batch_size=1, seed=202)
    dec_in = inp["dec_in"]
    dec_seg = inp["dec_seg"]
    # Make bar 2 strongly similar to remaining future bars [8..16), bar 0 & 1 unrelated
    with torch.no_grad():
        inp["plan"].sp4_sharp.zero_()
        inp["plan"].sp4_sharp[0, 8:16, 2] = 0.95
        inp["plan"].sp4_sharp[0, 2, 8:16] = 0.95

        ctx = model.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )
        assert torch.isfinite(ctx.memory).all()
        assert ctx.enc_1 is not None and torch.isfinite(ctx.enc_1).all()

        kv = model.allocate_static_kv_cache(1, cfg.v5_kv_max_ctx_tokens, ctx, dtype=torch.float32)
        key_valid = torch.zeros((1, cfg.v5_kv_max_ctx_tokens), dtype=torch.bool)

        pref_n = 6
        key_valid[:, :pref_n] = True
        _, kv = model.decode(dec_in[:, :pref_n], dec_seg[:, :pref_n], ctx, past_key_values=kv, use_cache=True, cache_pos=0)

        cur_cache_pos = pref_n
        cur_rope_pos = pref_n
        total_steps = min(dec_in.size(1), 115)
        for t in range(pref_n, total_steps):
            if cur_cache_pos >= cfg.v5_kv_max_ctx_tokens:
                cur_b = max(0, int(kv.tok_bar_buf[0, cur_cache_pos - 1].item()))
                kept = model.evict_kv_cache(kv, key_valid, cur_bar=cur_b, prefix_len=pref_n)
                assert kept <= cfg.v5_kv_target_keep
                # Prefix sink intact
                assert (kv.tok_bar_buf[0, :pref_n] == -1).all()
                kept_bars = set(kv.tok_bar_buf[0, pref_n:kept].tolist())
                # True original bar coordinates preserved (not reset to 0) and high-sim bar 2 prioritized
                assert cur_b in kept_bars
                assert 2 in kept_bars, f"High-similarity past bar 2 should be prioritized; kept={sorted(kept_bars)}"
                assert 0 not in kept_bars, f"Low-similarity old bar 0 should be evicted; kept={sorted(kept_bars)}"
                cur_cache_pos = kept
                cur_rope_pos = kept

            key_valid[:, cur_cache_pos] = True
            sm = key_valid[:, : cur_cache_pos + 1][:, None, None, :]
            lo, kv = model.decode(
                dec_in[:, t : t + 1], dec_seg[:, t : t + 1], ctx,
                self_attn_mask=sm,
                position_ids=torch.tensor([[cur_rope_pos]], dtype=torch.long),
                past_key_values=kv,
                use_cache=True,
                cache_pos=cur_cache_pos,
            )
            assert torch.isfinite(lo).all(), f"Non-finite logits after Pre-RoPE eviction at step {t}"
            cur_cache_pos += 1
            cur_rope_pos += 1

        assert kv.eviction_count >= 1


def test_v5_chunked_5term_calibration_parity_and_multifinger_masking():
    import torch
    from shirabe.dataset import IGNORE_INDEX, WindowVocab, mask_invalid_tick_labels
    from shirabe.x_calibration import (
        ArcCalibrationConfig,
        XCalibrationConfig,
        build_arc_calibration_tables,
        build_x_calibration_tables,
        compute_v4_training_loss,
    )

    torch.manual_seed(314)
    vocab = WindowVocab()
    x_cfg = XCalibrationConfig(dist_weight=0.40, dist_min_count=2, center_repeat_weight=2.0, center_exit_weight=1.6)
    arc_cfg = ArcCalibrationConfig(
        arc_x_smooth_eps=0.08, arc_x_dist_weight=0.35,
        arc_y_smooth_eps=0.08, arc_y_dist_weight=0.35,
        dist_min_count=2, role_loss_weight=0.50, local_hold_excess_weight=1.5,
    )
    x_tbl = build_x_calibration_tables(vocab, x_cfg)
    arc_tbl = build_arc_calibration_tables(vocab, arc_cfg)

    # Build two distinct 16-bar window sequences with rich ArcTap (center & side), Arc X/Y, and other_onset Holds
    def _make_16b_window(center_heavy: bool):
        toks = _toks(vocab, ["BOS", "CONST_100", "BPM_5", "GEN_START"])
        at_xs = ["X_24", "X_25", "X_24", "X_23"] if center_heavy else ["X_8", "X_40", "X_10", "X_38"]
        for b in range(16):
            toks.append(vocab.bar_id)
            toks.extend(
                _toks(
                    vocab,
                    [
                        "POS_0", "ARCTAP", at_xs[b % 4], "Y_24",
                        "POS_24", "TAP_1" if (b % 2 == 0) else "HOLD_START_1",
                        "POS_48", "ARC_START_0", "X_10" if center_heavy else "X_36", "Y_20",
                        "POS_72", "ARC_MOVE_0", "EASE_s", "X_30" if center_heavy else "X_12", "Y_10", "ARC_END_0",
                    ],
                )
            )
            if b % 2 == 1:
                toks.extend(_toks(vocab, ["POS_84", "HOLD_END_1"]))
        toks.append(vocab.eos_id)
        dec_in = torch.tensor(toks[:-1], dtype=torch.long)
        labels = torch.tensor(toks[1:], dtype=torch.long)
        labels[:3] = IGNORE_INDEX
        other = torch.isin(labels, torch.tensor([vocab.token_to_id["TAP_1"], vocab.token_to_id["HOLD_START_1"]]))
        # Exact target bar index matching dec_in
        tb = torch.full_like(dec_in, -1)
        cur = -1
        for i in range(3, len(dec_in)):
            if int(dec_in[i]) == vocab.bar_id:
                cur += 1
            tb[i] = cur
        return dec_in, labels, other, tb

    di_a, lb_a, ot_a, tb_a = _make_16b_window(center_heavy=True)
    di_b, lb_b, ot_b, tb_b = _make_16b_window(center_heavy=False)
    V = vocab.vocab_size
    log_a = torch.randn((1, len(di_a), V), requires_grad=True)
    log_b = torch.randn((1, len(di_b), V), requires_grad=True)

    # 1. Single 16-bar window: chunk_bars=16 must be bit-equivalent to original V4 chunk_bars=0
    tot_v4_a, aux_v4_a = compute_v4_training_loss(
        log_a, di_a[None], lb_a[None], None, 0.05, x_cfg, x_tbl, arc_cfg, arc_tbl, other_onset_mask=ot_a[None]
    )
    tot_v5_a, aux_v5_a = compute_v4_training_loss(
        log_a, di_a[None], lb_a[None], None, 0.05, x_cfg, x_tbl, arc_cfg, arc_tbl,
        other_onset_mask=ot_a[None], tok_bar=tb_a[None], chunk_bars=16,
    )
    assert torch.allclose(tot_v4_a, tot_v5_a, atol=1e-6)
    for k in ("ce_loss", "arctap_x_dist_loss", "arc_x_dist_loss", "arc_y_dist_loss", "center_repeat_loss", "local_hold_excess_loss"):
        assert torch.allclose(aux_v4_a[k], aux_v5_a[k], atol=1e-6), f"Single-window mismatch on {k}"

    # 2. Concatenated 32-bar whole song (chunk 0 = A, chunk 1 = B): all 5 chunked terms must match mean(A, B)
    _, aux_v4_b = compute_v4_training_loss(
        log_b, di_b[None], lb_b[None], None, 0.05, x_cfg, x_tbl, arc_cfg, arc_tbl, other_onset_mask=ot_b[None]
    )
    # Splice target parts (drop prefix of B, keep A's prefix + A bars 0..15 + B bars 16..31)
    log_cat = torch.cat((log_a[:, :-1], log_b[:, 3:]), dim=1)
    di_cat = torch.cat((di_a[:-1], di_b[3:]), dim=0)[None]
    lb_cat = torch.cat((lb_a[:-1], lb_b[3:]), dim=0)[None]
    ot_cat = torch.cat((ot_a[:-1], ot_b[3:]), dim=0)[None]
    tb_cat = torch.cat((tb_a[:-1], tb_b[3:] + 16), dim=0)[None]
    _, aux_cat = compute_v4_training_loss(
        log_cat, di_cat, lb_cat, None, 0.05, x_cfg, x_tbl, arc_cfg, arc_tbl,
        other_onset_mask=ot_cat, tok_bar=tb_cat, chunk_bars=16,
    )
    for k in ("arctap_x_dist_loss", "arc_x_dist_loss", "arc_y_dist_loss", "local_hold_excess_loss"):
        expected = 0.5 * (aux_v4_a[k] + aux_v4_b[k])
        assert torch.allclose(aux_cat[k], expected, atol=1e-5), f"Multi-chunk mismatch on {k}: {aux_cat[k]} vs {expected}"
    # center_repeat_loss only triggers on chunks with >=2 post-center ArcTaps (chunk A has them, chunk B has 0)
    assert torch.allclose(aux_cat["center_repeat_loss"], aux_v4_a["center_repeat_loss"], atol=1e-5)

    # 3. Multi-finger invalid_ticks masking: zero loss & zero gradient on masked ticks while dec_in stays intact
    seg_a = torch.ones_like(di_a)
    seg_a[:3] = 0
    # Mask bars 4..7 (ticks 384..768)
    lb_masked_np = mask_invalid_tick_labels(di_a.numpy(), seg_a.numpy(), lb_a.numpy(), vocab, 0, [(4 * 96, 8 * 96)])
    lb_masked = torch.from_numpy(lb_masked_np)
    inv_pos = (tb_a >= 4) & (tb_a < 8) & (lb_a != vocab.bar_id) & (lb_a != vocab.eos_id)
    assert (lb_masked[inv_pos] == IGNORE_INDEX).all()
    # Non-masked bars remain untouched
    clean_pos = (tb_a >= 0) & (tb_a < 4)
    assert torch.equal(lb_masked[clean_pos], lb_a[clean_pos])

    log_grad = torch.randn((1, len(di_a), V), requires_grad=True)
    role_grad = torch.randn((1, len(di_a), 3), requires_grad=True)
    role_tgt = torch.full((1, len(di_a)), IGNORE_INDEX, dtype=torch.long)
    role_legal = torch.zeros((1, len(di_a), 3), dtype=torch.bool)
    role_tgt[0, 5] = 0
    role_legal[0, 5, :2] = True
    tot_m, _ = compute_v4_training_loss(
        log_grad, di_a[None], lb_masked[None], None, 0.05, x_cfg, x_tbl, arc_cfg, arc_tbl,
        role_logits=role_grad, role_targets=role_tgt, role_legal_mask=role_legal,
        other_onset_mask=ot_a[None], tok_bar=tb_a[None], chunk_bars=16,
    )
    tot_m.backward()
    assert float(log_grad.grad[0, inv_pos].abs().max().item()) == 0.0
    assert float(log_grad.grad[0, clean_pos].abs().max().item()) > 0.0


def _tiny_planner(variant):
    from shirabe.sustain_planner import SustainPlannerConfig, SustainPlannerModel

    return SustainPlannerModel(SustainPlannerConfig(
        variant=variant, d_model=32, nhead=4, dim_feedforward=64, local_enc_layers=1,
        global_enc_layers=2, dec_layers=2, refine_layers=1, conv_kernel=7, dropout=0.0,
    )).eval()


def test_planner_v2_history_threshold_gate_invalid_and_chunk_coordinates():
    import torch
    from shirabe.sustain_planner import PlannerHistory, planner_audio_structure, start_dt_buckets

    mert, ac = _make_synthetic_song(8)
    mert[192:], ac[384:] = mert[:192], ac[:384]
    structure = planner_audio_structure(mert, ac, np.ones((768, 8)), ((97, 98),))
    assert structure["s1_sharp"][5, 1] > 0.99  # audio-only attention stays bidirectional
    assert structure["s_p4"][4, 0] > 0.99
    assert not structure["s_p4"][:, 1].any()
    assert structure["s_p4"][1, 5] > 0.99

    sim = torch.tensor([[[0.45, 0.449, 1., 0.9], [0.45, 0.449, 1., 1.]]])
    hist = PlannerHistory(sim, torch.zeros(1, 384, 5), first_bar=2)
    hist.commit(0, 0, 48)
    hist.commit(96, 1, 132)
    hist.commit(192, 1, 240)
    x = hist.project(torch.tensor([[0, 1, 2, 3, 4]]), 10.)
    assert not x[:, 0].any()
    assert torch.equal(x[0, 1, 0], torch.tensor([1., 0., 1., 0., 0., 0.]))
    assert torch.equal(x[:, 1], x[:, 2])  # 0.449 excluded
    assert torch.equal(x[:, 2, :96], x[:, 4, :96])  # min(cursor, query)
    assert torch.equal(x[:, 3], x[:, 4])
    assert x[0, 3, 96, 5] == 1.
    assert x[0, 3, 96, 3].item() == pytest.approx(1 / (1 + np.exp(-5.5)))
    buckets = start_dt_buckets(torch.tensor([[-1, 96]]), torch.tensor([96, 102, 120, 192, 216, 480]))
    assert not buckets[0, 0].any()
    assert buckets[0, 1].tolist() == [1, 7, 25, 97, 98, 122]


@pytest.mark.parametrize("device,amp", [("cpu", False), ("cpu", True), ("cuda", True)])
def test_planner_v2_cursor_causality_and_prefix_equivalence(device, amp):
    import torch
    from shirabe.sustain_plan import SongSustainPlan
    from shirabe.sustain_planner import PlannerHistory, build_teacher_forcing_targets

    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16")
    torch.manual_seed(345)
    model = _tiny_planner("S3")
    dec = model.decoder
    for name, p in dec.named_parameters():
        if model.is_v2_parameter("decoder." + name):
            torch.nn.init.normal_(p, std=0.2)  # A zero-init branch would pass a broken mask.
    n = 8 * 96
    model.to(device)
    enc = torch.randn(1, n, 32).to(device)
    mem = torch.randn(1, n // 4, 32).to(device)
    keep = torch.ones(1, n // 4, dtype=torch.bool, device=device)
    sim = torch.full((1, 8, 8), 0.8, device=device)
    events = [("a", "arc", 0, 144), ("b", "hold", 96, 132), ("c", "arc", 288, 348),
              ("d", "hold", 288, 336), ("e", "arc", 480, 552)]

    def teacher(seq):
        plan = SongSustainPlan.build(seq, bpm_at=lambda _: 150, song_id="toy", grid_sig="sig",
                                     constant=10., num_ticks=n)
        t = build_teacher_forcing_targets(plan, np.full(n, 36))
        args = [torch.from_numpy(t[key])[None] for key in ("ev_start", "ev_kind", "ev_end", "ev_slot_state")]
        args = [v.to(device) for v in args]
        hist = PlannerHistory(sim, torch.from_numpy(t["plan_refine_core"])[None, :, [0, 1, 2, 3, 5]].to(device))
        return model.forward_decoder(enc, mem, keep, *args, hist), args, hist

    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        full, (s, k, e, slots), truth = teacher(events)
        # Step 2: cursor bar 1 -> selected bar 3. Mutate its endpoint, replace/delete/insert the tail.
        for tail in ([], [("f", "hold", 384, 420)], [("a1", "hold", 420, 468), ("a2", "arc", 576, 672)],
                     [("g", "arc", 384, 480), ("h", "hold", 600, 648), ("i", "arc", 672, 744)]):
            changed, _, _ = teacher(events[:2] + [("c", "arc", 288, 372)] + tail)
            for head in ("start_logits", "kind_logits", "end_logits"):
                assert torch.equal(changed[head][:, 2], full[head][:, 2]), head
        jump, _, _ = teacher(events[:2] + [("x", "hold", 144, 240)])
        assert torch.equal(jump["start_logits"][:, 2], full["start_logits"][:, 2])

        prefix = PlannerHistory(sim, torch.zeros_like(truth.plan))
        ks, ke = dec.precompute_keys(enc)
        for i in range(len(events) + 1):
            prev = s[:, i-1:i] if i else torch.tensor([[-1]], device=device)
            cursor = prev.clamp_min(0) // 96
            assert torch.equal(prefix.project(cursor, 10.), truth.project(cursor, 10.))
            steps = dec.build_step_inputs(enc, s[:, :i], k[:, :i], e[:, :i], slots[:, :i+1])
            h = dec.decode_hidden(steps, mem, keep)[:, -1:]
            start = dec.start_logits(h, ks, prev, prefix)
            if device == "cpu" and not amp:
                torch.testing.assert_close(start, full["start_logits"][:, i:i+1], atol=1e-6, rtol=0.0)
            else:
                assert torch.equal(start, full["start_logits"][:, i:i+1])
            if i == len(events):
                break
            chosen = s[:, i:i+1]
            kind, hs, echo = dec.predict_kind(h, enc, chosen, prefix)
            assert torch.equal(echo, truth.project(chosen // 96, 10.))
            end, _ = dec.predict_end(hs, ke, chosen, k[:, i:i+1], echo)
            if device == "cpu" and not amp:
                torch.testing.assert_close(kind, full["kind_logits"][:, i:i+1], atol=1e-6, rtol=0.0)
                torch.testing.assert_close(end, full["end_logits"][:, i:i+1], atol=1e-6, rtol=0.0)
            else:
                assert torch.equal(kind, full["kind_logits"][:, i:i+1])
                assert torch.equal(end, full["end_logits"][:, i:i+1])
            prefix.commit(int(s[0, i]), int(k[0, i]), int(e[0, i]))
        assert torch.equal(prefix.plan, truth.plan)


def test_planner_history_cache_only_reuses_unchanged_visible_bars():
    import torch
    from shirabe.sustain_planner import KIND_ARC, PlannerHistory

    history = PlannerHistory(torch.ones(1, 3, 4), torch.zeros(1, 4 * 96, 5), first_bar=1)
    old = history.project_step(2, 10.0)
    history.commit(2 * 96, KIND_ARC, 3 * 96)
    assert history.project_step(2, 10.0) is old
    visible = history.project_step(3, 10.0)
    assert not torch.equal(visible, old)
    history.commit(96, KIND_ARC, 144)
    updated = history.project_step(3, 10.0)
    assert not torch.equal(updated, visible)
    assert torch.equal(updated, history.project(torch.tensor([[3]]), 10.0))


def test_planner_v2_warm_start_freezing_and_gradients():
    import torch
    from shirabe.sustain_planner import PlannerHistory
    from shirabe.cli.train_sustain_planner import planner_param_groups

    torch.manual_seed(18)
    v1 = _tiny_planner("v1")
    ckpt = {"model": v1.state_dict(), "model_config": v1.cfg.to_dict()}
    model = _tiny_planner("S3")
    with pytest.raises(ValueError, match="variant mismatch"):
        model.load_weights_from_checkpoint(ckpt)
    bad = {**ckpt, "model": dict(ckpt["model"])}
    del bad["model"]["decoder.q_start.weight"]
    with pytest.raises(ValueError, match="decoder.q_start.weight"):
        model.load_weights_from_checkpoint(bad, warm_start_v2=True)
    model.load_weights_from_checkpoint(ckpt, warm_start_v2=True)

    n = 384
    keep = torch.ones(2, n, dtype=torch.bool)
    keep[1, 192:] = False
    inputs = (torch.randn(2, n, 100), torch.randn(2, n // 2, 768), torch.randn(2, n, 8),
              torch.randn(2, n, 8), keep, keep, torch.tensor([9., 10.]), keep)
    s1, macro = torch.rand(2, 4, 4), torch.randn(2, 4, 10)
    with pytest.raises(ValueError, match="s1_sharp"):
        model.encode(*inputs)
    enc, mem, _, mask = model.encode(*inputs, s1, macro)
    enc0, mem0, _, mask0 = v1.encode(*inputs)
    torch.testing.assert_close(enc, enc0)
    assert not enc[1, 192:].any()
    starts = torch.tensor([[12, 120, 240], [0, 0, 0]])
    args = (starts, torch.zeros_like(starts), starts + 48, torch.zeros(2, 4, 7))
    hist = PlannerHistory(torch.ones(2, 4, 4), torch.rand(2, n, 5))
    out = model.forward_decoder(enc, mem, mask, *args, hist)
    baseline = v1.forward_decoder(enc0, mem0, mask0, *args)
    for key in out:
        torch.testing.assert_close(out[key], baseline[key])
    sum(x[0].square().mean() for x in out.values()).backward()
    for name, p in model.named_parameters():
        if model.is_v2_parameter(name):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    with torch.no_grad():
        model.decoder.start_dt_bias.bias.fill_(1.0)
        model.decoder.ref_start.weight.fill_(0.2)
        changed = model.forward_decoder(enc, mem, mask, *args, hist)["start_logits"]
        assert torch.equal(changed[..., -1], out["start_logits"][..., -1])
        assert not torch.equal(changed[..., :-1], out["start_logits"][..., :-1])

    for variant in ("S0-FT", "S1", "S2", "S3"):
        planner = _tiny_planner(variant)
        planner.load_weights_from_checkpoint(ckpt, warm_start_v2=True)
        groups = planner_param_groups(planner, freeze_backbone=True, weight_decay=0.05, new_lr_scale=5.)
        scales = {id(p): group["lr_scale"] for group in groups for p in group["params"]}
        for name, p in planner.named_parameters():
            assert p.requires_grad == name.startswith("decoder.")
            if p.requires_grad:
                assert scales[id(p)] == (5 if planner.is_v2_parameter(name) else 1)
        assert hasattr(planner.decoder, "start_dt_bias") == (variant in ("S1", "S3"))
        assert hasattr(planner.decoder, "ref_start") == (variant in ("S2", "S3"))


def test_planner_v2_safe_crop_preserves_endpoints_and_masks():
    from shirabe.sustain_plan import SongSustainPlan
    from shirabe.cli.train_sustain_planner import crop_planner_plan

    plan = SongSustainPlan.build(
        [(f"a{i}", "arc", 96 * i + 24, 96 * (i + 2)) for i in range(0, 155, 5)],
        bpm_at=lambda _: 150, song_id="toy", grid_sig="sig", constant=10., num_ticks=160 * 96,
        original_onsets=(360, 6000, 9600), invalid=((96 * 73, 96 * 75),),
    )
    rng = np.random.default_rng(180)
    for _ in range(20):
        cropped, lo = crop_planner_plan(plan, rng)
        assert lo % 96 == cropped.num_ticks % 96 == 0
        assert 64 <= cropped.num_ticks // 96 <= 144
        view = plan.window(lo, lo + cropped.num_ticks)
        assert not view.carry
        assert len(view.events) == len(cropped.events)
        local = cropped.window(0, cropped.num_ticks)
        for key in ("S_arc", "E_arc", "A_arc", "valid", "other_onset"):
            assert np.array_equal(getattr(view, key), getattr(local, key))


def test_planner_v2_echo_14ch_project_dot_and_kv_cache_parity():
    import torch
    from shirabe.sustain_plan import SongSustainPlan
    from shirabe.sustain_planner import (
        ECHO_FEAT_DIM_V2,
        PlannerHistory,
        build_teacher_forcing_targets,
        expand_echo_features,
    )

    torch.manual_seed(99)
    model = _tiny_planner("S2")
    assert model.cfg.echo_feat_dim == ECHO_FEAT_DIM_V2 == 14
    dec = model.decoder
    for name, p in dec.named_parameters():
        if model.is_v2_parameter("decoder." + name):
            torch.nn.init.normal_(p, std=0.2)
    n = 6 * 96
    enc = torch.randn(1, n, 32)
    mem = torch.randn(1, n // 4, 32)
    keep = torch.ones(1, n // 4, dtype=torch.bool)
    sim = torch.full((1, 6, 6), 0.75)
    events = [("a", "arc", 0, 144), ("b", "hold", 96, 132), ("c", "hold", 288, 336)]
    plan = SongSustainPlan.build(events, bpm_at=lambda _: 150, song_id="toy", grid_sig="sig", constant=10., num_ticks=n)
    t = build_teacher_forcing_targets(plan, np.full(n, 36))
    s, k, e, slots = [torch.from_numpy(t[key])[None] for key in ("ev_start", "ev_kind", "ev_end", "ev_slot_state")]
    truth = PlannerHistory(sim, torch.from_numpy(t["plan_refine_core"])[None, :, [0, 1, 2, 3, 5]])

    with torch.no_grad():
        # Verify 14-ch project_dot matches explicit expand_echo_features + einsum.
        echo = truth.project(s // 96, 10.0)
        feat = expand_echo_features(echo)
        assert feat.shape[-1] == 14
        w = torch.randn(1, s.size(1), 14)
        explicit = torch.einsum("bkf,bktf->bkt", w, feat)
        fused = truth.project_dot(s // 96, 10.0, w)
        torch.testing.assert_close(fused, explicit, atol=1e-5, rtol=1e-5)

        # Verify KV-cache step decoding matches full forward_decoder.
        from shirabe.sustain_planner import _sinusoidal_positions
        full = model.forward_decoder(enc, mem, keep, s, k, e, slots, truth)
        ks, ke = dec.precompute_keys(enc)
        cross_kvs, ca_mask = dec.precompute_cross_kv(mem, keep)
        sa_caches = [(None, None) for _ in dec.layers]
        pe = _sinusoidal_positions(len(events) + 2, dec.cfg.d_model, enc.device, enc.dtype)
        prefix = PlannerHistory(sim, torch.zeros_like(truth.plan))
        for i in range(len(events) + 1):
            if i == 0:
                prev_s = -1
                prev_ev = None
            else:
                prev_s = int(s[0, i - 1])
                same_prev = 1.0 if (i >= 2 and int(s[0, i - 1]) == int(s[0, i - 2])) else 0.0
                prev_ev = (prev_s, int(k[0, i - 1]), int(e[0, i - 1]), same_prev)
            step_in = dec.build_single_step_input(enc, slots[:, i : i + 1], pe[i : i + 1].unsqueeze(0), prev_ev)
            h_step, sa_caches = dec.decode_step_cached(step_in, cross_kvs, ca_mask, sa_caches)
            s_step = dec.start_logits_step(h_step, ks, prev_s, prefix)
            torch.testing.assert_close(s_step, full["start_logits"][:, i : i + 1], atol=1e-5, rtol=1e-5)
            if i == len(events):
                break
            si, ki, ei = int(s[0, i]), int(k[0, i]), int(e[0, i])
            k_step, hs_step, echo_step = dec.predict_kind_step(h_step, enc, si, prefix)
            e_step = dec.predict_end_step(hs_step, ke, si, ki, echo_step)
            torch.testing.assert_close(k_step, full["kind_logits"][:, i : i + 1], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(e_step, full["end_logits"][:, i : i + 1], atol=1e-5, rtol=1e-5)
            prefix.commit(si, ki, ei)


# ---------------------------------------------------------------------------
# ECHO-DUAL threshold, chunked lag1_same_copy, and bar-level repeat corruption
# ---------------------------------------------------------------------------


def test_v5_phase3_echo_min_sim_tightening_compat_and_kv_parity():
    import torch
    from shirabe.dataset import WindowVocab
    from shirabe.model import ShirabeModel

    torch.manual_seed(42)
    vocab = WindowVocab()

    # Source checkpoint (echo_min_sim=0.05)
    cfg_r3 = _tiny_model_cfg(
        whole_song_v5=True, v5_enable_global_enc=True, v5_enable_ssm_bias=True, v5_enable_mirror_value=True
    )
    assert cfg_r3.v5_echo_min_sim == pytest.approx(0.05)
    m_r3 = ShirabeModel(cfg_r3).eval()
    with torch.no_grad():
        for dl in m_r3.dec_layers:
            if dl.alpha_dir is not None:
                dl.alpha_dir.fill_(0.5)
                dl.alpha_mir.fill_(0.4)
                torch.nn.init.normal_(dl.echo_gate_proj.weight, std=0.2)
                dl.echo_gate_proj.bias.fill_(0.5)

    # Phase 3 target model tightens echo_min_sim -> 0.28 with ZERO new weight layers
    cfg_p3 = _tiny_model_cfg(
        whole_song_v5=True, v5_enable_global_enc=True, v5_enable_ssm_bias=True, v5_enable_mirror_value=True
    )
    cfg_p3.v5_echo_min_sim = 0.28
    m_p3 = ShirabeModel(cfg_p3).eval()
    ckpt_r3 = {
        "model": m_r3.state_dict(),
        "model_config": cfg_r3.to_dict(),
        "vocab_tokens": vocab.id_to_token,
    }
    notes = m_p3.load_v4_into_v5(ckpt_r3, vocab.id_to_token)
    assert notes["new_keys"] == []
    assert notes["dropped_keys"] == []
    assert notes["loaded_keys"] == len(m_p3.state_dict())

    inp = _make_tiny_v5_inputs(num_bars=8, batch_size=1, seed=88)
    dec_in = inp["dec_in"][:, :80]
    dec_seg = inp["dec_seg"][:, :80]
    L = dec_in.size(1)

    with torch.no_grad():
        # Case A: weak similarity 0.15 (between 0.05 and 0.28) -> suppressed by P3, active in R3
        inp["plan"].ssm_3ch.fill_(0.15)
        inp["plan"].s_max_src.fill_(0.15)
        ctx_r3 = m_r3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )
        ctx_r3_nomir = m_r3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"], disable_mirror_value=True,
        )
        lo_r3, _ = m_r3.decode(dec_in, dec_seg, ctx_r3, use_cache=False)
        lo_r3_nomir, _ = m_r3.decode(dec_in, dec_seg, ctx_r3_nomir, use_cache=False)
        assert float((lo_r3 - lo_r3_nomir).abs().max().item()) > 1e-4

        ctx_p3 = m_p3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )
        ctx_p3_nomir = m_p3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"], disable_mirror_value=True,
        )
        lo_p3, _ = m_p3.decode(dec_in, dec_seg, ctx_p3, use_cache=False)
        lo_p3_nomir, _ = m_p3.decode(dec_in, dec_seg, ctx_p3_nomir, use_cache=False)
        assert float((lo_p3 - lo_p3_nomir).abs().max().item()) == 0.0

        # Case B: strong similarity 0.65 (> 0.28) -> active in P3 + full-vs-static KV-cache parity
        inp["plan"].ssm_3ch.fill_(0.65)
        inp["plan"].s_max_src.fill_(0.65)
        ctx_strong = m_p3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )
        ctx_strong_nomir = m_p3.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"], disable_mirror_value=True,
        )
        lo_full, _ = m_p3.decode(dec_in, dec_seg, ctx_strong, use_cache=False)
        lo_nomir, _ = m_p3.decode(dec_in, dec_seg, ctx_strong_nomir, use_cache=False)
        assert float((lo_full - lo_nomir).abs().max().item()) > 1e-3

        kv = m_p3.allocate_static_kv_cache(1, L + 4, ctx_strong, dtype=torch.float32)
        pref_n = 6
        lo_p, kv = m_p3.decode(dec_in[:, :pref_n], dec_seg[:, :pref_n], ctx_strong, past_key_values=kv, use_cache=True, cache_pos=0)
        outs = [lo_p]
        for t in range(pref_n, L):
            lo_t, kv = m_p3.decode(
                dec_in[:, t : t + 1], dec_seg[:, t : t + 1], ctx_strong,
                position_ids=torch.tensor([[t]], dtype=torch.long),
                past_key_values=kv, use_cache=True, cache_pos=t,
            )
            outs.append(lo_t)
        lo_step = torch.cat(outs, dim=1)
        assert float((lo_full - lo_step).abs().max().item()) < 1e-4


def test_v5_phase3_lag1_same_copy_calibration_equivariance_selectivity_and_chunking():
    import torch
    from shirabe.dataset import IGNORE_INDEX, WindowVocab
    from shirabe.model import build_mirror_tok_lut
    from shirabe.x_calibration import (
        LAG1_GROUP_NONE,
        Lag1SameCopyConfig,
        build_lag1_same_copy_tables,
        build_lag1_same_copy_targets,
        compute_lag1_same_copy_loss,
    )

    vocab = WindowVocab()
    lut = build_mirror_tok_lut(vocab)
    cfg = Lag1SameCopyConfig(
        weight=2.0,
        min_count=2,
        lo_aud_sharp_thresh=0.1875,
        hi_rhy_f1_thresh=0.60,
        non_copy_margin=0.05,
        hi_lo_weight=1.0,
        non_copy_weight=1.0,
        all_excess_weight=0.5,
        sky_x_band_bins=2,
        skip_center_x=True,
    )
    tbl = build_lag1_same_copy_tables(vocab, cfg)

    prefix = _toks(vocab, ["BOS", "CONST_100", "BPM_5", "GEN_START"])
    # Bar 0: asymmetric TAP_1, symmetric double TAP_1+TAP_4, HOLD_START_2, ARC_START_0 X_10, ARCTAP X_8, center ARCTAP X_24
    bar0 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_1",
            "POS_12", "TAP_1", "TAP_4",
            "POS_24", "HOLD_START_2",
            "POS_36", "HOLD_END_2",
            "POS_48", "ARC_START_0", "X_10", "Y_20",
            "POS_60", "ARC_END_0",
            "POS_72", "ARCTAP", "X_8", "Y_24",
            "POS_84", "ARCTAP", "X_24", "Y_24",
        ],
    )
    # Bar 1: exact horizontal MIRROR of bar 0 (GT did NOT copy same direction!)
    bar1 = vocab.tokenizer.mirror_token_ids(bar0)
    # Bar 2: exact same-direction copy of bar 0 (lag=2 echo vs bar 0; mirror vs bar 1)
    bar2 = list(bar0)

    full = prefix + bar0 + bar1 + bar2 + [vocab.eos_id]
    dec_in = np.asarray(full[:-1], dtype=np.int64)
    labels = np.asarray(full[1:], dtype=np.int64)
    labels[: len(prefix) - 1] = IGNORE_INDEX
    dec_seg = np.zeros(len(dec_in), dtype=np.int64)
    dec_seg[len(prefix) - 1 :] = 1
    s1_sharp = np.zeros((3, 3), dtype=np.float32)  # loAud everywhere (0.0 < 0.1875)
    np.fill_diagonal(s1_sharp, 1.0)

    tgt = build_lag1_same_copy_targets(dec_in, dec_seg, labels, vocab, s1_sharp=s1_sharp)

    # 1. Verify symmetric double (POS_12 TAP_1/TAP_4) & center sky (POS_84 X_24) are excluded
    pos12_id = vocab.token_to_id["POS_12"]
    pos84_id = vocab.token_to_id["POS_84"]
    for i in range(len(dec_in)):
        if dec_in[i] == pos12_id:
            assert tgt["lag1_group"][i] == LAG1_GROUP_NONE
        if i > 0 and dec_in[i - 1] == pos84_id and dec_in[i] == vocab.token_to_id["ARCTAP"]:
            assert tgt["lag1_group"][i] == LAG1_GROUP_NONE

    # 2. Verify all matched events in bar 1 have y_same == 0 (since bar 1 is a mirror of bar 0) and hiRhy+loAud == True
    bar1_start = len(prefix) + len(bar0)
    bar2_start = bar1_start + len(bar1)
    bar1_active = tgt["lag1_group"][bar1_start:bar2_start] > 0
    assert int(bar1_active.sum()) == 5  # TAP_4, HOLD_START_3, ARC_START_1, ARC_START X_38, ARCTAP X_40
    assert (tgt["lag1_y_same"][bar1_start:bar2_start][bar1_active] == 0).all()
    assert tgt["lag1_hi_rhy_lo_aud"][bar1_start:bar2_start][bar1_active].all()

    # 3. Verify strict mirror equivariance of lag1_same_copy_loss
    torch.manual_seed(7)
    V = vocab.vocab_size
    logits = torch.randn((1, len(dec_in), V), requires_grad=True)
    valid_lbl = torch.from_numpy(labels != IGNORE_INDEX)[None]
    t_tgt = {k: torch.from_numpy(v)[None] for k, v in tgt.items()}
    loss_orig, aux_orig = compute_lag1_same_copy_loss(
        logits, valid_lbl, cfg, tbl,
        t_tgt["lag1_group"], t_tgt["lag1_same_bits"], t_tgt["lag1_prev_x"],
        t_tgt["lag1_y_same"], t_tgt["lag1_hi_rhy_lo_aud"],
    )
    assert float(loss_orig.item()) > 0.0
    loss_orig.backward()
    assert float(logits.grad.abs().sum().item()) > 0.0

    # Mirror entire sequence & permute logit vocabulary axis with mirror_tok_lut
    full_mir = prefix + vocab.tokenizer.mirror_token_ids(bar0 + bar1 + bar2) + [vocab.eos_id]
    dec_in_m = np.asarray(full_mir[:-1], dtype=np.int64)
    labels_m = np.asarray(full_mir[1:], dtype=np.int64)
    labels_m[: len(prefix) - 1] = IGNORE_INDEX
    tgt_m = build_lag1_same_copy_targets(dec_in_m, dec_seg, labels_m, vocab, s1_sharp=s1_sharp)
    t_tgt_m = {k: torch.from_numpy(v)[None] for k, v in tgt_m.items()}
    logits_mir = logits.detach().index_select(-1, lut)
    loss_mir, aux_mir = compute_lag1_same_copy_loss(
        logits_mir, valid_lbl, cfg, tbl,
        t_tgt_m["lag1_group"], t_tgt_m["lag1_same_bits"], t_tgt_m["lag1_prev_x"],
        t_tgt_m["lag1_y_same"], t_tgt_m["lag1_hi_rhy_lo_aud"],
    )
    assert torch.allclose(loss_orig.detach(), loss_mir, atol=1e-6)
    for k in ("lag1_hi_lo_loss", "lag1_non_copy_loss", "lag1_all_excess_loss"):
        assert torch.allclose(aux_orig[k].detach(), aux_mir[k], atol=1e-6)

    # 4. Never penalizes mirror predictions: put 100% probability mass on the mirrored tokens -> loss == 0
    logits_pure_mir = torch.full((1, len(dec_in), V), -20.0)
    for i in range(len(dec_in)):
        if labels[i] != IGNORE_INDEX:
            logits_pure_mir[0, i, labels[i]] = 20.0  # bar 1 & bar 2 labels are mirrors of their previous bar
    loss_pm, _ = compute_lag1_same_copy_loss(
        logits_pure_mir, valid_lbl, cfg, tbl,
        t_tgt["lag1_group"], t_tgt["lag1_same_bits"], t_tgt["lag1_prev_x"],
        t_tgt["lag1_y_same"], t_tgt["lag1_hi_rhy_lo_aud"],
    )
    assert float(loss_pm.item()) == pytest.approx(0.0, abs=1e-7)

    # 5. Invalid source bar masking: mark bar 0 as invalid -> bar 1 gets zero lag1 targets
    tgt_inv = build_lag1_same_copy_targets(
        dec_in, dec_seg, labels, vocab, s1_sharp=s1_sharp,
        invalid_source_bars=np.array([True, False, False], dtype=bool),
    )
    assert (tgt_inv["lag1_group"][bar1_start:bar2_start] == 0).all()
    assert (tgt_inv["lag1_group"][bar2_start:] > 0).any()

    # 6. Multi-chunk 16-bar pooling: 2 independent 16-bar chunks yield exact mean of single-chunk losses
    bars_32 = [bar0 if (b % 2 == 0) else bar1 for b in range(32)]
    full_32 = prefix + [t for bl in bars_32 for t in bl] + [vocab.eos_id]
    di_32 = np.asarray(full_32[:-1], dtype=np.int64)
    lb_32 = np.asarray(full_32[1:], dtype=np.int64)
    lb_32[: len(prefix) - 1] = IGNORE_INDEX
    seg_32 = np.zeros(len(di_32), dtype=np.int64)
    seg_32[len(prefix) - 1 :] = 1
    tb_32 = np.full(len(di_32), -1, dtype=np.int64)
    cb = -1
    for i in range(len(prefix) - 1, len(di_32)):
        if di_32[i] == vocab.bar_id:
            cb += 1
        tb_32[i] = cb
    s1_32 = np.eye(32, dtype=np.float32)
    tgt_32 = build_lag1_same_copy_targets(di_32, seg_32, lb_32, vocab, s1_sharp=s1_32)
    t32 = {k: torch.from_numpy(v)[None] for k, v in tgt_32.items()}
    log_32 = torch.randn((1, len(di_32), V))
    vl_32 = torch.from_numpy(lb_32 != IGNORE_INDEX)[None]
    cid_32 = torch.from_numpy(np.maximum(tb_32, 0) // 16)[None]
    vb_32 = torch.from_numpy(tb_32 >= 0)[None]
    loss_32, _ = compute_lag1_same_copy_loss(
        log_32, vl_32, cfg, tbl,
        t32["lag1_group"], t32["lag1_same_bits"], t32["lag1_prev_x"],
        t32["lag1_y_same"], t32["lag1_hi_rhy_lo_aud"],
        chunk_id=cid_32, total_chunks=2, valid_bar=vb_32,
    )
    # Compare against chunk 0 alone + chunk 1 alone
    m_c0 = (tb_32 >= 0) & (tb_32 < 16)
    m_c1 = tb_32 >= 16
    l_c0, _ = compute_lag1_same_copy_loss(
        log_32, vl_32 & torch.from_numpy(m_c0)[None], cfg, tbl,
        t32["lag1_group"], t32["lag1_same_bits"], t32["lag1_prev_x"],
        t32["lag1_y_same"], t32["lag1_hi_rhy_lo_aud"],
    )
    l_c1, _ = compute_lag1_same_copy_loss(
        log_32, vl_32 & torch.from_numpy(m_c1)[None], cfg, tbl,
        t32["lag1_group"], t32["lag1_same_bits"], t32["lag1_prev_x"],
        t32["lag1_y_same"], t32["lag1_hi_rhy_lo_aud"],
    )
    assert torch.allclose(loss_32, 0.5 * (l_c0 + l_c1), atol=1e-6)


def test_v5_phase3_bar_repeat_history_corrupt_carry_safety_and_supervision_masking():
    from shirabe.dataset import (
        IGNORE_INDEX,
        CarryState,
        WindowVocab,
        advance_carry_state,
        apply_bar_repeat_history_corrupt,
    )
    from shirabe.x_calibration import build_lag1_same_copy_targets

    vocab = WindowVocab()
    prefix = _toks(vocab, ["BOS", "CONST_100", "BPM_5", "GEN_START"])
    # Bar 0 (b-2): TAP_1 @0, ARCTAP X_10 Y_20 @24, closed HOLD_START_2..END_2 @48..72, closed ARC_0 @72..84
    bar0 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_1",
            "POS_24", "ARCTAP", "X_10", "Y_20",
            "POS_48", "HOLD_START_2",
            "POS_72", "HOLD_END_2", "ARC_START_0", "X_12", "Y_20",
            "POS_84", "ARC_MOVE_0", "EASE_s", "X_16", "Y_20", "ARC_END_0",
        ],
    )
    # Bar 1 (b-1): same rhythm positions, DIFFERENT placements (TAP_3, ARCTAP X_34, HOLD_4, ARC_1)
    bar1 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_3",
            "POS_24", "ARCTAP", "X_34", "Y_24",
            "POS_48", "HOLD_START_4",
            "POS_72", "HOLD_END_4", "ARC_START_1", "X_36", "Y_20",
            "POS_84", "ARC_MOVE_1", "EASE_s", "X_32", "Y_20", "ARC_END_1",
        ],
    )
    # Bar 2 (b): genuine break variation (TAP_4, ARCTAP X_42, HOLD_1) -> bar 1 should be rewritten to mimic bar 0
    bar2 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_4",
            "POS_24", "ARCTAP", "X_42", "Y_16",
            "POS_48", "HOLD_START_1",
            "POS_72", "HOLD_END_1",
        ],
    )
    # Bar 3..5: carried hold across bar 4 boundary (must NEVER corrupt carried lanes!)
    bar3 = _toks(vocab, ["BAR", "POS_0", "TAP_1", "POS_24", "TAP_2", "POS_48", "HOLD_START_1"])
    bar4 = _toks(vocab, ["BAR", "POS_0", "TAP_3", "POS_24", "TAP_4", "POS_48", "HOLD_END_1"])
    bar5 = _toks(vocab, ["BAR", "POS_0", "TAP_2", "POS_24", "TAP_1"])

    bars = [bar0, bar1, bar2, bar3, bar4, bar5]
    carries: list[CarryState] = []
    cur_c = CarryState()
    for seg in bars:
        carries.append(cur_c)
        cur_c = advance_carry_state(cur_c, seg, vocab)

    full = prefix + [t for sl in bars for t in sl] + [vocab.eos_id]
    dec_in = np.asarray(full[:-1], dtype=np.int64)
    labels = np.asarray(full[1:], dtype=np.int64)
    labels[: len(prefix) - 1] = IGNORE_INDEX
    dec_seg = np.zeros(len(dec_in), dtype=np.int64)
    dec_seg[len(prefix) - 1 :] = 1
    role_t = np.zeros(len(dec_in), dtype=np.int64)
    role_l = np.ones((len(dec_in), 3), dtype=bool)
    other_m = np.ones(len(dec_in), dtype=bool)

    rng = np.random.default_rng(123)
    d_out, l_out, rt_out, rl_out, om_out, n_corr = apply_bar_repeat_history_corrupt(
        dec_in, labels, role_t, role_l, other_m,
        prefix_len=len(prefix),
        carry_before_bars=carries,
        vocab=vocab,
        prob=1.0,
        max_bars=4,
        mirror_ratio=0.0,  # pure same-direction synthetic repeat
        rng=rng,
    )
    assert n_corr >= 1
    assert len(d_out) == len(dec_in)
    # Exact BAR and POS structure preserved
    assert np.array_equal(d_out == vocab.bar_id, dec_in == vocab.bar_id)
    for pid in vocab.pos_ids:
        assert np.array_equal(d_out == pid, dec_in == pid)

    # CarryState after EVERY bar must remain bit-identical to ground truth!
    bar_starts = np.flatnonzero(d_out[len(prefix) :] == vocab.bar_id) + len(prefix)
    bar_ends = np.append(bar_starts[1:], len(d_out))
    chk_c = CarryState()
    for b in range(len(bars)):
        assert chk_c == carries[b], f"CarryState broken entering bar {b}"
        chk_c = advance_carry_state(chk_c, d_out[int(bar_starts[b]) : int(bar_ends[b])].tolist(), vocab)

    # Check bar 1 was rewritten to mimic bar 0 and its internal supervision is 100% masked
    s1, e1 = int(bar_starts[1]), int(bar_ends[1])
    s2, e2 = int(bar_starts[2]), int(bar_ends[2])
    seg1 = d_out[s1:e1].tolist()
    assert vocab.token_to_id["TAP_1"] in seg1
    assert vocab.token_to_id["X_10"] in seg1
    assert vocab.token_to_id["HOLD_START_2"] in seg1 and vocab.token_to_id["HOLD_END_2"] in seg1
    assert vocab.token_to_id["ARC_START_0"] in seg1 and vocab.token_to_id["ARC_END_0"] in seg1
    assert (l_out[s1 : e1 - 1] == IGNORE_INDEX).all()
    assert (rt_out[s1:e1] == IGNORE_INDEX).all()
    assert (~rl_out[s1:e1]).all()
    assert (~om_out[s1 : e1 - 1]).all()
    # Bar 2 (the break variation bar) retains 100% of its real GT labels untouched
    assert np.array_equal(l_out[s2:e2], labels[s2:e2])

    # lag1_same_copy targets on bar 2 now see synthetic bar 1 (TAP_1 / X_10 / HOLD_2) vs GT bar 2 (TAP_4 / X_42 / HOLD_1)
    s1_mat = np.eye(len(bars), dtype=np.float32)
    lag1 = build_lag1_same_copy_targets(d_out, dec_seg, l_out, vocab, s1_sharp=s1_mat)
    b2_active = lag1["lag1_group"][s2:e2] > 0
    assert int(b2_active.sum()) == 3  # TAP_4, ARCTAP X_42, HOLD_START_1
    assert (lag1["lag1_y_same"][s2:e2][b2_active] == 0).all()
    # Bar 1 itself has masked labels so zero lag1 targets leak from corrupted bar 1
    assert (lag1["lag1_group"][s1 : e1 - 1] == 0).all()


@pytest.mark.parametrize("v5", [False, True])
def test_cuda_graph_decode_matches_incremental_cache(v5):
    import torch
    from shirabe.eval_metrics import _DecodeGraph, _state_tensors
    from shirabe.model import ShirabeModel
    from shirabe.rhythm_conditioning import PlanBatch

    if not torch.cuda.is_available():
        pytest.skip("CUDA graph replay requires CUDA")
    torch.manual_seed(73)
    cfg = _tiny_model_cfg(whole_song_v5=v5, v5_enable_global_enc=v5, v5_enable_ssm_bias=v5,
                          v5_enable_mirror_value=v5)
    model = ShirabeModel(cfg).cuda().eval()
    data = _make_tiny_v5_inputs(num_bars=12, batch_size=2, with_ssm=v5)
    ids, seg = data["dec_in"].cuda(), data["dec_seg"].cuda()
    plan = PlanBatch.from_batch(vars(data["plan"]), "cuda")
    with torch.inference_mode():
        for layer in model.dec_layers:
            if v5 and layer.alpha_dir is not None:
                layer.alpha_dir.fill_(0.4)
                layer.alpha_mir.fill_(0.3)
        ctx = model.encode(*(data[key].cuda() for key in (
            "acoustic", "mert", "meta", "enc_region_ids", "enc_padding_mask", "const_ids")), plan=plan)
        capacity = 560
        valid = torch.zeros(2, capacity, dtype=torch.bool, device="cuda")
        valid[:, :9] = True
        valid[0, :2] = False

        def prefill():
            kv = model.allocate_static_kv_cache(2, capacity, ctx, dtype=torch.float32)
            return model.decode(ids[:, :9], seg[:, :9], ctx, past_key_values=kv,
                                use_cache=True, cache_pos=0)[1]

        eager, captured = prefill(), prefill()
        graph = _DecodeGraph(model, ctx, None, captured, valid, torch.ones_like(seg[:, :1]), None)
        # Include non-contiguous valid keys and force recapture at the bucket boundary.
        for t, slot in enumerate([*range(9, 45), 511, 512, 513], start=9):
            if slot == 511:
                for cache in (eager, captured):
                    cache.length = slot
                for (k, v), _ in eager:
                    k[:, :, 45:511].zero_()
                    v[:, :, 45:511].zero_()
                for buffers in (eager.k_echo_bufs, eager.v_mir_bufs):
                    for buf in buffers or ():
                        if buf is not None:
                            buf[:, :, 45:511].zero_()
            valid[:, slot] = True
            step = ids[:, t:t + 1]
            pos = torch.full_like(step, slot)
            expected, eager, hidden = model.decode(
                step, seg[:, t:t + 1], ctx, self_attn_mask=valid[:, None, None, :slot + 1],
                position_ids=pos, past_key_values=eager, use_cache=True, cache_pos=slot,
                return_hidden=True, assume_nonneg_q_bars=True)
            actual, state = graph.step(step, pos, slot)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state, hidden, atol=2e-5, rtol=2e-5)
            for a, b in zip(_state_tensors(captured.time_state), _state_tensors(eager.time_state), strict=True):
                torch.testing.assert_close(a, b)


def test_planner_v2_hold_bias_and_summary_str():
    import torch
    from shirabe.beat_grid import BeatGrid
    from shirabe.sustain_planner import (
        PlannerSamplingConfig,
        sample_sustain_plan,
    )

    cfg0 = PlannerSamplingConfig(stop_bias=2.0, hold_bias=0.0)
    assert "hb=" not in cfg0.summary_str()
    cfg_pos = PlannerSamplingConfig(stop_bias=2.0, hold_bias=0.25)
    assert "hb=+0.25" in cfg_pos.summary_str()

    torch.manual_seed(11)
    model = _tiny_planner("S2")
    mert, ac = _make_synthetic_song(8, seed=13)
    meta = np.zeros((768, 8), dtype=np.float32)
    meta[:, 6] = 1.0
    rhy = np.zeros((768, 8), dtype=np.float32)
    rhy[::24, 0] = 1.0
    rhy_avail = np.ones((768,), dtype=np.bool_)
    orig_hard = np.zeros((768,), dtype=np.bool_)
    grid = BeatGrid.from_segments_dicts([{"start_ms": 0.0, "bpm": 150.0, "start_beat": 0.0, "beats_per_bar": 4.0}])

    # Strong positive vs negative hold_bias must decisively shift Hold vs Arc choice
    p_hi, _ = sample_sustain_plan(
        model,
        acoustic=ac, mert=mert, meta=meta,
        rhythm_8ch=rhy, rhythm_avail=rhy_avail, orig_hard=orig_hard,
        constant=10.0, grid=grid, tick_shift=0, song_id="syn", grid_sig="g0",
        sampling_cfg=PlannerSamplingConfig(seed=42, stop_bias=-2.0, hold_bias=12.0, start_temperature=0.5, kind_temperature=0.5),
        device=torch.device("cpu"),
    )
    p_lo, _ = sample_sustain_plan(
        model,
        acoustic=ac, mert=mert, meta=meta,
        rhythm_8ch=rhy, rhythm_avail=rhy_avail, orig_hard=orig_hard,
        constant=10.0, grid=grid, tick_shift=0, song_id="syn", grid_sig="g0",
        sampling_cfg=PlannerSamplingConfig(seed=42, stop_bias=-2.0, hold_bias=-12.0, start_temperature=0.5, kind_temperature=0.5),
        device=torch.device("cpu"),
    )
    assert len(p_hi.events) > 0 and len(p_lo.events) > 0
    assert all(ev.kind == "hold" for ev in p_hi.events)
    assert sum(ev.kind == "arc" for ev in p_lo.events) > sum(ev.kind == "hold" for ev in p_lo.events)


def test_excess_and_subbar_loop_calibration():
    import torch
    from shirabe.dataset import IGNORE_INDEX, WindowVocab
    from shirabe.x_calibration import (
        ArcCalibrationConfig,
        SubbarLoopConfig,
        XCalibrationConfig,
        build_arc_calibration_tables,
        build_subbar_loop_tables,
        build_subbar_loop_targets,
        build_x_calibration_tables,
        compute_subbar_loop_loss,
        compute_v4_training_loss,
    )

    vocab = WindowVocab()
    # 1. Exact 3-point Sky X, 3-point Arc X, and extreme-Y masks
    x_cfg = XCalibrationConfig(dist_weight=0.0, three_point_excess_weight=2.0, dist_min_count=2)
    x_tbl = build_x_calibration_tables(vocab, x_cfg)
    assert int(x_tbl.three_point_mask.sum().item()) == 3  # exact bins {12, 24, 36} (x=0.0, 0.5, 1.0)

    arc_cfg = ArcCalibrationConfig(
        arc_x_dist_weight=0.0,
        arc_y_dist_weight=0.0,
        arc_three_x_excess_weight=2.0,
        arc_extreme_y_excess_weight=1.5,
        dist_min_count=2,
    )
    arc_tbl = build_arc_calibration_tables(vocab, arc_cfg)
    assert int(arc_tbl.x_three_point_mask.sum().item()) == 3
    assert int(arc_tbl.y_extreme_mask.sum().item()) == 2  # exact {0, 24} (y=0.0, 1.0)

    # 2. Sub-bar loop targets: covers BOTH symmetric & asymmetric 2-step TAP ping-pong AND 2-step ARC_MOVE oscArc
    prefix = _toks(vocab, ["BOS", "CONST_100", "BPM_5", "GEN_START"])
    # Bar 0: asymmetric tap loop 1->2->1->3 (3rd tap repeats 1, 4th tap breaks -> y_loop=[1, 0])
    #        plus symmetric arc oscArc X_12 -> X_36 -> X_12 (loops!) -> X_20 (breaks!)
    bar0 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_1",
            "POS_12", "TAP_2",
            "POS_24", "TAP_1",
            "POS_36", "TAP_3",
            "POS_48", "ARC_START_0", "X_12", "Y_24",
            "POS_60", "ARC_MOVE_0", "EASE_s", "X_36", "Y_0",
            "POS_72", "ARC_MOVE_0", "EASE_s", "X_12", "Y_24",
            "POS_84", "ARC_MOVE_0", "EASE_s", "X_20", "Y_12", "ARC_END_0",
        ],
    )
    # Bar 1: symmetric tap ping-pong 1->4->1->4 (loops twice) + non-3pt Sky ARCTAPs
    bar1 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "TAP_1",
            "POS_12", "TAP_4",
            "POS_24", "TAP_1",
            "POS_36", "TAP_4",
            "POS_48", "ARCTAP", "X_18", "Y_20",
            "POS_72", "ARCTAP", "X_30", "Y_20",
        ],
    )
    full = prefix + bar0 + bar1 + [vocab.eos_id]
    dec_in = np.asarray(full[:-1], dtype=np.int64)
    labels = np.asarray(full[1:], dtype=np.int64)
    labels[: len(prefix) - 1] = IGNORE_INDEX
    dec_seg = np.zeros(len(dec_in), dtype=np.int64)
    dec_seg[len(prefix) - 1 :] = 1

    sl_cfg = SubbarLoopConfig(weight=1.0, tap_weight=1.5, arc_osc_weight=2.0, min_count=1)
    sl_tbl = build_subbar_loop_tables(vocab, sl_cfg)
    tgt = build_subbar_loop_targets(dec_in, dec_seg, labels, vocab)
    tap_pos = np.flatnonzero(tgt["subbar_group"] == 1)
    arc_pos = np.flatnonzero(tgt["subbar_group"] == 2)
    assert len(tap_pos) == 4  # 2 in bar0 + 2 in bar1
    assert tgt["subbar_y_loop"][tap_pos].tolist() == [1, 0, 1, 1]
    assert len(arc_pos) == 2  # POS_72 (loops to X_12) & POS_84 (breaks to X_20)
    assert tgt["subbar_y_loop"][arc_pos].tolist() == [1, 0]

    # Mirror equivariance of subbar loop targets & loss
    mir_full = prefix + vocab.tokenizer.mirror_token_ids(bar0 + bar1) + [vocab.eos_id]
    m_dec_in = np.asarray(mir_full[:-1], dtype=np.int64)
    m_labels = np.asarray(mir_full[1:], dtype=np.int64)
    m_labels[: len(prefix) - 1] = IGNORE_INDEX
    m_tgt = build_subbar_loop_targets(m_dec_in, dec_seg, m_labels, vocab)
    assert np.array_equal(tgt["subbar_group"], m_tgt["subbar_group"])
    assert np.array_equal(tgt["subbar_y_loop"], m_tgt["subbar_y_loop"])

    # One-sided behavior: when predicted loop prob <= GT rate, loss == 0; when over-predicting loop, loss > 0
    V = vocab.vocab_size
    logits_lo = torch.zeros((1, len(dec_in), V), dtype=torch.float32)
    # Suppress looping TAP_1 and X_12 below GT rate -> zero loss
    logits_lo[0, tap_pos, vocab.token_to_id["TAP_1"]] = -6.0
    logits_lo[0, tap_pos, vocab.token_to_id["TAP_4"]] = -6.0
    logits_lo[0, arc_pos, vocab.token_to_id["X_12"]] = -6.0
    t_dict = {k: torch.from_numpy(v).unsqueeze(0) for k, v in tgt.items()}
    valid_lbl = torch.from_numpy(labels != IGNORE_INDEX).unsqueeze(0)
    zero_loss, _ = compute_subbar_loop_loss(logits_lo, valid_lbl, sl_cfg, sl_tbl, **t_dict)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-6)

    # Over-predicting loop & 3-point collapse triggers positive finite gradient
    logits_hi = torch.zeros((1, len(dec_in), V), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        logits_hi[0, :, vocab.token_to_id["X_24"]] = 8.0
        logits_hi[0, :, vocab.token_to_id["Y_4"]] = 8.0
        for p in tap_pos:
            ln = int(tgt["subbar_target_idx"][p]) + 1
            logits_hi[0, p, vocab.token_to_id[f"TAP_{ln}"]] = 10.0
        for p in arc_pos:
            xb = int(tgt["subbar_target_idx"][p])
            logits_hi[0, p, vocab.token_to_id[f"X_{xb}"]] = 10.0

    # End-to-end compute_v4_training_loss wiring with all new R2 terms
    tb = torch.full((1, len(dec_in)), -1, dtype=torch.long)
    cur = -1
    for i in range(len(prefix) - 1, len(dec_in)):
        if int(dec_in[i]) == vocab.bar_id:
            cur += 1
        tb[0, i] = cur
    tot, aux = compute_v4_training_loss(
        logits_hi,
        torch.from_numpy(dec_in).unsqueeze(0),
        torch.from_numpy(labels).unsqueeze(0),
        None,
        0.0,
        x_cfg,
        x_tbl,
        arc_cfg,
        arc_tbl,
        tok_bar=tb,
        chunk_bars=16,
        subbar_cfg=sl_cfg,
        subbar_tables=sl_tbl,
        subbar_targets=t_dict,
    )
    assert float(aux["arctap_3pt_excess_loss"].item()) > 0.0
    assert float(aux["arc_3pt_x_excess_loss"].item()) > 0.0
    assert float(aux["arc_01_y_excess_loss"].item()) > 0.0
    assert float(aux["subbar_tap_loop_loss"].item()) > 0.0
    assert float(aux["subbar_arc_osc_loss"].item()) > 0.0
    assert torch.isfinite(tot)
    tot.backward()
    assert float(logits_hi.grad.abs().sum().item()) > 0.0


def test_anti_twitch_weights_and_complexity_sampling():
    from shirabe.dataset import (
        ChartItem,
        IGNORE_INDEX,
        WindowVocab,
        apply_arc_anti_twitch_weights,
        compute_whole_song_sample_weights,
    )

    vocab = WindowVocab()
    prefix = _toks(vocab, ["BOS", "CONST_100", "BPM_5", "GEN_START"])
    # 200 BPM -> 1 bar = 1200ms -> 1 tick = 12.5ms
    # POS_0 ARC_START_0
    # POS_24 ARC_MOVE_0 EASE_s (normal 24t=300ms -> 1.0)
    # POS_27 ARC_MOVE_0 EASE_si (<6t=37.5ms curved micro-twitch -> 0.25)
    # POS_27 ARC_MOVE_0 EASE_s (1st 0ms snap -> 1.0)
    # POS_27 ARC_MOVE_0 EASE_s (2nd 0ms snap -> 1.0)
    # POS_27 ARC_MOVE_0 EASE_s (3rd 0ms snap -> 0.50)
    bar0 = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "ARC_START_0", "X_12", "Y_20",
            "POS_24", "ARC_MOVE_0", "EASE_s", "X_24", "Y_16",
            "POS_27", "ARC_MOVE_0", "EASE_si", "X_30", "Y_12",
            "POS_27", "ARC_MOVE_0", "EASE_s", "X_36", "Y_12",
            "POS_27", "ARC_MOVE_0", "EASE_s", "X_36", "Y_24",
            "POS_27", "ARC_MOVE_0", "EASE_s", "X_24", "Y_24",
            "ARC_END_0",
        ],
    )
    full = prefix + bar0 + [vocab.eos_id]
    dec_in = np.asarray(full[:-1], dtype=np.int64)
    labels = np.asarray(full[1:], dtype=np.int64)
    labels[: len(prefix) - 1] = IGNORE_INDEX
    dec_seg = np.zeros(len(dec_in), dtype=np.int64)
    dec_seg[len(prefix) - 1 :] = 1
    tick_ms = np.arange(96, dtype=np.float32) * 12.5

    w = apply_arc_anti_twitch_weights(
        np.ones(len(dec_in), dtype=np.float32),
        dec_in, labels, vocab, tick_ms, 0,
        anti_twitch_weight=0.25,
        multi_snap_weight=0.50,
    )
    move_idx = np.flatnonzero(labels == vocab.token_to_id["ARC_MOVE_0"])
    assert len(move_idx) == 5
    # Move 0 (24t normal): untouched 1.0
    assert w[move_idx[0]] == pytest.approx(1.0)
    # Move 1 (3t curved micro-twitch): downweighted to 0.25 (including EASE/X/Y following it)
    assert w[move_idx[1]] == pytest.approx(0.25)
    assert w[move_idx[1] + 1] == pytest.approx(0.25)
    # Move 2 & 3 (1st & 2nd 0ms staircase snaps): preserved at 1.0
    assert w[move_idx[2]] == pytest.approx(1.0)
    assert w[move_idx[3]] == pytest.approx(1.0)
    # Move 4 (3rd 0ms snap in chain): downweighted to 0.50
    assert w[move_idx[4]] == pytest.approx(0.50)

    # Mirror equivariance
    m_full = prefix + vocab.tokenizer.mirror_token_ids(bar0) + [vocab.eos_id]
    m_labels = np.asarray(m_full[1:], dtype=np.int64)
    m_labels[: len(prefix) - 1] = IGNORE_INDEX
    wm = apply_arc_anti_twitch_weights(
        np.ones(len(dec_in), dtype=np.float32),
        np.asarray(m_full[:-1], dtype=np.int64),
        m_labels,
        vocab,
        tick_ms,
        0,
        anti_twitch_weight=0.25,
        multi_snap_weight=0.50,
    )
    assert np.allclose(w[len(prefix) - 1 :], wm[len(prefix) - 1 :])

    # Complexity + BPM sampling weights distinguish simple slow 9.5 vs complex high-BPM 10.5
    def _dummy_chart(cid: str, const: float, bpm: float, bar_toks: list[int]) -> ChartItem:
        return ChartItem(
            chart_key=cid,
            song_id=cid,
            diff_class=2,
            diff_name="FTR",
            split="train",
            chart_constant=const,
            bpm_base=bpm,
            num_bars=1,
            tick_shift=0,
            audio_offset=0,
            audio_duration_sec=10.0,
            feature_path=Path("dummy.npz"),
            grid_segments=[],
            const_tid=vocab.token_to_id["CONST_100"],
            bar_slices=[np.asarray(bar_toks, dtype=np.int64)],
            carry_before_bar=[],
            invalid_ticks=(),
        )

    simple_bar = _toks(vocab, ["BAR", "POS_0", "TAP_1", "POS_48", "ARCTAP", "X_24", "Y_24"])
    complex_bar = _toks(
        vocab,
        [
            "BAR",
            "POS_0", "HOLD_START_1",
            "POS_24", "HOLD_START_4", "ARC_START_0", "X_4", "Y_20",
            "POS_48", "HOLD_END_1", "ARCTAP", "X_18", "Y_20",
            "POS_60", "ARCTAP", "X_30", "Y_16",
            "POS_72", "HOLD_END_4", "ARC_MOVE_0", "EASE_s", "X_44", "Y_12", "ARC_END_0",
        ],
    )
    charts = [
        _dummy_chart("c_simple", 9.5, 160.0, simple_bar),
        _dummy_chart("c_complex", 10.5, 220.0, complex_bar),
    ]
    from types import SimpleNamespace
    from shirabe.sustain_plan import PlannedSustain, SongSustainPlan

    sp_simple = SongSustainPlan(song_id="c_simple", grid_sig="g0", constant=9.5, num_ticks=96, events=())
    sp_complex = SongSustainPlan(
        song_id="c_complex",
        grid_sig="g0",
        constant=10.5,
        num_ticks=96,
        events=(
            PlannedSustain("h1", "hold", 0, 48, 0),
            PlannedSustain("a1", "arc", 24, 72, 1),
        ),
    )
    stub_ds = SimpleNamespace(
        vocab=vocab,
        charts=charts,
        sustain_plans=[sp_simple, sp_complex],
    )
    sw = compute_whole_song_sample_weights(
        stub_ds,  # type: ignore[arg-type]
        constant_weights=[{"min": 9.0, "max": 9.9, "weight": 1.0}, {"min": 10.0, "max": 10.9, "weight": 1.8}],
        bpm_weights=[{"min": 0.0, "max": 184.9, "weight": 1.0}, {"min": 205.0, "max": 999.0, "weight": 1.35}],
        complexity_weights={
            "double_hold_or_mixed": 1.20,
            "out_of_bounds_arc": 1.15,
            "rich_sky_x": 1.15,
        },
        max_song_weight_ratio=4.0,
    )
    assert sw[0] == pytest.approx(1.0)
    assert sw[1] == pytest.approx(1.8 * 1.35 * 1.20, rel=1e-3)


def test_v5_echo_min_lag_bars_parity_and_short_lag_blocking() -> None:
    """Verify `v5_echo_min_lag_bars` keeps full vs static KV-Cache bit-identical and blocks lag < min_lag echoes."""
    import dataclasses
    import torch
    from shirabe.model import ShirabeModel

    num_bars = 12
    torch.manual_seed(2026)
    cfg = dataclasses.replace(
        _tiny_model_cfg(
            whole_song_v5=True,
            v5_enable_global_enc=True,
            v5_enable_ssm_bias=True,  # ssm_bias_proj stays zero-init so Pre-RoPE Echo branch is isolated!
            v5_enable_mirror_value=True,
        ),
        v5_echo_min_lag_bars=8,
        v5_echo_min_sim=0.10,
    )
    model = ShirabeModel(cfg).eval()
    model.set_reference_fp32(True)
    with torch.no_grad():
        for dl in model.dec_layers:
            if dl.alpha_mir is not None and dl.alpha_dir is not None and dl.echo_ssm_proj is not None:
                dl.alpha_dir.fill_(0.6)
                dl.alpha_mir.fill_(0.4)
                torch.nn.init.normal_(dl.echo_ssm_proj.weight, std=0.5)
                torch.nn.init.normal_(dl.echo_gate_proj.weight, std=0.2)

    inp = _make_tiny_v5_inputs(num_bars=num_bars, batch_size=1, seed=314)
    dec_in = inp["dec_in"][:, :96]
    dec_seg = inp["dec_seg"][:, :96]
    L = dec_in.size(1)

    with torch.no_grad():
        ctx = model.encode(
            inp["acoustic"], inp["mert"], inp["meta"], inp["enc_region_ids"], inp["enc_padding_mask"],
            inp["const_ids"], plan=inp["plan"],
        )
        logits_full, _ = model.decode(dec_in, dec_seg, ctx, use_cache=False)

        # Single-step static KV-Cache parity
        kv = model.allocate_static_kv_cache(1, L + 4, ctx, dtype=torch.float32)
        lo_p, kv = model.decode(dec_in[:, :4], dec_seg[:, :4], ctx, past_key_values=kv, use_cache=True, cache_pos=0)
        outs = [lo_p]
        for t in range(4, L):
            pos_t = torch.tensor([[t]], dtype=torch.long)
            lo_t, kv = model.decode(
                dec_in[:, t : t + 1], dec_seg[:, t : t + 1], ctx,
                position_ids=pos_t, past_key_values=kv, use_cache=True, cache_pos=t,
            )
            outs.append(lo_t)
        assert float((logits_full - torch.cat(outs, dim=1)).abs().max().item()) < 1e-4

        # Short-lag blocking check: mutating ssm_3ch at lag=4 (< min_lag=8) must have ZERO effect on decode,
        # whereas mutating ssm_3ch at lag=9 (>= min_lag=8) MUST change decode logits when bar 9 is present.
        ssm_mut_short = ctx.ssm_3ch.clone()
        for b in range(4, num_bars):
            ssm_mut_short[:, b, b - 4, :] = 0.95
        ctx_short = dataclasses.replace(ctx, ssm_3ch=ssm_mut_short)
        lo_short, _ = model.decode(dec_in, dec_seg, ctx_short, use_cache=False)
        assert float((logits_full - lo_short).abs().max().item()) == 0.0
