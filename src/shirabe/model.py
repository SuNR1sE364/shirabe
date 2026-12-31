"""Stage 3 dual-branch beat-aligned Encoder-Decoder Transformer for Arcaea chart generation (Shirabe)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .audio_features import ACOUSTIC_DIM, MERT_DIM, META_DIM
from .audio_ssm import MACRO_SUMMARY_DIM
from .dataset import STRUCT_LOCAL_LAGS, WindowVocab
from .rhythm_conditioning import DecoderLinear, EncoderContext, PlanBatch, RhythmConditioning, ScanState

# 10 music-lag buckets: {0, 1, 2, 3..4, 5..8, 9..16, 17..32, 33..48, 49..64, 65+}
_LAG_UPPER_EDGES = (0, 1, 2, 4, 8, 16, 32, 48, 64)
NUM_LAG_BUCKETS = len(_LAG_UPPER_EDGES) + 1  # 10


@dataclass
class ModelConfig:
    vocab_size: int = 350
    pad_id: int = 0
    acoustic_dim: int = ACOUSTIC_DIM
    mert_dim: int = MERT_DIM
    meta_dim: int = META_DIM
    d_model: int = 512
    nhead: int = 8
    enc_layers: int = 4
    dec_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_enc_len: int = 240  # 10 bars * 24 frames/bar (legacy V3/V4 only)
    max_dec_len: int = 1024
    num_regions: int = 4    # left_ctx, target, right_ctx, pad

    # Optional R4-A / V3 / V4 fields. Default values preserve legacy checkpoints.
    rhythm_conditioned: bool = False
    ctx_left_bars: int = 2
    time_bars: int = 0
    time_bar_id: int = -1
    time_pos_start: int = -1
    enable_soft_hints: bool = False
    sustain_conditioned: bool = False
    melody_96_dim: int = 128

    # Shirabe-1 whole-song architecture switches (all False by default for V3/V4 compatibility)
    whole_song: bool = False
    enable_global_enc: bool = False
    enable_ssm_bias: bool = False
    enable_mirror_value: bool = False
    rope_theta_enc: float = 10000.0
    rope_theta_dec: float = 50000.0
    enc_window_frames: int = 384      # 16 bars * 24 fpb
    global_enc_layers: int = 2
    global_max_full_bars: int = 180   # >180 bars auto-switches 4 fpb global layers to W_4=512 window
    global_window_frames: int = 512   # 128 bars * 4 fpb
    cross_window_bars: int = 8        # +/-8 bars (17 bars = 408 enc_24 frames)
    mirror_bottleneck: int = 128
    mirror_start_layer: int = 2       # Decoder layers 2..5 (0-indexed)
    enable_struct_tokens: bool = False
    enable_local_echo: bool = False
    local_echo_lags: tuple[int, ...] = STRUCT_LOCAL_LAGS
    local_echo_pos_tol: int = 6
    echo_min_sim: float = 0.05        # Sharpened s_max activation floor for ECHO-DUAL (0.05=Phase1; 0.25-0.30=Phase3)
    echo_min_lag_bars: int = 2        # Min bar distance (b_q - b_k) for Pre-RoPE Past-Echo branch (2=legacy; 16=cross-section only)
    kv_max_ctx_tokens: int = 6144
    kv_target_keep: int = 4608
    kv_keep_recent_bars: int = 32
    enable_struct_head: bool = False

    def __post_init__(self) -> None:
        if type(self.enable_struct_head) is not bool:
            raise ValueError("enable_struct_head must be a boolean")
        if self.enable_struct_head:
            if not (self.enable_struct_tokens and self.enable_ssm_bias):
                raise ValueError("STRUCT head requires STRUCT tokens and SSM bias")
            if type(self.echo_min_lag_bars) is not int or self.echo_min_lag_bars < 1:
                raise ValueError("STRUCT head requires a positive echo_min_lag_bars")

    def resolve_soft_hints(self, override: bool | None) -> bool:
        enabled = self.enable_soft_hints if override is None else override
        if enabled and not self.rhythm_conditioned:
            raise ValueError("Soft hints require a V3 checkpoint")
        if self.sustain_conditioned and not self.rhythm_conditioned:
            raise ValueError("V4 sustain_conditioned requires rhythm_conditioned=True")
        if self.whole_song and not (self.rhythm_conditioned and self.sustain_conditioned):
            raise ValueError("Shirabe-1 whole_song requires rhythm_conditioned=True and sustain_conditioned=True")
        if self.enable_struct_tokens:
            if not self.whole_song or not self.rhythm_conditioned:
                raise ValueError("STRUCT requires whole-song rhythm conditioning")
            WindowVocab.for_model_config(self)
        if self.enable_local_echo:
            if not self.enable_struct_tokens or not self.enable_mirror_value:
                raise ValueError("Local Echo requires STRUCT and mirror values")
            if not self.local_echo_lags or not set(self.local_echo_lags) <= set(STRUCT_LOCAL_LAGS):
                raise ValueError("Invalid local Echo lags")
            if self.local_echo_pos_tol < 0:
                raise ValueError("Invalid local Echo position tolerance")
        if (self.enable_global_enc or self.enable_ssm_bias or self.enable_mirror_value) and not self.whole_song:
            raise ValueError("Whole-song sub-module flags require whole_song=True")
        return enabled

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        legacy_map = {
            "whole_song_v5": "whole_song",
            "v5_enable_global_enc": "enable_global_enc",
            "v5_enable_ssm_bias": "enable_ssm_bias",
            "v5_enable_mirror_value": "enable_mirror_value",
            "v5_rope_theta_enc": "rope_theta_enc",
            "v5_rope_theta_dec": "rope_theta_dec",
            "v5_enc_window_frames": "enc_window_frames",
            "v5_global_enc_layers": "global_enc_layers",
            "v5_global_max_full_bars": "global_max_full_bars",
            "v5_global_window_frames": "global_window_frames",
            "v5_cross_window_bars": "cross_window_bars",
            "v5_mirror_bottleneck": "mirror_bottleneck",
            "v5_mirror_start_layer": "mirror_start_layer",
            "v5_echo_min_sim": "echo_min_sim",
            "v5_echo_min_lag_bars": "echo_min_lag_bars",
            "v5_kv_max_ctx_tokens": "kv_max_ctx_tokens",
            "v5_kv_target_keep": "kv_target_keep",
            "v5_kv_keep_recent_bars": "kv_keep_recent_bars",
            "v5_1_enable_struct_tokens": "enable_struct_tokens",
            "v5_1_enable_struct_head": "enable_struct_head",
            "v5_1_enable_local_echo": "enable_local_echo",
            "v5_1_local_echo_lags": "local_echo_lags",
            "v5_1_local_echo_pos_tol": "local_echo_pos_tol",
        }
        valid = set(cls.__dataclass_fields__)
        normalized: dict[str, Any] = {}
        for k, v in data.items():
            mapped = legacy_map.get(k, k)
            if mapped in valid and (mapped not in normalized or k == mapped):
                normalized[mapped] = v
        if "local_echo_lags" in normalized and isinstance(normalized["local_echo_lags"], list):
            normalized["local_echo_lags"] = tuple(int(x) for x in normalized["local_echo_lags"])
        return cls(**normalized)


def _build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def _compute_rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int,
    theta: float,
    dtype: torch.dtype,
    inv_freq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE (cos, sin) of shape (B, 1, T, head_dim // 2) for arbitrary integer positions."""
    if inv_freq is None:
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=position_ids.device, dtype=torch.float32) / float(head_dim))
        )
    freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq[None, None, :]
    cos = freqs.cos().to(dtype).unsqueeze(1)
    sin = freqs.sin().to(dtype).unsqueeze(1)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor x of shape (B, H, T, head_dim)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def build_mirror_tok_lut(vocab: WindowVocab | None = None) -> torch.Tensor:
    """Build exact involutive horizontal mirror LUT over WindowVocab (`lut[lut[t]] == t`)."""
    v = vocab if vocab is not None else WindowVocab()
    lut = [v.token_to_id[v.tokenizer._mirror_single_token(tok)] for tok in v.id_to_token]
    t = torch.tensor(lut, dtype=torch.long)
    if not torch.equal(t[t], torch.arange(v.vocab_size, dtype=torch.long)):
        raise RuntimeError("mirror_tok_lut is not a strict involution")
    return t


def _build_lag_and_period_tables(
    num_bars: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (lag_bucket[B, B], mod_period[B, B, 3], causal_strict[B, B])."""
    b = torch.arange(num_bars, device=device)
    db = b[:, None] - b[None, :]
    causal_strict = db > 0
    db_pos = db.clamp_min(0)
    edges = torch.tensor(_LAG_UPPER_EDGES, device=device)
    bucket = torch.bucketize(db_pos, edges, right=False)
    mod_p = torch.stack(
        (
            causal_strict & ((db_pos % 4) == 0),
            causal_strict & ((db_pos % 8) == 0),
            causal_strict & ((db_pos % 16) == 0),
        ),
        dim=-1,
    ).float()
    return bucket, mod_p, causal_strict


def _build_pos_3tbl() -> torch.Tensor:
    """Static (3, 96, 96) beat-anchor alignment masks: exact tick, <=6 ticks (1/16 beat), same beat."""
    p = torch.arange(96)
    dp = (p[:, None] - p[None, :]).abs()
    return torch.stack(
        (
            (dp == 0).float(),
            (dp <= 6).float(),
            ((p[:, None] // 24) == (p[None, :] // 24)).float(),
        ),
        dim=0,
    )


class DualBranchAudioFrontend(nn.Module):
    """Fuses 96-frame/bar acoustic+meta (stride 4) and 48-frame/bar MERT (stride 2) to 24 frames/bar."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        half_d = cfg.d_model // 2
        if half_d * 2 != cfg.d_model:
            raise ValueError(f"d_model must be even, got {cfg.d_model}")

        self.use_pos_enc = not bool(cfg.whole_song)
        in_a = cfg.acoustic_dim + cfg.meta_dim
        self.norm_a = nn.LayerNorm(in_a)
        self.proj_a = nn.Linear(in_a, half_d)
        self.conv_a = nn.Sequential(
            nn.Conv1d(half_d, half_d, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(half_d, half_d, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )

        self.norm_m = nn.LayerNorm(cfg.mert_dim)
        self.proj_m = nn.Linear(cfg.mert_dim, half_d)
        self.conv_m = nn.Sequential(
            nn.Conv1d(half_d, half_d, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        self.fuse_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.fuse_norm = nn.LayerNorm(cfg.d_model)
        self.region_emb = nn.Embedding(cfg.num_regions, cfg.d_model)
        self.const_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

        if self.use_pos_enc:
            self.register_buffer("pos_enc", _build_sinusoidal_pe(cfg.max_enc_len, cfg.d_model), persistent=False)

    def forward(
        self,
        acoustic: torch.Tensor,
        mert: torch.Tensor,
        meta: torch.Tensor,
        enc_region_ids: torch.Tensor,
        const_emb: torch.Tensor,
    ) -> torch.Tensor:
        xa = torch.cat([acoustic, meta], dim=-1)
        xa = self.proj_a(self.norm_a(xa)).transpose(1, 2)
        xa = self.conv_a(xa).transpose(1, 2)

        xm = self.proj_m(self.norm_m(mert)).transpose(1, 2)
        xm = self.conv_m(xm).transpose(1, 2)

        if xa.shape[1] != xm.shape[1]:
            raise ValueError(f"Downsampled branch length mismatch: acoustic={xa.shape[1]}, mert={xm.shape[1]}")

        L = xa.shape[1]
        x = self.fuse_norm(self.fuse_proj(torch.cat([xa, xm], dim=-1)))
        if self.use_pos_enc:
            x = x + self.pos_enc[:L].unsqueeze(0).to(x.dtype)
        x = x + self.region_emb(enc_region_ids)
        x = x + self.const_proj(const_emb).unsqueeze(1)
        return self.dropout(x)


class PreLNEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop1(self.out_proj(attn_out))

        h2 = self.norm2(x)
        x = x + self.resid_drop2(self.fc2(self.ffn_drop(F.gelu(self.fc1(h2)))))
        return x


class ShiftedWindowRoPEEncoderLayer(nn.Module):
    """Whole-song 24-fpb bidirectional encoder layer: non-wrapping Shifted-Window Attention + RoPE.

    Parameter names match `PreLNEncoderLayer` 1:1 for seamless warm-start from V4 checkpoints.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        window_size: int = 384,
        shift_size: int = 0,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.rope_theta = float(rope_theta)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Args: x (B, L, D), valid_mask (B, L) bool True where non-padded."""
        B, L, D = x.shape
        W = self.window_size
        h = self.norm1(x)
        pad_left = self.shift_size if self.shift_size > 0 else 0
        rem = (L + pad_left) % W
        pad_right = (W - rem) % W

        hp = F.pad(h, (0, 0, pad_left, pad_right))
        Lp = hp.size(1)
        n_win = Lp // W
        hw = hp.view(B * n_win, W, D)

        qkv = self.qkv(hw).view(B * n_win, W, 3, self.nhead, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        pos = torch.arange(W, device=x.device).unsqueeze(0)
        cos, sin = _compute_rope_cos_sin(pos, self.head_dim, self.rope_theta, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if valid_mask is None:
            vm = torch.ones((B, L), device=x.device, dtype=torch.bool)
        else:
            vm = valid_mask
        vp = F.pad(vm, (pad_left, pad_right), value=False).view(B * n_win, W)
        if bool(vp.all()):
            attn_mask = None
        else:
            # Guard any completely-padded window so SDPA never sees an all-False key row
            all_bad = ~vp.any(dim=-1, keepdim=True)
            if bool(all_bad.any()):
                vp = vp | all_bad
            attn_mask = vp[:, None, None, :]

        ao = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        ao = ao.transpose(1, 2).contiguous().view(B, Lp, D)[:, pad_left : pad_left + L, :]
        x = x + self.resid_drop1(self.out_proj(ao))

        h2 = self.norm2(x)
        x = x + self.resid_drop2(self.fc2(self.ffn_drop(F.gelu(self.fc1(h2)))))
        return x


class Global4fpbRoPEEncoderLayer(nn.Module):
    """Whole-song 4-fpb global bidirectional encoder layer with RoPE and zero-init bidirectional S1 bias.

    Automatically switches to non-wrapping Shifted-Window (`W_4=512` = 128 bars) when `B_bars > max_full_bars`.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        rope_theta: float = 10000.0,
        max_full_bars: int = 180,
        window_frames: int = 512,
        shift_frames: int = 0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        if window_frames % 4 != 0 or shift_frames % 4 != 0:
            raise ValueError(f"4-fpb window/shift must be multiples of 4: {window_frames}/{shift_frames}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.rope_theta = float(rope_theta)
        self.max_full_bars = int(max_full_bars)
        self.window_frames = int(window_frames)
        self.shift_frames = int(shift_frames)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)
        self.ssm_scale = nn.Parameter(torch.zeros(nhead))

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        s1_sharp: torch.Tensor,
        valid_beats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args: x (B, B_bars*4, D), s1_sharp (B, B_bars, B_bars), valid_beats (B, B_bars*4) bool."""
        B, L4, D = x.shape
        B_bars = L4 // 4
        h = self.norm1(x)
        vm = torch.ones((B, L4), device=x.device, dtype=torch.bool) if valid_beats is None else valid_beats

        if B_bars <= self.max_full_bars:
            qkv = self.qkv(h).view(B, L4, 3, self.nhead, self.head_dim)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
            pos = torch.arange(L4, device=x.device).unsqueeze(0)
            cos, sin = _compute_rope_cos_sin(pos, self.head_dim, self.rope_theta, q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            s_4 = s1_sharp.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
            bias = s_4[:, None, :, :].to(q.dtype) * self.ssm_scale[None, :, None, None].to(q.dtype)
            if not bool(vm.all()):
                all_bad = ~vm.any(dim=-1, keepdim=True)
                v_safe = vm | all_bad
                bias = bias.masked_fill(~v_safe[:, None, None, :], float("-inf"))

            ao = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
            )
            ao = ao.transpose(1, 2).contiguous().view(B, L4, D)
        else:
            # Ultra-long song (>180 bars): non-wrapping W_4=512 (128 bars) shifted-window RoPE + local S1 block
            W = self.window_frames
            W_bars = W // 4
            pad_left = self.shift_frames
            rem = (L4 + pad_left) % W
            pad_right = (W - rem) % W
            pl_b, pr_b = pad_left // 4, pad_right // 4

            hp = F.pad(h, (0, 0, pad_left, pad_right))
            Lp = hp.size(1)
            n_win = Lp // W
            hw = hp.view(B * n_win, W, D)

            qkv = self.qkv(hw).view(B * n_win, W, 3, self.nhead, self.head_dim)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
            pos = torch.arange(W, device=x.device).unsqueeze(0)
            cos, sin = _compute_rope_cos_sin(pos, self.head_dim, self.rope_theta, q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            s1_pad = F.pad(s1_sharp, (pl_b, pr_b, pl_b, pr_b), value=0.0)
            s_blocks = [
                s1_pad[:, wi * W_bars : (wi + 1) * W_bars, wi * W_bars : (wi + 1) * W_bars]
                for wi in range(n_win)
            ]
            # Order matches (B * n_win, W_bars, W_bars)
            s_blk = torch.stack(s_blocks, dim=1).reshape(B * n_win, W_bars, W_bars)
            s_4 = s_blk.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
            bias = s_4[:, None, :, :].to(q.dtype) * self.ssm_scale[None, :, None, None].to(q.dtype)

            vp = F.pad(vm, (pad_left, pad_right), value=False).view(B * n_win, W)
            if not bool(vp.all()):
                all_bad = ~vp.any(dim=-1, keepdim=True)
                v_safe = vp | all_bad
                bias = bias.masked_fill(~v_safe[:, None, None, :], float("-inf"))

            ao = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
            )
            ao = ao.transpose(1, 2).contiguous().view(B, Lp, D)[:, pad_left : pad_left + L4, :]

        x = x + self.resid_drop1(self.out_proj(ao))
        h2 = self.norm2(x)
        x = x + self.resid_drop2(self.fc2(self.ffn_drop(F.gelu(self.fc1(h2)))))
        return x


def _write_cache(buf: torch.Tensor, value: torch.Tensor, pos: int, index: torch.Tensor | None) -> None:
    """The sequence dimension is penultimate for KV, last for token metadata."""
    dim = 2 if buf.ndim == 4 else 1
    if index is None:
        buf.narrow(dim, pos, value.size(dim)).copy_(value)
    else:
        buf.index_copy_(dim, index, value.to(buf.dtype))


class PreLNDecoderLayer(nn.Module):
    """Pre-LN Transformer Decoder layer with optional self & cross KV caching (V3/V4)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        # Masked self-attention
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = DecoderLinear(d_model, 3 * d_model)
        self.self_out = DecoderLinear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        # Cross-attention to audio encoder memory
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = DecoderLinear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = DecoderLinear(d_model, d_model)
        self.resid_drop2 = nn.Dropout(dropout)

        # FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.fc1 = DecoderLinear(d_model, dim_feedforward)
        self.fc2 = DecoderLinear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)
        self.resid_drop3 = nn.Dropout(dropout)

    def project_cross_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = memory.shape
        kv = self.cross_kv(memory).view(B, S, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        return k.transpose(1, 2), v.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        cross_attn_mask: torch.Tensor | None = None,
        self_attn_mask: torch.Tensor | None = None,
        is_causal_self: bool = True,
        past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        cache_pos: int | None = None,
        cache_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape

        # 1. Self-Attention
        h = self.norm1(x)
        qkv = self.self_qkv(h).view(B, T, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if past_self_kv is not None and cache_pos is not None:
            k_buf, v_buf = past_self_kv
            end_pos = cache_pos + T
            _write_cache(k_buf, k, cache_pos, cache_index)
            _write_cache(v_buf, v, cache_pos, cache_index)
            k_attn = k_buf[:, :, :end_pos, :]
            v_attn = v_buf[:, :, :end_pos, :]
            new_self_kv = (k_buf, v_buf) if use_cache else None
        else:
            if past_self_kv is not None:
                k = torch.cat([past_self_kv[0], k], dim=2)
                v = torch.cat([past_self_kv[1], v], dim=2)
            k_attn, v_attn = k, v
            new_self_kv = (k, v) if use_cache else None

        self_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=self_attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=(is_causal_self and self_attn_mask is None),
        )
        self_out = self_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.resid_drop1(self.self_out(self_out))

        # 2. Cross-Attention
        h2 = self.norm2(x)
        cq = self.cross_q(h2).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        if past_cross_kv is None:
            ck, cv = self.project_cross_kv(memory)
        else:
            ck, cv = past_cross_kv
        new_cross_kv = (ck, cv) if use_cache else None

        cross_out = F.scaled_dot_product_attention(
            cq,
            ck,
            cv,
            attn_mask=cross_attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        cross_out = cross_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.resid_drop2(self.cross_out(cross_out))

        # 3. FFN
        h3 = self.norm3(x)
        x = x + self.resid_drop3(self.fc2(self.ffn_drop(F.gelu(self.fc1(h3)))))
        return x, new_self_kv, new_cross_kv


class WholeSongDecoderLayer(nn.Module):
    """Shirabe-1 causal decoder layer with RoPE, fast zero-atomic Audio-SSM/Lag/Pos bias,
    Mirror-View Value (Layer 2-5), and multi-scale +/-8b enc_24 + global enc_1 Cross-Attention.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        *,
        rope_theta: float = 50000.0,
        cross_window_bars: int = 8,
        enable_global_cross: bool = True,
        enable_ssm_bias: bool = True,
        enable_mirror_value: bool = False,
        mirror_bottleneck: int = 128,
        echo_min_sim: float = 0.05,
        echo_min_lag_bars: int = 2,
        struct_routing: bool = False,
        local_lags: tuple[int, ...] = (),
        local_pos_tol: int = 6,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        if not 0.0 <= float(echo_min_sim) < 1.0:
            raise ValueError(f"echo_min_sim must be in [0, 1), got {echo_min_sim}")
        if int(echo_min_lag_bars) < 1:
            raise ValueError(f"echo_min_lag_bars must be >= 1, got {echo_min_lag_bars}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.rope_theta = float(rope_theta)
        self.cross_window_bars = int(cross_window_bars)
        self.enable_global_cross = bool(enable_global_cross)
        self.enable_ssm_bias = bool(enable_ssm_bias)
        self.enable_mirror_value = bool(enable_mirror_value)
        self.echo_min_sim = float(echo_min_sim)
        self.echo_min_lag_bars = int(echo_min_lag_bars)
        self.struct_routing = struct_routing
        self.local_lags = local_lags
        self.local_pos_tol = local_pos_tol

        # Core Transformer weights (names match PreLNDecoderLayer 1:1)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = DecoderLinear(d_model, 3 * d_model)
        self.self_out = DecoderLinear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = DecoderLinear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = DecoderLinear(d_model, d_model)
        self.resid_drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.fc1 = DecoderLinear(d_model, dim_feedforward)
        self.fc2 = DecoderLinear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)
        self.resid_drop3 = nn.Dropout(dropout)

        # Cross-Attention relative bar bias for +/-cross_window_bars enc_24 (zero-init)
        self.cross_rel_bar_emb = nn.Embedding(2 * self.cross_window_bars + 1, nhead)

        # Optional global enc_1 residual cross-attention with zero-init per-head gate
        if self.enable_global_cross:
            self.cross_global_bias_proj = DecoderLinear(4, nhead, bias=False)
            self.global_cross_gate = nn.Parameter(torch.zeros(nhead))
        else:
            self.cross_global_bias_proj = None
            self.global_cross_gate = None

        # Optional bar-level pre-projected dual-axis Audio-SSM / Music-Lag / Beat-Pos bias (zero-init)
        if self.enable_ssm_bias:
            self.ssm_bias_proj = DecoderLinear(3, nhead, bias=False)
            self.lag_bias_emb = nn.Embedding(NUM_LAG_BUCKETS, nhead)
            self.period_bias_proj = DecoderLinear(3, nhead, bias=False)
            self.pos_ssm_scale = nn.Parameter(torch.zeros(3, nhead))
        else:
            self.ssm_bias_proj = None
            self.lag_bias_emb = None
            self.period_bias_proj = None
            self.pos_ssm_scale = None

        self.register_buffer(
            "rope_inv_freq",
            1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))),
            persistent=False,
        )

        # Optional Decoupled Pre-RoPE Past-Echo Dual-View Induction Branch (Layer 2-5):
        # Attends strictly to past audio-similar bars (b_k <= b_q - 2 & s_max_src > 0.05) with zero RoPE
        # decay and zero local-bar contamination, reading BOTH direct (v) and mirrored (v_mir) views
        # through context-gated, strictly zero-init residual gates (alpha_dir, alpha_mir).
        if self.enable_mirror_value:
            if not self.enable_ssm_bias:
                raise ValueError("WholeSongDecoderLayer enable_mirror_value=True requires enable_ssm_bias=True")
            self.echo_head_dim = 16
            echo_qk_dim = nhead * self.echo_head_dim
            self.mir_ln = nn.LayerNorm(d_model)
            self.mir_down = DecoderLinear(d_model, mirror_bottleneck)
            self.mir_up = DecoderLinear(mirror_bottleneck, d_model)
            self.echo_q = DecoderLinear(d_model, echo_qk_dim, bias=False)
            self.echo_k = DecoderLinear(d_model, echo_qk_dim, bias=False)
            self.echo_ssm_proj = DecoderLinear(3, nhead, bias=False)
            self.echo_pos_scale = nn.Parameter(torch.zeros(3, nhead))
            self.echo_gate_proj = DecoderLinear(d_model, 2 * nhead)
            self.alpha_dir = nn.Parameter(torch.zeros(nhead))
            self.alpha_mir = nn.Parameter(torch.zeros(nhead))
            if local_lags:
                self.echo_loc_q = DecoderLinear(d_model, echo_qk_dim, bias=False)
                self.echo_loc_k = DecoderLinear(d_model, echo_qk_dim, bias=False)
                self.echo_loc_pos_scale = nn.Parameter(torch.tensor([[3.0], [1.0], [0.5]]).repeat(1, nhead))
                self.echo_loc_gate_proj = DecoderLinear(d_model, 2 * nhead)
                self.alpha_loc_dir = nn.Parameter(torch.zeros(nhead))
                self.alpha_loc_mir = nn.Parameter(torch.zeros(nhead))
        else:
            self.echo_head_dim = 0
            self.mir_ln = None
            self.mir_down = None
            self.mir_up = None
            self.echo_q = None
            self.echo_k = None
            self.echo_ssm_proj = None
            self.echo_pos_scale = None
            self.echo_gate_proj = None
            self.alpha_dir = None
            self.alpha_mir = None

    def _echo_sources(self, scores, past_lag):
        if self.struct_routing:
            valid = (scores >= self.echo_min_sim) & (scores > 0)
        else:
            valid = scores > self.echo_min_sim
        return past_lag.unsqueeze(0) & valid

    def _local_echo(self, h, values, qb, qp, kb, kp, struct, pos_table, sim,
                    key_buffer, cache_pos, cache_index, mask, disable_mirror, disabled):
        batch, length, _ = h.shape
        q = self.echo_loc_q(h).view(batch, length, self.nhead, 16).transpose(1, 2)
        k = self.echo_loc_k(h).view(batch, length, self.nhead, 16).transpose(1, 2)
        if cache_pos is not None:
            if key_buffer is None:
                raise ValueError("Missing local Echo K cache")
            _write_cache(key_buffer, k, cache_pos, cache_index)
            k = key_buffer[:, :, :cache_pos + length]
        if disabled:
            return 0.0
        delta = qb.unsqueeze(-1) - kb.unsqueeze(1)
        allowed = torch.zeros_like(delta, dtype=torch.bool)
        for lag in self.local_lags:
            index = STRUCT_LOCAL_LAGS.index(lag) + 1
            allowed |= (delta == lag) & ((struct == index) | (struct == 6)).unsqueeze(-1)
        source_valid = sim.diagonal(dim1=1, dim2=2).gather(1, kb.clamp_min(0)) > 0
        allowed &= ((kb >= 0) & source_valid & (kp >= 0)).unsqueeze(1)
        allowed &= (qp >= 0).unsqueeze(-1) & ((qp.unsqueeze(-1) - kp.unsqueeze(1)).abs() <= self.local_pos_tol)
        if mask is not None and mask.dtype == torch.bool:
            allowed &= mask if mask.ndim == 2 else mask[:, 0]
        has_valid = allowed.any(-1, keepdim=True).unsqueeze(1)
        table = torch.einsum("kij,kh->hij", pos_table.to(q.dtype), self.echo_loc_pos_scale.to(q.dtype))
        if length == 1:
            bias = table[:, qp.clamp(0, 95).unsqueeze(-1), kp.clamp(0, 95).unsqueeze(1)].permute(1, 0, 2, 3)
        else:
            dt = q.dtype
            pos_oh_q = F.one_hot(qp.clamp(0, 95), 96).to(dt)
            pos_oh_k_t = F.one_hot(kp.clamp(0, 95), 96).to(dt).transpose(1, 2)
            bias = torch.matmul(pos_oh_q.unsqueeze(1), torch.matmul(table.unsqueeze(0), pos_oh_k_t.unsqueeze(1)))
        bias.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
        bias.masked_fill_(~has_valid, 0.0)
        result = F.scaled_dot_product_attention(q, k, values, attn_mask=bias,
                                                dropout_p=self.dropout_p if self.training else 0.0)
        del bias
        direct, mirror = result.split(self.head_dim, dim=-1)
        gates = torch.sigmoid(self.echo_loc_gate_proj(h).view(batch, length, 2, self.nhead))
        weights = gates.permute(0, 3, 1, 2).to(q.dtype)
        out = direct * weights[..., :1] * self.alpha_loc_dir.tanh().to(q.dtype)[None, :, None, None]
        if not disable_mirror:
            out = out + mirror * weights[..., 1:] * self.alpha_loc_mir.tanh().to(q.dtype)[None, :, None, None]
        return out * has_valid

    def zero_init_whole_song_gates(self) -> None:
        """Strictly zero-initialize Whole-song residual output gates & main attention biases.

        For the Decoupled Past-Echo Dual-View branch, `alpha_dir`, `alpha_mir`, and `echo_gate_proj`
        are strictly zero-initialized (preserving exact Step-0 zero perturbation), while `echo_ssm_proj`
        and `echo_pos_scale` start with sharp bar+beat alignment priors so Step-0 gradients on
        `alpha_dir` / `alpha_mir` point directly at exact past echo ticks.
        """
        nn.init.zeros_(self.cross_rel_bar_emb.weight)
        if self.cross_global_bias_proj is not None:
            nn.init.zeros_(self.cross_global_bias_proj.weight)
        if self.global_cross_gate is not None:
            nn.init.zeros_(self.global_cross_gate)
        if self.ssm_bias_proj is not None:
            nn.init.zeros_(self.ssm_bias_proj.weight)
        if self.lag_bias_emb is not None:
            nn.init.zeros_(self.lag_bias_emb.weight)
        if self.period_bias_proj is not None:
            nn.init.zeros_(self.period_bias_proj.weight)
        if self.pos_ssm_scale is not None:
            nn.init.zeros_(self.pos_ssm_scale)
        if self.alpha_dir is not None:
            nn.init.zeros_(self.alpha_dir)
        if self.alpha_mir is not None:
            nn.init.zeros_(self.alpha_mir)
        if self.echo_gate_proj is not None:
            nn.init.zeros_(self.echo_gate_proj.weight)
            if self.echo_gate_proj.bias is not None:
                nn.init.zeros_(self.echo_gate_proj.bias)
        if self.echo_ssm_proj is not None:
            nn.init.constant_(self.echo_ssm_proj.weight, 2.0)
        if self.echo_pos_scale is not None:
            with torch.no_grad():
                prior = torch.tensor([[3.0], [1.0], [0.5]], dtype=self.echo_pos_scale.dtype, device=self.echo_pos_scale.device)
                self.echo_pos_scale.copy_(prior.expand_as(self.echo_pos_scale))

    def project_cross_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = memory.shape
        kv = self.cross_kv(memory).view(B, S, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        return k.transpose(1, 2), v.transpose(1, 2)

    def _compute_bar_bias_table(
        self,
        ssm_3ch: torch.Tensor,
        lag_bucket: torch.Tensor,
        mod_period: torch.Tensor,
        causal_bar: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Project bar-level (B, B_bars, B_bars) features -> (B, H, B_bars, B_bars)."""
        assert self.ssm_bias_proj is not None and self.lag_bias_emb is not None and self.period_bias_proj is not None
        # Strictly zero out non-past SSM channels (b_k >= b_q) so same-bar diagonal never leaks SSM bias
        ssm_past = ssm_3ch.to(dtype) * causal_bar[None, :, :, None].to(dtype)
        bar_tbl = (
            self.ssm_bias_proj(ssm_past)
            + self.lag_bias_emb(lag_bucket).to(dtype).unsqueeze(0)
            + self.period_bias_proj(mod_period.to(dtype)).unsqueeze(0)
        )
        return bar_tbl.permute(0, 3, 1, 2).contiguous()

    def _build_self_bias_train(
        self,
        bar_oh: torch.Tensor,
        bar_oh_t: torch.Tensor,
        pos_oh: torch.Tensor,
        pos_oh_t: torch.Tensor,
        ssm_3ch: torch.Tensor,
        s_tok_past: torch.Tensor,
        lag_bucket: torch.Tensor,
        mod_period: torch.Tensor,
        causal_bar: torch.Tensor,
        pos_3tbl: torch.Tensor,
        causal_tok: torch.Tensor,
        self_attn_mask: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Zero-atomic Tensor Core one-hot GEMM self-bias (8x faster backward than gather, bit-identical)."""
        assert self.pos_ssm_scale is not None
        bar_tbl = self._compute_bar_bias_table(ssm_3ch, lag_bucket, mod_period, causal_bar, dtype)
        bias = torch.matmul(bar_oh.unsqueeze(1), torch.matmul(bar_tbl, bar_oh_t.unsqueeze(1)))
        pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dtype), self.pos_ssm_scale.to(dtype))
        p_tok = torch.matmul(pos_oh.unsqueeze(1), torch.matmul(pos_h.unsqueeze(0), pos_oh_t.unsqueeze(1)))
        bias.add_(p_tok.mul_(s_tok_past.unsqueeze(1)))
        del p_tok
        bias.masked_fill_(causal_tok[None, None, :, :], float("-inf"))
        if self_attn_mask is not None:
            if self_attn_mask.dtype == torch.bool:
                bias = bias.masked_fill(~self_attn_mask, float("-inf"))
            else:
                bias = bias + self_attn_mask.to(dtype)
        return bias

    def precompute_static_cache(
        self,
        ck: torch.Tensor,
        cv: torch.Tensor,
        enc_keep_mask: torch.Tensor | None,
        B_bars: int,
        dtype: torch.dtype,
        *,
        ssm_3ch: torch.Tensor | None = None,
        lag_bucket: torch.Tensor | None = None,
        mod_period: torch.Tensor | None = None,
        causal_bar: torch.Tensor | None = None,
        pos_3tbl: torch.Tensor | None = None,
        s1_sharp: torch.Tensor | None = None,
        sp4_sharp: torch.Tensor | None = None,
        enc_pad_bars: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Precompute song-invariant bias tables & padded enc_24 KV once per song for zero-overhead decoding."""
        B, H, S, Dh = ck.shape
        W = self.cross_window_bars
        n24 = B_bars * 24
        device = ck.device

        # 1. Padded enc_24 K/V for zero-sync fixed-408-frame batched single-step gather
        ck_24 = ck[:, :, :n24, :].view(B, H, B_bars, 24, Dh).permute(0, 2, 1, 3, 4).contiguous()
        cv_24 = cv[:, :, :n24, :].view(B, H, B_bars, 24, Dh).permute(0, 2, 1, 3, 4).contiguous()
        ck_24_pad = F.pad(ck_24, (0, 0, 0, 0, 0, 0, W, W), value=0.0)
        cv_24_pad = F.pad(cv_24, (0, 0, 0, 0, 0, 0, W, W), value=0.0)
        if enc_keep_mask is not None:
            k24 = enc_keep_mask.view(B, B_bars, 24)
        else:
            k24 = torch.ones((B, B_bars, 24), device=device, dtype=torch.bool)
        keep24_pad = F.pad(k24, (0, 0, W, W), value=False)
        rel_b_408 = (
            self.cross_rel_bar_emb.weight.to(dtype)
            .transpose(0, 1)
            .repeat_interleave(24, dim=-1)[None, :, None, :]
            .contiguous()
        )
        rel_offsets = torch.arange(2 * W + 1, device=device, dtype=torch.long)

        # 2. Precomputed Self-Attention bar_tbl & pos_h
        bar_tbl = None
        pos_h = None
        if self.enable_ssm_bias:
            assert ssm_3ch is not None and lag_bucket is not None and mod_period is not None
            assert causal_bar is not None and pos_3tbl is not None and self.pos_ssm_scale is not None
            bar_tbl = self._compute_bar_bias_table(ssm_3ch, lag_bucket, mod_period, causal_bar, dtype)
            pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dtype), self.pos_ssm_scale.to(dtype)).contiguous()

        # 2b. Precomputed Past-Echo Dual-View bar tables (strictly b_k <= b_q - echo_min_lag_bars & s_max_src > echo_min_sim)
        echo_bar_tbl = None
        echo_pos_h = None
        echo_valid_bar = None
        echo_s_best_bar = None
        if self.enable_mirror_value:
            assert ssm_3ch is not None and pos_3tbl is not None
            assert self.echo_ssm_proj is not None and self.echo_pos_scale is not None
            bars = torch.arange(B_bars, device=device)
            past_lag = bars[None, :] <= (bars[:, None] - self.echo_min_lag_bars)  # (B_bars, B_bars)
            s_max_bar = ssm_3ch.max(dim=-1).values.to(dtype)  # exact upper-bound of S1/lead4/trail4
            echo_valid_bar = self._echo_sources(s_max_bar, past_lag)
            echo_s_best_bar = torch.where(echo_valid_bar, s_max_bar, torch.zeros_like(s_max_bar)).max(dim=-1).values.contiguous()
            ssm_echo = ssm_3ch.to(dtype) * echo_valid_bar.unsqueeze(-1).to(dtype)
            echo_bar_tbl = self.echo_ssm_proj(ssm_echo).permute(0, 3, 1, 2).contiguous()
            echo_pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dtype), self.echo_pos_scale.to(dtype)).contiguous()

        # 3. Precomputed Global enc_1 bias table (with enc_pad_bars masking baked in)
        glob_tbl = None
        glob_pref_bias = None
        if self.enable_global_cross and S > n24:
            assert self.cross_global_bias_proj is not None and s1_sharp is not None and sp4_sharp is not None
            bars = torch.arange(B_bars, device=device)
            db_all = bars[None, :] - bars[:, None]
            if enc_pad_bars is not None:
                valid_b = (~enc_pad_bars.to(device=device)).sum(dim=-1).clamp_min(1).float()[:, None, None]
                rel_norm = (db_all.float().unsqueeze(0) / valid_b).to(dtype)
            else:
                rel_norm = (db_all.float() / float(max(1, B_bars))).to(dtype).unsqueeze(0).expand(B, -1, -1)
            g_feat = torch.stack(
                (
                    rel_norm,
                    rel_norm.abs(),
                    s1_sharp.to(dtype),
                    sp4_sharp.to(dtype),
                ),
                dim=-1,
            )
            glob_tbl = self.cross_global_bias_proj(g_feat).permute(0, 3, 1, 2).contiguous()
            glob_pref_bias = torch.zeros((B, 1, 1, B_bars), device=device, dtype=dtype)
            if enc_pad_bars is not None and bool(enc_pad_bars.any()):
                pad_b = enc_pad_bars.to(device=device)
                pad_safe = pad_b & (~pad_b.all(dim=-1, keepdim=True))
                glob_tbl = glob_tbl.masked_fill(pad_safe[:, None, None, :], float("-inf"))
                glob_pref_bias = glob_pref_bias.masked_fill(pad_safe[:, None, None, :], float("-inf"))

        return {
            "ck_24_pad": ck_24_pad,
            "cv_24_pad": cv_24_pad,
            "keep24_pad": keep24_pad,
            "rel_b_408": rel_b_408,
            "rel_offsets": rel_offsets,
            "bar_tbl": bar_tbl,
            "pos_h": pos_h,
            "echo_bar_tbl": echo_bar_tbl,
            "echo_pos_h": echo_pos_h,
            "echo_valid_bar": echo_valid_bar,
            "echo_s_best_bar": echo_s_best_bar,
            "glob_tbl": glob_tbl,
            "glob_pref_bias": glob_pref_bias,
        }

    def _build_self_bias_cached(
        self,
        q_bars: torch.Tensor,
        q_pos: torch.Tensor,
        k_bars: torch.Tensor,
        k_pos: torch.Tensor,
        ssm_3ch: torch.Tensor | None,
        s_max_src: torch.Tensor | None,
        lag_bucket: torch.Tensor | None,
        mod_period: torch.Tensor | None,
        causal_bar: torch.Tensor | None,
        pos_3tbl: torch.Tensor | None,
        self_attn_mask: torch.Tensor | None,
        is_causal_self: bool,
        dtype: torch.dtype,
        *,
        precomp_bar_tbl: torch.Tensor | None = None,
        precomp_pos_h: torch.Tensor | None = None,
        precomp_s_past_bar: torch.Tensor | None = None,
        step_meta: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Bit-exact cached / incremental self-bias for T_q == 1 or chunked T_q > 1."""
        B, T_q = q_bars.shape
        K_len = k_bars.size(1)
        if precomp_bar_tbl is not None and precomp_pos_h is not None and precomp_s_past_bar is not None:
            bar_tbl = precomp_bar_tbl
            pos_h = precomp_pos_h
            s_past_bar = precomp_s_past_bar
            B_bars = bar_tbl.size(2)
        else:
            assert ssm_3ch is not None and s_max_src is not None
            assert lag_bucket is not None and mod_period is not None and causal_bar is not None and pos_3tbl is not None
            assert self.pos_ssm_scale is not None
            B_bars = ssm_3ch.size(1)
            bar_tbl = self._compute_bar_bias_table(ssm_3ch, lag_bucket, mod_period, causal_bar, dtype)
            pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dtype), self.pos_ssm_scale.to(dtype))
            s_past_bar = torch.where(
                causal_bar.unsqueeze(0), s_max_src.to(dtype), torch.zeros((), device=q_bars.device, dtype=dtype)
            )

        if T_q == 1:
            if step_meta is not None:
                b_idx_1d = step_meta["b_idx_1d"]
                qb_c_1d = step_meta["qb_c_1d"]
                kb_c_exp = step_meta["kb_c_exp"]
                pair_b = step_meta["pair_b"]
                pair_p = step_meta["pair_p"]
                qp_c = step_meta["qp_c"]
                kp_c = step_meta["kp_c"]
                s_val = step_meta["s_val"]
            else:
                qb_valid = q_bars >= 0
                kb_valid = k_bars >= 0
                pair_b = qb_valid & kb_valid
                qb_c_1d = q_bars[:, 0].clamp(0, B_bars - 1)
                kb_c = k_bars.clamp(0, B_bars - 1)
                b_idx_1d = torch.arange(B, device=q_bars.device)
                kb_c_exp = kb_c[:, None, :].expand(-1, bar_tbl.size(1), -1)
                pair_p = pair_b & (q_pos >= 0) & (k_pos >= 0)
                qp_c = q_pos.clamp(0, 95)
                kp_c = k_pos.clamp(0, 95)
                s_val = s_past_bar[b_idx_1d, qb_c_1d].gather(1, kb_c)
            row_bar = bar_tbl[b_idx_1d, :, qb_c_1d]  # (B, H, B_bars)
            b_bias = row_bar.gather(2, kb_c_exp).unsqueeze(2)
            b_bias = b_bias.masked_fill(~pair_b[:, None, None, :], 0.0)

            p_val = pos_h[:, qp_c, kp_c].permute(1, 0, 2).unsqueeze(2)
            p_bias = (p_val * s_val[:, None, None, :]).masked_fill(~pair_p[:, None, None, :], 0.0)
            bias = b_bias + p_bias
        else:
            bar_oh_q = F.one_hot(q_bars.clamp(0, B_bars - 1), B_bars).to(dtype) * (q_bars >= 0).unsqueeze(-1).to(dtype)
            bar_oh_k_t = (
                F.one_hot(k_bars.clamp(0, B_bars - 1), B_bars).to(dtype) * (k_bars >= 0).unsqueeze(-1).to(dtype)
            ).transpose(1, 2)
            bias = torch.matmul(bar_oh_q.unsqueeze(1), torch.matmul(bar_tbl, bar_oh_k_t.unsqueeze(1)))
            pos_oh_q = F.one_hot(q_pos.clamp(0, 95), 96).to(dtype) * (q_pos >= 0).unsqueeze(-1).to(dtype)
            pos_oh_k_t = (
                F.one_hot(k_pos.clamp(0, 95), 96).to(dtype) * (k_pos >= 0).unsqueeze(-1).to(dtype)
            ).transpose(1, 2)
            s_tok_qk = torch.matmul(bar_oh_q, torch.matmul(s_past_bar, bar_oh_k_t))
            p_tok = torch.matmul(pos_oh_q.unsqueeze(1), torch.matmul(pos_h.unsqueeze(0), pos_oh_k_t.unsqueeze(1)))
            bias = bias + p_tok * s_tok_qk.unsqueeze(1)

        if self_attn_mask is not None:
            if self_attn_mask.dtype == torch.bool:
                bias = bias.masked_fill(~self_attn_mask, float("-inf"))
            else:
                bias = bias + self_attn_mask.to(dtype)
        elif is_causal_self and T_q > 1:
            assert T_q == K_len
            ct = torch.triu(torch.ones((T_q, K_len), device=q_bars.device, dtype=torch.bool), diagonal=1)
            bias = bias.masked_fill(ct[None, None, :, :], float("-inf"))
        return bias

    def _cross_attn_24(
        self,
        cq: torch.Tensor,
        ck_24: torch.Tensor,
        cv_24: torch.Tensor,
        q_bars: torch.Tensor,
        enc_keep_mask: torch.Tensor | None,
        B_bars: int,
        block_bars: int = 16,
        *,
        static_cache: dict[str, torch.Tensor | None] | None = None,
        q_bars_has_neg: bool = True,
        cross_block_plan: list[tuple[torch.Tensor, list[tuple[bool, int, int, torch.Tensor | None, int, int]]]] | None = None,
        step_meta: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact +/-cross_window_bars enc_24 cross-attention with cross_rel_bar_emb bias.

        Uses zero-sync batched 408-frame gather for T_q == 1 when static_cache is supplied,
        vectorized dense bias for short windows (B_bars <= 32), and contiguous 16-bar
        block-sparse attention for long-song training/prefill. All paths are mathematically identical.
        """
        B, H, T_q, Dh = cq.shape
        device = cq.device
        dtype = cq.dtype
        W = self.cross_window_bars
        n24 = B_bars * 24
        drop_p = self.dropout_p if self.training else 0.0

        # Valid enc_24 frame mask: (B, n24) bool
        keep24 = enc_keep_mask.view(B, n24) if enc_keep_mask is not None else None

        # Fast zero-sync single-step batched path (T_q == 1 with precomputed padded K/V)
        if T_q == 1 and static_cache is not None and static_cache.get("ck_24_pad") is not None:
            ck_pad = static_cache["ck_24_pad"]
            cv_pad = static_cache["cv_24_pad"]
            kp_pad = static_cache["keep24_pad"]
            rel_b_408 = static_cache["rel_b_408"]
            rel_offsets = static_cache["rel_offsets"]
            assert ck_pad is not None and cv_pad is not None and kp_pad is not None
            assert rel_b_408 is not None and rel_offsets is not None

            n_win_f = (2 * W + 1) * 24
            if step_meta is not None:
                b_idx = step_meta["b_idx_2d"]
                idx_bars = step_meta["idx_bars"]
            else:
                qb_c = q_bars[:, 0].clamp(0, B_bars - 1)
                idx_bars = qb_c[:, None] + rel_offsets[None, :]  # (B, 2*W+1)
                b_idx = torch.arange(B, device=device)[:, None]
            ck_sel = ck_pad[b_idx, idx_bars].permute(0, 2, 1, 3, 4).reshape(B, H, n_win_f, Dh)
            cv_sel = cv_pad[b_idx, idx_bars].permute(0, 2, 1, 3, 4).reshape(B, H, n_win_f, Dh)
            keep_sel = kp_pad[b_idx, idx_bars].reshape(B, 1, 1, n_win_f)
            bias = rel_b_408.to(dtype).expand(B, -1, -1, -1).masked_fill(~keep_sel, float("-inf"))
            has_any_k = keep_sel.any(dim=-1, keepdim=True)
            bias = torch.where(has_any_k, bias, torch.zeros_like(bias))
            out = F.scaled_dot_product_attention(cq, ck_sel, cv_sel, attn_mask=bias, dropout_p=drop_p)

            if q_bars_has_neg:
                neg_rows = torch.nonzero(q_bars[:, 0] < 0, as_tuple=True)[0]
                if neg_rows.numel() > 0:
                    km_neg = None if keep24 is None else keep24.index_select(0, neg_rows)[:, None, None, :]
                    o_neg = F.scaled_dot_product_attention(
                        cq.index_select(0, neg_rows),
                        ck_24.index_select(0, neg_rows),
                        cv_24.index_select(0, neg_rows),
                        attn_mask=km_neg,
                        dropout_p=drop_p,
                    )
                    out = out.clone()
                    out[neg_rows] = o_neg
            return out

        # Path 1: Short audio window (<= 32 bars, e.g., Step 1a 20-bar window = 480 frames)
        if B_bars <= 32:
            k_bars = torch.arange(B_bars, device=device)
            is_pref = q_bars < 0
            db = k_bars[None, None, :] - q_bars.clamp(0, B_bars - 1)[:, :, None]
            in_win = is_pref[:, :, None] | (db.abs() <= W)
            rel_b = self.cross_rel_bar_emb((db + W).clamp(0, 2 * W)).to(dtype)
            rel_b = rel_b.masked_fill(is_pref[:, :, None, None], 0.0)
            rel_b = rel_b.masked_fill(~in_win[:, :, :, None], float("-inf"))
            bias = rel_b.permute(0, 3, 1, 2).repeat_interleave(24, dim=-1)
            if keep24 is not None:
                bias = bias.masked_fill(~keep24[:, None, None, :], float("-inf"))
                all_inf = torch.isneginf(bias).all(dim=-1, keepdim=True)
                bias = bias.masked_fill(all_inf, 0.0)
            return F.scaled_dot_product_attention(cq, ck_24, cv_24, attn_mask=bias, dropout_p=drop_p)

        # Path 2: Single-step fallback without static_cache
        if T_q == 1:
            outs = []
            for bi in range(B):
                bq = int(q_bars[bi, 0].item())
                q_i = cq[bi : bi + 1]
                if bq < 0:
                    km = None if keep24 is None else keep24[bi : bi + 1, None, None, :]
                    o_i = F.scaled_dot_product_attention(q_i, ck_24[bi : bi + 1], cv_24[bi : bi + 1], attn_mask=km, dropout_p=drop_p)
                else:
                    kb0 = max(0, bq - W)
                    kb1 = min(B_bars, bq + W + 1)
                    kf0, kf1 = kb0 * 24, kb1 * 24
                    k_bars = torch.arange(kb0, kb1, device=device)
                    db = k_bars - bq
                    fb = self.cross_rel_bar_emb((db + W).clamp(0, 2 * W)).to(dtype)
                    fb = fb.transpose(0, 1).repeat_interleave(24, dim=-1)[None, :, None, :]
                    if keep24 is not None:
                        ks = keep24[bi : bi + 1, kf0:kf1]
                        fb = fb.masked_fill(~ks[:, None, None, :], float("-inf"))
                        if bool(torch.isneginf(fb).all()):
                            fb = torch.zeros_like(fb)
                    o_i = F.scaled_dot_product_attention(
                        q_i, ck_24[bi : bi + 1, :, kf0:kf1, :], cv_24[bi : bi + 1, :, kf0:kf1, :],
                        attn_mask=fb, dropout_p=drop_p,
                    )
                outs.append(o_i)
            return torch.cat(outs, dim=0)

        # Path 3: Long-song training / prefill (T_q > 1, B_bars > 32) -> contiguous 16-bar block-sparse SDPA
        outs = []
        for bi in range(B):
            tb = q_bars[bi]
            out_i = torch.empty((1, H, T_q, Dh), device=device, dtype=dtype)

            if cross_block_plan is not None:
                neg_idx, blocks = cross_block_plan[bi]
            else:
                neg_idx = torch.nonzero(tb < 0, as_tuple=True)[0]
                tb_cpu = tb.detach().cpu().numpy()
                blocks = []
                for b0 in range(0, B_bars, block_bars):
                    b1 = min(B_bars, b0 + block_bars)
                    idx_np = np.flatnonzero((tb_cpu >= b0) & (tb_cpu < b1))
                    if len(idx_np) == 0:
                        continue
                    is_contig = (int(idx_np[-1]) - int(idx_np[0]) + 1) == len(idx_np)
                    if is_contig:
                        blocks.append((True, int(idx_np[0]), int(idx_np[-1]) + 1, None, max(0, b0 - W), min(B_bars, b1 + W)))
                    else:
                        idx_t = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
                        blocks.append((False, 0, 0, idx_t, max(0, b0 - W), min(B_bars, b1 + W)))

            if neg_idx.numel() > 0:
                q_neg = cq[bi : bi + 1].index_select(2, neg_idx)
                km = None if keep24 is None else keep24[bi : bi + 1, None, None, :]
                o_neg = F.scaled_dot_product_attention(
                    q_neg, ck_24[bi : bi + 1], cv_24[bi : bi + 1], attn_mask=km, dropout_p=drop_p
                )
                out_i[:, :, neg_idx, :] = o_neg

            for is_contig, t_lo, t_hi, idx_t, kb0, kb1 in blocks:
                if is_contig:
                    q_blk = cq[bi : bi + 1, :, t_lo:t_hi, :]
                    q_blk_bars = tb[t_lo:t_hi]
                else:
                    assert idx_t is not None
                    q_blk = cq[bi : bi + 1].index_select(2, idx_t)
                    q_blk_bars = tb.index_select(0, idx_t)

                kf0, kf1 = kb0 * 24, kb1 * 24
                k_bars = torch.arange(kb0, kb1, device=device)
                db_blk = k_bars[None, :] - q_blk_bars[:, None]
                in_win = db_blk.abs() <= W
                fine_b = self.cross_rel_bar_emb((db_blk + W).clamp(0, 2 * W)).to(dtype)
                fine_b = fine_b.masked_fill(~in_win[:, :, None], float("-inf"))
                fine_b = fine_b.permute(2, 0, 1).repeat_interleave(24, dim=2).unsqueeze(0)
                if keep24 is not None:
                    ks = keep24[bi : bi + 1, kf0:kf1]
                    fine_b = fine_b.masked_fill(~ks[:, None, None, :], float("-inf"))
                    all_inf = torch.isneginf(fine_b).all(dim=-1, keepdim=True)
                    fine_b = fine_b.masked_fill(all_inf, 0.0)

                o_blk = F.scaled_dot_product_attention(
                    q_blk,
                    ck_24[bi : bi + 1, :, kf0:kf1, :],
                    cv_24[bi : bi + 1, :, kf0:kf1, :],
                    attn_mask=fine_b,
                    dropout_p=drop_p,
                )
                if is_contig:
                    out_i[:, :, t_lo:t_hi, :] = o_blk
                else:
                    out_i[:, :, idx_t, :] = o_blk
            outs.append(out_i)
        return torch.cat(outs, dim=0)

    def _cross_attn_1(
        self,
        cq: torch.Tensor,
        ck_1: torch.Tensor,
        cv_1: torch.Tensor,
        q_bars: torch.Tensor,
        s1_sharp: torch.Tensor | None,
        sp4_sharp: torch.Tensor | None,
        enc_pad_bars: torch.Tensor | None,
        *,
        precomp_glob_tbl: torch.Tensor | None = None,
        precomp_glob_pref_bias: torch.Tensor | None = None,
        q_bars_has_neg: bool = True,
        step_meta: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Full-song coarse enc_1 cross-attention with zero-init global bias & per-head gate."""
        assert self.global_cross_gate is not None
        B, H, T_q, _ = cq.shape
        B_bars = ck_1.size(2)
        device = cq.device
        dtype = cq.dtype

        if precomp_glob_tbl is not None:
            if step_meta is not None and T_q == 1:
                glob_bias = precomp_glob_tbl[step_meta["b_idx_1d"], :, step_meta["qb_c_1d"], :].unsqueeze(2)
            else:
                b_idx = torch.arange(B, device=device)[:, None]
                qb_c = q_bars.clamp(0, B_bars - 1)
                glob_bias = precomp_glob_tbl[b_idx, :, qb_c, :].permute(0, 2, 1, 3)
            if q_bars_has_neg:
                assert precomp_glob_pref_bias is not None
                glob_bias = torch.where((q_bars < 0)[:, None, :, None], precomp_glob_pref_bias, glob_bias)
        else:
            b_idx = torch.arange(B, device=device)[:, None]
            qb_c = q_bars.clamp(0, B_bars - 1)
            assert self.cross_global_bias_proj is not None and s1_sharp is not None and sp4_sharp is not None
            bars = torch.arange(B_bars, device=device)
            db_all = bars[None, :] - bars[:, None]
            if enc_pad_bars is not None:
                valid_b = (~enc_pad_bars.to(device=device)).sum(dim=-1).clamp_min(1).float()[:, None, None]
                rel_norm = (db_all.float().unsqueeze(0) / valid_b).to(dtype)
            else:
                rel_norm = (db_all.float() / float(max(1, B_bars))).to(dtype).unsqueeze(0).expand(B, -1, -1)
            g_feat = torch.stack(
                (
                    rel_norm,
                    rel_norm.abs(),
                    s1_sharp.to(dtype),
                    sp4_sharp.to(dtype),
                ),
                dim=-1,
            )
            glob_tbl = self.cross_global_bias_proj(g_feat).permute(0, 3, 1, 2).contiguous()
            glob_bias = glob_tbl[b_idx, :, qb_c, :].permute(0, 2, 1, 3).contiguous()
            glob_bias = glob_bias.masked_fill((q_bars < 0)[:, None, :, None], 0.0)
            if enc_pad_bars is not None:
                pad_b = enc_pad_bars.to(device=device)
                pad_safe = pad_b & (~pad_b.all(dim=-1, keepdim=True))
                glob_bias = glob_bias.masked_fill(pad_safe[:, None, None, :], float("-inf"))

        co_1 = F.scaled_dot_product_attention(
            cq,
            ck_1,
            cv_1,
            attn_mask=glob_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        gate = torch.tanh(self.global_cross_gate)[None, :, None, None].to(dtype)
        return gate * co_1

    def forward(
        self,
        x: torch.Tensor,
        memory_all: torch.Tensor | None,
        position_ids: torch.Tensor,
        q_bars: torch.Tensor,
        q_pos: torch.Tensor,
        B_bars: int,
        *,
        e_mir: torch.Tensor | None = None,
        disable_mirror_value: bool = False,
        disable_local_echo: bool = False,
        enc_keep_mask: torch.Tensor | None = None,
        enc_pad_bars: torch.Tensor | None = None,
        self_attn_mask: torch.Tensor | None = None,
        is_causal_self: bool = True,
        bar_oh: torch.Tensor | None = None,
        bar_oh_t: torch.Tensor | None = None,
        pos_oh: torch.Tensor | None = None,
        pos_oh_t: torch.Tensor | None = None,
        s_tok_past: torch.Tensor | None = None,
        causal_tok: torch.Tensor | None = None,
        ssm_3ch: torch.Tensor | None = None,
        s_max_src: torch.Tensor | None = None,
        s1_sharp: torch.Tensor | None = None,
        sp4_sharp: torch.Tensor | None = None,
        lag_bucket: torch.Tensor | None = None,
        mod_period: torch.Tensor | None = None,
        causal_bar: torch.Tensor | None = None,
        pos_3tbl: torch.Tensor | None = None,
        k_bars_all: torch.Tensor | None = None,
        k_pos_all: torch.Tensor | None = None,
        past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        k_raw_buf: torch.Tensor | None = None,
        k_echo_buf: torch.Tensor | None = None,
        k_echo_loc_buf: torch.Tensor | None = None,
        cur_struct: torch.Tensor | None = None,
        v_mir_buf: torch.Tensor | None = None,
        v_both_buf: torch.Tensor | None = None,
        use_cache: bool = False,
        cache_pos: int | None = None,
        cache_index: torch.Tensor | None = None,
        static_cache: dict[str, torch.Tensor | None] | None = None,
        precomp_s_past_bar: torch.Tensor | None = None,
        q_bars_has_neg: bool = True,
        cross_block_plan: list[tuple[torch.Tensor, list[tuple[bool, int, int, torch.Tensor | None, int, int]]]] | None = None,
        step_meta: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape

        # 1. Main Self-Attention with RoPE + Audio-SSM/Lag/Pos bias (pure uncontaminated v)
        h = self.norm1(x)
        qkv = self.self_qkv(h).view(B, T, 3, self.nhead, self.head_dim)
        q, k_raw, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]

        if step_meta is not None:
            cos, sin = step_meta["rope_cos"], step_meta["rope_sin"]
        else:
            cos, sin = _compute_rope_cos_sin(position_ids, self.head_dim, self.rope_theta, q.dtype, inv_freq=self.rope_inv_freq)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k_raw, cos, sin)

        if past_self_kv is not None and cache_pos is not None:
            k_buf, v_buf = past_self_kv
            end_pos = cache_pos + T
            _write_cache(k_buf, k, cache_pos, cache_index)
            _write_cache(v_buf, v, cache_pos, cache_index)
            if k_raw_buf is not None:
                _write_cache(k_raw_buf, k_raw, cache_pos, cache_index)
            k_attn = k_buf[:, :, :end_pos, :]
            v_attn = v_buf[:, :, :end_pos, :]
            new_self_kv = (k_buf, v_buf) if use_cache else None
        else:
            if past_self_kv is not None:
                k = torch.cat([past_self_kv[0], k], dim=2)
                v = torch.cat([past_self_kv[1], v], dim=2)
            k_attn, v_attn = k, v
            new_self_kv = (k, v) if use_cache else None

        if self.enable_ssm_bias:
            if (
                bar_oh is not None
                and bar_oh_t is not None
                and pos_oh is not None
                and pos_oh_t is not None
                and s_tok_past is not None
                and causal_tok is not None
                and past_self_kv is None
            ):
                assert ssm_3ch is not None and lag_bucket is not None and mod_period is not None
                assert causal_bar is not None and pos_3tbl is not None
                eff_self_mask = self._build_self_bias_train(
                    bar_oh, bar_oh_t, pos_oh, pos_oh_t, ssm_3ch, s_tok_past,
                    lag_bucket, mod_period, causal_bar, pos_3tbl, causal_tok, self_attn_mask, q.dtype,
                )
            else:
                kb = q_bars if k_bars_all is None else k_bars_all
                kp = q_pos if k_pos_all is None else k_pos_all
                eff_self_mask = self._build_self_bias_cached(
                    q_bars, q_pos, kb, kp, ssm_3ch, s_max_src,
                    lag_bucket, mod_period, causal_bar, pos_3tbl, self_attn_mask, is_causal_self, q.dtype,
                    precomp_bar_tbl=(None if static_cache is None else static_cache.get("bar_tbl")),
                    precomp_pos_h=(None if static_cache is None else static_cache.get("pos_h")),
                    precomp_s_past_bar=precomp_s_past_bar,
                    step_meta=step_meta,
                )
            ao = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=eff_self_mask,
                dropout_p=self.dropout_p if self.training else 0.0, is_causal=False,
            )
            del eff_self_mask
        else:
            ao = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=self_attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=(is_causal_self and self_attn_mask is None),
            )

        # 1b. Decoupled Pre-RoPE Past-Echo Dual-View Induction Branch (Layers 2-5)
        if self.enable_mirror_value:
            assert (
                self.echo_q is not None
                and self.echo_k is not None
                and self.echo_ssm_proj is not None
                and self.echo_pos_scale is not None
                and self.echo_gate_proj is not None
                and self.alpha_dir is not None
                and self.alpha_mir is not None
                and self.mir_ln is not None
                and self.mir_down is not None
                and self.mir_up is not None
            )
            dt = q.dtype
            q_e = self.echo_q(h).view(B, T, self.nhead, self.echo_head_dim).transpose(1, 2)
            k_e = self.echo_k(h).view(B, T, self.nhead, self.echo_head_dim).transpose(1, 2)
            if disable_mirror_value:
                v_mir_cur = torch.zeros_like(v)
            else:
                if e_mir is None:
                    raise RuntimeError("Past-Echo Mirror-View enabled but mirror embedding missing")
                v_mir_cur = self.mir_up(F.gelu(self.mir_down(self.mir_ln(e_mir)))).view(
                    B, T, self.nhead, self.head_dim
                ).transpose(1, 2).to(dt)

            if past_self_kv is not None and cache_pos is not None:
                if k_echo_buf is None or v_mir_buf is None:
                    raise RuntimeError("Static KV cache missing k_echo_buf / v_mir_buf for Past-Echo branch")
                end_pos = cache_pos + T
                _write_cache(k_echo_buf, k_e, cache_pos, cache_index)
                _write_cache(v_mir_buf, v_mir_cur, cache_pos, cache_index)
                k_e_attn = k_echo_buf[:, :, :end_pos, :]
                v_mir_attn = v_mir_buf[:, :, :end_pos, :]
            else:
                if past_self_kv is not None:
                    raise RuntimeError("Dynamic (non-static) KV cache not supported with Whole-song Past-Echo branch; use allocate_static_kv_cache")
                k_e_attn = k_e
                v_mir_attn = v_mir_cur

            # Build strictly past-echo (b_k <= b_q - echo_min_lag_bars & s_max > echo_min_sim) bias & validity mask
            if (
                bar_oh is not None
                and bar_oh_t is not None
                and pos_oh is not None
                and pos_oh_t is not None
                and causal_tok is not None
                and past_self_kv is None
            ):
                assert ssm_3ch is not None and pos_3tbl is not None
                bars = torch.arange(B_bars, device=x.device)
                past_lag = bars[None, :] <= (bars[:, None] - self.echo_min_lag_bars)
                s_max_bar = ssm_3ch.max(dim=-1).values.to(dt)
                echo_valid_bar = self._echo_sources(s_max_bar, past_lag)
                echo_s_best_bar = torch.where(echo_valid_bar, s_max_bar, torch.zeros_like(s_max_bar)).max(dim=-1).values
                ssm_echo = ssm_3ch.to(dt) * echo_valid_bar.unsqueeze(-1).to(dt)
                echo_bar_tbl = self.echo_ssm_proj(ssm_echo).permute(0, 3, 1, 2).contiguous()
                echo_pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dt), self.echo_pos_scale.to(dt))

                echo_bias = torch.matmul(bar_oh.unsqueeze(1), torch.matmul(echo_bar_tbl, bar_oh_t.unsqueeze(1)))
                echo_bias.add_(torch.matmul(
                    pos_oh.unsqueeze(1), torch.matmul(echo_pos_h.unsqueeze(0), pos_oh_t.unsqueeze(1))
                ))
                valid_tok = (torch.matmul(bar_oh, torch.matmul(echo_valid_bar.to(dt), bar_oh_t)) > 0.5) & (
                    ~causal_tok.unsqueeze(0)
                )
                if self_attn_mask is not None and self_attn_mask.dtype == torch.bool:
                    sm = self_attn_mask[None, :, :] if self_attn_mask.ndim == 2 else self_attn_mask[:, 0, :, :]
                    valid_tok = valid_tok & sm
                s_best_tok = torch.matmul(bar_oh, echo_s_best_bar.unsqueeze(-1)).unsqueeze(1)  # (B, 1, T, 1)
            else:
                kb = q_bars if k_bars_all is None else k_bars_all
                kp = q_pos if k_pos_all is None else k_pos_all
                if static_cache is not None and static_cache.get("echo_bar_tbl") is not None:
                    echo_bar_tbl = static_cache["echo_bar_tbl"]
                    echo_pos_h = static_cache["echo_pos_h"]
                    echo_valid_bar = static_cache["echo_valid_bar"]
                    echo_s_best_bar = static_cache["echo_s_best_bar"]
                    assert (
                        echo_bar_tbl is not None
                        and echo_pos_h is not None
                        and echo_valid_bar is not None
                        and echo_s_best_bar is not None
                    )
                else:
                    assert ssm_3ch is not None and pos_3tbl is not None
                    bars = torch.arange(B_bars, device=x.device)
                    past_lag = bars[None, :] <= (bars[:, None] - self.echo_min_lag_bars)
                    s_max_bar = ssm_3ch.max(dim=-1).values.to(dt)
                    echo_valid_bar = self._echo_sources(s_max_bar, past_lag)
                    echo_s_best_bar = torch.where(echo_valid_bar, s_max_bar, torch.zeros_like(s_max_bar)).max(dim=-1).values
                    ssm_echo = ssm_3ch.to(dt) * echo_valid_bar.unsqueeze(-1).to(dt)
                    echo_bar_tbl = self.echo_ssm_proj(ssm_echo).permute(0, 3, 1, 2).contiguous()
                    echo_pos_h = torch.einsum("kij,kh->hij", pos_3tbl.to(dt), self.echo_pos_scale.to(dt))

                if T == 1 and step_meta is not None:
                    b_idx_1d = step_meta["b_idx_1d"]
                    qb_c_1d = step_meta["qb_c_1d"]
                    kb_c = step_meta["kb_c"]
                    kb_c_exp = step_meta["kb_c_exp"]
                    qb_valid = step_meta["qb_valid"]
                    pair_b = step_meta["pair_b"]
                    pair_p = step_meta["pair_p"]
                    qp_c = step_meta["qp_c"]
                    kp_c = step_meta["kp_c"]
                    s_best_tok = torch.where(
                        qb_valid, echo_s_best_bar[b_idx_1d, qb_c_1d].unsqueeze(1), torch.zeros((B, 1), device=x.device, dtype=dt)
                    )[:, None, :, None]
                    valid_tok = (pair_b & echo_valid_bar[b_idx_1d, qb_c_1d].gather(1, kb_c)).unsqueeze(1)
                    b_bias = echo_bar_tbl[b_idx_1d, :, qb_c_1d].gather(2, kb_c_exp).unsqueeze(2)
                    p_val = echo_pos_h[:, qp_c, kp_c].permute(1, 0, 2).unsqueeze(2)
                    echo_bias = b_bias + p_val.masked_fill(~pair_p[:, None, None, :], 0.0)
                else:
                    qb_valid = q_bars >= 0
                    kb_valid = kb >= 0
                    qb_c = q_bars.clamp(0, B_bars - 1)
                    kb_c = kb.clamp(0, B_bars - 1)
                    b_idx = torch.arange(B, device=x.device)[:, None]
                    s_best_tok = torch.where(
                        qb_valid, echo_s_best_bar[b_idx, qb_c], torch.zeros((B, T), device=x.device, dtype=dt)
                    )[:, None, :, None]

                    if T == 1:
                        b_idx_1d = b_idx[:, 0]
                        H_e = echo_bar_tbl.size(1)
                        valid_tok = (qb_valid & kb_valid & echo_valid_bar[b_idx_1d, qb_c[:, 0]].gather(1, kb_c)).unsqueeze(1)
                        row_eb = echo_bar_tbl[b_idx_1d, :, qb_c[:, 0]]
                        b_bias = row_eb.gather(2, kb_c[:, None, :].expand(-1, H_e, -1)).unsqueeze(2)
                        pair_p = (qb_valid & kb_valid) & (q_pos >= 0) & (kp >= 0)
                        p_val = echo_pos_h[:, q_pos.clamp(0, 95), kp.clamp(0, 95)].permute(1, 0, 2).unsqueeze(2)
                        echo_bias = b_bias + p_val.masked_fill(~pair_p[:, None, None, :], 0.0)
                    else:
                        bar_oh_q = F.one_hot(qb_c, B_bars).to(dt) * qb_valid.unsqueeze(-1).to(dt)
                        bar_oh_k_t = (F.one_hot(kb_c, B_bars).to(dt) * kb_valid.unsqueeze(-1).to(dt)).transpose(1, 2)
                        echo_bias = torch.matmul(bar_oh_q.unsqueeze(1), torch.matmul(echo_bar_tbl, bar_oh_k_t.unsqueeze(1)))
                        pos_oh_q = F.one_hot(q_pos.clamp(0, 95), 96).to(dt) * (q_pos >= 0).unsqueeze(-1).to(dt)
                        pos_oh_k_t = (F.one_hot(kp.clamp(0, 95), 96).to(dt) * (kp >= 0).unsqueeze(-1).to(dt)).transpose(1, 2)
                        echo_bias = echo_bias + torch.matmul(
                            pos_oh_q.unsqueeze(1), torch.matmul(echo_pos_h.unsqueeze(0), pos_oh_k_t.unsqueeze(1))
                        )
                        valid_tok = torch.matmul(bar_oh_q, torch.matmul(echo_valid_bar.to(dt), bar_oh_k_t)) > 0.5
                        if is_causal_self and T == kb.size(1):
                            ct = torch.triu(torch.ones((T, kb.size(1)), device=x.device, dtype=torch.bool), diagonal=1)
                            valid_tok = valid_tok & (~ct.unsqueeze(0))

                if self_attn_mask is not None and self_attn_mask.dtype == torch.bool:
                    sm = self_attn_mask[None, :, :] if self_attn_mask.ndim == 2 else self_attn_mask[:, 0, :, :]
                    valid_tok = valid_tok & sm

            if self.struct_routing:
                if cur_struct is None:
                    raise ValueError("Missing STRUCT routing state")
                valid_tok = valid_tok & (cur_struct >= 5).unsqueeze(-1)
            has_any = valid_tok.any(dim=-1, keepdim=True).unsqueeze(1)  # (B, 1, T, 1)
            echo_bias.masked_fill_(~valid_tok.unsqueeze(1), float("-inf"))
            echo_bias.masked_fill_(~has_any, 0.0)

            if v_both_buf is not None and past_self_kv is not None and cache_pos is not None:
                v_both = v_both_buf[:, :, : cache_pos + T, :]
            else:
                v_both = torch.cat((v_attn, v_mir_attn), dim=-1)
            if self.local_lags:
                kb = q_bars if k_bars_all is None else k_bars_all
                kp = q_pos if k_pos_all is None else k_pos_all
                ao = ao + self._local_echo(
                    h, v_both, q_bars, q_pos, kb, kp, cur_struct, pos_3tbl, s_max_src,
                    k_echo_loc_buf, cache_pos, cache_index, self_attn_mask, disable_mirror_value,
                    disable_local_echo,
                )
            o_both = F.scaled_dot_product_attention(
                q_e,
                k_e_attn,
                v_both,
                attn_mask=echo_bias,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
            del echo_bias
            o_dir, o_mir = o_both.split(self.head_dim, dim=-1)

            g_dyn = torch.sigmoid(self.echo_gate_proj(h).view(B, T, 2, self.nhead))
            g_dyn_dir = g_dyn[:, :, 0, :].transpose(1, 2).unsqueeze(-1).to(dt)
            g_dyn_mir = g_dyn[:, :, 1, :].transpose(1, 2).unsqueeze(-1).to(dt)
            eff_s = torch.where(has_any, s_best_tok, torch.zeros_like(s_best_tok))
            w_dir = torch.tanh(self.alpha_dir)[None, :, None, None].to(dt) * g_dyn_dir * eff_s
            if disable_mirror_value:
                ao = ao + w_dir * o_dir
            else:
                w_mir = torch.tanh(self.alpha_mir)[None, :, None, None].to(dt) * g_dyn_mir * eff_s
                ao = ao + w_dir * o_dir + w_mir * o_mir

        x = x + self.resid_drop1(self.self_out(ao.transpose(1, 2).contiguous().view(B, T, D)))

        # 2. Multi-scale Wide Cross-Attention: +/-8b enc_24 + gated full-song enc_1
        h2 = self.norm2(x)
        cq = self.cross_q(h2).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        if past_cross_kv is None:
            assert memory_all is not None
            ck, cv = self.project_cross_kv(memory_all)
        else:
            ck, cv = past_cross_kv
        new_cross_kv = (ck, cv) if use_cache else None

        n24 = B_bars * 24
        ck_24, cv_24 = ck[:, :, :n24, :], cv[:, :, :n24, :]
        co = self._cross_attn_24(
            cq, ck_24, cv_24, q_bars, enc_keep_mask, B_bars,
            static_cache=static_cache, q_bars_has_neg=q_bars_has_neg,
            cross_block_plan=cross_block_plan, step_meta=step_meta,
        )
        if self.enable_global_cross and ck.size(2) > n24:
            co = co + self._cross_attn_1(
                cq, ck[:, :, n24:, :], cv[:, :, n24:, :], q_bars, s1_sharp, sp4_sharp, enc_pad_bars,
                precomp_glob_tbl=(None if static_cache is None else static_cache.get("glob_tbl")),
                precomp_glob_pref_bias=(None if static_cache is None else static_cache.get("glob_pref_bias")),
                q_bars_has_neg=q_bars_has_neg, step_meta=step_meta,
            )

        x = x + self.resid_drop2(self.cross_out(co.transpose(1, 2).contiguous().view(B, T, D)))

        # 3. FFN
        h3 = self.norm3(x)
        x = x + self.resid_drop3(self.fc2(self.ffn_drop(F.gelu(self.fc1(h3)))))
        return x, new_self_kv, new_cross_kv


LayerKV = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
TimeState = tuple[torch.Tensor, torch.Tensor]


class DecoderCache(list[LayerKV]):
    """Keep time & whole-song pre-RoPE eviction buffers local to this generation, never on the shared model."""
    time_state: TimeState | ScanState | None = None
    context: EncoderContext | None = None
    length: int = 0
    # Shirabe-1 cached token coordinates, Pre-RoPE K buffers & precomputed song-invariant bias tables
    tok_bar_buf: torch.Tensor | None = None
    tok_pos_buf: torch.Tensor | None = None
    k_raw_bufs: list[torch.Tensor | None] | None = None
    k_echo_bufs: list[torch.Tensor | None] | None = None
    k_echo_loc_bufs: list[torch.Tensor | None] | None = None
    cur_struct: torch.Tensor | None = None
    v_mir_bufs: list[torch.Tensor | None] | None = None
    v_both_bufs: list[torch.Tensor | None] | None = None
    ws_layer_caches: list[dict[str, torch.Tensor | None]] | None = None
    ws_s_past_bar: torch.Tensor | None = None
    eviction_count: int = 0


class DecoderTime(nn.Module):
    """Encode the time of the last *read* target token. Zero denotes unknown."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.bar_id, self.first_pos = cfg.time_bar_id, cfg.time_pos_start
        if not (0 <= self.bar_id < cfg.vocab_size and 0 <= self.first_pos <= cfg.vocab_size - 96):
            raise ValueError("R4-A requires BAR and POS vocabulary IDs")
        self.num_bars = cfg.time_bars

        def table(size: int) -> nn.Embedding:
            return nn.Embedding.from_pretrained(torch.zeros(size, cfg.d_model), freeze=False, padding_idx=0)

        self.bar = table(cfg.time_bars + 2)
        self.tick = table(97)
        self.validity = table(3)

    @staticmethod
    def scan_struct(ids, segments, bar_id, previous=None):
        target = segments == 1
        index = ids - 350
        emitted = target & (index >= 0) & (index < 7)
        reset = target & (ids == bar_id)
        if previous is None:
            previous = torch.full_like(ids[:, :1], -1)
        values = torch.where(emitted, index, -1)
        if ids.size(1) == 1:
            return torch.where(emitted | reset, values, previous)
        offsets = torch.arange(1, ids.size(1) + 1, device=ids.device)
        last = torch.where(emitted | reset, offsets, 0).cummax(1).values
        return torch.cat((previous, values), dim=1).gather(1, last)

    def coordinates(self, ids: torch.Tensor, segments: torch.Tensor,
                    previous: TimeState | None = None) -> TimeState:
        target = segments == 1
        bar = target & (ids == self.bar_id)
        tick = ids - self.first_pos + 1
        pos = target & (tick > 0) & (tick <= 96)
        if previous is None:
            prev_bar = prev_tick = torch.zeros_like(ids[:, :1])
        else:
            prev_bar, prev_tick = previous
        if ids.shape[1] == 1:
            bars = prev_bar + bar.long()
            ticks = torch.where(pos, tick, torch.where(bar, 0, prev_tick))
        else:
            bars = prev_bar + bar.long().cumsum(dim=1)
            indices = torch.arange(1, ids.shape[1] + 1, device=ids.device)
            last = torch.where(bar | pos, indices, 0).cummax(dim=1).values
            values = torch.cat((prev_tick, torch.where(pos, tick, 0)), dim=1)
            ticks = values.gather(1, last)
        bars = torch.where(target, bars, 0)
        return bars, torch.where(bars > 0, ticks, 0)

    def forward(self, ids: torch.Tensor, segments: torch.Tensor,
                previous: TimeState | None) -> tuple[torch.Tensor, TimeState]:
        bars, ticks = self.coordinates(ids, segments, previous)
        flags = (bars > 0).long() + (ticks > 0).long()
        x = self.bar(bars.clamp_max(self.num_bars + 1)) + self.tick(ticks) + self.validity(flags)
        return x, (bars[:, -1:], ticks[:, -1:])


class ShirabeModel(nn.Module):
    """Beat-aligned dual-branch Encoder-Decoder Transformer for conditional Arcaea chart generation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        cfg.resolve_soft_hints(None)
        self.gradient_checkpointing: bool = False
        self.enc_gradient_checkpointing: bool = False

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        if not cfg.whole_song:
            self.dec_pos_emb = nn.Embedding(cfg.max_dec_len, cfg.d_model)
        else:
            self.dec_pos_emb = None
        self.dec_seg_emb = nn.Embedding(2, cfg.d_model)  # 0=prefix, 1=target
        self.dec_drop = nn.Dropout(cfg.dropout)

        self.audio_frontend = DualBranchAudioFrontend(cfg)

        if cfg.whole_song:
            self.enc_layers = nn.ModuleList(
                [
                    ShiftedWindowRoPEEncoderLayer(
                        cfg.d_model,
                        cfg.nhead,
                        cfg.dim_feedforward,
                        cfg.dropout,
                        window_size=cfg.enc_window_frames,
                        shift_size=(0 if i % 2 == 0 else cfg.enc_window_frames // 2),
                        rope_theta=cfg.rope_theta_enc,
                    )
                    for i in range(cfg.enc_layers)
                ]
            )
            if cfg.enable_global_enc:
                self.macro_summary_proj = nn.Linear(MACRO_SUMMARY_DIM, cfg.d_model, bias=False)
                self.down_24_to_4 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=6, stride=6)
                self.global_enc_layers = nn.ModuleList(
                    [
                        Global4fpbRoPEEncoderLayer(
                            cfg.d_model,
                            cfg.nhead,
                            cfg.dim_feedforward,
                            cfg.dropout,
                            rope_theta=cfg.rope_theta_enc,
                            max_full_bars=cfg.global_max_full_bars,
                            window_frames=cfg.global_window_frames,
                            shift_frames=(0 if i % 2 == 0 else cfg.global_window_frames // 2),
                        )
                        for i in range(cfg.global_enc_layers)
                    ]
                )
                self.up_4_to_24 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                self.enc1_proj = nn.Linear(cfg.d_model, cfg.d_model)
                self.enc1_norm = nn.LayerNorm(cfg.d_model)
            else:
                self.macro_summary_proj = None
                self.down_24_to_4 = None
                self.global_enc_layers = None
                self.up_4_to_24 = None
                self.enc1_proj = None
                self.enc1_norm = None

            self.dec_layers = nn.ModuleList(
                [
                    WholeSongDecoderLayer(
                        cfg.d_model,
                        cfg.nhead,
                        cfg.dim_feedforward,
                        cfg.dropout,
                        rope_theta=cfg.rope_theta_dec,
                        cross_window_bars=cfg.cross_window_bars,
                        enable_global_cross=cfg.enable_global_enc,
                        enable_ssm_bias=cfg.enable_ssm_bias,
                        enable_mirror_value=(cfg.enable_mirror_value and i >= cfg.mirror_start_layer),
                        mirror_bottleneck=cfg.mirror_bottleneck,
                        echo_min_sim=cfg.echo_min_sim,
                        echo_min_lag_bars=cfg.echo_min_lag_bars,
                        struct_routing=cfg.enable_struct_tokens,
                        local_lags=cfg.local_echo_lags if cfg.enable_local_echo else (),
                        local_pos_tol=cfg.local_echo_pos_tol,
                    )
                    for i in range(cfg.dec_layers)
                ]
            )
            vocab = WindowVocab.for_model_config(cfg)
            self.struct_bar_id = vocab.bar_id
            self.register_buffer("mirror_tok_lut", build_mirror_tok_lut(vocab), persistent=False)
            self.register_buffer("pos_3tbl", _build_pos_3tbl(), persistent=False)
        else:
            self.enc_layers = nn.ModuleList(
                [
                    PreLNEncoderLayer(cfg.d_model, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
                    for _ in range(cfg.enc_layers)
                ]
            )
            self.macro_summary_proj = None
            self.down_24_to_4 = None
            self.global_enc_layers = None
            self.up_4_to_24 = None
            self.enc1_proj = None
            self.enc1_norm = None
            self.dec_layers = nn.ModuleList(
                [
                    PreLNDecoderLayer(cfg.d_model, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
                    for _ in range(cfg.dec_layers)
                ]
            )

        self.enc_norm = nn.LayerNorm(cfg.d_model)
        self.dec_norm = nn.LayerNorm(cfg.d_model)

        self.lm_head = DecoderLinear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self._init_weights()
        self.decoder_time = DecoderTime(cfg) if cfg.time_bars else None
        self.rhythm = RhythmConditioning(cfg) if cfg.rhythm_conditioned else None
        self.role_head = (
            nn.Sequential(
                DecoderLinear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                DecoderLinear(cfg.d_model // 2, 3),  # 0=slot_0, 1=slot_1, 2=local
            )
            if cfg.sustain_conditioned
            else None
        )

        self.struct_norm = self.struct_head = None
        if cfg.enable_struct_head:
            self.struct_norm = nn.LayerNorm(cfg.d_model)
            self.struct_head = nn.Sequential(
                DecoderLinear(cfg.d_model + 22, cfg.d_model // 2),
                nn.GELU(),
                DecoderLinear(cfg.d_model // 2, 7),
            )
            nn.init.xavier_normal_(self.struct_head[0].weight)
            nn.init.zeros_(self.struct_head[0].bias)
            nn.init.zeros_(self.struct_head[2].weight)
            nn.init.zeros_(self.struct_head[2].bias)

    def _init_weights(self) -> None:
        enc_scale = 1.0 / math.sqrt(max(1, 2 * self.cfg.enc_layers))
        dec_scale = 1.0 / math.sqrt(max(1, 3 * self.cfg.dec_layers))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Scaled residual projections for Pre-LN stability
        for layer in self.enc_layers:
            nn.init.normal_(layer.out_proj.weight, mean=0.0, std=0.02 * enc_scale)
            nn.init.normal_(layer.fc2.weight, mean=0.0, std=0.02 * enc_scale)
        if self.global_enc_layers is not None:
            g_scale = 1.0 / math.sqrt(max(1, 2 * len(self.global_enc_layers)))
            for glayer in self.global_enc_layers:
                nn.init.normal_(glayer.out_proj.weight, mean=0.0, std=0.02 * g_scale)
                nn.init.normal_(glayer.fc2.weight, mean=0.0, std=0.02 * g_scale)
                nn.init.zeros_(glayer.ssm_scale)
        for layer in self.dec_layers:
            nn.init.normal_(layer.self_out.weight, mean=0.0, std=0.02 * dec_scale)
            nn.init.normal_(layer.cross_out.weight, mean=0.0, std=0.02 * dec_scale)
            nn.init.normal_(layer.fc2.weight, mean=0.0, std=0.02 * dec_scale)
            if isinstance(layer, WholeSongDecoderLayer):
                layer.zero_init_whole_song_gates()
                if layer.enable_mirror_value and layer.local_lags:
                    nn.init.zeros_(layer.echo_loc_gate_proj.weight)
                    nn.init.zeros_(layer.echo_loc_gate_proj.bias)
                    nn.init.xavier_normal_(layer.echo_loc_q.weight)
                    nn.init.xavier_normal_(layer.echo_loc_k.weight)
                if layer.mir_down is not None and layer.mir_up is not None:
                    nn.init.kaiming_normal_(layer.mir_down.weight, nonlinearity="relu")
                    nn.init.xavier_normal_(layer.mir_up.weight, gain=1.0)
                if layer.echo_q is not None and layer.echo_k is not None:
                    nn.init.xavier_normal_(layer.echo_q.weight, gain=1.0)
                    nn.init.xavier_normal_(layer.echo_k.weight, gain=1.0)

        # Re-enforce zero-init on Whole-song encoder macro summary & global up-projection
        if self.macro_summary_proj is not None:
            nn.init.zeros_(self.macro_summary_proj.weight)
        if self.up_4_to_24 is not None:
            nn.init.zeros_(self.up_4_to_24.weight)

    def set_gradient_checkpointing(self, enabled: bool, *, encoder: bool | None = None) -> None:
        self.gradient_checkpointing = bool(enabled)
        self.enc_gradient_checkpointing = bool(enabled if encoder is None else encoder)

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def set_reference_fp32(self, enabled: bool) -> None:
        """Use fixed projection shapes for reproducible full-vs-cached diagnostics."""
        for module in self.modules():
            if isinstance(module, DecoderLinear):
                module.reference_fp32 = enabled

    def load_v3_into_v3(self, checkpoint, vocab_tokens) -> dict[str, str]:
        """Strict M1 -> M2 initialization. Trained soft weights belong on the resume path."""
        if checkpoint["vocab_tokens"] != vocab_tokens or len(vocab_tokens) != self.cfg.vocab_size:
            raise ValueError("V3 vocabulary mismatch")
        source = ModelConfig.from_dict(checkpoint["model_config"])
        if not self.cfg.enable_soft_hints or not source.rhythm_conditioned or source.enable_soft_hints:
            raise ValueError("Expected a V3-Base checkpoint and a soft-enabled V3 target")
        for key, value in source.to_dict().items():
            if key not in ("enable_soft_hints", "dropout") and value != getattr(self.cfg, key):
                raise ValueError(f"V3 config mismatch: {key}={value}, target={getattr(self.cfg, key)}")
        state = checkpoint["model"]
        if not torch.equal(state["tok_emb.weight"], state["lm_head.weight"]):
            raise ValueError("V3 embedding and output weights are not tied")
        for key in ("rhythm.soft_proj.weight", "rhythm.read_soft_proj.weight"):
            if state[key].count_nonzero():
                raise ValueError(f"Expected zero V3-Base projection: {key}")
        self.load_state_dict(state, strict=True)
        return {"source": "v3_base", "soft_projections": "unfrozen"}

    def load_v3_into_v4(self, checkpoint, vocab_tokens) -> dict[str, str]:
        """Strict V3 -> V4-Oracle warm start. Keeps all V3 weights intact and zero-inits V4 residuals."""
        if checkpoint["vocab_tokens"] != vocab_tokens or len(vocab_tokens) != self.cfg.vocab_size:
            raise ValueError("V4 vocabulary mismatch")
        source = ModelConfig.from_dict(checkpoint["model_config"])
        if not self.cfg.sustain_conditioned or not source.rhythm_conditioned:
            raise ValueError("Expected a V3 checkpoint and a sustain_conditioned V4 target")
        for key, value in source.to_dict().items():
            if key not in ("sustain_conditioned", "melody_96_dim", "enable_soft_hints", "dropout") and value != getattr(self.cfg, key):
                raise ValueError(f"V3 -> V4 config mismatch: {key}={value}, target={getattr(self.cfg, key)}")
        state = checkpoint["model"]
        if not torch.equal(state["tok_emb.weight"], state["lm_head.weight"]):
            raise ValueError("V3 embedding and output weights are not tied")
        current = self.state_dict()
        v4_new_prefixes = (
            "rhythm.sustain_",
            "rhythm.melody_",
            "role_head.",
        )
        inherited = {k for k in current if not k.startswith(v4_new_prefixes)}
        if state.keys() != inherited:
            raise ValueError(
                f"V3 -> V4 weight mismatch: missing={inherited - state.keys()}, "
                f"unknown={state.keys() - inherited}"
            )
        merged = {**current, **state}
        self.load_state_dict(merged, strict=True)
        for key in ("rhythm.sustain_enc_proj.weight", "rhythm.melody_out.weight", "rhythm.sustain_out.weight"):
            if self.state_dict()[key].count_nonzero():
                raise ValueError(f"Expected zero V4 residual projection: {key}")
        return {"source": "v3_base_v3", "v4_modules": "initialized"}

    def load_v4_into_v4(self, checkpoint, vocab_tokens) -> dict[str, str]:
        """Strict V4 -> V4 warm start (e.g., Phase 1 Probe A1 -> Phase 3 P3 adaptation)."""
        if checkpoint["vocab_tokens"] != vocab_tokens or len(vocab_tokens) != self.cfg.vocab_size:
            raise ValueError("V4 vocabulary mismatch")
        source = ModelConfig.from_dict(checkpoint["model_config"])
        if not self.cfg.sustain_conditioned or not source.sustain_conditioned:
            raise ValueError("Expected a sustain_conditioned V4 checkpoint and V4 target")
        for key, value in source.to_dict().items():
            if key not in ("dropout",) and value != getattr(self.cfg, key):
                raise ValueError(f"V4 -> V4 config mismatch: {key}={value}, target={getattr(self.cfg, key)}")
        state = checkpoint["model"]
        if not torch.equal(state["tok_emb.weight"], state["lm_head.weight"]):
            raise ValueError("V4 embedding and output weights are not tied")
        self.load_state_dict(state, strict=True)
        return {"source": "v4_checkpoint", "v4_modules": "loaded"}

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.cfg.enable_struct_tokens:
            if not strict or assign:
                raise ValueError("v1.1 requires strict loading with weight tying")
            if "tok_emb.weight" not in state_dict or "lm_head.weight" not in state_dict or not torch.equal(
                state_dict["tok_emb.weight"], state_dict["lm_head.weight"]
            ):
                raise ValueError("Embedding and LM head mismatch")
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except RuntimeError as exc:
            if not self.cfg.enable_struct_tokens:
                raise
            raise ValueError(str(exc)) from exc

    def load_v1_into_v1_1(self, checkpoint: dict[str, Any], vocab_tokens: list[str]) -> dict[str, Any]:
        vocab = WindowVocab.for_model_config(self.cfg)
        if not vocab.has_struct_tokens or not isinstance(vocab_tokens, (list, tuple)) or vocab.id_to_token != list(vocab_tokens):
            raise ValueError("v1.1 target vocabulary mismatch")
        if not {"model", "model_config", "vocab_tokens"} <= checkpoint.keys():
            raise ValueError("Missing Whole-song checkpoint fields")
        if not isinstance(checkpoint["model"], dict) or not isinstance(checkpoint["model_config"], dict):
            raise ValueError("Invalid Whole-song checkpoint state or configuration")
        source = ModelConfig.from_dict(checkpoint["model_config"])
        source.resolve_soft_hints(None)
        old = WindowVocab.for_model_config(source)
        if not source.whole_song or checkpoint.get("vocab_tokens") != old.id_to_token:
            raise ValueError("Whole-song source vocabulary or architecture mismatch")
        if old.id_to_token != vocab.id_to_token[:old.vocab_size]:
            raise ValueError("Whole-song vocabulary prefix mismatch")
        state = dict(checkpoint["model"])
        target = self.state_dict()
        allowed = set()
        if source.enable_struct_head and self.struct_head is None:
            raise ValueError("Cannot discard trained STRUCT head")
        if not source.enable_struct_head and self.struct_head is not None:
            allowed.update({
                "struct_norm.weight", "struct_norm.bias", "struct_head.0.weight",
                "struct_head.0.bias", "struct_head.2.weight", "struct_head.2.bias",
            })
        if old.has_struct_tokens and self.struct_head is not None and (
            source.enable_local_echo != self.cfg.enable_local_echo
        ):
            raise ValueError("v1.1 STRUCT head warm-start requires matching local Echo configuration")
        if not source.enable_local_echo and self.cfg.enable_local_echo:
            for i in range(self.cfg.mirror_start_layer, self.cfg.dec_layers):
                for name in ("echo_loc_q.weight", "echo_loc_k.weight", "echo_loc_pos_scale",
                             "echo_loc_gate_proj.weight", "echo_loc_gate_proj.bias", "alpha_loc_dir", "alpha_loc_mir"):
                    allowed.add(f"dec_layers.{i}.{name}")
        missing, extra = target.keys() - state.keys(), state.keys() - target.keys()
        if missing != allowed or extra:
            raise ValueError(f"v1.1 whitelist mismatch: missing={missing}, extra={extra}, expected={allowed}")
        for key, value in state.items():
            expected = target[key].shape
            if key in ("tok_emb.weight", "lm_head.weight"):
                expected = (old.vocab_size, self.cfg.d_model)
            if not isinstance(value, torch.Tensor) or value.shape != expected:
                raise ValueError(f"Shape mismatch for {key}: {getattr(value, 'shape', None)} != {expected}")
        if self.tok_emb.weight is not self.lm_head.weight or not torch.equal(state["tok_emb.weight"], state["lm_head.weight"]):
            raise ValueError("Embedding weight tying mismatch")
        for key in allowed:
            value = target[key]
            zero_init = ("gate_proj" in key or "alpha_loc" in key or key.startswith("struct_head.2.")
                         or key in ("struct_head.0.bias", "struct_norm.bias"))
            if not value.isfinite().all() or bool(value.any()) == zero_init:
                raise ValueError(f"Invalid v1.1 initialization: {key}")
            state[key] = value
        if not old.has_struct_tokens:
            emb = state["tok_emb.weight"]
            if emb.size(1) < 7 or not emb.is_floating_point():
                raise ValueError("Orthogonal STRUCT embeddings require at least 7 floating-point dimensions")
            rows = torch.empty(7, emb.size(1), device=emb.device, dtype=torch.float32)
            nn.init.orthogonal_(rows)
            rows = (rows * emb[old.bar_id].float().norm()).to(emb.dtype)
            state["tok_emb.weight"] = state["lm_head.weight"] = torch.cat((emb, rows))
        rows = state["tok_emb.weight"][350:]
        if not rows.isfinite().all() or not rows.count_nonzero(dim=1).all():
            raise ValueError("Invalid STRUCT embeddings")
        self.load_state_dict(state)
        return {"loaded": len(target) - len(allowed), "new_keys": sorted(allowed), "new_tokens": 357 - old.vocab_size}

    def load_pretrained_into_whole_song(self, checkpoint: dict[str, Any], vocab_tokens: list[str]) -> dict[str, Any]:
        """Strict whitelist-validated warm-start into Shirabe-1.

        Supports:
          1. windowed -> whole-song (RoPE align)
          2. windowed -> full whole-song
          3. RoPE align -> full whole-song
          4. full whole-song -> full whole-song

        Any unexpected missing key, unknown source key, shape mismatch, or violated zero-init
        invariant raises `ValueError` immediately (no silent fallback).
        """
        if not self.cfg.whole_song:
            raise ValueError("load_pretrained_into_whole_song requires target model with whole_song=True")
        if checkpoint.get("vocab_tokens") != vocab_tokens or len(vocab_tokens) != self.cfg.vocab_size:
            raise ValueError("Whole-song warm-start vocabulary mismatch")

        source = ModelConfig.from_dict(checkpoint["model_config"])
        if not (source.rhythm_conditioned and source.sustain_conditioned):
            raise ValueError("load_pretrained_into_whole_song requires a windowed or whole-song sustain_conditioned source checkpoint")

        core_fields = (
            "vocab_size",
            "pad_id",
            "acoustic_dim",
            "mert_dim",
            "meta_dim",
            "d_model",
            "nhead",
            "enc_layers",
            "dec_layers",
            "dim_feedforward",
            "num_regions",
            "rhythm_conditioned",
            "sustain_conditioned",
            "melody_96_dim",
        )
        for key in core_fields:
            if getattr(source, key) != getattr(self.cfg, key):
                raise ValueError(f"Whole-song warm-start config mismatch: {key}={getattr(source, key)} vs {getattr(self.cfg, key)}")

        raw_state = dict(checkpoint["model"])
        # Drop non-persistent sinusoidal buffer if saved by older scripts
        for k in list(raw_state.keys()):
            if k.endswith(".pos_enc"):
                raw_state.pop(k)

        if not torch.equal(raw_state["tok_emb.weight"], raw_state["lm_head.weight"]):
            raise ValueError("Source checkpoint embedding and lm_head weights are not tied")

        # Expected keys dropped only when upgrading from windowed -> whole-song
        allowed_dropped: set[str] = set()
        if not source.whole_song:
            allowed_dropped = {"dec_pos_emb.weight", "rhythm.bar_emb.weight"}
        extra_src = set(raw_state.keys()) - set(self.state_dict().keys())
        if extra_src != allowed_dropped:
            raise ValueError(
                f"Unexpected dropped source keys in Whole-song warm-start: got={sorted(extra_src)}, "
                f"allowed={sorted(allowed_dropped)}"
            )
        filtered_src = {k: v for k, v in raw_state.items() if k not in allowed_dropped}

        # Build exact whitelist of permitted newly-initialized target keys
        allowed_new: set[str] = set()
        must_be_zero: set[str] = set()
        must_be_nonzero: set[str] = set()

        if not source.whole_song:
            for k in ("rhythm.phrase_bar_emb.weight", "rhythm.song_progress_proj.weight"):
                allowed_new.add(k)
                must_be_zero.add(k)
            for i in range(self.cfg.dec_layers):
                k = f"dec_layers.{i}.cross_rel_bar_emb.weight"
                allowed_new.add(k)
                must_be_zero.add(k)

        if self.cfg.enable_global_enc and not source.enable_global_enc:
            allowed_new.add("macro_summary_proj.weight")
            must_be_zero.add("macro_summary_proj.weight")
            allowed_new.add("up_4_to_24.weight")
            must_be_zero.add("up_4_to_24.weight")
            for k in self.state_dict():
                if k.startswith(("down_24_to_4.", "global_enc_layers.", "enc1_proj.", "enc1_norm.")):
                    allowed_new.add(k)
                    if k.endswith(".ssm_scale"):
                        must_be_zero.add(k)
            for i in range(self.cfg.dec_layers):
                for suffix in ("cross_global_bias_proj.weight", "global_cross_gate"):
                    k = f"dec_layers.{i}.{suffix}"
                    allowed_new.add(k)
                    must_be_zero.add(k)

        if self.cfg.enable_ssm_bias and not source.enable_ssm_bias:
            for i in range(self.cfg.dec_layers):
                for suffix in (
                    "ssm_bias_proj.weight",
                    "lag_bias_emb.weight",
                    "period_bias_proj.weight",
                    "pos_ssm_scale",
                ):
                    k = f"dec_layers.{i}.{suffix}"
                    allowed_new.add(k)
                    must_be_zero.add(k)

        if self.cfg.enable_mirror_value and not source.enable_mirror_value:
            for i in range(self.cfg.mirror_start_layer, self.cfg.dec_layers):
                for k in self.state_dict():
                    if k.startswith((f"dec_layers.{i}.mir_", f"dec_layers.{i}.echo_")):
                        allowed_new.add(k)
                        if k.endswith(".weight") and ("mir_down" in k or "mir_up" in k or "echo_q" in k or "echo_k" in k):
                            must_be_nonzero.add(k)
                        if k.startswith(f"dec_layers.{i}.echo_gate_proj."):
                            must_be_zero.add(k)
                for suffix in ("alpha_dir", "alpha_mir"):
                    k_a = f"dec_layers.{i}.{suffix}"
                    allowed_new.add(k_a)
                    must_be_zero.add(k_a)

        current = self.state_dict()
        missing_in_src = set(current.keys()) - set(filtered_src.keys())
        if missing_in_src != allowed_new:
            raise ValueError(
                f"Whole-song warm-start whitelist mismatch: unexpected_missing={sorted(missing_in_src - allowed_new)}, "
                f"expected_new_already_present={sorted(allowed_new - missing_in_src)}"
            )

        for k, v in filtered_src.items():
            if current[k].shape != v.shape:
                raise ValueError(f"Whole-song warm-start shape mismatch for {k}: src={tuple(v.shape)} vs dst={tuple(current[k].shape)}")

        merged = {**current, **filtered_src}
        self.load_state_dict(merged, strict=True)

        # Initialize newly-created Mirror-View Value bottleneck via exact paired-GELU rank-r SVD of
        # the loaded pretrained W_V (`GELU(z) - GELU(-z) == z`), so v_mir lands directly in the layer's
        # pretrained V subspace while alpha_mir == 0.0 preserves exact Step-0 zero perturbation.
        n_mir_svd = 0
        if self.cfg.enable_mirror_value and not source.enable_mirror_value:
            with torch.no_grad():
                for layer in self.dec_layers:
                    if isinstance(layer, WholeSongDecoderLayer) and layer.enable_mirror_value:
                        assert layer.mir_down is not None and layer.mir_up is not None and layer.mir_ln is not None
                        D = layer.d_model
                        bottleneck = layer.mir_down.out_features
                        r = min(bottleneck // 2, D)
                        if r >= 1:
                            wv = layer.self_qkv.weight[2 * D : 3 * D, :].detach().float()
                            U, S, Vh = torch.linalg.svd(wv, full_matrices=False)
                            sr = S[:r].clamp_min(1e-6).sqrt()
                            wd = torch.zeros((bottleneck, D), dtype=torch.float32, device=wv.device)
                            wu = torch.zeros((D, bottleneck), dtype=torch.float32, device=wv.device)
                            wd[:r] = sr[:, None] * Vh[:r, :]
                            wd[r : 2 * r] = -sr[:, None] * Vh[:r, :]
                            wu[:, :r] = U[:, :r] * sr[None, :]
                            wu[:, r : 2 * r] = -U[:, :r] * sr[None, :]
                            layer.mir_down.weight.copy_(wd.to(layer.mir_down.weight.dtype))
                            if layer.mir_down.bias is not None:
                                layer.mir_down.bias.zero_()
                            layer.mir_up.weight.copy_(wu.to(layer.mir_up.weight.dtype))
                            if layer.mir_up.bias is not None:
                                layer.mir_up.bias.zero_()
                            layer.mir_ln.weight.copy_(layer.norm1.weight)
                            layer.mir_ln.bias.copy_(layer.norm1.bias)
                            n_mir_svd += 1

        # Strictly verify Step-0 zero-init invariants and non-zero Mirror-View bottleneck
        post_sd = self.state_dict()
        for k in sorted(must_be_zero):
            if int(post_sd[k].count_nonzero().item()) != 0:
                raise ValueError(f"Whole-song warm-start zero-init invariant violated for {k}")
        for k in sorted(must_be_nonzero):
            if int(post_sd[k].count_nonzero().item()) == 0:
                raise ValueError(f"Whole-song Mirror-View bottleneck must be non-zero initialized: {k}")

        return {
            "source_kind": "v5" if source.whole_song else "v4",
            "loaded_keys": len(filtered_src),
            "dropped_keys": sorted(allowed_dropped),
            "new_keys": sorted(allowed_new),
            "zero_init_verified": len(must_be_zero),
            "mirror_svd_init_layers": n_mir_svd,
        }

    def load_e7_into_v3(self, state_dict: dict[str, torch.Tensor]) -> dict[str, str]:
        if self.rhythm is None:
            raise ValueError("Expected a V3 model")
        current = self.state_dict()
        inherited = {k for k in current if not k.startswith("rhythm.")}
        if state_dict.keys() != inherited:
            raise ValueError(f"E7 mismatch: missing={inherited - state_dict.keys()}, "
                             f"unknown={state_dict.keys() - inherited}")
        if not torch.equal(state_dict["tok_emb.weight"], state_dict["lm_head.weight"]):
            raise ValueError("E7 embedding and output weights are not tied")
        if state_dict["dec_pos_emb.weight"].size(0) > self.cfg.max_dec_len:
            raise ValueError("V3 decoder length cannot shrink E7")
        notes = self.load_pretrained_with_context_resize({**current, **state_dict})
        report = {k: notes.get(k, "copy" if k in inherited else "new") for k in current}
        for key, status in report.items():
            print(f"[E7 -> V3] {key}: {status}")
        return report

    def load_pretrained_with_context_resize(self, state_dict: dict[str, torch.Tensor]) -> dict[str, str]:
        """Load pretrained legacy checkpoint weights while cleanly resizing dec_pos_emb if max_dec_len changed."""
        if self.dec_pos_emb is None:
            raise ValueError("load_pretrained_with_context_resize is only for legacy (non-whole-song) models")
        new_sd = dict(state_dict)
        notes: dict[str, str] = {}

        for k in list(new_sd.keys()):
            if k.endswith(".pos_enc"):
                new_sd.pop(k)

        pos_key = "dec_pos_emb.weight"
        if pos_key in new_sd:
            old_w = new_sd[pos_key]
            cur_w = self.dec_pos_emb.weight
            if old_w.shape != cur_w.shape:
                if old_w.shape[1] != cur_w.shape[1]:
                    raise ValueError(
                        f"d_model mismatch in {pos_key}: ckpt={tuple(old_w.shape)} vs model={tuple(cur_w.shape)}"
                    )
                resized = cur_w.detach().clone().to(dtype=old_w.dtype, device=old_w.device)
                n_copy = min(old_w.shape[0], cur_w.shape[0])
                resized[:n_copy] = old_w[:n_copy]
                if cur_w.shape[0] > old_w.shape[0]:
                    tail_ref = old_w[max(0, n_copy - 16) : n_copy].mean(dim=0, keepdim=True)
                    resized[n_copy:] = tail_ref + 0.01 * torch.randn_like(resized[n_copy:])
                new_sd[pos_key] = resized
                notes[pos_key] = f"resized {tuple(old_w.shape)} -> {tuple(cur_w.shape)}"

        if self.decoder_time is not None and not any(k.startswith("decoder_time.") for k in new_sd):
            for name, weight in self.decoder_time.state_dict().items():
                key = f"decoder_time.{name}"
                new_sd[key] = torch.zeros_like(weight)
                notes[key] = "new, zero initialized"
        self.load_state_dict(new_sd, strict=True)
        return notes

    @staticmethod
    def _build_enc_keep_mask(enc_padding_mask: torch.Tensor | None) -> torch.Tensor | None:
        """Convert (B, S) True=pad mask into (B, 1, 1, S) True=attend mask for SDPA."""
        if enc_padding_mask is None:
            return None
        keep = ~enc_padding_mask
        all_masked = ~keep.any(dim=-1, keepdim=True)
        if all_masked.any():
            keep = keep | all_masked
        return keep[:, None, None, :]

    def _struct_bar_features(self, plan: PlanBatch, batch: int, bars: int, zero_ssm: bool) -> torch.Tensor:
        """Cache lag matches, distant matches, progress and the current bar's audio descriptor."""
        if bars < 1:
            raise ValueError("STRUCT features require at least one bar")
        if plan.ssm_3ch is None or plan.ssm_3ch.shape != (batch, bars, bars, 3):
            raise ValueError(f"Expected ssm_3ch of shape {(batch, bars, bars, 3)}")
        for name in ("s1_sharp", "sp4_sharp", "s_max_src"):
            value = getattr(plan, name)
            if value is None or value.shape != (batch, bars, bars):
                raise ValueError(f"Expected {name} of shape {(batch, bars, bars)}")
        macro = plan.bar_macro_summary
        if macro is not None and macro.shape != (batch, bars, MACRO_SUMMARY_DIM):
            raise ValueError(f"Expected bar_macro_summary of shape {(batch, bars, MACRO_SUMMARY_DIM)}")

        b = torch.arange(bars, device=plan.s_max_src.device)
        progress = (b.float() / max(1, bars - 1)).view(1, bars, 1).expand(batch, -1, -1)
        if macro is None or zero_ssm:
            macro = progress.new_zeros(batch, bars, MACRO_SUMMARY_DIM)
        if zero_ssm:
            return torch.cat((progress.new_zeros(batch, bars, 11), progress, macro), dim=-1)

        src_ok = plan.s_max_src.diagonal(dim1=1, dim2=2) > 0
        lags = b.new_tensor(STRUCT_LOCAL_LAGS)
        k = b[:, None] - lags
        idx = k.clamp_min(0)
        local_ok = (k >= 0) & src_ok[:, idx]
        far_ok = (b[:, None] - b >= self.cfg.echo_min_lag_bars) & src_ok[:, None, :]
        has_far = far_ok.any(-1, keepdim=True)
        local, far = [], []
        for sim in (plan.s1_sharp, plan.sp4_sharp):
            local.append(sim.gather(2, idx.expand(batch, -1, -1)).masked_fill(~local_ok, 0.0))
            best = sim.masked_fill(~far_ok, -torch.inf).amax(-1, keepdim=True)
            far.append(best.masked_fill(~has_far, 0.0))
        return torch.cat((*local, *far, (far[1] >= 0.35).float(), progress, macro), dim=-1)

    def encode(
        self,
        acoustic: torch.Tensor,
        mert: torch.Tensor,
        meta: torch.Tensor,
        enc_region_ids: torch.Tensor,
        enc_padding_mask: torch.Tensor | None,
        const_ids: torch.Tensor,
        plan: PlanBatch | None = None,
        *,
        ablate_ssm: str = "none",
        disable_mirror_value: bool = False,
        disable_local_echo: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | EncoderContext:
        if (plan is None) != (self.rhythm is None):
            raise ValueError("Exactly V3/V4/Whole-song checkpoints require a PlanBatch")
        if ablate_ssm not in ("none", "off", "zero", "mismatch"):
            raise ValueError(f"Unsupported ablate_ssm mode: {ablate_ssm!r}")
        is_ssm_zero = ablate_ssm in ("off", "zero")
        if disable_local_echo and not self.cfg.enable_local_echo:
            raise ValueError("disable_local_echo requires v1.1 local Echo")
        if (ablate_ssm != "none" or disable_mirror_value) and not self.cfg.whole_song:
            raise ValueError("Causal interventions (ablate_ssm / disable_mirror_value) require a whole-song model")

        const_emb = self.tok_emb(const_ids)
        x = self.audio_frontend(acoustic, mert, meta, enc_region_ids, const_emb)
        if self.rhythm is not None:
            x = x + self.rhythm.encoder_input(plan)

        enc_keep_mask = self._build_enc_keep_mask(enc_padding_mask)

        if not self.cfg.whole_song:
            for layer in self.enc_layers:
                x = layer(x, attn_mask=enc_keep_mask)
            memory = self.enc_norm(x)
            if self.rhythm is not None:
                return self.rhythm.context(memory, enc_keep_mask, plan, acoustic=acoustic)
            return memory, enc_keep_mask

        # --- Shirabe-1 WholeSongAudioEncoder ---
        assert plan is not None and self.rhythm is not None
        B_batch, L24, _ = x.shape
        if L24 % 24 != 0:
            raise ValueError(f"Whole-song encoder frame length must be divisible by 24, got {L24}")
        B_bars = L24 // 24

        valid_24 = None if enc_padding_mask is None else (~enc_padding_mask)
        enc_pad_bars = (
            enc_padding_mask.view(B_batch, B_bars, 24).all(dim=-1)
            if enc_padding_mask is not None
            else None
        )

        # Resolve Audio-SSM tensors (and apply causal ablation if requested)
        s1_sharp = plan.s1_sharp
        sp4_sharp = plan.sp4_sharp
        ssm_3ch = plan.ssm_3ch
        s_max_src = plan.s_max_src
        macro_sum = plan.bar_macro_summary
        struct_bar_feats = None
        if self.struct_head is not None:
            struct_bar_feats = self._struct_bar_features(plan, B_batch, B_bars, is_ssm_zero)
            if macro_sum is None and self.cfg.enable_global_enc:
                macro_sum = struct_bar_feats[..., 12:]

        if self.cfg.enable_global_enc:
            if macro_sum is None or s1_sharp is None or sp4_sharp is None:
                raise ValueError("Whole-song model with enable_global_enc=True requires bar_macro_summary, s1_sharp, sp4_sharp")
            if is_ssm_zero:
                s1_sharp = torch.zeros_like(s1_sharp)
                sp4_sharp = torch.zeros_like(sp4_sharp)
                # Zero out the 8 SSM-derived past/future repeat & energy-diff channels; keep rel_pos/energy_rank
                macro_sum = macro_sum.clone()
                macro_sum[..., :8] = 0.0
            assert self.macro_summary_proj is not None
            macro_24 = self.macro_summary_proj(macro_sum.to(x.dtype)).repeat_interleave(24, dim=1)
            if valid_24 is not None:
                macro_24 = macro_24 * valid_24.unsqueeze(-1).to(x.dtype)
            x = x + macro_24

        if self.cfg.enable_ssm_bias:
            if ssm_3ch is None or s_max_src is None:
                raise ValueError("Whole-song model with enable_ssm_bias=True requires ssm_3ch and s_max_src")
            if is_ssm_zero:
                ssm_3ch = torch.zeros_like(ssm_3ch)
                s_max_src = torch.zeros_like(s_max_src)

        use_ckpt = self.enc_gradient_checkpointing and self.training
        for layer in self.enc_layers:
            if use_ckpt:
                x = grad_checkpoint(layer, x, valid_24, use_reentrant=False)
            else:
                x = layer(x, valid_24)

        enc_1: torch.Tensor | None = None
        if self.cfg.enable_global_enc:
            assert (
                self.down_24_to_4 is not None
                and self.global_enc_layers is not None
                and self.up_4_to_24 is not None
                and self.enc1_proj is not None
                and self.enc1_norm is not None
                and s1_sharp is not None
            )
            x4 = self.down_24_to_4(x.transpose(1, 2)).transpose(1, 2)  # (B, B_bars*4, D)
            valid_4 = (
                valid_24.view(B_batch, B_bars * 4, 6).any(dim=-1)
                if valid_24 is not None
                else None
            )
            for glayer in self.global_enc_layers:
                if use_ckpt:
                    x4 = grad_checkpoint(glayer, x4, s1_sharp, valid_4, use_reentrant=False)
                else:
                    x4 = glayer(x4, s1_sharp, valid_4)
            enc_24 = self.enc_norm(x + self.up_4_to_24(x4).repeat_interleave(6, dim=1))
            enc_1 = self.enc1_norm(self.enc1_proj(x4.reshape(B_batch, B_bars, 4, self.cfg.d_model).mean(dim=2)))
        else:
            enc_24 = self.enc_norm(x)

        ctx = self.rhythm.context(enc_24, enc_keep_mask, plan, acoustic=acoustic)
        return replace(
            ctx,
            enc_1=enc_1,
            enc_pad_bars=enc_pad_bars,
            num_enc_bars=B_bars,
            struct_bar_feats=struct_bar_feats,
            s1_sharp=s1_sharp,
            sp4_sharp=sp4_sharp,
            ssm_3ch=ssm_3ch,
            s_max_src=s_max_src,
            ablate_ssm=ablate_ssm,
            disable_mirror_value=bool(disable_mirror_value),
            disable_local_echo=disable_local_echo,
        )

    def allocate_static_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        memory: torch.Tensor | EncoderContext,
        dtype: torch.dtype | None = None,
        *,
        need_eviction: bool = True,
    ) -> DecoderCache:
        """Pre-allocate static self-attention KV buffers, cross-attention KV, and Whole-song invariant bias tables once."""
        context = memory if isinstance(memory, EncoderContext) else None
        if context is not None:
            if context.enc_1 is not None:
                mem_all = torch.cat((context.memory, context.enc_1), dim=1)
            else:
                mem_all = context.memory
        else:
            mem_all = memory
        dev = mem_all.device
        dt = dtype if dtype is not None else mem_all.dtype
        head_dim = self.cfg.d_model // self.cfg.nhead
        cache = DecoderCache()
        cache.context = context

        lag_bucket = mod_period = causal_bar = None
        if self.cfg.whole_song:
            assert context is not None
            cache.tok_bar_buf = torch.full((batch_size, max_seq_len), -1, dtype=torch.long, device=dev)
            cache.tok_pos_buf = torch.full((batch_size, max_seq_len), -1, dtype=torch.long, device=dev)
            cache.k_raw_bufs = []
            cache.k_echo_bufs = []
            cache.k_echo_loc_bufs = []
            cache.v_mir_bufs = []
            cache.v_both_bufs = []
            cache.ws_layer_caches = []
            B_bars = int(context.num_enc_bars)
            if self.cfg.enable_ssm_bias:
                assert context.s_max_src is not None
                lag_bucket, mod_period, causal_bar = _build_lag_and_period_tables(B_bars, dev)
                cache.ws_s_past_bar = torch.where(
                    causal_bar.unsqueeze(0), context.s_max_src.to(dt), torch.zeros((), device=dev, dtype=dt)
                ).contiguous()

        for layer in self.dec_layers:
            k_buf = torch.empty((batch_size, self.cfg.nhead, max_seq_len, head_dim), dtype=dt, device=dev)
            ck, cv = layer.project_cross_kv(mem_all)
            if self.cfg.whole_song:
                assert (
                    cache.k_raw_bufs is not None
                    and cache.k_echo_bufs is not None
                    and cache.v_mir_bufs is not None
                    and cache.v_both_bufs is not None
                    and cache.ws_layer_caches is not None
                    and context is not None
                )
                assert isinstance(layer, WholeSongDecoderLayer)
                if need_eviction:
                    cache.k_raw_bufs.append(
                        torch.empty((batch_size, self.cfg.nhead, max_seq_len, head_dim), dtype=dt, device=dev)
                    )
                else:
                    cache.k_raw_bufs.append(None)
                if layer.enable_mirror_value:
                    # Allocate one contiguous [v | v_mir] buffer so Past-Echo SDPA needs zero torch.cat copies.
                    v_both_buf = torch.empty((batch_size, self.cfg.nhead, max_seq_len, 2 * head_dim), dtype=dt, device=dev)
                    v_buf = v_both_buf[..., :head_dim]
                    v_mir_buf = v_both_buf[..., head_dim:]
                    cache.k_echo_bufs.append(
                        torch.empty((batch_size, self.cfg.nhead, max_seq_len, layer.echo_head_dim), dtype=dt, device=dev)
                    )
                    cache.v_mir_bufs.append(v_mir_buf)
                    cache.v_both_bufs.append(v_both_buf)
                else:
                    v_buf = torch.empty((batch_size, self.cfg.nhead, max_seq_len, head_dim), dtype=dt, device=dev)
                    cache.k_echo_bufs.append(None)
                    cache.v_mir_bufs.append(None)
                    cache.v_both_bufs.append(None)
                cache.k_echo_loc_bufs.append(
                    torch.empty_like(cache.k_echo_bufs[-1]) if layer.enable_mirror_value and layer.local_lags else None
                )
                cache.ws_layer_caches.append(
                    layer.precompute_static_cache(
                        ck.to(dt),
                        cv.to(dt),
                        context.enc_keep_mask,
                        int(context.num_enc_bars),
                        dt,
                        ssm_3ch=context.ssm_3ch,
                        lag_bucket=lag_bucket,
                        mod_period=mod_period,
                        causal_bar=causal_bar,
                        pos_3tbl=self.pos_3tbl,
                        s1_sharp=context.s1_sharp,
                        sp4_sharp=context.sp4_sharp,
                        enc_pad_bars=context.enc_pad_bars,
                    )
                )
            else:
                v_buf = torch.empty((batch_size, self.cfg.nhead, max_seq_len, head_dim), dtype=dt, device=dev)
            cache.append(((k_buf, v_buf), (ck, cv)))
        return cache

    @torch.no_grad()
    def evict_kv_cache(
        self,
        cache: DecoderCache,
        key_valid_buf: torch.Tensor,
        cur_bar: int,
        prefix_len: int,
        *,
        target_keep: int | None = None,
        keep_recent_bars: int | None = None,
    ) -> int:
        """Pre-RoPE similarity-aware KV-Cache eviction for ultra-long songs (>160 bars / >6,144 tokens).

        Preserves:
          1. Prefix sink `[0, prefix_len)`
          2. Recent `keep_recent_bars` bars (`tok_bar >= cur_bar - keep_recent_bars`)
          3. Earlier full bars ranked by max 4-bar audio similarity `S_p4` to remaining future bars `[cur_bar, B)`
             up to `target_keep` total tokens.

        Re-rotates `K_raw` with contiguous RoPE positions `[0, K_kept)` while preserving exact original
        `(tok_bar, tok_pos)` coordinates for Audio-SSM, Music-Lag, and Cross-Attention relative biases.
        """
        if not self.cfg.whole_song:
            raise ValueError("evict_kv_cache is only supported for Shirabe-1 models")
        if cache.tok_bar_buf is None or cache.tok_pos_buf is None or cache.k_raw_bufs is None:
            raise ValueError("DecoderCache missing Whole-song Pre-RoPE buffers")
        if cache.context is None:
            raise ValueError("DecoderCache missing EncoderContext")
        if cache.tok_bar_buf.size(0) != 1:
            raise ValueError("Pre-RoPE similarity-aware KV eviction currently requires batch_size=1")

        cur_len = int(cache.length)
        eff_target = int(self.cfg.kv_target_keep if target_keep is None else target_keep)
        eff_recent = int(self.cfg.kv_keep_recent_bars if keep_recent_bars is None else keep_recent_bars)
        if cur_len <= eff_target:
            return cur_len

        device = cache.tok_bar_buf.device
        tb = cache.tok_bar_buf[0, :cur_len].detach().cpu().numpy()
        kv_valid = key_valid_buf[0, :cur_len].detach().cpu().numpy()
        B_bars = int(cache.context.num_enc_bars)

        # 1. Permanent Prefix Sink
        sink_set = set(range(min(prefix_len, cur_len)))
        # 2. Recent bars (all tokens with bar >= cur_bar - keep_recent_bars)
        recent_lo = max(0, int(cur_bar) - eff_recent)
        recent_indices = [i for i in range(prefix_len, cur_len) if kv_valid[i] and tb[i] >= recent_lo]

        if len(sink_set) + len(recent_indices) >= eff_target:
            # Extreme density fallback: preserve full prefix + newest tail tokens up to eff_target
            tail_budget = max(0, eff_target - len(sink_set))
            kept_idx = sorted(sink_set) + (recent_indices[-tail_budget:] if tail_budget > 0 else [])
        else:
            kept_set = set(sink_set) | set(recent_indices)
            # Group older tokens by complete bar so bars are kept/evicted intact
            bar_to_indices: dict[int, list[int]] = {}
            for i in range(prefix_len, cur_len):
                if i in kept_set or not kv_valid[i]:
                    continue
                b = int(tb[i])
                if 0 <= b < recent_lo:
                    bar_to_indices.setdefault(b, []).append(i)

            # Score each older bar by max S_p4 similarity against remaining ungenerated future bars
            sp4 = cache.context.sp4_sharp
            if sp4 is not None and 0 <= cur_bar < B_bars:
                fut_scores = sp4[0, cur_bar:B_bars, :].max(dim=0).values.detach().cpu().numpy()
            else:
                fut_scores = np.zeros(B_bars, dtype=np.float32)

            ranked_bars = sorted(
                bar_to_indices.keys(),
                key=lambda b: (float(fut_scores[b]) if b < len(fut_scores) else 0.0, b),
                reverse=True,
            )
            for b in ranked_bars:
                idxs = bar_to_indices[b]
                if len(kept_set) + len(idxs) <= eff_target:
                    kept_set.update(idxs)
            kept_idx = sorted(kept_set)

        k_kept = len(kept_idx)
        idx_t = torch.tensor(kept_idx, dtype=torch.long, device=device)

        # Compact coordinate & key-validity buffers (preserving true original bar/pos!)
        cache.tok_bar_buf[:, :k_kept] = cache.tok_bar_buf.index_select(1, idx_t)
        cache.tok_bar_buf[:, k_kept:] = -1
        cache.tok_pos_buf[:, :k_kept] = cache.tok_pos_buf.index_select(1, idx_t)
        cache.tok_pos_buf[:, k_kept:] = -1
        key_valid_buf[:, :k_kept] = key_valid_buf.index_select(1, idx_t)
        key_valid_buf[:, k_kept:] = False

        # Compact K_raw and V_eff, then re-rotate K_raw onto contiguous RoPE positions [0, k_kept)
        new_pos = torch.arange(k_kept, device=device, dtype=torch.long).unsqueeze(0)
        head_dim = self.cfg.d_model // self.cfg.nhead
        k_dtype = cache[0][0][0].dtype
        cos, sin = _compute_rope_cos_sin(new_pos, head_dim, self.cfg.rope_theta_dec, k_dtype)

        for layer_idx in range(len(self.dec_layers)):
            k_buf, v_buf = cache[layer_idx][0]
            k_raw_buf = cache.k_raw_bufs[layer_idx]
            if k_raw_buf is None:
                raise ValueError("evict_kv_cache requires allocate_static_kv_cache(..., need_eviction=True)")
            k_raw_kept = k_raw_buf.index_select(2, idx_t)
            v_kept = v_buf.index_select(2, idx_t)
            k_raw_buf[:, :, :k_kept, :] = k_raw_kept
            v_buf[:, :, :k_kept, :] = v_kept
            k_buf[:, :, :k_kept, :] = _apply_rope(k_raw_kept, cos, sin)
            if cache.k_echo_bufs is not None and cache.k_echo_bufs[layer_idx] is not None:
                ke_buf = cache.k_echo_bufs[layer_idx]
                assert ke_buf is not None
                ke_buf[:, :, :k_kept, :] = ke_buf.index_select(2, idx_t)
            if cache.k_echo_loc_bufs is not None and cache.k_echo_loc_bufs[layer_idx] is not None:
                local = cache.k_echo_loc_bufs[layer_idx]
                local[:, :, :k_kept] = local.index_select(2, idx_t)
            if cache.v_mir_bufs is not None and cache.v_mir_bufs[layer_idx] is not None:
                vm_buf = cache.v_mir_bufs[layer_idx]
                assert vm_buf is not None
                vm_buf[:, :, :k_kept, :] = vm_buf.index_select(2, idx_t)

        cache.length = k_kept
        cache.eviction_count += 1
        return k_kept

    def decoder_input(
        self,
        ids: torch.Tensor,
        segments: torch.Tensor,
        positions: torch.Tensor,
        previous: TimeState | ScanState | None = None,
        context: EncoderContext | None = None,
        *,
        return_coords: bool = False,
    ):
        x = self.tok_emb(ids) * math.sqrt(self.cfg.d_model) + self.dec_seg_emb(segments)
        if self.dec_pos_emb is not None:
            x = x + self.dec_pos_emb(positions.clamp(0, self.cfg.max_dec_len - 1))
        state = None
        readout = None
        if self.decoder_time is not None:
            time, state = self.decoder_time(ids, segments, previous)
            x = x + time
        if self.rhythm is not None:
            if context is None:
                raise ValueError("Missing V3/V4/Whole-song encoder context")
            residual, state, readout = self.rhythm.forward_with_readout(ids, segments, context, previous)
            x = x + residual
        out = self.dec_drop(x)
        if return_coords:
            return out, state, readout
        return out, state

    def decode(
        self,
        dec_input_ids: torch.Tensor,
        dec_segment_ids: torch.Tensor,
        memory: torch.Tensor | EncoderContext,
        enc_keep_mask: torch.Tensor | None = None,
        self_attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
        cache_pos: int | None = None,
        cache_index: torch.Tensor | None = None,
        return_hidden: bool = False,
        return_tok_bar: bool = False,
        assume_nonneg_q_bars: bool = False,
    ):
        B, T = dec_input_ids.shape
        past_len = cache_pos if cache_pos is not None else (
            past_key_values[0][0][0].shape[2] if past_key_values is not None else 0
        )
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=dec_input_ids.device).expand(B, T)

        context = memory if isinstance(memory, EncoderContext) else None
        if context is not None:
            if past_key_values is not None and past_key_values.context is not context:
                raise ValueError("Cannot reuse KV cache across encoder contexts")
            memory_24, enc_keep_mask = context.memory, context.enc_keep_mask
        else:
            memory_24 = memory

        if cache_index is not None:
            # During graph replay the write slot moves on GPU. Attention reads a
            # fixed-width bucket and key_valid masks the unused tail.
            if T != 1 or cache_pos is None or self_attn_mask is None or not use_cache:
                raise ValueError("Indexed cache writes require a masked, cached single step")
            cache_pos = self_attn_mask.size(-1) - 1

        previous = None
        if (self.decoder_time is not None or self.rhythm is not None) and past_len:
            if (not isinstance(past_key_values, DecoderCache) or past_key_values.time_state is None
                    or past_key_values.length != past_len):
                raise ValueError(f"Missing or misaligned decoder cache at position {past_len}")
            previous = past_key_values.time_state

        x, state, readout = self.decoder_input(
            dec_input_ids, dec_segment_ids, position_ids, previous, context, return_coords=True
        )

        if past_len and T > 1 and self_attn_mask is None:
            keys = torch.arange(past_len + T, device=x.device)
            self_attn_mask = keys[None, :] <= keys[past_len:, None]
        is_causal = past_len == 0 and self_attn_mask is None

        new_cache = DecoderCache()
        new_cache.context = context
        new_cache.time_state = state
        new_cache.length = past_len + T

        if not self.cfg.whole_song:
            for idx, layer in enumerate(self.dec_layers):
                p_self = past_key_values[idx][0] if past_key_values is not None else None
                p_cross = past_key_values[idx][1] if past_key_values is not None else None
                x, n_self, n_cross = layer(
                    x,
                    memory=memory_24,
                    cross_attn_mask=enc_keep_mask,
                    self_attn_mask=self_attn_mask,
                    is_causal_self=is_causal,
                    past_self_kv=p_self,
                    past_cross_kv=p_cross,
                    use_cache=use_cache,
                    cache_pos=cache_pos,
                    cache_index=cache_index,
                )
                if use_cache:
                    assert n_self is not None and n_cross is not None
                    new_cache.append((n_self, n_cross))
            hidden = self.dec_norm(x)
            logits = self.lm_head(hidden)
            cache_out = new_cache if use_cache else None
            if return_tok_bar:
                target_bar = readout.bar_idx if readout is not None else torch.full_like(dec_input_ids, -1)
                if return_hidden:
                    return logits, cache_out, hidden, target_bar
                return logits, cache_out, target_bar
            if return_hidden:
                return logits, cache_out, hidden
            return logits, cache_out

        # --- Shirabe-1 Whole-Song Causal Decoder ---
        assert context is not None and readout is not None and self.rhythm is not None
        B_bars = int(context.num_enc_bars)
        # Skip full-song torch.cat when past_cross_kv is already cached
        memory_all = (
            None
            if past_key_values is not None
            else (
                torch.cat((context.memory, context.enc_1), dim=1)
                if context.enc_1 is not None
                else context.memory
            )
        )

        # Compute exact target bar (for 16-bar chunked calibration) and encoder-aligned bar (for SSM & Cross-Attn)
        stop_flag = self.rhythm.rules[dec_input_ids][..., 7] != 0
        is_active_bar = (dec_segment_ids == 1) & (readout.bar_idx >= 0) & (~stop_flag)
        target_bar = torch.where(is_active_bar, readout.bar_idx, torch.full_like(readout.bar_idx, -1))
        left_bars = self.rhythm._resolve_left_ticks(context.plan, B, dec_input_ids.device) // 96
        q_bars = torch.where(
            is_active_bar,
            (left_bars + readout.bar_idx).clamp(0, max(0, B_bars - 1)),
            torch.full_like(readout.bar_idx, -1),
        )
        q_pos = torch.where(is_active_bar & (readout.pos >= 0), readout.pos, torch.full_like(readout.pos, -1))

        cur_struct = None
        if self.cfg.enable_struct_tokens:
            previous_struct = past_key_values.cur_struct if past_len else None
            if past_len and previous_struct is None:
                raise ValueError("Missing cached STRUCT state")
            cur_struct = DecoderTime.scan_struct(dec_input_ids, dec_segment_ids, self.struct_bar_id, previous_struct)
            new_cache.cur_struct = cur_struct[:, -1:]

        # Mirror-View Value embedding (shared across Layers 2-5)
        e_mir: torch.Tensor | None = None
        if self.cfg.enable_mirror_value and not context.disable_mirror_value:
            e_mir = self.tok_emb(self.mirror_tok_lut[dec_input_ids]) * math.sqrt(self.cfg.d_model)

        # Update cached token bar/pos buffers for static or dynamic KV-cache
        k_bars_all: torch.Tensor | None = None
        k_pos_all: torch.Tensor | None = None
        ws_layer_caches = past_key_values.ws_layer_caches if past_key_values is not None else None
        ws_s_past_bar = past_key_values.ws_s_past_bar if past_key_values is not None else None
        if past_key_values is not None and cache_pos is not None and past_key_values.tok_bar_buf is not None:
            assert past_key_values.tok_pos_buf is not None
            end_pos = cache_pos + T
            _write_cache(past_key_values.tok_bar_buf, q_bars, cache_pos, cache_index)
            _write_cache(past_key_values.tok_pos_buf, q_pos, cache_pos, cache_index)
            k_bars_all = past_key_values.tok_bar_buf[:, :end_pos]
            k_pos_all = past_key_values.tok_pos_buf[:, :end_pos]
            new_cache.tok_bar_buf = past_key_values.tok_bar_buf
            new_cache.tok_pos_buf = past_key_values.tok_pos_buf
            new_cache.k_raw_bufs = past_key_values.k_raw_bufs
            new_cache.k_echo_bufs = past_key_values.k_echo_bufs
            new_cache.k_echo_loc_bufs = past_key_values.k_echo_loc_bufs
            new_cache.v_mir_bufs = past_key_values.v_mir_bufs
            new_cache.v_both_bufs = past_key_values.v_both_bufs
            new_cache.ws_layer_caches = ws_layer_caches
            new_cache.ws_s_past_bar = ws_s_past_bar
            new_cache.eviction_count = past_key_values.eviction_count
        elif past_key_values is not None and past_key_values.tok_bar_buf is not None:
            assert past_key_values.tok_pos_buf is not None
            k_bars_all = torch.cat((past_key_values.tok_bar_buf, q_bars), dim=1)
            k_pos_all = torch.cat((past_key_values.tok_pos_buf, q_pos), dim=1)
            if use_cache:
                new_cache.tok_bar_buf = k_bars_all
                new_cache.tok_pos_buf = k_pos_all
        elif use_cache:
            k_bars_all = q_bars
            k_pos_all = q_pos
            new_cache.tok_bar_buf = q_bars
            new_cache.tok_pos_buf = q_pos

        # Check q_bars < 0 at most ONCE across all 6 layers (0 times when caller guarantees active non-neg step)
        if T == 1 and ws_layer_caches is not None:
            q_bars_has_neg = False if assume_nonneg_q_bars else bool((q_bars < 0).any().item())
        else:
            q_bars_has_neg = True

        # Precompute shared non-differentiable bar/pos tables only when not already in static cache
        lag_bucket = mod_period = causal_bar = None
        bar_oh = bar_oh_t = pos_oh = pos_oh_t = s_tok_past = causal_tok = None
        if self.cfg.enable_ssm_bias and ws_layer_caches is None:
            assert context.ssm_3ch is not None and context.s_max_src is not None
            lag_bucket, mod_period, causal_bar = _build_lag_and_period_tables(B_bars, x.device)
            if past_key_values is None and not use_cache:
                dt = x.dtype
                bar_oh = F.one_hot(q_bars.clamp(0, max(0, B_bars - 1)), B_bars).to(dt) * (q_bars >= 0).unsqueeze(-1).to(dt)
                bar_oh_t = bar_oh.transpose(1, 2).contiguous()
                pos_oh = F.one_hot(q_pos.clamp(0, 95), 96).to(dt) * (q_pos >= 0).unsqueeze(-1).to(dt)
                pos_oh_t = pos_oh.transpose(1, 2).contiguous()
                s_past_bar = torch.where(
                    causal_bar.unsqueeze(0), context.s_max_src.to(dt), torch.zeros((), device=x.device, dtype=dt)
                )
                s_tok_past = torch.matmul(bar_oh, torch.matmul(s_past_bar, bar_oh_t))
                causal_tok = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)

        # Precompute shared T == 1 step coordinates & RoPE ONCE across all 6 whole-song layers (~120 fewer kernels/step)
        step_meta: dict[str, torch.Tensor] | None = None
        if T == 1 and ws_layer_caches is not None and k_bars_all is not None and k_pos_all is not None:
            l0 = self.dec_layers[0]
            assert isinstance(l0, WholeSongDecoderLayer)
            rope_dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
            rcos, rsin = _compute_rope_cos_sin(position_ids, l0.head_dim, l0.rope_theta, rope_dt, inv_freq=l0.rope_inv_freq)
            b_idx_1d = torch.arange(B, device=x.device)
            qb_valid = q_bars >= 0
            kb_valid = k_bars_all >= 0
            pair_b = qb_valid & kb_valid
            qb_c_1d = q_bars[:, 0].clamp(0, B_bars - 1)
            kb_c = k_bars_all.clamp(0, B_bars - 1)
            pair_p = pair_b & (q_pos >= 0) & (k_pos_all >= 0)
            qp_c = q_pos.clamp(0, 95)
            kp_c = k_pos_all.clamp(0, 95)
            rel_offsets = ws_layer_caches[0].get("rel_offsets")
            step_meta = {
                "rope_cos": rcos,
                "rope_sin": rsin,
                "b_idx_1d": b_idx_1d,
                "b_idx_2d": b_idx_1d[:, None],
                "qb_valid": qb_valid,
                "pair_b": pair_b,
                "qb_c_1d": qb_c_1d,
                "kb_c": kb_c,
                "kb_c_exp": kb_c[:, None, :].expand(-1, self.cfg.nhead, -1),
                "pair_p": pair_p,
                "qp_c": qp_c,
                "kp_c": kp_c,
                "s_val": (
                    ws_s_past_bar[b_idx_1d, qb_c_1d].gather(1, kb_c)
                    if ws_s_past_bar is not None
                    else torch.zeros((B, k_bars_all.size(1)), device=x.device, dtype=rope_dt)
                ),
            }
            if rel_offsets is not None:
                step_meta["idx_bars"] = qb_c_1d[:, None] + rel_offsets[None, :]

        # Precompute Path-3 16-bar Cross-Attn block plan ONCE across all 6 layers (avoids 6-12x GPU->CPU copies)
        cross_block_plan = None
        if T > 1 and B_bars > 32 and ws_layer_caches is None:
            W_cross = self.cfg.cross_window_bars
            cross_block_plan = []
            for bi in range(B):
                tb = q_bars[bi]
                neg_idx = torch.nonzero(tb < 0, as_tuple=True)[0]
                tb_cpu = tb.detach().cpu().numpy()
                blocks = []
                for b0 in range(0, B_bars, 16):
                    b1 = min(B_bars, b0 + 16)
                    idx_np = np.flatnonzero((tb_cpu >= b0) & (tb_cpu < b1))
                    if len(idx_np) == 0:
                        continue
                    is_contig = (int(idx_np[-1]) - int(idx_np[0]) + 1) == len(idx_np)
                    if is_contig:
                        blocks.append((True, int(idx_np[0]), int(idx_np[-1]) + 1, None, max(0, b0 - W_cross), min(B_bars, b1 + W_cross)))
                    else:
                        idx_t = torch.from_numpy(idx_np).to(device=x.device, dtype=torch.long)
                        blocks.append((False, 0, 0, idx_t, max(0, b0 - W_cross), min(B_bars, b1 + W_cross)))
                cross_block_plan.append((neg_idx, blocks))

        use_ckpt = self.gradient_checkpointing and self.training and (not use_cache) and (past_key_values is None)
        for idx, layer in enumerate(self.dec_layers):
            assert isinstance(layer, WholeSongDecoderLayer)
            p_self = past_key_values[idx][0] if past_key_values is not None else None
            p_cross = past_key_values[idx][1] if past_key_values is not None else None
            k_raw_b = (
                past_key_values.k_raw_bufs[idx]
                if (past_key_values is not None and past_key_values.k_raw_bufs is not None)
                else None
            )
            k_echo_b = (
                past_key_values.k_echo_bufs[idx]
                if (past_key_values is not None and past_key_values.k_echo_bufs is not None)
                else None
            )
            v_mir_b = (
                past_key_values.v_mir_bufs[idx]
                if (past_key_values is not None and past_key_values.v_mir_bufs is not None)
                else None
            )
            v_both_b = (
                past_key_values.v_both_bufs[idx]
                if (past_key_values is not None and past_key_values.v_both_bufs is not None)
                else None
            )
            layer_sc = ws_layer_caches[idx] if ws_layer_caches is not None else None
            if use_ckpt:
                def _layer_fn(
                    _x, _mem, _pos_ids, _qb, _qp, _emir,
                    _boh, _boht, _poh, _poht, _stp, _ct,
                    _ssm3, _smax, _s1, _sp4, _lb, _mp, _cb, _p3,
                    _ekm, _epb, _sam, _l=layer, _cbp=cross_block_plan,
                ):
                    out, _, _ = _l(
                        _x,
                        _mem,
                        _pos_ids,
                        _qb,
                        _qp,
                        B_bars,
                        e_mir=_emir,
                        disable_mirror_value=context.disable_mirror_value,
                        cur_struct=cur_struct, disable_local_echo=context.disable_local_echo,
                        enc_keep_mask=_ekm,
                        enc_pad_bars=_epb,
                        self_attn_mask=_sam,
                        is_causal_self=is_causal,
                        bar_oh=_boh,
                        bar_oh_t=_boht,
                        pos_oh=_poh,
                        pos_oh_t=_poht,
                        s_tok_past=_stp,
                        causal_tok=_ct,
                        ssm_3ch=_ssm3,
                        s_max_src=_smax,
                        s1_sharp=_s1,
                        sp4_sharp=_sp4,
                        lag_bucket=_lb,
                        mod_period=_mp,
                        causal_bar=_cb,
                        pos_3tbl=_p3,
                        cross_block_plan=_cbp,
                    )
                    return out

                x = grad_checkpoint(
                    _layer_fn,
                    x, memory_all, position_ids, q_bars, q_pos, e_mir,
                    bar_oh, bar_oh_t, pos_oh, pos_oh_t, s_tok_past, causal_tok,
                    context.ssm_3ch, context.s_max_src, context.s1_sharp, context.sp4_sharp,
                    lag_bucket, mod_period, causal_bar, self.pos_3tbl,
                    enc_keep_mask, context.enc_pad_bars, self_attn_mask,
                    use_reentrant=False,
                )
            else:
                x, n_self, n_cross = layer(
                    x,
                    memory_all,
                    position_ids,
                    q_bars,
                    q_pos,
                    B_bars,
                    e_mir=e_mir,
                    disable_mirror_value=context.disable_mirror_value,
                    cur_struct=cur_struct, disable_local_echo=context.disable_local_echo,
                    enc_keep_mask=enc_keep_mask,
                    enc_pad_bars=context.enc_pad_bars,
                    self_attn_mask=self_attn_mask,
                    is_causal_self=is_causal,
                    bar_oh=bar_oh,
                    bar_oh_t=bar_oh_t,
                    pos_oh=pos_oh,
                    pos_oh_t=pos_oh_t,
                    s_tok_past=s_tok_past,
                    causal_tok=causal_tok,
                    ssm_3ch=context.ssm_3ch,
                    s_max_src=context.s_max_src,
                    s1_sharp=context.s1_sharp,
                    sp4_sharp=context.sp4_sharp,
                    lag_bucket=lag_bucket,
                    mod_period=mod_period,
                    causal_bar=causal_bar,
                    pos_3tbl=self.pos_3tbl,
                    k_bars_all=k_bars_all,
                    k_pos_all=k_pos_all,
                    past_self_kv=p_self,
                    past_cross_kv=p_cross,
                    k_raw_buf=k_raw_b,
                    k_echo_buf=k_echo_b,
                    k_echo_loc_buf=(past_key_values.k_echo_loc_bufs[idx]
                                    if past_key_values is not None and past_key_values.k_echo_loc_bufs is not None else None),
                    v_mir_buf=v_mir_b,
                    v_both_buf=v_both_b,
                    use_cache=use_cache,
                    cache_pos=cache_pos,
                    cache_index=cache_index,
                    static_cache=layer_sc,
                    precomp_s_past_bar=ws_s_past_bar,
                    q_bars_has_neg=q_bars_has_neg,
                    cross_block_plan=cross_block_plan,
                    step_meta=step_meta,
                )
                if use_cache:
                    assert n_self is not None and n_cross is not None
                    new_cache.append((n_self, n_cross))

        hidden = self.dec_norm(x)
        logits = self.lm_head(hidden)
        if self.struct_head is not None:
            feats = context.struct_bar_feats
            if feats is None or feats.shape != (B, B_bars, 22):
                raise ValueError(f"Expected STRUCT features of shape {(B, B_bars, 22)}")
            idx = q_bars.clamp(0, B_bars - 1).unsqueeze(-1).expand(-1, -1, 22)
            feat = feats.gather(1, idx).masked_fill((q_bars < 0).unsqueeze(-1), 0)
            delta = self.struct_head(torch.cat((self.struct_norm(hidden), feat.to(hidden.dtype)), dim=-1))
            logits = torch.cat((logits[..., :350], logits[..., 350:357] + delta), dim=-1)
        cache_out = new_cache if use_cache else None
        if return_tok_bar:
            if return_hidden:
                return logits, cache_out, hidden, target_bar
            return logits, cache_out, target_bar
        if return_hidden:
            return logits, cache_out, hidden
        return logits, cache_out

    def predict_role_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.role_head is None:
            raise ValueError("role_head is only available when sustain_conditioned=True")
        return self.role_head(hidden)

    def forward(
        self,
        acoustic: torch.Tensor,
        mert: torch.Tensor,
        meta: torch.Tensor,
        enc_region_ids: torch.Tensor,
        enc_padding_mask: torch.Tensor | None,
        dec_input_ids: torch.Tensor,
        dec_segment_ids: torch.Tensor,
        const_ids: torch.Tensor,
        plan: PlanBatch | None = None,
        return_role_logits: bool = False,
        return_tok_bar: bool = False,
        ablate_ssm: str = "none",
        disable_mirror_value: bool = False,
        disable_local_echo: bool = False,
    ):
        encoded = self.encode(
            acoustic=acoustic,
            mert=mert,
            meta=meta,
            enc_region_ids=enc_region_ids,
            enc_padding_mask=enc_padding_mask,
            const_ids=const_ids,
            plan=plan,
            ablate_ssm=ablate_ssm,
            disable_mirror_value=disable_mirror_value,
            disable_local_echo=disable_local_echo,
        )
        memory, enc_keep_mask = (encoded, None) if isinstance(encoded, EncoderContext) else encoded
        if return_role_logits and return_tok_bar:
            logits, _, hidden, tok_bar = self.decode(
                dec_input_ids=dec_input_ids,
                dec_segment_ids=dec_segment_ids,
                memory=memory,
                enc_keep_mask=enc_keep_mask,
                use_cache=False,
                return_hidden=True,
                return_tok_bar=True,
            )
            return logits, self.predict_role_logits(hidden), tok_bar
        if return_role_logits:
            logits, _, hidden = self.decode(
                dec_input_ids=dec_input_ids,
                dec_segment_ids=dec_segment_ids,
                memory=memory,
                enc_keep_mask=enc_keep_mask,
                use_cache=False,
                return_hidden=True,
            )
            return logits, self.predict_role_logits(hidden)
        if return_tok_bar:
            logits, _, tok_bar = self.decode(
                dec_input_ids=dec_input_ids,
                dec_segment_ids=dec_segment_ids,
                memory=memory,
                enc_keep_mask=enc_keep_mask,
                use_cache=False,
                return_tok_bar=True,
            )
            return logits, tok_bar
        logits, _ = self.decode(
            dec_input_ids=dec_input_ids,
            dec_segment_ids=dec_segment_ids,
            memory=memory,
            enc_keep_mask=enc_keep_mask,
            use_cache=False,
        )
        return logits
