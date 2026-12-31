"""Charter Shirabe conditioning. All time indices are local, zero-based and input-side causal."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .dataset import WindowVocab
from .sustain_plan import SUSTAIN_FEATURE_DIM

# Indices in 100-dim acoustic features for melodic stems (vocals: 72..85, other: 86..99)
MELODY_ACOUSTIC_START = 72
MELODY_ACOUSTIC_END = 100
MELODY_RAW_DIM = MELODY_ACOUSTIC_END - MELODY_ACOUSTIC_START  # 28
SUSTAIN_HIST_DIM = 24  # 2 arcs * 8 + 4 holds * 2


@dataclass(frozen=True)
class PlanBatch:
    rhythm_plan: Tensor
    tick_ms: Tensor
    tick_valid: Tensor
    plan_available: Tensor
    target_tick_mask: Tensor
    must_close_before_eos: Tensor
    sustain_plan: Tensor | None = None
    # Optional Shirabe-1 whole-song / long-crop metadata & Audio-SSM tensors
    left_offset_ticks: Tensor | None = None   # (B,) long: ctx_left_bars * 96 per item
    bar_offset: Tensor | None = None          # (B,) long: absolute start bar in full song
    total_song_bars: Tensor | None = None     # (B,) long: full song total bars
    bar_macro_summary: Tensor | None = None   # (B, B_bars, 10) float32
    s1_sharp: Tensor | None = None            # (B, B_bars, B_bars) float32
    sp4_sharp: Tensor | None = None           # (B, B_bars, B_bars) float32
    ssm_3ch: Tensor | None = None             # (B, B_bars, B_bars, 3) float32 [S1_src, S_lead4_src, S_trail4_src]
    s_max_src: Tensor | None = None           # (B, B_bars, B_bars) float32 max(S1_src, S_p4_src)

    @classmethod
    def from_views(cls, views, close_flags, device, sustain_plans=None, **ws_extras):
        features = [v.features(close) for v, close in zip(views, close_flags, strict=True)]
        core_keys = (
            "rhythm_plan",
            "tick_ms",
            "tick_valid",
            "plan_available",
            "target_tick_mask",
            "must_close_before_eos",
        )
        batch = {
            k: torch.stack([torch.as_tensor(row[k]) for row in features])
            for k in core_keys
        }
        if sustain_plans is not None:
            batch["sustain_plan"] = torch.stack([torch.as_tensor(sp, dtype=torch.float32) for sp in sustain_plans])
        for k, v in ws_extras.items():
            if v is not None:
                batch[k] = v if isinstance(v, Tensor) else torch.as_tensor(v)
        return cls.from_batch(batch, device)

    @classmethod
    def from_batch(cls, batch, device):
        core_keys = (
            "rhythm_plan",
            "tick_ms",
            "tick_valid",
            "plan_available",
            "target_tick_mask",
            "must_close_before_eos",
        )
        kwargs = {k: batch[k].to(device, non_blocking=True) for k in core_keys}
        opt_keys = (
            "sustain_plan",
            "left_offset_ticks",
            "bar_offset",
            "total_song_bars",
            "bar_macro_summary",
            "s1_sharp",
            "sp4_sharp",
            "ssm_3ch",
            "s_max_src",
        )
        for k in opt_keys:
            if k in batch and batch[k] is not None:
                kwargs[k] = batch[k].to(device, non_blocking=True)
        return cls(**kwargs)


@dataclass(frozen=True)
class EncoderContext:
    memory: Tensor
    enc_keep_mask: Tensor | None
    plan: PlanBatch
    next_onset_table: Tensor
    mem_cur_proj: Tensor
    melody_96: Tensor | None = None
    next_sustain_table: Tensor | None = None
    # Precomputed rhythm channels (avoids rebuilding full-song (B, T96, 4/8) on every decode step)
    hard_ch: Tensor | None = None
    soft_ch: Tensor | None = None
    # Shirabe-1 multi-scale memory & Audio-SSM context
    enc_1: Tensor | None = None
    enc_pad_bars: Tensor | None = None        # (B, B_bars) bool True where bar is padded
    num_enc_bars: int = 0
    s1_sharp: Tensor | None = None
    sp4_sharp: Tensor | None = None
    ssm_3ch: Tensor | None = None
    s_max_src: Tensor | None = None
    ablate_ssm: str = "none"
    disable_mirror_value: bool = False
    disable_local_echo: bool = False
    struct_bar_feats: Tensor | None = None


@dataclass(frozen=True)
class SustainHistoryState:
    """Exact causal per-color arc & per-lane hold history across chunks/KV-cache steps."""

    hold_active: Tensor      # (B, 4) bool
    hold_start: Tensor       # (B, 4) long
    arc_active: Tensor       # (B, 2) bool
    arc_start: Tensor        # (B, 2) long
    arc_last_tick: Tensor    # (B, 2) long
    arc_x: Tensor            # (B, 2) float32
    arc_y: Tensor            # (B, 2) float32
    arc_dx: Tensor           # (B, 2) float32
    arc_dy: Tensor           # (B, 2) float32
    arc_has_moved: Tensor    # (B, 2) bool
    prev_ids: Tensor         # (B, 3) long
    prev_segs: Tensor        # (B, 3) long


@dataclass(frozen=True)
class ScanState:
    bar: Tensor
    pos: Tensor
    committed: Tensor
    active: Tensor
    pending: Tensor
    sustain_hist: SustainHistoryState | None = None


@dataclass(frozen=True)
class Readout:
    bar_idx: Tensor
    pos: Tensor
    frame_idx: Tensor
    next_tick: Tensor
    next_exists: Tensor
    committed_new_onsets: Tensor
    active_sustain: Tensor
    valid: Tensor
    tick: Tensor


class DecoderLinear(nn.Linear):
    """Optional fixed GEMM shapes for FP32 cache parity checks.

    Different query lengths otherwise choose different reduction kernels. Never
    pad attention keys or advance the clock for the temporary projection rows.
    """
    reference_fp32 = False

    def forward(self, x):
        if not self.reference_fp32:
            return super().forward(x)
        if self.training or x.dtype != torch.float32 or torch.is_autocast_enabled(x.device.type):
            raise ValueError("Reference projections require FP32 eval mode")
        rows = x.flatten(0, -2)
        blocks = []
        for part in rows.split(128):
            padded = nn.functional.pad(part, (0, 0, 0, 128 - len(part)))
            blocks.append(super().forward(padded)[:len(part)])
        return torch.cat(blocks).view(*x.shape[:-1], self.out_features)


def _zero_linear(inputs, outputs, *, frozen=False):
    layer = DecoderLinear(inputs, outputs, bias=False)
    nn.init.zeros_(layer.weight)
    return layer.requires_grad_(not frozen)


def _gather(features, index):
    return features.gather(1, index[..., None].expand(-1, -1, features.size(-1)))


class RhythmConditioning(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        vocab = WindowVocab.for_model_config(cfg)
        if cfg.vocab_size != vocab.vocab_size or cfg.time_bars:
            raise ValueError("V3 requires WindowVocab and replaces the R4-A time module")
        self.left = cfg.ctx_left_bars * 96
        self.sustain_conditioned = bool(getattr(cfg, "sustain_conditioned", False))
        self.whole_song = bool(getattr(cfg, "whole_song", False))
        d = cfg.d_model
        self.hard_proj = _zero_linear(16, d)
        self.soft_proj = _zero_linear(32, d, frozen=not cfg.enable_soft_hints)
        self.mem_proj = nn.Linear(d, d)
        if self.whole_song:
            # Remove fixed 20-bar hard limit; use zero-init phrase bar (mod 16) + song progress
            self.bar_emb = None
            self.phrase_bar_emb = nn.Embedding(16, d)
            nn.init.zeros_(self.phrase_bar_emb.weight)
            self.song_progress_proj = _zero_linear(3, d)
        else:
            self.bar_emb = nn.Embedding(cfg.max_enc_len // 24, d)
            self.phrase_bar_emb = None
            self.song_progress_proj = None
        self.tick_emb = nn.Embedding(97, d)
        self.sub_tick = nn.Embedding(5, d)
        self.delta_emb = nn.Embedding(193, d)
        self.read_hard = DecoderLinear(12, d)
        self.read_soft_proj = _zero_linear(8, d, frozen=not cfg.enable_soft_hints)
        self.norm = nn.LayerNorm(d)
        self.out = _zero_linear(d, d)

        if self.sustain_conditioned:
            d_mel = int(getattr(cfg, "melody_96_dim", 128))
            # Zero-initialized encoder sustain residual (17 features * 4 ticks/frame = 68)
            self.sustain_enc_proj = _zero_linear(SUSTAIN_FEATURE_DIM * 4, d)
            # High-resolution 96 fpb melodic bypass (vocals+other chroma/centroid/dom_pitch + 1st diff = 56)
            self.melody_norm = nn.LayerNorm(MELODY_RAW_DIM * 2)
            self.melody_in = nn.Linear(MELODY_RAW_DIM * 2, d_mel)
            self.melody_conv = nn.Conv1d(d_mel, d_mel, kernel_size=5, padding=2)
            self.melody_out = _zero_linear(d_mel, d)
            # Decoder sustain readout: 17 plan + 4 lookahead + 24 causal history = 45
            self.sustain_read_proj = DecoderLinear(SUSTAIN_FEATURE_DIM + 4 + SUSTAIN_HIST_DIM, d)
            self.sustain_norm = nn.LayerNorm(d)
            self.sustain_out = _zero_linear(d, d)

        # Lookup columns: BAR, POS+1, immediate onset, active delta,
        # delayed head (1=ArcTap, 2=ArcStart), Y, carry count, padding/end.
        rules = []
        for name in vocab.id_to_token:
            rules.append([
                name == "BAR", int(name[4:]) + 1 if name.startswith("POS_") else 0,
                name.startswith(("TAP_", "HOLD_START_")),
                int(name.startswith("HOLD_START_")) - int(name.startswith(("HOLD_END_", "ARC_END_"))),
                2 if name.startswith("ARC_START_") else int(name == "ARCTAP"),
                name.startswith("Y_"), name.startswith(("CARRY_HOLD_", "CARRY_ARC_")),
                name in ("PAD", "EOS"),
            ])
        self.register_buffer("rules", torch.tensor(rules, dtype=torch.long), persistent=False)

        # Lookup buffers for V4 per-color arc & per-lane hold causal scan (non-persistent)
        tok = vocab.tokenizer
        x_val_lut = torch.zeros(vocab.vocab_size, dtype=torch.float32)
        y_val_lut = torch.zeros(vocab.vocab_size, dtype=torch.float32)
        is_x_lut = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        is_y_lut = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        is_ease_lut = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        for i in range(tok.cfg.num_x_bins):
            tid = vocab.token_to_id[f"X_{i}"]
            x_val_lut[tid] = float(tok.dequantize_x(i) - 0.5)
            is_x_lut[tid] = True
        for i in range(tok.cfg.num_y_bins):
            tid = vocab.token_to_id[f"Y_{i}"]
            y_val_lut[tid] = float(tok.dequantize_y(i))
            is_y_lut[tid] = True
        for tid in vocab.ease_ids:
            is_ease_lut[tid] = True
        self.register_buffer("x_val_lut", x_val_lut, persistent=False)
        self.register_buffer("y_val_lut", y_val_lut, persistent=False)
        self.register_buffer("is_x_lut", is_x_lut, persistent=False)
        self.register_buffer("is_y_lut", is_y_lut, persistent=False)
        self.register_buffer("is_ease_lut", is_ease_lut, persistent=False)
        hold_ids_list = [
            [vocab.carry_hold_ids[l], vocab.token_to_id[f"HOLD_START_{l}"], vocab.token_to_id[f"HOLD_END_{l}"]]
            for l in (1, 2, 3, 4)
        ]
        arc_ids_list = [
            [
                vocab.carry_arc_ids[c],
                vocab.token_to_id[f"ARC_START_{c}"],
                vocab.token_to_id[f"ARC_MOVE_{c}"],
                vocab.token_to_id[f"ARC_END_{c}"],
            ]
            for c in (0, 1)
        ]
        self._hold_token_ids_py: tuple[tuple[int, int, int], ...] = tuple(tuple(r) for r in hold_ids_list)
        self._arc_token_ids_py: tuple[tuple[int, int, int, int], ...] = tuple(tuple(r) for r in arc_ids_list)
        self.register_buffer("hold_token_ids", torch.tensor(hold_ids_list, dtype=torch.long), persistent=False)
        self.register_buffer("arc_token_ids", torch.tensor(arc_ids_list, dtype=torch.long), persistent=False)

    @staticmethod
    def channels(plan):
        hard = torch.stack((plan.rhythm_plan[..., 0], plan.tick_valid,
                            plan.plan_available, plan.target_tick_mask), -1)
        values = plan.rhythm_plan[..., 1:6]
        valid = plan.rhythm_plan[..., 6:9]
        # One validity flag per group. Stale scores in a disabled group must have no effect.
        mask = torch.cat((valid, valid[..., 1:]), -1)
        soft = torch.cat((values * mask, valid), -1)
        return hard, soft

    def encoder_input(self, plan):
        hard, soft = self.channels(plan)
        b, n, _ = hard.shape
        out = self.hard_proj(hard.reshape(b, n // 4, 16)) + self.soft_proj(soft.reshape(b, n // 4, 32))
        if self.sustain_conditioned:
            if plan.sustain_plan is None:
                raise ValueError("V4 sustain-conditioned model requires PlanBatch.sustain_plan")
            sp = plan.sustain_plan.to(dtype=out.dtype)
            out = out + self.sustain_enc_proj(sp.reshape(b, n // 4, SUSTAIN_FEATURE_DIM * 4))
        return out

    def encode_melody_96(self, acoustic: Tensor) -> Tensor:
        """High-resolution 96 fpb melodic contour bypass (vocals/other chroma, centroid, dom_pitch + diff)."""
        mel = acoustic[..., MELODY_ACOUSTIC_START:MELODY_ACOUSTIC_END]
        diff = F.pad(mel[:, 1:] - mel[:, :-1], (0, 0, 1, 0))
        x = torch.cat((mel, diff), dim=-1)
        x = self.melody_in(self.melody_norm(x)).transpose(1, 2)
        x = F.gelu(self.melody_conv(x)).transpose(1, 2)
        return self.melody_out(x)

    def context(self, memory, keep, plan, acoustic: Tensor | None = None):
        known = plan.tick_valid & plan.plan_available & (plan.rhythm_plan[..., 0] > 0)
        n = known.size(1)
        indices = torch.arange(n, device=memory.device)
        table = torch.where(known, indices, n).flip(1).cummin(1).values.flip(1)
        table = nn.functional.pad(table, (0, 1), value=n)
        melody_96 = None
        next_sustain = None
        if self.sustain_conditioned:
            if acoustic is None or plan.sustain_plan is None:
                raise ValueError("V4 sustain-conditioned context requires acoustic and plan.sustain_plan")
            melody_96 = self.encode_melody_96(acoustic)
            sp = plan.sustain_plan
            has_ev = (sp[..., 6] > 0.5) & ((sp[..., 0] + sp[..., 1] + sp[..., 3] + sp[..., 4]) > 0.5)
            ns = torch.where(has_ev, indices, n).flip(1).cummin(1).values.flip(1)
            next_sustain = nn.functional.pad(ns, (0, 1), value=n)
        hard_ch, soft_ch = self.channels(plan)
        return EncoderContext(
            memory, keep, plan, table, self.mem_proj(memory), melody_96, next_sustain,
            hard_ch=hard_ch, soft_ch=soft_ch,
        )

    def _resolve_left_ticks(self, plan: PlanBatch, batch_size: int, device: torch.device) -> Tensor:
        if plan.left_offset_ticks is not None:
            return plan.left_offset_ticks.to(device=device, dtype=torch.long).view(batch_size, 1)
        return torch.full((batch_size, 1), self.left, dtype=torch.long, device=device)

    def _scan_sustain_history(
        self,
        ids: Tensor,
        segments: Tensor,
        tick: Tensor,
        previous: SustainHistoryState | None,
        left_ticks: Tensor | None = None,
    ) -> tuple[Tensor, SustainHistoryState]:
        """Vectorized exact causal scan for per-color arc & per-lane hold history.

        Bit-exact between full teacher-forcing sequences and incremental KV-cache steps.
        """
        b, length = ids.shape
        device = ids.device
        target = segments == 1
        if left_ticks is None:
            left_col = torch.full((b, 1), self.left, dtype=torch.long, device=device)
        else:
            left_col = left_ticks.to(device=device, dtype=torch.long).view(b, 1)
        left_grid = left_col.expand(b, length)
        if previous is None:
            previous = SustainHistoryState(
                hold_active=torch.zeros((b, 4), dtype=torch.bool, device=device),
                hold_start=left_col.expand(b, 4).clone(),
                arc_active=torch.zeros((b, 2), dtype=torch.bool, device=device),
                arc_start=left_col.expand(b, 2).clone(),
                arc_last_tick=left_col.expand(b, 2).clone(),
                arc_x=torch.zeros((b, 2), dtype=torch.float32, device=device),
                arc_y=torch.zeros((b, 2), dtype=torch.float32, device=device),
                arc_dx=torch.zeros((b, 2), dtype=torch.float32, device=device),
                arc_dy=torch.zeros((b, 2), dtype=torch.float32, device=device),
                arc_has_moved=torch.zeros((b, 2), dtype=torch.bool, device=device),
                prev_ids=torch.zeros((b, 3), dtype=torch.long, device=device),
                prev_segs=torch.zeros((b, 3), dtype=torch.long, device=device),
            )

        # Vectorized zero-loop fast path for incremental KV-cache decoding (length == 1)
        if length == 1:
            id_0 = ids  # (B, 1)
            seg_0 = segments  # (B, 1)
            # 1. Per-lane Hold tracking (all 4 lanes vectorized in one pass)
            h_carry = id_0 == self.hold_token_ids[:, 0]  # (B, 4)
            h_start = target & (id_0 == self.hold_token_ids[:, 1])  # (B, 4)
            h_end = target & (id_0 == self.hold_token_ids[:, 2])  # (B, 4)
            h_set = h_carry | h_start
            h_ev = h_set | h_end
            h_act = torch.where(h_ev, h_set, previous.hold_active)  # (B, 4)
            h_st_val = torch.where(h_carry, left_col, tick)  # (B, 4)
            h_st = torch.where(h_ev, h_st_val, previous.hold_start)  # (B, 4)
            h_af = h_act.float()
            h_el = torch.log1p(((tick - h_st).clamp_min(0).float()) / 24.0) * h_af
            # Interleave [act_0, el_0, act_1, el_1, act_2, el_2, act_3, el_3] -> (B, 8)
            hold_feat_1 = torch.stack((h_af, h_el), dim=-1).reshape(b, 8)

            # 2. Per-color Arc tracking (both colors vectorized in one pass)
            id_m3 = previous.prev_ids[:, 0:1]
            id_m2 = previous.prev_ids[:, 1:2]
            id_m1 = previous.prev_ids[:, 2:3]
            is_x_m1 = self.is_x_lut[id_m1]
            is_y_0 = self.is_y_lut[id_0]
            is_ease_m2 = self.is_ease_lut[id_m2]
            xy_ok = is_x_m1 & is_y_0
            x_cur = self.x_val_lut[id_m1]  # (B, 1)
            y_cur = self.y_val_lut[id_0]   # (B, 1)

            a_carry = (seg_0 == 0) & (id_m2 == self.arc_token_ids[:, 0]) & xy_ok  # (B, 2)
            a_start = target & (id_m2 == self.arc_token_ids[:, 1]) & xy_ok
            a_move = target & (id_m3 == self.arc_token_ids[:, 2]) & is_ease_m2 & xy_ok
            a_end = target & (id_0 == self.arc_token_ids[:, 3])

            a_pos_commit = a_carry | a_start | a_move
            a_any = a_pos_commit | a_end
            a_act = torch.where(a_any, a_pos_commit, previous.arc_active)
            a_st_any = a_carry | a_start
            a_tk_val = torch.where(a_carry, left_col, tick)
            a_st = torch.where(a_st_any, a_tk_val, previous.arc_start)

            a_x = torch.where(a_pos_commit, x_cur, previous.arc_x)
            a_y = torch.where(a_pos_commit, y_cur, previous.arc_y)
            a_last_tk = torch.where(a_pos_commit, a_tk_val, previous.arc_last_tick)
            dx_ev = torch.where(a_move, x_cur - previous.arc_x, torch.zeros_like(previous.arc_x))
            dy_ev = torch.where(a_move, y_cur - previous.arc_y, torch.zeros_like(previous.arc_y))
            a_dx = torch.where(a_pos_commit, dx_ev, previous.arc_dx)
            a_dy = torch.where(a_pos_commit, dy_ev, previous.arc_dy)
            a_has_mv = torch.where(a_pos_commit, a_move, previous.arc_has_moved)

            a_af = a_act.float()
            a_el = torch.log1p(((tick - a_st).clamp_min(0).float()) / 24.0) * a_af
            a_mv_dt = torch.log1p(((tick - a_last_tk).clamp_min(0).float()) / 24.0) * a_af
            arc_feat_1 = torch.stack(
                (a_af, a_el, a_x * a_af, a_y * a_af, a_dx * a_af, a_dy * a_af, a_mv_dt, a_has_mv.float() * a_af),
                dim=-1,
            ).reshape(b, 16)

            hist_feat = torch.cat((arc_feat_1, hold_feat_1), dim=-1).unsqueeze(1)  # (B, 1, 24)
            new_hist = SustainHistoryState(
                hold_active=h_act,
                hold_start=h_st,
                arc_active=a_act,
                arc_start=a_st,
                arc_last_tick=a_last_tk,
                arc_x=a_x,
                arc_y=a_y,
                arc_dx=a_dx,
                arc_dy=a_dy,
                arc_has_moved=a_has_mv,
                prev_ids=torch.cat((previous.prev_ids[:, 1:], id_0), dim=1),
                prev_segs=torch.cat((previous.prev_segs[:, 1:], seg_0), dim=1),
            )
            return hist_feat, new_hist

        idx_1_to_l = torch.arange(1, length + 1, device=device).unsqueeze(0).expand(b, -1)
        zero_col = torch.zeros((b, 1), dtype=torch.long, device=device)

        # 1. Per-lane Hold tracking (lanes 1..4)
        hold_feats = []
        next_hold_active = []
        next_hold_start = []
        for l_idx in range(4):
            carry_tid, start_tid, end_tid = self._hold_token_ids_py[l_idx]
            is_carry = ids == carry_tid
            is_start = target & (ids == start_tid)
            is_end = target & (ids == end_tid)
            ev = is_carry | is_start | is_end
            last_h = torch.where(ev, idx_1_to_l, 0).cummax(dim=1).values
            act_seq = torch.cat((previous.hold_active[:, l_idx : l_idx + 1], is_carry | is_start), dim=1).gather(
                1, last_h
            )
            st_val = torch.where(is_carry, left_grid, tick)
            st_seq = torch.cat((previous.hold_start[:, l_idx : l_idx + 1], st_val), dim=1).gather(1, last_h)
            elapsed = torch.log1p(((tick - st_seq).clamp_min(0).float()) / 24.0) * act_seq.float()
            hold_feats.append(act_seq.float())
            hold_feats.append(elapsed)
            next_hold_active.append(act_seq[:, -1])
            next_hold_start.append(st_seq[:, -1])

        # 2. Per-color Arc tracking (colors 0, 1) with 3-token lookback across chunks
        ext_ids = torch.cat((previous.prev_ids, ids), dim=1)    # (B, 3 + L)
        ext_segs = torch.cat((previous.prev_segs, segments), dim=1)
        id_m3 = ext_ids[:, 0:length]
        id_m2 = ext_ids[:, 1 : length + 1]
        id_m1 = ext_ids[:, 2 : length + 2]
        id_0 = ids
        seg_0 = segments
        is_x_m1 = self.is_x_lut[id_m1]
        is_y_0 = self.is_y_lut[id_0]
        is_ease_m2 = self.is_ease_lut[id_m2]
        x_cur = self.x_val_lut[id_m1]
        y_cur = self.y_val_lut[id_0]

        arc_feats = []
        next_arc_active = []
        next_arc_start = []
        next_arc_last_tick = []
        next_arc_x = []
        next_arc_y = []
        next_arc_dx = []
        next_arc_dy = []
        next_arc_has_moved = []
        for c_idx in range(2):
            carry_tid, start_tid, move_tid, end_tid = self._arc_token_ids_py[c_idx]
            is_carry = (seg_0 == 0) & (id_m2 == carry_tid) & is_x_m1 & is_y_0
            is_start = target & (id_m2 == start_tid) & is_x_m1 & is_y_0
            is_move = target & (id_m3 == move_tid) & is_ease_m2 & is_x_m1 & is_y_0
            is_end = target & (id_0 == end_tid)

            is_pos_commit = is_carry | is_start | is_move
            is_any = is_pos_commit | is_end
            last_any = torch.where(is_any, idx_1_to_l, 0).cummax(dim=1).values
            act_seq = torch.cat((previous.arc_active[:, c_idx : c_idx + 1], is_pos_commit), dim=1).gather(
                1, last_any
            )

            is_st_any = is_carry | is_start
            last_st = torch.where(is_st_any, idx_1_to_l, 0).cummax(dim=1).values
            st_val = torch.where(is_carry, left_grid, tick)
            st_seq = torch.cat((previous.arc_start[:, c_idx : c_idx + 1], st_val), dim=1).gather(1, last_st)

            last_p = torch.where(is_pos_commit, idx_1_to_l, 0).cummax(dim=1).values
            prev_p = torch.cat((zero_col, last_p[:, :-1]), dim=1)

            x_table = torch.cat((previous.arc_x[:, c_idx : c_idx + 1], x_cur), dim=1)
            y_table = torch.cat((previous.arc_y[:, c_idx : c_idx + 1], y_cur), dim=1)
            tk_val = torch.where(is_carry, left_grid, tick)
            tk_table = torch.cat((previous.arc_last_tick[:, c_idx : c_idx + 1], tk_val), dim=1)

            cur_x = x_table.gather(1, last_p)
            cur_y = y_table.gather(1, last_p)
            cur_last_tk = tk_table.gather(1, last_p)

            prev_x = x_table.gather(1, prev_p)
            prev_y = y_table.gather(1, prev_p)
            dx_ev = torch.where(is_move, x_cur - prev_x, torch.zeros_like(x_cur))
            dy_ev = torch.where(is_move, y_cur - prev_y, torch.zeros_like(y_cur))
            cur_dx = torch.cat((previous.arc_dx[:, c_idx : c_idx + 1], dx_ev), dim=1).gather(1, last_p)
            cur_dy = torch.cat((previous.arc_dy[:, c_idx : c_idx + 1], dy_ev), dim=1).gather(1, last_p)
            has_moved_seq = torch.cat(
                (previous.arc_has_moved[:, c_idx : c_idx + 1], is_move), dim=1
            ).gather(1, last_p)

            af = act_seq.float()
            elapsed = torch.log1p(((tick - st_seq).clamp_min(0).float()) / 24.0) * af
            move_dt = torch.log1p(((tick - cur_last_tk).clamp_min(0).float()) / 24.0) * af
            arc_feats.extend([
                af,
                elapsed,
                cur_x * af,
                cur_y * af,
                cur_dx * af,
                cur_dy * af,
                move_dt,
                has_moved_seq.float() * af,
            ])

            next_arc_active.append(act_seq[:, -1])
            next_arc_start.append(st_seq[:, -1])
            next_arc_last_tick.append(cur_last_tk[:, -1])
            next_arc_x.append(cur_x[:, -1])
            next_arc_y.append(cur_y[:, -1])
            next_arc_dx.append(cur_dx[:, -1])
            next_arc_dy.append(cur_dy[:, -1])
            next_arc_has_moved.append(has_moved_seq[:, -1])

        hist_feat = torch.stack(arc_feats + hold_feats, dim=-1)  # (B, L, 24)
        new_hist = SustainHistoryState(
            hold_active=torch.stack(next_hold_active, dim=1),
            hold_start=torch.stack(next_hold_start, dim=1),
            arc_active=torch.stack(next_arc_active, dim=1),
            arc_start=torch.stack(next_arc_start, dim=1),
            arc_last_tick=torch.stack(next_arc_last_tick, dim=1),
            arc_x=torch.stack(next_arc_x, dim=1),
            arc_y=torch.stack(next_arc_y, dim=1),
            arc_dx=torch.stack(next_arc_dx, dim=1),
            arc_dy=torch.stack(next_arc_dy, dim=1),
            arc_has_moved=torch.stack(next_arc_has_moved, dim=1),
            prev_ids=ext_ids[:, -3:],
            prev_segs=ext_segs[:, -3:],
        )
        return hist_feat, new_hist

    def _scan_full(self, ids, segments, ctx, previous=None):
        bar, pos, instant, delta, head, y, carry, stop = self.rules[ids].unbind(-1)
        target = segments == 1
        bar = bar * target
        pos = pos * target
        b, length = ids.shape
        zero = ids.new_zeros((b, 1))
        prev_hist = previous.sustain_hist if previous is not None else None
        if previous is None:
            previous = ScanState(zero - 1, zero - 1, zero, zero, zero.expand(-1, 2))
        if length == 1:
            bars = previous.bar + bar
            commit = previous.pending[:, 0:1] * y * target
            pending = torch.cat((previous.pending[:, 1:2], head * target), 1)
            active = previous.active + carry + delta * target + (commit == 2)
            reset = (bar + pos) > 0
            positions = torch.where(reset, pos - 1, previous.pos)
            inc = instant * target + (commit > 0)
            counts = torch.where(reset, inc, previous.committed + inc)
            next_pending = pending
        else:
            bars = previous.bar + bar.cumsum(1)
            # A compound event commits two tokens after its head, including across chunks.
            pending = torch.cat((previous.pending, head * target), 1)
            commit = pending[:, :-2] * y * target
            active = previous.active + (carry + delta * target + (commit == 2)).cumsum(1)
            reset = (bar + pos) > 0
            indices = torch.arange(1, length + 1, device=ids.device)
            last = torch.where(reset, indices, 0).cummax(1).values
            positions = torch.cat((previous.pos, pos - 1), 1).gather(1, last)
            total = previous.committed + (instant * target + (commit > 0)).cumsum(1)
            counts = total - torch.cat((zero, total), 1).gather(1, last)
            next_pending = pending[:, -2:]

        plan = ctx.plan
        n = plan.tick_valid.size(1)
        left_ticks = self._resolve_left_ticks(plan, b, ids.device)
        raw_tick = left_ticks + bars * 96 + positions.clamp_min(0)
        tick = raw_tick.clamp(0, n - 1)
        # BAR is valid even when the first playable audio sample falls later in the bar.
        if self.whole_song:
            valid = target & (bars >= 0) & (stop == 0)
        else:
            assert self.bar_emb is not None
            valid = target & (bars >= 0) & (bars < self.bar_emb.num_embeddings) & (stop == 0)
        valid = valid & (raw_tick < n) & plan.target_tick_mask.gather(1, tick)
        valid = valid & ((positions < 0) | plan.tick_valid.gather(1, tick))
        query = tick + (positions >= 0)
        nxt = ctx.next_onset_table.gather(1, query)
        exists = valid & (nxt < n)

        hist_feat = None
        new_hist = None
        if self.sustain_conditioned:
            hist_feat, new_hist = self._scan_sustain_history(ids, segments, tick, prev_hist, left_ticks=left_ticks)

        state = ScanState(bars[:, -1:], positions[:, -1:], counts[:, -1:], active[:, -1:], next_pending, new_hist)
        return Readout(bars, positions, tick // 4, nxt, exists, counts, active, valid, tick), state, hist_feat

    def scan(self, ids, segments, ctx, previous=None):
        readout, state, _ = self._scan_full(ids, segments, ctx, previous)
        return readout, state

    def forward_with_readout(self, ids, segments, ctx, previous):
        r, state, hist_feat = self._scan_full(ids, segments, ctx, previous)
        plan = ctx.plan
        has_pos = r.pos >= 0
        nxt = r.next_tick.clamp_max(plan.tick_ms.size(1) - 1)
        gap = torch.where(r.next_exists, nxt - r.tick, 0)
        ms = plan.tick_ms.gather(1, nxt) - plan.tick_ms.gather(1, r.tick)
        if ctx.hard_ch is not None and ctx.soft_ch is not None:
            hard, soft = ctx.hard_ch, ctx.soft_ch
        else:
            hard, soft = self.channels(plan)
        cur = _gather(hard, r.tick)
        features = torch.stack((
            has_pos, r.next_exists, r.next_exists & plan.target_tick_mask.gather(1, nxt),
            gap > 192, torch.log1p(ms.clamp_min(0)) * r.next_exists,
            r.committed_new_onsets, r.active_sustain,
            plan.must_close_before_eos[:, None].expand_as(r.pos),
        ), -1)
        if self.whole_song:
            assert self.phrase_bar_emb is not None and self.song_progress_proj is not None
            b_sz = ids.size(0)
            bar_off = (
                plan.bar_offset.to(device=ids.device, dtype=torch.long).view(b_sz, 1)
                if plan.bar_offset is not None
                else ids.new_zeros((b_sz, 1))
            )
            abs_bar = (bar_off + r.bar_idx.clamp_min(0)).clamp_min(0)
            if plan.total_song_bars is not None:
                tot_bars = plan.total_song_bars.to(device=ids.device, dtype=torch.float32).view(b_sz, 1)
            else:
                # Fallback to target tick span when total_song_bars is omitted (e.g., 16-bar window)
                tot_bars = (plan.target_tick_mask.sum(dim=1, keepdim=True).float() / 96.0).clamp_min(1.0)
            p_prog = (abs_bar.float() / (tot_bars - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
            prog_feat = torch.stack(
                (p_prog, torch.sin(math.pi * p_prog), torch.cos(math.pi * p_prog)),
                dim=-1,
            ).to(dtype=ctx.mem_cur_proj.dtype)
            bar_term = self.phrase_bar_emb(abs_bar % 16) + self.song_progress_proj(prog_feat)
        else:
            assert self.bar_emb is not None
            bar_term = self.bar_emb(r.bar_idx.clamp(0, self.bar_emb.num_embeddings - 1))

        x = (_gather(ctx.mem_cur_proj, r.frame_idx)
             + bar_term
             + self.tick_emb(r.pos + 1) + self.sub_tick((r.pos % 4 + 1) * has_pos)
             + self.delta_emb(gap.clamp_max(192))
             + self.read_hard(torch.cat((cur, features), -1))
             + self.read_soft_proj(_gather(soft, r.tick)))
        out = self.out(self.norm(x))

        if self.sustain_conditioned:
            assert plan.sustain_plan is not None and ctx.melody_96 is not None and ctx.next_sustain_table is not None
            assert hist_feat is not None
            sp = plan.sustain_plan
            n = sp.size(1)
            cur_sp = _gather(sp, r.tick).to(dtype=out.dtype)
            query = r.tick + has_pos.long()
            ns_tick = ctx.next_sustain_table.gather(1, query)
            ns_exists = r.valid & (ns_tick < n)
            ns_clamped = ns_tick.clamp_max(n - 1)
            ns_gap = torch.where(ns_exists, ns_clamped - r.tick, 0)
            ns_sp = _gather(sp, ns_clamped).to(dtype=out.dtype)
            ns_is_head = ((ns_sp[..., 0] + ns_sp[..., 3]) > 0.5).to(dtype=out.dtype) * ns_exists.to(dtype=out.dtype)
            ns_is_tail = ((ns_sp[..., 1] + ns_sp[..., 4]) > 0.5).to(dtype=out.dtype) * ns_exists.to(dtype=out.dtype)
            lookahead = torch.stack(
                (
                    ns_exists.to(dtype=out.dtype),
                    torch.log1p(ns_gap.to(dtype=out.dtype) / 24.0) * ns_exists.to(dtype=out.dtype),
                    ns_is_head,
                    ns_is_tail,
                ),
                dim=-1,
            )
            s_in = torch.cat((cur_sp, lookahead, hist_feat.to(dtype=out.dtype)), dim=-1)
            mel_96 = _gather(ctx.melody_96, r.tick).to(dtype=out.dtype)
            out = out + self.sustain_out(self.sustain_norm(self.sustain_read_proj(s_in) + mel_96))

        return out.masked_fill(~r.valid[..., None], 0), state, r

    def forward(self, ids, segments, ctx, previous):
        out, state, _ = self.forward_with_readout(ids, segments, ctx, previous)
        return out, state
