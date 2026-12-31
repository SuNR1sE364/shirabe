"""Stage 3 window vocabulary, carry-state tracking, and sliding-window dataset."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from safetensors import safe_open
import torch
from torch.utils.data import Dataset

from .audio_features import ACOUSTIC_DIM, MERT_DIM, META_DIM
from .audio_ssm import AudioSSMResult, audio_valid_from_meta, compute_audio_ssm
from .rhythm_plan import SongRhythmPlan
from .sustain_plan import SUSTAIN_FEATURE_DIM, SongSustainPlan
from .tokenizer import ArcaeaTokenizer

IGNORE_INDEX = -100

# BPM bucket upper edges (10 buckets total: BPM_0 .. BPM_9)
BPM_BUCKET_EDGES: tuple[float, ...] = (90.0, 110.0, 130.0, 150.0, 170.0, 190.0, 210.0, 240.0, 280.0)

# Audio encoder window region IDs
REGION_LEFT_CTX = 0
REGION_TARGET = 1
REGION_RIGHT_CTX = 2
REGION_PAD = 3


@dataclass(frozen=True)
class WindowConfig:
    window_bars: int = 8
    history_bars: int = 2
    ctx_left_bars: int = 1
    ctx_right_bars: int = 1
    max_dec_len: int = 1024
    acoustic_frames_per_bar: int = 96
    mert_frames_per_bar: int = 48
    rhythm_conditioned: bool = False
    encoder_stride: int = 4  # 96 / 4 = 24 encoder frames per bar
    enable_soft_hints: bool = False
    sustain_conditioned: bool = False
    sustain_arc_only: bool = False
    arc_chain_alpha: float = 0.0

    @property
    def total_audio_bars(self) -> int:
        return self.ctx_left_bars + self.window_bars + self.ctx_right_bars

    @property
    def total_acoustic_frames(self) -> int:
        return self.total_audio_bars * self.acoustic_frames_per_bar

    @property
    def total_mert_frames(self) -> int:
        return self.total_audio_bars * self.mert_frames_per_bar

    @property
    def enc_frames_per_bar(self) -> int:
        if self.acoustic_frames_per_bar % self.encoder_stride != 0:
            raise ValueError(
                f"acoustic_frames_per_bar ({self.acoustic_frames_per_bar}) "
                f"must be divisible by encoder_stride ({self.encoder_stride})"
            )
        return self.acoustic_frames_per_bar // self.encoder_stride

    @property
    def total_enc_frames(self) -> int:
        return self.total_audio_bars * self.enc_frames_per_bar


STRUCT_LOCAL_LAGS: tuple[int, ...] = (1, 2, 4, 8)
STRUCT_TOKENS: tuple[str, ...] = (
    "STRUCT_NEW", "STRUCT_LOC_1", "STRUCT_LOC_2", "STRUCT_LOC_4", "STRUCT_LOC_8",
    "STRUCT_ECHO_FAR", "STRUCT_ECHO_VAR",
)


class WindowVocab:
    """Extends the 331-token ArcaeaTokenizer vocabulary with window prefix control tokens.

    Invariant: IDs [0, base_vocab_size) are 1:1 identical to ArcaeaTokenizer / vocab.json.
    """

    def __init__(self, tokenizer: ArcaeaTokenizer | None = None, *, include_struct_tokens: bool = False):
        self.tokenizer = tokenizer or ArcaeaTokenizer()
        self.base_vocab_size = self.tokenizer.vocab_size
        self.id_to_token: list[str] = list(self.tokenizer.id_to_token)
        self.token_to_id: dict[str, int] = dict(self.tokenizer.token_to_id)

        extra_tokens: list[str] = [f"BPM_{i}" for i in range(len(BPM_BUCKET_EDGES) + 1)]
        extra_tokens.extend(
            [
                "HIST_START",
                "CARRY_START",
                "CARRY_HOLD_1",
                "CARRY_HOLD_2",
                "CARRY_HOLD_3",
                "CARRY_HOLD_4",
                "CARRY_ARC_0",
                "CARRY_ARC_1",
                "GEN_START",
            ]
        )
        if include_struct_tokens:
            if len(self.id_to_token) + len(extra_tokens) != 350:
                raise ValueError("STRUCT requires the 350-token vocabulary")
            extra_tokens.extend(STRUCT_TOKENS)
        self._include_struct_tokens = include_struct_tokens
        for tok in extra_tokens:
            if tok in self.token_to_id:
                raise ValueError(f"Duplicate extended token: {tok!r}")
            self.token_to_id[tok] = len(self.id_to_token)
            self.id_to_token.append(tok)

        # Fast-access special IDs
        self.pad_id = self.token_to_id["PAD"]
        self.bos_id = self.token_to_id["BOS"]
        self.eos_id = self.token_to_id["EOS"]
        self.bar_id = self.token_to_id["BAR"]
        self.const_unk_id = self.token_to_id["CONST_UNK"]
        self.hist_start_id = self.token_to_id["HIST_START"]
        self.carry_start_id = self.token_to_id["CARRY_START"]
        self.gen_start_id = self.token_to_id["GEN_START"]
        self.carry_hold_ids = {lane: self.token_to_id[f"CARRY_HOLD_{lane}"] for lane in (1, 2, 3, 4)}
        self.carry_arc_ids = {color: self.token_to_id[f"CARRY_ARC_{color}"] for color in (0, 1)}

        # Base token lookup sets for fast state tracking & metric breakdown
        self.pos_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith("POS_")
        )
        self.const_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith("CONST_")
        )
        self.coord_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith(("X_", "Y_", "EASE_"))
        )
        self.note_event_ids: frozenset[int] = frozenset(
            tid
            for tok, tid in self.token_to_id.items()
            if tok.startswith(("TAP_", "HOLD_", "ARC_", "ARCTAP"))
        )
        self.hold_start_map: dict[int, int] = {
            self.token_to_id[f"HOLD_START_{lane}"]: lane for lane in (1, 2, 3, 4)
        }
        self.hold_end_map: dict[int, int] = {
            self.token_to_id[f"HOLD_END_{lane}"]: lane for lane in (1, 2, 3, 4)
        }
        self.arc_start_map: dict[int, int] = {
            self.token_to_id[f"ARC_START_{c}"]: c for c in (0, 1)
        }
        self.arc_move_map: dict[int, int] = {
            self.token_to_id[f"ARC_MOVE_{c}"]: c for c in (0, 1)
        }
        self.arc_end_map: dict[int, int] = {
            self.token_to_id[f"ARC_END_{c}"]: c for c in (0, 1)
        }
        self.x_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith("X_")
        )
        self.y_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith("Y_")
        )
        self.ease_ids: frozenset[int] = frozenset(
            tid for tok, tid in self.token_to_id.items() if tok.startswith("EASE_")
        )

        # Tokens allowed to be generated inside a target window
        self.target_allowed_mask: np.ndarray = np.zeros(self.vocab_size, dtype=bool)
        self.target_allowed_mask[self.eos_id] = True
        self.target_allowed_mask[self.bar_id] = True
        for tid in self.pos_ids | self.note_event_ids | self.coord_ids | self.struct_ids:
            self.target_allowed_mask[tid] = True

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def include_struct_tokens(self) -> bool:
        return self._include_struct_tokens

    has_struct_tokens = include_struct_tokens

    @property
    def struct_index_to_id(self) -> tuple[int, ...]:
        return tuple(self.token_to_id[t] for t in STRUCT_TOKENS) if self.has_struct_tokens else ()

    @property
    def struct_ids(self) -> frozenset[int]:
        return frozenset(self.struct_index_to_id)

    @property
    def struct_id_to_index(self) -> dict[int, int]:
        return {tid: i for i, tid in enumerate(self.struct_index_to_id)}

    @property
    def struct_loc_ids(self) -> dict[int, int]:
        return dict(zip(STRUCT_LOCAL_LAGS, self.struct_index_to_id[1:5]))

    @property
    def struct_new_id(self) -> int | None:
        return self.token_to_id.get("STRUCT_NEW")

    @property
    def struct_echo_far_id(self) -> int | None:
        return self.token_to_id.get("STRUCT_ECHO_FAR")

    @property
    def struct_echo_var_id(self) -> int | None:
        return self.token_to_id.get("STRUCT_ECHO_VAR")

    @classmethod
    def for_model_config(cls, cfg, tokenizer=None):
        vocab = cls(tokenizer, include_struct_tokens=cfg.enable_struct_tokens)
        if vocab.vocab_size != cfg.vocab_size:
            raise ValueError(f"Vocabulary size mismatch: {vocab.vocab_size} != {cfg.vocab_size}")
        return vocab

    @classmethod
    def from_vocab_tokens(cls, vocab_tokens, tokenizer=None):
        tokens = list(vocab_tokens)
        vocab = cls(tokenizer, include_struct_tokens=len(tokens) == 357)
        if vocab.id_to_token != tokens:
            raise ValueError("WindowVocab token mismatch")
        return vocab

    def decoder_time_config(self, window_bars: int) -> dict[str, int]:
        """Persist the actual vocabulary mapping with R4-A checkpoints."""
        first = self.token_to_id["POS_0"]
        if [self.token_to_id[f"POS_{i}"] for i in range(96)] != list(range(first, first + 96)):
            raise ValueError("R4-A requires contiguous POS_0..POS_95 IDs")
        return dict(time_bars=window_bars, time_bar_id=self.bar_id, time_pos_start=first)

    def bpm_to_token_id(self, bpm: float) -> int:
        bucket = 0
        for edge in BPM_BUCKET_EDGES:
            if bpm >= edge:
                bucket += 1
            else:
                break
        return self.token_to_id[f"BPM_{bucket}"]

    def constant_to_token_id(self, chart_constant: float | None) -> int:
        return self.token_to_id[self.tokenizer.constant_token(chart_constant)]

    def validate_against_vocab_json(self, vocab_json_path: Path) -> None:
        disk_vocab: dict[str, int] = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        if len(disk_vocab) != self.base_vocab_size:
            raise ValueError(
                f"Base vocab size mismatch: tokenizer={self.base_vocab_size}, disk={len(disk_vocab)}"
            )
        for tok, tid in disk_vocab.items():
            if self.token_to_id.get(tok) != tid:
                raise ValueError(
                    f"Vocab token mismatch for {tok!r}: tokenizer={self.token_to_id.get(tok)}, disk={tid}"
                )


@dataclass(frozen=True)
class CarryState:
    """Exact active hold/arc state entering a window boundary."""

    active_holds: tuple[int, ...] = ()  # sorted lanes in {1, 2, 3, 4}
    active_arcs: tuple[tuple[int, int, int], ...] = ()  # sorted (color, x_tok_id, y_tok_id)

    def to_token_ids(self, vocab: WindowVocab) -> list[int]:
        out: list[int] = [vocab.carry_start_id]
        for lane in self.active_holds:
            out.append(vocab.carry_hold_ids[lane])
        for color, x_tid, y_tid in self.active_arcs:
            out.extend([vocab.carry_arc_ids[color], x_tid, y_tid])
        return out


def advance_carry_state(
    state: CarryState,
    token_ids: Sequence[int],
    vocab: WindowVocab,
) -> CarryState:
    """Advance active hold/arc state through a sequence of chart tokens."""
    holds = set(state.active_holds)
    arcs: dict[int, tuple[int, int]] = {c: (x, y) for c, x, y in state.active_arcs}

    i = 0
    n = len(token_ids)
    while i < n:
        tid = int(token_ids[i])
        i += 1
        if tid in vocab.hold_start_map:
            holds.add(vocab.hold_start_map[tid])
        elif tid in vocab.hold_end_map:
            holds.discard(vocab.hold_end_map[tid])
        elif tid in vocab.arc_start_map:
            c = vocab.arc_start_map[tid]
            if i + 1 < n and int(token_ids[i]) in vocab.x_ids and int(token_ids[i + 1]) in vocab.y_ids:
                arcs[c] = (int(token_ids[i]), int(token_ids[i + 1]))
                i += 2
        elif tid in vocab.arc_move_map:
            c = vocab.arc_move_map[tid]
            if (
                i + 2 < n
                and int(token_ids[i]) in vocab.ease_ids
                and int(token_ids[i + 1]) in vocab.x_ids
                and int(token_ids[i + 2]) in vocab.y_ids
            ):
                arcs[c] = (int(token_ids[i + 1]), int(token_ids[i + 2]))
                i += 3
        elif tid in vocab.arc_end_map:
            arcs.pop(vocab.arc_end_map[tid], None)

    return CarryState(
        active_holds=tuple(sorted(holds)),
        active_arcs=tuple((c, arcs[c][0], arcs[c][1]) for c in sorted(arcs.keys())),
    )


def split_tokens_by_bars(
    token_ids: np.ndarray,
    vocab: WindowVocab,
) -> tuple[int, list[np.ndarray], list[CarryState]]:
    """Split a full chart token sequence into per-bar slices and carry-in states.

    Returns:
        const_token_id: CONST_* token ID from chart header.
        bar_slices: list of 1D int32 arrays, each starting with BAR and containing that bar's tokens.
        carry_before_bar: list of CarryState entering each bar (length == len(bar_slices)).
    """
    toks = np.asarray(token_ids, dtype=np.int32)
    if toks.ndim != 1 or len(toks) < 3:
        raise ValueError(f"Malformed token sequence of shape {toks.shape}")
    if int(toks[0]) != vocab.bos_id:
        raise ValueError(f"Expected BOS ({vocab.bos_id}) at index 0, got {int(toks[0])}")
    const_tid = int(toks[1])
    if const_tid not in vocab.const_ids:
        raise ValueError(f"Expected CONST_* at index 1, got {vocab.id_to_token[const_tid]!r}")
    if int(toks[-1]) != vocab.eos_id:
        raise ValueError(f"Expected EOS ({vocab.eos_id}) at last index, got {int(toks[-1])}")

    bar_positions = np.flatnonzero(toks == vocab.bar_id)
    if len(bar_positions) == 0:
        raise ValueError("Token sequence contains zero BAR tokens")

    end_limit = len(toks) - 1  # exclude trailing EOS
    bar_slices: list[np.ndarray] = []
    carry_before_bar: list[CarryState] = []
    cur_state = CarryState()

    for idx, start_pos in enumerate(bar_positions):
        end_pos = int(bar_positions[idx + 1]) if idx + 1 < len(bar_positions) else end_limit
        seg = toks[int(start_pos) : end_pos]
        carry_before_bar.append(cur_state)
        bar_slices.append(seg)
        cur_state = advance_carry_state(cur_state, seg, vocab)

    return const_tid, bar_slices, carry_before_bar


def estimate_window_bpm(meta_window: np.ndarray, region_bars: np.ndarray, wcfg: WindowConfig, fallback_bpm: float) -> float:
    """Estimate representative BPM for the target bars from meta[:, 0] = log(bpm / 150)."""
    fpb = wcfg.acoustic_frames_per_bar
    target_bar_indices = np.flatnonzero(region_bars == REGION_TARGET)
    if len(target_bar_indices) == 0:
        return float(fallback_bpm)
    chunks = [meta_window[b * fpb : (b + 1) * fpb, 0] for b in target_bar_indices]
    log_vals = np.concatenate(chunks, axis=0)
    if len(log_vals) == 0 or not np.isfinite(log_vals).all():
        return float(fallback_bpm)
    med_log = float(np.median(log_vals))
    return float(150.0 * math.exp(med_log))


def build_prefix_tokens(
    vocab: WindowVocab,
    const_tid: int,
    bpm: float,
    hist_tokens: Sequence[int],
    carry_state: CarryState,
) -> list[int]:
    """Construct the decoder prefix ending with GEN_START."""
    prefix: list[int] = [
        vocab.bos_id,
        const_tid,
        vocab.bpm_to_token_id(bpm),
        vocab.hist_start_id,
    ]
    prefix.extend(int(t) for t in hist_tokens)
    prefix.extend(carry_state.to_token_ids(vocab))
    prefix.append(vocab.gen_start_id)
    return prefix


def compact_stationary_arc_tokens(token_ids: Sequence[int], vocab: WindowVocab) -> list[int]:
    """Remove redundant intermediate zero-displacement ARC_MOVE segments in a token sequence.

    When an active arc stays at identical (X_b, Y_b) across consecutive ARC_MOVE tokens without
    any intervening movement or ARC_END, intermediate stationary ARC_MOVE quadruplets are removed
    so the final stationary segment spans the full hold duration in one clean move. Empty POS
    markers left behind by removal are pruned cleanly.
    """
    n = len(token_ids)
    active_pos: dict[int, tuple[int, int]] = {}  # color -> (x_tid, y_tid)
    prev_stat_move_span: dict[int, tuple[int, int]] = {}  # color -> (start_idx, end_idx_excl)
    drop_indices: set[int] = set()
    ease_s_tid = vocab.token_to_id["EASE_s"]
    replace_ease: dict[int, int] = {}

    i = 0
    while i < n:
        tid = int(token_ids[i])
        if tid in vocab.arc_start_map and i + 2 < n:
            c = vocab.arc_start_map[tid]
            active_pos[c] = (int(token_ids[i + 1]), int(token_ids[i + 2]))
            prev_stat_move_span.pop(c, None)
            i += 3
            continue
        if tid in vocab.arc_move_map and i + 3 < n:
            c = vocab.arc_move_map[tid]
            nx, ny = int(token_ids[i + 2]), int(token_ids[i + 3])
            cur_xy = active_pos.get(c)
            if cur_xy is not None and (nx, ny) == cur_xy:
                if c in prev_stat_move_span:
                    s_old, e_old = prev_stat_move_span[c]
                    for k in range(s_old, e_old):
                        drop_indices.add(k)
                    replace_ease[i + 1] = ease_s_tid
                prev_stat_move_span[c] = (i, i + 4)
            else:
                prev_stat_move_span.pop(c, None)
                active_pos[c] = (nx, ny)
            i += 4
            continue
        if tid in vocab.arc_end_map:
            c = vocab.arc_end_map[tid]
            active_pos.pop(c, None)
            prev_stat_move_span.pop(c, None)
            i += 1
            continue
        if tid == vocab.token_to_id["ARCTAP"] and i + 2 < n:
            i += 3
            continue
        i += 1

    if not drop_indices:
        return [int(t) for t in token_ids]

    filtered: list[int] = []
    for idx, t in enumerate(token_ids):
        if idx in drop_indices:
            continue
        filtered.append(replace_ease.get(idx, int(t)))

    cleaned: list[int] = []
    m = len(filtered)
    for idx, tid in enumerate(filtered):
        if tid in vocab.pos_ids:
            if idx + 1 >= m:
                continue
            nxt = filtered[idx + 1]
            if nxt in vocab.pos_ids or nxt == vocab.bar_id or nxt == vocab.eos_id:
                continue
        cleaned.append(tid)
    return cleaned


def _corrupt_history_tokens(
    hist_tokens: list[int],
    vocab: WindowVocab,
    corrupt_prob: float,
    rng: np.random.Generator,
) -> list[int]:
    """Apply syntax-preserving stochastic perturbation to history prefix tokens to combat exposure bias."""
    if corrupt_prob <= 0.0 or not hist_tokens:
        return hist_tokens
    tap_tids = [vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)]
    tap_set = set(tap_tids)
    x_tids = [vocab.token_to_id[f"X_{i}"] for i in range(vocab.tokenizer.cfg.num_x_bins)]
    y_tids = [vocab.token_to_id[f"Y_{i}"] for i in range(vocab.tokenizer.cfg.num_y_bins)]
    x_to_idx = {tid: i for i, tid in enumerate(x_tids)}
    y_to_idx = {tid: i for i, tid in enumerate(y_tids)}
    max_x = len(x_tids) - 1
    max_y = len(y_tids) - 1

    out = list(hist_tokens)
    for i, tid in enumerate(out):
        if rng.random() >= corrupt_prob:
            continue
        if tid in tap_set:
            out[i] = tap_tids[int(rng.integers(0, 4))]
        elif tid in x_to_idx:
            xi = x_to_idx[tid]
            delta = -1 if rng.random() < 0.5 else 1
            out[i] = x_tids[max(0, min(max_x, xi + delta))]
        elif tid in y_to_idx:
            yi = y_to_idx[tid]
            delta = -1 if rng.random() < 0.5 else 1
            out[i] = y_tids[max(0, min(max_y, yi + delta))]
    return out


def build_window_sequences(
    vocab: WindowVocab,
    const_tid: int,
    bpm: float,
    bar_slices: Sequence[np.ndarray],
    carry_before_bar: Sequence[CarryState],
    start_bar: int,
    wcfg: WindowConfig,
    drop_history: bool = False,
    history_corrupt_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (dec_input_ids, dec_segment_ids, labels) for one sliding window.

    - Prefix tokens get segment_id=0 and label=IGNORE_INDEX.
    - Target tokens (bars [start_bar, end_bar) + EOS) get segment_id=1 and real labels.
    - If total length exceeds max_dec_len, trims oldest history bars first while preserving
      carry state, GEN_START, and the entire target.
    """
    num_bars = len(bar_slices)
    end_bar = min(start_bar + wcfg.window_bars, num_bars)
    if start_bar < 0 or start_bar >= num_bars or end_bar <= start_bar:
        raise ValueError(f"Invalid window [{start_bar}, {end_bar}) for num_bars={num_bars}")

    if vocab.has_struct_tokens:
        for bar in bar_slices[:end_bar]:
            if len(bar) < 2 or bar[0] != vocab.bar_id or bar[1] not in vocab.struct_ids:
                raise ValueError("Expected BAR + STRUCT in each window bar")
    target_parts = [bar_slices[b] for b in range(start_bar, end_bar)]
    target_tokens = [int(t) for arr in target_parts for t in arr]
    target_tokens.append(vocab.eos_id)

    carry_state = carry_before_bar[start_bar]
    hist_start_bar = start_bar if drop_history else max(0, start_bar - wcfg.history_bars)

    # Fit within max_dec_len + 1 (since dec_in = full[:-1], labels = full[1:])
    max_full_len = wcfg.max_dec_len + 1

    hist_bars = list(range(hist_start_bar, start_bar))
    while True:
        hist_tokens = [int(t) for b in hist_bars for t in bar_slices[b]]
        if history_corrupt_prob > 0.0 and hist_tokens and rng is not None:
            hist_tokens = _corrupt_history_tokens(hist_tokens, vocab, history_corrupt_prob, rng)
        prefix = build_prefix_tokens(vocab, const_tid, bpm, hist_tokens, carry_state)
        if len(prefix) + len(target_tokens) <= max_full_len:
            break
        if hist_bars:
            hist_bars.pop(0)  # drop oldest history bar first
        else:
            raise ValueError(
                f"Complete target exceeds max_dec_len={wcfg.max_dec_len} at bar {start_bar}: "
                f"prefix={len(prefix)}, target={len(target_tokens)}"
            )

    full_seq = prefix + target_tokens
    prefix_len = len(prefix)
    seq_len = len(full_seq) - 1

    dec_in = np.asarray(full_seq[:-1], dtype=np.int64)
    labels = np.asarray(full_seq[1:], dtype=np.int64)
    # Only supervise tokens predicted from GEN_START onward (index >= prefix_len - 1)
    labels[: prefix_len - 1] = IGNORE_INDEX

    seg_ids = np.zeros(seq_len, dtype=np.int64)
    seg_ids[prefix_len - 1 :] = 1

    return dec_in, seg_ids, labels


def slice_audio_window(
    acoustic_full: np.ndarray,
    mert_full: np.ndarray,
    meta_full: np.ndarray,
    chart_num_bars: int,
    start_bar: int,
    wcfg: WindowConfig,
    *,
    native_audio: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract fixed-size 10-bar audio window [start_bar - ctx_left, start_bar + window + ctx_right).

    Returns:
        acoustic: (total_acoustic_frames, 100) float32 or native dtype
        mert: (total_mert_frames, 768) float32 or native dtype
        meta: (total_acoustic_frames, 8) float32
        enc_region_ids: (total_enc_frames,) int64 in {0=left, 1=target, 2=right, 3=pad}
        enc_padding_mask: (total_enc_frames,) bool (True where padded/out-of-chart)
    """
    n_bars_win = wcfg.total_audio_bars
    a_fpb = wcfg.acoustic_frames_per_bar
    m_fpb = wcfg.mert_frames_per_bar
    e_fpb = wcfg.enc_frames_per_bar

    acoustic = np.zeros((wcfg.total_acoustic_frames, ACOUSTIC_DIM), dtype=acoustic_full.dtype if native_audio else np.float32)
    mert = np.zeros((wcfg.total_mert_frames, MERT_DIM), dtype=mert_full.dtype if native_audio else np.float32)
    meta = np.zeros((wcfg.total_acoustic_frames, META_DIM), dtype=np.float32)

    bar_regions = np.full(n_bars_win, REGION_PAD, dtype=np.int64)
    bar_valid = np.zeros(n_bars_win, dtype=bool)

    max_avail_bars = min(
        chart_num_bars,
        acoustic_full.shape[0] // a_fpb,
        mert_full.shape[0] // m_fpb,
        meta_full.shape[0] // a_fpb,
    )

    first = start_bar - wcfg.ctx_left_bars
    lo, hi = max(0, -first), min(n_bars_win, max_avail_bars - first)
    if hi > lo:
        for dest, source, fpb in ((acoustic, acoustic_full, a_fpb), (mert, mert_full, m_fpb),
                                  (meta, meta_full, a_fpb)):
            dest[lo * fpb : hi * fpb] = source[(lo + first) * fpb : (hi + first) * fpb]
        bar_valid[lo:hi] = True
        left = wcfg.ctx_left_bars
        right = left + wcfg.window_bars
        bar_regions[lo:min(hi, left)] = REGION_LEFT_CTX
        bar_regions[max(lo, left):min(hi, right)] = REGION_TARGET
        bar_regions[max(lo, right):hi] = REGION_RIGHT_CTX

    enc_region_ids = np.repeat(bar_regions, e_fpb)
    enc_padding_mask = np.repeat(~bar_valid, e_fpb)
    return acoustic, mert, meta, enc_region_ids, enc_padding_mask


@dataclass
class ChartItem:
    chart_key: str
    song_id: str
    diff_class: int
    diff_name: str
    split: str
    chart_constant: float
    bpm_base: float
    num_bars: int
    tick_shift: int
    audio_offset: int
    audio_duration_sec: float
    feature_path: Path
    grid_segments: list[dict[str, float]]
    const_tid: int
    bar_slices: list[np.ndarray]
    carry_before_bar: list[CarryState]
    mirror_bar_slices: list[np.ndarray] | None = None
    mirror_carry_before_bar: list[CarryState] | None = None
    audio_path: Path | None = None
    invalid_ticks: tuple[tuple[int, int], ...] = ()

    def valid_window(self, bar, bars, history=0):
        lo, hi = max(0, bar-history)*96, (bar+bars)*96
        return not any(a < hi and b > lo for a, b in self.invalid_ticks)


def load_chart_items(
    manifest_path: Path,
    feature_index_path: Path,
    features_dir: Path,
    tokens_npz_path: Path,
    vocab: WindowVocab,
    splits: Sequence[str],
    max_pct_over_5ms: float | None = 5.0,
    precompute_mirror: bool = False,
    min_constant: float | None = None,
    max_constant: float | None = None,
    compact_stationary_arcs: bool = False,
    sustain_dir: Path | None = None,
    limit: int | None = None,
) -> list[ChartItem]:
    """Load filtered chart metadata and pre-split bar token slices."""
    feat_index: dict[str, dict[str, Any]] = json.loads(feature_index_path.read_text(encoding="utf-8"))
    split_set = set(splits)
    items: list[ChartItem] = []

    if sustain_dir is not None:
        masks = json.loads((sustain_dir / "masks.json").read_text(encoding="utf8"))
        tokens_npz_path = sustain_dir / "tokens.npz"
    with np.load(tokens_npz_path) as tokens_npz:
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if limit is not None and len(items) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["split"] not in split_set:
                continue
            if rec.get("chart_constant") is None:
                continue
            c_val = float(rec["chart_constant"])
            if min_constant is not None and c_val < float(min_constant) - 1e-6:
                continue
            if max_constant is not None and c_val > float(max_constant) + 1e-6:
                continue
            if max_pct_over_5ms is not None and float(rec.get("pct_over_5ms", 0.0)) > max_pct_over_5ms:
                continue

            key = f"{rec['song_id']}_{rec['diff_class']}"
            finfo = feat_index.get(key)
            if finfo is None or not finfo.get("feature_file"):
                continue

            feat_path = features_dir / finfo["feature_file"]
            if not feat_path.is_file():
                raise FileNotFoundError(f"Missing pre-extracted feature tensor: {feat_path}")
            if key not in tokens_npz:
                raise KeyError(f"Chart key {key!r} missing from {tokens_npz_path}")

            raw_tokens = tokens_npz[key]
            if compact_stationary_arcs:
                raw_tokens = np.asarray(compact_stationary_arc_tokens(raw_tokens.tolist(), vocab), dtype=np.int32)
            const_tid, bar_slices, carry_before_bar = split_tokens_by_bars(raw_tokens, vocab)
            expected_bars = int(finfo["num_bars"])
            if len(bar_slices) != expected_bars:
                raise ValueError(
                    f"Bar count mismatch for {key}: tokens={len(bar_slices)}, feature_index={expected_bars}"
                )

            mirror_slices = None
            mirror_carry = None
            if precompute_mirror:
                mirrored = np.asarray(vocab.tokenizer.mirror_token_ids(raw_tokens.tolist()), dtype=np.int32)
                _, mirror_slices, mirror_carry = split_tokens_by_bars(mirrored, vocab)
                if len(mirror_slices) != expected_bars:
                    raise ValueError(f"Mirrored bar count mismatch for {key}")

            items.append(
                ChartItem(
                    chart_key=key,
                    invalid_ticks=tuple(map(tuple, masks[key])) if sustain_dir is not None else (),
                    song_id=str(rec["song_id"]),
                    diff_class=int(rec["diff_class"]),
                    diff_name=str(rec["diff_name"]),
                    split=str(rec["split"]),
                    chart_constant=float(rec["chart_constant"]),
                    bpm_base=float(rec["bpm_base"]),
                    num_bars=expected_bars,
                    tick_shift=int(finfo["tick_shift"]),
                    audio_offset=int(finfo["audio_offset"]),
                    audio_duration_sec=float(finfo["audio_duration_sec"]),
                    audio_path=Path(rec["audio_path"]) if rec.get("audio_path") else None,
                    feature_path=feat_path,
                    grid_segments=list(finfo["grid_segments"]),
                    const_tid=const_tid,
                    bar_slices=bar_slices,
                    carry_before_bar=carry_before_bar,
                    mirror_bar_slices=mirror_slices,
                    mirror_carry_before_bar=mirror_carry,
                )
            )

    if not items:
        raise RuntimeError(f"No charts loaded for splits={list(splits)} (max_pct_over_5ms={max_pct_over_5ms})")
    return items


class _TensorLRUCache:
    """Per-worker LRU cache for safetensors feature files (avoids repeated disk reads)."""

    def __init__(self, max_files: int = 64):
        self.max_files = max(0, int(max_files))
        self._cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.max_files > 0 and path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]

        with safe_open(str(path), framework="numpy") as f:
            acoustic = f.get_tensor("acoustic")
            mert = f.get_tensor("mert")
            meta = f.get_tensor("meta")

        triple = (acoustic, mert, meta)
        if self.max_files > 0:
            self._cache[path] = triple
            while len(self._cache) > self.max_files:
                self._cache.popitem(last=False)
        return triple


class ThreadedBatchLoader:
    """Bounded ordered prefetch over one in-process audio cache, including Windows."""

    def __init__(self, dataset, batch_sampler, collate_fn, *, num_workers: int,
                 pin_memory: bool, prefetch_batches: int):
        self.dataset = dataset
        self.batch_sampler = batch_sampler
        self.collate_fn = collate_fn
        self.num_workers = max(1, num_workers)
        self.pin_memory = pin_memory
        self.prefetch_batches = max(1, prefetch_batches)

    def __len__(self) -> int:
        return len(self.batch_sampler)

    def _build_batch(self, indices, seeds):
        batch = self.collate_fn([self.dataset.get_seeded(i, seed) for i, seed in zip(indices, seeds, strict=True)])
        if self.pin_memory:
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.pin_memory()
        return batch

    def __iter__(self):
        pool = ThreadPoolExecutor(max_workers=self.num_workers)
        pending = deque()
        try:
            for indices in self.batch_sampler:
                # Assign draws in sampler order, independent of thread scheduling.
                seeds = (torch.randint(0, 2**31 - 1, (len(indices),)).tolist() if self.dataset.training
                         else [self.dataset.seed + i for i in indices])
                pending.append(pool.submit(self._build_batch, indices, seeds))
                if len(pending) >= self.prefetch_batches:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


class WholeSongRAMCache:
    """In-memory shared cache of native fp16 audio features & deduplicated full-song Audio-SSMs.

    Eliminates per-epoch safetensors disk reads and uncropped SSM recomputation (~7.7 GB fp16 audio
    + ~0.1 GB SSM in 32 GB host RAM). Safe for single-process multi-threaded batch prefetching.
    """

    def __init__(
        self,
        charts: Sequence[ChartItem],
        *,
        precompute_ssm: bool = True,
        num_workers: int = 6,
    ):
        import time as _time

        t0 = _time.perf_counter()
        n_thr = max(2, min(8, int(num_workers) if num_workers > 0 else 4))
        self.features: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.ssm_cache: dict[tuple[Path, int, tuple[tuple[int, int], ...]], AudioSSMResult] = {}

        uniq_paths = sorted({ch.feature_path for ch in charts})

        def _load_feat(p: Path) -> tuple[Path, tuple[np.ndarray, np.ndarray, np.ndarray]]:
            with safe_open(str(p), framework="numpy") as f:
                ac = np.array(f.get_tensor("acoustic"), copy=True)
                me = np.array(f.get_tensor("mert"), copy=True)
                mt = np.array(f.get_tensor("meta"), copy=True)
            return p, (ac, me, mt)

        with ThreadPoolExecutor(max_workers=n_thr) as ex:
            for p, arrs in ex.map(_load_feat, uniq_paths):
                self.features[p] = arrs

        if precompute_ssm:
            ssm_tasks: dict[tuple[Path, int, tuple[tuple[int, int], ...]], tuple[Path, int, tuple[tuple[int, int], ...]]] = {}
            for ch in charts:
                sk = (ch.feature_path, ch.num_bars, ch.invalid_ticks)
                if sk not in ssm_tasks:
                    ssm_tasks[sk] = sk

            def _calc_ssm(sk: tuple[Path, int, tuple[tuple[int, int], ...]]) -> tuple[Any, AudioSSMResult]:
                fp, nb, inv = sk
                ac_f, me_f, mt_f = self.features[fp]
                na, nm = nb * 96, nb * 48
                ac_s = ac_f[:na].astype(np.float32, copy=False)
                me_s = me_f[:nm].astype(np.float32, copy=False)
                mt_s = mt_f[:na].astype(np.float32, copy=False)
                if len(ac_s) < na:
                    ac_pad = np.zeros((na, ACOUSTIC_DIM), dtype=np.float32)
                    ac_pad[: len(ac_s)] = ac_s
                    ac_s = ac_pad
                if len(me_s) < nm:
                    me_pad = np.zeros((nm, MERT_DIM), dtype=np.float32)
                    me_pad[: len(me_s)] = me_s
                    me_s = me_pad
                if len(mt_s) < na:
                    mt_pad = np.zeros((na, META_DIM), dtype=np.float32)
                    mt_pad[: len(mt_s)] = mt_s
                    mt_s = mt_pad
                ssm = compute_audio_ssm(me_s, ac_s, audio_valid_from_meta(mt_s), invalid_intervals=inv)
                return sk, ssm

            with ThreadPoolExecutor(max_workers=n_thr) as ex:
                for sk, ssm in ex.map(_calc_ssm, list(ssm_tasks.values())):
                    self.ssm_cache[sk] = ssm

        feat_gb = sum(a.nbytes + m.nbytes + mt.nbytes for a, m, mt in self.features.values()) / 1e9
        print(
            f"[WholeSongRAMCache] Loaded {len(self.features)} audio files ({feat_gb:.2f}GB fp16), "
            f"{len(self.ssm_cache)} deduplicated SSMs in {_time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    def get(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.features[path]

    def get_ssm(self, path: Path, num_bars: int, invalid_ticks: tuple[tuple[int, int], ...]) -> AudioSSMResult | None:
        return self.ssm_cache.get((path, num_bars, invalid_ticks))


@dataclass(frozen=True)
class AugmentationConfig:
    mirror_prob: float = 0.5
    random_bar_jitter: bool = True
    audio_noise_std: float = 0.02
    feature_drop_prob: float = 0.05
    time_mask_num: int = 2
    time_mask_max_frames: int = 4
    history_drop_prob: float = 0.0
    history_corrupt_prob: float = 0.0
    standalone_empty_carry_prob: float = 0.0
    soft_window_drop: float = .30
    soft_group_drop: float = .20
    soft_fn: float = .10
    soft_fp: float = .03
    soft_jitter: float = .20
    # Phase 3 (P3) zero-conflict predicted-plan context mixing & raw_onset_score perturbation
    p3_ctx_pred_prob: float = 0.0
    p3_raw_onset_drop_prob: float = 0.0
    p3_raw_onset_noise_std: float = 0.0
    p3_raw_onset_fp_prob: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if (name.startswith("soft_") or name.endswith("_prob")) and not 0 <= value <= 1:
                raise ValueError(f"{name} must be a probability, got {value}")
        if self.p3_raw_onset_noise_std < 0:
            raise ValueError(f"p3_raw_onset_noise_std must be >= 0, got {self.p3_raw_onset_noise_std}")


# Approximate conditional score quantiles from the cal_20 RhythmV3 audit.
# Rows are (negative, positive) at p0, p10, p50, p90, p100. Endpoints extrapolated.
_SOFT_QUANTILES = (
    ((.02, .20, .61, .89, .97), (.35, .66, .88, .95, .99)),
    ((.05, .26, .49, .72, .88), (.12, .25, .62, .81, .90)),
    ((.03, .27, .59, .85, .97), (.18, .51, .79, .92, .98)),
    ((0., .005, .10, .43, .68), (.04, .16, .41, .58, .78)),
    ((0., .014, .15, .58, .76), (.10, .37, .59, .68, .81)),
)


def augment_soft_hints(plan: np.ndarray, cfg: AugmentationConfig, rng: np.random.Generator):
    """Perturb only the window copy. Starts must remain on the hard onset lattice."""
    if rng.random() < cfg.soft_window_drop:
        plan[:, 1:] = 0
        return
    dropped = rng.random(3) < cfg.soft_group_drop
    plan[:, 6:9] *= ~dropped
    # Shared ranks preserve the strong positive association of the three onset scores.
    rank = rng.random(len(plan))
    for i, group in enumerate((0, 1, 2, 1, 2)):
        scores = plan[:, 1 + i]
        if dropped[group]:
            scores[:] = 0
            continue
        eligible = plan[:, 6 + group] > 0
        if i < 3:
            eligible &= plan[:, 0] > 0
        positive = scores > 0
        scores[:] = 0
        # Only ends have a dense time axis. Never roll across window boundaries.
        if i >= 3:
            src = np.flatnonzero(positive & (rng.random(len(plan)) < cfg.soft_jitter))
            dst = src + rng.choice([-2, -1, 1, 2], size=len(plan))[src]
            keep = (dst >= 0) & (dst < len(plan))
            src, dst = src[keep], dst[keep]
            keep = eligible[dst]
            positive[src[keep]] = False
            positive[dst[keep]] = True
        noise = rng.random(len(plan))
        fn = positive & (noise < cfg.soft_fn)
        fp = ~positive & (noise < cfg.soft_fp)
        u = rng.random(len(plan))
        if i < 3:
            # Avoid a deterministic mapping between heads at a given label combination.
            u = np.clip(rank + (u - .5) * .20, 0, 1)
        for label, quantiles in enumerate(_SOFT_QUANTILES[i]):
            mask = eligible & (positive == label)
            scores[mask] = np.interp(u[mask], [0, .1, .5, .9, 1], quantiles)
        scores[eligible & fn] = rng.uniform(.01, .15, (eligible & fn).sum())
        mask = eligible & fp
        scores[mask] = np.maximum(scores[mask], rng.uniform(.45, .75, mask.sum()))


def compute_arc_chain_weights(
    labels: np.ndarray,
    vocab: WindowVocab,
    alpha: float = 0.5,
) -> np.ndarray:
    """Apply chain-level N^(-alpha) normalization to ARC_MOVE + EASE + X + Y tokens.

    Prevents heavily subdivided 60-96 segment arcs from dominating gradient updates while
    leaving ordinary notes, starts, ends, and timing tokens at weight 1.0.
    """
    weights = np.ones(labels.shape, dtype=np.float32)
    if alpha <= 0.0:
        return weights
    # Track per-color move token index groups for each chain in this window
    active_moves: dict[int, list[list[int]]] = {0: [], 1: []}
    n = len(labels)
    i = 0
    while i < n:
        tid = int(labels[i])
        if tid == IGNORE_INDEX:
            i += 1
            continue
        if tid in vocab.arc_start_map:
            c = vocab.arc_start_map[tid]
            active_moves[c] = []
            i += 1
            continue
        if tid in vocab.arc_move_map:
            c = vocab.arc_move_map[tid]
            span = [i]
            for k in (1, 2, 3):
                if i + k < n and int(labels[i + k]) != IGNORE_INDEX:
                    span.append(i + k)
            active_moves[c].append(span)
            i += len(span)
            continue
        if tid in vocab.arc_end_map:
            c = vocab.arc_end_map[tid]
            moves = active_moves[c]
            if len(moves) > 1:
                w = float(len(moves)) ** (-float(alpha))
                for span in moves:
                    for idx in span:
                        weights[idx] = w
            active_moves[c] = []
            i += 1
            continue
        i += 1
    # Also normalize any carry-out chain still open at window end
    for c in (0, 1):
        moves = active_moves[c]
        if len(moves) > 1:
            w = float(len(moves)) ** (-float(alpha))
            for span in moves:
                for idx in span:
                    weights[idx] = w
    return weights


def build_sustain_channel_map(
    plan: SongSustainPlan,
    labels_json: dict[str, Any],
) -> dict[tuple[str, int, int], tuple[str, int]]:
    """Map (kind, start_tick, channel) -> (event_id, slot) for all planned sustains in a chart."""
    by_id = {e.id: e for e in plan.events}
    mapping: dict[tuple[str, int, int], tuple[str, int]] = {}
    for ch in labels_json.get("chains", ()):
        uid = ch["id"]
        if uid in by_id:
            e = by_id[uid]
            mapping[("arc", e.start_tick, int(ch["color"]))] = (e.id, e.slot)
    for h in labels_json.get("holds", ()):
        uid = h["id"]
        if uid in by_id:
            e = by_id[uid]
            mapping[("hold", e.start_tick, int(h["lane"]))] = (e.id, e.slot)
    return mapping


def compute_role_targets(
    dec_in: np.ndarray,
    dec_seg: np.ndarray,
    vocab: WindowVocab,
    start_bar: int,
    plan: SongSustainPlan,
    channel_map: dict[tuple[str, int, int], tuple[str, int]],
    mirrored: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (role_targets[L], role_legal_mask[L, 3]) for ambiguous START tokens in a window.

    Only supervises dec_in positions where dec_seg==1, dec_in is HOLD_START or ARC_START,
    and >=2 distinct legal roles exist (e.g., same-start staggered-end pair or planned+local).
    """
    L = len(dec_in)
    role_targets = np.full(L, IGNORE_INDEX, dtype=np.int64)
    role_legal = np.zeros((L, 3), dtype=bool)
    heads: dict[int, list[Any]] = {}
    for e in plan.events:
        heads.setdefault(e.start_tick, []).append(e)
    other_set = set(plan.other_onsets)

    # Track active holds/arcs from CARRY tokens + target tokens to compute exact legal candidates
    active_holds: set[int] = set()
    active_arcs: set[int] = set()
    started_ids: set[str] = set()
    cur_bar = -1
    cur_pos = -1

    for i in range(L):
        tid = int(dec_in[i])
        seg = int(dec_seg[i])
        if seg == 0:
            for lane, ctid in vocab.carry_hold_ids.items():
                if tid == ctid:
                    active_holds.add(lane)
            for color, ctid in vocab.carry_arc_ids.items():
                if tid == ctid:
                    active_arcs.add(color)
            continue

        if tid == vocab.bar_id:
            cur_bar += 1
            cur_pos = -1
            continue
        if tid in vocab.pos_ids:
            cur_pos = int(vocab.id_to_token[tid][4:])
            continue
        if tid in vocab.hold_end_map:
            active_holds.discard(vocab.hold_end_map[tid])
            continue
        if tid in vocab.arc_end_map:
            active_arcs.discard(vocab.arc_end_map[tid])
            continue
        kind: str | None = None
        channel = -1
        if tid in vocab.hold_start_map:
            kind = "hold"
            channel = vocab.hold_start_map[tid]
        elif tid in vocab.arc_start_map:
            kind = "arc"
            channel = vocab.arc_start_map[tid]
        if kind is None or cur_bar < 0 or cur_pos < 0:
            continue

        abs_tick = (start_bar + cur_bar) * 96 + cur_pos
        pend = [e for e in heads.get(abs_tick, ()) if e.id not in started_ids]
        same_kind = [e for e in pend if e.kind == kind]

        # Build legal role candidates matching SustainGuard.legal_role_candidates
        cands: list[tuple[int, str | None]] = []
        seen_ends: set[int] = set()
        for e in same_kind:
            if e.end_tick not in seen_ends:
                seen_ends.add(e.end_tick)
                cands.append((e.slot, e.id))
        if abs_tick in other_set:
            active_now = len(active_holds) + len(active_arcs)
            if active_now + len(pend) + 1 <= 2:
                cands.append((2, None))

        orig_channel = (5 - channel) if (mirrored and kind == "hold") else ((1 - channel) if (mirrored and kind == "arc") else channel)
        matched = channel_map.get((kind, abs_tick, orig_channel))
        if matched is not None:
            uid, slot = matched
            target_cls = slot
            started_ids.add(uid)
        else:
            target_cls = 2

        if len(cands) >= 2:
            legal_classes = {c for c, _ in cands}
            if target_cls in legal_classes:
                role_targets[i] = target_cls
                for c in legal_classes:
                    role_legal[i, c] = True

        if kind == "hold":
            active_holds.add(channel)
        else:
            active_arcs.add(channel)

    return role_targets, role_legal


def compute_other_onset_mask(
    labels: np.ndarray,
    vocab: WindowVocab,
    start_bar: int,
    channel_map: dict[tuple[str, int, int], tuple[str, int]],
    mirrored: bool = False,
) -> np.ndarray:
    """Return bool mask of shape (L,) marking independent other_onset predictions in `labels`.

    Excludes planned Arc/Hold head starts while marking TAP, ARCTAP, local 1-combo HOLD_START,
    and local short ARC_START positions for local autonomous Hold calibration.
    """
    L = len(labels)
    mask = np.zeros(L, dtype=bool)
    cur_bar = -1
    cur_pos = -1
    tap_ids = {vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)}
    arctap_id = vocab.token_to_id["ARCTAP"]
    for i in range(L):
        tid = int(labels[i])
        if tid == IGNORE_INDEX:
            continue
        if tid == vocab.bar_id:
            cur_bar += 1
            cur_pos = -1
            continue
        if tid in vocab.pos_ids:
            cur_pos = int(vocab.id_to_token[tid][4:])
            continue
        if cur_bar < 0 or cur_pos < 0:
            continue
        if tid == arctap_id or tid in tap_ids:
            mask[i] = True
            continue
        if tid in vocab.hold_start_map:
            ch = vocab.hold_start_map[tid]
            orig_ch = (5 - ch) if mirrored else ch
            abs_tick = (start_bar + cur_bar) * 96 + cur_pos
            if ("hold", abs_tick, orig_ch) not in channel_map:
                mask[i] = True
        elif tid in vocab.arc_start_map:
            ch = vocab.arc_start_map[tid]
            orig_ch = (1 - ch) if mirrored else ch
            abs_tick = (start_bar + cur_bar) * 96 + cur_pos
            if ("arc", abs_tick, orig_ch) not in channel_map:
                mask[i] = True
    return mask


def compute_v4_window_sample_weights(
    dataset: "ArcaeaWindowDataset",
    constant_weights: Sequence[dict[str, float]] | None = None,
    sustain_weights: dict[str, float] | None = None,
    max_song_weight_ratio: float = 3.0,
) -> list[float]:
    """Combine constant-tier weights with V4 sustain pattern oversampling and per-song exposure caps."""
    base = (
        compute_window_sample_weights(dataset, constant_weights)
        if constant_weights
        else [1.0] * len(dataset.windows)
    )
    if not sustain_weights or not dataset.sustain_plans:
        return base

    w_non_mirror = float(sustain_weights.get("non_mirror_pair", 1.0))
    w_staggered = float(sustain_weights.get("staggered", 1.0))
    w_hold_combo = float(sustain_weights.get("double_hold_or_mixed", 1.0))
    w_solo_notes = float(sustain_weights.get("solo_sustain_with_notes", 1.0))
    wb = dataset.wcfg.window_bars

    raw_weights: list[float] = []
    for idx, (c_idx, start_bar) in enumerate(dataset.windows):
        w = base[idx]
        plan = dataset.sustain_plans[c_idx]
        if plan is not None:
            lo = start_bar * 96
            hi = min(plan.num_ticks, (start_bar + wb) * 96)
            if lo < hi:
                v = plan.window(lo, hi)
                mult = 1.0
                if (v.A_hold >= 2).any() or ((v.A_arc >= 1) & (v.A_hold >= 1)).any():
                    mult = max(mult, w_hold_combo)
                if (((v.A_arc == 1) | (v.A_hold == 1)) & ((v.A_arc + v.A_hold) == 1) & v.other_onset).any():
                    mult = max(mult, w_solo_notes)
                # Detect staggered start/end pairs inside this window
                win_evs = [e for e in v.events if lo <= e.start_tick < hi]
                for a_i in range(len(win_evs)):
                    ea = win_evs[a_i]
                    for b_i in range(a_i + 1, len(win_evs)):
                        eb = win_evs[b_i]
                        if ea.start_tick < eb.end_tick and eb.start_tick < ea.end_tick:
                            if ea.start_tick != eb.start_tick or ea.end_tick != eb.end_tick:
                                mult = max(mult, w_staggered)
                # Non-mirror long arc pair check using precomputed chart tag
                if dataset.non_mirror_bars[c_idx] and any(
                    start_bar <= b < start_bar + wb for b in dataset.non_mirror_bars[c_idx]
                ):
                    mult = max(mult, w_non_mirror)
                w *= mult
        raw_weights.append(max(1e-4, w))

    # Cap total per-song exposure to prevent single multi-window songs from dominating
    if max_song_weight_ratio > 0 and raw_weights:
        song_totals: dict[str, float] = {}
        for idx, (c_idx, _) in enumerate(dataset.windows):
            sid = dataset.charts[c_idx].song_id
            song_totals[sid] = song_totals.get(sid, 0.0) + raw_weights[idx]
        mean_song_w = sum(song_totals.values()) / max(1, len(song_totals))
        cap = mean_song_w * float(max_song_weight_ratio)
        for idx, (c_idx, _) in enumerate(dataset.windows):
            sid = dataset.charts[c_idx].song_id
            if song_totals[sid] > cap:
                raw_weights[idx] *= cap / song_totals[sid]
    return raw_weights


def compute_window_sample_weights(
    dataset: "ArcaeaWindowDataset",
    constant_weights: Sequence[dict[str, float]],
) -> list[float]:
    """Compute per-window sampling weights based on chart_constant tiers for WeightedRandomSampler."""
    weights: list[float] = []
    for c_idx, _ in dataset.windows:
        c = float(dataset.charts[c_idx].chart_constant)
        w = 1.0
        for rule in constant_weights:
            lo = float(rule.get("min", -1e9))
            hi = float(rule.get("max", 1e9))
            if lo - 1e-6 <= c <= hi + 1e-6:
                w = float(rule["weight"])
                break
        weights.append(max(1e-4, w))
    return weights


def standalone_starts(chart: ChartItem, bars: int) -> list[int]:
    empty = CarryState()
    return [b for b in range(chart.num_bars - bars + 1)
            if chart.valid_window(b, bars) and chart.carry_before_bar[b] == empty
            and (b + bars == chart.num_bars or chart.carry_before_bar[b + bars] == empty)]


class ArcaeaWindowDataset(Dataset[dict[str, Any]]):
    """8-bar sliding window dataset with online horizontal mirroring, bar jitter, and light audio aug."""

    def __init__(
        self,
        charts: Sequence[ChartItem],
        vocab: WindowVocab,
        wcfg: WindowConfig,
        training: bool = False,
        aug_cfg: AugmentationConfig | None = None,
        feature_cache_files: int = 64,
        seed: int = 42,
        sustain_dir: Path | None = None,
        rhythm_cache_dir: Path | None = None,
        pred_sustain_dir: Path | None = None,
        ram_cache: WholeSongRAMCache | None = None,
        gpu_augment: bool = False,
    ):
        self.charts = list(charts)
        self.vocab = vocab
        self.wcfg = wcfg
        self.training = training
        self.gpu_augment = gpu_augment
        self.aug = aug_cfg or AugmentationConfig()
        self.feature_cache_files = feature_cache_files
        self.seed = seed
        self.sustain_dir = Path(sustain_dir) if sustain_dir is not None else None
        self.rhythm_cache_dir = Path(rhythm_cache_dir) if rhythm_cache_dir is not None else None
        self.pred_sustain_dir = Path(pred_sustain_dir) if pred_sustain_dir is not None else None
        self._cache: _TensorLRUCache | WholeSongRAMCache | None = ram_cache

        self.sustain_plans: list[SongSustainPlan | None] = []
        self.pred_sustain_plans: list[SongSustainPlan | None] = []
        self.channel_maps: list[dict[tuple[str, int, int], tuple[str, int]]] = []
        self.non_mirror_bars: list[set[int]] = []
        self.raw_onset_scores: list[np.ndarray | None] = []

        if wcfg.sustain_conditioned:
            if self.sustain_dir is None:
                raise ValueError("sustain_conditioned=True requires sustain_dir")
            for ch in self.charts:
                p = SongSustainPlan.load(self.sustain_dir / f"{ch.chart_key}.plan.json")
                if wcfg.sustain_arc_only:
                    p = p.arc_only()
                labels_json = json.loads((self.sustain_dir / f"{ch.chart_key}.labels.json").read_text(encoding="utf8"))
                self.sustain_plans.append(p)
                if self.pred_sustain_dir is not None:
                    pp_path = self.pred_sustain_dir / f"{ch.chart_key}.plan.json"
                    if not pp_path.is_file():
                        raise FileNotFoundError(f"Missing cached predicted sustain plan for P3: {pp_path}")
                    pred_p = SongSustainPlan.load(pp_path)
                    if wcfg.sustain_arc_only:
                        pred_p = pred_p.arc_only()
                    self.pred_sustain_plans.append(pred_p)
                else:
                    self.pred_sustain_plans.append(None)
                self.channel_maps.append(build_sustain_channel_map(p, labels_json))
                # Identify bars with overlapping non-mirror planned arc pairs for targeted oversampling
                nm_bars: set[int] = set()
                arc_chains_by_id = {c["id"]: c for c in labels_json.get("chains", ())}
                raw_arcs = labels_json.get("arcs", ())
                planned_arcs = [e for e in p.events if e.kind == "arc"]
                for i in range(len(planned_arcs)):
                    ea = planned_arcs[i]
                    ca = arc_chains_by_id.get(ea.id)
                    for j in range(i + 1, len(planned_arcs)):
                        eb = planned_arcs[j]
                        if ea.start_tick < eb.end_tick and eb.start_tick < ea.end_tick:
                            cb = arc_chains_by_id.get(eb.id)
                            is_mirror = False
                            if ca and cb and len(ca["ids"]) == len(cb["ids"]):
                                is_mirror = all(
                                    abs(raw_arcs[ia]["x1"] + raw_arcs[ib]["x1"] - 1.0) < 1e-3
                                    and abs(raw_arcs[ia]["x2"] + raw_arcs[ib]["x2"] - 1.0) < 1e-3
                                    and abs(raw_arcs[ia]["y1"] - raw_arcs[ib]["y1"]) < 1e-3
                                    and abs(raw_arcs[ia]["y2"] - raw_arcs[ib]["y2"]) < 1e-3
                                    for ia, ib in zip(ca["ids"], cb["ids"])
                                )
                            if not is_mirror:
                                for b in range(max(ea.start_tick, eb.start_tick) // 96, min(ea.end_tick, eb.end_tick) // 96 + 1):
                                    nm_bars.add(b)
                self.non_mirror_bars.append(nm_bars)

                raw_sc = None
                if self.rhythm_cache_dir is not None:
                    rc_path = self.rhythm_cache_dir / f"{ch.chart_key}.npz"
                    if rc_path.is_file():
                        with np.load(rc_path, allow_pickle=False) as rdata:
                            raw_sc = rdata["aligned"][:, 0].astype(np.float32, copy=True)
                self.raw_onset_scores.append(raw_sc)

        # All five labels are invariant to mirroring. Share one unaugmented plan per chart.
        if wcfg.rhythm_conditioned:
            self.plans = []
            for idx, ch in enumerate(self.charts):
                rp = SongRhythmPlan.oracle(ch, vocab, soft_hints=wcfg.enable_soft_hints)
                if wcfg.sustain_conditioned:
                    sp = self.sustain_plans[idx]
                    assert sp is not None
                    rp = rp.with_sustains(sp)
                self.plans.append(rp)
        else:
            self.plans = []
        self.standalone = [standalone_starts(ch, wcfg.window_bars) for ch in charts] if training else []
        # Enumerate base windows: (chart_idx, base_start_bar)
        self.windows: list[tuple[int, int]] = []
        for c_idx, ch in enumerate(self.charts):
            for b in range(0, ch.num_bars, wcfg.window_bars):
                if ch.valid_window(b, wcfg.window_bars, wcfg.history_bars):
                    self.windows.append((c_idx, b))

    def _get_cache(self) -> _TensorLRUCache | WholeSongRAMCache:
        if self._cache is None:
            self._cache = _TensorLRUCache(max_files=self.feature_cache_files)
        return self._cache

    def __len__(self) -> int:
        return len(self.windows)

    def _apply_audio_augment(
        self,
        acoustic: np.ndarray,
        mert: np.ndarray,
        meta: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        in_audio = meta[:, 6] > 0.5
        if self.aug.audio_noise_std > 0.0:
            acoustic = acoustic + rng.normal(0.0, self.aug.audio_noise_std, size=acoustic.shape).astype(np.float32)
            mert = mert + rng.normal(0.0, self.aug.audio_noise_std, size=mert.shape).astype(np.float32)

        if self.aug.feature_drop_prob > 0.0:
            a_keep = rng.random(acoustic.shape[1]) >= self.aug.feature_drop_prob
            m_keep = rng.random(mert.shape[1]) >= self.aug.feature_drop_prob
            acoustic[:, ~a_keep] = 0.0
            mert[:, ~m_keep] = 0.0

        if self.aug.time_mask_num > 0 and self.aug.time_mask_max_frames > 0:
            t_mert = mert.shape[0]
            for _ in range(self.aug.time_mask_num):
                width_m = int(rng.integers(1, self.aug.time_mask_max_frames + 1))
                start_m = int(rng.integers(0, max(1, t_mert - width_m)))
                mert[start_m : start_m + width_m] = 0.0
                # Mask matching acoustic frames (2x rate)
                acoustic[2 * start_m : 2 * (start_m + width_m)] = 0.0

        # Preserve strict zero padding outside valid audio
        acoustic[~in_audio] = 0.0
        in_audio_mert = in_audio[0::2] | in_audio[1::2]
        mert[~in_audio_mert] = 0.0
        return acoustic, mert

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.training else self.seed + idx
        return self.get_seeded(idx, seed)

    def get_seeded(self, idx: int, seed: int) -> dict[str, Any]:
        c_idx, base_start = self.windows[idx]
        chart = self.charts[c_idx]

        # Per-sample RNG seeded from torch entropy (worker-safe on Windows)
        rng = np.random.default_rng(seed)

        start_bar = base_start
        if self.training and self.aug.random_bar_jitter and chart.num_bars > self.wcfg.window_bars:
            if base_start == 0:
                # Keep bar 0 intact 50% of the time so chart openings are well-modeled
                if rng.random() >= 0.5:
                    start_bar = int(rng.integers(0, min(self.wcfg.window_bars, chart.num_bars)))
            else:
                lo = max(0, base_start - self.wcfg.window_bars // 2)
                hi = min(chart.num_bars - 1, base_start + self.wcfg.window_bars // 2)
                start_bar = int(rng.integers(lo, hi + 1))

        if not chart.valid_window(start_bar, self.wcfg.window_bars, self.wcfg.history_bars):
            start_bar = base_start

        use_mirror = (
            self.training
            and self.aug.mirror_prob > 0.0
            and chart.mirror_bar_slices is not None
            and chart.mirror_carry_before_bar is not None
            and rng.random() < self.aug.mirror_prob
        )
        bar_slices = chart.mirror_bar_slices if use_mirror else chart.bar_slices
        carry_list = chart.mirror_carry_before_bar if use_mirror else chart.carry_before_bar
        assert bar_slices is not None and carry_list is not None

        use_standalone_empty = bool(
            self.training and self.standalone[c_idx]
            and rng.random() < self.aug.standalone_empty_carry_prob
        )
        if use_standalone_empty:
            start_bar = min(self.standalone[c_idx], key=lambda b: abs(b - start_bar))

        acoustic_full, mert_full, meta_full = self._get_cache().get(chart.feature_path)
        acoustic, mert, meta, enc_region_ids, enc_padding_mask = slice_audio_window(
            acoustic_full=acoustic_full,
            mert_full=mert_full,
            meta_full=meta_full,
            chart_num_bars=chart.num_bars,
            start_bar=start_bar,
            wcfg=self.wcfg,
            native_audio=self.gpu_augment,
        )

        # Estimate window BPM before augmentation alters anything (meta is untouched anyway)
        bar_regions = enc_region_ids[:: self.wcfg.enc_frames_per_bar]
        win_bpm = estimate_window_bpm(meta, bar_regions, self.wcfg, fallback_bpm=chart.bpm_base)

        if self.training and not self.gpu_augment:
            acoustic, mert = self._apply_audio_augment(acoustic, mert, meta, rng)

        drop_hist = bool(
            use_standalone_empty
            or (
                self.training
                and self.aug.history_drop_prob > 0.0
                and rng.random() < self.aug.history_drop_prob
            )
        )
        corrupt_p = float(self.aug.history_corrupt_prob) if (self.training and not drop_hist) else 0.0

        dec_in, dec_seg, labels = build_window_sequences(
            vocab=self.vocab,
            const_tid=chart.const_tid,
            bpm=win_bpm,
            bar_slices=bar_slices,
            carry_before_bar=carry_list,
            start_bar=start_bar,
            wcfg=self.wcfg,
            drop_history=drop_hist,
            history_corrupt_prob=corrupt_p,
            rng=rng,
        )

        extra = {}
        if self.wcfg.rhythm_conditioned:
            final = start_bar + self.wcfg.window_bars >= chart.num_bars
            view = self.plans[c_idx].window(start_bar, self.wcfg.window_bars,
                                            self.wcfg.ctx_left_bars, self.wcfg.ctx_right_bars)
            if self.training and self.wcfg.enable_soft_hints:
                augment_soft_hints(view.rhythm_plan, self.aug, rng)
            extra = view.features(use_standalone_empty or final)
            extra["window_mode"] = 2 if use_standalone_empty else int(final)
            if self.wcfg.sustain_conditioned:
                sp = self.sustain_plans[c_idx]
                assert sp is not None
                sfeat = sp.window_features(
                    start_bar,
                    self.wcfg.window_bars,
                    self.wcfg.ctx_left_bars,
                    self.wcfg.ctx_right_bars,
                    raw_onset_scores=self.raw_onset_scores[c_idx],
                )
                if self.training:
                    # P3 zero-conflict context mixing: replace ONLY left/right context bars with real
                    # predicted M3Best plan features (target ticks remain 100% aligned to GT tokens).
                    pred_sp = self.pred_sustain_plans[c_idx]
                    if pred_sp is not None and self.aug.p3_ctx_pred_prob > 0.0 and rng.random() < self.aug.p3_ctx_pred_prob:
                        pred_feat = pred_sp.window_features(
                            start_bar,
                            self.wcfg.window_bars,
                            self.wcfg.ctx_left_bars,
                            self.wcfg.ctx_right_bars,
                            raw_onset_scores=self.raw_onset_scores[c_idx],
                        )
                        left_ticks = self.wcfg.ctx_left_bars * 96
                        right_start = (self.wcfg.ctx_left_bars + self.wcfg.window_bars) * 96
                        if left_ticks > 0:
                            sfeat[:left_ticks] = pred_feat[:left_ticks]
                            pred_hard_l = ((pred_feat[:left_ticks, 0] + pred_feat[:left_ticks, 3]) > 0) | (pred_feat[:left_ticks, 7] > 0)
                            extra["rhythm_plan"][:left_ticks, 0] = pred_hard_l.astype(np.float32) * pred_feat[:left_ticks, 6]
                        if right_start < len(sfeat):
                            sfeat[right_start:] = pred_feat[right_start:]
                            pred_hard_r = ((pred_feat[right_start:, 0] + pred_feat[right_start:, 3]) > 0) | (pred_feat[right_start:, 7] > 0)
                            extra["rhythm_plan"][right_start:, 0] = pred_hard_r.astype(np.float32) * pred_feat[right_start:, 6]

                    # P3 raw_onset_score (channel 8) perturbation: break Oracle coupling between ch7 and ch8
                    valid_ch = sfeat[:, 6] > 0.5
                    if self.aug.p3_raw_onset_drop_prob > 0.0 and rng.random() < self.aug.p3_raw_onset_drop_prob:
                        sfeat[:, 8] = 0.0
                    else:
                        if self.aug.p3_raw_onset_noise_std > 0.0:
                            noise = rng.normal(0.0, self.aug.p3_raw_onset_noise_std, size=len(sfeat)).astype(np.float32)
                            sfeat[valid_ch, 8] = np.clip(sfeat[valid_ch, 8] + noise[valid_ch], 0.0, 1.0)
                        if self.aug.p3_raw_onset_fp_prob > 0.0:
                            non_onset = valid_ch & (sfeat[:, 7] < 0.5) & ((sfeat[:, 0] + sfeat[:, 3]) < 0.5)
                            fp_mask = non_onset & (rng.random(len(sfeat)) < self.aug.p3_raw_onset_fp_prob)
                            if fp_mask.any():
                                sfeat[fp_mask, 8] = rng.uniform(0.50, 0.90, size=int(fp_mask.sum())).astype(np.float32)
                            true_oth = valid_ch & (sfeat[:, 7] > 0.5)
                            fn_mask = true_oth & (rng.random(len(sfeat)) < self.aug.p3_raw_onset_fp_prob)
                            if fn_mask.any():
                                sfeat[fn_mask, 8] = rng.uniform(0.10, 0.35, size=int(fn_mask.sum())).astype(np.float32)

                extra["sustain_plan"] = sfeat
                extra["arc_chain_weight"] = compute_arc_chain_weights(
                    labels, self.vocab, alpha=self.wcfg.arc_chain_alpha
                )
                r_tgt, r_legal = compute_role_targets(
                    dec_in,
                    dec_seg,
                    self.vocab,
                    start_bar,
                    sp,
                    self.channel_maps[c_idx],
                    mirrored=use_mirror,
                )
                extra["role_targets"] = r_tgt
                extra["role_legal_mask"] = r_legal
                extra["other_onset_mask"] = compute_other_onset_mask(
                    labels,
                    self.vocab,
                    start_bar,
                    self.channel_maps[c_idx],
                    mirrored=use_mirror,
                )

        return {
            **extra,
            "bar_offset": np.int64(start_bar),
            "total_song_bars": np.int64(chart.num_bars),
            "acoustic": acoustic,
            "mert": mert,
            "meta": meta,
            "enc_region_ids": enc_region_ids,
            "enc_padding_mask": enc_padding_mask,
            "dec_input_ids": dec_in,
            "dec_segment_ids": dec_seg,
            "labels": labels,
            "const_id": chart.const_tid,
        }


def collate_window_batch(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    """Pad variable-length decoder sequences in a batch while stacking fixed-length audio windows."""
    bsz = len(batch)
    max_len = max(len(item["dec_input_ids"]) for item in batch)

    acoustic = torch.from_numpy(np.stack([b["acoustic"] for b in batch], axis=0))
    mert = torch.from_numpy(np.stack([b["mert"] for b in batch], axis=0))
    meta = torch.from_numpy(np.stack([b["meta"] for b in batch], axis=0))
    enc_region_ids = torch.from_numpy(np.stack([b["enc_region_ids"] for b in batch], axis=0))
    enc_padding_mask = torch.from_numpy(np.stack([b["enc_padding_mask"] for b in batch], axis=0))
    const_ids = torch.tensor([b["const_id"] for b in batch], dtype=torch.long)

    dec_input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    dec_segment_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    dec_padding_mask = torch.ones((bsz, max_len), dtype=torch.bool)
    labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["dec_input_ids"])
        dec_input_ids[i, :L] = torch.from_numpy(item["dec_input_ids"])
        dec_segment_ids[i, :L] = torch.from_numpy(item["dec_segment_ids"])
        dec_padding_mask[i, :L] = False
        labels[i, :L] = torch.from_numpy(item["labels"])

    extra = {}
    if "rhythm_plan" in batch[0]:
        for key in ("rhythm_plan", "tick_valid", "tick_ms", "plan_available", "target_tick_mask",
                    "must_close_before_eos", "window_mode"):
            extra[key] = torch.from_numpy(np.stack([b[key] for b in batch]))
    if "sustain_plan" in batch[0]:
        extra["sustain_plan"] = torch.from_numpy(np.stack([b["sustain_plan"] for b in batch]))
        extra["arc_chain_weight"] = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(b["arc_chain_weight"]) for b in batch],
            batch_first=True,
            padding_value=1.0,
        )
        extra["role_targets"] = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(b["role_targets"]) for b in batch],
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        role_legal = torch.zeros((bsz, max_len, 3), dtype=torch.bool)
        for i, item in enumerate(batch):
            L = len(item["role_legal_mask"])
            role_legal[i, :L] = torch.from_numpy(item["role_legal_mask"])
        extra["role_legal_mask"] = role_legal
        other_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        for i, item in enumerate(batch):
            L = len(item["other_onset_mask"])
            other_mask[i, :L] = torch.from_numpy(item["other_onset_mask"])
        extra["other_onset_mask"] = other_mask
    if "bar_offset" in batch[0]:
        extra["bar_offset"] = torch.tensor([int(b["bar_offset"]) for b in batch], dtype=torch.long)
        extra["total_song_bars"] = torch.tensor([int(b["total_song_bars"]) for b in batch], dtype=torch.long)
    return {
        **extra,
        "acoustic": acoustic,
        "mert": mert,
        "meta": meta,
        "enc_region_ids": enc_region_ids,
        "enc_padding_mask": enc_padding_mask,
        "dec_input_ids": dec_input_ids,
        "dec_segment_ids": dec_segment_ids,
        "dec_padding_mask": dec_padding_mask,
        "labels": labels,
        "const_ids": const_ids,
    }


# ---------------------------------------------------------------------------
# Shirabe-1 Whole-Song Dataset (70% full song + 30% random 48-112b crop)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WholeSongConfig:
    """Configuration for Shirabe-1 whole-song + long-crop training samples."""

    max_bars: int = 160
    max_dec_len: int = 6144
    full_song_prob: float = 0.70
    crop_min_bars: int = 48
    crop_max_bars: int = 112
    crop_ctx_left_bars: int = 2
    crop_ctx_right_bars: int = 2
    input_corrupt_prob: float = 0.04
    bar_repeat_corrupt_prob: float = 0.0
    bar_repeat_max_bars: int = 4
    bar_repeat_mirror_ratio: float = 0.15
    compute_lag1_targets: bool = False
    enable_struct_tokens: bool = False
    lag1_lo_aud_sharp_thresh: float = 0.1875
    lag1_hi_rhy_f1_thresh: float = 0.60
    lag1_sky_x_band_bins: int = 2
    lag1_skip_center_x: bool = True
    compute_subbar_loop_targets: bool = False
    subbar_loop_max_gap_ticks: int = 48
    subbar_loop_arc_x_band_bins: int = 1
    subbar_loop_arc_min_move_bins: int = 2
    arc_chain_alpha: float = 0.35
    anti_twitch_weight: float = 1.0
    multi_snap_weight: float = 1.0
    enable_soft_hints: bool = False
    sustain_arc_only: bool = False
    acoustic_frames_per_bar: int = 96
    mert_frames_per_bar: int = 48
    encoder_stride: int = 4
    p3_ctx_pred_prob: float = 0.0
    p3_raw_onset_drop_prob: float = 0.0
    p3_raw_onset_noise_std: float = 0.0
    p3_raw_onset_fp_prob: float = 0.0

    short_sg_weight: float = 1.
    long_sg_weight: float = 1.
    struct_loss_weight: float = 1.
    bar_repeat_overload_only: bool = False
    compute_fast_single: bool = False

    def __post_init__(self):
        for key in ("short_sg_weight", "long_sg_weight", "struct_loss_weight"):
            _check_weight(getattr(self, key), key)
        if type(self.bar_repeat_overload_only) != bool or type(self.compute_fast_single) != bool:
            raise ValueError("Expected boolean overload and fast single switches")
        if type(self.bar_repeat_max_bars) != int or self.bar_repeat_max_bars < 0:
            raise ValueError("Invalid bar_repeat_max_bars")
        if not 0 <= self.bar_repeat_corrupt_prob <= 1 or not 0 <= self.bar_repeat_mirror_ratio <= 1:
            raise ValueError("Invalid bar repeat probabilities")

    @property
    def enc_frames_per_bar(self) -> int:
        return self.acoustic_frames_per_bar // self.encoder_stride


def compute_causal_struct_labels(
    bar_slices: Sequence[Sequence[int]],
    vocab: WindowVocab,
    s_p4: np.ndarray,
    invalid_ticks: Sequence[tuple[int, int]] = (),
) -> list[int]:
    """Return one STRUCT token ID per bar using only past chart events."""
    from .coherence_metrics import extract_chart_events

    n = len(bar_slices)
    if not vocab.has_struct_tokens or s_p4.shape != (n, n):
        raise ValueError("Expected STRUCT vocabulary and square per-bar S_p4")
    parsed = extract_chart_events([t for bar in bar_slices for t in bar], vocab, num_bars=n)
    direct = [set() for _ in range(n)]
    mirrored = [set() for _ in range(n)]
    ticks = [set() for _ in range(n)]
    counts = [0] * n
    for event in parsed.onsets:
        b, pos = divmod(event.tick, 96)
        direct[b].add((pos, event.exact_key))
        mirrored[b].add((pos, event.exact_mirror_key))
        ticks[b].add(pos)
        counts[b] += 1
    valid = [not any(a < (b + 1) * 96 and z > b * 96 for a, z in invalid_ticks) for b in range(n)]
    loc = vocab.struct_loc_ids
    labels = [vocab.struct_new_id] * n
    scores = np.zeros((n, n), dtype=np.float32)
    for b in range(n):
        if not valid[b]:
            continue
        strong = []
        variation = False
        for k in range(b):
            if not valid[k] or not direct[k]:
                continue
            shared = ticks[b] & ticks[k]
            if not shared:
                continue
            matches = max(len(direct[b] & direct[k]), len(direct[b] & mirrored[k]))
            exact = 2 * matches / (len(direct[b]) + len(direct[k]))
            shared_size = sum(pos in shared for pos, _ in direct[b]) + sum(pos in shared for pos, _ in direct[k])
            # Shared-onset geometry can rescue a phrase with added or removed notes.
            overlap = 2 * len(shared) / (len(ticks[b]) + len(ticks[k]))
            g = max(exact, 2 * matches / shared_size * overlap)
            scores[b, k] = g
            lag = b - k
            far = lag >= 16 and s_p4[b, k] >= 0.35
            if counts[b] < 3 or not (far or lag in loc):
                continue
            if g >= 0.65:
                if far:
                    labels[b] = vocab.struct_echo_far_id
                    continue
                history = [scores[b-i, k-i] for i in range(min(lag, k+1))]
                strong.append((labels[b-1] == loc[lag], sum(history) / lag, lag))
            elif g >= 0.38 and (far or overlap >= 0.5 or s_p4[b, k] >= 0.35):
                variation = True
        if labels[b] != vocab.struct_echo_far_id:
            if strong:
                labels[b] = loc[max(strong)[2]]
            elif variation:
                labels[b] = vocab.struct_echo_var_id
    return labels


def mask_invalid_tick_labels(
    dec_in: np.ndarray,
    dec_seg: np.ndarray,
    labels: np.ndarray,
    vocab: WindowVocab,
    start_bar: int,
    invalid_ticks: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Mask labels falling inside multi-finger `invalid_ticks` to IGNORE_INDEX while keeping `dec_in` intact.

    Preserves BAR/POS continuity in decoder inputs so ScanState and SustainHistoryState stay exact across
    multi-finger sections, while preventing any CE, calibration, or role loss on contaminated ticks.
    """
    if not invalid_ticks:
        return labels
    out = labels.copy()
    L = len(dec_in)
    cur_bar = -1
    cur_pos = -1

    def _in_invalid(tk: int) -> bool:
        for a, b in invalid_ticks:
            if a <= tk < b:
                return True
        return False

    for i in range(L):
        in_tid = int(dec_in[i])
        seg = int(dec_seg[i])
        if seg == 1:
            if in_tid == vocab.bar_id:
                cur_bar += 1
                cur_pos = -1
            elif in_tid in vocab.pos_ids:
                cur_pos = int(vocab.id_to_token[in_tid][4:])

        lbl_tid = int(out[i])
        if lbl_tid == IGNORE_INDEX or seg == 0:
            continue
        if lbl_tid == vocab.bar_id or lbl_tid == vocab.eos_id:
            continue
        if cur_bar < 0:
            continue

        if lbl_tid in vocab.struct_ids:
            lo = (start_bar + cur_bar) * 96
            if any(a < lo + 96 and b > lo for a, b in invalid_ticks):
                out[i] = IGNORE_INDEX
        elif lbl_tid in vocab.pos_ids:
            next_pos = int(vocab.id_to_token[lbl_tid][4:])
            abs_tk = (start_bar + cur_bar) * 96 + next_pos
            if _in_invalid(abs_tk):
                out[i] = IGNORE_INDEX
        elif cur_pos >= 0:
            abs_tk = (start_bar + cur_bar) * 96 + cur_pos
            if _in_invalid(abs_tk):
                out[i] = IGNORE_INDEX
    return out


def _parse_bar_placement_info(
    seg: np.ndarray,
    vocab: WindowVocab,
    carry_in: CarryState,
) -> dict[str, Any]:
    """Parse per-pos taps, arctaps, closed in-bar holds/arcs, and compact signature for one bar."""
    pos_start = vocab.token_to_id["POS_0"]
    pos_end = pos_start + 96
    arctap_id = vocab.token_to_id["ARCTAP"]
    tap_map = {vocab.token_to_id[f"TAP_{l}"]: l for l in (1, 2, 3, 4)}
    hold_s_map = vocab.hold_start_map
    hold_e_map = vocab.hold_end_map
    arc_s_map = vocab.arc_start_map
    arc_m_map = vocab.arc_move_map
    arc_e_map = vocab.arc_end_map
    nx = vocab.tokenizer.cfg.num_x_bins
    ny = vocab.tokenizer.cfg.num_y_bins
    x_map = {vocab.token_to_id[f"X_{i}"]: i for i in range(nx)}
    y_map = {vocab.token_to_id[f"Y_{i}"]: i for i in range(ny)}

    taps: dict[int, list[tuple[int, int]]] = defaultdict(list)          # pos -> [(rel_idx, lane)]
    arctaps: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)  # pos -> [(x_idx, y_idx, x_bin, y_bin)]
    hold_starts_by_pos: dict[int, list[int]] = defaultdict(list)        # pos -> [lane]
    arc_starts_by_pos: dict[int, list[int]] = defaultdict(list)         # pos -> [color]
    active_holds_at_pos: dict[int, set[int]] = defaultdict(set)
    sig: set[tuple[Any, ...]] = set()

    cur_holds: set[int] = set(carry_in.active_holds)
    open_inbar_hold: dict[int, tuple[int, int]] = {}  # lane -> (start_pos, start_idx)
    closed_holds: list[tuple[int, int, int, int, int]] = []  # (start_pos, end_pos, start_idx, end_idx, lane)

    open_inbar_arc: dict[int, dict[str, Any]] = {}
    closed_arcs: list[dict[str, Any]] = []
    carry_hold_lanes = set(carry_in.active_holds)
    carry_arc_colors = {c for c, _, _ in carry_in.active_arcs}

    n = len(seg)
    cur_pos = -1
    i = 0
    while i < n:
        tid = int(seg[i])
        if tid == vocab.bar_id:
            cur_pos = -1
            i += 1
            continue
        if pos_start <= tid < pos_end:
            cur_pos = tid - pos_start
            active_holds_at_pos[cur_pos].update(cur_holds)
            i += 1
            continue
        if cur_pos < 0:
            i += 1
            continue

        if tid in tap_map:
            lane = tap_map[tid]
            taps[cur_pos].append((i, lane))
            sig.add((cur_pos, "TAP", lane))
            i += 1
            continue
        if tid == arctap_id and i + 2 < n:
            xt = int(seg[i + 1])
            yt = int(seg[i + 2])
            if xt in x_map and yt in y_map:
                xb, yb = x_map[xt], y_map[yt]
                arctaps[cur_pos].append((i + 1, i + 2, xb, yb))
                sig.add((cur_pos, "AT", xb // 4))
                i += 3
                continue
        if tid in hold_s_map:
            lane = hold_s_map[tid]
            hold_starts_by_pos[cur_pos].append(lane)
            sig.add((cur_pos, "H", lane))
            if lane not in carry_hold_lanes and lane not in cur_holds:
                open_inbar_hold[lane] = (cur_pos, i)
            cur_holds.add(lane)
            active_holds_at_pos[cur_pos].add(lane)
            i += 1
            continue
        if tid in hold_e_map:
            lane = hold_e_map[tid]
            if lane in open_inbar_hold:
                sp_h, s_idx = open_inbar_hold.pop(lane)
                closed_holds.append((sp_h, cur_pos, s_idx, i, lane))
            cur_holds.discard(lane)
            i += 1
            continue
        if tid in arc_s_map and i + 2 < n:
            c = arc_s_map[tid]
            arc_starts_by_pos[cur_pos].append(c)
            sig.add((cur_pos, "A", c))
            if c not in carry_arc_colors and c not in open_inbar_arc:
                open_inbar_arc[c] = {
                    "start_pos": cur_pos,
                    "start_idx": i,
                    "move_idxs": [],
                    "color": c,
                }
            i += 3
            continue
        if tid in arc_m_map and i + 3 < n:
            c = arc_m_map[tid]
            if c in open_inbar_arc:
                open_inbar_arc[c]["move_idxs"].append(i)
            i += 4
            continue
        if tid in arc_e_map:
            c = arc_e_map[tid]
            if c in open_inbar_arc:
                rec = open_inbar_arc.pop(c)
                rec["end_pos"] = cur_pos
                rec["end_idx"] = i
                closed_arcs.append(rec)
            i += 1
            continue
        i += 1

    return {
        "taps": taps,
        "arctaps": arctaps,
        "hold_starts_by_pos": hold_starts_by_pos,
        "arc_starts_by_pos": arc_starts_by_pos,
        "active_holds_at_pos": active_holds_at_pos,
        "closed_holds": closed_holds,
        "closed_arcs": closed_arcs,
        "open_holds_end": set(cur_holds),
        "open_arcs_end": set(open_inbar_arc.keys()) | carry_arc_colors,
        "sig": sig,
    }


def apply_bar_repeat_history_corrupt(
    dec_in: np.ndarray,
    labels: np.ndarray,
    role_targets: np.ndarray,
    role_legal: np.ndarray,
    other_mask: np.ndarray,
    *,
    prefix_len: int,
    carry_before_bars: Sequence[CarryState],
    vocab: WindowVocab,
    prob: float,
    max_bars: int = 4,
    mirror_ratio: float = 0.15,
    bar_repeat_overload_only: bool = False,
    invalid_target_bars: np.ndarray | None = None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Syntax- & Carry-safe bar-level synthetic repeat history corruption (Phase 3 Layer-2).

    For eligible break-variation bars `b` (where GT `bar b` genuinely departs from `b-1`/`b-2`),
    rewrites spatial placements in `dec_in` of `bar b-1` in-place to mimic `bar b-2` (mostly
    same-direction copy, with `mirror_ratio` mirror copy) while preserving exact sequence length,
    `BAR`/`POS` alignment with `rhythm_plan`/`sustain_plan`, and exact `CarryState` into `bar b`.
    Masks all supervision (`labels`, `role_targets`, `other_mask`) inside the synthetic `bar b-1`
    while keeping `bar b`'s real official break-variation supervision 100% intact.
    """
    if type(bar_repeat_overload_only) != bool or not 0 <= prob <= 1 or not 0 <= mirror_ratio <= 1:
        raise ValueError("Invalid bar repeat options")
    if type(max_bars) != int or max_bars < 0 or not 0 <= prefix_len <= len(dec_in):
        raise ValueError("Invalid bar repeat bounds")
    if dec_in.ndim != 1 or any(a.shape[:1] != dec_in.shape for a in (labels, role_targets, role_legal, other_mask)):
        raise ValueError("Misaligned bar repeat supervision")
    if prob <= 0.0 or max_bars <= 0:
        return dec_in, labels, role_targets, role_legal, other_mask, 0

    target_part = dec_in[prefix_len:]
    rel_bar_starts = np.flatnonzero(target_part == vocab.bar_id)
    n_bars = len(rel_bar_starts)
    if bar_repeat_overload_only and len(carry_before_bars) < n_bars:
        raise ValueError("Missing carry states for overload history")
    if n_bars < 3:
        return dec_in, labels, role_targets, role_legal, other_mask, 0

    bar_starts = rel_bar_starts + int(prefix_len)
    bar_ends = np.empty(n_bars, dtype=np.int64)
    bar_ends[:-1] = bar_starts[1:]
    bar_ends[-1] = len(dec_in)

    parsed = [
        _parse_bar_placement_info(
            dec_in[int(bar_starts[b]) : int(bar_ends[b])],
            vocab,
            carry_before_bars[b] if b < len(carry_before_bars) else CarryState(),
        )
        for b in range(n_bars)
    ]

    tap_lane_to_tid = {l: vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)}
    hold_s_to_tid = {l: vocab.token_to_id[f"HOLD_START_{l}"] for l in (1, 2, 3, 4)}
    hold_e_to_tid = {l: vocab.token_to_id[f"HOLD_END_{l}"] for l in (1, 2, 3, 4)}
    arc_s_to_tid = {c: vocab.token_to_id[f"ARC_START_{c}"] for c in (0, 1)}
    arc_m_to_tid = {c: vocab.token_to_id[f"ARC_MOVE_{c}"] for c in (0, 1)}
    arc_e_to_tid = {c: vocab.token_to_id[f"ARC_END_{c}"] for c in (0, 1)}
    nx = vocab.tokenizer.cfg.num_x_bins
    max_x = nx - 1
    x_bin_to_tid = [vocab.token_to_id[f"X_{i}"] for i in range(nx)]
    y_bin_to_tid = [vocab.token_to_id[f"Y_{i}"] for i in range(vocab.tokenizer.cfg.num_y_bins)]

    def _sig_f1(sa: set, sb: set) -> float:
        den = len(sa) + len(sb)
        return 0.0 if den == 0 else (2.0 * len(sa & sb)) / float(den)

    dec_out = dec_in
    lbl_out = labels
    rtgt_out = role_targets
    rleg_out = role_legal
    oth_out = other_mask
    copied = False
    used_bars: set[int] = set()
    n_corrupted = 0

    if vocab.has_struct_tokens and any(
        end-start < 2 or dec_in[start+1] not in vocab.struct_ids
        for start, end in zip(bar_starts, bar_ends)
    ):
        raise ValueError("Expected BAR followed by STRUCT")
    if invalid_target_bars is not None and invalid_target_bars.shape != (n_bars,):
        raise ValueError("Expected one invalid flag per bar")
    cand_bars = list(range(3 if bar_repeat_overload_only else 2, n_bars))
    rng.shuffle(cand_bars)

    for b in cand_bars:
        if n_corrupted >= max_bars:
            break
        if rng.random() >= prob:
            continue
        if (b in used_bars) or ((b - 1) in used_bars) or ((b - 2) in used_bars):
            continue
        if invalid_target_bars is not None:
            if (
                (b < len(invalid_target_bars) and bool(invalid_target_bars[b]))
                or bool(invalid_target_bars[b - 1])
                or bool(invalid_target_bars[b - 2])
            ):
                continue

        pb2 = parsed[b - 2]
        pb1 = parsed[b - 1]
        pb0 = parsed[b]
        if len(pb0["sig"]) < 2 or len(pb2["sig"]) < 2 or len(pb1["sig"]) < 2:
            continue
        if _sig_f1(pb0["sig"], pb2["sig"]) >= 0.60 or _sig_f1(pb0["sig"], pb1["sig"]) >= 0.60:
            continue

        if bar_repeat_overload_only:
            source = parsed[b-3]
            if b-3 in used_bars or (invalid_target_bars is not None and invalid_target_bars[b-3]):
                continue
            if len(source["sig"]) < 2 or _sig_f1(pb0["sig"], source["sig"]) >= .60:
                continue
            mirror = rng.random() < mirror_ratio
            # Stage both edits atomically. Sustain events never move, including open chains.
            staged = []
            for j in (b-2, b-1):
                dst = parsed[j]
                seg = dec_in[bar_starts[j]:bar_ends[j]].copy()
                aligned = 0
                for pos, taps in dst["taps"].items():
                    ref = source["taps"].get(pos, ())
                    lanes = [5-l if mirror else l for _, l in ref]
                    if len(ref) != len(taps) or set(lanes).intersection(dst["active_holds_at_pos"].get(pos, ())):
                        continue
                    for (offset, _), lane in zip(taps, sorted(lanes)):
                        seg[offset] = tap_lane_to_tid[lane]
                        aligned += 1
                for pos, ats in dst["arctaps"].items():
                    ref = source["arctaps"].get(pos, ())
                    if len(ref) != len(ats):
                        continue
                    for (xi, yi, _, _), (_, _, xb, yb) in zip(ats, reversed(ref) if mirror else ref):
                        seg[xi] = x_bin_to_tid[max_x-xb if mirror else xb]
                        seg[yi] = y_bin_to_tid[yb]
                        aligned += 1
                if 2*aligned < .60*(len(source["sig"])+len(dst["sig"])):
                    break
                if vocab.has_struct_tokens:
                    seg[1] = vocab.struct_loc_ids[1]
                staged.append(seg)
            if len(staged) != 2:
                continue
            if not copied:
                dec_out, lbl_out, rtgt_out, rleg_out, oth_out = (
                    a.copy() for a in (dec_in, labels, role_targets, role_legal, other_mask))
                copied = True
            for j, seg in enumerate(staged, b-2):
                start, end = bar_starts[j], bar_ends[j]
                dec_out[start:end] = seg
                lbl_out[start:end-1] = IGNORE_INDEX
                oth_out[start:end-1] = False
                rtgt_out[start:end] = IGNORE_INDEX
                rleg_out[start:end] = False
            start = bar_starts[b]
            if vocab.has_struct_tokens and lbl_out[start] != IGNORE_INDEX:
                lbl_out[start] = dec_out[start+1] = vocab.struct_new_id
            used_bars.update(range(b-3, b+1))
            n_corrupted += 1
            continue

        s1, e1 = int(bar_starts[b - 1]), int(bar_ends[b - 1])
        seg = dec_out[s1:e1].copy()
        use_mir = bool(mirror_ratio > 0.0 and rng.random() < mirror_ratio)

        n_changed = 0
        n_aligned = 0

        # 1. Rewrite TAP lanes at matching `pos` (collision-safe against same-pos taps & active holds)
        for pos, cur_taps in pb1["taps"].items():
            ref_list = pb2["taps"].get(pos)
            if not ref_list:
                continue
            ref_lanes = [(5 - ln if use_mir else ln) for _, ln in ref_list]
            busy = set(pb1["active_holds_at_pos"].get(pos, ()))
            assigned: list[int] = []
            for k_idx, (rel_i, orig_lane) in enumerate(cur_taps):
                chosen = orig_lane
                if k_idx < len(ref_lanes):
                    cand = ref_lanes[k_idx]
                    if cand not in busy and cand not in assigned:
                        chosen = cand
                if chosen in assigned:
                    chosen = orig_lane
                assigned.append(chosen)
                new_tid = tap_lane_to_tid[chosen]
                if int(seg[rel_i]) != new_tid:
                    seg[rel_i] = new_tid
                    n_changed += 1
                if chosen in ref_lanes:
                    n_aligned += 1

        # 2. Rewrite ARCTAP X/Y at matching `pos`
        for pos, cur_ats in pb1["arctaps"].items():
            ref_ats = pb2["arctaps"].get(pos)
            if not ref_ats:
                continue
            for k_idx, (xi, yi, _, _) in enumerate(cur_ats):
                if k_idx >= len(ref_ats):
                    break
                _, _, r_xb, r_yb = ref_ats[k_idx]
                tgt_xb = (max_x - r_xb) if use_mir else r_xb
                new_x_tid = x_bin_to_tid[tgt_xb]
                new_y_tid = y_bin_to_tid[r_yb]
                if int(seg[xi]) != new_x_tid:
                    seg[xi] = new_x_tid
                    n_changed += 1
                if int(seg[yi]) != new_y_tid:
                    seg[yi] = new_y_tid
                    n_changed += 1
                n_aligned += 1

        # 3. Rewrite single strictly in-bar closed HOLD when bar b-1 has zero carried/unclosed holds
        c_in1 = carry_before_bars[b - 1] if (b - 1) < len(carry_before_bars) else CarryState()
        if not c_in1.active_holds and not pb1["open_holds_end"] and len(pb1["closed_holds"]) == 1:
            sp_h, ep_h, s_idx, e_idx, orig_lane = pb1["closed_holds"][0]
            ref_h = pb2["hold_starts_by_pos"].get(sp_h)
            if ref_h:
                cand_lane = (5 - ref_h[0]) if use_mir else ref_h[0]
                tap_conflict = any(
                    any(ln == cand_lane for _, ln in tlist)
                    for tp, tlist in pb1["taps"].items()
                    if sp_h <= tp <= ep_h
                )
                if not tap_conflict:
                    if cand_lane != orig_lane:
                        seg[s_idx] = hold_s_to_tid[cand_lane]
                        seg[e_idx] = hold_e_to_tid[cand_lane]
                        n_changed += 1
                    n_aligned += 1

        # 4. Rewrite single strictly in-bar closed ARC color when bar b-1 has zero carried/unclosed arcs
        if not c_in1.active_arcs and not pb1["open_arcs_end"] and len(pb1["closed_arcs"]) == 1:
            arc_rec = pb1["closed_arcs"][0]
            ref_ac = pb2["arc_starts_by_pos"].get(arc_rec["start_pos"])
            if ref_ac and len(ref_ac) == 1:
                cand_col = (1 - ref_ac[0]) if use_mir else ref_ac[0]
                if cand_col != arc_rec["color"]:
                    seg[arc_rec["start_idx"]] = arc_s_to_tid[cand_col]
                    for mi in arc_rec["move_idxs"]:
                        seg[mi] = arc_m_to_tid[cand_col]
                    seg[arc_rec["end_idx"]] = arc_e_to_tid[cand_col]
                    n_changed += 1
                n_aligned += 1

        if n_changed < 1 or n_aligned < 2:
            continue

        if not copied:
            dec_out = dec_in.copy()
            lbl_out = labels.copy()
            rtgt_out = role_targets.copy()
            rleg_out = role_legal.copy()
            oth_out = other_mask.copy()
            copied = True

        dec_out[s1:e1] = seg
        # Mask all supervision strictly inside the corrupted bar b-1 (preserve BAR prediction into bar b)
        if e1 - 1 > s1:
            lbl_out[s1 : e1 - 1] = IGNORE_INDEX
            oth_out[s1 : e1 - 1] = False
        rtgt_out[s1:e1] = IGNORE_INDEX
        rleg_out[s1:e1] = False
        used_bars.add(b)
        used_bars.add(b - 1)
        n_corrupted += 1

    return dec_out, lbl_out, rtgt_out, rleg_out, oth_out, n_corrupted


def apply_arc_anti_twitch_weights(
    weights: np.ndarray,
    dec_in: np.ndarray,
    labels: np.ndarray,
    vocab: WindowVocab,
    tick_ms: np.ndarray,
    left_offset_ticks: int,
    *,
    anti_twitch_weight: float = 1.0,
    multi_snap_weight: float = 1.0,
) -> np.ndarray:
    """Downweight ARC_MOVE spans in training labels that violate dd2ce33 high-BPM anti-twitch rules
    or form excessive multi-snap (3rd+ 0ms snap in one chain) staircases.

    Strictly mirror-equivariant (depends only on timing, easing, and snap count, not X/color sign).
    """
    if anti_twitch_weight >= 1.0 and multi_snap_weight >= 1.0:
        return weights
    out = weights.copy()
    pos_start = vocab.token_to_id["POS_0"]
    pos_end = pos_start + 96
    ease_s_id = vocab.token_to_id.get("EASE_s", -1)
    arc_s_map = vocab.arc_start_map
    arc_m_map = vocab.arc_move_map
    arc_e_map = vocab.arc_end_map
    n = len(labels)
    n_ms = len(tick_ms)

    def _ms_at(bar_i: int, pos_i: int) -> float:
        idx = left_offset_ticks + bar_i * 96 + pos_i
        if idx < 0:
            idx = 0
        elif idx >= n_ms:
            idx = n_ms - 1
        return float(tick_ms[idx])

    cur_bar = -1
    cur_pos = -1
    # Per-color active chain tracking: (last_tick, last_ms, recent_non0_ms_list, chain_s0_count)
    last_tk: dict[int, int] = {}
    last_ms: dict[int, float] = {}
    recent_non0: dict[int, list[float]] = {0: [], 1: []}
    chain_s0: dict[int, int] = {0: 0, 1: 0}

    i = 0
    while i < n:
        lbl = int(labels[i])
        if lbl == vocab.bar_id:
            cur_bar += 1
            cur_pos = -1
            i += 1
            continue
        if pos_start <= lbl < pos_end:
            cur_pos = lbl - pos_start
            i += 1
            continue
        if cur_bar < 0 or cur_pos < 0:
            # Also advance bar/pos from dec_in if labels were masked (e.g. invalid_ticks / bar_repeat)
            in_t = int(dec_in[i])
            if in_t == vocab.bar_id:
                cur_bar += 1
                cur_pos = -1
            elif pos_start <= in_t < pos_end:
                cur_pos = in_t - pos_start
            i += 1
            continue
        if lbl == IGNORE_INDEX:
            in_t = int(dec_in[i])
            if in_t == vocab.bar_id:
                cur_bar += 1
                cur_pos = -1
            elif pos_start <= in_t < pos_end:
                cur_pos = in_t - pos_start
            i += 1
            continue

        abs_tk = cur_bar * 96 + cur_pos
        cur_m = _ms_at(cur_bar, cur_pos)
        if lbl in arc_s_map:
            c = arc_s_map[lbl]
            last_tk[c] = abs_tk
            last_ms[c] = cur_m
            recent_non0[c] = []
            chain_s0[c] = 0
            i += 1
            continue
        if lbl in arc_e_map:
            c = arc_e_map[lbl]
            last_tk.pop(c, None)
            last_ms.pop(c, None)
            recent_non0[c] = []
            chain_s0[c] = 0
            i += 1
            continue
        if lbl in arc_m_map:
            c = arc_m_map[lbl]
            ease_tid = int(labels[i + 1]) if i + 1 < n else -1
            span_end = min(n, i + 4)
            if c in last_tk:
                dt_tk = abs_tk - last_tk[c]
                dt_m = cur_m - last_ms[c]
                if dt_tk == 0:
                    chain_s0[c] += 1
                    if chain_s0[c] >= 3 and multi_snap_weight < 1.0:
                        out[i:span_end] *= float(multi_snap_weight)
                else:
                    rec = [t for t in recent_non0[c] if (cur_m - t) < 500.0 - 1e-6]
                    is_micro = (dt_tk < 6) or (dt_m < 65.0 and ease_tid != ease_s_id) or (len(rec) >= 4)
                    if is_micro and anti_twitch_weight < 1.0:
                        out[i:span_end] *= float(anti_twitch_weight)
                    rec.append(cur_m)
                    recent_non0[c] = rec
            last_tk[c] = abs_tk
            last_ms[c] = cur_m
            i = span_end
            continue
        i += 1
    return out


def _check_weight(value, name):
    if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive: {value!r}")


def free_point_runs(tokens, vocab, active=None, gap=7):
    """Yield runs of (label offset, X token or None, true sky) on the target grid."""
    if tokens.ndim != 1 or type(gap) is not int or gap < 1:
        raise ValueError("Expected 1D tokens and positive integer gap")
    if active is not None and (active.ndim != 1 or active.dtype != np.bool_):
        raise ValueError("Expected 1D boolean sustain mask indexed by tick")
    pos = vocab.token_to_id["POS_0"]
    taps = {vocab.token_to_id[f"TAP_{i}"] for i in range(1, 5)}
    at = vocab.token_to_id["ARCTAP"]
    ys = {vocab.token_to_id[f"Y_{i}"]: vocab.tokenizer.dequantize_y(i)
          for i in range(vocab.tokenizer.cfg.num_y_bins)}
    xs = {vocab.token_to_id[f"X_{i}"] for i in range(vocab.tokenizer.cfg.num_x_bins)}
    bar = tick = -1
    points = {}
    for i, tid in enumerate(tokens.tolist()):
        if tid == vocab.bar_id:
            bar += 1
            tick = -1
        elif pos <= tid < pos + 96 and bar >= 0:
            tick = bar * 96 + tid - pos
        elif tick >= 0 and (tid in taps or tid == at):
            points.setdefault(tick, []).append(i)
    run = []
    prev = -gap-1
    for tick, indices in points.items():
        if active is not None and tick >= len(active):
            raise ValueError(f"Sustain mask ends before tick {tick}")
        blocked = len(indices) != 1 or (active is not None and active[tick])
        if run and (blocked or tick-prev > gap):
            yield run
            run = []
        if blocked:
            continue
        i = indices[0]
        prev = tick
        if tokens[i] == at:
            if i+2 >= len(tokens) or tokens[i+1] not in xs or tokens[i+2] not in ys:
                raise ValueError(f"Malformed ARCTAP at {i}")
            run.append((i, tokens[i+1], ys[tokens[i+2]] > .25))
        else:
            run.append((i, None, False))
    if run:
        yield run


def mixed_runs(tokens, vocab, active):
    for run in free_point_runs(tokens, vocab, active):
        if 0 < sum(p[2] for p in run) < len(run):
            yield run


def apply_interaction_token_weights(weights, labels, vocab, active_sustain_mask=None, *,
                                    short_sg_weight=1., long_sg_weight=1., struct_loss_weight=1.,
                                    clean_tokens=None):
    if weights.shape != labels.shape or labels.ndim != 1 or weights.dtype.kind != "f":
        raise ValueError("Expected aligned 1D floating weights and labels")
    for w in (short_sg_weight, long_sg_weight, struct_loss_weight):
        _check_weight(w, "interaction weight")
    out = weights.copy()
    if vocab.has_struct_tokens and struct_loss_weight != 1:
        out[np.isin(labels, list(vocab.struct_ids))] *= struct_loss_weight
    tokens = labels if clean_tokens is None else clean_tokens
    if tokens.shape != labels.shape:
        raise ValueError("Clean targets must align with labels")
    for run in mixed_runs(tokens, vocab, active_sustain_mask):
        if 3 <= len(run) <= 9:
            factor = short_sg_weight
        elif len(run) >= 16:
            factor = long_sg_weight
        else:
            continue
        for j, (i, x, _) in enumerate(run):
            if x is not None:
                out[i:i+3] *= factor
            elif (j and run[j-1][2]) or (j+1 < len(run) and run[j+1][2]):
                out[i] *= factor
    out[labels == IGNORE_INDEX] = weights[labels == IGNORE_INDEX]
    return out


def compute_whole_song_sample_weights(
    dataset: "ArcaeaWholeSongDataset",
    constant_weights: Sequence[dict[str, float]] | None = None,
    max_song_weight_ratio: float = 3.0,
    bpm_weights: Sequence[dict[str, float]] | None = None,
    complexity_weights: dict[str, float] | None = None,
) -> list[float]:
    """Compute per-chart sampling weights for whole-song training with BPM, pattern complexity,
    and per-song exposure caps."""
    _check_weight(max_song_weight_ratio, "max_song_weight_ratio")
    hits = {"rich_short_sg": 0, "rich_long_sg": 0}
    allowed = {"staggered", "double_hold_or_mixed", "out_of_bounds_arc", "rich_sky_x", *hits}
    for k, value in (complexity_weights or {}).items():
        if k not in allowed:
            raise ValueError(f"Unknown complexity key {k}")
        _check_weight(value, k)
    dataset.sg_hits = hits
    raw: list[float] = []
    vocab = dataset.vocab
    x_out_tids = {
        vocab.token_to_id[f"X_{i}"]
        for i in range(vocab.tokenizer.cfg.num_x_bins)
        if vocab.tokenizer.dequantize_x(i) < -0.01 or vocab.tokenizer.dequantize_x(i) > 1.01
    }
    x_3pt_tids = {vocab.token_to_id[f"X_{vocab.tokenizer.quantize_x(v)}"] for v in (0.0, 0.5, 1.0)}
    at_id = vocab.token_to_id["ARCTAP"]

    w_stag = float(complexity_weights.get("staggered", 1.0)) if complexity_weights else 1.0
    w_hold_mix = float(complexity_weights.get("double_hold_or_mixed", 1.0)) if complexity_weights else 1.0
    w_out_arc = float(complexity_weights.get("out_of_bounds_arc", 1.0)) if complexity_weights else 1.0
    w_rich_sky = float(complexity_weights.get("rich_sky_x", 1.0)) if complexity_weights else 1.0

    for idx, ch in enumerate(dataset.charts):
        c = float(ch.chart_constant)
        w = 1.0
        if constant_weights:
            for rule in constant_weights:
                lo = float(rule.get("min", -1e9))
                hi = float(rule.get("max", 1e9))
                if lo - 1e-6 <= c <= hi + 1e-6:
                    w = float(rule["weight"])
                    break
        if bpm_weights:
            bpm = float(ch.bpm_base)
            for rule in bpm_weights:
                lo_b = float(rule.get("min", -1e9))
                hi_b = float(rule.get("max", 1e9))
                min_c = float(rule.get("min_constant", -1e9))
                if lo_b - 1e-6 <= bpm <= hi_b + 1e-6 and c >= min_c - 1e-6:
                    w *= float(rule["weight"])
                    break
        if complexity_weights and c >= 9.0 - 1e-6:
            mult = 1.0
            plan = dataset.sustain_plans[idx]
            v = plan.window(0, plan.num_ticks)
            if w_hold_mix > 1.0 and ((v.A_hold >= 2).any() or ((v.A_arc >= 1) & (v.A_hold >= 1)).any()):
                mult = max(mult, w_hold_mix)
            if w_stag > 1.0:
                by_s: dict[int, list[int]] = {}
                for e in plan.events:
                    by_s.setdefault(e.start_tick, []).append(e.end_tick)
                if any(len(ends) >= 2 and len(set(ends)) >= 2 for ends in by_s.values()):
                    mult = max(mult, w_stag)
            if (w_out_arc > 1.0 or w_rich_sky > 1.0) and ch.bar_slices:
                has_out = False
                sky_tot = 0
                sky_non3 = 0
                for sl in ch.bar_slices:
                    for j, tid in enumerate(sl):
                        t = int(tid)
                        if t in x_out_tids:
                            has_out = True
                        if t == at_id and j + 1 < len(sl):
                            sky_tot += 1
                            if int(sl[j + 1]) not in x_3pt_tids:
                                sky_non3 += 1
                if has_out and w_out_arc > 1.0:
                    mult = max(mult, w_out_arc)
                if sky_tot >= 16 and (sky_non3 / float(sky_tot)) >= 0.30 and w_rich_sky > 1.0:
                    mult = max(mult, w_rich_sky)
            if hits.keys() & complexity_weights.keys():
                runs = list(mixed_runs(np.concatenate(ch.bar_slices), vocab, (v.A_arc != 0) | (v.A_hold != 0)))
                short = sum(3 <= len(r) <= 9 for r in runs)
                long = [r for r in runs if len(r) >= 16]
                if short >= 8 or 10 * short >= len(ch.bar_slices):
                    hits["rich_short_sg"] += 1
                    w *= complexity_weights.get("rich_short_sg", 1.)
                if len(long) >= 2 or any(len({x for _, x, sky in r if sky}) >= 3 for r in long):
                    hits["rich_long_sg"] += 1
                    w *= complexity_weights.get("rich_long_sg", 1.)
            w *= mult
        raw.append(max(1e-4, w))

    if max_song_weight_ratio > 0 and raw:
        song_totals: dict[str, float] = {}
        for ch, w in zip(dataset.charts, raw, strict=True):
            song_totals[ch.song_id] = song_totals.get(ch.song_id, 0.0) + w
        mean_song_w = sum(song_totals.values()) / max(1, len(song_totals))
        cap = mean_song_w * float(max_song_weight_ratio)
        for idx, ch in enumerate(dataset.charts):
            if song_totals[ch.song_id] > cap:
                raw[idx] *= cap / song_totals[ch.song_id]
    return raw


class ArcaeaWholeSongDataset(Dataset[dict[str, Any]]):
    """Shirabe-1 whole-song + long-crop dataset retaining all multi-finger charts losslessly."""

    def __init__(
        self,
        charts: Sequence[ChartItem],
        vocab: WindowVocab,
        cfg: WholeSongConfig,
        *,
        training: bool = False,
        aug_cfg: AugmentationConfig | None = None,
        feature_cache_files: int = 128,
        seed: int = 42,
        sustain_dir: Path,
        rhythm_cache_dir: Path | None = None,
        pred_sustain_dir: Path | None = None,
        ram_cache: WholeSongRAMCache | None = None,
        gpu_augment: bool = False,
    ):
        self.charts = list(charts)
        self.vocab = vocab
        self.cfg = cfg
        self.training = training
        self.aug = aug_cfg or AugmentationConfig()
        self.feature_cache_files = feature_cache_files
        self.seed = seed
        self.sustain_dir = Path(sustain_dir)
        self.rhythm_cache_dir = Path(rhythm_cache_dir) if rhythm_cache_dir is not None else None
        self.pred_sustain_dir = Path(pred_sustain_dir) if pred_sustain_dir is not None else None
        self.ram_cache = ram_cache
        self.gpu_augment = bool(gpu_augment)
        self._cache: _TensorLRUCache | None = None
        self._full_ssm_cache: dict[str, AudioSSMResult] = {}

        self.sustain_plans: list[SongSustainPlan] = []
        self.pred_sustain_plans: list[SongSustainPlan | None] = []
        self.channel_maps: list[dict[tuple[str, int, int], tuple[str, int]]] = []
        self.raw_onset_scores: list[np.ndarray | None] = []
        self.plans: list[SongRhythmPlan] = []

        if cfg.enable_struct_tokens != vocab.has_struct_tokens:
            raise ValueError("WholeSongConfig and vocabulary disagree on STRUCT")
        self.struct_labels = []
        for ch in self.charts:
            if cfg.enable_struct_tokens:
                ssm = self.ram_cache.get_ssm(ch.feature_path, ch.num_bars, ch.invalid_ticks) if self.ram_cache else None
                if ssm is None:
                    ac, me, mt = self._get_cache().get(ch.feature_path)
                    ac, me, mt, _, _ = self._slice_span_audio(ac, me, mt, ch.num_bars, 0, ch.num_bars, 0, 0)
                    ssm = compute_audio_ssm(me, ac, audio_valid_from_meta(mt), invalid_intervals=ch.invalid_ticks)
                    self._full_ssm_cache[ch.chart_key] = ssm
                self.struct_labels.append(compute_causal_struct_labels(ch.bar_slices, vocab, ssm.S_p4, ch.invalid_ticks))
            p = SongSustainPlan.load(self.sustain_dir / f"{ch.chart_key}.plan.json")
            if cfg.sustain_arc_only:
                p = p.arc_only()
            labels_json = json.loads((self.sustain_dir / f"{ch.chart_key}.labels.json").read_text(encoding="utf8"))
            self.sustain_plans.append(p)
            if self.pred_sustain_dir is not None:
                pp_path = self.pred_sustain_dir / f"{ch.chart_key}.plan.json"
                if not pp_path.is_file():
                    raise FileNotFoundError(f"Missing cached predicted sustain plan for P3: {pp_path}")
                pred_p = SongSustainPlan.load(pp_path)
                if cfg.sustain_arc_only:
                    pred_p = pred_p.arc_only()
                self.pred_sustain_plans.append(pred_p)
            else:
                self.pred_sustain_plans.append(None)
            self.channel_maps.append(build_sustain_channel_map(p, labels_json))

            raw_sc = None
            if self.rhythm_cache_dir is not None:
                rc_path = self.rhythm_cache_dir / f"{ch.chart_key}.npz"
                if rc_path.is_file():
                    with np.load(rc_path, allow_pickle=False) as rdata:
                        raw_sc = rdata["aligned"][:, 0].astype(np.float32, copy=True)
            self.raw_onset_scores.append(raw_sc)

            rp = SongRhythmPlan.oracle(ch, vocab, soft_hints=cfg.enable_soft_hints).with_sustains(p)
            self.plans.append(rp)

    def _get_cache(self) -> _TensorLRUCache | WholeSongRAMCache:
        if self.ram_cache is not None:
            return self.ram_cache
        if self._cache is None:
            self._cache = _TensorLRUCache(max_files=self.feature_cache_files)
        return self._cache

    def __len__(self) -> int:
        return len(self.charts)

    def _apply_audio_augment(
        self,
        acoustic: np.ndarray,
        mert: np.ndarray,
        meta: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        in_audio = meta[:, 6] > 0.5
        if self.aug.audio_noise_std > 0.0:
            acoustic = acoustic + rng.normal(0.0, self.aug.audio_noise_std, size=acoustic.shape).astype(np.float32)
            mert = mert + rng.normal(0.0, self.aug.audio_noise_std, size=mert.shape).astype(np.float32)

        if self.aug.feature_drop_prob > 0.0:
            a_keep = rng.random(acoustic.shape[1]) >= self.aug.feature_drop_prob
            m_keep = rng.random(mert.shape[1]) >= self.aug.feature_drop_prob
            acoustic[:, ~a_keep] = 0.0
            mert[:, ~m_keep] = 0.0

        if self.aug.time_mask_num > 0 and self.aug.time_mask_max_frames > 0:
            t_mert = mert.shape[0]
            for _ in range(self.aug.time_mask_num):
                width_m = int(rng.integers(1, self.aug.time_mask_max_frames + 1))
                start_m = int(rng.integers(0, max(1, t_mert - width_m)))
                mert[start_m : start_m + width_m] = 0.0
                acoustic[2 * start_m : 2 * (start_m + width_m)] = 0.0

        acoustic[~in_audio] = 0.0
        in_audio_mert = in_audio[0::2] | in_audio[1::2]
        mert[~in_audio_mert] = 0.0
        return acoustic, mert

    def _slice_span_audio(
        self,
        acoustic_full: np.ndarray,
        mert_full: np.ndarray,
        meta_full: np.ndarray,
        chart_num_bars: int,
        start_bar: int,
        target_bars: int,
        ctx_left: int,
        ctx_right: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_fpb = self.cfg.acoustic_frames_per_bar
        m_fpb = self.cfg.mert_frames_per_bar
        e_fpb = self.cfg.enc_frames_per_bar
        total_bars = ctx_left + target_bars + ctx_right
        out_dtype = acoustic_full.dtype if self.gpu_augment else np.float32

        max_avail = min(
            chart_num_bars,
            acoustic_full.shape[0] // a_fpb,
            mert_full.shape[0] // m_fpb,
            meta_full.shape[0] // a_fpb,
        )
        lo_bar = start_bar - ctx_left
        hi_bar = lo_bar + total_bars
        # Zero-loop contiguous fast path when span lies completely within available audio
        if 0 <= lo_bar and hi_bar <= max_avail:
            ac_slice = acoustic_full[lo_bar * a_fpb : hi_bar * a_fpb]
            me_slice = mert_full[lo_bar * m_fpb : hi_bar * m_fpb]
            mt_slice = meta_full[lo_bar * a_fpb : hi_bar * a_fpb]
            acoustic = ac_slice if ac_slice.dtype == out_dtype else ac_slice.astype(out_dtype, copy=False)
            mert = me_slice if me_slice.dtype == out_dtype else me_slice.astype(out_dtype, copy=False)
            meta = mt_slice.astype(np.float32, copy=False)
            bar_regions = np.full(total_bars, REGION_TARGET, dtype=np.int64)
            if ctx_left > 0:
                bar_regions[:ctx_left] = REGION_LEFT_CTX
            if ctx_right > 0:
                bar_regions[ctx_left + target_bars :] = REGION_RIGHT_CTX
            enc_pad = np.zeros(total_bars * e_fpb, dtype=bool)
            return acoustic, mert, meta, np.repeat(bar_regions, e_fpb), enc_pad

        acoustic = np.zeros((total_bars * a_fpb, ACOUSTIC_DIM), dtype=out_dtype)
        mert = np.zeros((total_bars * m_fpb, MERT_DIM), dtype=out_dtype)
        meta = np.zeros((total_bars * a_fpb, META_DIM), dtype=np.float32)
        bar_regions = np.full(total_bars, REGION_PAD, dtype=np.int64)
        bar_valid = np.zeros(total_bars, dtype=bool)

        for k in range(total_bars):
            abs_b = lo_bar + k
            if 0 <= abs_b < max_avail:
                acoustic[k * a_fpb : (k + 1) * a_fpb] = acoustic_full[abs_b * a_fpb : (abs_b + 1) * a_fpb]
                mert[k * m_fpb : (k + 1) * m_fpb] = mert_full[abs_b * m_fpb : (abs_b + 1) * m_fpb]
                meta[k * a_fpb : (k + 1) * a_fpb] = meta_full[abs_b * a_fpb : (abs_b + 1) * a_fpb]
                bar_valid[k] = True
                if k < ctx_left:
                    bar_regions[k] = REGION_LEFT_CTX
                elif k < ctx_left + target_bars:
                    bar_regions[k] = REGION_TARGET
                else:
                    bar_regions[k] = REGION_RIGHT_CTX

        return acoustic, mert, meta, np.repeat(bar_regions, e_fpb), np.repeat(~bar_valid, e_fpb)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.training else self.seed + idx
        return self.get_seeded(idx, seed)

    def get_seeded(self, idx: int, seed: int) -> dict[str, Any]:
        chart = self.charts[idx]
        rng = np.random.default_rng(seed)

        use_mirror = (
            self.training
            and self.aug.mirror_prob > 0.0
            and chart.mirror_bar_slices is not None
            and chart.mirror_carry_before_bar is not None
            and rng.random() < self.aug.mirror_prob
        )
        bar_slices = chart.mirror_bar_slices if use_mirror else chart.bar_slices
        carry_list = chart.mirror_carry_before_bar if use_mirror else chart.carry_before_bar
        assert bar_slices is not None and carry_list is not None

        # Choose full song (70%) vs random 48-112b contiguous crop (30%) during training
        is_crop = (
            self.training
            and chart.num_bars > self.cfg.crop_min_bars
            and rng.random() >= self.cfg.full_song_prob
        )
        if is_crop:
            hi_len = min(self.cfg.crop_max_bars, self.cfg.max_bars, chart.num_bars)
            lo_len = min(self.cfg.crop_min_bars, hi_len)
            crop_bars = int(rng.integers(lo_len, hi_len + 1))
            max_start = max(0, chart.num_bars - crop_bars)
            start_bar = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            end_bar = min(chart.num_bars, start_bar + crop_bars)
            ctx_left = min(self.cfg.crop_ctx_left_bars, start_bar)
            ctx_right = min(self.cfg.crop_ctx_right_bars, chart.num_bars - end_bar)
        else:
            ctx_left = 0
            ctx_right = 0
            if chart.num_bars <= self.cfg.max_bars:
                start_bar = 0
                end_bar = chart.num_bars
            else:
                if self.training and rng.random() < 0.5:
                    start_bar = int(rng.integers(0, chart.num_bars - self.cfg.max_bars + 1))
                    ctx_left = min(self.cfg.crop_ctx_left_bars, start_bar)
                else:
                    start_bar = 0
                end_bar = min(chart.num_bars, start_bar + self.cfg.max_bars)
                ctx_right = min(self.cfg.crop_ctx_right_bars, chart.num_bars - end_bar) if start_bar > 0 else 0

        # Ensure complete bar sequence fits inside max_dec_len (+1 for shifted labels)
        carry_state = carry_list[start_bar]
        dummy_prefix = build_prefix_tokens(self.vocab, chart.const_tid, chart.bpm_base, [], carry_state)
        max_target_toks = self.cfg.max_dec_len + 1 - len(dummy_prefix) - 1  # reserve 1 for EOS
        bar_lens = [len(bar_slices[b]) + int(self.cfg.enable_struct_tokens) for b in range(start_bar, end_bar)]
        cum = 0
        fit_bars = 0
        for bl in bar_lens:
            if cum + bl > max_target_toks:
                break
            cum += bl
            fit_bars += 1
        if fit_bars <= 0:
            raise ValueError(
                f"Single bar at {chart.chart_key}[{start_bar}] exceeds max_dec_len={self.cfg.max_dec_len}"
            )
        end_bar = start_bar + fit_bars
        target_bars = end_bar - start_bar
        while ctx_left + target_bars + ctx_right > self.cfg.max_bars and (ctx_left > 0 or ctx_right > 0):
            if ctx_right >= ctx_left and ctx_right > 0:
                ctx_right -= 1
            elif ctx_left > 0:
                ctx_left -= 1

        acoustic_full, mert_full, meta_full = self._get_cache().get(chart.feature_path)
        ac_clean, me_clean, mt_clean, enc_region_ids, enc_padding_mask = self._slice_span_audio(
            acoustic_full, mert_full, meta_full, chart.num_bars, start_bar, target_bars, ctx_left, ctx_right
        )

        # Compute or look up Audio-SSM strictly from clean audio, shifting invalid_ticks to local audio bars
        audio_start_bar = start_bar - ctx_left
        total_audio_bars = ctx_left + target_bars + ctx_right
        shifted_invalid: list[tuple[int, int]] = []
        lo_tk = audio_start_bar * 96
        hi_tk = (audio_start_bar + total_audio_bars) * 96
        for a, b in chart.invalid_ticks:
            ca = max(lo_tk, a) - lo_tk
            cb = min(hi_tk, b) - lo_tk
            if cb > ca:
                shifted_invalid.append((ca, cb))

        is_exact_full = (audio_start_bar == 0) and (total_audio_bars == chart.num_bars)
        cached_ram_ssm = (
            self.ram_cache.get_ssm(chart.feature_path, chart.num_bars, chart.invalid_ticks)
            if (is_exact_full and self.ram_cache is not None)
            else None
        )
        if cached_ram_ssm is not None:
            ssm = cached_ram_ssm
        elif is_exact_full and chart.chart_key in self._full_ssm_cache:
            ssm = self._full_ssm_cache[chart.chart_key]
        else:
            ssm = compute_audio_ssm(
                me_clean.astype(np.float32, copy=False),
                ac_clean.astype(np.float32, copy=False),
                audio_valid_from_meta(mt_clean),
                invalid_intervals=shifted_invalid,
            )
            if is_exact_full:
                self._full_ssm_cache[chart.chart_key] = ssm

        target_bar_mask = (enc_region_ids[:: self.cfg.enc_frames_per_bar]) == REGION_TARGET
        t_idx = np.flatnonzero(target_bar_mask)
        if len(t_idx) > 0:
            chunks = [mt_clean[b * 96 : (b + 1) * 96, 0] for b in t_idx]
            log_vals = np.concatenate(chunks, axis=0)
            win_bpm = float(150.0 * math.exp(float(np.median(log_vals)))) if np.isfinite(log_vals).all() else float(chart.bpm_base)
        else:
            win_bpm = float(chart.bpm_base)

        if self.training and not self.gpu_augment:
            acoustic, mert = self._apply_audio_augment(
                ac_clean.astype(np.float32, copy=True),
                me_clean.astype(np.float32, copy=True),
                mt_clean,
                rng,
            )
        else:
            acoustic, mert = ac_clean, me_clean

        prefix = build_prefix_tokens(self.vocab, chart.const_tid, win_bpm, [], carry_state)
        target_tokens = []
        for b in range(start_bar, end_bar):
            bar = bar_slices[b]
            if self.cfg.enable_struct_tokens:
                target_tokens.extend((self.vocab.bar_id, self.struct_labels[idx][b]))
                bar = bar[1:]
            target_tokens.extend(map(int, bar))
        target_tokens.append(self.vocab.eos_id)
        full_seq = prefix + target_tokens
        prefix_len = len(prefix)
        seq_len = len(full_seq) - 1

        dec_in_clean = np.asarray(full_seq[:-1], dtype=np.int64)
        labels = np.asarray(full_seq[1:], dtype=np.int64)
        labels[: prefix_len - 1] = IGNORE_INDEX
        dec_seg = np.zeros(seq_len, dtype=np.int64)
        dec_seg[prefix_len - 1 :] = 1

        if chart.invalid_ticks:
            labels = mask_invalid_tick_labels(dec_in_clean, dec_seg, labels, self.vocab, start_bar, chart.invalid_ticks)

        sp = self.sustain_plans[idx]
        r_tgt, r_legal = compute_role_targets(
            dec_in_clean, dec_seg, self.vocab, start_bar, sp, self.channel_maps[idx], mirrored=use_mirror
        )
        if chart.invalid_ticks:
            r_tgt = mask_invalid_tick_labels(dec_in_clean, dec_seg, r_tgt, self.vocab, start_bar, chart.invalid_ticks)
            r_legal[r_tgt == IGNORE_INDEX] = False
        other_mask = compute_other_onset_mask(
            labels, self.vocab, start_bar, self.channel_maps[idx], mirrored=use_mirror
        )

        dec_in = dec_in_clean
        n_repeated = 0
        if self.training and self.cfg.bar_repeat_corrupt_prob > 0.0:
            inv_tgt_bars = ssm.invalid_source_bars[ctx_left : ctx_left + target_bars]
            dec_in, labels, r_tgt, r_legal, other_mask, n_repeated = apply_bar_repeat_history_corrupt(
                dec_in,
                labels,
                r_tgt,
                r_legal,
                other_mask,
                prefix_len=prefix_len,
                carry_before_bars=carry_list[start_bar:end_bar],
                vocab=self.vocab,
                bar_repeat_overload_only=self.cfg.bar_repeat_overload_only,
                prob=self.cfg.bar_repeat_corrupt_prob,
                max_bars=self.cfg.bar_repeat_max_bars,
                mirror_ratio=self.cfg.bar_repeat_mirror_ratio,
                invalid_target_bars=inv_tgt_bars,
                rng=rng,
            )

        is_final = end_bar >= chart.num_bars
        view = self.plans[idx].window(start_bar, target_bars, ctx_left, ctx_right)
        extra = view.features(is_final)
        extra["window_mode"] = 0 if is_crop else 1

        arc_chain_w = compute_arc_chain_weights(labels, self.vocab, alpha=self.cfg.arc_chain_alpha)
        if self.training and (self.cfg.anti_twitch_weight < 1.0 or self.cfg.multi_snap_weight < 1.0):
            arc_chain_w = apply_arc_anti_twitch_weights(
                arc_chain_w,
                dec_in,
                labels,
                self.vocab,
                extra["tick_ms"],
                ctx_left * 96,
                anti_twitch_weight=self.cfg.anti_twitch_weight,
                multi_snap_weight=self.cfg.multi_snap_weight,
            )

        if (self.training and self.cfg.input_corrupt_prob > 0.0
                and not (n_repeated and self.cfg.bar_repeat_overload_only)):
            corrupted_target = _corrupt_history_tokens(
                dec_in[prefix_len:].tolist(), self.vocab, self.cfg.input_corrupt_prob, rng
            )
            dec_in = dec_in.copy()
            dec_in[prefix_len:] = np.asarray(corrupted_target, dtype=np.int64)

        lag1_extra: dict[str, np.ndarray] = {}
        if self.cfg.compute_lag1_targets:
            from .x_calibration import build_lag1_same_copy_targets

            lag1_extra = build_lag1_same_copy_targets(
                dec_in,
                dec_seg,
                labels,
                self.vocab,
                s1_sharp=ssm.S1_sharp,
                left_offset_bars=ctx_left,
                invalid_source_bars=ssm.invalid_source_bars,
                lo_aud_sharp_thresh=self.cfg.lag1_lo_aud_sharp_thresh,
                hi_rhy_f1_thresh=self.cfg.lag1_hi_rhy_f1_thresh,
                sky_x_band_bins=self.cfg.lag1_sky_x_band_bins,
                skip_center_x=self.cfg.lag1_skip_center_x,
            )

        subbar_extra: dict[str, np.ndarray] = {}
        if self.cfg.compute_subbar_loop_targets:
            from .x_calibration import build_subbar_loop_targets

            subbar_extra = build_subbar_loop_targets(
                dec_in,
                dec_seg,
                labels,
                self.vocab,
                max_gap_ticks=self.cfg.subbar_loop_max_gap_ticks,
                arc_x_band_bins=self.cfg.subbar_loop_arc_x_band_bins,
                arc_min_move_bins=self.cfg.subbar_loop_arc_min_move_bins,
            )

        if self.cfg.compute_fast_single or any(w != 1 for w in (
            self.cfg.short_sg_weight, self.cfg.long_sg_weight, self.cfg.struct_loss_weight
        )):
            from .x_calibration import build_arctap_fast_single_mask
            view = sp.window(start_bar * 96, end_bar * 96)
            active = (view.A_hold != 0) | (view.A_arc != 0)
            clean = np.asarray(full_seq[1:], dtype=np.int64)
            clean[:prefix_len-1] = IGNORE_INDEX
            arc_chain_w = apply_interaction_token_weights(
                arc_chain_w, labels, self.vocab, active, clean_tokens=clean,
                short_sg_weight=self.cfg.short_sg_weight, long_sg_weight=self.cfg.long_sg_weight,
                struct_loss_weight=self.cfg.struct_loss_weight)
            if self.cfg.compute_fast_single:
                subbar_extra["arctap_fast_single_mask"] = build_arctap_fast_single_mask(
                    dec_in_clean, dec_seg, labels, self.vocab, active_sustain_mask=active)

        sfeat = sp.window_features(
            start_bar, target_bars, ctx_left, ctx_right, raw_onset_scores=self.raw_onset_scores[idx]
        )
        if self.training:
            pred_sp = self.pred_sustain_plans[idx]
            if (
                pred_sp is not None
                and (ctx_left > 0 or ctx_right > 0)
                and self.cfg.p3_ctx_pred_prob > 0.0
                and rng.random() < self.cfg.p3_ctx_pred_prob
            ):
                pred_feat = pred_sp.window_features(
                    start_bar, target_bars, ctx_left, ctx_right, raw_onset_scores=self.raw_onset_scores[idx]
                )
                left_t = ctx_left * 96
                right_s = (ctx_left + target_bars) * 96
                if left_t > 0:
                    sfeat[:left_t] = pred_feat[:left_t]
                    pred_hl = ((pred_feat[:left_t, 0] + pred_feat[:left_t, 3]) > 0) | (pred_feat[:left_t, 7] > 0)
                    extra["rhythm_plan"][:left_t, 0] = pred_hl.astype(np.float32) * pred_feat[:left_t, 6]
                if right_s < len(sfeat):
                    sfeat[right_s:] = pred_feat[right_s:]
                    pred_hr = ((pred_feat[right_s:, 0] + pred_feat[right_s:, 3]) > 0) | (pred_feat[right_s:, 7] > 0)
                    extra["rhythm_plan"][right_s:, 0] = pred_hr.astype(np.float32) * pred_feat[right_s:, 6]

            valid_ch = sfeat[:, 6] > 0.5
            if self.cfg.p3_raw_onset_drop_prob > 0.0 and rng.random() < self.cfg.p3_raw_onset_drop_prob:
                sfeat[:, 8] = 0.0
            else:
                if self.cfg.p3_raw_onset_noise_std > 0.0:
                    noise = rng.normal(0.0, self.cfg.p3_raw_onset_noise_std, size=len(sfeat)).astype(np.float32)
                    sfeat[valid_ch, 8] = np.clip(sfeat[valid_ch, 8] + noise[valid_ch], 0.0, 1.0)
                if self.cfg.p3_raw_onset_fp_prob > 0.0:
                    non_on = valid_ch & (sfeat[:, 7] < 0.5) & ((sfeat[:, 0] + sfeat[:, 3]) < 0.5)
                    fp_m = non_on & (rng.random(len(sfeat)) < self.cfg.p3_raw_onset_fp_prob)
                    if fp_m.any():
                        sfeat[fp_m, 8] = rng.uniform(0.50, 0.90, size=int(fp_m.sum())).astype(np.float32)
                    true_o = valid_ch & (sfeat[:, 7] > 0.5)
                    fn_m = true_o & (rng.random(len(sfeat)) < self.cfg.p3_raw_onset_fp_prob)
                    if fn_m.any():
                        sfeat[fn_m, 8] = rng.uniform(0.10, 0.35, size=int(fn_m.sum())).astype(np.float32)

        ssm_3ch = np.stack((ssm.S1_src, ssm.S_lead4_src, ssm.S_trail4_src), axis=-1).astype(np.float32)
        s_max_src = np.maximum(ssm.S1_src, ssm.S_p4_src).astype(np.float32)

        return {
            **extra,
            **lag1_extra,
            **subbar_extra,
            "sustain_plan": sfeat,
            "arc_chain_weight": arc_chain_w,
            "role_targets": r_tgt,
            "role_legal_mask": r_legal,
            "other_onset_mask": other_mask,
            "left_offset_ticks": np.int64(ctx_left * 96),
            "bar_offset": np.int64(start_bar),
            "total_song_bars": np.int64(chart.num_bars),
            "bar_macro_summary": ssm.bar_macro_summary.astype(np.float32),
            "s1_sharp": ssm.S1_sharp.astype(np.float32),
            "sp4_sharp": ssm.S_p4_sharp.astype(np.float32),
            "ssm_3ch": ssm_3ch,
            "s_max_src": s_max_src,
            "acoustic": acoustic,
            "mert": mert,
            "meta": mt_clean,
            "enc_region_ids": enc_region_ids,
            "enc_padding_mask": enc_padding_mask,
            "dec_input_ids": dec_in,
            "dec_segment_ids": dec_seg,
            "labels": labels,
            "const_id": chart.const_tid,
        }


def collate_whole_song_batch(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    """Collate variable-bar & variable-token whole-song samples (zero-copy fast path for B=1)."""
    for item in batch:
        if "arctap_fast_single_mask" in item:
            mask = item["arctap_fast_single_mask"]
            if mask.dtype != np.bool_ or mask.shape != item["labels"].shape:
                raise ValueError("Expected boolean fast mask aligned with labels")
    bsz = len(batch)
    if bsz == 1:
        item = batch[0]
        L = len(item["dec_input_ids"])
        out = {
            "acoustic": torch.from_numpy(item["acoustic"]).unsqueeze(0),
            "mert": torch.from_numpy(item["mert"]).unsqueeze(0),
            "meta": torch.from_numpy(item["meta"]).unsqueeze(0),
            "enc_region_ids": torch.from_numpy(item["enc_region_ids"]).unsqueeze(0),
            "enc_padding_mask": torch.from_numpy(item["enc_padding_mask"]).unsqueeze(0),
            "rhythm_plan": torch.from_numpy(item["rhythm_plan"]).unsqueeze(0),
            "tick_ms": torch.from_numpy(item["tick_ms"]).unsqueeze(0),
            "tick_valid": torch.from_numpy(item["tick_valid"]).unsqueeze(0),
            "plan_available": torch.from_numpy(item["plan_available"]).unsqueeze(0),
            "target_tick_mask": torch.from_numpy(item["target_tick_mask"]).unsqueeze(0),
            "must_close_before_eos": torch.tensor([bool(item["must_close_before_eos"])], dtype=torch.bool),
            "window_mode": torch.tensor([int(item["window_mode"])], dtype=torch.long),
            "sustain_plan": torch.from_numpy(item["sustain_plan"]).unsqueeze(0),
            "left_offset_ticks": torch.tensor([int(item["left_offset_ticks"])], dtype=torch.long),
            "bar_offset": torch.tensor([int(item["bar_offset"])], dtype=torch.long),
            "total_song_bars": torch.tensor([int(item["total_song_bars"])], dtype=torch.long),
            "bar_macro_summary": torch.from_numpy(item["bar_macro_summary"]).unsqueeze(0),
            "s1_sharp": torch.from_numpy(item["s1_sharp"]).unsqueeze(0),
            "sp4_sharp": torch.from_numpy(item["sp4_sharp"]).unsqueeze(0),
            "ssm_3ch": torch.from_numpy(item["ssm_3ch"]).unsqueeze(0),
            "s_max_src": torch.from_numpy(item["s_max_src"]).unsqueeze(0),
            "dec_input_ids": torch.from_numpy(item["dec_input_ids"]).unsqueeze(0),
            "dec_segment_ids": torch.from_numpy(item["dec_segment_ids"]).unsqueeze(0),
            "dec_padding_mask": torch.zeros((1, L), dtype=torch.bool),
            "labels": torch.from_numpy(item["labels"]).unsqueeze(0),
            "arc_chain_weight": torch.from_numpy(item["arc_chain_weight"]).unsqueeze(0),
            "role_targets": torch.from_numpy(item["role_targets"]).unsqueeze(0),
            "role_legal_mask": torch.from_numpy(item["role_legal_mask"]).unsqueeze(0),
            "other_onset_mask": torch.from_numpy(item["other_onset_mask"]).unsqueeze(0),
            "const_ids": torch.tensor([int(item["const_id"])], dtype=torch.long),
        }
        if "arctap_fast_single_mask" in item:
            out["arctap_fast_single_mask"] = torch.from_numpy(item["arctap_fast_single_mask"])[None]
        if "lag1_group" in item:
            for k in ("lag1_group", "lag1_same_bits", "lag1_prev_x", "lag1_y_same", "lag1_hi_rhy_lo_aud"):
                out[k] = torch.from_numpy(item[k]).unsqueeze(0)
        if "subbar_group" in item:
            for k in ("subbar_group", "subbar_target_idx", "subbar_y_loop"):
                out[k] = torch.from_numpy(item[k]).unsqueeze(0)
        return out

    max_bars = max(int(b["bar_macro_summary"].shape[0]) for b in batch)
    max_a = max_bars * 96
    max_m = max_bars * 48
    max_e = max_bars * 24
    max_len = max(len(b["dec_input_ids"]) for b in batch)
    ac_dtype = torch.from_numpy(batch[0]["acoustic"]).dtype
    me_dtype = torch.from_numpy(batch[0]["mert"]).dtype

    acoustic = torch.zeros((bsz, max_a, ACOUSTIC_DIM), dtype=ac_dtype)
    mert = torch.zeros((bsz, max_m, MERT_DIM), dtype=me_dtype)
    meta = torch.zeros((bsz, max_a, META_DIM), dtype=torch.float32)
    enc_region_ids = torch.full((bsz, max_e), REGION_PAD, dtype=torch.long)
    enc_padding_mask = torch.ones((bsz, max_e), dtype=torch.bool)
    rhythm_plan = torch.zeros((bsz, max_a, 9), dtype=torch.float32)
    tick_ms = torch.zeros((bsz, max_a), dtype=torch.float32)
    tick_valid = torch.zeros((bsz, max_a), dtype=torch.bool)
    plan_available = torch.zeros((bsz, max_a), dtype=torch.bool)
    target_tick_mask = torch.zeros((bsz, max_a), dtype=torch.bool)
    sustain_plan = torch.zeros((bsz, max_a, SUSTAIN_FEATURE_DIM), dtype=torch.float32)

    bar_macro_summary = torch.zeros((bsz, max_bars, 10), dtype=torch.float32)
    s1_sharp = torch.zeros((bsz, max_bars, max_bars), dtype=torch.float32)
    sp4_sharp = torch.zeros((bsz, max_bars, max_bars), dtype=torch.float32)
    ssm_3ch = torch.zeros((bsz, max_bars, max_bars, 3), dtype=torch.float32)
    s_max_src = torch.zeros((bsz, max_bars, max_bars), dtype=torch.float32)

    dec_input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    dec_segment_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    dec_padding_mask = torch.ones((bsz, max_len), dtype=torch.bool)
    labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    arc_chain_weight = torch.ones((bsz, max_len), dtype=torch.float32)
    role_targets = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    role_legal_mask = torch.zeros((bsz, max_len, 3), dtype=torch.bool)
    other_onset_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    has_lag1 = "lag1_group" in batch[0]
    if has_lag1:
        lag1_group = torch.zeros((bsz, max_len), dtype=torch.int8)
        lag1_same_bits = torch.zeros((bsz, max_len), dtype=torch.uint8)
        lag1_prev_x = torch.full((bsz, max_len, 2), -1, dtype=torch.int8)
        lag1_y_same = torch.zeros((bsz, max_len), dtype=torch.int8)
        lag1_hi_rhy_lo_aud = torch.zeros((bsz, max_len), dtype=torch.bool)
    has_subbar = "subbar_group" in batch[0]
    if has_subbar:
        subbar_group = torch.zeros((bsz, max_len), dtype=torch.int8)
        subbar_target_idx = torch.full((bsz, max_len), -1, dtype=torch.int16)
        subbar_y_loop = torch.zeros((bsz, max_len), dtype=torch.int8)

    for i, item in enumerate(batch):
        nb = int(item["bar_macro_summary"].shape[0])
        na, nm, ne = nb * 96, nb * 48, nb * 24
        L = len(item["dec_input_ids"])

        acoustic[i, :na] = torch.from_numpy(item["acoustic"])
        mert[i, :nm] = torch.from_numpy(item["mert"])
        meta[i, :na] = torch.from_numpy(item["meta"])
        enc_region_ids[i, :ne] = torch.from_numpy(item["enc_region_ids"])
        enc_padding_mask[i, :ne] = torch.from_numpy(item["enc_padding_mask"])
        rhythm_plan[i, :na] = torch.from_numpy(item["rhythm_plan"])
        tick_ms[i, :na] = torch.from_numpy(item["tick_ms"])
        tick_valid[i, :na] = torch.from_numpy(item["tick_valid"])
        plan_available[i, :na] = torch.from_numpy(item["plan_available"])
        target_tick_mask[i, :na] = torch.from_numpy(item["target_tick_mask"])
        sustain_plan[i, :na] = torch.from_numpy(item["sustain_plan"])

        bar_macro_summary[i, :nb] = torch.from_numpy(item["bar_macro_summary"])
        s1_sharp[i, :nb, :nb] = torch.from_numpy(item["s1_sharp"])
        sp4_sharp[i, :nb, :nb] = torch.from_numpy(item["sp4_sharp"])
        ssm_3ch[i, :nb, :nb] = torch.from_numpy(item["ssm_3ch"])
        s_max_src[i, :nb, :nb] = torch.from_numpy(item["s_max_src"])

        dec_input_ids[i, :L] = torch.from_numpy(item["dec_input_ids"])
        dec_segment_ids[i, :L] = torch.from_numpy(item["dec_segment_ids"])
        dec_padding_mask[i, :L] = False
        labels[i, :L] = torch.from_numpy(item["labels"])
        arc_chain_weight[i, :L] = torch.from_numpy(item["arc_chain_weight"])
        role_targets[i, :L] = torch.from_numpy(item["role_targets"])
        role_legal_mask[i, :L] = torch.from_numpy(item["role_legal_mask"])
        other_onset_mask[i, :L] = torch.from_numpy(item["other_onset_mask"])
        if has_lag1:
            lag1_group[i, :L] = torch.from_numpy(item["lag1_group"])
            lag1_same_bits[i, :L] = torch.from_numpy(item["lag1_same_bits"])
            lag1_prev_x[i, :L] = torch.from_numpy(item["lag1_prev_x"])
            lag1_y_same[i, :L] = torch.from_numpy(item["lag1_y_same"])
            lag1_hi_rhy_lo_aud[i, :L] = torch.from_numpy(item["lag1_hi_rhy_lo_aud"])
        if has_subbar:
            subbar_group[i, :L] = torch.from_numpy(item["subbar_group"])
            subbar_target_idx[i, :L] = torch.from_numpy(item["subbar_target_idx"])
            subbar_y_loop[i, :L] = torch.from_numpy(item["subbar_y_loop"])

    out = {
        "acoustic": acoustic,
        "mert": mert,
        "meta": meta,
        "enc_region_ids": enc_region_ids,
        "enc_padding_mask": enc_padding_mask,
        "rhythm_plan": rhythm_plan,
        "tick_ms": tick_ms,
        "tick_valid": tick_valid,
        "plan_available": plan_available,
        "target_tick_mask": target_tick_mask,
        "must_close_before_eos": torch.tensor([bool(b["must_close_before_eos"]) for b in batch], dtype=torch.bool),
        "window_mode": torch.tensor([int(b["window_mode"]) for b in batch], dtype=torch.long),
        "sustain_plan": sustain_plan,
        "left_offset_ticks": torch.tensor([int(b["left_offset_ticks"]) for b in batch], dtype=torch.long),
        "bar_offset": torch.tensor([int(b["bar_offset"]) for b in batch], dtype=torch.long),
        "total_song_bars": torch.tensor([int(b["total_song_bars"]) for b in batch], dtype=torch.long),
        "bar_macro_summary": bar_macro_summary,
        "s1_sharp": s1_sharp,
        "sp4_sharp": sp4_sharp,
        "ssm_3ch": ssm_3ch,
        "s_max_src": s_max_src,
        "dec_input_ids": dec_input_ids,
        "dec_segment_ids": dec_segment_ids,
        "dec_padding_mask": dec_padding_mask,
        "labels": labels,
        "arc_chain_weight": arc_chain_weight,
        "role_targets": role_targets,
        "role_legal_mask": role_legal_mask,
        "other_onset_mask": other_onset_mask,
        "const_ids": torch.tensor([int(b["const_id"]) for b in batch], dtype=torch.long),
    }
    if any("arctap_fast_single_mask" in b for b in batch):
        if not all("arctap_fast_single_mask" in b for b in batch):
            raise ValueError("Inconsistent fast single masks")
        out["arctap_fast_single_mask"] = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(b["arctap_fast_single_mask"]) for b in batch], batch_first=True, padding_value=False)
    if has_lag1:
        out["lag1_group"] = lag1_group
        out["lag1_same_bits"] = lag1_same_bits
        out["lag1_prev_x"] = lag1_prev_x
        out["lag1_y_same"] = lag1_y_same
        out["lag1_hi_rhy_lo_aud"] = lag1_hi_rhy_lo_aud
    if has_subbar:
        out["subbar_group"] = subbar_group
        out["subbar_target_idx"] = subbar_target_idx
        out["subbar_y_loop"] = subbar_y_loop
    return out
