"""ArcTap X supervision for rhythm-conditioned Charter training."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .dataset import IGNORE_INDEX, WindowVocab


@dataclass(frozen=True)
class XCalibrationConfig:
    smooth_eps: float = 0.0
    smooth_sigma: float = 1.0
    dist_weight: float = 0.0
    dist_min_count: int = 4
    center_repeat_weight: float = 0.0
    center_exit_weight: float = 1.0
    three_point_excess_weight: float = 0.0
    floor_y_excess_weight: float = 0.
    floor_y_thresh: float = .05
    fast_single_dist_weight: float = 0.
    fast_single_3pt_excess_weight: float = 0.

    @property
    def fast_enabled(self):
        return bool(self.fast_single_dist_weight or self.fast_single_3pt_excess_weight)

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}: {value!r}")
        if self.floor_y_thresh > 1 or type(self.dist_min_count) != int:
            raise ValueError(f"Invalid calibration: {self}")
        if not 0 <= self.smooth_eps <= 1 or self.smooth_sigma <= 0:
            raise ValueError(f"Invalid X smoothing configuration: {self}")
        if self.dist_weight < 0 or self.dist_min_count < 1:
            raise ValueError(f"Invalid X distribution configuration: {self}")
        if self.center_repeat_weight < 0 or self.center_exit_weight < 1.0:
            raise ValueError(f"Invalid center-repeat configuration: {self}")
        if self.three_point_excess_weight < 0:
            raise ValueError(f"Invalid three_point_excess_weight: {self}")


def build_x_gaussian_kernel(num_x_bins: int, eps: float, sigma: float) -> Tensor:
    if eps == 0:
        return torch.eye(num_x_bins)
    if num_x_bins < 2 or not 0 < eps <= 1 or sigma <= 0:
        raise ValueError(f"Invalid Gaussian kernel: {num_x_bins=}, {eps=}, {sigma=}")
    bins = torch.arange(num_x_bins, dtype=torch.float64)
    scores = -(bins[:, None] - bins).square() / (2 * sigma ** 2)
    scores.fill_diagonal_(-torch.inf)
    kernel = scores.softmax(-1) * eps
    kernel.fill_diagonal_(1 - eps)
    return ((kernel + kernel.flip((0, 1))) * 0.5).float()


def build_x_coarse_bin_matrix(x_values: Sequence[float]) -> Tensor:
    def bucket(x: float) -> int:
        if x <= -0.10:
            return 0
        if x <= 0.15:
            return 1
        if x <= 0.42:
            return 2
        if x < 0.58:
            return 3
        if x < 0.85:
            return 4
        if x < 1.10:
            return 5
        return 6

    matrix = F.one_hot(torch.tensor([bucket(x) for x in x_values]), 7).float()
    assert torch.equal(matrix, matrix.flip((0, 1)))
    assert (matrix.sum(1) == 1).all()
    return matrix


@dataclass(frozen=True)
class XCalibrationTables:
    arctap_id: int
    x_tids: Tensor
    tid_to_bin: Tensor
    kernel: Tensor
    coarse: Tensor
    center_band: Tensor
    three_point_mask: Tensor
    y_tids: Tensor
    tid_to_y_bin: Tensor
    floor_y_mask: Tensor


def build_x_center_band_mask(x_values: Sequence[float], half_width: float = 0.15) -> Tensor:
    """Mirror-symmetric center band mask around x=0.50 (default [0.35, 0.65])."""
    mask = torch.tensor(
        [1.0 if abs(x - 0.50) <= half_width + 1e-6 else 0.0 for x in x_values],
        dtype=torch.float32,
    )
    assert torch.equal(mask, mask.flip(0))
    return mask


def build_x_three_point_mask(x_values: Sequence[float], tol: float = 0.02) -> Tensor:
    """Mirror-symmetric exact 3-point mask for x in {0.0, 0.5, 1.0}."""
    mask = torch.tensor(
        [
            1.0 if (abs(x - 0.0) <= tol or abs(x - 0.5) <= tol or abs(x - 1.0) <= tol) else 0.0
            for x in x_values
        ],
        dtype=torch.float32,
    )
    assert torch.equal(mask, mask.flip(0))
    return mask


def build_y_extreme_mask(y_values: Sequence[float], tol: float = 0.03) -> Tensor:
    """Mask for extreme bottom/top Y coordinates y in {0.0, 1.0}."""
    return torch.tensor(
        [1.0 if (abs(y - 0.0) <= tol or abs(y - 1.0) <= tol) else 0.0 for y in y_values],
        dtype=torch.float32,
    )


def build_x_calibration_tables(
    vocab: WindowVocab, cfg: XCalibrationConfig, device: torch.device | str = "cpu",
) -> XCalibrationTables:
    tok = vocab.tokenizer
    n = tok.cfg.num_x_bins
    tids = torch.tensor([vocab.token_to_id[f"X_{i}"] for i in range(n)])
    lookup = torch.full((vocab.vocab_size,), -1, dtype=torch.long)
    lookup[tids] = torch.arange(n)
    x_values = [tok.dequantize_x(i) for i in range(n)]
    ny = tok.cfg.num_y_bins
    yt = torch.tensor([vocab.token_to_id[f"Y_{i}"] for i in range(ny)])
    yl = torch.full_like(lookup, -1)
    yl[yt] = torch.arange(ny)
    floor = torch.tensor([tok.dequantize_y(i) <= cfg.floor_y_thresh + 1e-6 for i in range(ny)],
                         device=device, dtype=torch.float32)
    return XCalibrationTables(
        vocab.token_to_id["ARCTAP"], tids.to(device), lookup.to(device),
        build_x_gaussian_kernel(n, cfg.smooth_eps, cfg.smooth_sigma).to(device),
        build_x_coarse_bin_matrix(x_values).to(device),
        build_x_center_band_mask(x_values).to(device),
        build_x_three_point_mask(x_values).to(device), yt.to(device), yl.to(device), floor,
    )


def _window_js(x_logits: Tensor, targets: Tensor, rows: Tensor, counts: Tensor,
               coarse: Tensor, min_count: int) -> Tensor:
    # Pool only within a window. Empty and undersized windows have zero weight.
    def pool(values: Tensor) -> Tensor:
        sums = values.new_zeros((counts.size(0), coarse.size(1)))
        return sums.index_add(0, rows, values) / counts.clamp_min(1)[:, None]

    p = pool(x_logits.softmax(-1) @ coarse)
    q = pool(coarse[targets])
    log_m = ((p + q) * 0.5).clamp_min(1e-4).log()
    js = 0.5 * (p * (p.clamp_min(1e-4).log() - log_m)
                + q * (q.clamp_min(1e-4).log() - log_m)).sum(-1)
    valid = counts >= min_count
    return (js * valid).sum() / valid.sum().clamp_min(1)


def compute_v3_training_loss(
    logits: Tensor, dec_input_ids: Tensor, labels: Tensor, weights: Tensor | None,
    label_smoothing: float, x_cal_cfg: XCalibrationConfig, tables: XCalibrationTables,
) -> tuple[Tensor, dict[str, Tensor]]:
    ce = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=IGNORE_INDEX,
                         reduction="none", label_smoothing=label_smoothing)
    if weights is None:
        weights = labels != IGNORE_INDEX
    bins = tables.tid_to_bin[labels.masked_fill(labels == IGNORE_INDEX, 0)]
    mask = (dec_input_ids == tables.arctap_id) & (labels != IGNORE_INDEX) & (bins >= 0)
    counts = mask.sum(1)
    dist = ce.new_zeros(())
    if x_cal_cfg.smooth_eps or x_cal_cfg.dist_weight:
        with torch.autocast(device_type=logits.device.type, enabled=False):
            rows, cols = mask.nonzero(as_tuple=True)
            selected = logits[rows, cols].float()
            targets = bins[rows, cols]
            if x_cal_cfg.smooth_eps:
                # Normalize against the full vocabulary, with target mass only on X.
                log_probs = selected.log_softmax(-1).index_select(1, tables.x_tids)
                ce[rows, cols] = -(tables.kernel[targets] * log_probs).sum(-1)
            if x_cal_cfg.dist_weight:
                dist = _window_js(selected.index_select(1, tables.x_tids), targets, rows, counts,
                                  tables.coarse, x_cal_cfg.dist_min_count)
    ce_loss = (ce * weights).sum() / weights.sum()
    total = ce_loss + x_cal_cfg.dist_weight * dist
    return total, dict(ce_loss=ce_loss, arctap_x_dist_loss=dist, arctap_x_count=counts.sum())


@dataclass(frozen=True)
class ArcCalibrationConfig:
    """Separate geometric soft-label & window-level shape calibration for playable Arcs."""

    arc_x_smooth_eps: float = 0.08
    arc_x_smooth_sigma: float = 1.2
    arc_x_dist_weight: float = 0.30
    arc_y_smooth_eps: float = 0.08
    arc_y_smooth_sigma: float = 1.0
    arc_y_dist_weight: float = 0.30
    dist_min_count: int = 4
    role_loss_weight: float = 0.50
    local_hold_excess_weight: float = 0.0
    arc_three_x_excess_weight: float = 0.0
    arc_extreme_y_excess_weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.arc_x_smooth_eps <= 1 or self.arc_x_smooth_sigma <= 0:
            raise ValueError(f"Invalid Arc X smoothing configuration: {self}")
        if not 0 <= self.arc_y_smooth_eps <= 1 or self.arc_y_smooth_sigma <= 0:
            raise ValueError(f"Invalid Arc Y smoothing configuration: {self}")
        if self.arc_x_dist_weight < 0 or self.arc_y_dist_weight < 0 or self.dist_min_count < 1:
            raise ValueError(f"Invalid Arc distribution configuration: {self}")
        if (
            self.role_loss_weight < 0
            or self.local_hold_excess_weight < 0
            or self.arc_three_x_excess_weight < 0
            or self.arc_extreme_y_excess_weight < 0
        ):
            raise ValueError(f"Invalid role/local-hold/cardinal loss weight: {self}")


def build_y_coarse_bin_matrix(y_values: Sequence[float]) -> Tensor:
    """4-bucket Y morphology distribution: low (<=0.15), mid-low, mid-high, high (>0.75)."""
    def bucket(y: float) -> int:
        if y <= 0.15 + 1e-6:
            return 0
        if y <= 0.45 + 1e-6:
            return 1
        if y <= 0.75 + 1e-6:
            return 2
        return 3

    matrix = F.one_hot(torch.tensor([bucket(y) for y in y_values]), 4).float()
    assert (matrix.sum(1) == 1).all()
    return matrix


@dataclass(frozen=True)
class ArcCalibrationTables:
    arc_start_ids: tuple[int, int]
    arc_move_ids: tuple[int, int]
    hold_start_tids: Tensor
    onset_tids: Tensor
    onset_is_hold: Tensor
    x_tids: Tensor
    y_tids: Tensor
    tid_to_x_bin: Tensor
    tid_to_y_bin: Tensor
    is_ease_tid: Tensor
    x_kernel: Tensor
    y_kernel: Tensor
    x_coarse: Tensor
    y_coarse: Tensor
    x_three_point_mask: Tensor
    y_extreme_mask: Tensor


def build_arc_calibration_tables(
    vocab: WindowVocab, cfg: ArcCalibrationConfig, device: torch.device | str = "cpu",
) -> ArcCalibrationTables:
    tok = vocab.tokenizer
    nx = tok.cfg.num_x_bins
    ny = tok.cfg.num_y_bins
    x_tids = torch.tensor([vocab.token_to_id[f"X_{i}"] for i in range(nx)])
    y_tids = torch.tensor([vocab.token_to_id[f"Y_{i}"] for i in range(ny)])
    hold_start_list = [vocab.token_to_id[f"HOLD_START_{l}"] for l in (1, 2, 3, 4)]
    onset_list = (
        [vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)]
        + [vocab.token_to_id["ARCTAP"]]
        + hold_start_list
        + [vocab.token_to_id["ARC_START_0"], vocab.token_to_id["ARC_START_1"]]
    )
    hold_start_tids = torch.tensor(hold_start_list)
    onset_tids = torch.tensor(onset_list)
    onset_is_hold = torch.isin(onset_tids, hold_start_tids)
    x_lookup = torch.full((vocab.vocab_size,), -1, dtype=torch.long)
    y_lookup = torch.full((vocab.vocab_size,), -1, dtype=torch.long)
    x_lookup[x_tids] = torch.arange(nx)
    y_lookup[y_tids] = torch.arange(ny)
    is_ease = torch.zeros(vocab.vocab_size, dtype=torch.bool)
    for tid in vocab.ease_ids:
        is_ease[tid] = True
    return ArcCalibrationTables(
        arc_start_ids=(vocab.token_to_id["ARC_START_0"], vocab.token_to_id["ARC_START_1"]),
        arc_move_ids=(vocab.token_to_id["ARC_MOVE_0"], vocab.token_to_id["ARC_MOVE_1"]),
        hold_start_tids=hold_start_tids.to(device),
        onset_tids=onset_tids.to(device),
        onset_is_hold=onset_is_hold.to(device),
        x_tids=x_tids.to(device),
        y_tids=y_tids.to(device),
        tid_to_x_bin=x_lookup.to(device),
        tid_to_y_bin=y_lookup.to(device),
        is_ease_tid=is_ease.to(device),
        x_kernel=build_x_gaussian_kernel(nx, cfg.arc_x_smooth_eps, cfg.arc_x_smooth_sigma).to(device),
        y_kernel=build_x_gaussian_kernel(ny, cfg.arc_y_smooth_eps, cfg.arc_y_smooth_sigma).to(device),
        x_coarse=build_x_coarse_bin_matrix([tok.dequantize_x(i) for i in range(nx)]).to(device),
        y_coarse=build_y_coarse_bin_matrix([tok.dequantize_y(i) for i in range(ny)]).to(device),
        x_three_point_mask=build_x_three_point_mask([tok.dequantize_x(i) for i in range(nx)]).to(device),
        y_extreme_mask=build_y_extreme_mask([tok.dequantize_y(i) for i in range(ny)]).to(device),
    )


# ---------------------------------------------------------------------------
# Phase 3 Layer-2: 16-bar chunked lag=1 same-direction copy calibration
# ---------------------------------------------------------------------------

LAG1_GROUP_NONE: int = 0
LAG1_GROUP_TAP: int = 1
LAG1_GROUP_HOLD: int = 2
LAG1_GROUP_ARC_COL: int = 3
LAG1_GROUP_ARCTAP_X: int = 4
LAG1_GROUP_ARC_START_X: int = 5


@dataclass(frozen=True)
class Lag1SameCopyConfig:
    """16-bar chunked lag=1 verbatim same-direction copy calibration (mirror-equivariant).

    Penalizes excess same-direction copy probability strictly within each spatial placement
    group (`TAP_1..4`, `HOLD_START_1..4`, `ARC_START_0/1`, `ARCTAP X`, `ARC_START X`) at
    matching `(bar b, pos)` vs `(bar b-1, pos)`. Preserves event-type probabilities, mirror
    echoes, symmetric doubles, center sky notes, and all `lag >= 2` long-range echoes.
    """

    weight: float = 0.0
    min_count: int = 4
    lo_aud_sharp_thresh: float = 0.1875  # S1_sharp < 0.1875 <=> beat_z S1 < 0.35
    hi_rhy_f1_thresh: float = 0.60
    non_copy_margin: float = 0.08
    hi_lo_weight: float = 1.0
    non_copy_weight: float = 1.0
    all_excess_weight: float = 0.5
    sky_x_band_bins: int = 2
    skip_center_x: bool = True

    def __post_init__(self) -> None:
        if self.weight < 0.0 or self.min_count < 1:
            raise ValueError(f"Invalid lag1_same_copy weight/min_count: {self}")
        if not 0.0 <= self.lo_aud_sharp_thresh <= 1.0 or not 0.0 <= self.hi_rhy_f1_thresh <= 1.0:
            raise ValueError(f"Invalid lag1_same_copy thresholds: {self}")
        if not 0.0 <= self.non_copy_margin <= 1.0:
            raise ValueError(f"Invalid non_copy_margin: {self}")
        if self.hi_lo_weight < 0.0 or self.non_copy_weight < 0.0 or self.all_excess_weight < 0.0:
            raise ValueError(f"Invalid lag1_same_copy sub-weights: {self}")
        if self.sky_x_band_bins < 0:
            raise ValueError(f"sky_x_band_bins must be >= 0, got {self.sky_x_band_bins}")


@dataclass(frozen=True)
class Lag1SameCopyTables:
    tap_tids: Tensor        # (4,) long
    hold_tids: Tensor       # (4,) long
    arc_col_tids: Tensor    # (2,) long
    x_tids: Tensor          # (nx,) long
    mask_4bit_lut: Tensor   # (16, 4) float32
    mask_2bit_lut: Tensor   # (4, 2) float32
    x_band_lut: Tensor      # (nx, nx) float32


def build_lag1_same_copy_tables(
    vocab: WindowVocab,
    cfg: Lag1SameCopyConfig,
    device: torch.device | str = "cpu",
) -> Lag1SameCopyTables:
    nx = vocab.tokenizer.cfg.num_x_bins
    tap_tids = torch.tensor([vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)], dtype=torch.long)
    hold_tids = torch.tensor([vocab.token_to_id[f"HOLD_START_{l}"] for l in (1, 2, 3, 4)], dtype=torch.long)
    arc_col_tids = torch.tensor([vocab.token_to_id["ARC_START_0"], vocab.token_to_id["ARC_START_1"]], dtype=torch.long)
    x_tids = torch.tensor([vocab.token_to_id[f"X_{i}"] for i in range(nx)], dtype=torch.long)

    m4 = torch.zeros((16, 4), dtype=torch.float32)
    for bits in range(16):
        for j in range(4):
            if bits & (1 << j):
                m4[bits, j] = 1.0

    m2 = torch.zeros((4, 2), dtype=torch.float32)
    for bits in range(4):
        for j in range(2):
            if bits & (1 << j):
                m2[bits, j] = 1.0

    bins = torch.arange(nx, dtype=torch.long)
    x_band = ((bins[:, None] - bins[None, :]).abs() <= int(cfg.sky_x_band_bins)).float()
    assert torch.equal(x_band, x_band.flip((0, 1)))

    return Lag1SameCopyTables(
        tap_tids=tap_tids.to(device),
        hold_tids=hold_tids.to(device),
        arc_col_tids=arc_col_tids.to(device),
        x_tids=x_tids.to(device),
        mask_4bit_lut=m4.to(device),
        mask_2bit_lut=m2.to(device),
        x_band_lut=x_band.to(device),
    )


def build_lag1_same_copy_targets(
    dec_in: np.ndarray,
    dec_seg: np.ndarray,
    labels: np.ndarray,
    vocab: WindowVocab,
    *,
    s1_sharp: np.ndarray | None = None,
    left_offset_bars: int = 0,
    invalid_source_bars: np.ndarray | None = None,
    lo_aud_sharp_thresh: float = 0.1875,
    hi_rhy_f1_thresh: float = 0.60,
    sky_x_band_bins: int = 2,
    skip_center_x: bool = True,
) -> dict[str, np.ndarray]:
    """Extract lag=1 same-position spatial placement targets from `(dec_in, labels)`.

    Parses bar `b - 1` strictly from `dec_in` (matching what the decoder actually observes,
    including any bar-level synthetic repeat corruption) and matches against supervised target
    placements in `labels` at bar `b` and identical tick `pos`. Strictly mirror-equivariant.
    """
    if labels.ndim != 1 or labels.shape != dec_in.shape or labels.shape != dec_seg.shape:
        raise ValueError("Expected aligned decoder tokens, segments and labels")
    L = int(len(dec_in))
    group = np.zeros(L, dtype=np.int8)
    same_bits = np.zeros(L, dtype=np.uint8)
    prev_x = np.full((L, 2), -1, dtype=np.int8)
    y_same = np.zeros(L, dtype=np.int8)
    hi_rhy_lo_aud = np.zeros(L, dtype=bool)

    if L == 0:
        return {
            "lag1_group": group,
            "lag1_same_bits": same_bits,
            "lag1_prev_x": prev_x,
            "lag1_y_same": y_same,
            "lag1_hi_rhy_lo_aud": hi_rhy_lo_aud,
        }

    # Fast local ID maps
    bar_id = vocab.bar_id
    arctap_id = vocab.token_to_id["ARCTAP"]
    pos_start = vocab.token_to_id["POS_0"]
    pos_end = pos_start + 96
    tap_map = {vocab.token_to_id[f"TAP_{l}"]: l for l in (1, 2, 3, 4)}
    hold_map = vocab.hold_start_map
    arc_s_map = vocab.arc_start_map
    arc_m_set = set(vocab.arc_move_map.keys())
    nx = vocab.tokenizer.cfg.num_x_bins
    max_x_bin = nx - 1
    center_x_bin = max_x_bin // 2
    x_map = {vocab.token_to_id[f"X_{i}"]: i for i in range(nx)}
    y_set = vocab.y_ids
    ease_set = vocab.ease_ids

    # Pass 1: parse per-bar input placements from dec_in & per-bar label onset sets
    bar_in_taps: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    bar_in_holds: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    bar_in_arc_cols: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    bar_in_at_x: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    bar_in_as_x: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    bar_in_onsets: dict[int, set[int]] = defaultdict(set)
    bar_lbl_onsets: dict[int, set[int]] = defaultdict(set)

    tok_bars = np.full(L, -1, dtype=np.int32)
    tok_pos = np.full(L, -1, dtype=np.int16)

    cur_bar = -1
    cur_pos = -1
    pending_x = 0  # 0=none, 1=ARCTAP, 2=ARC_START, 3=ARC_MOVE

    for i in range(L):
        seg = int(dec_seg[i])
        tid = int(dec_in[i])
        if seg == 0:
            continue
        if tid == bar_id:
            cur_bar += 1
            cur_pos = -1
            pending_x = 0
            tok_bars[i] = cur_bar
            continue
        if cur_bar < 0:
            continue
        tok_bars[i] = cur_bar
        if pos_start <= tid < pos_end:
            cur_pos = tid - pos_start
            pending_x = 0
            tok_pos[i] = cur_pos
        else:
            tok_pos[i] = cur_pos
            if cur_pos >= 0:
                if tid in tap_map:
                    bar_in_taps[cur_bar][cur_pos].add(tap_map[tid])
                    bar_in_onsets[cur_bar].add(cur_pos)
                    pending_x = 0
                elif tid in hold_map:
                    bar_in_holds[cur_bar][cur_pos].add(hold_map[tid])
                    bar_in_onsets[cur_bar].add(cur_pos)
                    pending_x = 0
                elif tid == arctap_id:
                    bar_in_onsets[cur_bar].add(cur_pos)
                    pending_x = 1
                elif tid in arc_s_map:
                    bar_in_arc_cols[cur_bar][cur_pos].add(arc_s_map[tid])
                    bar_in_onsets[cur_bar].add(cur_pos)
                    pending_x = 2
                elif tid in arc_m_set:
                    pending_x = 3
                elif tid in x_map:
                    if pending_x == 1:
                        bar_in_at_x[cur_bar][cur_pos].append(x_map[tid])
                    elif pending_x == 2:
                        bar_in_as_x[cur_bar][cur_pos].append(x_map[tid])
                    pending_x = 0
                elif tid not in y_set and tid not in ease_set:
                    pending_x = 0

        lbl = int(labels[i])
        if lbl != IGNORE_INDEX and cur_pos >= 0:
            if lbl in tap_map or lbl in hold_map or lbl == arctap_id or lbl in arc_s_map:
                bar_lbl_onsets[cur_bar].add(cur_pos)

    if cur_bar < 1:
        return {
            "lag1_group": group,
            "lag1_same_bits": same_bits,
            "lag1_prev_x": prev_x,
            "lag1_y_same": y_same,
            "lag1_hi_rhy_lo_aud": hi_rhy_lo_aud,
        }

    # Precompute per-bar (hiRhy + loAud) flags and invalid-source masks
    n_target_bars = cur_bar + 1
    bar_hi_lo = np.zeros(n_target_bars, dtype=bool)
    bar_prev_invalid = np.zeros(n_target_bars, dtype=bool)
    for b in range(1, n_target_bars):
        enc_b = int(left_offset_bars) + b
        enc_prev = enc_b - 1
        if invalid_source_bars is not None and 0 <= enc_prev < len(invalid_source_bars):
            if bool(invalid_source_bars[enc_prev]):
                bar_prev_invalid[b] = True
                continue
        lo_aud = False
        if s1_sharp is not None and 0 <= enc_prev and enc_b < s1_sharp.shape[0] and enc_prev < s1_sharp.shape[1]:
            lo_aud = float(s1_sharp[enc_b, enc_prev]) < float(lo_aud_sharp_thresh)
        if lo_aud:
            oa = bar_in_onsets.get(b - 1)
            ob = bar_lbl_onsets.get(b)
            if oa and ob and len(oa) >= 2 and len(ob) >= 2:
                f1 = (2.0 * len(oa & ob)) / float(len(oa) + len(ob))
                if f1 >= float(hi_rhy_f1_thresh):
                    bar_hi_lo[b] = True

    def _asym_x_bins(xs: list[int]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for xb in xs:
            if xb in seen:
                continue
            if skip_center_x and abs(xb - center_x_bin) <= 1:
                continue
            mir_xb = max_x_bin - xb
            if any(abs(ox - mir_xb) <= 1 for ox in xs):
                continue
            seen.add(xb)
            out.append(xb)
            if len(out) >= 2:
                break
        return out

    # Pass 2: align each supervised spatial prediction at (bar b, pos p) with dec_in at (bar b-1, pos p)
    for i in range(L):
        lbl = int(labels[i])
        if lbl == IGNORE_INDEX:
            continue
        b = int(tok_bars[i])
        p = int(tok_pos[i])
        if b < 1 or p < 0 or bar_prev_invalid[b]:
            continue
        pb = b - 1

        if lbl in tap_map:
            prev_taps = bar_in_taps[pb].get(p)
            if not prev_taps:
                continue
            asym = [l for l in prev_taps if (5 - l) not in prev_taps]
            if not asym:
                continue
            bits = 0
            for l in asym:
                bits |= 1 << (l - 1)
            group[i] = LAG1_GROUP_TAP
            same_bits[i] = bits
            y_same[i] = 1 if tap_map[lbl] in asym else 0
            hi_rhy_lo_aud[i] = bar_hi_lo[b]
        elif lbl in hold_map:
            prev_holds = bar_in_holds[pb].get(p)
            if not prev_holds:
                continue
            asym = [l for l in prev_holds if (5 - l) not in prev_holds]
            if not asym:
                continue
            bits = 0
            for l in asym:
                bits |= 1 << (l - 1)
            group[i] = LAG1_GROUP_HOLD
            same_bits[i] = bits
            y_same[i] = 1 if hold_map[lbl] in asym else 0
            hi_rhy_lo_aud[i] = bar_hi_lo[b]
        elif lbl in arc_s_map:
            prev_cols = bar_in_arc_cols[pb].get(p)
            if not prev_cols or len(prev_cols) != 1:
                continue
            c_prev = next(iter(prev_cols))
            group[i] = LAG1_GROUP_ARC_COL
            same_bits[i] = 1 << c_prev
            y_same[i] = 1 if arc_s_map[lbl] == c_prev else 0
            hi_rhy_lo_aud[i] = bar_hi_lo[b]
        elif lbl in x_map:
            in_tid = int(dec_in[i])
            if in_tid == arctap_id:
                prev_xs = bar_in_at_x[pb].get(p)
                if not prev_xs:
                    continue
                asym_x = _asym_x_bins(prev_xs)
                if not asym_x:
                    continue
                xb_gt = x_map[lbl]
                group[i] = LAG1_GROUP_ARCTAP_X
                prev_x[i, 0] = asym_x[0]
                if len(asym_x) > 1:
                    prev_x[i, 1] = asym_x[1]
                y_same[i] = 1 if any(abs(xb_gt - px) <= sky_x_band_bins for px in asym_x) else 0
                hi_rhy_lo_aud[i] = bar_hi_lo[b]
            elif in_tid in arc_s_map:
                prev_xs = bar_in_as_x[pb].get(p)
                if not prev_xs:
                    continue
                asym_x = _asym_x_bins(prev_xs)
                if not asym_x:
                    continue
                xb_gt = x_map[lbl]
                group[i] = LAG1_GROUP_ARC_START_X
                prev_x[i, 0] = asym_x[0]
                if len(asym_x) > 1:
                    prev_x[i, 1] = asym_x[1]
                y_same[i] = 1 if any(abs(xb_gt - px) <= sky_x_band_bins for px in asym_x) else 0
                hi_rhy_lo_aud[i] = bar_hi_lo[b]

    return {
        "lag1_group": group,
        "lag1_same_bits": same_bits,
        "lag1_prev_x": prev_x,
        "lag1_y_same": y_same,
        "lag1_hi_rhy_lo_aud": hi_rhy_lo_aud,
    }


def _chunked_one_sided_excess(
    p_vals: Tensor,
    target_vals: Tensor,
    group_ids: Tensor,
    total_groups: int,
    min_count: int,
) -> Tensor:
    """Vectorized chunk-level `mean(relu(p_chunk - target_chunk)^2)` over chunks with `count >= min_count`."""
    if p_vals.numel() == 0:
        return p_vals.new_zeros(())
    counts = group_ids.new_zeros(total_groups).scatter_add_(0, group_ids, torch.ones_like(group_ids))
    valid = counts >= int(min_count)
    denom = counts.clamp_min(1).float()
    p_sum = p_vals.new_zeros((total_groups,)).index_add(0, group_ids, p_vals)
    y_sum = target_vals.new_zeros((total_groups,)).index_add(0, group_ids, target_vals)
    diff = F.relu((p_sum / denom) - (y_sum / denom)).square()
    return (diff * valid.float()).sum() / valid.float().sum().clamp_min(1.0)


def compute_lag1_same_copy_loss(
    logits: Tensor,
    valid_labels: Tensor,
    lag1_cfg: Lag1SameCopyConfig,
    lag1_tables: Lag1SameCopyTables,
    lag1_group: Tensor,
    lag1_same_bits: Tensor,
    lag1_prev_x: Tensor,
    lag1_y_same: Tensor,
    lag1_hi_rhy_lo_aud: Tensor,
    *,
    chunk_id: Tensor | None = None,
    total_chunks: int | None = None,
    valid_bar: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute vectorized 16-bar chunked lag=1 same-direction copy calibration loss."""
    zero = logits.new_zeros((), dtype=torch.float32)
    active = (lag1_group > 0) & valid_labels
    if valid_bar is not None:
        active = active & valid_bar
    if not bool(active.any()):
        return zero, dict(
            lag1_same_copy_loss=zero,
            lag1_hi_lo_loss=zero,
            lag1_non_copy_loss=zero,
            lag1_all_excess_loss=zero,
            lag1_count=zero,
        )

    bsz = logits.size(0)
    use_chunks = chunk_id is not None and total_chunks is not None
    n_groups = int(total_chunks) if use_chunks else bsz

    p_parts: list[Tensor] = []
    y_parts: list[Tensor] = []
    hl_parts: list[Tensor] = []
    gid_parts: list[Tensor] = []

    with torch.autocast(device_type=logits.device.type, enabled=False):
        def _collect(rows: Tensor, cols: Tensor, p_same: Tensor) -> None:
            if rows.numel() == 0:
                return
            p_parts.append(p_same)
            y_parts.append(lag1_y_same[rows, cols].float())
            hl_parts.append(lag1_hi_rhy_lo_aud[rows, cols].bool())
            gid_parts.append(chunk_id[rows, cols] if use_chunks else rows)

        # Group 1: TAP_1..4
        m_tap = active & (lag1_group == LAG1_GROUP_TAP)
        r, c = m_tap.nonzero(as_tuple=True)
        if r.numel():
            p = logits[r, c].float().index_select(-1, lag1_tables.tap_tids).softmax(-1)
            w = lag1_tables.mask_4bit_lut[lag1_same_bits[r, c].long()]
            _collect(r, c, (p * w).sum(-1))

        # Group 2: HOLD_START_1..4
        m_hold = active & (lag1_group == LAG1_GROUP_HOLD)
        r, c = m_hold.nonzero(as_tuple=True)
        if r.numel():
            p = logits[r, c].float().index_select(-1, lag1_tables.hold_tids).softmax(-1)
            w = lag1_tables.mask_4bit_lut[lag1_same_bits[r, c].long()]
            _collect(r, c, (p * w).sum(-1))

        # Group 3: ARC_START_0/1
        m_arc = active & (lag1_group == LAG1_GROUP_ARC_COL)
        r, c = m_arc.nonzero(as_tuple=True)
        if r.numel():
            p = logits[r, c].float().index_select(-1, lag1_tables.arc_col_tids).softmax(-1)
            w = lag1_tables.mask_2bit_lut[lag1_same_bits[r, c].long()]
            _collect(r, c, (p * w).sum(-1))

        # Groups 4 & 5: ARCTAP X and ARC_START X
        m_x = active & ((lag1_group == LAG1_GROUP_ARCTAP_X) | (lag1_group == LAG1_GROUP_ARC_START_X))
        r, c = m_x.nonzero(as_tuple=True)
        if r.numel():
            p = logits[r, c].float().index_select(-1, lag1_tables.x_tids).softmax(-1)
            px = lag1_prev_x[r, c].long()
            w = lag1_tables.x_band_lut[px[:, 0].clamp_min(0)]
            has_second = px[:, 1] >= 0
            w2 = lag1_tables.x_band_lut[px[:, 1].clamp_min(0)]
            w = torch.where(has_second[:, None], torch.maximum(w, w2), w)
            _collect(r, c, (p * w).sum(-1))

        if not p_parts:
            return zero, dict(
                lag1_same_copy_loss=zero,
                lag1_hi_lo_loss=zero,
                lag1_non_copy_loss=zero,
                lag1_all_excess_loss=zero,
                lag1_count=zero,
            )

        p_all = torch.cat(p_parts, dim=0)
        y_all = torch.cat(y_parts, dim=0)
        hl_all = torch.cat(hl_parts, dim=0)
        gid_all = torch.cat(gid_parts, dim=0)

        hi_lo_loss = zero
        if lag1_cfg.hi_lo_weight > 0.0:
            hi_lo_loss = _chunked_one_sided_excess(
                p_all[hl_all], y_all[hl_all], gid_all[hl_all], n_groups, lag1_cfg.min_count
            )

        non_copy_loss = zero
        nc_mask = y_all < 0.5
        if lag1_cfg.non_copy_weight > 0.0:
            margin = torch.full_like(p_all[nc_mask], float(lag1_cfg.non_copy_margin))
            non_copy_loss = _chunked_one_sided_excess(
                p_all[nc_mask], margin, gid_all[nc_mask], n_groups, lag1_cfg.min_count
            )

        all_excess_loss = zero
        if lag1_cfg.all_excess_weight > 0.0:
            all_excess_loss = _chunked_one_sided_excess(
                p_all, y_all, gid_all, n_groups, lag1_cfg.min_count
            )

        comb = (
            float(lag1_cfg.hi_lo_weight) * hi_lo_loss
            + float(lag1_cfg.non_copy_weight) * non_copy_loss
            + float(lag1_cfg.all_excess_weight) * all_excess_loss
        )
        return comb, dict(
            lag1_same_copy_loss=comb,
            lag1_hi_lo_loss=hi_lo_loss,
            lag1_non_copy_loss=non_copy_loss,
            lag1_all_excess_loss=all_excess_loss,
            lag1_count=p_all.new_tensor(float(p_all.numel())),
        )


# ---------------------------------------------------------------------------
# Phase 3 R2: 16-bar chunked sub-bar short-cycle anti-loop calibration
#   Catches BOTH asymmetric AND symmetric intra-bar / 1-2 beat loops:
#     1. TAP 2-step ping-pong trill (lane[k] == lane[k-2] within <= max_gap_ticks)
#     2. ARC_MOVE 2-step oscillation (returning within +-1 bin of prev2_x after moving)
#   Strictly mirror-equivariant and one-sided against GT chunk ratio.
# ---------------------------------------------------------------------------

SUBBAR_GROUP_TAP = 1
SUBBAR_GROUP_ARC_OSC = 2


@dataclass(frozen=True)
class SubbarLoopConfig:
    """Configuration for 16-bar chunked intra-bar / sub-bar anti-loop calibration."""

    weight: float = 0.0
    min_count: int = 4
    max_gap_ticks: int = 48
    tap_weight: float = 1.0
    arc_osc_weight: float = 1.5
    arc_x_band_bins: int = 1
    arc_min_move_bins: int = 2

    def __post_init__(self) -> None:
        if self.weight < 0.0 or self.tap_weight < 0.0 or self.arc_osc_weight < 0.0:
            raise ValueError(f"SubbarLoopConfig weights must be >= 0: {self}")
        if self.min_count < 1 or self.max_gap_ticks < 1:
            raise ValueError(f"SubbarLoopConfig min_count/max_gap_ticks must be >= 1: {self}")
        if self.arc_x_band_bins < 0 or self.arc_min_move_bins < 1:
            raise ValueError(f"SubbarLoopConfig band/move bins invalid: {self}")


@dataclass(frozen=True)
class SubbarLoopTables:
    tap_tids: Tensor        # (4,)
    x_tids: Tensor          # (nx,)
    x_band_lut: Tensor      # (nx, nx) float32 symmetric +-arc_x_band_bins indicator


def build_subbar_loop_tables(
    vocab: WindowVocab,
    cfg: SubbarLoopConfig,
    device: torch.device | str = "cpu",
) -> SubbarLoopTables:
    nx = vocab.tokenizer.cfg.num_x_bins
    tap_tids = torch.tensor([vocab.token_to_id[f"TAP_{l}"] for l in (1, 2, 3, 4)], dtype=torch.long)
    x_tids = torch.tensor([vocab.token_to_id[f"X_{i}"] for i in range(nx)], dtype=torch.long)
    band = int(cfg.arc_x_band_bins)
    x_band = torch.zeros((nx, nx), dtype=torch.float32)
    for xb in range(nx):
        lo = max(0, xb - band)
        hi = min(nx - 1, xb + band)
        x_band[xb, lo : hi + 1] = 1.0
    assert torch.equal(x_band, x_band.flip((0, 1)))
    return SubbarLoopTables(
        tap_tids=tap_tids.to(device),
        x_tids=x_tids.to(device),
        x_band_lut=x_band.to(device),
    )


def build_subbar_loop_targets(
    dec_in: np.ndarray,
    dec_seg: np.ndarray,
    labels: np.ndarray,
    vocab: WindowVocab,
    *,
    max_gap_ticks: int = 48,
    arc_x_band_bins: int = 1,
    arc_min_move_bins: int = 2,
) -> dict[str, np.ndarray]:
    """Build per-token causal sub-bar loop targets from `dec_in` aligned with `labels`.

    Mirror-equivariant and includes symmetric patterns (does NOT skip doubles or symmetric arcs).
    """
    if labels.ndim != 1 or labels.shape != dec_in.shape or labels.shape != dec_seg.shape:
        raise ValueError("Expected aligned decoder tokens, segments and labels")
    L = len(labels)
    group = np.zeros(L, dtype=np.int8)
    target_idx = np.full(L, -1, dtype=np.int16)
    y_loop = np.zeros(L, dtype=np.int8)

    pos_start = vocab.token_to_id["POS_0"]
    pos_end = pos_start + 96
    nx = vocab.tokenizer.cfg.num_x_bins
    tap_map = {vocab.token_to_id[f"TAP_{l}"]: l - 1 for l in (1, 2, 3, 4)}  # 0..3
    arc_s_map = {vocab.token_to_id["ARC_START_0"]: 0, vocab.token_to_id["ARC_START_1"]: 1}
    arc_m_map = {vocab.token_to_id["ARC_MOVE_0"]: 0, vocab.token_to_id["ARC_MOVE_1"]: 1}
    arc_e_map = {vocab.token_to_id["ARC_END_0"]: 0, vocab.token_to_id["ARC_END_1"]: 1}
    ease_set = set(int(t) for t in vocab.ease_ids)
    x_map = {vocab.token_to_id[f"X_{i}"]: i for i in range(nx)}

    cur_bar = -1
    cur_pos = -1
    # Keep the last three distinct ticks, including chord partners.
    at_id = vocab.token_to_id["ARCTAP"]
    recent_taps: dict[int, list[tuple[str, int]]] = {}
    # Active per-color arc coordinate history from dec_in: color -> list of (abs_tick, x_bin)
    arc_hist: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    pending_arc_kind: str = ""
    pending_arc_col: int = -1

    for i in range(L):
        in_tid = int(dec_in[i])
        if int(dec_seg[i]) == 1:
            if in_tid == vocab.bar_id:
                cur_bar += 1
                cur_pos = -1
                pending_arc_kind = ""
                pending_arc_col = -1
            elif pos_start <= in_tid < pos_end:
                cur_pos = in_tid - pos_start
                pending_arc_kind = ""
                pending_arc_col = -1
            elif cur_bar >= 0 and cur_pos >= 0:
                abs_tk = cur_bar * 96 + cur_pos
                if in_tid == at_id or in_tid in tap_map:
                    event = ("ARCTAP", -1) if in_tid == at_id else ("TAP", tap_map[in_tid])
                    recent_taps.setdefault(abs_tk, []).append(event)
                    if len(recent_taps) > 3:
                        del recent_taps[next(iter(recent_taps))]
                    pending_arc_kind = ""
                elif in_tid in arc_s_map:
                    c = arc_s_map[in_tid]
                    arc_hist[c] = []
                    pending_arc_kind = "START"
                    pending_arc_col = c
                elif in_tid in arc_m_map:
                    pending_arc_kind = "MOVE_WAIT_EASE"
                    pending_arc_col = arc_m_map[in_tid]
                elif in_tid in ease_set and pending_arc_kind == "MOVE_WAIT_EASE":
                    pending_arc_kind = "MOVE_WAIT_X"
                elif in_tid in x_map and pending_arc_kind in ("START", "MOVE_WAIT_X"):
                    c = pending_arc_col
                    xb = x_map[in_tid]
                    if pending_arc_kind == "START":
                        arc_hist[c] = [(abs_tk, xb)]
                    else:
                        arc_hist[c].append((abs_tk, xb))
                        if len(arc_hist[c]) > 8:
                            arc_hist[c].pop(0)
                    pending_arc_kind = ""
                elif in_tid in arc_e_map:
                    arc_hist[arc_e_map[in_tid]] = []
                    pending_arc_kind = ""
                elif in_tid not in x_map:
                    # Y or other token clears pending x state
                    if pending_arc_kind not in ("MOVE_WAIT_EASE",):
                        pending_arc_kind = ""

        # Now inspect supervised prediction `labels[i]` using ONLY causal state up to `dec_in[i]`!
        lbl = int(labels[i])
        if lbl == IGNORE_INDEX or cur_bar < 0 or cur_pos < 0:
            continue
        abs_tk = cur_bar * 96 + cur_pos

        if lbl in tap_map:
            history = [tk for tk in reversed(recent_taps) if tk < abs_tk][:2]
            if len(history) == 2 and not any(
                kind == "ARCTAP" for tk in (*history, abs_tk) for kind, _ in recent_taps.get(tk, ())
            ):
                tk1, tk2 = history
                ln1, ln2 = recent_taps[tk1][-1][1], recent_taps[tk2][-1][1]
                if abs_tk - tk2 <= max_gap_ticks and ln1 != ln2:
                    group[i] = SUBBAR_GROUP_TAP
                    target_idx[i] = ln2
                    y_loop[i] = 1 if tap_map[lbl] == ln2 else 0
        elif lbl in x_map and pending_arc_kind == "MOVE_WAIT_X" and pending_arc_col in (0, 1):
            hist = arc_hist[pending_arc_col]
            if len(hist) >= 2:
                tk_prev, x_prev = hist[-1]
                _, x_prev2 = hist[-2]
                if (
                    (abs_tk - tk_prev) > 0
                    and (abs_tk - tk_prev) <= max_gap_ticks
                    and abs(x_prev - x_prev2) >= arc_min_move_bins
                ):
                    group[i] = SUBBAR_GROUP_ARC_OSC
                    target_idx[i] = x_prev2
                    y_loop[i] = 1 if abs(x_map[lbl] - x_prev2) <= arc_x_band_bins else 0

    return {
        "subbar_group": group,
        "subbar_target_idx": target_idx,
        "subbar_y_loop": y_loop,
    }


def compute_subbar_loop_loss(
    logits: Tensor,
    valid_labels: Tensor,
    cfg: SubbarLoopConfig,
    tables: SubbarLoopTables,
    subbar_group: Tensor,
    subbar_target_idx: Tensor,
    subbar_y_loop: Tensor,
    *,
    chunk_id: Tensor | None = None,
    total_chunks: int | None = None,
    valid_bar: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute vectorized 16-bar chunked sub-bar tap ping-pong & arc oscillation calibration loss."""
    zero = logits.new_zeros((), dtype=torch.float32)
    active = (subbar_group > 0) & valid_labels & (subbar_target_idx >= 0)
    if valid_bar is not None:
        active = active & valid_bar
    if not bool(active.any()):
        return zero, dict(
            subbar_loop_loss=zero,
            subbar_tap_loop_loss=zero,
            subbar_arc_osc_loss=zero,
            subbar_loop_count=zero,
        )

    bsz = logits.size(0)
    use_chunks = chunk_id is not None and total_chunks is not None
    n_groups = int(total_chunks) if use_chunks else bsz

    with torch.autocast(device_type=logits.device.type, enabled=False):
        tap_loss = zero
        arc_loss = zero
        tot_cnt = 0

        m_tap = active & (subbar_group == SUBBAR_GROUP_TAP)
        r, c = m_tap.nonzero(as_tuple=True)
        if r.numel() and cfg.tap_weight > 0.0:
            p_tap = logits[r, c].float().index_select(-1, tables.tap_tids).softmax(-1)
            tgt = subbar_target_idx[r, c].long()
            p_same2 = p_tap.gather(1, tgt[:, None]).squeeze(1)
            y_same2 = subbar_y_loop[r, c].float()
            gids = chunk_id[r, c] if use_chunks else r
            tap_loss = _chunked_one_sided_excess(p_same2, y_same2, gids, n_groups, cfg.min_count)
            tot_cnt += int(r.numel())

        m_arc = active & (subbar_group == SUBBAR_GROUP_ARC_OSC)
        r, c = m_arc.nonzero(as_tuple=True)
        if r.numel() and cfg.arc_osc_weight > 0.0:
            p_x = logits[r, c].float().index_select(-1, tables.x_tids).softmax(-1)
            tgt = subbar_target_idx[r, c].long()
            w_band = tables.x_band_lut[tgt]
            p_osc = (p_x * w_band).sum(-1)
            y_osc = subbar_y_loop[r, c].float()
            gids = chunk_id[r, c] if use_chunks else r
            arc_loss = _chunked_one_sided_excess(p_osc, y_osc, gids, n_groups, cfg.min_count)
            tot_cnt += int(r.numel())

        comb = float(cfg.tap_weight) * tap_loss + float(cfg.arc_osc_weight) * arc_loss
        return comb, dict(
            subbar_loop_loss=comb,
            subbar_tap_loop_loss=tap_loss,
            subbar_arc_osc_loss=arc_loss,
            subbar_loop_count=zero.new_tensor(float(tot_cnt)),
        )


def build_arctap_fast_single_mask(dec_in, dec_seg, labels, vocab, *, max_gap_ticks=7,
                                   active_sustain_mask=None):
    from .dataset import free_point_runs
    if labels.ndim != 1 or labels.shape != dec_in.shape or dec_seg.shape != labels.shape:
        raise ValueError("Expected aligned 1D decoder inputs, segments and labels")
    tokens = labels.copy()
    tokens[:-1] = dec_in[1:]
    tokens[dec_seg != 1] = IGNORE_INDEX
    mask = np.zeros(labels.shape, dtype=bool)
    for run in free_point_runs(tokens, vocab, active_sustain_mask, max_gap_ticks):
        if len(run) >= 2:
            for i, x, _ in run:
                if x is not None and labels[i+1] == x:
                    mask[i+1] = True
    return mask


def conditional_arctap_metrics(logits, dec, labels, cfg, tables, fast, bars, chunk_bars=16):
    if (logits.ndim != 3 or logits.shape[:2] != labels.shape or dec.shape != labels.shape
            or logits.size(-1) != tables.tid_to_bin.numel() or labels.dtype != torch.long
            or dec.dtype not in (torch.int32, torch.long)):
        raise ValueError("Misaligned calibration tensors")
    if fast is not None and (fast.shape != labels.shape or fast.dtype != torch.bool):
        raise ValueError("Expected boolean fast mask aligned with labels")
    if cfg.fast_enabled and fast is None:
        raise ValueError("Missing arctap_fast_single_mask")
    zero = logits.new_zeros((), dtype=torch.float32)
    floor = dist = excess = count = zero
    if cfg.fast_enabled or cfg.floor_y_excess_weight:
        if ((labels != IGNORE_INDEX) & ((labels < 0) | (labels >= logits.size(-1)))).any() or (
            (dec < 0) | (dec >= logits.size(-1))
        ).any():
            raise ValueError("Out-of-vocabulary calibration tokens")
        valid = labels != IGNORE_INDEX
        if bars is not None:
            if bars.shape != labels.shape or bars.dtype not in (torch.long, torch.int32):
                raise ValueError("Invalid token bars")
            valid = valid & (bars >= 0)
            chunks = bars.clamp_min(0).long() // (chunk_bars or 16)
            n = int(chunks.max()) + 1
        else:
            chunks = torch.zeros_like(labels)
            n = 1
        groups = chunks + torch.arange(len(labels), device=labels.device)[:, None] * n
        total = n * len(labels)
        safe = labels.masked_fill(~valid, 0)
        at = dec == tables.arctap_id
        minimum = cfg.dist_min_count
        if cfg.floor_y_excess_weight:
            y = tables.tid_to_y_bin[safe]
            prev = F.pad(at[:, :-1], (1, 0), value=False)
            idx = (valid & prev & (tables.tid_to_bin[dec] >= 0) & (y >= 0)).nonzero(as_tuple=True)
            if len(idx[0]):
                probs = logits[idx].float().index_select(1, tables.y_tids).softmax(-1)
                floor = _chunked_one_sided_excess(
                    (probs * tables.floor_y_mask).sum(-1), tables.floor_y_mask[y[idx]],
                    groups[idx], total, minimum)
        if cfg.fast_enabled:
            x = tables.tid_to_bin[safe]
            idx = (valid & at & fast & (x >= 0)).nonzero(as_tuple=True)
            count = zero.new_tensor(len(idx[0]))
            if len(idx[0]):
                sel = logits[idx].float().index_select(1, tables.x_tids)
                gids = groups[idx]
                counts = gids.new_zeros(total).scatter_add_(0, gids, torch.ones_like(gids))
                # Canonicalize each entire chunk, never individual notes. This keeps
                # softmax and JS reduction order bit-identical under reflection.
                targets = x[idx]
                reverse = sel.flip(1)
                opposite = sel.size(1) - 1 - targets
                first = (sel != reverse).long().argmax(1, keepdim=True)
                flip = torch.where(targets != opposite, targets > opposite,
                                   (sel.gather(1, first) > reverse.gather(1, first)).flatten())
                asymmetric = (targets != opposite) | (sel != reverse).any(1)
                order = torch.arange(len(gids), device=gids.device)
                anchor = gids.new_full((total,), len(gids))
                anchor.scatter_reduce_(0, gids, order.masked_fill(~asymmetric, len(gids)), "amin")
                reflect = F.pad(flip, (0, 1))[anchor[gids]]
                sel = torch.where(reflect[:, None], reverse, sel)
                targets = torch.where(reflect, opposite, targets)
                if cfg.fast_single_dist_weight:
                    dist = _window_js(sel, targets, gids, counts, tables.coarse, minimum)
                if cfg.fast_single_3pt_excess_weight:
                    mask = tables.three_point_mask
                    excess = _chunked_one_sided_excess(
                        (sel.softmax(-1) * mask).sum(-1), mask[x[idx]], gids, total, minimum)
    return dict(arctap_floor_y_excess_loss=floor, arctap_fast_single_dist_loss=dist,
                arctap_fast_single_3pt_excess_loss=excess, arctap_fast_single_count=count)


def compute_v4_training_loss(
    logits: Tensor,
    dec_input_ids: Tensor,
    labels: Tensor,
    weights: Tensor | None,
    label_smoothing: float,
    x_cal_cfg: XCalibrationConfig,
    x_tables: XCalibrationTables,
    arc_cal_cfg: ArcCalibrationConfig,
    arc_tables: ArcCalibrationTables,
    role_logits: Tensor | None = None,
    role_targets: Tensor | None = None,
    role_legal_mask: Tensor | None = None,
    other_onset_mask: Tensor | None = None,
    tok_bar: Tensor | None = None,
    chunk_bars: int = 0,
    lag1_cfg: Lag1SameCopyConfig | None = None,
    lag1_tables: Lag1SameCopyTables | None = None,
    lag1_targets: dict[str, Tensor] | None = None,
    subbar_cfg: SubbarLoopConfig | None = None,
    subbar_tables: SubbarLoopTables | None = None,
    subbar_targets: dict[str, Tensor] | None = None,
    arctap_fast_single_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Shirabe loss: ArcTap X calibration + Arc X/Y 2D Gaussian/JS + Markov center-repeat + local hold + role CE.

    When `chunk_bars > 0` (Shirabe-1 whole-song mode, typically 16), all 5 window-level calibration
    terms (`arctap_x_dist`, `arc_x_dist`, `arc_y_dist`, Markov `center_repeat`, and `local_hold_excess`)
    are pooled independently per `bar_idx // chunk_bars` chunk; `invalid_ticks` (where `labels == IGNORE_INDEX`)
    are automatically excluded from all 5 terms and counts.
    """
    if chunk_bars < 0:
        raise ValueError(f"chunk_bars must be >= 0, got {chunk_bars}")
    if chunk_bars > 0 and tok_bar is None:
        raise ValueError("tok_bar is required when chunk_bars > 0")

    if weights is not None and weights.shape != labels.shape:
        raise ValueError("Weights must match labels")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        conditional = conditional_arctap_metrics(
            logits, dec_input_ids, labels, x_cal_cfg, x_tables, arctap_fast_single_mask, tok_bar, chunk_bars)
    ce = F.cross_entropy(
        logits.float().transpose(1, 2),
        labels,
        ignore_index=IGNORE_INDEX,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    valid_labels = labels != IGNORE_INDEX
    if weights is None:
        eff_weights = valid_labels.float()
    else:
        eff_weights = weights.float() * valid_labels.float()

    bsz = logits.size(0)
    use_chunks = chunk_bars > 0
    if use_chunks:
        assert tok_bar is not None
        if tok_bar.shape != labels.shape:
            raise ValueError(f"tok_bar shape {tuple(tok_bar.shape)} != labels shape {tuple(labels.shape)}")
        valid_bar = tok_bar >= 0
        max_bar = int(tok_bar.max().item()) if tok_bar.numel() else 0
        max_chunks = max(1, (max(0, max_bar) // chunk_bars) + 1)
        local_chunk = tok_bar.clamp_min(0) // chunk_bars
        chunk_id = (torch.arange(bsz, device=logits.device)[:, None] * max_chunks + local_chunk).long()
        total_chunks = bsz * max_chunks
    else:
        valid_bar = None
        max_chunks = 1
        local_chunk = None
        chunk_id = None
        total_chunks = bsz

    safe_labels = labels.masked_fill(~valid_labels, 0)
    x_bins = x_tables.tid_to_bin[safe_labels]
    y_bins = arc_tables.tid_to_y_bin[safe_labels]

    # 1. ArcTap X calibration (identical semantics to V3)
    at_mask = (dec_input_ids == x_tables.arctap_id) & valid_labels & (x_bins >= 0)
    if valid_bar is not None:
        at_mask = at_mask & valid_bar
    at_counts = at_mask.sum(1)
    at_dist = ce.new_zeros(())
    at_3pt_excess = ce.new_zeros(())
    arc_3pt_x_excess = ce.new_zeros(())
    arc_01_y_excess = ce.new_zeros(())

    # 2. Playable Arc X/Y masks from shifted decoder inputs
    s0, s1 = arc_tables.arc_start_ids
    m0, m1 = arc_tables.arc_move_ids
    is_arc_start = (dec_input_ids == s0) | (dec_input_ids == s1)
    is_arc_move = (dec_input_ids == m0) | (dec_input_ids == m1)
    is_ease = arc_tables.is_ease_tid[dec_input_ids]
    is_x_in = arc_tables.tid_to_x_bin[dec_input_ids] >= 0

    prev1_arc_start = F.pad(is_arc_start[:, :-1], (1, 0), value=False)
    prev1_arc_move = F.pad(is_arc_move[:, :-1], (1, 0), value=False)
    prev2_arc_move = F.pad(is_arc_move[:, :-2], (2, 0), value=False)

    # ARC_START -> X (input is ARC_START) | ARC_MOVE EASE -> X (input is EASE, prev1 is ARC_MOVE)
    arc_x_mask = (is_arc_start | (is_ease & prev1_arc_move)) & valid_labels & (x_bins >= 0)
    # ARC_START X -> Y (input is X, prev1 is ARC_START) | ARC_MOVE EASE X -> Y (input is X, prev2 is ARC_MOVE)
    arc_y_mask = (is_x_in & (prev1_arc_start | prev2_arc_move)) & valid_labels & (y_bins >= 0)
    if valid_bar is not None:
        arc_x_mask = arc_x_mask & valid_bar
        arc_y_mask = arc_y_mask & valid_bar
    arc_x_counts = arc_x_mask.sum(1)
    arc_y_counts = arc_y_mask.sum(1)
    arc_x_dist = ce.new_zeros(())
    arc_y_dist = ce.new_zeros(())

    def _group_ids_and_counts(rows: Tensor, cols: Tensor, fallback_counts: Tensor) -> tuple[Tensor, Tensor]:
        if use_chunks:
            assert chunk_id is not None
            gids = chunk_id[rows, cols]
            gcounts = gids.new_zeros(total_chunks).scatter_add_(0, gids, torch.ones_like(gids))
            return gids, gcounts
        return rows, fallback_counts

    with torch.autocast(device_type=logits.device.type, enabled=False):
        if x_cal_cfg.smooth_eps or x_cal_cfg.dist_weight or x_cal_cfg.three_point_excess_weight > 0.0:
            rows, cols = at_mask.nonzero(as_tuple=True)
            if len(rows):
                selected = logits[rows, cols].float()
                targets = x_bins[rows, cols]
                if x_cal_cfg.smooth_eps:
                    log_probs = selected.log_softmax(-1).index_select(1, x_tables.x_tids)
                    ce[rows, cols] = -(x_tables.kernel[targets] * log_probs).sum(-1)
                if x_cal_cfg.dist_weight or x_cal_cfg.three_point_excess_weight > 0.0:
                    gids, gcounts = _group_ids_and_counts(rows, cols, at_counts)
                    x_sel = selected.index_select(1, x_tables.x_tids)
                    if x_cal_cfg.dist_weight:
                        at_dist = _window_js(
                            x_sel,
                            targets,
                            gids,
                            gcounts,
                            x_tables.coarse,
                            x_cal_cfg.dist_min_count,
                        )
                    if x_cal_cfg.three_point_excess_weight > 0.0:
                        p_3pt = (x_sel.softmax(-1) * x_tables.three_point_mask).sum(-1)
                        y_3pt = x_tables.three_point_mask[targets]
                        at_3pt_excess = _chunked_one_sided_excess(
                            p_3pt, y_3pt, gids, total_chunks, x_cal_cfg.dist_min_count
                        )

        if (
            arc_cal_cfg.arc_x_smooth_eps
            or arc_cal_cfg.arc_x_dist_weight
            or arc_cal_cfg.arc_three_x_excess_weight > 0.0
        ):
            rows, cols = arc_x_mask.nonzero(as_tuple=True)
            if len(rows):
                selected = logits[rows, cols].float()
                targets = x_bins[rows, cols]
                if arc_cal_cfg.arc_x_smooth_eps:
                    log_probs = selected.log_softmax(-1).index_select(1, arc_tables.x_tids)
                    ce[rows, cols] = -(arc_tables.x_kernel[targets] * log_probs).sum(-1)
                if arc_cal_cfg.arc_x_dist_weight or arc_cal_cfg.arc_three_x_excess_weight > 0.0:
                    gids, gcounts = _group_ids_and_counts(rows, cols, arc_x_counts)
                    x_sel = selected.index_select(1, arc_tables.x_tids)
                    if arc_cal_cfg.arc_x_dist_weight:
                        arc_x_dist = _window_js(
                            x_sel,
                            targets,
                            gids,
                            gcounts,
                            arc_tables.x_coarse,
                            arc_cal_cfg.dist_min_count,
                        )
                    if arc_cal_cfg.arc_three_x_excess_weight > 0.0:
                        p_3pt_a = (x_sel.softmax(-1) * arc_tables.x_three_point_mask).sum(-1)
                        y_3pt_a = arc_tables.x_three_point_mask[targets]
                        arc_3pt_x_excess = _chunked_one_sided_excess(
                            p_3pt_a, y_3pt_a, gids, total_chunks, arc_cal_cfg.dist_min_count
                        )

        if (
            arc_cal_cfg.arc_y_smooth_eps
            or arc_cal_cfg.arc_y_dist_weight
            or arc_cal_cfg.arc_extreme_y_excess_weight > 0.0
        ):
            rows, cols = arc_y_mask.nonzero(as_tuple=True)
            if len(rows):
                selected = logits[rows, cols].float()
                targets = y_bins[rows, cols]
                if arc_cal_cfg.arc_y_smooth_eps:
                    log_probs = selected.log_softmax(-1).index_select(1, arc_tables.y_tids)
                    ce[rows, cols] = -(arc_tables.y_kernel[targets] * log_probs).sum(-1)
                if arc_cal_cfg.arc_y_dist_weight or arc_cal_cfg.arc_extreme_y_excess_weight > 0.0:
                    gids, gcounts = _group_ids_and_counts(rows, cols, arc_y_counts)
                    y_sel = selected.index_select(1, arc_tables.y_tids)
                    if arc_cal_cfg.arc_y_dist_weight:
                        arc_y_dist = _window_js(
                            y_sel,
                            targets,
                            gids,
                            gcounts,
                            arc_tables.y_coarse,
                            arc_cal_cfg.dist_min_count,
                        )
                    if arc_cal_cfg.arc_extreme_y_excess_weight > 0.0:
                        p_01_y = (y_sel.softmax(-1) * arc_tables.y_extreme_mask).sum(-1)
                        y_01_y = arc_tables.y_extreme_mask[targets]
                        arc_01_y_excess = _chunked_one_sided_excess(
                            p_01_y, y_01_y, gids, total_chunks, arc_cal_cfg.dist_min_count
                        )

    # 2b. Markov center-repeat anti-lock calibration on consecutive ArcTaps (chunked when chunk_bars > 0)
    center_rep_loss = ce.new_zeros(())
    if x_cal_cfg.center_repeat_weight > 0.0 or x_cal_cfg.center_exit_weight > 1.0:
        center_bins = x_tables.center_band  # mirror-symmetric center band [0.35, 0.65]
        with torch.autocast(device_type=logits.device.type, enabled=False):
            rows, cols = at_mask.nonzero(as_tuple=True)
            gids = chunk_id[rows, cols] if use_chunks else rows
            # Preserve token order within each (song, chunk), even for a nonmonotone test fixture.
            if use_chunks:
                order = gids.argsort(stable=True)
                rows, cols, gids = rows[order], cols[order], gids[order]
            is_center = center_bins[x_bins[rows, cols]] > 0.5
            follows = (gids[1:] == gids[:-1]) & is_center[:-1]
            r, c = rows[1:], cols[1:]
            if x_cal_cfg.center_exit_weight > 1.0:
                eff_weights = eff_weights.clone()
                scale = torch.where(follows & ~is_center[1:], float(x_cal_cfg.center_exit_weight), 1.0)
                eff_weights[r, c] *= scale
            if x_cal_cfg.center_repeat_weight > 0.0:
                idx = follows.nonzero(as_tuple=True)[0]
                p_x = logits[r[idx], c[idx]].float().index_select(-1, x_tables.x_tids).softmax(-1)
                center_rep_loss = _chunked_one_sided_excess(
                    (p_x * center_bins).sum(-1), is_center[1:][idx].float(), gids[1:][idx], total_chunks, 2,
                )

    # 2c. Each qualifying chunk contributes once, independently of its number of onsets.
    local_hold_loss = ce.new_zeros(())
    if arc_cal_cfg.local_hold_excess_weight > 0.0 and other_onset_mask is not None:
        eff_other = other_onset_mask & valid_labels
        if valid_bar is not None:
            eff_other = eff_other & valid_bar
        with torch.autocast(device_type=logits.device.type, enabled=False):
            rows, cols = eff_other.nonzero(as_tuple=True)
            gids = chunk_id[rows, cols] if use_chunks else rows
            p_onset = logits[rows, cols].float().index_select(-1, arc_tables.onset_tids).softmax(-1)
            local_hold_loss = _chunked_one_sided_excess(
                (p_onset * arc_tables.onset_is_hold).sum(-1),
                torch.isin(safe_labels[rows, cols], arc_tables.hold_start_tids).float(),
                gids, total_chunks, 4,
            )

    # 2d. 16-bar chunked lag=1 verbatim same-direction copy calibration (Phase 3 Layer-2)
    lag1_loss = ce.new_zeros(())
    lag1_aux: dict[str, Tensor] = dict(
        lag1_same_copy_loss=lag1_loss,
        lag1_hi_lo_loss=lag1_loss,
        lag1_non_copy_loss=lag1_loss,
        lag1_all_excess_loss=lag1_loss,
        lag1_count=lag1_loss,
    )
    if lag1_cfg is not None and lag1_cfg.weight > 0.0:
        if lag1_tables is None or lag1_targets is None:
            raise ValueError("lag1_tables and lag1_targets are required when lag1_cfg.weight > 0")
        lag1_loss, lag1_aux = compute_lag1_same_copy_loss(
            logits,
            valid_labels,
            lag1_cfg,
            lag1_tables,
            lag1_targets["lag1_group"],
            lag1_targets["lag1_same_bits"],
            lag1_targets["lag1_prev_x"],
            lag1_targets["lag1_y_same"],
            lag1_targets["lag1_hi_rhy_lo_aud"],
            chunk_id=chunk_id,
            total_chunks=total_chunks if use_chunks else None,
            valid_bar=valid_bar,
        )

    # 2e. 16-bar chunked sub-bar short-cycle anti-loop calibration (Phase 3 R2)
    subbar_loss = ce.new_zeros(())
    subbar_aux: dict[str, Tensor] = dict(
        subbar_loop_loss=subbar_loss,
        subbar_tap_loop_loss=subbar_loss,
        subbar_arc_osc_loss=subbar_loss,
        subbar_loop_count=subbar_loss,
    )
    if subbar_cfg is not None and subbar_cfg.weight > 0.0:
        if subbar_tables is None or subbar_targets is None:
            raise ValueError("subbar_tables and subbar_targets are required when subbar_cfg.weight > 0")
        subbar_loss, subbar_aux = compute_subbar_loop_loss(
            logits,
            valid_labels,
            subbar_cfg,
            subbar_tables,
            subbar_targets["subbar_group"],
            subbar_targets["subbar_target_idx"],
            subbar_targets["subbar_y_loop"],
            chunk_id=chunk_id,
            total_chunks=total_chunks if use_chunks else None,
            valid_bar=valid_bar,
        )

    ce_loss = (ce * eff_weights).sum() / eff_weights.sum().clamp_min(1.0)

    # 3. Ambiguous role-binding head loss (only where >=2 legal role candidates exist)
    role_loss = ce.new_zeros(())
    role_correct = ce.new_zeros(())
    role_count = ce.new_zeros(())
    if role_logits is not None and role_targets is not None and role_legal_mask is not None:
        rmask = (role_targets != IGNORE_INDEX) & (role_legal_mask.sum(-1) >= 2)
        # Keep ignored rows finite, including padding with no legal role.
        masked = role_logits.float().masked_fill(rmask.unsqueeze(-1) & ~role_legal_mask, float("-inf"))
        role_count = rmask.float().sum()
        role_loss = F.cross_entropy(
            masked.flatten(0, 1), role_targets.masked_fill(~rmask, IGNORE_INDEX).flatten(),
            ignore_index=IGNORE_INDEX, reduction="sum",
        ) / role_count.clamp_min(1)
        role_correct = ((masked.argmax(-1) == role_targets) & rmask).float().sum()

    total = (
        ce_loss
        + x_cal_cfg.dist_weight * at_dist
        + x_cal_cfg.floor_y_excess_weight * conditional["arctap_floor_y_excess_loss"]
        + x_cal_cfg.fast_single_dist_weight * conditional["arctap_fast_single_dist_loss"]
        + x_cal_cfg.fast_single_3pt_excess_weight * conditional["arctap_fast_single_3pt_excess_loss"]
        + x_cal_cfg.three_point_excess_weight * at_3pt_excess
        + x_cal_cfg.center_repeat_weight * center_rep_loss
        + arc_cal_cfg.arc_x_dist_weight * arc_x_dist
        + arc_cal_cfg.arc_three_x_excess_weight * arc_3pt_x_excess
        + arc_cal_cfg.arc_y_dist_weight * arc_y_dist
        + arc_cal_cfg.arc_extreme_y_excess_weight * arc_01_y_excess
        + arc_cal_cfg.local_hold_excess_weight * local_hold_loss
        + (float(lag1_cfg.weight) * lag1_loss if (lag1_cfg is not None and lag1_cfg.weight > 0.0) else 0.0)
        + (float(subbar_cfg.weight) * subbar_loss if (subbar_cfg is not None and subbar_cfg.weight > 0.0) else 0.0)
        + arc_cal_cfg.role_loss_weight * role_loss
    )
    return total, dict(
        ce_loss=ce_loss,
        arctap_x_dist_loss=at_dist,
        **conditional,
        arctap_3pt_excess_loss=at_3pt_excess,
        arctap_x_count=at_counts.sum(),
        center_repeat_loss=center_rep_loss,
        local_hold_excess_loss=local_hold_loss,
        arc_x_dist_loss=arc_x_dist,
        arc_3pt_x_excess_loss=arc_3pt_x_excess,
        arc_y_dist_loss=arc_y_dist,
        arc_01_y_excess_loss=arc_01_y_excess,
        arc_coord_count=arc_x_counts.sum(),
        role_loss=role_loss,
        role_correct=role_correct,
        role_count=role_count,
        **lag1_aux,
        **subbar_aux,
    )
