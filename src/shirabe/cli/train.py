"""Stage 3 training & validation script for Shirabe conditional Transformer."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, WeightedRandomSampler
from tqdm import tqdm
import yaml

from shirabe import CONFIG_DIR
from shirabe.audio_features import ACOUSTIC_DIM, MERT_DIM
from shirabe.dataset import (
    IGNORE_INDEX,
    STRUCT_TOKENS,
    ArcaeaWholeSongDataset,
    ArcaeaWindowDataset,
    AugmentationConfig,
    ThreadedBatchLoader,
    WholeSongConfig,
    WholeSongRAMCache,
    WindowConfig,
    WindowVocab,
    collate_whole_song_batch,
    collate_window_batch,
    compute_v4_window_sample_weights,
    compute_whole_song_sample_weights,
    compute_window_sample_weights,
    load_chart_items,
)
from shirabe.rhythm_conditioning import PlanBatch
from shirabe.model import ShirabeModel, ModelConfig
from shirabe.x_calibration import (
    ArcCalibrationConfig,
    Lag1SameCopyConfig,
    SubbarLoopConfig,
    XCalibrationConfig,
    conditional_arctap_metrics,
    build_arc_calibration_tables,
    build_lag1_same_copy_tables,
    build_subbar_loop_tables,
    build_x_calibration_tables,
    compute_v3_training_loss,
    compute_v4_training_loss,
)
from shirabe.tokenizer import ArcaeaTokenizer, TokenizerConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    p = precision.lower()
    if p == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but current CUDA device does not support bfloat16")
        return torch.bfloat16
    if p == "fp16":
        return torch.float16
    if p == "fp32":
        return None
    raise ValueError(f"Unsupported precision: {precision!r}")


_GATE_PARAM_SUBSTRINGS = (
    ".ssm_bias_proj.",
    ".lag_bias_emb.",
    ".period_bias_proj.",
    ".pos_ssm_scale",
    ".alpha_dir",
    ".alpha_mir",
    ".echo_ssm_proj.",
    ".echo_pos_scale",
    ".echo_gate_proj.",
    ".echo_loc_gate_proj.",
    ".echo_loc_pos_scale",
    ".alpha_loc_dir",
    ".alpha_loc_mir",
    ".global_cross_gate",
    ".cross_global_bias_proj.",
    ".ssm_scale",
)
_NEW_PARAM_PREFIXES = (
    "macro_summary_proj.",
    "down_24_to_4.",
    "global_enc_layers.",
    "up_4_to_24.",
    "enc1_proj.",
    "enc1_norm.",
    "rhythm.phrase_bar_emb.",
    "rhythm.song_progress_proj.",
)
_NEW_PARAM_SUBSTRINGS = (
    ".cross_rel_bar_emb.",
    ".mir_ln.",
    ".mir_down.",
    ".mir_up.",
    ".echo_q.",
    ".echo_k.",
    ".echo_loc_k.",
    ".echo_loc_q.",
)


_LOCAL_GATE_PARAM_SUBSTRINGS = (
    ".echo_loc_gate_proj.",
    ".echo_loc_pos_scale",
    ".alpha_loc_dir",
    ".alpha_loc_mir",
)


def _is_local_gate_param(name: str) -> bool:
    return name.startswith(("struct_norm.", "struct_head.")) or any(s in name for s in _LOCAL_GATE_PARAM_SUBSTRINGS)


def _is_gate_param(name: str) -> bool:
    return any(s in name for s in _GATE_PARAM_SUBSTRINGS)


def _is_new_param(name: str) -> bool:
    return name.startswith(_NEW_PARAM_PREFIXES) or any(s in name for s in _NEW_PARAM_SUBSTRINGS)


def _collect_gate_stats(model: ShirabeModel) -> dict[str, float]:
    """Summarize absmax magnitudes of whole-song low-dim gates & attention biases for live monitoring."""
    stats: dict[str, float] = {}
    if not model.cfg.whole_song:
        return stats
    with torch.no_grad():
        ssm_vals, pos_vals, lag_vals, dir_vals, mir_vals, essm_vals, epos_vals, gcg_vals = [], [], [], [], [], [], [], []
        for layer in model.dec_layers:
            if getattr(layer, "ssm_bias_proj", None) is not None:
                ssm_vals.append(float(layer.ssm_bias_proj.weight.abs().max().item()))
            if getattr(layer, "pos_ssm_scale", None) is not None:
                pos_vals.append(float(layer.pos_ssm_scale.abs().max().item()))
            if getattr(layer, "lag_bias_emb", None) is not None:
                lag_vals.append(float(layer.lag_bias_emb.weight.abs().max().item()))
            if getattr(layer, "alpha_dir", None) is not None:
                dir_vals.append(float(torch.tanh(layer.alpha_dir).abs().max().item()))
            if getattr(layer, "alpha_mir", None) is not None:
                mir_vals.append(float(torch.tanh(layer.alpha_mir).abs().max().item()))
            if getattr(layer, "echo_ssm_proj", None) is not None:
                essm_vals.append(float(layer.echo_ssm_proj.weight.abs().max().item()))
            if getattr(layer, "echo_pos_scale", None) is not None:
                epos_vals.append(float(layer.echo_pos_scale.abs().max().item()))
            if getattr(layer, "global_cross_gate", None) is not None:
                gcg_vals.append(float(torch.tanh(layer.global_cross_gate).abs().max().item()))
        for name in ("alpha_loc_dir", "alpha_loc_mir", "echo_loc_pos_scale", "echo_loc_gate_proj"):
            params = [p for key, p in model.named_parameters() if f".{name}" in key]
            if params:
                stats[f"{name}_max"] = round(max(float(p.abs().max()) for p in params), 4)
        if ssm_vals:
            stats["ssm_max"] = round(max(ssm_vals), 4)
        if pos_vals:
            stats["pos_max"] = round(max(pos_vals), 4)
        if lag_vals:
            stats["lag_max"] = round(max(lag_vals), 4)
        if dir_vals:
            stats["tanh_dir_max"] = round(max(dir_vals), 4)
        if mir_vals:
            stats["tanh_mir_max"] = round(max(mir_vals), 4)
        if essm_vals:
            stats["essm_max"] = round(max(essm_vals), 4)
        if epos_vals:
            stats["epos_max"] = round(max(epos_vals), 4)
        if gcg_vals:
            stats["tanh_gcg_max"] = round(max(gcg_vals), 4)
        if model.global_enc_layers is not None:
            g_vals = [float(gl.ssm_scale.abs().max().item()) for gl in model.global_enc_layers]
            if g_vals:
                stats["genc_ssm_max"] = round(max(g_vals), 4)
    return stats


def build_optimizer(
    model: ShirabeModel,
    lr: float,
    weight_decay: float,
    *,
    sustain_head_lr_scale: float = 10.0,
    new_lr_scale: float = 5.0,
    gate_lr_scale: float = 100.0,
    local_gate_lr_scale: float | None = None,
) -> torch.optim.AdamW:
    eff_local_gate_scale = float(gate_lr_scale if local_gate_lr_scale is None else local_gate_lr_scale)
    buckets = {}
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        decay = 0.0 if param.ndim < 2 or "norm" in name or "bias" in name or "emb" in name else weight_decay
        scale = 1.0
        if model.cfg.whole_song:
            if _is_local_gate_param(name):
                scale = eff_local_gate_scale
                decay = 0.0
            elif _is_gate_param(name):
                scale = float(gate_lr_scale)
                decay = 0.0
            elif _is_new_param(name):
                scale = float(new_lr_scale)
        elif model.cfg.sustain_conditioned:
            if name.startswith(("rhythm.sustain_", "rhythm.melody_", "role_head.")):
                scale = float(sustain_head_lr_scale)
        elif model.cfg.enable_soft_hints:
            if name.startswith(("rhythm.soft_proj.", "rhythm.read_soft_proj.")):
                scale = 12.5
        elif model.cfg.rhythm_conditioned:
            if name.startswith("rhythm."):
                scale = 12.5
            elif name.startswith(("audio_frontend.", "enc_")) or ".cross_" in name or ".norm2." in name:
                scale = 2.5
        buckets.setdefault((scale, decay), []).append(param)
    groups = [
        {"params": params, "weight_decay": decay, "lr_scale": scale, "lr": lr * scale}
        for (scale, decay), params in sorted(buckets.items(), reverse=True)
    ]
    use_fused = next(model.parameters()).device.type == "cuda"
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-8, fused=use_fused)


def apply_gpu_audio_augment_(
    acoustic: torch.Tensor,
    mert: torch.Tensor,
    meta: torch.Tensor,
    aug: AugmentationConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-side audio augmentation for both fixed windows and whole songs."""
    ac = acoustic.float() if acoustic.dtype != torch.float32 else acoustic
    me = mert.float() if mert.dtype != torch.float32 else mert
    in_audio = meta[..., 6] > 0.5
    if aug.audio_noise_std > 0.0:
        ac = ac + torch.randn_like(ac) * float(aug.audio_noise_std)
        me = me + torch.randn_like(me) * float(aug.audio_noise_std)
    if aug.feature_drop_prob > 0.0:
        B = ac.size(0)
        ac_drop = torch.rand((B, 1, ACOUSTIC_DIM), device=ac.device) < float(aug.feature_drop_prob)
        me_drop = torch.rand((B, 1, MERT_DIM), device=me.device) < float(aug.feature_drop_prob)
        ac = ac.masked_fill(ac_drop, 0.0)
        me = me.masked_fill(me_drop, 0.0)
    if aug.time_mask_num > 0 and aug.time_mask_max_frames > 0:
        B, t_mert = me.size(0), me.size(1)
        for bi in range(B):
            for _ in range(aug.time_mask_num):
                w_m = random.randint(1, aug.time_mask_max_frames)
                s_m = random.randint(0, max(0, t_mert - w_m - 1)) if t_mert > w_m else 0
                me[bi, s_m : s_m + w_m] = 0.0
                ac[bi, 2 * s_m : 2 * (s_m + w_m)] = 0.0
    ac = ac.masked_fill(~in_audio.unsqueeze(-1), 0.0)
    in_audio_mert = in_audio[:, 0::2] | in_audio[:, 1::2]
    me = me.masked_fill(~in_audio_mert.unsqueeze(-1), 0.0)
    return ac, me


def lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _build_category_masks(vocab: WindowVocab, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_mask = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
    note_mask = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
    coord_mask = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
    for tid in vocab.pos_ids:
        pos_mask[tid] = True
    for tid in vocab.note_event_ids:
        note_mask[tid] = True
    for tid in vocab.coord_ids:
        coord_mask[tid] = True
    return pos_mask, note_mask, coord_mask


@torch.inference_mode()
def evaluate_teacher_forcing(
    model: ShirabeModel,
    loader: DataLoader,
    vocab: WindowVocab,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    calibration=None,
) -> dict[str, float]:
    """Evaluate exact unweighted CE loss, perplexity, and per-category token accuracies."""
    sums = {}
    model.eval()
    pos_lut, note_lut, coord_lut = _build_category_masks(vocab, device)
    struct_lut = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
    if vocab.has_struct_tokens:
        struct_lut[list(vocab.struct_ids)] = True

    loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    tok_count_t = torch.zeros((), dtype=torch.long, device=device)
    correct_all_t = torch.zeros((), dtype=torch.long, device=device)
    pos_total_t = torch.zeros((), dtype=torch.long, device=device)
    pos_correct_t = torch.zeros((), dtype=torch.long, device=device)
    note_total_t = torch.zeros((), dtype=torch.long, device=device)
    note_correct_t = torch.zeros((), dtype=torch.long, device=device)
    coord_total_t = torch.zeros((), dtype=torch.long, device=device)
    coord_correct_t = torch.zeros((), dtype=torch.long, device=device)
    struct_confusion = torch.zeros(49, dtype=torch.long, device=device)
    struct_correct_t = torch.zeros((), dtype=torch.long, device=device)

    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    for batch in loader:
        acoustic = batch["acoustic"].to(device, non_blocking=True)
        mert = batch["mert"].to(device, non_blocking=True)
        meta = batch["meta"].to(device, non_blocking=True)
        if acoustic.dtype != torch.float32:
            acoustic = acoustic.float()
        if mert.dtype != torch.float32:
            mert = mert.float()
        enc_region_ids = batch["enc_region_ids"].to(device, non_blocking=True)
        enc_padding_mask = batch["enc_padding_mask"].to(device, non_blocking=True)
        dec_input_ids = batch["dec_input_ids"].to(device, non_blocking=True)
        dec_segment_ids = batch["dec_segment_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        const_ids = batch["const_ids"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(
                acoustic=acoustic,
                mert=mert,
                meta=meta,
                enc_region_ids=enc_region_ids,
                enc_padding_mask=enc_padding_mask,
                dec_input_ids=dec_input_ids,
                dec_segment_ids=dec_segment_ids,
                plan=PlanBatch.from_batch(batch, device) if model.cfg.rhythm_conditioned else None,
                const_ids=const_ids,
                **({"return_tok_bar": True} if calibration else {}),
            )

        if calibration:
            logits, bars = logits
            cfg, tables, chunk = calibration
            fast = batch["arctap_fast_single_mask"].to(device) if cfg.fast_enabled else None
            metrics = conditional_arctap_metrics(logits, dec_input_ids, labels, cfg, tables, fast, bars, chunk)
            for k, value in metrics.items():
                sums[k] = sums.get(k, 0.) + value
        if vocab.has_struct_tokens and logits.shape != (*labels.shape, 357):
            raise ValueError("STRUCT evaluation requires matching labels and 357 logits")
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        valid = flat_labels != IGNORE_INDEX

        loss_sum_t += F.cross_entropy(flat_logits, flat_labels, ignore_index=IGNORE_INDEX, reduction="sum").double()
        tok_count_t += valid.sum()

        v_labels = flat_labels.masked_fill(~valid, 0)
        matched = (flat_logits.argmax(dim=-1) == v_labels) & valid
        correct_all_t += matched.sum()

        m_pos = pos_lut[v_labels] & valid
        m_note = note_lut[v_labels] & valid
        m_coord = coord_lut[v_labels] & valid
        m_struct = struct_lut[v_labels] & valid

        pos_total_t += m_pos.sum()
        pos_correct_t += (matched & m_pos).sum()
        note_total_t += m_note.sum()
        note_correct_t += (matched & m_note).sum()
        coord_total_t += m_coord.sum()
        coord_correct_t += (matched & m_coord).sum()
        if vocab.has_struct_tokens:
            struct_correct_t += (matched & m_struct).sum()
            # Keep full-vocabulary accuracy, but diagnose routing among the seven STRUCT choices.
            pred = flat_logits[:, 350:357].argmax(-1)
            bins = ((v_labels - 350) * 7 + pred).masked_fill(~m_struct, 0)
            struct_confusion.scatter_add_(0, bins, m_struct.long())

    loss_sum = float(loss_sum_t.item())
    (
        tok_count,
        correct_all,
        pos_total,
        pos_correct,
        note_total,
        note_correct,
        coord_total,
        coord_correct,
    ) = (
        torch.stack(
            (
                tok_count_t,
                correct_all_t,
                pos_total_t,
                pos_correct_t,
                note_total_t,
                note_correct_t,
                coord_total_t,
                coord_correct_t,
            )
        ).tolist()
    )

    avg_loss = loss_sum / max(1, tok_count)
    out = {
        **{"val_"+k: v for k, v in _conditional_summary(sums, len(loader)).items()},
        "val_loss": avg_loss,
        "val_ppl": math.exp(min(20.0, avg_loss)),
        "val_acc": correct_all / max(1, tok_count),
        "val_acc_pos": pos_correct / max(1, pos_total),
        "val_acc_note": note_correct / max(1, note_total),
        "val_acc_coord": coord_correct / max(1, coord_total),
        "val_tokens": float(tok_count),
    }
    if vocab.has_struct_tokens:
        cm = struct_confusion.view(7, 7).cpu()
        totals = cm.sum(1)
        recalls = cm.diagonal() / totals.clamp_min(1)
        out["val_acc_struct"] = struct_correct_t.item() / max(1, totals.sum().item())
        out["val_struct_macro_recall"] = recalls.mean().item()
        out["val_struct_far_recall"] = recalls[5].item()
        out["val_struct_loc_recall"] = cm[1:5, 1:5].sum().item() / max(1, totals[1:5].sum().item())
        for name, recall, count in zip(STRUCT_TOKENS, recalls.tolist(), cm.sum(0).tolist()):
            key = name.removeprefix("STRUCT_").lower()
            out[f"val_struct_recall_{key}"] = recall
            out[f"val_struct_pred_{key}"] = count
    return out


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_tokenizer_from_yaml(cfg: dict[str, Any]) -> ArcaeaTokenizer:
    gcfg = cfg.get("grid", {})
    qcfg = cfg.get("quantization", {})
    tcfg = TokenizerConfig(
        ticks_per_beat=int(gcfg.get("ticks_per_beat", 24)),
        beats_per_bar=int(gcfg.get("beats_per_bar", 4)),
        x_min=float(qcfg.get("x_min", -0.50)),
        x_max=float(qcfg.get("x_max", 1.50)),
        x_step_denom=int(qcfg.get("x_step_denom", 24)),
        y_min=float(qcfg.get("y_min", -0.20)),
        y_max=float(qcfg.get("y_max", 1.65)),
        y_step=float(qcfg.get("y_step", 0.05)),
    )
    return ArcaeaTokenizer(tcfg)


def build_x_calibration_config_from_yaml(cfg):
    tcfg_yaml = cfg["train"]
    for key in tcfg_yaml:
        if key.startswith(("arctap_fast_", "arctap_floor_")) and key not in {
            "arctap_floor_y_excess_weight", "arctap_floor_y_thresh",
            "arctap_fast_single_dist_weight", "arctap_fast_single_3pt_excess_weight"
        }:
            raise ValueError(f"Unknown calibration field {key}")
    return XCalibrationConfig(
        floor_y_excess_weight=tcfg_yaml.get("arctap_floor_y_excess_weight", 0.),
        floor_y_thresh=tcfg_yaml.get("arctap_floor_y_thresh", .05),
        fast_single_dist_weight=tcfg_yaml.get("arctap_fast_single_dist_weight", 0.),
        fast_single_3pt_excess_weight=tcfg_yaml.get("arctap_fast_single_3pt_excess_weight", 0.),
        smooth_eps=float(tcfg_yaml.get("arctap_x_smooth_eps", 0.0)),
        smooth_sigma=float(tcfg_yaml.get("arctap_x_smooth_sigma", 1.0)),
        dist_weight=float(tcfg_yaml.get("arctap_x_dist_weight", 0.0)),
        dist_min_count=int(tcfg_yaml.get("arctap_x_dist_min_count", 4)),
        center_repeat_weight=float(tcfg_yaml.get("arctap_center_repeat_weight", 0.0)),
        center_exit_weight=float(tcfg_yaml.get("arctap_center_exit_weight", 1.0)),
        three_point_excess_weight=float(tcfg_yaml.get("arctap_3pt_excess_weight", 0.0)),
    )


def _conditional_summary(sums, steps):
    return {k: float(v) / (1 if k.endswith("count") else steps) for k, v in sums.items()}


def struct_ce_config(tcfg: dict[str, Any]) -> tuple[float, list[float] | None]:
    weight = tcfg.get("struct_ce_weight", 0.0)
    classes = tcfg.get("struct_class_weights")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("struct_ce_weight must be finite and non-negative")
    if classes is not None and (
        not isinstance(classes, list) or len(classes) != 7
        or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in classes)
    ):
        raise ValueError("struct_class_weights must contain seven finite positive numbers")
    return float(weight), classes


def struct_ce_loss(logits: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor | None):
    if logits.shape != (*labels.shape, 357) or (class_weights is not None and class_weights.shape != (7,)):
        raise ValueError("STRUCT CE requires matching labels, 357 logits and seven class weights")
    mask = (labels >= 350) & (labels < 357)
    scores = logits[..., 350:357][mask].float()
    if not scores.numel():  # All bar labels may be masked by invalid ticks or history corruption.
        return scores.sum()
    return F.cross_entropy(scores, labels[mask] - 350, weight=class_weights, label_smoothing=0.02)


def build_whole_song_config_from_yaml(cfg: dict[str, Any]) -> WholeSongConfig:
    gcfg = cfg.get("grid", {})
    fcfg = cfg.get("features", {})
    wcfg = cfg.get("window", {})
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})
    struct_ce_config(tcfg)
    for key, val in tcfg.items():
        if key.startswith(("short_sg", "long_sg", "struct_", "bar_repeat_")) and key not in {
            "struct_ce_weight", "struct_class_weights",
            "short_sg_weight", "long_sg_weight", "struct_loss_weight", "bar_repeat_overload_only",
            "bar_repeat_corrupt_prob", "bar_repeat_mirror_ratio", "bar_repeat_max_bars"
        }:
            raise ValueError(f"Unknown training option {key}")
    ratio = tcfg.get("max_song_weight_ratio", 3.)
    if type(ratio) not in (float, int) or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"Invalid max_song_weight_ratio {ratio!r}")
    beats_per_bar = int(gcfg.get("beats_per_bar", 4))
    a_fpb = int(fcfg.get("acoustic_frames_per_beat", gcfg.get("ticks_per_beat", 24))) * beats_per_bar
    m_fpb = int(fcfg.get("mert_frames_per_beat", 12)) * beats_per_bar
    lag1_yaml = dict(tcfg.get("lag1_same_copy", {}))
    lag1_weight = float(lag1_yaml.get("weight", 0.0))
    subbar_yaml = dict(tcfg.get("subbar_loop", {}))
    subbar_weight = float(subbar_yaml.get("weight", 0.0))
    return WholeSongConfig(
        short_sg_weight=tcfg.get("short_sg_weight", 1.),
        long_sg_weight=tcfg.get("long_sg_weight", 1.),
        struct_loss_weight=tcfg.get("struct_loss_weight", 1.),
        bar_repeat_overload_only=tcfg.get("bar_repeat_overload_only", False),
        compute_fast_single=build_x_calibration_config_from_yaml({"train": tcfg}).fast_enabled,
        enable_struct_tokens=mcfg.get("enable_struct_tokens", False),
        max_bars=int(wcfg.get("max_bars", 160)),
        max_dec_len=int(wcfg.get("max_dec_len", 6144)),
        full_song_prob=float(tcfg.get("full_song_prob", 0.70)),
        crop_min_bars=int(tcfg.get("crop_min_bars", 48)),
        crop_max_bars=int(tcfg.get("crop_max_bars", 112)),
        crop_ctx_left_bars=int(wcfg.get("crop_ctx_left_bars", 2)),
        crop_ctx_right_bars=int(wcfg.get("crop_ctx_right_bars", 2)),
        input_corrupt_prob=float(tcfg.get("input_corrupt_prob", 0.04)),
        bar_repeat_corrupt_prob=float(tcfg.get("bar_repeat_corrupt_prob", 0.0)),
        bar_repeat_max_bars=tcfg.get("bar_repeat_max_bars", 4),
        bar_repeat_mirror_ratio=float(tcfg.get("bar_repeat_mirror_ratio", 0.15)),
        compute_lag1_targets=(lag1_weight > 0.0),
        lag1_lo_aud_sharp_thresh=float(lag1_yaml.get("lo_aud_sharp_thresh", 0.1875)),
        lag1_hi_rhy_f1_thresh=float(lag1_yaml.get("hi_rhy_f1_thresh", 0.60)),
        lag1_sky_x_band_bins=int(lag1_yaml.get("sky_x_band_bins", 2)),
        lag1_skip_center_x=bool(lag1_yaml.get("skip_center_x", True)),
        compute_subbar_loop_targets=(subbar_weight > 0.0),
        subbar_loop_max_gap_ticks=int(subbar_yaml.get("max_gap_ticks", 48)),
        subbar_loop_arc_x_band_bins=int(subbar_yaml.get("arc_x_band_bins", 1)),
        subbar_loop_arc_min_move_bins=int(subbar_yaml.get("arc_min_move_bins", 2)),
        arc_chain_alpha=float(tcfg.get("arc_chain_alpha", 0.35)),
        anti_twitch_weight=float(tcfg.get("anti_twitch_weight", 1.0)),
        multi_snap_weight=float(tcfg.get("multi_snap_weight", 1.0)),
        enable_soft_hints=bool(mcfg.get("enable_soft_hints", False)),
        sustain_arc_only=bool(tcfg.get("sustain_arc_only", False)),
        acoustic_frames_per_bar=a_fpb,
        mert_frames_per_bar=m_fpb,
        encoder_stride=int(wcfg.get("encoder_stride", 4)),
        p3_ctx_pred_prob=float(tcfg.get("p3_ctx_pred_prob", 0.0)),
        p3_raw_onset_drop_prob=float(tcfg.get("p3_raw_onset_drop_prob", 0.0)),
        p3_raw_onset_noise_std=float(tcfg.get("p3_raw_onset_noise_std", 0.0)),
        p3_raw_onset_fp_prob=float(tcfg.get("p3_raw_onset_fp_prob", 0.0)),
    )


def build_window_config_from_yaml(cfg: dict[str, Any]) -> WindowConfig:
    gcfg = cfg.get("grid", {})
    fcfg = cfg.get("features", {})
    wcfg = cfg.get("window", {})
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})
    beats_per_bar = int(gcfg.get("beats_per_bar", 4))
    a_fpb = int(fcfg.get("acoustic_frames_per_beat", gcfg.get("ticks_per_beat", 24))) * beats_per_bar
    m_fpb = int(fcfg.get("mert_frames_per_beat", 12)) * beats_per_bar
    return WindowConfig(
        window_bars=int(wcfg.get("window_bars", 8)),
        history_bars=int(wcfg.get("history_bars", 2)),
        ctx_left_bars=int(wcfg.get("ctx_left_bars", 1)),
        ctx_right_bars=int(wcfg.get("ctx_right_bars", 1)),
        max_dec_len=int(wcfg.get("max_dec_len", 1024)),
        acoustic_frames_per_bar=a_fpb,
        mert_frames_per_bar=m_fpb,
        rhythm_conditioned=bool(mcfg.get("rhythm_conditioned", False)),
        encoder_stride=int(wcfg.get("encoder_stride", 4)),
        enable_soft_hints=bool(mcfg.get("enable_soft_hints", False)),
        sustain_conditioned=bool(mcfg.get("sustain_conditioned", False)),
        sustain_arc_only=bool(tcfg.get("sustain_arc_only", False)),
        arc_chain_alpha=float(tcfg.get("arc_chain_alpha", 0.0)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Shirabe conditional Transformer.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "Shirabe-1.1.yaml")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-charts", type=int, default=None, help="Limit train/val charts for smoke tests")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="Cap steps per epoch for smoke tests")
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from checkpoint")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start model weights from an earlier checkpoint",
    )
    parser.add_argument("--min-constant", type=float, default=None, help="Optional lower bound on chart_constant")
    parser.add_argument("--max-constant", type=float, default=None, help="Optional upper bound on chart_constant")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Override paths.processed_dir")
    parser.add_argument("--features-dir", type=Path, default=None, help="Override paths.features_dir")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Override paths.checkpoints_dir")
    parser.add_argument("--sustain-dir", type=Path, default=None, help="Override paths.sustain_dir for training")
    parser.add_argument("--pred-sustain-dir", type=Path, default=None, help="Optional cached P2 predicted sustain plans for P3 context mixing")
    parser.add_argument("--rhythm-cache-dir", type=Path, default=None, help="Optional Rhythm V3 8-channel cache dir")
    parser.add_argument("--eval-only", type=Path, default=None, help="Evaluate teacher-forcing loss on a saved checkpoint")
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--no-ram-cache", action="store_true", help="Disable shared RAM cache and use the disk LRU")
    parser.add_argument("--checkpoint-min-tokens", type=int, default=None, help="Dynamic whole-song decoder ckpt threshold (0=always)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    tcfg_yaml = dict(cfg.get("train", {}))
    mcfg_yaml = dict(cfg.get("model", {}))
    if not (args.resume or args.eval_only or args.init_from) and tcfg_yaml.get("init_from"):
        args.init_from = Path(tcfg_yaml["init_from"])

    if args.run_name is not None:
        tcfg_yaml["run_name"] = args.run_name
    if args.epochs is not None:
        tcfg_yaml["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg_yaml["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        tcfg_yaml["grad_accum_steps"] = args.grad_accum
    if args.lr is not None:
        tcfg_yaml["lr"] = args.lr
    if args.num_workers is not None:
        tcfg_yaml["num_workers"] = args.num_workers

    seed = int(tcfg_yaml.get("seed", 42))
    set_seed(seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        # Batch workers already run concurrently. Avoid nested CPU thread pools.
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_dtype = resolve_amp_dtype(str(tcfg_yaml.get("precision", "bf16")), device)
    use_scaler = (amp_dtype == torch.float16) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    processed_dir = Path(args.processed_dir) if args.processed_dir is not None else Path(paths["processed_dir"])
    features_dir = Path(args.features_dir) if args.features_dir is not None else Path(paths["features_dir"])
    ckpt_root = (
        Path(args.checkpoints_dir)
        if args.checkpoints_dir is not None
        else Path(paths.get("checkpoints_dir", "checkpoints"))
    )
    run_dir = ckpt_root / str(tcfg_yaml.get("run_name", "v1_enc4_dec6_d512"))

    min_constant = args.min_constant if args.min_constant is not None else tcfg_yaml.get("min_constant")
    max_constant = args.max_constant if args.max_constant is not None else tcfg_yaml.get("max_constant")
    compact_stat_arcs = bool(tcfg_yaml.get("compact_stationary_arcs", False))

    tokenizer = build_tokenizer_from_yaml(cfg)
    vocab = WindowVocab(tokenizer, include_struct_tokens=mcfg_yaml.get("enable_struct_tokens", False))
    struct_ce_weight, class_weights = struct_ce_config(tcfg_yaml)
    if struct_ce_weight > 0 and not vocab.has_struct_tokens:
        raise ValueError("struct_ce_weight requires STRUCT tokens")
    struct_weights = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    vocab.validate_against_vocab_json(processed_dir / "vocab.json")
    wcfg = build_window_config_from_yaml(cfg)

    sustain_dir: Path | None = None
    if args.sustain_dir is not None:
        sustain_dir = Path(args.sustain_dir)
    elif paths.get("sustain_dir") is not None:
        sustain_dir = Path(paths["sustain_dir"])
    elif wcfg.sustain_conditioned:
        sustain_dir = processed_dir / "sustain"

    rhythm_cache_dir: Path | None = None
    if args.rhythm_cache_dir is not None:
        rhythm_cache_dir = Path(args.rhythm_cache_dir)
    elif paths.get("rhythm_cache_dir") is not None:
        rhythm_cache_dir = Path(paths["rhythm_cache_dir"])

    pred_sustain_dir: Path | None = None
    if args.pred_sustain_dir is not None:
        pred_sustain_dir = Path(args.pred_sustain_dir)
    elif paths.get("pred_sustain_dir") is not None:
        pred_sustain_dir = Path(paths["pred_sustain_dir"])

    is_whole_song_train = bool(tcfg_yaml.get("whole_song", False))
    ws_cfg = build_whole_song_config_from_yaml(cfg) if is_whole_song_train else None
    chunk_bars = int(tcfg_yaml.get("calibration_chunk_bars", 16 if is_whole_song_train else 0))

    mcfg = ModelConfig(
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        d_model=int(mcfg_yaml.get("d_model", 512)),
        nhead=int(mcfg_yaml.get("nhead", 8)),
        enc_layers=int(mcfg_yaml.get("enc_layers", 4)),
        dec_layers=int(mcfg_yaml.get("dec_layers", 6)),
        dim_feedforward=int(mcfg_yaml.get("dim_feedforward", 2048)),
        dropout=float(mcfg_yaml.get("dropout", 0.15)),
        rhythm_conditioned=wcfg.rhythm_conditioned,
        enable_soft_hints=wcfg.enable_soft_hints,
        sustain_conditioned=wcfg.sustain_conditioned,
        melody_96_dim=int(mcfg_yaml.get("melody_96_dim", 128)),
        ctx_left_bars=0 if is_whole_song_train else wcfg.ctx_left_bars,
        max_enc_len=(ws_cfg.max_bars * ws_cfg.enc_frames_per_bar) if ws_cfg is not None else wcfg.total_enc_frames,
        max_dec_len=ws_cfg.max_dec_len if ws_cfg is not None else wcfg.max_dec_len,
        whole_song=bool(mcfg_yaml.get("whole_song", False)),
        enable_global_enc=bool(mcfg_yaml.get("enable_global_enc", False)),
        enable_ssm_bias=bool(mcfg_yaml.get("enable_ssm_bias", False)),
        enable_mirror_value=bool(mcfg_yaml.get("enable_mirror_value", False)),
        rope_theta_enc=float(mcfg_yaml.get("rope_theta_enc", 10000.0)),
        rope_theta_dec=float(mcfg_yaml.get("rope_theta_dec", 50000.0)),
        enc_window_frames=int(mcfg_yaml.get("enc_window_frames", 384)),
        global_enc_layers=int(mcfg_yaml.get("global_enc_layers", 2)),
        global_max_full_bars=int(mcfg_yaml.get("global_max_full_bars", 180)),
        global_window_frames=int(mcfg_yaml.get("global_window_frames", 512)),
        cross_window_bars=int(mcfg_yaml.get("cross_window_bars", 8)),
        mirror_bottleneck=int(mcfg_yaml.get("mirror_bottleneck", 128)),
        mirror_start_layer=int(mcfg_yaml.get("mirror_start_layer", 2)),
        enable_struct_tokens=vocab.has_struct_tokens,
        enable_struct_head=mcfg_yaml.get("enable_struct_head", False),
        enable_local_echo=mcfg_yaml.get("enable_local_echo", False),
        local_echo_lags=tuple(mcfg_yaml.get("local_echo_lags", (1, 2, 4, 8))),
        local_echo_pos_tol=int(mcfg_yaml.get("local_echo_pos_tol", 6)),
        echo_min_sim=float(mcfg_yaml.get("echo_min_sim", 0.05)),
        echo_min_lag_bars=int(mcfg_yaml.get("echo_min_lag_bars", 16 if vocab.has_struct_tokens else 2)),
        kv_max_ctx_tokens=int(mcfg_yaml.get("kv_max_ctx_tokens", 6144)),
        kv_target_keep=int(mcfg_yaml.get("kv_target_keep", 4608)),
        kv_keep_recent_bars=int(mcfg_yaml.get("kv_keep_recent_bars", 32)),
        **(vocab.decoder_time_config(wcfg.window_bars) if mcfg_yaml.get("decoder_time", False) else {}),
    )

    if mcfg.rhythm_conditioned and not (args.resume or args.init_from or args.eval_only):
        raise ValueError("V3 requires train.init_from, --init-from or --resume")
    # Eval-only mode
    if args.eval_only is not None:
        ckpt = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        loaded_mcfg = ModelConfig.from_dict(ckpt["model_config"])
        vocab = WindowVocab.for_model_config(loaded_mcfg, tokenizer)
        if ckpt.get("vocab_tokens") != vocab.id_to_token:
            raise ValueError("Evaluation vocabulary mismatch")
        wcfg = WindowConfig(**ckpt["window_config"])
        if wcfg.sustain_conditioned and sustain_dir is None:
            sustain_dir = processed_dir / "sustain"
        model = ShirabeModel(loaded_mcfg).to(device)
        model.load_state_dict(ckpt["model"])
        max_pct = tcfg_yaml.get("max_pct_over_5ms", 5.0)
        eval_charts = load_chart_items(
            manifest_path=processed_dir / "manifest.jsonl",
            feature_index_path=features_dir / "feature_index.json",
            features_dir=features_dir,
            tokens_npz_path=processed_dir / "tokens.npz",
            vocab=vocab,
            splits=[args.eval_split],
            limit=args.limit_charts,
            max_pct_over_5ms=float(max_pct) if max_pct is not None else None,
            precompute_mirror=False,
            min_constant=float(min_constant) if min_constant is not None else None,
            max_constant=float(max_constant) if max_constant is not None else None,
            compact_stationary_arcs=compact_stat_arcs,
            sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
        )
        eval_cfg = ckpt.get("train_config", {})
        whole = bool(eval_cfg.get("whole_song", False))
        saved_bs = eval_cfg.get("val_batch_size", eval_cfg.get("batch_size", 4))
        bs = args.batch_size or int(tcfg_yaml.get("val_batch_size", saved_bs))
        workers = int(tcfg_yaml.get("num_workers", 2))
        cache = None
        if not args.no_ram_cache and (whole or tcfg_yaml.get("ram_cache")):
            cache = WholeSongRAMCache(eval_charts, precompute_ssm=whole, num_workers=workers)
        if whole:
            saved = ckpt.get("whole_song_config")
            ecfg = WholeSongConfig(**saved) if saved else build_whole_song_config_from_yaml(
                dict(cfg, train=eval_cfg, model=ckpt["model_config"],
                     window=dict(cfg.get("window", {}), max_dec_len=loaded_mcfg.max_dec_len))
            )
            eval_ds = ArcaeaWholeSongDataset(
                sorted(eval_charts, key=lambda ch: (ch.num_bars, ch.chart_key)), vocab=vocab,
                cfg=replace(ecfg, compute_lag1_targets=False, bar_repeat_corrupt_prob=0.0),
                training=False, seed=seed, sustain_dir=sustain_dir, rhythm_cache_dir=rhythm_cache_dir,
                ram_cache=cache, gpu_augment=(device.type == "cuda"),
            )
            collate = collate_whole_song_batch
        else:
            eval_ds = ArcaeaWindowDataset(
                eval_charts, vocab=vocab, wcfg=wcfg, training=False, seed=seed,
                ram_cache=cache, gpu_augment=(device.type == "cuda"),
                feature_cache_files=int(tcfg_yaml.get("feature_cache_files", 64)),
                sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
                rhythm_cache_dir=rhythm_cache_dir if wcfg.sustain_conditioned else None,
            )
            collate = collate_window_batch
        collate_fn = partial(collate, pad_id=vocab.pad_id)
        if cache is not None:
            eval_loader = ThreadedBatchLoader(
                eval_ds, BatchSampler(SequentialSampler(eval_ds), bs, drop_last=False), collate_fn,
                num_workers=workers, pin_memory=(device.type == "cuda"), prefetch_batches=4,
            )
        else:
            eval_loader = DataLoader(
                eval_ds, batch_size=bs, shuffle=False, num_workers=args.num_workers or 0,
                collate_fn=collate_fn, pin_memory=(device.type == "cuda"),
            )
        tf_metrics = evaluate_teacher_forcing(model, eval_loader, vocab, device, amp_dtype)
        report = {
            "checkpoint": str(args.eval_only),
            "split": args.eval_split,
            "teacher_forcing": tf_metrics,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    max_pct = tcfg_yaml.get("max_pct_over_5ms", 5.0)
    max_pct_val = float(max_pct) if max_pct is not None else None

    print(f"[Stage 3] Device={device}, AMP={amp_dtype}, RunDir={run_dir}")
    t_load0 = time.perf_counter()
    train_charts = load_chart_items(
        manifest_path=processed_dir / "manifest.jsonl",
        feature_index_path=features_dir / "feature_index.json",
        features_dir=features_dir,
        tokens_npz_path=processed_dir / "tokens.npz",
        vocab=vocab,
        splits=["train"],
        limit=args.limit_charts,
        max_pct_over_5ms=max_pct_val,
        precompute_mirror=True,
        min_constant=float(min_constant) if min_constant is not None else None,
        max_constant=float(max_constant) if max_constant is not None else None,
        compact_stationary_arcs=compact_stat_arcs,
        sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
    )
    val_charts = load_chart_items(
        manifest_path=processed_dir / "manifest.jsonl",
        feature_index_path=features_dir / "feature_index.json",
        features_dir=features_dir,
        tokens_npz_path=processed_dir / "tokens.npz",
        vocab=vocab,
        splits=["val"],
        max_pct_over_5ms=max_pct_val,
        precompute_mirror=False,
        min_constant=float(min_constant) if min_constant is not None else None,
        max_constant=float(max_constant) if max_constant is not None else None,
        compact_stationary_arcs=compact_stat_arcs,
        sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
    )
    cal_manifest = tcfg_yaml.get("calibration_manifest")
    cal_specs = []
    if cal_manifest:
        cal_specs = [json.loads(line) for line in Path(cal_manifest).read_text(encoding="utf-8").splitlines()]
        cal_specs = [spec for spec in cal_specs if spec["split_role"] == "cal"]
        keys = {spec["chart_key"] for spec in cal_specs}
        val_charts = [ch for ch in val_charts if ch.chart_key in keys]
        if not keys or keys != {ch.chart_key for ch in val_charts} or wcfg.window_bars != 16:
            raise ValueError(f"Training validation set does not match {cal_manifest} (16 bars required)")
    if args.limit_charts is not None:
        train_charts = train_charts[: args.limit_charts]
        val_charts = val_charts[: args.limit_charts]

    aug_cfg = AugmentationConfig(
        mirror_prob=float(tcfg_yaml.get("mirror_prob", 0.5)),
        random_bar_jitter=bool(tcfg_yaml.get("random_bar_jitter", True)),
        audio_noise_std=float(tcfg_yaml.get("audio_noise_std", 0.02)),
        feature_drop_prob=float(tcfg_yaml.get("feature_drop_prob", 0.05)),
        time_mask_num=int(tcfg_yaml.get("time_mask_num", 2)),
        time_mask_max_frames=int(tcfg_yaml.get("time_mask_max_frames", 4)),
        history_drop_prob=float(tcfg_yaml.get("history_drop_prob", 0.0)),
        history_corrupt_prob=float(tcfg_yaml.get("history_corrupt_prob", 0.0)),
        standalone_empty_carry_prob=float(tcfg_yaml.get("standalone_empty_carry_prob", 0.0)),
        p3_ctx_pred_prob=float(tcfg_yaml.get("p3_ctx_pred_prob", 0.0)),
        p3_raw_onset_drop_prob=float(tcfg_yaml.get("p3_raw_onset_drop_prob", 0.0)),
        p3_raw_onset_noise_std=float(tcfg_yaml.get("p3_raw_onset_noise_std", 0.0)),
        p3_raw_onset_fp_prob=float(tcfg_yaml.get("p3_raw_onset_fp_prob", 0.0)),
        **tcfg_yaml.get("soft_augmentation", {}),
    )
    cache_files = int(tcfg_yaml.get("feature_cache_files", 64))
    batch_size = int(tcfg_yaml.get("batch_size", 24))
    grad_accum = max(1, int(tcfg_yaml.get("grad_accum_steps", 2)))
    num_workers = int(tcfg_yaml.get("num_workers", 2))
    const_weight_rules = tcfg_yaml.get("constant_sampling_weights")
    sustain_weight_rules = tcfg_yaml.get("sustain_sampling_weights")
    train_sampler = None

    use_ram_cache = bool(tcfg_yaml.get("ram_cache", is_whole_song_train) and not args.no_ram_cache)
    use_gpu_aug = bool(use_ram_cache and device.type == "cuda")
    ram_cache: WholeSongRAMCache | None = None

    if use_ram_cache:
        ram_cache = WholeSongRAMCache(
            list(train_charts) + list(val_charts), precompute_ssm=is_whole_song_train,
            num_workers=max(4, num_workers),
        )
    if is_whole_song_train:
        assert ws_cfg is not None and sustain_dir is not None
        # Sort validation charts by length so batched validation minimizes padding waste
        val_charts_sorted = sorted(val_charts, key=lambda ch: (ch.num_bars, ch.chart_key))
        train_ds = ArcaeaWholeSongDataset(
            train_charts,
            vocab=vocab,
            cfg=ws_cfg,
            training=True,
            aug_cfg=aug_cfg,
            feature_cache_files=cache_files,
            seed=seed,
            sustain_dir=sustain_dir,
            rhythm_cache_dir=rhythm_cache_dir,
            pred_sustain_dir=pred_sustain_dir,
            ram_cache=ram_cache,
            gpu_augment=use_gpu_aug,
        )
        val_ds = ArcaeaWholeSongDataset(
            val_charts_sorted,
            vocab=vocab,
            cfg=replace(ws_cfg, compute_lag1_targets=False, compute_subbar_loop_targets=False, bar_repeat_corrupt_prob=0.0),
            training=False,
            feature_cache_files=cache_files,
            seed=seed,
            sustain_dir=sustain_dir,
            rhythm_cache_dir=rhythm_cache_dir,
            ram_cache=ram_cache,
            gpu_augment=use_gpu_aug,
        )
        collate_fn = partial(collate_whole_song_batch, pad_id=vocab.pad_id)
        bpm_weight_rules = tcfg_yaml.get("bpm_sampling_weights")
        complexity_weight_rules = tcfg_yaml.get("complexity_sampling_weights")
        if const_weight_rules or bpm_weight_rules or complexity_weight_rules:
            song_weights = compute_whole_song_sample_weights(
                train_ds,
                const_weight_rules,
                max_song_weight_ratio=float(tcfg_yaml.get("max_song_weight_ratio", 3.0)),
                bpm_weights=bpm_weight_rules,
                complexity_weights=complexity_weight_rules,
            )
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(song_weights, dtype=torch.double),
                num_samples=len(song_weights),
                replacement=True,
            )
            print(
                f"[Stage 3] Whole-song weighted sampler enabled: const={const_weight_rules} | "
                f"bpm={bpm_weight_rules} | complexity={complexity_weight_rules} | "
                f"min/median/max={min(song_weights):.3f}/{np.median(song_weights):.3f}/{max(song_weights):.3f} "
                f"hits={train_ds.sg_hits} "
                f"mean_w={sum(song_weights)/max(1,len(song_weights)):.2f}"
            )
        n_masked_tr = sum(1 for ch in train_charts if ch.invalid_ticks)
        print(
            f"[Stage 3] Loaded whole-song charts in {time.perf_counter() - t_load0:.2f}s | "
            f"train={len(train_charts)} charts ({n_masked_tr} w/ invalid_ticks preserved) | "
            f"val={len(val_charts)} charts | max_bars={ws_cfg.max_bars}, max_dec_len={ws_cfg.max_dec_len}, "
            f"full_prob={ws_cfg.full_song_prob:.2f}, crop={ws_cfg.crop_min_bars}-{ws_cfg.crop_max_bars}b, "
            f"ctx=({ws_cfg.crop_ctx_left_bars},{ws_cfg.crop_ctx_right_bars})b, chunk_bars={chunk_bars}, "
            f"p3_pred={pred_sustain_dir} (prob={ws_cfg.p3_ctx_pred_prob:.2f}), "
            f"echo_min_sim={mcfg.echo_min_sim:.2f}, echo_min_lag={mcfg.echo_min_lag_bars}, bar_rep_p={ws_cfg.bar_repeat_corrupt_prob:.2f}, "
            f"in_corrupt={ws_cfg.input_corrupt_prob:.2f}"
        )
    else:
        train_ds = ArcaeaWindowDataset(
            train_charts,
            vocab=vocab,
            wcfg=wcfg,
            ram_cache=ram_cache,
            gpu_augment=use_gpu_aug,
            training=True,
            aug_cfg=aug_cfg,
            feature_cache_files=cache_files,
            seed=seed,
            sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
            rhythm_cache_dir=rhythm_cache_dir if wcfg.sustain_conditioned else None,
            pred_sustain_dir=pred_sustain_dir if wcfg.sustain_conditioned else None,
        )
        val_ds = ArcaeaWindowDataset(
            val_charts,
            vocab=vocab,
            wcfg=wcfg,
            ram_cache=ram_cache,
            gpu_augment=use_gpu_aug,
            training=False,
            feature_cache_files=cache_files,
            seed=seed,
            sustain_dir=sustain_dir if wcfg.sustain_conditioned else None,
            rhythm_cache_dir=rhythm_cache_dir if wcfg.sustain_conditioned else None,
        )
        print(
            f"[Stage 3] Loaded charts in {time.perf_counter() - t_load0:.2f}s | "
            f"train={len(train_charts)} charts ({len(train_ds)} windows, 2x mirror) | "
            f"val={len(val_charts)} charts ({len(val_ds)} windows) | "
            f"window={wcfg.window_bars}b, hist={wcfg.history_bars}b, compact_arcs={compact_stat_arcs}"
        )
        collate_fn = partial(collate_window_batch, pad_id=vocab.pad_id)
        if const_weight_rules or (wcfg.sustain_conditioned and sustain_weight_rules):
            if wcfg.sustain_conditioned and sustain_weight_rules:
                win_weights = compute_v4_window_sample_weights(
                    train_ds,
                    const_weight_rules,
                    sustain_weight_rules,
                    max_song_weight_ratio=float(tcfg_yaml.get("max_song_weight_ratio", 3.0)),
                )
            else:
                win_weights = compute_window_sample_weights(train_ds, const_weight_rules)
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(win_weights, dtype=torch.double),
                num_samples=len(win_weights),
                replacement=True,
            )
            print(
                f"[Stage 3] Weighted sampler enabled: const={const_weight_rules} sustain={sustain_weight_rules} | "
                f"mean_w={sum(win_weights)/max(1,len(win_weights)):.2f}"
            )

    val_batch_size = int(tcfg_yaml.get("val_batch_size", batch_size))
    if use_ram_cache:
        sampler = train_sampler if train_sampler is not None else RandomSampler(train_ds)
        train_loader = ThreadedBatchLoader(
            train_ds, BatchSampler(sampler, batch_size, drop_last=False), collate_fn,
            num_workers=max(2, num_workers), pin_memory=(device.type == "cuda"), prefetch_batches=8,
        )
        val_loader = ThreadedBatchLoader(
            val_ds, BatchSampler(SequentialSampler(val_ds), val_batch_size, drop_last=False), collate_fn,
            num_workers=max(2, num_workers), pin_memory=(device.type == "cuda"), prefetch_batches=4,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_fn,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_fn,
            drop_last=False,
        )

    model = ShirabeModel(mcfg).to(device)
    use_grad_ckpt = bool(tcfg_yaml.get("gradient_checkpointing", False))
    ckpt_min_tokens = (
        int(args.checkpoint_min_tokens)
        if args.checkpoint_min_tokens is not None
        else int(tcfg_yaml.get("checkpoint_min_tokens", 3400 if (is_whole_song_train and use_grad_ckpt) else 0))
    )
    if use_grad_ckpt:
        model.set_gradient_checkpointing(True, encoder=(not is_whole_song_train))
    n_params = model.num_parameters()
    print(
        f"[Stage 3] Model parameters: {n_params:,} ({n_params / 1e6:.2f}M) | vocab={vocab.vocab_size} | "
        f"whole_song={mcfg.whole_song} ckpt={use_grad_ckpt} (min_tok={ckpt_min_tokens}, enc_ckpt={model.enc_gradient_checkpointing}) "
        f"ram_cache={use_ram_cache} val_bs={val_batch_size}"
    )

    epochs = int(tcfg_yaml.get("epochs", 30))
    base_lr = float(tcfg_yaml.get("lr", 3e-4))
    min_lr = float(tcfg_yaml.get("min_lr", 1e-5))
    weight_decay = float(tcfg_yaml.get("weight_decay", 0.05))
    grad_clip = float(tcfg_yaml.get("grad_clip", 1.0))
    label_smoothing = float(tcfg_yaml.get("label_smoothing", 0.05))
    if mcfg.rhythm_conditioned:
        x_cal_cfg = build_x_calibration_config_from_yaml({"train": tcfg_yaml})
        x_tables = build_x_calibration_tables(vocab, x_cal_cfg, device)
    if mcfg.sustain_conditioned:
        ac_yaml = dict(tcfg_yaml.get("arc_calibration", {}))
        arc_cal_cfg = ArcCalibrationConfig(
            arc_x_smooth_eps=float(ac_yaml.get("arc_x_smooth_eps", 0.08)),
            arc_x_smooth_sigma=float(ac_yaml.get("arc_x_smooth_sigma", 1.2)),
            arc_x_dist_weight=float(ac_yaml.get("arc_x_dist_weight", 0.30)),
            arc_y_smooth_eps=float(ac_yaml.get("arc_y_smooth_eps", 0.08)),
            arc_y_smooth_sigma=float(ac_yaml.get("arc_y_smooth_sigma", 1.0)),
            arc_y_dist_weight=float(ac_yaml.get("arc_y_dist_weight", 0.30)),
            dist_min_count=int(ac_yaml.get("dist_min_count", 4)),
            role_loss_weight=float(tcfg_yaml.get("role_loss_weight", 0.50)),
            local_hold_excess_weight=float(ac_yaml.get("local_hold_excess_weight", 0.0)),
            arc_three_x_excess_weight=float(ac_yaml.get("arc_three_x_excess_weight", 0.0)),
            arc_extreme_y_excess_weight=float(ac_yaml.get("arc_extreme_y_excess_weight", 0.0)),
        )
        arc_tables = build_arc_calibration_tables(vocab, arc_cal_cfg, device)
    lag1_yaml = dict(tcfg_yaml.get("lag1_same_copy", {}))
    lag1_cal_cfg = Lag1SameCopyConfig(
        weight=float(lag1_yaml.get("weight", 0.0)),
        min_count=int(lag1_yaml.get("min_count", 4)),
        lo_aud_sharp_thresh=float(lag1_yaml.get("lo_aud_sharp_thresh", 0.1875)),
        hi_rhy_f1_thresh=float(lag1_yaml.get("hi_rhy_f1_thresh", 0.60)),
        non_copy_margin=float(lag1_yaml.get("non_copy_margin", 0.08)),
        hi_lo_weight=float(lag1_yaml.get("hi_lo_weight", 1.0)),
        non_copy_weight=float(lag1_yaml.get("non_copy_weight", 1.0)),
        all_excess_weight=float(lag1_yaml.get("all_excess_weight", 0.5)),
        sky_x_band_bins=int(lag1_yaml.get("sky_x_band_bins", 2)),
        skip_center_x=bool(lag1_yaml.get("skip_center_x", True)),
    )
    lag1_tables = (
        build_lag1_same_copy_tables(vocab, lag1_cal_cfg, device)
        if (mcfg.sustain_conditioned and lag1_cal_cfg.weight > 0.0)
        else None
    )
    subbar_yaml = dict(tcfg_yaml.get("subbar_loop", {}))
    subbar_cal_cfg = SubbarLoopConfig(
        weight=float(subbar_yaml.get("weight", 0.0)),
        min_count=int(subbar_yaml.get("min_count", 4)),
        max_gap_ticks=int(subbar_yaml.get("max_gap_ticks", 48)),
        tap_weight=float(subbar_yaml.get("tap_weight", 1.0)),
        arc_osc_weight=float(subbar_yaml.get("arc_osc_weight", 1.5)),
        arc_x_band_bins=int(subbar_yaml.get("arc_x_band_bins", 1)),
        arc_min_move_bins=int(subbar_yaml.get("arc_min_move_bins", 2)),
    )
    subbar_tables = (
        build_subbar_loop_tables(vocab, subbar_cal_cfg, device)
        if (mcfg.sustain_conditioned and subbar_cal_cfg.weight > 0.0)
        else None
    )
    lag01_l2_weight = float(tcfg_yaml.get("lag01_l2_weight", 0.0))
    lag01_cap = float(tcfg_yaml.get("lag01_cap", 0.30))

    sustain_head_lr_scale = float(tcfg_yaml.get("sustain_head_lr_scale", 10.0))
    new_lr_scale = float(tcfg_yaml.get("new_lr_scale", 5.0))
    gate_lr_scale = float(tcfg_yaml.get("gate_lr_scale", 100.0))
    local_gate_lr_scale = tcfg_yaml.get("local_gate_lr_scale", None)
    if local_gate_lr_scale is not None:
        local_gate_lr_scale = float(local_gate_lr_scale)
    save_epochs = {int(e) for e in tcfg_yaml.get("save_epochs", ())}
    optimizer = build_optimizer(
        model,
        lr=base_lr,
        weight_decay=weight_decay,
        sustain_head_lr_scale=sustain_head_lr_scale,
        new_lr_scale=new_lr_scale,
        gate_lr_scale=gate_lr_scale,
        local_gate_lr_scale=local_gate_lr_scale,
    )
    if mcfg.whole_song:
        grp_summary = [
            f"scale={pg['lr_scale']:g}(lr={pg['lr']:.2e},wd={pg['weight_decay']:g},n={sum(p.numel() for p in pg['params']):,})"
            for pg in optimizer.param_groups
        ]
        print(f"[Stage 3] Optimizer groups: {' | '.join(grp_summary)}")

    steps_per_epoch_batches = (
        min(len(train_loader), args.max_steps_per_epoch)
        if args.max_steps_per_epoch is not None
        else len(train_loader)
    )
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch_batches / grad_accum))
    total_opt_steps = epochs * opt_steps_per_epoch
    warmup_steps = max(1, int(total_opt_steps * float(tcfg_yaml.get("warmup_ratio", 0.05))))

    start_epoch = 1
    global_opt_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    early_stop_patience = int(tcfg_yaml.get("early_stopping_patience", 0))
    early_stop_metric = "val_loss"

    init_notes = {}
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if mcfg.rhythm_conditioned and (ckpt["vocab_tokens"] != vocab.id_to_token
                                        or ModelConfig.from_dict(ckpt["model_config"]) != mcfg
                                        or WindowConfig(**ckpt["window_config"]) != wcfg):
            raise ValueError(f"V3 resume configuration mismatch in {args.resume}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if not mcfg.rhythm_conditioned:
            for group in optimizer.param_groups:
                group.setdefault("lr_scale", 1.0)
        start_epoch = int(ckpt["epoch"]) + 1
        global_opt_step = int(ckpt["global_opt_step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_without_improve = int(ckpt.get("epochs_without_improve", max(0, int(ckpt["epoch"]) - best_epoch)))
        print(
            f"[Train] Resumed from {args.resume} at epoch {start_epoch} "
            f"(best_val_loss={best_val_loss:.4f} @ ep {best_epoch}, no_improve={epochs_without_improve})"
        )
    elif args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if not vocab.has_struct_tokens and "vocab_tokens" in ckpt and ckpt["vocab_tokens"] != vocab.id_to_token:
            raise ValueError(f"Warm-start vocabulary mismatch in {args.init_from}")
        if vocab.has_struct_tokens:
            init_notes = model.load_v1_into_v1_1(ckpt, vocab.id_to_token)
        elif mcfg.whole_song:
            init_notes = model.load_pretrained_into_whole_song(ckpt, vocab.id_to_token)
        elif mcfg.sustain_conditioned:
            src_mcfg = ModelConfig.from_dict(ckpt["model_config"])
            if src_mcfg.sustain_conditioned:
                init_notes = model.load_v4_into_v4(ckpt, vocab.id_to_token)
            else:
                init_notes = model.load_v3_into_v4(ckpt, vocab.id_to_token)
        elif mcfg.enable_soft_hints:
            init_notes = model.load_v3_into_v3(ckpt, vocab.id_to_token)
        elif mcfg.rhythm_conditioned:
            init_notes = model.load_e7_into_v3(ckpt["model"])
        else:
            init_notes = model.load_pretrained_with_context_resize(ckpt["model"])
        print(f"[Train] Warm-started weights from {args.init_from} (notes={init_notes})")

    history_path = run_dir / "history.jsonl"
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    t_train_start = time.perf_counter()
    epochs_completed = start_epoch - 1
    early_stopped = False

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        grad_norms = []
        time_grad_norms = []
        train_loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        train_tok_count_t = torch.zeros((), dtype=torch.long, device=device)
        x_dist_sum = 0.0
        x_3pt_sum = 0.0
        x_count = 0
        center_rep_sum = 0.0
        local_hold_sum = 0.0
        lag1_copy_sum = 0.0
        lag1_hilo_sum = 0.0
        lag1_nc_sum = 0.0
        lag1_count_sum = 0.0
        conditional_sums = {}
        subbar_loop_sum = 0.0
        subbar_tap_sum = 0.0
        subbar_arc_sum = 0.0
        arc_x_dist_sum = 0.0
        arc_3pt_x_sum = 0.0
        arc_y_dist_sum = 0.0
        arc_01_y_sum = 0.0
        role_loss_sum = 0.0
        struct_ce_sum = 0.0
        role_correct_sum = 0.0
        role_count_sum = 0.0
        mode_counts = torch.zeros(3, dtype=torch.long)
        sustain_counts = torch.zeros_like(mode_counts)
        sustain_ids = torch.tensor([*vocab.hold_start_map, *vocab.arc_start_map])
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader),
            total=steps_per_epoch_batches,
            desc=f"Epoch {epoch:02d}/{epochs:02d}",
            leave=False,
        )
        for batch_idx, batch in pbar:
            if args.max_steps_per_epoch is not None and batch_idx >= args.max_steps_per_epoch:
                break

            if mcfg.rhythm_conditioned:
                modes = batch["window_mode"]
                mode_counts += torch.bincount(modes, minlength=3)
                starts = torch.isin(batch["labels"], sustain_ids).sum(1)
                sustain_counts.scatter_add_(0, modes, starts)
            acoustic = batch["acoustic"].to(device, non_blocking=True)
            mert = batch["mert"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            if use_gpu_aug:
                acoustic, mert = apply_gpu_audio_augment_(acoustic, mert, meta, aug_cfg)
            else:
                if acoustic.dtype != torch.float32:
                    acoustic = acoustic.float()
                if mert.dtype != torch.float32:
                    mert = mert.float()
            enc_region_ids = batch["enc_region_ids"].to(device, non_blocking=True)
            enc_padding_mask = batch["enc_padding_mask"].to(device, non_blocking=True)
            dec_input_ids = batch["dec_input_ids"].to(device, non_blocking=True)
            dec_segment_ids = batch["dec_segment_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            const_ids = batch["const_ids"].to(device, non_blocking=True)

            if use_grad_ckpt and is_whole_song_train and ckpt_min_tokens > 0:
                model.set_gradient_checkpointing(dec_input_ids.size(1) > ckpt_min_tokens, encoder=False)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if mcfg.sustain_conditioned:
                    if chunk_bars > 0:
                        logits, role_logits, tok_bar = model(
                            acoustic=acoustic,
                            mert=mert,
                            meta=meta,
                            enc_region_ids=enc_region_ids,
                            enc_padding_mask=enc_padding_mask,
                            dec_input_ids=dec_input_ids,
                            dec_segment_ids=dec_segment_ids,
                            plan=PlanBatch.from_batch(batch, device),
                            const_ids=const_ids,
                            return_role_logits=True,
                            return_tok_bar=True,
                        )
                    else:
                        logits, role_logits = model(
                            acoustic=acoustic,
                            mert=mert,
                            meta=meta,
                            enc_region_ids=enc_region_ids,
                            enc_padding_mask=enc_padding_mask,
                            dec_input_ids=dec_input_ids,
                            dec_segment_ids=dec_segment_ids,
                            plan=PlanBatch.from_batch(batch, device),
                            const_ids=const_ids,
                            return_role_logits=True,
                        )
                        tok_bar = None
                    weights = batch["arc_chain_weight"].to(device, non_blocking=True)
                    lag1_targets = (
                        {
                            k: batch[k].to(device, non_blocking=True)
                            for k in ("lag1_group", "lag1_same_bits", "lag1_prev_x", "lag1_y_same", "lag1_hi_rhy_lo_aud")
                        }
                        if lag1_tables is not None
                        else None
                    )
                    subbar_targets = (
                        {
                            k: batch[k].to(device, non_blocking=True)
                            for k in ("subbar_group", "subbar_target_idx", "subbar_y_loop")
                        }
                        if subbar_tables is not None
                        else None
                    )
                    loss, aux = compute_v4_training_loss(
                        logits,
                        dec_input_ids,
                        labels,
                        weights,
                        label_smoothing,
                        x_cal_cfg,
                        x_tables,
                        arc_cal_cfg,
                        arc_tables,
                        role_logits=role_logits,
                        role_targets=batch["role_targets"].to(device, non_blocking=True),
                        role_legal_mask=batch["role_legal_mask"].to(device, non_blocking=True),
                        other_onset_mask=batch["other_onset_mask"].to(device, non_blocking=True),
                        tok_bar=tok_bar,
                        chunk_bars=chunk_bars,
                        arctap_fast_single_mask=(batch["arctap_fast_single_mask"].to(device)
                                                 if x_cal_cfg.fast_enabled else None),
                        lag1_cfg=lag1_cal_cfg if lag1_tables is not None else None,
                        lag1_tables=lag1_tables,
                        lag1_targets=lag1_targets,
                        subbar_cfg=subbar_cal_cfg if subbar_tables is not None else None,
                        subbar_tables=subbar_tables,
                        subbar_targets=subbar_targets,
                    )
                    if lag01_l2_weight > 0.0 and mcfg.whole_song:
                        lag_terms = [
                            F.relu(dl.lag_bias_emb.weight[:2].float() - lag01_cap).square().mean()
                            for dl in model.dec_layers
                            if getattr(dl, "lag_bias_emb", None) is not None
                        ]
                        if lag_terms:
                            loss = loss + lag01_l2_weight * (sum(lag_terms) / len(lag_terms))
                    x_dist_sum += aux["arctap_x_dist_loss"].detach()
                    if x_cal_cfg.fast_enabled or x_cal_cfg.floor_y_excess_weight:
                        for k, v in aux.items():
                            if k.startswith(("arctap_fast_single_", "arctap_floor_y_")):
                                conditional_sums[k] = conditional_sums.get(k, 0.) + v.detach()
                    x_3pt_sum += aux["arctap_3pt_excess_loss"].detach()
                    x_count += aux["arctap_x_count"]
                    center_rep_sum += aux["center_repeat_loss"].detach()
                    local_hold_sum += aux["local_hold_excess_loss"].detach()
                    lag1_copy_sum += aux["lag1_same_copy_loss"].detach()
                    lag1_hilo_sum += aux["lag1_hi_lo_loss"].detach()
                    lag1_nc_sum += aux["lag1_non_copy_loss"].detach()
                    lag1_count_sum += aux["lag1_count"].detach()
                    subbar_loop_sum += aux["subbar_loop_loss"].detach()
                    subbar_tap_sum += aux["subbar_tap_loop_loss"].detach()
                    subbar_arc_sum += aux["subbar_arc_osc_loss"].detach()
                    arc_x_dist_sum += aux["arc_x_dist_loss"].detach()
                    arc_3pt_x_sum += aux["arc_3pt_x_excess_loss"].detach()
                    arc_y_dist_sum += aux["arc_y_dist_loss"].detach()
                    arc_01_y_sum += aux["arc_01_y_excess_loss"].detach()
                    role_loss_sum += aux["role_loss"].detach()
                    role_correct_sum += aux["role_correct"].detach()
                    role_count_sum += aux["role_count"].detach()
                else:
                    logits = model(
                        acoustic=acoustic,
                        mert=mert,
                        meta=meta,
                        enc_region_ids=enc_region_ids,
                        enc_padding_mask=enc_padding_mask,
                        dec_input_ids=dec_input_ids,
                        dec_segment_ids=dec_segment_ids,
                        plan=PlanBatch.from_batch(batch, device) if mcfg.rhythm_conditioned else None,
                        const_ids=const_ids,
                    )
                    if mcfg.rhythm_conditioned:
                        loss, aux = compute_v3_training_loss(
                            logits, dec_input_ids, labels, None, label_smoothing, x_cal_cfg, x_tables,
                        )
                        x_dist_sum += aux["arctap_x_dist_loss"].detach()
                        x_count += aux["arctap_x_count"]
                    else:
                        loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                            ignore_index=IGNORE_INDEX, label_smoothing=label_smoothing,
                        )

            if struct_ce_weight > 0:
                struct_ce = struct_ce_loss(logits, labels, struct_weights)
                loss = loss + struct_ce_weight * struct_ce
                struct_ce_sum += struct_ce.detach()
            n_valid_t = (labels != IGNORE_INDEX).sum()
            train_loss_sum_t += loss.detach().double() * n_valid_t.double()
            train_tok_count_t += n_valid_t

            scaled_loss = loss / float(grad_accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step_boundary = ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) == steps_per_epoch_batches)
            if is_step_boundary:
                loss_val = float(loss.detach().item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite training loss ({loss_val}) at epoch {epoch}, batch {batch_idx}")
                cur_lr = lr_for_step(global_opt_step, total_opt_steps, warmup_steps, base_lr, min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg["lr_scale"]

                if use_scaler:
                    scaler.unscale_(optimizer)
                if model.decoder_time is not None:
                    time_grad_norms.append(torch.stack([
                        p.grad.norm() for p in model.decoder_time.parameters()
                    ]).norm().detach())
                grad_norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).detach())
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                pbar.set_postfix(loss=f"{loss_val:.3f}", lr=f"{cur_lr:.2e}")

        peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        train_tok_count = int(train_tok_count_t.item())
        train_loss_sum = float(train_loss_sum_t.item())
        train_sec = time.perf_counter() - ep_t0
        train_loss = train_loss_sum / max(1, train_tok_count)
        tf_metrics = evaluate_teacher_forcing(
            model, val_loader, vocab, device, amp_dtype,
            (x_cal_cfg, x_tables, chunk_bars) if is_whole_song_train and
            (x_cal_cfg.fast_enabled or x_cal_cfg.floor_y_excess_weight) else None)
        ep_sec = time.perf_counter() - ep_t0

        is_best = tf_metrics["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = tf_metrics["val_loss"]
            best_epoch = epoch
            if early_stop_metric == "val_loss":
                epochs_without_improve = 0
        elif early_stop_metric == "val_loss":
            epochs_without_improve += 1
        epochs_completed = epoch

        record: dict[str, Any] = {
            "epoch": epoch,
            "global_opt_step": global_opt_step,
            "lr": optimizer.param_groups[-1]["lr"],
            "group_lrs": {str(pg["lr_scale"]): pg["lr"] for pg in optimizer.param_groups},
            "train_loss": train_loss,
            "train_sec": round(train_sec, 3),
            "val_sec": round(ep_sec - train_sec, 3),
            "train_tokens_per_sec": round(train_tok_count / train_sec, 2),
            "train_peak_cuda_bytes": peak_bytes,
            "grad_norm_mean": torch.stack(grad_norms).mean().item(),
            "time_grad_norm_mean": torch.stack(time_grad_norms).mean().item() if time_grad_norms else None,
            **tf_metrics,
            "epoch_sec": round(ep_sec, 2),
            "is_best": is_best,
            "early_stopping_metric": early_stop_metric,
            "epochs_without_improve": epochs_without_improve,
        }

        if struct_ce_weight > 0:
            record["struct_ce_loss"] = float(struct_ce_sum) / steps_per_epoch_batches
        if mcfg.rhythm_conditioned:
            record["arctap_x_dist_loss"] = float(x_dist_sum) / steps_per_epoch_batches
            record["arctap_x_count"] = int(x_count)
            record["window_modes"] = {
                mode: {"count": int(n), "sustain_starts": int(count)}
                for mode, n, count in zip(("continuation", "final", "standalone"), mode_counts, sustain_counts)
            }
        if mcfg.sustain_conditioned:
            record["arc_x_dist_loss"] = float(arc_x_dist_sum) / steps_per_epoch_batches
            record["arc_y_dist_loss"] = float(arc_y_dist_sum) / steps_per_epoch_batches
            if conditional_sums:
                metrics = _conditional_summary(conditional_sums, steps_per_epoch_batches)
                record.update(metrics)
                print("Conditional ArcTap train", metrics, "val", {k: tf_metrics["val_"+k] for k in metrics})
            record["arctap_3pt_excess_loss"] = float(x_3pt_sum) / steps_per_epoch_batches
            record["arc_3pt_x_excess_loss"] = float(arc_3pt_x_sum) / steps_per_epoch_batches
            record["arc_01_y_excess_loss"] = float(arc_01_y_sum) / steps_per_epoch_batches
            record["center_repeat_loss"] = float(center_rep_sum) / steps_per_epoch_batches
            record["local_hold_excess_loss"] = float(local_hold_sum) / steps_per_epoch_batches
            if lag1_tables is not None:
                record["lag1_same_copy_loss"] = float(lag1_copy_sum) / steps_per_epoch_batches
                record["lag1_hi_lo_loss"] = float(lag1_hilo_sum) / steps_per_epoch_batches
                record["lag1_non_copy_loss"] = float(lag1_nc_sum) / steps_per_epoch_batches
                record["lag1_count"] = int(lag1_count_sum)
            if subbar_tables is not None:
                record["subbar_loop_loss"] = float(subbar_loop_sum) / steps_per_epoch_batches
                record["subbar_tap_loop_loss"] = float(subbar_tap_sum) / steps_per_epoch_batches
                record["subbar_arc_osc_loss"] = float(subbar_arc_sum) / steps_per_epoch_batches
            record["role_loss"] = float(role_loss_sum) / steps_per_epoch_batches
            record["role_count"] = int(role_count_sum)
            record["role_acc"] = (
                float(role_correct_sum) / float(role_count_sum) if float(role_count_sum) > 0 else None
            )
        if mcfg.whole_song:
            record["gate_stats"] = _collect_gate_stats(model)

        will_early_stop = early_stop_patience > 0 and epochs_without_improve >= early_stop_patience

        last_payload = {
            "epoch": epoch,
            "global_opt_step": global_opt_step,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_without_improve": epochs_without_improve,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": mcfg.to_dict(),
            "window_config": asdict(wcfg),
            "whole_song_config": asdict(ws_cfg) if ws_cfg is not None else None,
            "train_config": tcfg_yaml,
            "vocab_tokens": vocab.id_to_token,
            "metrics": record,
        }
        save_checkpoint_atomic(run_dir / "last.pt", last_payload)
        if is_best:
            # Strip optimizer state from best.pt to cut checkpoint size by ~65%
            best_payload = {k: v for k, v in last_payload.items() if k != "optimizer"}
            save_checkpoint_atomic(run_dir / "best.pt", best_payload)
        if epoch in save_epochs:
            ep_payload = {k: v for k, v in last_payload.items() if k != "optimizer"}
            save_checkpoint_atomic(run_dir / f"epoch_{epoch:02d}.pt", ep_payload)

        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(record, ensure_ascii=False) + "\n")

        msg = (
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={tf_metrics['val_loss']:.4f} "
            f"ppl={tf_metrics['val_ppl']:.3f} | acc={tf_metrics['val_acc']*100:.2f}% "
            f"(pos={tf_metrics['val_acc_pos']*100:.1f}%, note={tf_metrics['val_acc_note']*100:.1f}%, "
            f"coord={tf_metrics['val_acc_coord']*100:.1f}%)"
        )
        if vocab.has_struct_tokens:
            if struct_ce_weight > 0:
                msg += f" | struct_ce_loss={record['struct_ce_loss']:.4f}"
            counts = [tf_metrics["val_struct_pred_" + name.removeprefix("STRUCT_").lower()] for name in STRUCT_TOKENS]
            msg += (
                f" | STRUCT acc={tf_metrics['val_acc_struct']:.1%} macro={tf_metrics['val_struct_macro_recall']:.1%}"
                f" far={tf_metrics['val_struct_far_recall']:.1%} loc={tf_metrics['val_struct_loc_recall']:.1%}"
                f" pred[NEW,L1,L2,L4,L8,FAR,VAR]={counts}"
            )
        if mcfg.rhythm_conditioned:
            msg += f" | arctap_x_dist_loss={record['arctap_x_dist_loss']:.5f}"
        if mcfg.sustain_conditioned:
            r_acc = record.get("role_acc")
            r_str = f"{r_acc*100:.1f}%" if r_acc is not None else "n/a"
            msg += (
                f" | arc_xy_js=({record['arc_x_dist_loss']:.4f},{record['arc_y_dist_loss']:.4f})"
                f" | c_rep={record['center_repeat_loss']:.4f} loc_h={record['local_hold_excess_loss']:.4f}"
                + (
                    f" lag1={record['lag1_same_copy_loss']:.4f}(hl={record['lag1_hi_lo_loss']:.4f},nc={record['lag1_non_copy_loss']:.4f})"
                    if lag1_tables is not None
                    else ""
                )
                + (
                    f" subbar={record['subbar_loop_loss']:.4f}(t={record['subbar_tap_loop_loss']:.4f},a={record['subbar_arc_osc_loss']:.4f})"
                    if subbar_tables is not None
                    else ""
                )
                + (
                    f" 3pt=({record['arctap_3pt_excess_loss']:.4f},{record['arc_3pt_x_excess_loss']:.4f})"
                    if (x_cal_cfg.three_point_excess_weight > 0.0 or arc_cal_cfg.arc_three_x_excess_weight > 0.0)
                    else ""
                )
                + f" | role_acc={r_str}"
            )
        if mcfg.whole_song and record.get("gate_stats"):
            gs = record["gate_stats"]
            msg += " | gates(" + ",".join(f"{k}={v:.3f}" for k, v in gs.items()) + ")"
        if is_best:
            msg += " *BEST*"
        print(msg, flush=True)

        if will_early_stop:
            early_stopped = True
            print(
                f"[Train] Early stopping triggered at epoch {epoch} "
                f"(no val_loss improvement for {epochs_without_improve} epochs; best @ epoch {best_epoch}).",
                flush=True,
            )
            break

    best_ckpt_path = run_dir / "best.pt"
    summary = {
        "run_name": str(tcfg_yaml.get("run_name")),
        "device": str(device),
        "precision": str(tcfg_yaml.get("precision")),
        "num_parameters": n_params,
        "model_config": mcfg.to_dict(),
        "init_from": str(args.init_from) if args.init_from else None,
        "init_notes": init_notes,
        "calibration_manifest": cal_manifest,
        "resume": str(args.resume) if args.resume else None,
        "train_charts": len(train_charts),
        "train_windows": len(train_ds),
        "val_charts": len(val_charts),
        "val_windows": len(val_ds),
        "epochs_completed": epochs_completed,
        "early_stopped": early_stopped,
        "early_stopping_metric": early_stop_metric,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(20.0, best_val_loss)),
        "total_elapsed_sec": round(time.perf_counter() - t_train_start, 2),
        "best_checkpoint": str(best_ckpt_path),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Train] Training finished in {summary['total_elapsed_sec']:.1f}s | Summary saved to {run_dir / 'train_summary.json'}")


if __name__ == "__main__":
    main()
