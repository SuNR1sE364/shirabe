"""Stage 2 dual-branch beat-aligned audio feature extraction (Demucs + MERT)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from .beat_grid import BeatGrid

STEM_ORDER: tuple[str, ...] = ("drums", "bass", "vocals", "other")
MELODIC_STEMS: tuple[str, ...] = ("vocals", "other")
MEL_BAND_RANGES: dict[str, tuple[float, float]] = {
    "drums": (30.0, 16000.0),
    "bass": (25.0, 4000.0),
    "vocals": (80.0, 12000.0),
    "other": (50.0, 16000.0),
}

N_MELS_PER_STEM = 16
N_ONSET_PER_STEM = 2
N_CHROMA_BINS = 12
N_PITCH_SCALARS = 2
ACOUSTIC_DIM = (
    len(STEM_ORDER) * N_MELS_PER_STEM
    + len(STEM_ORDER) * N_ONSET_PER_STEM
    + len(MELODIC_STEMS) * (N_CHROMA_BINS + N_PITCH_SCALARS)
)  # 64 + 8 + 28 = 100
MERT_DIM = 768
META_DIM = 8


@dataclass(frozen=True)
class FeatureConfig:
    demucs_model: str = "htdemucs"
    demucs_sample_rate: int = 44100
    demucs_shifts: int = 0
    demucs_overlap: float = 0.25
    stft_n_fft: int = 2048
    stft_hop_length: int = 256
    acoustic_frames_per_beat: int = 24
    beats_per_bar: int = 4
    mert_model: str = "m-a-p/MERT-v1-95M"
    mert_sample_rate: int = 24000
    mert_frames_per_beat: int = 12
    mert_layers: tuple[int, ...] = (6, 9, 12)
    mert_chunk_sec: float = 30.0
    mert_margin_sec: float = 3.0
    dtype: str = "float16"

    @property
    def acoustic_frames_per_bar(self) -> int:
        return self.acoustic_frames_per_beat * self.beats_per_bar

    @property
    def mert_frames_per_bar(self) -> int:
        return self.mert_frames_per_beat * self.beats_per_bar

    @property
    def np_dtype(self) -> np.dtype:
        if self.dtype == "float16":
            return np.dtype(np.float16)
        if self.dtype == "float32":
            return np.dtype(np.float32)
        raise ValueError(f"Unsupported feature dtype: {self.dtype!r}")

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "FeatureConfig":
        fcfg = cfg.get("features", {})
        gcfg = cfg.get("grid", {})
        return cls(
            demucs_model=str(fcfg.get("demucs_model", cls.demucs_model)),
            demucs_sample_rate=int(fcfg.get("demucs_sample_rate", cls.demucs_sample_rate)),
            demucs_shifts=int(fcfg.get("demucs_shifts", cls.demucs_shifts)),
            demucs_overlap=float(fcfg.get("demucs_overlap", cls.demucs_overlap)),
            stft_n_fft=int(fcfg.get("stft_n_fft", cls.stft_n_fft)),
            stft_hop_length=int(fcfg.get("stft_hop_length", cls.stft_hop_length)),
            acoustic_frames_per_beat=int(
                fcfg.get("acoustic_frames_per_beat", gcfg.get("ticks_per_beat", 24))
            ),
            beats_per_bar=int(gcfg.get("beats_per_bar", 4)),
            mert_model=str(fcfg.get("mert_model", cls.mert_model)),
            mert_sample_rate=int(fcfg.get("mert_sample_rate", cls.mert_sample_rate)),
            mert_frames_per_beat=int(fcfg.get("mert_frames_per_beat", cls.mert_frames_per_beat)),
            mert_layers=tuple(int(x) for x in fcfg.get("mert_layers", cls.mert_layers)),
            mert_chunk_sec=float(fcfg.get("mert_chunk_sec", cls.mert_chunk_sec)),
            mert_margin_sec=float(fcfg.get("mert_margin_sec", cls.mert_margin_sec)),
            dtype=str(fcfg.get("dtype", cls.dtype)),
        )


@dataclass
class DenseAudioFeatures:
    """High-resolution time-domain features extracted once per unique audio file."""

    acoustic_dense: np.ndarray       # (T_stft, 100) float32
    acoustic_times_sec: np.ndarray   # (T_stft,) float64
    mert_dense: np.ndarray           # (T_mert, 768) float32
    mert_times_sec: np.ndarray       # (T_mert,) float64
    audio_duration_sec: float


@dataclass
class AlignedFeatures:
    """Beat-synchronized dual-branch features aligned to a specific BeatGrid."""

    acoustic: np.ndarray  # (num_bars * 96, 100) float16/float32
    mert: np.ndarray      # (num_bars * 48, 768) float16/float32
    meta: np.ndarray      # (num_bars * 96, 8) float16/float32


def compute_grid_signature(
    audio_offset_ms: int,
    tick_shift: int,
    grid: BeatGrid,
) -> str:
    """Deterministic short hash identifying a unique (AudioOffset, tick_shift, BeatGrid)."""
    payload = {
        "audio_offset": int(audio_offset_ms),
        "tick_shift": int(tick_shift),
        "segments": [
            [
                round(float(s.start_ms), 2),
                round(float(s.bpm), 4),
                round(float(s.start_beat), 5),
                round(float(s.beats_per_bar), 3),
            ]
            for s in grid.segments
        ],
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def load_audio_stereo(audio_path: str | Path, target_sr: int = 44100) -> tuple[torch.Tensor, float]:
    """Decode OGG/WAV/FLAC audio via soundfile into stereo float32 tensor (2, N) at target_sr."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"Decoded empty or malformed audio from {path}: shape={data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite samples detected in decoded audio: {path}")

    duration_sec = float(data.shape[0]) / float(sr)
    if data.shape[1] == 1:
        stereo = np.repeat(data, 2, axis=1).T.copy()  # (2, N)
    elif data.shape[1] >= 2:
        stereo = data[:, :2].T.copy()  # (2, N)
    else:
        raise ValueError(f"Unsupported channel count {data.shape[1]} in {path}")

    wav = torch.from_numpy(stereo)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav, duration_sec


def resample_time_series(
    feat: np.ndarray,
    src_times_sec: np.ndarray,
    dst_times_sec: np.ndarray,
    audio_duration_sec: float,
) -> np.ndarray:
    """Linearly interpolate (T_src, D) features onto arbitrary dst_times_sec.

    Timestamps outside [0, audio_duration_sec] are strictly zero-padded.
    """
    if feat.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {feat.shape}")
    t_src = np.asarray(src_times_sec, dtype=np.float64)
    t_dst = np.asarray(dst_times_sec, dtype=np.float64)
    n_src, dim = feat.shape
    if n_src != len(t_src) or n_src < 2:
        raise ValueError(
            f"Invalid source timeline: feat.shape={feat.shape}, len(src_times_sec)={len(t_src)}"
        )

    out = np.zeros((len(t_dst), dim), dtype=np.float32)
    if len(t_dst) == 0:
        return out

    in_bounds = (t_dst >= 0.0) & (t_dst <= float(audio_duration_sec))
    if not np.any(in_bounds):
        return out

    t_valid = np.clip(t_dst[in_bounds], t_src[0], t_src[-1])
    idx_hi = np.searchsorted(t_src, t_valid, side="right")
    idx_hi = np.clip(idx_hi, 1, n_src - 1)
    idx_lo = idx_hi - 1

    dt = np.maximum(t_src[idx_hi] - t_src[idx_lo], 1e-12)
    alpha = ((t_valid - t_src[idx_lo]) / dt).astype(np.float32)[:, None]

    f_lo = feat[idx_lo]
    f_hi = feat[idx_hi]
    out[in_bounds] = (1.0 - alpha) * f_lo + alpha * f_hi
    return out


def build_meta_features(
    grid: BeatGrid,
    num_bars: int,
    tick_shift: int,
    audio_offset_ms: int,
    audio_duration_sec: float,
    ticks_per_beat: int = 24,
    beats_per_bar: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-tick meta features (num_bars * 96, 8) and exact audio timestamps (sec).

    Arcaea AudioOffset convention (empirically verified against official charts):
        t_audio_ms = t_chart_ms + AudioOffset
    """
    ticks_per_bar = ticks_per_beat * beats_per_bar
    n_frames = num_bars * ticks_per_bar
    if n_frames <= 0:
        raise ValueError(f"num_bars must be positive, got {num_bars}")

    k = np.arange(n_frames, dtype=np.float64)
    beats = (k - float(tick_shift)) / float(ticks_per_beat)
    t_chart_ms = grid.beats_to_ms_array(beats)
    t_audio_sec = (t_chart_ms + float(audio_offset_ms)) / 1000.0
    local_bpm = grid.bpms_at_beats_array(beats)

    pos = k % ticks_per_bar
    beat_pos = k % ticks_per_beat

    meta = np.empty((n_frames, META_DIM), dtype=np.float32)
    meta[:, 0] = np.log(np.clip(local_bpm, 20.0, 600.0) / 150.0).astype(np.float32)
    meta[:, 1] = np.sin(2.0 * np.pi * pos / float(ticks_per_bar)).astype(np.float32)
    meta[:, 2] = np.cos(2.0 * np.pi * pos / float(ticks_per_bar)).astype(np.float32)
    meta[:, 3] = np.sin(2.0 * np.pi * beat_pos / float(ticks_per_beat)).astype(np.float32)
    meta[:, 4] = np.cos(2.0 * np.pi * beat_pos / float(ticks_per_beat)).astype(np.float32)
    meta[:, 5] = np.clip(t_audio_sec / max(float(audio_duration_sec), 1e-3), 0.0, 1.0).astype(
        np.float32
    )
    meta[:, 6] = ((t_audio_sec >= 0.0) & (t_audio_sec <= float(audio_duration_sec))).astype(
        np.float32
    )
    meta[:, 7] = (k / max(1.0, float(n_frames - 1))).astype(np.float32)
    return meta, t_audio_sec


def align_dense_features(
    dense: DenseAudioFeatures,
    grid: BeatGrid,
    num_bars: int,
    tick_shift: int,
    audio_offset_ms: int,
    cfg: FeatureConfig,
) -> AlignedFeatures:
    """Align dense song features onto a BeatGrid's 24 fpb (acoustic/meta) & 12 fpb (MERT)."""
    if cfg.acoustic_frames_per_beat % cfg.mert_frames_per_beat != 0:
        raise ValueError(
            f"acoustic_frames_per_beat ({cfg.acoustic_frames_per_beat}) must be an integer "
            f"multiple of mert_frames_per_beat ({cfg.mert_frames_per_beat})"
        )
    stride = cfg.acoustic_frames_per_beat // cfg.mert_frames_per_beat

    meta_f32, t_audio_24_sec = build_meta_features(
        grid=grid,
        num_bars=num_bars,
        tick_shift=tick_shift,
        audio_offset_ms=audio_offset_ms,
        audio_duration_sec=dense.audio_duration_sec,
        ticks_per_beat=cfg.acoustic_frames_per_beat,
        beats_per_bar=cfg.beats_per_bar,
    )
    t_audio_12_sec = t_audio_24_sec[::stride]

    acoustic_f32 = resample_time_series(
        dense.acoustic_dense,
        dense.acoustic_times_sec,
        t_audio_24_sec,
        dense.audio_duration_sec,
    )
    mert_f32 = resample_time_series(
        dense.mert_dense,
        dense.mert_times_sec,
        t_audio_12_sec,
        dense.audio_duration_sec,
    )

    for name, arr in (("acoustic", acoustic_f32), ("mert", mert_f32), ("meta", meta_f32)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in aligned {name} features")

    target_dtype = cfg.np_dtype
    if target_dtype == np.float16:
        finfo = np.finfo(np.float16)
        acoustic = np.clip(acoustic_f32, -float(finfo.max), float(finfo.max)).astype(np.float16)
        mert = np.clip(mert_f32, -float(finfo.max), float(finfo.max)).astype(np.float16)
        meta = np.clip(meta_f32, -float(finfo.max), float(finfo.max)).astype(np.float16)
    else:
        acoustic = acoustic_f32.astype(np.float32)
        mert = mert_f32.astype(np.float32)
        meta = meta_f32.astype(np.float32)

    expected_24 = num_bars * cfg.acoustic_frames_per_bar
    expected_12 = num_bars * cfg.mert_frames_per_bar
    assert acoustic.shape == (expected_24, ACOUSTIC_DIM), f"Unexpected acoustic shape: {acoustic.shape}"
    assert mert.shape == (expected_12, MERT_DIM), f"Unexpected mert shape: {mert.shape}"
    assert meta.shape == (expected_24, META_DIM), f"Unexpected meta shape: {meta.shape}"

    return AlignedFeatures(acoustic=acoustic, mert=mert, meta=meta)


def save_aligned_features(path: Path, aligned: AlignedFeatures, metadata: dict[str, str]) -> None:
    """Atomically write AlignedFeatures to a .safetensors file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tensors = {
        "acoustic": np.ascontiguousarray(aligned.acoustic),
        "mert": np.ascontiguousarray(aligned.mert),
        "meta": np.ascontiguousarray(aligned.meta),
    }
    save_safetensors(tensors, str(tmp_path), metadata=metadata)
    tmp_path.replace(path)


def load_aligned_features(path: Path) -> AlignedFeatures:
    """Load AlignedFeatures from a .safetensors file."""
    data = load_safetensors(str(path))
    return AlignedFeatures(
        acoustic=data["acoustic"],
        mert=data["mert"],
        meta=data["meta"],
    )


class AudioFeatureExtractor:
    """GPU-accelerated Demucs + MERT dense audio feature extractor."""

    def __init__(self, config: FeatureConfig | None = None, device: str | None = None):
        self.cfg = config or FeatureConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self._init_filterbanks()
        self._init_demucs()
        self._init_mert()

    def _init_filterbanks(self) -> None:
        sr = self.cfg.demucs_sample_rate
        n_fft = self.cfg.stft_n_fft

        self.hann_window = torch.hann_window(n_fft, dtype=torch.float32, device=self.device)

        # Stem-specific 16-band Mel filterbanks: shape (16, n_fft//2 + 1)
        self.stem_mel_fbs: dict[str, torch.Tensor] = {}
        for stem in STEM_ORDER:
            fmin, fmax = MEL_BAND_RANGES[stem]
            fb = librosa.filters.mel(
                sr=sr, n_fft=n_fft, n_mels=N_MELS_PER_STEM, fmin=fmin, fmax=fmax, htk=True
            )
            self.stem_mel_fbs[stem] = torch.from_numpy(fb.astype(np.float32)).to(self.device)

        # High-resolution 64-band Mel filterbank for sharp spectral-flux onset envelopes
        onset_fb = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=64, fmin=30.0, fmax=16000.0, htk=True
        )
        self.onset_mel_fb = torch.from_numpy(onset_fb.astype(np.float32)).to(self.device)

        # 12-bin Chroma filterbank for vocals & other melody contour
        chroma_fb = librosa.filters.chroma(sr=sr, n_fft=n_fft, n_chroma=N_CHROMA_BINS)
        self.chroma_fb = torch.from_numpy(chroma_fb.astype(np.float32)).to(self.device)

        # Frequency grid for spectral centroid & dominant pitch register
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
        self.freqs = torch.from_numpy(freqs).to(self.device)  # (F,)
        # Pitch range [80 Hz, 4000 Hz] for dominant melodic frequency tracking
        pitch_mask = (freqs >= 80.0) & (freqs <= 4000.0)
        self.pitch_bin_indices = torch.from_numpy(np.nonzero(pitch_mask)[0]).to(self.device)
        self.pitch_log_freqs = torch.log2(
            torch.clamp(self.freqs[self.pitch_bin_indices], min=20.0) / 440.0
        ) / 4.0  # roughly [-0.6, +0.8]

        # Local moving-average kernel (~100 ms full window => +-50 ms) for onset peak prominence
        hop_sec = float(self.cfg.stft_hop_length) / float(sr)
        win_frames = max(3, int(round(0.10 / hop_sec)) | 1)  # odd integer (~17 frames at 5.8ms)
        self.onset_avg_kernel = win_frames

    def _init_demucs(self) -> None:
        from demucs.pretrained import get_model

        model = get_model(self.cfg.demucs_model)
        if int(model.samplerate) != self.cfg.demucs_sample_rate:
            raise ValueError(
                f"Demucs model {self.cfg.demucs_model!r} expects sr={model.samplerate}, "
                f"but config sets demucs_sample_rate={self.cfg.demucs_sample_rate}"
            )
        missing = [s for s in STEM_ORDER if s not in model.sources]
        if missing:
            raise ValueError(
                f"Demucs model {self.cfg.demucs_model!r} missing stems {missing} "
                f"(has {model.sources})"
            )
        self.demucs_source_indices = [model.sources.index(s) for s in STEM_ORDER]
        self.demucs_model = model.to(self.device).eval()
        for p in self.demucs_model.parameters():
            p.requires_grad_(False)

    def _init_mert(self) -> None:
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self.mert_processor = Wav2Vec2FeatureExtractor.from_pretrained(
            self.cfg.mert_model, trust_remote_code=True
        )
        if int(self.mert_processor.sampling_rate) != self.cfg.mert_sample_rate:
            raise ValueError(
                f"MERT processor expects sr={self.mert_processor.sampling_rate}, "
                f"but config sets mert_sample_rate={self.cfg.mert_sample_rate}"
            )
        self.mert_model = (
            AutoModel.from_pretrained(self.cfg.mert_model, trust_remote_code=True)
            .to(self.device)
            .eval()
        )
        for p in self.mert_model.parameters():
            p.requires_grad_(False)

        # Compute exact MERT CNN total stride and center offset from model config
        conv_strides = list(self.mert_model.config.conv_stride)
        conv_kernels = list(self.mert_model.config.conv_kernel)
        total_stride = 1
        receptive_field = 1
        for k, s in zip(conv_kernels, conv_strides):
            receptive_field += (k - 1) * total_stride
            total_stride *= s
        self.mert_stride_samples = int(total_stride)  # 320 samples @ 24kHz = 75 Hz
        self.mert_first_frame_center_sample = 0.5 * float(receptive_field - 1)

    @torch.inference_mode()
    def _extract_demucs_acoustic_dense(
        self, wav_stereo_44k: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        from demucs.apply import apply_model

        # Run Demucs on stereo mix (1, 2, N)
        mix_gpu = wav_stereo_44k.unsqueeze(0).to(self.device, non_blocking=True)
        stems_stereo = apply_model(
            self.demucs_model,
            mix_gpu,
            shifts=self.cfg.demucs_shifts,
            split=True,
            overlap=self.cfg.demucs_overlap,
            progress=False,
            device=self.device,
        )[0]  # (S, 2, N)

        # Reorder to canonical STEM_ORDER and convert to mono (4, N)
        stems_ordered = stems_stereo[self.demucs_source_indices]
        stems_mono = stems_ordered.mean(dim=1)  # (4, N)

        # Normalize all 4 stems jointly by full-mix RMS so stem energy ratios & silence stay intact
        mix_mono = mix_gpu[0].mean(dim=0)
        mix_rms = torch.sqrt(torch.mean(mix_mono * mix_mono)).clamp(min=1e-4)
        stems_mono = stems_mono / mix_rms

        # Single batched STFT for all 4 stems on GPU
        n_fft = self.cfg.stft_n_fft
        hop = self.cfg.stft_hop_length
        spec_complex = torch.stft(
            stems_mono,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=self.hann_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )  # (4, F, T)
        mag = torch.abs(spec_complex) / math.sqrt(float(n_fft))  # (4, F, T)
        power = mag * mag

        t_stft = mag.shape[-1]
        parts: list[torch.Tensor] = []

        # 1. Per-stem 16-band Log-Mel energy (4 * 16 = 64 dims)
        #    Scale Slaney-normalized Mel magnitudes by 100.0 before log1p so active
        #    energy enters true logarithmic compression in [0, ~4] (float16-safe).
        mel_mag_scale = 100.0
        for idx, stem in enumerate(STEM_ORDER):
            mel16 = torch.matmul(self.stem_mel_fbs[stem], mag[idx]) * mel_mag_scale  # (16, T)
            parts.append(torch.log1p(mel16).transpose(0, 1))  # (T, 16)

        # 2. Per-stem Onset Strength & Local Peak Prominence (4 * 2 = 8 dims)
        #    Computed via 64-band log-mel positive spectral flux
        k_avg = self.onset_avg_kernel
        pad = k_avg // 2
        onset_gain = 5.0
        for idx in range(len(STEM_ORDER)):
            mel64 = torch.log1p(torch.matmul(self.onset_mel_fb, mag[idx]) * mel_mag_scale)  # (64, T)
            diff = F.relu(mel64[:, 1:] - mel64[:, :-1])
            flux = torch.zeros(t_stft, dtype=torch.float32, device=self.device)
            flux[1:] = diff.mean(dim=0) * onset_gain
            local_mean = F.avg_pool1d(
                flux.view(1, 1, -1), kernel_size=k_avg, stride=1, padding=pad, count_include_pad=False
            ).view(-1)
            local_peak = F.relu(flux - local_mean)
            parts.append(torch.stack([flux, local_peak], dim=-1))  # (T, 2)

        # 3. Melodic Pitch Contour for vocals & other (2 * 14 = 28 dims)
        for stem in MELODIC_STEMS:
            idx = STEM_ORDER.index(stem)
            p_stem = power[idx]  # (F, T)
            m_stem = mag[idx]    # (F, T)

            # Soft-energy-gated 12-dim Chroma
            chroma_raw = torch.matmul(self.chroma_fb, p_stem)  # (12, T)
            chroma_norm = chroma_raw / (chroma_raw.sum(dim=0, keepdim=True) + 0.05)
            parts.append(chroma_norm.transpose(0, 1))  # (T, 12)

            # Energy gate in [0, 1] so silent vocal sections stay cleanly near 0
            frame_energy = m_stem.mean(dim=0)  # (T,)
            energy_gate = frame_energy / (frame_energy + 0.02)

            # Normalized Spectral Centroid (log2(centroid / 440) / 4)
            mag_sum = m_stem.sum(dim=0) + 1e-6
            centroid_hz = torch.matmul(self.freqs, m_stem) / mag_sum
            centroid_norm = (torch.log2(centroid_hz.clamp(min=20.0) / 440.0) / 4.0) * energy_gate

            # Dominant Pitch Register in [80 Hz, 4000 Hz] via sharp softmax-weighted peak freq
            pitch_mag = m_stem[self.pitch_bin_indices]  # (F_p, T)
            pitch_peak = pitch_mag.max(dim=0, keepdim=True).values.clamp(min=1e-6)
            pitch_weights = torch.softmax((pitch_mag / pitch_peak) * 12.0, dim=0)
            dom_pitch = torch.matmul(self.pitch_log_freqs, pitch_weights) * energy_gate

            parts.append(torch.stack([centroid_norm, dom_pitch], dim=-1))  # (T, 2)

        acoustic_dense = torch.cat(parts, dim=-1).cpu().numpy().astype(np.float32)
        acoustic_times_sec = (
            np.arange(t_stft, dtype=np.float64) * float(hop) / float(self.cfg.demucs_sample_rate)
        )
        return acoustic_dense, acoustic_times_sec

    @torch.inference_mode()
    def _extract_mert_dense(self, wav_stereo_44k: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        # Downmix to mono and resample to 24 kHz
        wav_mono_44k = wav_stereo_44k.mean(dim=0)
        wav_24k = torchaudio.functional.resample(
            wav_mono_44k,
            orig_freq=self.cfg.demucs_sample_rate,
            new_freq=self.cfg.mert_sample_rate,
        )
        n_samples = int(wav_24k.shape[0])
        sr = self.cfg.mert_sample_rate
        stride = self.mert_stride_samples

        # Global song-level zero-mean unit-variance normalization (matches Wav2Vec2FeatureExtractor)
        wav_mean = wav_24k.mean()
        wav_std = wav_24k.std().clamp(min=1e-5)
        wav_norm = ((wav_24k - wav_mean) / wav_std).cpu().numpy()

        chunk_samples = int(round(self.cfg.mert_chunk_sec * sr))
        margin_samples = int(round(self.cfg.mert_margin_sec * sr))
        # Ensure exact integer multiples of stride (320 samples) for drift-free stitching
        chunk_samples = (chunk_samples // stride) * stride
        margin_samples = (margin_samples // stride) * stride
        step_samples = chunk_samples - 2 * margin_samples
        if step_samples <= 0:
            raise ValueError(
                f"mert_chunk_sec ({self.cfg.mert_chunk_sec}) must exceed "
                f"2 * mert_margin_sec ({2 * self.cfg.mert_margin_sec})"
            )

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        def run_chunk(seg_np: np.ndarray) -> np.ndarray:
            inp = torch.from_numpy(seg_np).unsqueeze(0).to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                out = self.mert_model(input_values=inp, output_hidden_states=True)
                hidden_states = out.hidden_states
                selected = []
                for layer_idx in self.cfg.mert_layers:
                    h = hidden_states[layer_idx].float()  # (1, T_c, 768)
                    h = F.layer_norm(h, (h.shape[-1],))
                    selected.append(h)
                fused = torch.stack(selected, dim=0).mean(dim=0)[0]  # (T_c, 768)
            return fused.cpu().numpy().astype(np.float32)

        if n_samples <= chunk_samples:
            mert_dense = run_chunk(wav_norm)
            t_frames = mert_dense.shape[0]
            mert_times_sec = (
                self.mert_first_frame_center_sample + np.arange(t_frames, dtype=np.float64) * stride
            ) / float(sr)
            return mert_dense, mert_times_sec

        # Overlap-crop chunking: exact center crop guarantees seamless interior frames & bounded VRAM
        chunks_feat: list[np.ndarray] = []
        chunks_time: list[np.ndarray] = []

        core_start = 0
        while core_start < n_samples:
            core_end = min(n_samples, core_start + step_samples)
            win_start = max(0, core_start - margin_samples)
            win_end = min(n_samples, core_end + margin_samples)

            seg = wav_norm[win_start:win_end]
            # Pad very short tail (< 0.5s) to avoid CNN kernel error
            if len(seg) < stride * 4:
                seg = np.pad(seg, (0, stride * 4 - len(seg)))

            feat_chunk = run_chunk(seg)
            t_chunk_samples = (
                float(win_start)
                + self.mert_first_frame_center_sample
                + np.arange(feat_chunk.shape[0], dtype=np.float64) * float(stride)
            )

            # Keep frames whose centers fall inside [core_start, core_end)
            # First chunk also keeps frames < core_start (starting at 0); last keeps >= core_end
            lo_bound = -1e18 if core_start == 0 else float(core_start)
            hi_bound = 1e18 if core_end == n_samples else float(core_end)
            keep = (t_chunk_samples >= lo_bound) & (t_chunk_samples < hi_bound)

            chunks_feat.append(feat_chunk[keep])
            chunks_time.append(t_chunk_samples[keep] / float(sr))

            core_start = core_end

        mert_dense = np.concatenate(chunks_feat, axis=0)
        mert_times_sec = np.concatenate(chunks_time, axis=0)
        if len(mert_times_sec) < 2 or not np.all(np.diff(mert_times_sec) > 0):
            raise ValueError("MERT chunk stitching produced non-monotonic timestamps")
        return mert_dense, mert_times_sec

    def extract_dense_audio_features(self, audio_path: str | Path) -> DenseAudioFeatures:
        """Extract both Demucs acoustic and MERT dense features once for an audio file."""
        wav_stereo_44k, duration_sec = load_audio_stereo(
            audio_path, target_sr=self.cfg.demucs_sample_rate
        )
        acoustic_dense, acoustic_times_sec = self._extract_demucs_acoustic_dense(wav_stereo_44k)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        mert_dense, mert_times_sec = self._extract_mert_dense(wav_stereo_44k)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if not np.isfinite(acoustic_dense).all():
            raise ValueError(f"Non-finite values in Demucs acoustic features for {audio_path}")
        if not np.isfinite(mert_dense).all():
            raise ValueError(f"Non-finite values in MERT features for {audio_path}")

        return DenseAudioFeatures(
            acoustic_dense=acoustic_dense,
            acoustic_times_sec=acoustic_times_sec,
            mert_dense=mert_dense,
            mert_times_sec=mert_times_sec,
            audio_duration_sec=duration_sec,
        )
