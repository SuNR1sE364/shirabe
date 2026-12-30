"""Unit tests for Stage 2 beat-aligned audio feature alignment, resampling, and serialization."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from shirabe.audio_features import (
    ACOUSTIC_DIM,
    MERT_DIM,
    META_DIM,
    DenseAudioFeatures,
    FeatureConfig,
    align_dense_features,
    build_meta_features,
    compute_grid_signature,
    load_aligned_features,
    resample_time_series,
    save_aligned_features,
)
from shirabe.beat_grid import BeatGrid, BeatSegment


def test_beat_grid_vectorized_matches_scalar_and_roundtrips() -> None:
    grid = BeatGrid(
        [
            BeatSegment(start_ms=100.0, bpm=120.0, start_beat=0.0, beats_per_bar=4.0),
            BeatSegment(start_ms=4100.0, bpm=180.0, start_beat=8.0, beats_per_bar=4.0),
            BeatSegment(start_ms=8100.0, bpm=90.0, start_beat=20.0, beats_per_bar=4.0),
        ]
    )
    beats = np.array([-2.5, 0.0, 4.0, 7.99, 8.0, 12.5, 20.0, 25.25], dtype=np.float64)
    vec_ms = grid.beats_to_ms_array(beats)
    scalar_ms = np.array([grid.beat_to_ms(float(b)) for b in beats], dtype=np.float64)
    np.testing.assert_allclose(vec_ms, scalar_ms, rtol=0.0, atol=1e-9)

    bpms = grid.bpms_at_beats_array(beats)
    np.testing.assert_allclose(bpms, [120.0, 120.0, 120.0, 120.0, 180.0, 180.0, 90.0, 90.0])

    rebuilt = BeatGrid.from_segments_dicts(grid.to_segments_dicts())
    np.testing.assert_allclose(rebuilt.beats_to_ms_array(beats), vec_ms, rtol=0.0, atol=1e-9)


def test_build_meta_features_and_audio_offset() -> None:
    # 120 BPM => 500 ms/beat, 2000 ms/bar
    grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=120.0, start_beat=0.0, beats_per_bar=4.0)])
    # AudioOffset = -1000 ms => chart t=0ms maps to audio t=-1.0s (out of audio); chart t=1000ms maps to audio t=0.0s
    meta, t_audio_sec = build_meta_features(
        grid=grid,
        num_bars=3,
        tick_shift=0,
        audio_offset_ms=-1000,
        audio_duration_sec=4.0,
    )
    assert meta.shape == (3 * 96, META_DIM)
    assert t_audio_sec.shape == (3 * 96,)
    assert math.isclose(t_audio_sec[0], -1.0, abs_tol=1e-9)
    assert math.isclose(t_audio_sec[48], 0.0, abs_tol=1e-9)  # beat 2 = 1000ms => audio 0.0s
    assert math.isclose(t_audio_sec[240], 4.0, abs_tol=1e-9)  # beat 10 = 5000ms => audio 4.0s

    # Out-of-bounds flags
    assert meta[0, 6] == 0.0
    assert meta[47, 6] == 0.0
    assert meta[48, 6] == 1.0
    assert meta[240, 6] == 1.0
    assert meta[241, 6] == 0.0

    # Sinusoidal phase norms == 1
    bar_norm = meta[:, 1] ** 2 + meta[:, 2] ** 2
    beat_norm = meta[:, 3] ** 2 + meta[:, 4] ** 2
    np.testing.assert_allclose(bar_norm, 1.0, atol=1e-5)
    np.testing.assert_allclose(beat_norm, 1.0, atol=1e-5)

    # Log BPM channel
    expected_log_bpm = math.log(120.0 / 150.0)
    np.testing.assert_allclose(meta[:, 0], expected_log_bpm, atol=1e-5)


def test_resample_align_and_safetensors_roundtrip(tmp_path: Path) -> None:
    src_t = np.linspace(0.0, 10.0, 1001, dtype=np.float64)
    # Linear ramp f(t) = [t, 2*t]
    feat = np.stack([src_t, 2.0 * src_t], axis=-1).astype(np.float32)
    dst_t = np.array([-0.5, 0.0, 2.55, 10.0, 10.5], dtype=np.float64)
    res = resample_time_series(feat, src_t, dst_t, audio_duration_sec=10.0)
    np.testing.assert_allclose(res[0], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(res[1], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(res[2], [2.55, 5.10], atol=1e-4)
    np.testing.assert_allclose(res[3], [10.0, 20.0], atol=1e-4)
    np.testing.assert_allclose(res[4], [0.0, 0.0], atol=1e-5)

    # Full align_dense_features + safetensors roundtrip
    dense = DenseAudioFeatures(
        acoustic_dense=np.ones((1000, ACOUSTIC_DIM), dtype=np.float32) * 0.5,
        acoustic_times_sec=np.linspace(0.0, 10.0, 1000, dtype=np.float64),
        mert_dense=np.ones((750, MERT_DIM), dtype=np.float32) * -0.25,
        mert_times_sec=np.linspace(0.0, 10.0, 750, dtype=np.float64),
        audio_duration_sec=10.0,
    )
    grid = BeatGrid([BeatSegment(start_ms=0.0, bpm=120.0, start_beat=0.0, beats_per_bar=4.0)])
    cfg = FeatureConfig(dtype="float16")
    aligned = align_dense_features(
        dense=dense,
        grid=grid,
        num_bars=4,
        tick_shift=0,
        audio_offset_ms=500,
        cfg=cfg,
    )
    assert aligned.acoustic.shape == (4 * 96, ACOUSTIC_DIM)
    assert aligned.mert.shape == (4 * 48, MERT_DIM)
    assert aligned.meta.shape == (4 * 96, META_DIM)
    assert aligned.acoustic.dtype == np.float16
    assert aligned.mert.dtype == np.float16
    assert aligned.meta.dtype == np.float16

    out_path = tmp_path / "sample.safetensors"
    save_aligned_features(out_path, aligned, metadata={"test": "1"})
    loaded = load_aligned_features(out_path)
    np.testing.assert_array_equal(loaded.acoustic, aligned.acoustic)
    np.testing.assert_array_equal(loaded.mert, aligned.mert)
    np.testing.assert_array_equal(loaded.meta, aligned.meta)


def test_grid_signature_sensitivity() -> None:
    g1 = BeatGrid([BeatSegment(start_ms=0.0, bpm=150.0, start_beat=0.0, beats_per_bar=4.0)])
    g2 = BeatGrid([BeatSegment(start_ms=10.0, bpm=150.0, start_beat=0.0, beats_per_bar=4.0)])
    s_base = compute_grid_signature(0, 0, g1)
    assert s_base == compute_grid_signature(0, 0, g1)
    assert s_base != compute_grid_signature(100, 0, g1)
    assert s_base != compute_grid_signature(0, 96, g1)
    assert s_base != compute_grid_signature(0, 0, g2)
