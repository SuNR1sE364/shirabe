"""Centered log-Mel power. Frame k is centered at audio time k * 10 ms."""
import numpy as np

RATE = 24000
HOP = 240
FFT = 1024


def log_mel(audio, bins=128):
    if audio.ndim != 1 or not audio.size:
        raise ValueError("expected nonempty mono audio")
    freqs = np.fft.rfftfreq(FFT, 1 / RATE)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(RATE / 1400), bins + 2))
    ramps = (freqs - edges[:, None])[:-1] / np.diff(edges)[:, None]
    filters = np.maximum(0, np.minimum(ramps[:-1], 1 - ramps[1:])).astype("f")
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(audio, (FFT // 2, FFT // 2 - 1)), FFT
    )[::HOP]
    result = np.empty((len(windows), bins), dtype="f")
    window = np.hanning(FFT).astype("f")
    for start in range(0, len(windows), 1024):
        chunk = windows[start:start + 1024]
        power = np.abs(np.fft.rfft(chunk * window)) ** 2
        result[start:start + len(chunk)] = 10 * np.log10(np.maximum(power @ filters.T, 1e-10))
    return result
