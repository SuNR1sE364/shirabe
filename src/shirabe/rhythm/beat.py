"""Audio-only constant tempo and 4/4 phase estimates on a 100 Hz frame grid."""
import numpy as np


def clock(mel):
    x = mel.astype(np.float32).clip(-60, 40)
    flux = np.maximum(np.diff(x, axis=0, prepend=x[:1]), 0)
    pulse = flux.mean(1)
    n = 1 << max(16, (len(x)*4-1).bit_length())
    spectrum = np.fft.rfft(pulse - pulse.mean(), n)
    k = np.arange(int(np.ceil(85*n/6000)), int(215*n/6000)+1)
    mag = abs(spectrum)
    # Prefer beat frequencies with harmonically related subdivisions.
    score = mag[k] + .55*mag[2*k] + .25*mag[4*k]
    i = k[score.argmax()]
    period = n / i
    offset = (-np.angle(spectrum[i]) / (2*np.pi)) % 1
    beat = np.arange(len(x)) / period - offset
    # Approximate downbeat from accents around each of the four possible phases.
    accent = pulse + flux[:, :24].mean(1)
    mask = abs(beat - beat.round()) < .1
    totals = np.bincount(beat[mask].round().astype(int) % 4, accent[mask], minlength=4)
    return 6000 / period, (offset + totals.argmax()) * period


def features(mel):
    bpm, first = clock(mel)
    phase = (np.arange(len(mel)) - first) * (bpm / 6000)
    angles = 2*np.pi*phase[:, None]*np.array([.25, 1, 2, 4])
    grid = np.column_stack((np.cos(angles), np.sin(angles), np.full(len(mel), (bpm-150)/60)))
    return np.column_stack((mel, grid.astype(np.float16)))
