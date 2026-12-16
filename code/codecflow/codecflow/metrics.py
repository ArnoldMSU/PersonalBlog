"""Objective quality measures used in the series' league table."""

import numpy as np


def snr(x, y) -> float:
    """10 log10( Σx² / Σ(x-y)² ) in dB. Meaningless for vocoders (phase is not kept)."""
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    return float(10 * np.log10((x**2).sum() / (((x - y) ** 2).sum() + 1e-20)))


def segsnr(x, y, frame=256, lo=-10.0, hi=35.0) -> float:
    """Mean per-frame SNR, each clipped to [lo, hi] dB, silent frames skipped."""
    n = (min(len(x), len(y)) // frame) * frame
    X, Y = x[:n].reshape(-1, frame), y[:n].reshape(-1, frame)
    p = (X**2).sum(1)
    keep = p > 1e-4 * p.max()
    s = 10 * np.log10(p[keep] / (((X - Y)[keep] ** 2).sum(1) + 1e-20))
    return float(np.clip(s, lo, hi).mean())


def log_spectral_distance(x, y, rate, n_fft=512) -> float:
    """RMS difference of log power spectra (dB), averaged over frames. Works for vocoders
    too.
    """
    from scipy.signal import stft

    n = min(len(x), len(y))
    _, _, X = stft(x[:n], rate, nperseg=n_fft)
    _, _, Y = stft(y[:n], rate, nperseg=n_fft)
    lx, ly = 10 * np.log10(np.abs(X) ** 2 + 1e-10), 10 * np.log10(np.abs(Y) ** 2 + 1e-10)
    keep = lx.max(0) > lx.max() - 60
    return float(np.sqrt(((lx - ly)[:, keep] ** 2).mean(0)).mean())
