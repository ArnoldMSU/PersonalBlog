"""Objective quality measures used in the series' league table (PyTorch)."""

import torch

from .core import tensor


def snr(x, y) -> float:
    """10 log10( Σx² / Σ(x-y)² ) in dB. Meaningless for vocoders (phase is not kept)."""
    x, y = tensor(x), tensor(y)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    return float(10 * torch.log10((x**2).sum() / (((x - y) ** 2).sum() + 1e-20)))


def segsnr(x, y, frame=256, lo=-10.0, hi=35.0) -> float:
    """Mean per-frame SNR, each clipped to [lo, hi] dB, silent frames skipped."""
    x, y = tensor(x), tensor(y)
    n = (min(len(x), len(y)) // frame) * frame
    X, Y = x[:n].reshape(-1, frame), y[:n].reshape(-1, frame)
    p = (X**2).sum(1)
    keep = p > 1e-4 * p.max()
    s = 10 * torch.log10(p[keep] / (((X - Y)[keep] ** 2).sum(1) + 1e-20))
    return float(s.clamp(lo, hi).mean())


def log_spectral_distance(x, y, rate, n_fft=512) -> float:
    """RMS difference of log power spectra (dB), averaged over frames. Works for vocoders
    too.
    """
    x, y = tensor(x), tensor(y)
    n = min(len(x), len(y))
    win = torch.hann_window(n_fft, dtype=x.dtype, device=x.device)

    def spec(v):
        S = torch.stft(v[:n], n_fft, n_fft // 2, window=win, return_complex=True)
        return 10 * torch.log10(S.abs() ** 2 + 1e-10)

    lx, ly = spec(x), spec(y)
    keep = lx.amax(0) > lx.max() - 60
    return float(((lx - ly)[:, keep] ** 2).mean(0).sqrt().mean())
