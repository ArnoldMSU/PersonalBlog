"""Small DSP helpers used by the stages, in PyTorch: correlation, LPC, filters, pitch.

Every function takes tensors and works on the last axis, so a batch of frames is one
call. Recursive (IIR) filters run sample by sample on Python floats: speech frames are
short, and that keeps them exact and readable.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import DTYPE, tensor


# --------------------------------------------------------------------------------------
# Windows and correlation
# --------------------------------------------------------------------------------------
def hann(n: int) -> torch.Tensor:
    """Symmetric Hann window (NumPy's `hanning`)."""
    return torch.hann_window(n, periodic=False, dtype=DTYPE, device=tensor(0).device)


def hamming(n: int) -> torch.Tensor:
    """Symmetric Hamming window."""
    return torch.hamming_window(n, periodic=False, dtype=DTYPE, device=tensor(0).device)


def autocorr(x: torch.Tensor, maxlag: int) -> torch.Tensor:
    """r_l = Σ_n x_n x_{n+l} for l = 0..maxlag, via the FFT, over the last axis."""
    x = tensor(x)
    n = x.shape[-1]
    size = 1 << (2 * n - 1).bit_length()
    X = torch.fft.rfft(x, size)
    return torch.fft.irfft(X.real**2 + X.imag**2, size)[..., : maxlag + 1]


# --------------------------------------------------------------------------------------
# Linear prediction
# --------------------------------------------------------------------------------------
def levinson(r: torch.Tensor, order: int):
    """Levinson–Durbin over the last axis. Returns predictor a (s_n ≈ Σ a_k s_{n-k}),
    reflection coefficients k and the error power.
    """
    r = tensor(r)
    c = torch.zeros(*r.shape[:-1], 0, dtype=r.dtype, device=r.device)
    err = r[..., 0] + 1e-12
    ks = []
    for i in range(1, order + 1):
        # A(z) = 1 + Σ c_j z^-j; c holds c_1..c_{i-1}
        acc = r[..., i] + (c * r[..., 1:i].flip(-1)).sum(-1)
        k = -acc / err
        c = torch.cat([c + k[..., None] * c.flip(-1), k[..., None]], -1)
        ks.append(k)
        err = err * (1 - k * k)
    return -c, torch.stack(ks, -1), err


def k_to_a(ks: torch.Tensor) -> torch.Tensor:
    """Step-up recursion: reflection coefficients -> predictor coefficients a."""
    ks = tensor(ks)
    c = torch.zeros(*ks.shape[:-1], 0, dtype=ks.dtype, device=ks.device)
    for k in ks.unbind(-1):
        c = torch.cat([c + k[..., None] * c.flip(-1), k[..., None]], -1)
    return -c


def lpc(x: torch.Tensor, order: int) -> torch.Tensor:
    """Predictor coefficients by the autocorrelation method (solves R a = r)."""
    r = autocorr(x, order)
    r[..., 0] *= 1 + 1e-9
    idx = torch.arange(order, device=r.device)
    R = r[..., (idx[:, None] - idx[None, :]).abs()]
    return torch.linalg.solve(R, r[..., 1 : order + 1])


# --------------------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------------------
def fir(b: torch.Tensor, x: torch.Tensor, past: torch.Tensor | None = None):
    """y_n = Σ b_k x_{n-k}; `past` holds the inputs before x (oldest first)."""
    b = tensor(b)
    m = len(b) - 1
    head = x.new_zeros(m) if past is None else F.pad(past, (max(0, m - len(past)), 0))
    xp = torch.cat([head[len(head) - m :], x])
    return F.conv1d(xp[None, None], b.flip(0)[None, None])[0, 0]


def all_pole(a, x: torch.Tensor, past=None) -> torch.Tensor:
    """y_n = x_n + Σ a_k y_{n-k}, the synthesis filter 1/A(z). `past` holds the last
    outputs, newest first.
    """
    a = [float(v) for v in a]
    h = [float(v) for v in past] if past is not None else [0.0] * len(a)
    out = []
    for v in x.tolist():
        y = v + sum(ak * hk for ak, hk in zip(a, h))
        h = [y] + h[:-1]
        out.append(y)
    return tensor(out)


def lowpass(x: torch.Tensor, rate: int, cutoff: float, taps: int = 101) -> torch.Tensor:
    """Zero-phase windowed-sinc low-pass."""
    x = tensor(x)
    t = torch.arange(taps, dtype=DTYPE, device=x.device) - (taps - 1) / 2
    h = torch.special.sinc(2 * cutoff / rate * t) * hamming(taps).to(x.device)
    h = h / h.sum()
    xp = F.pad(x[None, None], ((taps - 1) // 2, (taps - 1) // 2), mode="reflect")
    return F.conv1d(xp, h[None, None])[0, 0]


def median3(x: torch.Tensor) -> torch.Tensor:
    """Median of every 3 neighbours, zero-padded at the ends."""
    return F.pad(x, (1, 1)).unfold(0, 3, 1).median(-1).values


# --------------------------------------------------------------------------------------
# Pitch
# --------------------------------------------------------------------------------------
def pitch_autocorr(
    frame: torch.Tensor, rate: int, fmin: float, fmax: float
) -> tuple[float, float]:
    """Normalised autocorrelation pitch. Returns (f0, voicing strength in [0, 1])."""
    frame = tensor(frame)
    x = frame - frame.mean()
    c = 0.3 * x.abs().max()  # centre clipping removes formant ripple
    x = torch.where(x.abs() > c, x - torch.sign(x) * c, 0.0)
    lo, hi = int(rate / fmax), int(rate / fmin)
    r = autocorr(x, hi)
    if r[0] <= 0:
        return 0.0, 0.0
    lag = lo + int(torch.argmax(r[lo : hi + 1]))
    return rate / lag, float(r[lag] / r[0])


def gaussian_lag_window(order: int, rate: int, width: float = 60.0) -> torch.Tensor:
    """exp(-½ (2π·width·l / rate)²): widens LPC peaks a little, as in speech codecs."""
    lag = torch.arange(order + 1, dtype=DTYPE, device=tensor(0).device)
    return torch.exp(-0.5 * (2 * math.pi * width / rate * lag) ** 2)
