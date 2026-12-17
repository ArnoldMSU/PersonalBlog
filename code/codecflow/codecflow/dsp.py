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


def a_to_k(a: torch.Tensor) -> torch.Tensor:
    """Step-down recursion: predictor coefficients a -> reflection coefficients."""
    c = -tensor(a)
    ks = []
    while c.shape[-1]:
        k = c[..., -1]
        ks.append(k)
        c = c[..., :-1]
        c = (c - k[..., None] * c.flip(-1)) / (1 - k * k)[..., None]
    return torch.stack(ks[::-1], -1)


# --------------------------------------------------------------------------------------
# Line spectral frequencies
# --------------------------------------------------------------------------------------
def _sum_diff(a: torch.Tensor):
    """P(z) = A(z) + z^-(p+1) A(1/z) and Q(z) = A(z) − z^-(p+1) A(1/z), with the trivial
    roots z = −1 (of P) and z = 1 (of Q) divided out; p even. Coefficients of z^0..z^-p.
    """
    A = F.pad(torch.cat([torch.ones_like(a[..., :1]), -a], -1), (0, 1))
    P, Q = A + A.flip(-1), A - A.flip(-1)
    p_out, q_out = [P[..., 0]], [Q[..., 0]]
    for i in range(1, a.shape[-1] + 1):  # synthetic division by (1 + z^-1), (1 − z^-1)
        p_out.append(P[..., i] - p_out[-1])
        q_out.append(Q[..., i] + q_out[-1])
    return torch.stack(p_out, -1), torch.stack(q_out, -1)


def _angles(poly: torch.Tensor) -> torch.Tensor:
    """Angles in (0, π) of the roots of a polynomial in z^-1 whose roots are conjugate
    pairs on the unit circle, sorted."""
    c = poly / poly[..., :1]
    m = c.shape[-1] - 1
    comp = torch.zeros(*c.shape[:-1], m, m, dtype=c.dtype, device=c.device)
    comp[..., 0, :] = -c[..., 1:]
    comp[..., 1:, :-1] = torch.eye(m - 1, dtype=c.dtype, device=c.device)
    ang = torch.linalg.eigvals(comp).angle().abs()
    return ang.sort(-1).values[..., ::2]  # each pair once


def a_to_lsf(a: torch.Tensor) -> torch.Tensor:
    """Line spectral frequencies ω_1 < … < ω_p in (0, π) of A(z) = 1 − Σ a_i z^-i: the
    angles of the roots of P and Q, which lie on the unit circle and interlace when A is
    minimum phase. p must be even."""
    a = tensor(a)
    P, Q = _sum_diff(a)
    return torch.cat([_angles(P), _angles(Q)], -1).sort(-1).values


def lsf_to_a(w: torch.Tensor) -> torch.Tensor:
    """Inverse of a_to_lsf: P and Q from their roots, then A = (P + Q)/2."""
    w = tensor(w)
    one = torch.ones_like(w[..., :1])
    # first LSF is a root of P (P has the root −1, Q the root +1)
    P = _mul_pairs(w[..., 0::2], one)
    Q = _mul_pairs(w[..., 1::2], -one)
    A = (P + Q) / 2
    return -A[..., 1:-1]


def _mul_pairs(ws: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
    """(1 + edge·z^-1) · Π_i (1 − 2 cos ω_i z^-1 + z^-2), coefficients of z^0, z^-1, …"""
    c = torch.cat([torch.ones_like(edge), edge], -1)
    for i in range(ws.shape[-1]):
        t = -2 * torch.cos(ws[..., i : i + 1])
        c = F.pad(c, (0, 2)) + t * F.pad(c, (1, 1)) + F.pad(c, (2, 0))
    return c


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
