"""Small DSP helpers used by the stages: LPC, reflection coefficients, pitch."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, sosfiltfilt


def autocorr(x: np.ndarray, maxlag: int) -> np.ndarray:
    r = np.correlate(x, x, mode="full")[len(x) - 1 :]
    return r[: maxlag + 1]


def levinson(r: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Levinson–Durbin. Returns predictor a (s_n ≈ Σ a_k s_{n-k}), reflection coeffs k,
    error power."""
    a = np.zeros(order + 1)
    a[0] = 1.0  # A(z) = 1 + Σ a'_k z^-k with a'_k = -a_k internally
    err = r[0] + 1e-12
    ks = np.zeros(order)
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1 : 0 : -1])
        k = -acc / err
        a[1:i] = a[1:i] + k * a[i - 1 : 0 : -1]
        a[i] = k
        ks[i - 1] = k
        err *= 1 - k * k
    return -a[1:], ks, err


def k_to_a(ks: np.ndarray) -> np.ndarray:
    """Step-up recursion: reflection coefficients -> predictor coefficients a."""
    c = np.zeros(0)  # A(z) = 1 + Σ c_i z^-i, same convention as levinson()
    for k in ks:
        c = np.concatenate([c + k * c[::-1], [k]])
    return -c


def lpc(x: np.ndarray, order: int) -> np.ndarray:
    """Predictor coefficients from the autocorrelation method (normal equations R a =
    r)."""
    r = autocorr(x, order)
    r[0] *= 1 + 1e-9
    return solve_toeplitz(r[:order], r[1 : order + 1])


def lowpass(x: np.ndarray, rate: int, cutoff: float) -> np.ndarray:
    return sosfiltfilt(butter(6, cutoff, fs=rate, output="sos"), x)


def pitch_autocorr(
    frame: np.ndarray, rate: int, fmin: float, fmax: float
) -> tuple[float, float]:
    """Normalised autocorrelation pitch. Returns (f0, voicing strength in [0, 1])."""
    x = frame - frame.mean()
    c = 0.3 * np.abs(x).max()  # centre clipping removes formant ripple
    x = np.where(np.abs(x) > c, x - np.sign(x) * c, 0.0)
    lo, hi = int(rate / fmax), int(rate / fmin)
    r = autocorr(x, hi)
    if r[0] <= 0:
        return 0.0, 0.0
    lag = lo + int(np.argmax(r[lo : hi + 1]))
    return rate / lag, float(r[lag] / r[0])
