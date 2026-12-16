"""Scalar quantizers. Each maps values to integer indices (what is sent) and back."""

from __future__ import annotations

import numpy as np

from .core import Quantizer


class Uniform(Quantizer):
    """2**bits evenly spaced levels on [lo, hi] (midrise: the ends are levels' cell
    edges).
    """

    def __init__(self, bits: int, lo: float = -1.0, hi: float = 1.0):
        self.bits, self.lo, self.hi = bits, lo, hi

    @property
    def step(self) -> float:
        return (self.hi - self.lo) / 2**self.bits

    def encode(self, v):
        idx = np.floor((np.asarray(v) - self.lo) / self.step)
        return np.clip(idx, 0, 2**self.bits - 1).astype(np.int64)

    def decode(self, idx):
        return self.lo + (np.asarray(idx) + 0.5) * self.step

    def __repr__(self):
        return f"Uniform({self.bits} bit, [{self.lo:g}, {self.hi:g}])"


class MuLaw(Quantizer):
    """Telephone μ-law (G.711 style): uniform in the compressed domain
    F(x)=sgn(x)ln(1+μ|x|)/ln(1+μ).
    """

    def __init__(self, bits: int = 8, mu: float = 255.0):
        self.bits, self.mu, self.__u = bits, mu, Uniform(bits)

    def encode(self, v):
        v = np.clip(v, -1, 1)
        return self.__u.encode(
            np.sign(v) * np.log1p(self.mu * np.abs(v)) / np.log1p(self.mu)
        )

    def decode(self, idx):
        y = self.__u.decode(idx)
        return np.sign(y) * np.expm1(np.abs(y) * np.log1p(self.mu)) / self.mu

    def __repr__(self):
        return f"MuLaw({self.bits} bit, μ={self.mu:g})"


class LogUniform(Quantizer):
    """Uniform in log scale on [lo, hi]. With zero=True, index 0 is reserved for exactly 0
    (used for pitch: 0 means 'unvoiced').
    """

    def __init__(self, bits: int, lo: float, hi: float, zero: bool = False):
        self.bits, self.lo, self.hi, self.zero = bits, lo, hi, zero
        n = 2**bits - (1 if zero else 0)
        self.__levels = np.geomspace(lo, hi, n)

    def encode(self, v):
        v = np.asarray(v, dtype=np.float64)
        idx = np.abs(
            np.log(np.maximum(v, 1e-12))[..., None] - np.log(self.__levels)
        ).argmin(-1)
        if self.zero:
            idx = np.where(v > 0, idx + 1, 0)
        return idx.astype(np.int64)

    def decode(self, idx):
        idx = np.asarray(idx)
        if self.zero:
            return np.where(idx > 0, self.__levels[np.maximum(idx - 1, 0)], 0.0)
        return self.__levels[idx]

    def __repr__(self):
        off = ", 0=off" if self.zero else ""
        return f"LogUniform({self.bits} bit, [{self.lo:g}, {self.hi:g}]{off})"


class LAR(Quantizer):
    """Reflection coefficients k_i quantized as log-area ratios g_i =
    log((1+k_i)/(1-k_i)), with its own bit budget per coefficient (LPC-10 style: more bits
    for the first ones).
    """

    def __init__(self, bits: list[int], span: float = 4.0):
        self.bit_list, self.span = list(bits), span
        self.__q = [Uniform(b, -span, span) if b else None for b in self.bit_list]

    @property
    def bits(self):  # per value, average (for display only)
        return sum(self.bit_list) / len(self.bit_list)

    def total_bits(self, dim: int) -> int:
        return sum(self.bit_list[:dim])

    def encode(self, k):
        k = np.clip(np.asarray(k), -0.9999, 0.9999)
        g = np.log((1 + k) / (1 - k))
        return np.stack(
            [
                q.encode(g[:, i]) if q else np.zeros(len(g), np.int64)
                for i, q in enumerate(self.__q)
            ],
            1,
        )

    def decode(self, idx):
        g = np.stack(
            [
                q.decode(idx[:, i]) if q else np.zeros(len(idx))
                for i, q in enumerate(self.__q)
            ],
            1,
        )
        return np.tanh(g / 2)  # inverse of the LAR map

    def __repr__(self):
        return f"LAR({'+'.join(map(str, self.bit_list))} = {sum(self.bit_list)} bit)"
