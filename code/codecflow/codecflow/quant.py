"""Scalar quantizers. Each maps values to integer indices (what is sent) and back."""

from __future__ import annotations

import math

import torch

from .core import DTYPE, Quantizer, tensor
from .dsp import a_to_k, a_to_lsf, k_to_a, lsf_to_a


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
        idx = torch.floor((tensor(v) - self.lo) / self.step)
        return idx.clamp(0, 2**self.bits - 1).long()

    def decode(self, idx):
        return self.lo + (tensor(idx) + 0.5) * self.step

    def __repr__(self):
        return f"Uniform({self.bits} bit, [{self.lo:g}, {self.hi:g}])"


class MuLaw(Quantizer):
    """Telephone μ-law (G.711 style): uniform in the compressed domain
    F(x)=sgn(x)ln(1+μ|x|)/ln(1+μ).
    """

    def __init__(self, bits: int = 8, mu: float = 255.0):
        self.bits, self.mu, self.__u = bits, mu, Uniform(bits)

    def encode(self, v):
        v = tensor(v).clamp(-1, 1)
        return self.__u.encode(
            torch.sign(v) * torch.log1p(self.mu * v.abs()) / math.log1p(self.mu)
        )

    def decode(self, idx):
        y = self.__u.decode(idx)
        return torch.sign(y) * torch.expm1(y.abs() * math.log1p(self.mu)) / self.mu

    def __repr__(self):
        return f"MuLaw({self.bits} bit, μ={self.mu:g})"


class LogUniform(Quantizer):
    """Uniform in log scale on [lo, hi]. With zero=True, index 0 is reserved for exactly 0
    (used for pitch: 0 means 'unvoiced').
    """

    def __init__(self, bits: int, lo: float, hi: float, zero: bool = False):
        self.bits, self.lo, self.hi, self.zero = bits, lo, hi, zero
        n = 2**bits - (1 if zero else 0)
        self.__log = torch.linspace(math.log(lo), math.log(hi), n, dtype=DTYPE)

    def encode(self, v):
        v = tensor(v)
        log = self.__log.to(v.device)
        idx = (torch.log(v.clamp_min(1e-12))[..., None] - log).abs().argmin(-1)
        if self.zero:
            idx = torch.where(v > 0, idx + 1, 0)
        return idx.long()

    def decode(self, idx):
        idx = tensor(idx, torch.long)
        levels = torch.exp(self.__log.to(idx.device))
        if self.zero:
            return torch.where(idx > 0, levels[(idx - 1).clamp_min(0)], 0.0)
        return levels[idx]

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
        k = tensor(k).clamp(-0.9999, 0.9999)
        g = torch.log((1 + k) / (1 - k))
        cols = [
            q.encode(g[:, i]) if q else torch.zeros(len(g), dtype=torch.long)
            for i, q in enumerate(self.__q)
        ]
        return torch.stack([c.to(g.device) for c in cols], 1)

    def decode(self, idx):
        idx = tensor(idx, torch.long)
        cols = [
            q.decode(idx[:, i]) if q else torch.zeros(len(idx), dtype=DTYPE)
            for i, q in enumerate(self.__q)
        ]
        g = torch.stack([c.to(idx.device) for c in cols], 1)
        return torch.tanh(g / 2)  # inverse of the LAR map

    def __repr__(self):
        return f"LAR({'+'.join(map(str, self.bit_list))} = {sum(self.bit_list)} bit)"


class LSFSplitVQ(Quantizer):
    """Reflection coefficients sent as line spectral frequencies (LSFs) with a split
    vector quantizer: the p LSFs are cut into sub-vectors and each sub-vector is sent as
    the index of its nearest entry in a trained codebook (Paliwal & Atal, 1993).

    `codebooks` is a list of tensors, one per sub-vector, each (entries, size). A
    codebook of 2^b entries costs b bits. The decoder sorts the LSFs and keeps them at
    least `gap` radians apart, which keeps the filter stable.
    """

    def __init__(self, codebooks, gap: float = 0.01):
        self.codebooks = [tensor(c) for c in codebooks]
        self.sizes = [c.shape[1] for c in self.codebooks]
        self.bit_list = [int(round(math.log2(len(c)))) for c in self.codebooks]
        self.gap = gap

    @property
    def bits(self):  # per value, average (for display only)
        return sum(self.bit_list) / sum(self.sizes)

    def total_bits(self, dim: int) -> int:
        assert dim == sum(self.sizes), "codebooks are for another order"
        return sum(self.bit_list)

    def split(self, w):
        return torch.split(w, self.sizes, -1)

    def encode(self, k):
        w = a_to_lsf(k_to_a(tensor(k).clamp(-0.9999, 0.9999)))
        cols = []
        for part, book in zip(self.split(w), self.codebooks):
            cols.append(torch.cdist(part, book.to(part.device)).argmin(-1))
        return torch.stack(cols, -1)

    def vector(self, k):
        """The vector that is quantized: the LSFs of k."""
        return a_to_lsf(k_to_a(tensor(k).clamp(-0.9999, 0.9999)))

    def nearest(self, v, count):
        """The `count` nearest entries of every sub-vector: list of (frames, count)."""
        return [
            torch.cdist(x, b.to(x.device)).topk(count, -1, largest=False).indices
            for x, b in zip(self.split(v), self.codebooks)
        ]

    def lsf(self, idx):
        """Decoded LSFs: the chosen entries side by side, sorted and spaced."""
        idx = tensor(idx, torch.long)
        parts = [b.to(idx.device)[idx[..., i]] for i, b in enumerate(self.codebooks)]
        w = torch.cat(parts, -1).sort(-1).values
        out = [w[..., 0].clamp(min=self.gap)]
        for i in range(1, w.shape[-1]):
            out.append(torch.maximum(w[..., i], out[-1] + self.gap))
        return torch.stack(out, -1).clamp(max=math.pi - self.gap)

    def decode(self, idx):
        return a_to_k(lsf_to_a(self.lsf(idx)))

    def __repr__(self):
        parts = "+".join(f"{s}:{b}" for s, b in zip(self.sizes, self.bit_list))
        return f"LSFSplitVQ({parts} = {sum(self.bit_list)} bit)"


class SplitVQ(Quantizer):
    """A vector cut into sub-vectors, each sent as the index of its nearest entry in a
    trained codebook. `codebooks` is a list of (entries, size) tensors; 2^b entries
    cost b bits.
    """

    def __init__(self, codebooks):
        self.codebooks = [tensor(c) for c in codebooks]
        self.sizes = [c.shape[1] for c in self.codebooks]
        self.bit_list = [int(round(math.log2(len(c)))) for c in self.codebooks]

    @property
    def bits(self):  # per value, average (for display only)
        return sum(self.bit_list) / sum(self.sizes)

    def total_bits(self, dim: int) -> int:
        assert dim == sum(self.sizes), "codebooks are for another size"
        return sum(self.bit_list)

    def encode(self, v):
        parts = torch.split(tensor(v), self.sizes, -1)
        cols = [
            torch.cdist(x, b.to(x.device)).argmin(-1)
            for x, b in zip(parts, self.codebooks)
        ]
        return torch.stack(cols, -1)

    def decode(self, idx):
        idx = tensor(idx, torch.long)
        parts = [b.to(idx.device)[idx[..., i]] for i, b in enumerate(self.codebooks)]
        return torch.cat(parts, -1)

    def vector(self, v):
        return tensor(v)

    def nearest(self, v, count):
        """The `count` nearest entries of every sub-vector: list of (frames, count)."""
        parts = torch.split(tensor(v), self.sizes, -1)
        return [
            torch.cdist(x, b.to(x.device)).topk(count, -1, largest=False).indices
            for x, b in zip(parts, self.codebooks)
        ]

    def __repr__(self):
        parts = "+".join(f"{s}:{b}" for s, b in zip(self.sizes, self.bit_list))
        return f"SplitVQ({parts} = {sum(self.bit_list)} bit)"


class Indices(Quantizer):
    """Wire format for a vector quantizer whose indices the encoder has already chosen
    (by analysis by synthesis): the indices go on the wire as they are, and the decoder
    looks them up in `vq`.
    """

    def __init__(self, vq):
        self.vq = vq

    @property
    def bits(self):
        return self.vq.bits

    def total_bits(self, dim: int) -> int:
        return self.vq.total_bits(dim)

    def encode(self, idx):
        return tensor(idx, torch.long)

    def decode(self, idx):
        return self.vq.decode(idx)
