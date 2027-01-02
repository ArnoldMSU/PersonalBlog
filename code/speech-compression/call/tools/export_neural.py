"""Writes the model file the C and WebGPU decoders load (codec/neural.c) from a PyTorch checkpoint.

    python tools/export_neural.py step149000.pt 24000 web/neural-24k.bin.gz --inputs inputs.pt \\
        --books lsf2-24k-30.pt lsf2-24k-40.pt

Matrices go as 4-bit integers with one float16 scale for every 16 inputs of an output; the four
small ones that touch the signal and the conditioning keep 8 bits. Everything else is float32.

Rounding every weight to its nearest level would lose 5 dB more than what happens here (GPTQ,
Frantar et al. 2022): weights are rounded one input at a time, and the inputs still to come
take over the error, as far as they are correlated with it. That needs the second moments X^T X
of every layer's inputs on some speech: inputs.pt, a dictionary from layer name to matrix.
Without it the weights are just rounded.
"""

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
import torch

EIGHT_BITS = ("inp", "cin1", "cin2", "head")
GROUP = 16


def best_scale(w, low, high):
    """The float16 scale of each row with the least squared error; either sign, as low != -high."""
    top = w.abs().amax(1, keepdim=True).clamp_min(1e-7)
    best, scale = torch.full_like(top, torch.inf), top
    for shrink in np.linspace(0.5, 1.05, 45):
        for sign in (1, -1) if low != -high else (1,):
            s = (sign * shrink * top / ((high - low) / 2)).half().double()
            err = ((w / s).round().clamp(low, high) * s - w).pow(2).sum(1, keepdim=True)
            scale, best = torch.where(err < best, s, scale), torch.minimum(err, best)
    return scale


def quantize(w, bits, group, moments=None, damping=0.01):
    """(out, in) -> integers (out, in) and scales (out, groups)."""
    w, n = w.double().clone(), w.shape[1]
    low, high = (-8, 7) if bits == 4 else (-127, 127)
    levels, scales = torch.zeros_like(w), []
    if moments is not None:
        h = moments.double().clone()
        silent = h.diagonal() == 0
        h[silent, silent] = 1
        w[:, silent] = 0
        h += torch.eye(n) * h.diagonal().mean() * damping
        u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    for a in range(0, n, group):
        b = min(a + group, n)
        s = best_scale(w[:, a:b], low, high)
        scales.append(s)
        if moments is None:
            levels[:, a:b] = (w[:, a:b] / s).round().clamp(low, high)
            continue
        errors = torch.zeros(len(w), b - a).double()
        for j in range(a, b):
            levels[:, j] = (w[:, j] / s[:, 0]).round().clamp(low, high)
            e = (w[:, j] - levels[:, j] * s[:, 0]) / u[j, j]
            errors[:, j - a] = e
            w[:, j:b] -= e[:, None] * u[j, j:b]
        w[:, b:] -= errors @ u[a:b, b:]
    return levels, torch.cat(scales, 1)


def floats(x):
    return x.detach().cpu().numpy().astype("<f4").tobytes()


def book(path):
    parts = torch.load(path)
    sizes = [p.shape[1] for p in parts]
    return struct.pack("<5i", len(parts), *(sizes + [0] * 4)[:4]) + b"".join(floats(p) for p in parts)


def weights(checkpoint):
    """The state dict of the network; of a training checkpoint its averaged weights."""
    ck = torch.load(checkpoint, map_location="cpu")
    sd = ck.get("net", ck)
    return dict(zip(sd, ck["ema"])) if "ema" in ck else sd


def convert(sd, rate, books=(), moments=None):
    """The file's bytes, and the weights as the decoder will see them."""
    rounded = dict(sd)

    def linear(name):
        w = sd[name + ".weight"]
        bits, group = (8, w.shape[1]) if name in EIGHT_BITS else (4, GROUP)
        q, s = quantize(w, bits, group, moments[name] if moments and bits == 4 else None)
        rounded[name + ".weight"] = (q * s.repeat_interleave(group, 1)[:, : w.shape[1]]).float()
        q = q.numpy().astype(np.int8)
        if bits == 4:
            q = (q[:, ::2] & 15 | (q[:, 1::2] & 15) << 4).astype(np.uint8)
        head = struct.pack("<2i", bits, group) + s.numpy().astype("<f2").tobytes()
        return head + floats(sd[name + ".bias"]) + q.tobytes()

    def norm(name):
        return floats(sd[name + ".weight"]) + floats(sd[name + ".bias"])

    data = b"NPC2" + struct.pack("<i", rate) + b"".join(book(b) for b in books)
    data += floats(sd["pos0"]) + floats(sd["pos1"]) + linear("inp") + linear("cin1") + linear("cin2")
    for i in range(4):
        data += norm(f"c.{i}.norm") + linear(f"c.{i}.a") + linear(f"c.{i}.b")
    for a in ("a1.0", "a1.1", "a2.0", "a2.1"):
        data += norm(a + ".n1") + norm(a + ".n2") + b"".join(linear(f"{a}.{k}") for k in ("qkv", "o", "a", "b"))
    data += linear("d1") + linear("d2") + linear("u2") + linear("u1") + norm("norm") + linear("head")
    return data, rounded


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint"), p.add_argument("rate", type=int), p.add_argument("out", type=Path)
    p.add_argument("--inputs"), p.add_argument("--books", nargs="*", default=())
    a = p.parse_args()
    data, _ = convert(weights(a.checkpoint), a.rate, a.books, torch.load(a.inputs) if a.inputs else None)
    data = gzip.compress(data, mtime=0) if a.out.suffix == ".gz" else data  # 7% less: what the page loads
    a.out.write_bytes(data)
    print(f"{a.out}: {len(data) / 1e6:.2f} MB")
