"""Data for the DCT vs MDCT figure.

Panel 1: a low voiced sound, 3 frames of 20 ms. Every frame keeps only its
coefficients below 500 Hz, once with a block DCT-IV (no overlap) and once with the MDCT
(sine window, 50 % overlap). The block DCT jumps at every frame edge; the MDCT does not.
Panel 2: what one frame does to a pure tone (leakage): the spectrum of the rectangular
20 ms frame against the 40 ms sine window, in transform bins.

    python make_dctmdct.py   # writes data/dctmdct.json
"""

import json
import math

import torch
from codecflow.core import DTYPE
from codecflow.stages import _dct4, _mdct_mats, _overlap_add
from make_assets import DATA

SR, N, KEEP = 8000, 160, 20  # 20 ms frames; keep bins below 20 · 25 Hz = 500 Hz


def voice(n, f0=125.0):
    """The first three harmonics of a 125 Hz voice, unit peak: all below 400 Hz, so
    the 20 lowest bins (0-500 Hz) could hold the whole signal."""
    t = torch.arange(n, dtype=DTYPE) / SR
    parts = ((1.0, 1, 0.3), (0.6, 2, 1.1), (0.35, 3, 2.0))
    x = sum(a * torch.cos(2 * math.pi * h * f0 * t + p) for a, h, p in parts)
    return x / x.abs().max()


def block_dct(x):
    D = _dct4(N)
    X = x.reshape(-1, N) @ D.T
    X[:, KEEP:] = 0
    return (X @ D).reshape(-1)


def mdct(x):
    win, C = _mdct_mats(N)
    count = len(x) // N + 1
    xp = torch.nn.functional.pad(x, (N, count * N - len(x)))
    X = (xp.unfold(0, 2 * N, N)[:count] * win) @ C.T
    X[:, KEEP:] = 0
    return _overlap_add(win * (X @ C), N)[N : N + len(x)]


def db(v, floor=-66.0, soft=2.0):
    """Level in dB under the peak, with a soft floor (the nulls are not drawn as
    spikes)."""
    lv = 20 * torch.log10(v.abs() / v.abs().max() + 1e-9)
    return floor + soft * torch.nn.functional.softplus((lv - floor) / soft)


def leakage(points=401, bins=8.0):
    """|DTFT| of the two analysis windows, at offsets 0..bins transform bins (π/N)."""
    d = torch.linspace(0, bins, points, dtype=DTYPE)
    w = d * math.pi / N
    rect = torch.ones(N, dtype=DTYPE)
    sine = _mdct_mats(N)[0]

    def spec(win):
        n = torch.arange(len(win), dtype=DTYPE)
        re = (win * torch.cos(torch.outer(w, n))).sum(1)
        im = (win * torch.sin(torch.outer(w, n))).sum(1)
        return torch.sqrt(re**2 + im**2)

    return d, db(spec(rect)), db(spec(sine))


def r(v, d=3):
    return [round(float(u), d) for u in v]


def main():
    x = voice(4 * N)
    a, b = N // 2, N // 2 + 3 * N  # show 60 ms, frame edges at 10, 30, 50 ms
    t = torch.arange(a, b, dtype=DTYPE) / SR * 1000 - a / SR * 1000
    d, rect, sine = leakage()
    out = {
        "t": r(t, 3),
        "x": r(x[a:b], 4),
        "dct": r(block_dct(x)[a:b], 4),
        "mdct": r(mdct(x)[a:b], 4),
        "err_dct": r((block_dct(x) - x)[a:b], 4),
        "err_mdct": r((mdct(x) - x)[a:b], 4),
        "edges": [10.0, 30.0, 50.0],
        "bins": r(d, 3),
        "rect": r(rect, 2),
        "sine": r(sine, 2),
    }
    (DATA / "dctmdct.json").write_text(json.dumps(out))
    jump = (block_dct(x)[N] - block_dct(x)[N - 1]).item()
    print(
        "jump at the first edge:",
        round(jump, 3),
        "rms err dct/mdct:",
        round(((block_dct(x) - x)[N : 3 * N]).pow(2).mean().sqrt().item(), 3),
        round(((mdct(x) - x)[N : 3 * N]).pow(2).mean().sqrt().item(), 3),
    )


if __name__ == "__main__":
    main()
