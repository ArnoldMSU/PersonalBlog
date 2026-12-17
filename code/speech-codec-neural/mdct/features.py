"""Decoder-side features of the MDCT-domain LPC coder (codecflow `DCTLPC`), per 20 ms frame.

The neural part only sees what a real decoder has: the LPC envelope E, the gain g, the
quantized whitened bins U and which bins got bits. It never sees the original signal.

Feature row per frame (3N + bands values; N = bins per 20 ms frame):
    log E (N) | U · [bits > 0] (N) | [bits > 0] (N) | log g (bands)
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "vendor" / "codecflow"))
from codecflow import DCTLPC, LogUniform, LSFSplitVQ  # noqa: E402

SR, HOP = 8000, 160   # defaults (narrowband)
# name: (sample rate, hop = bins per 20 ms frame, kbps, LSF codebook, gain bands)
RATES = {
    "2k": (8000, 160, 2.0, "nb-24", 1),      # 10 bit/frame left for bins: almost envelope-only
    "6k": (8000, 160, 6.0, "nb-30", 1),      # 84 bit/frame for bins
    # wideband (16 kHz), 2-8 kbps: side info LSF 30 + gain 6 = 36 bit / 20 ms (1.8 kbps);
    # bins get 4 (2k), 24 (3k), 44 (4k), 84 (6k), 124 (8k) bit per frame.
    # Training draws any rate in [2, 8] kbps per segment (on the fly, see nn/data.py).
    **{f"wb{k}k": (16000, 320, float(k), "wb-30", 1) for k in (2, 3, 4, 6, 8)},
}


def config(rate: str):
    fs, hop, kbps, book, bands = RATES[rate]
    return dict(fs=fs, hop=hop, bands=bands)


def coder(rate: str, kbps: float | None = None) -> DCTLPC:
    fs, hop, kbps0, book, bands = RATES[rate]
    kbps = kbps or kbps0
    books = torch.load(HERE / "codebooks" / f"lsf-{book}.pt")
    return DCTLPC(
        hop=hop,
        kbps=kbps,
        bands=bands,
        lpc_quant=LSFSplitVQ([b.to(torch.float64) for b in books]),
        gain_quant=LogUniform(6, 1e-4, 10.0),
        shape=1.6,
        noise_fill=0.3,
        search=0,
    )


def encode(stage: DCTLPC, x: np.ndarray, fs: int = SR, decode: bool = True):
    """Run the coder on x (at the config's sample rate). Returns features (frames, 481) float32 and the
    plain DSP decode (for the baseline), both on CPU."""
    from codecflow import Codec

    codec = Codec([stage])
    wire, ctx = codec.encode(x, fs)
    E = ctx["envelope"]
    g = ctx["g"].reshape(len(E), -1)
    bits = stage.alloc(E * g[:, stage.band_of()] / g.mean(1, keepdim=True), stage.budget(fs))
    mask = (bits > 0).to(E.dtype)
    feats = torch.cat([E.log(), ctx["u"] * mask, mask, g.log()], 1)
    y = codec.decode(wire, fs, len(x)).float().cpu().numpy() if decode else None
    return feats.float().cpu().numpy(), y
