"""Decoder-side features of the MDCT-domain LPC coder (codecflow `DCTLPC`), per 20 ms frame.

The neural part only sees what a real decoder has: the LPC envelope E, the gain g, the
quantized whitened bins U and which bins got bits. It never sees the original signal.

Feature row per frame (F = 2N + N + 1 = 481 values for N = 160):
    log E (N) | U · [bits > 0] (N) | [bits > 0] (N) | log g (1)
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "vendor" / "codecflow"))
from codecflow import DCTLPC, LogUniform, LSFSplitVQ  # noqa: E402

SR, HOP = 8000, 160
# Rate configs: kbps and LSF codebook. Bits left for the bins per 20 ms frame:
# 6k -> 84, 2k -> 10 (the 2k coder is almost "envelope + gain only").
RATES = {"6k": (6.0, "nb-30"), "2k": (2.0, "nb-24")}


def coder(rate: str) -> DCTLPC:
    kbps, book = RATES[rate]
    books = torch.load(HERE / "codebooks" / f"lsf-{book}.pt")
    return DCTLPC(
        hop=HOP,
        kbps=kbps,
        lpc_quant=LSFSplitVQ([b.to(torch.float64) for b in books]),
        gain_quant=LogUniform(6, 1e-4, 10.0),
        shape=1.6,
        noise_fill=0.3,
        search=0,
    )


def encode(stage: DCTLPC, x: np.ndarray):
    """Run the coder on x (8 kHz). Returns features (frames, 481) float32 and the
    plain DSP decode (for the baseline), both on CPU."""
    from codecflow import Codec

    codec = Codec([stage])
    wire, ctx = codec.encode(x, SR)
    E = ctx["envelope"]
    g = ctx["g"].reshape(len(E), -1)
    bits = stage.alloc(E * g[:, stage.band_of()] / g.mean(1, keepdim=True), stage.budget(SR))
    mask = (bits > 0).to(E.dtype)
    feats = torch.cat([E.log(), ctx["u"] * mask, mask, g.log()], 1)
    y = codec.decode(wire, SR, len(x))
    return feats.float().cpu().numpy(), y.float().cpu().numpy()
