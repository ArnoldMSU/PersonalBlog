"""The classical half: the write-up's MDCT-domain LPC coder with the excitation sent as pulses
(codecflow `PulseLPC`), and the decoder-side features the network sees, per 20 ms frame.

Per frame the decoder gets: LSF envelope E (30 bit), gain g (6 bit), and the pulse signal p on
the 2N samples the frame was cut from (one optional pitch train + K single pulses, 3-bit
amplitudes, chosen by analysis by synthesis). The DSP decoder makes X = g·E·(B p), B = MDCT of
a windowed unit pulse.

Feature row (N = 320 at 16 kHz): log E (N) | p (2N) | log g (1) | kbps / 8 (1)
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "vendor" / "codecflow"))
from codecflow import Codec, LogUniform, LSFSplitVQ, PulseLPC, core  # noqa: E402

FS, HOP = 16000, 320
# kbps -> what the pulses get per 20 ms frame (side info LSF 30 + gain 6 = 36 bit):
#   3k: pitch train only (20 bit) | 4k: train + 2 pulses | 6k: + 5 | 8k: + 10
# 2 kbps needs the LSFs every 40 ms (see plan, task 2.3); not in this table yet.
KBPS = (3, 4, 5, 6, 7, 8)
# pulse coder version: "v1" = pulses on the 2N time samples (first runs); "v2" = the
# published coder (|U|^0.7 companding, pulses on the N folded MDCT positions, Bark 0.5).
# Both give the same feature row: v2's pulse spectrum is lifted back to a 2N signal p with
# B p = expand(D p_folded) exactly, so every decoder and the DSP reference stay unchanged.
VERSION = "v1"


def set_version(v: str):
    global VERSION
    assert v in ("v1", "v2"), v
    VERSION = v


def feature_p(stage, p):
    """The 2N-sample pulse signal of the feature row, from the coder's pulses."""
    if stage.domain != "folded" and stage.alpha == 1.0:
        return p
    V = stage.expand(p @ stage.basis().T)                       # flat spectrum (frames, N)
    win, C = stage.mdct()
    lift = getattr(stage, "_lift", None)
    if lift is None:                                            # pinv of B^T, (N, 2N)
        lift = stage._lift = torch.linalg.pinv((C * win).T)
    return V @ lift


def coder(kbps: float) -> PulseLPC:
    books = torch.load(HERE / "codebooks" / "lsf-wb-30.pt")
    return PulseLPC(
        hop=HOP,
        kbps=kbps,
        lpc_quant=LSFSplitVQ([b.to(core.DTYPE) for b in books]),
        gain_quant=LogUniform(6, 1e-5, 100.0),
        shape=1.6,
        noise_fill=0.0,
        noise_bits=0,
        amp_bits=3,
        scale_quant=None,
        weight=0.5,          # error weight E^-1/2 in the pulse search
        **(dict(alpha=0.7, domain="folded", bark=0.5) if VERSION == "v2" else {}),
    )


def feat_dim(n=HOP):
    return 3 * n + 2


def encode(stage: PulseLPC, x: np.ndarray, decode: bool = True):
    """Run the coder on x (16 kHz). Returns features (frames, 3N+2) float32, the DSP decode
    (or None) and the real bitrate."""
    codec = Codec([stage])
    res = codec(x, FS) if decode else None
    wire, ctx = codec.encode(x, FS)
    E, g, p = ctx["envelope"], ctx["g"].reshape(len(ctx["g"]), -1), feature_p(stage, ctx["u"])
    kb = torch.full((len(E), 1), stage.kbps / 8, dtype=E.dtype, device=E.device)
    feats = torch.cat([E.log(), p, g.log(), kb], 1)
    y = res.audio.float().cpu().numpy() if decode else None
    return feats.float().cpu().numpy(), y
