"""MDCT-domain LPC, every bin, ear-shaped
quantization, 12 kbps."""

from codecflow import (
    DCTLPC,
    LSFSplitVQ,
    postprocess,
)
from codecflow import LogUniform as LU

from common import books, load, report

x = load(8000)
codec = DCTLPC(
    hop=160,
    kbps=12,
    lpc_quant=LSFSplitVQ(books("nb-30")),
    gain_quant=LU(6, 1e-5, 10.0),
    shape=1.6,
    noise_fill=0.3,
    compand=16.0,  # μ-law levels
    bark=1.0,  # fewer bits up high
    mask=0.5,  # bits above masking
)
res = codec(x, 8000)
y = postprocess(res.audio, 8000, tilt=0)
report(x, y, 8000, res.kbps)
