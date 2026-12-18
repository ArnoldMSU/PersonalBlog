"""MDCT-domain LPC, every bin, 16 kbps."""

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
    kbps=16,
    lpc_quant=LSFSplitVQ(books("nb-30")),
    gain_quant=LU(6, 1e-5, 10.0),
    shape=1.6,  # bits follow E^1.6
    noise_fill=0.3,
)
res = codec(x, 8000)
y = postprocess(res.audio, 8000, tilt=0)
report(x, y, 8000, res.kbps)
