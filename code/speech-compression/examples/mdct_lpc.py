"""MDCT-domain LPC + pulses, 12 kbps."""

from codecflow import LogUniform as LU
from codecflow import (
    LSFSplitVQ,
    PulseLPC,
    master,
    postprocess,
)

from common import books, load, report

MASTER = dict(  # mastering v4
    smooth=True,  # edge-keeping |STFT| blur
    lowpass=0.9,
    ceiling_db=-1.0,  # limiter
    presence_db=0.0,
    dehiss_depth=1.0,
    harmonic=True,  # hiss -> harmonics
)

x = load(8000)
codec = PulseLPC(
    hop=160,  # 20 ms frames
    kbps=12,
    lpc_quant=LSFSplitVQ(books("nb-30")),
    gain_quant=LU(6, 1e-5, 100.0),
    shape=1.6,  # bits follow E^1.6
    noise_fill=0.0,
    noise_bits=0,
    amp_bits=3,
    scale_quant=None,  # scale in the gain
    weight=0.5,  # error weight E^-1/2
    search=8,  # LSF candidates tried
    alpha=0.7,  # search on |U|^0.7
    domain="folded",  # N pulse positions
)
res = codec(x, 8000)
y = postprocess(res.audio, 8000, tilt=0)
y = master(y, 8000, **MASTER)
report(x, y, 8000, res.kbps)
