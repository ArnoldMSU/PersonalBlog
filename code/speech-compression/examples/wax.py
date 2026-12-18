"""WAX: wavelet bands, 24.5 kbps."""

from codecflow import AdaptiveDelta as AD
from codecflow import LogUniform, Wavelet

from common import load, report

x = load(8000)
coder = AD(
    (0, 0, 0, 0),  # bits: chosen per frame
    budget=460,  # bits per 20 ms
    frame=160,
    modes=("pcm",) * 4,  # or "delta"
    weights=(0.0,) * 4,
    scale_quant=LogUniform(5, 1e-4, 2.0),
)
codec = Wavelet("db5", levels=3) >> coder
res = codec(x, 8000)
report(x, res.audio, 8000, res.kbps)
