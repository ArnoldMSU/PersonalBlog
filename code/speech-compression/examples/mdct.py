"""MDCT coder, band energies, 16 kbps."""

from codecflow import MDCTCoder

from common import load, report

x = load(8000)
codec = MDCTCoder(hop=160, kbps=16)
res = codec(x, 8000)
report(x, res.audio, 8000, res.kbps)
