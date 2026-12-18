"""μ-law PCM, as in G.711."""

from codecflow import PCM, Frames, MuLaw

from common import load, report

x = load(8000)
codec = Frames(180) >> PCM(MuLaw(8))
res = codec(x, 8000)  # encode, decode
report(x, res.audio, 8000, res.kbps)
