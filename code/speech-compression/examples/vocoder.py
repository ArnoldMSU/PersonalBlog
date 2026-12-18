"""The LPC vocoder, 2.4 kbps."""

from codecflow import (
    LAR,
    LPC,
    Excitation,
    Frames,
    Gain,
    Pitch,
    PreEmphasis,
    Sync,
)
from codecflow import LogUniform as LU

from common import load, report

LAR41 = LAR([5] * 4 + [4] * 4 + [3, 2])
PITCH = LU(7, 60, 400, zero=True)
GAIN = LU(5, 1e-4, 1.0)

x = load(8000)
codec = (
    PreEmphasis(0.9375)
    >> Frames(180)  # 22.5 ms
    >> LPC(10, quant=LAR41)  # filter
    >> Pitch(60, 400, quant=PITCH)
    >> Gain(quant=GAIN)
    >> Excitation()  # pulses or noise
    >> Sync(1)  # 54 bits a frame
)
res = codec(x, 8000)
report(x, res.audio, 8000, res.kbps)
