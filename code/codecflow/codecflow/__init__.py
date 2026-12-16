"""codecflow: speech codecs as readable chains of stages."""

from .core import Codec, Context, Param, Quantizer, Result, Stage
from .quant import LAR, LogUniform, MuLaw, Uniform
from .stages import (
    ADPCM,
    LPC,
    PCM,
    Excitation,
    Frames,
    Gain,
    MDCTCoder,
    Pitch,
    PreEmphasis,
    ResidualCoder,
    Sync,
    DCTLPC,
    Wavelet,
    AdaptiveDelta,
    NoiseShapedPCM,
)

__all__ = [
    "Codec",
    "Context",
    "Param",
    "Quantizer",
    "Result",
    "Stage",
    "LAR",
    "LogUniform",
    "MuLaw",
    "Uniform",
    "LPC",
    "PCM",
    "Excitation",
    "Frames",
    "Gain",
    "Pitch",
    "PreEmphasis",
    "Sync",
    "ADPCM",
    "MDCTCoder",
    "ResidualCoder",
    "DCTLPC",
    "Wavelet",
    "AdaptiveDelta",
    "NoiseShapedPCM",
]
