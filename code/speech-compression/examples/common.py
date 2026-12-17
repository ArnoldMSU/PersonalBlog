"""Shared by the examples: load a test clip, report bitrate and quality.

Run any example from this folder, e.g. `python mulaw.py`.
"""

import pathlib

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from pesq import pesq

HERE = pathlib.Path(__file__).parents[1]
CLIPS = HERE / "data" / "clips"


def books(name="nb-30"):
    """Trained LSF codebooks (make_lsf.py): 3 + 3 + 4 LSFs, 10 bits each."""
    return [
        b.double()
        for b in torch.load(
            HERE
            / "codebooks"
            / f"lsf-{name}.pt"
        )
    ]


def load(rate=8000, name="en-male"):
    """One LibriTTS-R sentence at `rate`, peak 0.5."""
    x, sr = sf.read(CLIPS / f"{name}.wav")
    x = AF.resample(
        torch.tensor(x), sr, rate
    )
    return (0.5 * x / x.abs().max()).numpy()


def report(x, y, rate, kbps):
    """Bitrate and PESQ (narrowband at 8 kHz, wideband at 16 kHz)."""
    y = np.asarray(y)[: len(x)]
    mode = "nb" if rate == 8000 else "wb"
    print(
        f"{kbps:.1f} kbps, PESQ {pesq(rate, x, y, mode):.2f}"
    )
