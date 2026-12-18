"""Checks the C codecs against the PyTorch reference (codecflow) on the write-up's clips.

    python tools/parity.py ../../speech-compression        # needs build/codec_cli

The argument is the folder of the write-up's code (with codebooks/, filters/ and
data/clips/), and codecflow must be importable. The bins coder fills empty bins with
noise from a different generator than PyTorch's, so it is compared with the noise off on
both sides (BINS_NOISE=0 here). For each clip and codec this runs both
implementations and prints the SNR of the C output against the PyTorch output (inf
means sample for sample identical) and PESQ of each against the original.
"""

import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch
from pesq import pesq

HERE = pathlib.Path(__file__).resolve().parent.parent
CLI = HERE / "build" / "codec_cli"
CLIPS = ["en-female", "en-male", "en-female-2", "en-male-2"]
RATE = 16000


def reference(src: pathlib.Path):
    """The write-up's codecs, built exactly as make_board.py builds them."""
    sys.path.insert(0, str(src))
    from codecflow import PCM, Frames, MuLaw
    from make_coders import wavelet_codec
    from make_fixed_post import CODERS

    return {
        ("mulaw", 128000): Frames(320) >> PCM(MuLaw(8)),
        ("wax", 48000): wavelet_codec(kbps=48, levels=4, frame=320),
        ("pulses", 8000): CODERS["pulses"]("wb", 8),
        ("pulses", 12000): CODERS["pulses"]("wb", 12),
        ("pulses", 16000): CODERS["pulses"]("wb", 16),
        **{("bins", k * 1000): bins_ear(CODERS["bins"]("wb", k)) for k in (8, 12, 16)},
        **{("pulses2", k * 1000): pulses_v2(CODERS["pulses"]("wb", k)) for k in (8, 12, 16)},
    }


def pulses_v2(codec):
    """Pulses version 2, as make_pulses_v2.py builds it at 16 kHz."""
    stage = codec.stages[0]
    stage.alpha, stage.domain, stage.bark = 0.7, "folded", 0.5
    return codec


def bins_ear(codec):
    """The bins coder with the ear options of make_compand.py, noise fill off."""
    stage = codec.stages[0]
    stage.compand, stage.bark, stage.mask = 16.0, 1.0, 0.5
    stage.noise_fill = 0.0
    return codec


def run_c(kind: str, bps: int, x: np.ndarray, extra=()) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = pathlib.Path(tmp, "in.f32"), pathlib.Path(tmp, "out.f32")
        x.astype(np.float32).tofile(src)
        cmd = [str(CLI), kind, str(RATE), str(bps), str(src), str(dst), *extra]
        env = {**os.environ, "BINS_NOISE": "0"}
        log = subprocess.run(
            cmd, capture_output=True, text=True, check=True, env=env
        ).stdout
        return np.fromfile(dst, np.float32).astype(np.float64), log.strip()


def snr(ref: np.ndarray, y: np.ndarray) -> float:
    err = np.sum((ref - y) ** 2)
    return float("inf") if err == 0 else 10 * np.log10(np.sum(ref**2) / err)


def main(src: str, only: str | None = None) -> None:
    src = pathlib.Path(src).resolve()
    codecs = reference(src)
    for (kind, bps), codec in codecs.items():
        if only and kind != only:
            continue
        for name in CLIPS:
            x, rate = sf.read(src / "data" / "clips" / f"{name}.wav")
            assert rate == RATE
            x = x.astype(np.float32).astype(np.float64)  # C reads float32
            ref = codec(torch.as_tensor(x), RATE).audio.cpu().numpy()[: len(x)]
            y, log = run_c(kind, bps, x)
            print(
                f"{kind:7}{bps // 1000:4} kbps {name:12} SNR(C vs torch) "
                f"{snr(ref, y):6.1f} dB  PESQ torch {pesq(RATE, x, ref, 'wb'):.3f}"
                f"  C {pesq(RATE, x, y, 'wb'):.3f}   [{log}]",
                flush=True,
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
