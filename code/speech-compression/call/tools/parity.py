"""Checks the C codecs against the PyTorch reference (codecflow) on the write-up's clips.

    python tools/parity.py ..        # needs build/codec_cli

The argument is the folder of the write-up's code (with codebooks/, filters/ and
data/clips/); codecflow and the experiments are imported from there. The 24 kHz coder (pulses2fb) is checked
on the dev-clean clips that `make_fullband.py fetch` writes to data/fullband/test/.
The bins coder fills empty bins with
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
from scipy.signal import resample_poly

HERE = pathlib.Path(__file__).resolve().parent.parent
CLI = HERE / "build" / "codec_cli"
CLIPS = ["en-female", "en-male", "en-female-2", "en-male-2"]
CLIPS_FB = ["dev-835", "dev-386", "dev-1136", "dev-1195"]  # the same four speakers
RATE = 16000
RATE_FB = 24000


def reference(src: pathlib.Path):
    """The write-up's codecs, built exactly as make_board.py builds them."""
    sys.path[:0] = [str(src / "experiments"), str(src / "codecflow")]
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
        **{
            ("pulses2", k * 1000): pulses_v2(CODERS["pulses"]("wb", k))
            for k in (8, 12, 16)
        },
        **{("pulses2fb", k * 1000): fullband(k) for k in (12, 16, 24)},
    }


def fullband(kbps):
    """Pulses version 2 at 24 kHz, as make_fullband.py builds it: 20 ms, order 16."""
    from make_fullband import coder

    return coder("pulses-v2", kbps, 480, book="fb-40")


def send_encoder_indices():
    """codecflow quantizes the LSFs in the encoder and then quantizes the decoded LSFs
    again for the wire. After sorting and spacing, a decoded vector can sit nearer
    another entry (rarely at order 10, a few frames per clip at order 16), so the
    PyTorch decoder may get a slightly different envelope than the one the encoder
    coded with. The C encoder sends the indices it coded with; this makes PyTorch do
    the same, so the two can be compared sample for sample."""
    from codecflow import LSFSplitVQ

    sent, encode, decode = {}, LSFSplitVQ.encode, LSFSplitVQ.decode

    def decode_and_remember(self, idx):
        k = decode(self, idx)
        for row, i in zip(k, torch.as_tensor(idx)):
            sent.setdefault(row.cpu().numpy().tobytes(), i.clone())
        return k

    def encode_sent(self, k):
        idx = encode(self, k).clone()
        for j, row in enumerate(torch.as_tensor(k)):
            idx[j] = sent.get(row.cpu().numpy().tobytes(), idx[j])
        return idx

    LSFSplitVQ.encode, LSFSplitVQ.decode = encode_sent, decode_and_remember
    return sent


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


def run_c(
    kind: str, bps: int, x: np.ndarray, extra=(), rate=RATE
) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = pathlib.Path(tmp, "in.f32"), pathlib.Path(tmp, "out.f32")
        x.astype(np.float32).tofile(src)
        cli_kind = "pulses2" if kind == "pulses2fb" else kind
        cmd = [str(CLI), cli_kind, str(rate), str(bps), str(src), str(dst), *extra]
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
    sent = send_encoder_indices()
    for (kind, bps), codec in codecs.items():
        if only and kind != only:
            continue
        fb = kind == "pulses2fb"
        folder, clips = ("fullband/test", CLIPS_FB) if fb else ("clips", CLIPS)
        rate = RATE_FB if fb else RATE
        for name in clips:
            x, sr = sf.read(src / "data" / folder / f"{name}.wav")
            assert sr == rate
            if fb:
                x = 0.5 * x / np.abs(x).max()  # as make_fullband.py
            x = x.astype(np.float32).astype(np.float64)  # C reads float32
            sent.clear()
            ref = codec(torch.as_tensor(x), rate).audio.cpu().numpy()[: len(x)]
            y, log = run_c(kind, bps, x, rate=rate)
            to16 = (lambda v: resample_poly(v, 2, 3)) if fb else (lambda v: v)
            print(
                f"{kind:9}{bps // 1000:4} kbps {name:12} SNR(C vs torch) "
                f"{snr(ref, y):6.1f} dB  PESQ torch "
                f"{pesq(RATE, to16(x), to16(ref), 'wb'):.3f}"
                f"  C {pesq(RATE, to16(x), to16(y), 'wb'):.3f}   [{log}]",
                flush=True,
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
