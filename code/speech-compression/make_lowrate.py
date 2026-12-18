"""Low bitrates for the MDCT-domain LPC coder: the envelope chosen by analysis by
synthesis (search over the nearest codebook entries) against the nearest entry, from
16 down to 6 kbps at 8 kHz, and a light small-room reverb on the decoded speech.

    python make_lowrate.py   # writes data/lowrate.json; clips to --clips DIR
"""

import json
import sys

import numpy as np
import soundfile as sf
from make_assets import DATA, SR, load, numpy, quality
from make_blur import mean_q
from make_coders import lsf_vq

from codecflow import DCTLPC, Codec, LogUniform

GRID = [16, 12, 8, 6]


def lpc_codec(kbps, search=0, shape=1.6):
    stage = DCTLPC(
        hop=160,
        kbps=kbps,
        lpc_quant=lsf_vq("nb-30"),
        gain_quant=LogUniform(6, 1e-4, 10.0),
        shape=shape,
        noise_fill=0.3,
        search=search,
    )
    return Codec([stage], "MDCT-domain LPC")


def room_ir(rate=SR, rt60=0.15, predelay=0.004, seed=0):
    """A small room: exponentially decaying noise (60 dB in rt60 seconds) after a short
    gap, softened by a one-pole low-pass, unit energy."""
    g = np.random.default_rng(seed)
    n = int(rt60 * rate)
    t = np.arange(n) / rate
    tail = g.standard_normal(n) * np.exp(-6.91 * t / rt60)
    tail[: int(predelay * rate)] = 0
    y = np.zeros_like(tail)
    for i in range(1, n):
        y[i] = 0.6 * y[i - 1] + 0.4 * tail[i]
    return y / np.sqrt((y**2).sum())


def reverb(y, wet=0.2, rt60=0.15):
    r = np.convolve(y, room_ir(rt60=rt60))[: len(y)]
    r *= np.sqrt((y**2).sum() / ((r**2).sum() + 1e-12))
    return (1 - wet) * y + wet * r


def main(clips=None):
    out = {"grid": GRID, "rows": []}
    for kb in GRID:
        row = {
            "kbps": kb,
            "nearest": mean_q(lpc_codec(kb), "nb"),
            "search": mean_q(lpc_codec(kb, search=8), "nb"),
        }
        out["rows"].append(row)
        print(row, flush=True)
    if clips:
        x = load("en-male")
        sf.write(f"{clips}/original.wav", 0.9 * x / np.abs(x).max(), SR)
        for kb in (8, 6):
            y = numpy(lpc_codec(kb, search=8, shape=2.0)(x, SR).audio)[: len(x)]
            q, qr = quality(x, y), quality(x, reverb(y))
            for name, z in ((f"mdctlpc-{kb}k", y), (f"mdctlpc-{kb}k-room", reverb(y))):
                sf.write(f"{clips}/{name}.wav", 0.9 * z / np.abs(z).max(), SR)
            print(kb, "dry", q, "room", qr, flush=True)
    (DATA / "lowrate.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
