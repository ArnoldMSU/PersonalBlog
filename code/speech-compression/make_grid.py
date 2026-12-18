"""Sparse pulses against bin-by-bin coding at 16, 12 and 8 kbps, at 8 and 16 kHz, with
and without the AMR-style post chain (formant and pitch postfilter, gain control,
anti-sparseness; no tilt correction).

Pulses: one pitch train plus K pulses, 3-bit amplitudes, the scale folded into the frame
gain, chosen under the perceptual weight E^(-0.5). Bins: the MDCT-domain LPC coder.
At 8 kHz both pick the envelope by analysis by synthesis (search=8); at 16 kHz neither
does (it is slow with pulses), and the bin coder sends 4 band gains.

    python make_grid.py               # writes data/grid.json
    python make_grid.py --clips DIR   # also one clip per coder, rate and kbps
"""

import json
import sys

import numpy as np
import soundfile as sf
from make_assets import DATA, SR, load, numpy, quality
from make_coders import lsf_vq
from make_wideband import NAMES, WB, quality_wb

from codecflow import DCTLPC, Codec, LogUniform, PulseLPC, postprocess

KBPS = [16, 12, 8]
SETUPS = {  # tag: (rate, hop, LSF codebook, search, bin-coder bands, demo clip)
    "nb": (SR, 160, "nb-30", 8, 1, "en-male"),
    "wb": (WB, 320, "wb-30", 0, 4, "en-female"),
}


def bins(tag, kbps):
    rate, hop, vq, search, bands, _ = SETUPS[tag]
    stage = DCTLPC(
        hop=hop,
        kbps=kbps,
        lpc_quant=lsf_vq(vq),
        gain_quant=LogUniform(6 if bands == 1 else 5, 1e-5, 10.0),
        shape=1.6,
        noise_fill=0.3 if tag == "nb" else 0.5,
        bands=bands,
        search=search,
    )
    return Codec([stage], "MDCT-domain LPC, bins")


def pulses(tag, kbps):
    rate, hop, vq, search, _, _ = SETUPS[tag]
    stage = PulseLPC(
        hop=hop,
        kbps=kbps,
        lpc_quant=lsf_vq(vq),
        gain_quant=LogUniform(6, 1e-5, 100.0),
        shape=1.6,
        search=search,
        noise_fill=0.0,
        noise_bits=0,
        amp_bits=3,
        scale_quant=None,
        weight=0.5,
    )
    return Codec([stage], "MDCT-domain LPC, pulses")


def post(y, rate):
    order = 10 if rate == SR else 16
    return numpy(postprocess(y, rate, order=order, tilt=0))[: len(y)]


def score(x, y, rate):
    return (quality if rate == SR else quality_wb)(x, y)["pesq"]


def main(clips=None):
    rows = []
    for tag, (rate, *_, demo) in SETUPS.items():
        xs = {n: load(n, rate) for n in NAMES}
        if clips:
            x = xs[demo]
            sf.write(f"{clips}/{tag}-original.wav", 0.9 * x / np.abs(x).max(), rate)
        for kb in KBPS:
            for name, make in (("bins", bins), ("pulses", pulses)):
                codec = make(tag, kb)
                ys = {n: numpy(codec(x, rate).audio)[: len(x)] for n, x in xs.items()}
                dry = [score(xs[n], ys[n], rate) for n in xs]
                wet = [score(xs[n], post(ys[n], rate), rate) for n in xs]
                row = {"rate": tag, "kbps": kb, "coder": name}
                row["pesq"] = round(float(np.mean(dry)), 2)
                row["pesq_post"] = round(float(np.mean(wet)), 2)
                rows.append(row)
                print(row, flush=True)
                if clips:
                    z = post(ys[demo], rate)
                    path = f"{clips}/{tag}-{name}-{kb}k.wav"
                    sf.write(path, 0.9 * z / np.abs(z).max(), rate)
    (DATA / "grid.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
