"""Sparse pulses against bin-by-bin coding of the flat spectrum, at equal bitrate.

After dividing by the envelope, the flat spectrum U is close to a comb, and one more
cosine transform of a comb gives a few pulses. PulseLPC sends those pulses (one pitch
train plus K single pulses, positions numbered as a set, 3-bit amplitudes) instead of
quantizing every bin. Both coders use the same 30-bit LSF envelope and 6-bit gain, the
envelope chosen by analysis by synthesis, 20 ms MDCT frames at 8 kHz.

    python make_pulses.py               # writes data/pulses.json
    python make_pulses.py --clips DIR   # also 8 kbps clips of both coders
"""

import json
import sys

import numpy as np
import soundfile as sf
from make_assets import DATA, SR, load, numpy, quality
from make_blur import NAMES, mean_q
from make_coders import lsf_vq
from make_lowrate import lpc_codec

from codecflow import DCTLPC, Codec, LogUniform, PulseLPC

GRID = [16, 12, 8, 6]


LOW = [4, 3, 2]  # 40 ms frames, 24-bit LSF VQ, 5-bit gain


def low_common(kbps):
    return dict(
        hop=320,
        kbps=kbps,
        lpc_quant=lsf_vq("nb-24"),
        gain_quant=LogUniform(5, 1e-4, 10.0),
        shape=1.6,
        search=8,
    )


def low_bins(kbps):
    return Codec([DCTLPC(noise_fill=0.3, **low_common(kbps))], "MDCT-domain LPC")


def low_pulses(kbps):
    stage = PulseLPC(
        scale_quant=LogUniform(5, 0.05, 50.0),
        noise_fill=0.0,
        noise_bits=0,
        **low_common(kbps),
    )
    return Codec([stage], "MDCT-domain LPC, pulses")


def pulse_codec(kbps, train=True, transform="mdct", tracks=0, amp_bits=3):
    stage = PulseLPC(
        hop=160,
        kbps=kbps,
        lpc_quant=lsf_vq("nb-30"),
        gain_quant=LogUniform(6, 1e-4, 10.0),
        scale_quant=LogUniform(5, 0.05, 50.0),
        shape=1.6,
        noise_fill=0.0,
        noise_bits=0,
        search=8,
        train=train,
        transform=transform,
        tracks=tracks,
        amp_bits=amp_bits,
    )
    return Codec([stage], "MDCT-domain LPC, pulses")


def pesq(codec):
    """mean_q at any frame size: the kbps is the codec's own."""
    rows = [quality(x := load(n), numpy(codec(x, SR).audio)[: len(x)]) for n in NAMES]
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def main(clips=None):
    out = {"grid": GRID, "rows": []}
    for kb in GRID:
        row = {
            "kbps": kb,
            "bins": mean_q(lpc_codec(kb, search=8), "nb"),
            "pulses": mean_q(pulse_codec(kb), "nb"),
            "pulses_no_train": mean_q(pulse_codec(kb, train=False), "nb"),
            "tracks_block_dct": mean_q(
                pulse_codec(kb, train=False, transform="dct", tracks=4, amp_bits=2),
                "nb",
            ),
        }
        out["rows"].append(row)
        print(row, flush=True)
    out["low"] = []
    for kb in LOW:
        row = {"kbps": kb, "bins": pesq(low_bins(kb)), "pulses": pesq(low_pulses(kb))}
        out["low"].append(row)
        print(row, flush=True)
    if clips:
        x = load("en-male")
        sf.write(f"{clips}/original.wav", 0.9 * x / np.abs(x).max(), SR)
        pairs = [("bins-6k", lpc_codec(6, search=8)), ("pulses-6k", pulse_codec(6))]
        pairs += [("bins-2k", low_bins(2)), ("pulses-2k", low_pulses(2))]
        for name, codec in pairs:
            y = numpy(codec(x, SR).audio)[: len(x)]
            sf.write(f"{clips}/{name}.wav", 0.9 * y / np.abs(y).max(), SR)
            print(name, quality(x, y), flush=True)
    (DATA / "pulses.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
