"""AMR-style post-processing on the low-rate MDCT-domain LPC coders, at no extra bits:
formant postfilter, tilt correction, pitch postfilter, gain control and anti-sparseness
(codecflow.postprocess), applied to bin-by-bin coding and to sparse pulses.

    python make_post.py               # writes data/post.json
    python make_post.py --clips DIR   # also before/after clips at 6, 4 and 2 kbps
"""

import json
import sys

import numpy as np
import soundfile as sf
from make_assets import DATA, SR, load, numpy, quality
from make_blur import NAMES
from make_coders import lsf_vq
from make_lowrate import lpc_codec
from make_pulses import low_bins

from codecflow import Codec, LogUniform, PulseLPC, postprocess

GRID = [6, 4, 2]
CHAINS = {
    "none": None,
    "formant": dict(tilt=0, pitch=0, disperse=False),
    "formant + tilt": dict(pitch=0, disperse=False),
    "+ pitch": dict(disperse=False),
    "+ anti-sparseness": dict(),
    "all but tilt": dict(tilt=0),
}


def pulses(kbps):
    """Sparse pulses, 2-bit amplitudes, scale in the frame gain."""
    hop, vq = (160, "nb-30") if kbps >= 6 else (320, "nb-24")
    stage = PulseLPC(
        hop=hop,
        kbps=kbps,
        lpc_quant=lsf_vq(vq),
        gain_quant=LogUniform(6, 1e-4, 100.0),
        shape=1.6,
        search=8,
        noise_fill=0.0,
        noise_bits=0,
        amp_bits=2,
        scale_quant=None,
    )
    return Codec([stage], "MDCT-domain LPC, pulses")


def bins(kbps):
    return lpc_codec(kbps, search=8) if kbps >= 6 else low_bins(kbps)


def post(y, chain):
    return y if chain is None else numpy(postprocess(y, SR, **chain))[: len(y)]


def main(clips=None):
    xs = {n: load(n) for n in NAMES}
    rows = []
    for kb in GRID:
        for name, make in (("bins", bins), ("pulses", pulses)):
            codec = make(kb)
            ys = {n: numpy(codec(x, SR).audio)[: len(x)] for n, x in xs.items()}
            row = {"kbps": kb, "coder": name}
            for label, chain in CHAINS.items():
                q = [quality(xs[n], post(ys[n], chain))["pesq"] for n in xs]
                row[label] = round(float(np.mean(q)), 2)
            rows.append(row)
            print(row, flush=True)
            if clips:
                y = ys["en-male"]
                for tag, z in (("", y), ("-post", post(y, CHAINS["+ anti-sparseness"]))):
                    path = f"{clips}/{name}-{kb}k{tag}.wav"
                    sf.write(path, 0.9 * z / np.abs(z).max(), SR)
    (DATA / "post.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
