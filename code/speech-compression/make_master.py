"""Mastering for the pulse coder after the learned AMR-style post. v1: low cut,
presence lift, compressor, level. v2 adds edge-preserving spectrogram smoothing, a
very light low-pass and a look-ahead peak limiter at -1 dBFS. v3 drops the presence
lift and deepens the valleys between harmonics above 2 kHz (codec grain). v4 also
shapes the noise fill above 2.5 kHz in vowels into harmonics (the "sss" hiss).

Every clip is written at the same loudness (-23 dBFS RMS), so versions are compared
by sound, not by level. Writes data/master.json and, with --clips DIR, the demo clip
of every version.

    python make_master.py --clips DIR
"""

import json
import sys

import numpy as np
import soundfile as sf
import torch
from make_assets import DATA, load, numpy
from make_fixed_post import CODERS, FILTERS
from make_grid import KBPS, SETUPS, score
from make_learned_post import order
from make_wideband import NAMES

from codecflow import master, postprocess

VERSIONS = {
    "master-v1": dict(),
    "master-v2": dict(smooth=True, lowpass=0.9, ceiling_db=-1.0),
    # v3: no presence lift (it raised the noisy 2-5 kHz harmonics), deeper valleys
    "master-v3": dict(
        smooth=True, lowpass=0.9, ceiling_db=-1.0, presence_db=0.0, dehiss_depth=1.0
    ),
    # v4: v3, and the flat noise above 2.5 kHz in vowels shaped into harmonics (hiss)
    "master-v4": dict(
        smooth=True,
        lowpass=0.9,
        ceiling_db=-1.0,
        presence_db=0.0,
        dehiss_depth=1.0,
        harmonic=True,
    ),
}
LEVEL_DB = -23.0


def loudness(z):
    """Same RMS for every clip; peaks above 0 dBFS are reported, never clipped."""
    z = z * 10 ** (LEVEL_DB / 20) / np.sqrt(np.mean(z**2))
    return z, float(np.abs(z).max())


def main(clips=None):
    rows = []
    for tag, (rate, *_, demo) in SETUPS.items():
        xs = {n: load(n, rate) for n in NAMES}
        learned = torch.load(FILTERS / f"{tag}-pulses-learned-amr.pt")
        for kb in KBPS:
            codec = CODERS["pulses"](tag, kb)
            ys = {n: numpy(codec(x, rate).audio)[: len(x)] for n, x in xs.items()}
            post = {
                n: postprocess(y, rate, order(rate), tilt=0, learned=learned)
                for n, y in ys.items()
            }
            outs = {"learned": post}
            for k, kw in VERSIONS.items():
                outs[k] = {n: master(y, rate, **kw) for n, y in post.items()}
            row = {"rate": tag, "kbps": kb}
            for k, v in outs.items():
                q = [score(xs[n], numpy(v[n])[: len(xs[n])], rate) for n in xs]
                peaks = [loudness(numpy(v[n]))[1] for n in xs]
                row[k] = round(float(np.mean(q)), 2)
                row[f"{k} peak"] = round(max(peaks), 2)
                if clips:
                    z, _ = loudness(numpy(v[demo]))
                    sf.write(f"{clips}/{tag}-{kb}k-{k}.wav", z, rate, subtype="PCM_16")
            if clips:
                z, _ = loudness(xs[demo])
                sf.write(f"{clips}/{tag}-original.wav", z, rate, subtype="PCM_16")
            rows.append(row)
            print(row, flush=True)
    (DATA / "master.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
