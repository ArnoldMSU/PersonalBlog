"""Ear-shaped quantization of the MDCT-domain LPC coder: μ-law levels for the flat bins
and bit allocation weighted by the critical-band density and the masking curve.

Variants at 16, 12 and 8 kbps, at 8 and 16 kHz (mean of the four test speakers):

    bins            the MDCT-domain LPC coder as in the post (uniform Gaussian levels)
    bins + ear      the same bitstream size; μ-law levels (μ = 16), bark = 1, mask = 0.5
    pulses          the sparse-pulse coder as on the listening boards
    pulses-mulaw    the same with μ-law amplitude levels (μ = 2)
    pulses-ear      the pulse search weighted by the masking curve instead of E^(-1/2)

Every output goes through the learned AMR-style post-filter and mastering v4. Scores:
PESQ (PESQ-WB at 16 kHz) after the post-filter and after mastering, and DNSMOS OVRL of
the mastered clip.

    python make_compand.py               # writes data/compand.json
    python make_compand.py --clips DIR   # also A/B clips of the demo speaker
"""

import json
import sys

import numpy as np
import soundfile as sf
import torch
from dnsmos import dnsmos
from make_assets import AUDIO, DATA, SR, load, numpy
from make_fixed_post import CODERS, FILTERS
from make_grid import SETUPS, score
from make_learned_post import order
from make_master import VERSIONS
from make_wideband import NAMES, WB

from codecflow import master, postprocess

KBPS = [16, 12, 8]
EAR = {"compand": 16.0, "bark": 1.0, "mask": 0.5}
VARIANTS = {  # name: (base coder, stage settings)
    "bins": ("bins", {}),
    "bins-ear": ("bins", EAR),
    "pulses": ("pulses", {}),
    "pulses-mulaw": ("pulses", {"compand": 2.0}),
    "pulses-ear": ("pulses", {"mask": 0.5, "weight": 0.0}),
}


def coder(variant, tag, kbps):
    base, settings = VARIANTS[variant]
    codec = CODERS[base](tag, kbps)
    for key, value in settings.items():
        setattr(codec.stages[0], key, value)
    learned = torch.load(FILTERS / f"{tag}-{base}-learned-amr.pt")
    return codec, learned


def run(codec, learned, x, rate):
    """Decoded, post-filtered and mastered signal of one clip."""
    y = numpy(codec(x, rate).audio)[: len(x)]
    post = numpy(postprocess(y, rate, order(rate), tilt=0, learned=learned))[: len(x)]
    mastered = numpy(master(post, rate, **VERSIONS["master-v4"]))[: len(x)]
    return post, mastered


def loud(x):
    """-23 dBFS RMS, as on the boards."""
    return x * 10 ** (-23 / 20) / (np.sqrt(np.mean(x**2)) + 1e-12)


def main(clips=None):
    rows = []
    for tag, (rate, *_, demo) in SETUPS.items():
        xs = {n: load(n, rate) for n in NAMES}
        if clips:
            x = xs[demo]
            sf.write(f"{clips}/{tag}-original.wav", loud(x), rate, subtype="PCM_16")
        for kbps in KBPS:
            for variant in VARIANTS:
                codec, learned = coder(variant, tag, kbps)
                post_q, master_q, natural = [], [], []
                for name, x in xs.items():
                    post, mastered = run(codec, learned, x, rate)
                    post_q.append(score(x, post, rate))
                    master_q.append(score(x, mastered, rate))
                    natural.append(dnsmos(mastered, rate)["ovrl"])
                    if clips and name == demo:
                        path = f"{clips}/{tag}-{kbps}k-{variant}.wav"
                        sf.write(path, loud(mastered), rate, subtype="PCM_16")
                row = {
                    "rate": "nb" if rate == SR else "wb",
                    "kbps": kbps,
                    "variant": variant,
                    "pesq_post": round(float(np.mean(post_q)), 2),
                    "pesq_master": round(float(np.mean(master_q)), 2),
                    "dnsmos": round(float(np.mean(natural)), 2),
                }
                print(row, flush=True)
                rows.append(row)
    out = {"ear": EAR, "rows": rows, "wb_rate": WB}
    (DATA / "compand.json").write_text(json.dumps(out, indent=1) + "\n")


def stages(kbps=8):
    """The post's post-processing clips: ear-weighted bins at 8 kHz, three stages."""
    rate, *_, demo = SETUPS["nb"]
    x = load(demo, rate)
    codec, learned = coder("bins-ear", "nb", kbps)
    raw = numpy(codec(x, rate).audio)[: len(x)]
    post, mastered = run(codec, learned, x, rate)
    for stage, y in (("raw", raw), ("post", post), ("master", mastered)):
        path = AUDIO / f"ear-nb{kbps}-{stage}.wav"
        sf.write(path, loud(y), rate, subtype="PCM_16")


if __name__ == "__main__":
    if sys.argv[1:] == ["--stages"]:
        stages()
    else:
        main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
