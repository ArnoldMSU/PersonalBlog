"""Pulse coder v2: three changes to the sparse-pulse coder, each kept only when it raised
PESQ on held-out speakers.

    alpha = 0.7      the flat spectrum is companded, |U|^0.7, before the pulse search,
                     and the decoder expands the pulse spectrum back (|V|^(1/0.7))
    domain="folded"  pulses on the N folded positions of the MDCT frame (DCT-IV basis)
                     instead of its 2N samples: fewer position bits, more pulses
    bark = 0.5       at 16 kHz only: the search weight follows the critical-band density
                     (dz/df)^0.5 (1 was too strong: -0.35 PESQ-WB at 16 kbps)

Everything else is as in make_grid.pulses (pitch train, 3-bit amplitudes, perceptual
weight E^-0.5). Compared at 16, 12 and 8 kbps, at 8 and 16 kHz, with the old pulse coder
and the bins with ear quantization, after the AMR-style post and after mastering v4.
Scores: PESQ (PESQ-WB at 16 kHz) after the post and DNSMOS OVRL of the mastered clip,
mean over the four test speakers.

    python make_pulses_v2.py   # writes data/pulses_v2.json
"""

import json
import sys

import numpy as np
import soundfile as sf
import torch
from dnsmos import dnsmos
from make_assets import AUDIO, DATA, load, numpy
from make_compand import coder as compand_coder
from make_compand import loud
from make_grid import KBPS, SETUPS, pulses, score
from make_learned_post import order
from make_master import VERSIONS
from make_wideband import NAMES

from codecflow import master, postprocess

V2 = {
    "nb": {"alpha": 0.7, "domain": "folded"},
    "wb": {"alpha": 0.7, "domain": "folded", "bark": 0.5},
}


def pulses_v2(tag, kbps):
    codec = pulses(tag, kbps)
    for key, value in V2[tag].items():
        setattr(codec.stages[0], key, value)
    return codec


CODERS = {
    "pulses": pulses,
    "pulses-v2": pulses_v2,
    "bins-ear": lambda tag, kbps: compand_coder("bins-ear", tag, kbps)[0],
}


def main():
    rows = []
    for tag, (rate, *_) in SETUPS.items():
        xs = {n: load(n, rate) for n in NAMES}
        for kbps in KBPS:
            for name, make in CODERS.items():
                codec = make(tag, kbps)
                q, nat = [], []
                for x in xs.values():
                    y = numpy(codec(x, rate).audio)[: len(x)]
                    post = numpy(postprocess(y, rate, order(rate), tilt=0))[: len(x)]
                    m = numpy(master(post, rate, **VERSIONS["master-v4"]))[: len(x)]
                    q.append(score(x, post, rate))
                    nat.append(dnsmos(m, rate)["ovrl"])
                row = {
                    "rate": tag,
                    "kbps": kbps,
                    "coder": name,
                    "pesq_post": round(float(np.mean(q)), 2),
                    "dnsmos": round(float(np.mean(nat)), 2),
                }
                print(row, flush=True)
                rows.append(row)
    (DATA / "pulses_v2.json").write_text(
        json.dumps({"v2": V2, "rows": rows}, indent=1) + "\n"
    )


def stages(kbps=8):
    """The post's post-processing clips: pulses v2 at 8 kHz, three stages, -23 dBFS."""
    rate, *_, demo = SETUPS["nb"]
    x = load(demo, rate)
    raw = numpy(pulses_v2("nb", kbps)(x, rate).audio)[: len(x)]
    post = numpy(postprocess(raw, rate, order(rate), tilt=0))[: len(x)]
    mastered = numpy(master(post, rate, **VERSIONS["master-v4"]))[: len(x)]
    for stage, y in (("raw", raw), ("post", post), ("master", mastered)):
        sf.write(
            AUDIO / f"pulses-v2-nb{kbps}-{stage}.wav", loud(y), rate, subtype="PCM_16"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--stages"]:
        stages()
    else:
        main()
