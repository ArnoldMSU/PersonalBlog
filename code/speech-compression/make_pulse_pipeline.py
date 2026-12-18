"""The pulse coder of the post, stage by stage (Fig. 12): what one voiced frame looks
like after each step, and audio after the decoder, the post-filter and mastering.

Same coder as examples/mdct_lpc.py (8 kHz, 12 kbps). Writes data/pulse_pipeline.json
and public/audio/speech-compression/pipe-pulses-*.wav.

    python make_pulse_pipeline.py
"""

import json

import numpy as np
import torch
from make_assets import DATA, SR, load, numpy, quality, r, save, voiced_window
from make_learned_post import order
from make_master import VERSIONS
from make_pulses_v2 import pulses_v2

from codecflow import master, postprocess


def main():
    x = load("en-male")
    full = pulses_v2("nb", 12)  # the coder of the tables and of examples/mdct_lpc.py
    codec = full.stages[0]
    res = full(x, SR)
    y = numpy(res.audio)[: len(x)]
    post = numpy(postprocess(res.audio, SR, order(SR), tilt=0))[: len(x)]
    mastered = numpy(master(post, SR, **VERSIONS["master-v4"]))[: len(x)]

    # one voiced frame: the one centred on the sparkline window of the other figures
    w0 = voiced_window(x)
    t = torch.tensor(x, dtype=torch.float64)
    X = numpy(codec.forward(codec.frames(t)))
    E = numpy(res.streams["envelope"])
    p = numpy(res.streams["u"])
    f = (w0 + 120) // 160 + 1  # the frame centred on that window
    U = X[f] / E[f]
    s = np.sqrt(np.mean(U**2)) + 1e-9
    Ut = np.sign(U) * np.abs(U / s) ** codec.alpha * s  # search target
    V = numpy(torch.tensor(p[f]) @ codec.basis().T)  # pulses -> flat spectrum
    sv = np.sqrt(np.mean(V**2)) + 1e-9
    Uh = np.sign(V) * np.abs(V / sv) ** (1 / codec.alpha) * sv  # decoder expands
    K = int(np.sum(np.abs(p[f]) > 0))

    def mag(v):
        return r(np.abs(v) / (np.abs(v).max() + 1e-12), 3)

    def db(v):
        v = 20 * np.log10(np.abs(v) / np.abs(v).max() + 1e-9)
        return r(np.clip(v + 50, 0, 50) / 50, 3)

    def wave(z):
        s = np.asarray(z)[w0 : w0 + 240][::2]
        return r(s / (np.abs(s).max() + 1e-9), 3)

    stages = [
        {
            "sym": "x[n]",
            "label": "speech",
            "plot": {"kind": "wave", "v": wave(x)},
            "src": "/audio/speech-compression/pipe-orig.wav",
        },
        {
            "sym": "E_k",
            "label": "LPC envelope",
            "note": "30 bits, best of 8 LSF sets",
            "plot": {"kind": "curve", "v": db(E[f])},
        },
        {
            "sym": "Ũ_k",
            "label": "|X/E|^0.7",
            "note": "companded: the search target",
            "plot": {"kind": "bars", "v": mag(Ut)},
        },
        {
            "sym": "p[n]",
            "label": "pulses",
            "note": f"{K} of 160 positions, sent",
            "plot": {"kind": "bars", "v": mag(p[f])},
        },
        {
            "sym": "Û_k",
            "label": "expanded",
            "note": "decoder: |V|^(1/0.7)",
            "plot": {"kind": "bars", "v": mag(Uh)},
        },
        {
            "sym": "x̂[n]",
            "label": "decoded",
            "note": "g·E·Û, inverse MDCT",
            "plot": {"kind": "wave", "v": wave(y)},
            "src": save("pipe-pulses-raw", y),
        },
        {
            "sym": "ŷ[n]",
            "label": "post + master",
            "note": f"{res.kbps:.0f} kbps",
            "plot": {"kind": "wave", "v": wave(mastered)},
            "src": save("pipe-pulses-master", mastered),
        },
    ]
    save("pipe-pulses-post", post)
    out = {
        "codec": "MDCT-domain LPC, sparse pulses",
        "kbps": 12,
        **quality(x, post),  # PESQ after the post-filter, as in the tables
        "stages": stages,
    }
    (DATA / "pulse_pipeline.json").write_text(json.dumps(out) + "\n")
    print(f"frame {f}, {K} pulses, {res.kbps:.2f} kbps", quality(x, post))


if __name__ == "__main__":
    main()
