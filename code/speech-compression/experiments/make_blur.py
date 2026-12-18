"""The envelope from a blurred transform: train the split VQ of the band levels and
compare the four coders {block DCT, MDCT} x {blurred envelope, LPC envelope} at equal
bits, at 8 and 16 kHz.

The blurred envelope is the mean |X_k| over 20 equal bands, on a log2 scale with the
frame mean removed, sent with a split VQ of 7 + 7 + 6 levels at 10 bits each (30 bits,
the same as the LSF split VQ of the LPC envelope). Training speech: LibriTTS-R
train-clean-100 (fetch_train.py).

    python make_blur.py           # trains codebooks/blur-*.pt, writes data/blur.json
    python make_blur.py --eval    # keep the codebooks
"""

import json
import math
import pathlib
import sys

import numpy as np
import torch
from codecflow.core import DTYPE, device
from make_assets import DATA, SR, load, numpy, quality, r, save, voiced_window
from make_coders import NAMES, lsf_vq, wave_of
from make_lsf import TRAIN, kmeans
from make_wideband import quality_wb

from codecflow import DCTLPC, BlurDCT, Codec, LogUniform, SplitVQ

BOOKS = pathlib.Path(__file__).resolve().parents[1] / "codebooks"
BANDS = 20
SPLIT = (7, 7, 6)
BITS = (10, 10, 10)
SETUPS = {  # tag: rate, hop, grid
    "nb": (8000, 160, [32, 24, 16, 12]),
    "wb": (16000, 320, [64, 48, 32, 24]),
}


# --------------------------------------------------------------------------------------
# Codecs
# --------------------------------------------------------------------------------------
def blur_vq(tag, transform):
    books = torch.load(BOOKS / f"blur-{tag}-{transform}.pt")
    return SplitVQ([b.to(DTYPE) for b in books])


def blur_codec(tag, kbps, transform="mdct", vq=None):
    rate, hop, _ = SETUPS[tag]
    stage = BlurDCT(
        hop=hop,
        kbps=kbps,
        env_bands=BANDS,
        env_quant=vq or blur_vq(tag, transform),
        gain_quant=LogUniform(6, 1e-5, 10.0),
        shape=1.6,
        noise_fill=0.3 if tag == "nb" else 0.5,
        transform=transform,
    )
    name = ("MDCT" if transform == "mdct" else "Block DCT") + ", blurred envelope"
    return Codec([stage], name)


def lpc_codec(tag, kbps, transform="mdct"):
    if tag == "nb":
        stage = DCTLPC(
            hop=160,
            kbps=kbps,
            lpc_quant=lsf_vq("nb-30"),
            gain_quant=LogUniform(6, 1e-4, 10.0),
            shape=1.6,
            noise_fill=0.3,
            transform=transform,
        )
    else:
        stage = DCTLPC(
            hop=320,
            kbps=kbps,
            lpc_quant=lsf_vq("wb-30"),
            gain_quant=LogUniform(5, 1e-5, 10.0),
            shape=1.6,
            noise_fill=0.5,
            bands=16,
            transform=transform,
        )
    name = ("MDCT" if transform == "mdct" else "Block DCT") + ", LPC envelope"
    return Codec([stage], name)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def levels_of(stage, x, quiet_db=-50.0):
    raw = stage.frames(x)
    e = 10 * torch.log10(raw.pow(2).mean(1) + 1e-12)
    raw = raw[e > e.max() + quiet_db]
    return stage.levels(stage.forward(raw))


def train(tag, transform):
    rate, hop, _ = SETUPS[tag]
    stage = BlurDCT(hop=hop, env_bands=BANDS, transform=transform)
    d = np.load(TRAIN)
    sig, lens = d[tag], d["lens"]
    lens = lens if rate == 16000 else lens // 2
    out, start = [], 0
    for n in lens:
        x = torch.from_numpy(sig[start : start + n]).to(DTYPE)
        out.append(levels_of(stage, x))
        start += n
    v = torch.cat(out).to(device())
    print(tag, transform, "training vectors:", len(v), flush=True)
    books, s = [], 0
    for size, b in zip(SPLIT, BITS):
        books.append(kmeans(v[:, s : s + size], 2**b).cpu().float())
        s += size
    BOOKS.mkdir(exist_ok=True)
    torch.save(books, BOOKS / f"blur-{tag}-{transform}.pt")


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def mean_q(codec, tag):
    rate, hop, _ = SETUPS[tag]
    rows, kb = [], 0.0
    for n in NAMES:
        x = load(n, rate)
        out = codec(x, rate)
        y = numpy(out.audio)[: len(x)]
        rows.append(quality(x, y) if tag == "nb" else quality_wb(x, y))
        kb = sum(out.bits.values()) * rate / hop / 1000
    q = {
        k: round(float(np.mean([r[k] for r in rows])), 2 if k == "pesq" else 3)
        for k in rows[0]
    }
    return {"kbps": round(kb, 1), **q}


def envelope_view(clip="en-female"):
    """One voiced frame: |X_k| of the block DCT, the band means, the blurred envelope
    and the LPC envelope, in dB below the frame peak (for the figure)."""
    st = BlurDCT(hop=160, env_bands=BANDS, transform="dct")
    raw = st.frames(load(clip))
    e = raw.pow(2).mean(1)
    i = int(torch.nonzero(e > 0.5 * e.max()).flatten()[0]) + 2
    X = st.forward(raw[i : i + 1])
    lv = torch.log2(X.abs().reshape(1, BANDS, -1).mean(-1) + 1e-9)
    E = st.smooth(lv)[0]
    lp = DCTLPC(hop=160, lpc_quant=None, gain_quant=None)
    El = lp.envelope(lp.reflection(raw[i : i + 1], 8000))[0]
    El = El * (E.pow(2).mean() / El.pow(2).mean()).sqrt()
    db = lambda v: 20 * torch.log10(v.abs() + 1e-9)
    top = float(db(X[0]).max())
    f = (torch.arange(160, dtype=DTYPE) + 0.5) * 25
    U = X[0] / E
    return {
        "f": [round(float(v), 1) for v in f],
        "mag": [round(float(v) - top, 2) for v in db(X[0])],
        "env": [round(float(v) - top, 2) for v in db(E)],
        "lpc": [round(float(v) - top, 2) for v in db(El)],
        "bands": [round(float(v) * 20 * math.log10(2) - top, 2) for v in lv[0]],
        "flat": [round(float(v), 3) for v in U / U.pow(2).mean().sqrt()],
        "frame": i,
    }


def pipeline(kbps=32):
    """The block-DCT coder with the blurred envelope, stage by stage, for the figure."""
    x = load("en-male")
    w0 = voiced_window(x)
    codec = blur_codec("nb", kbps, "dct")
    res = codec(x, SR)
    y = numpy(res.audio)[: len(x)]
    st = codec.stages[0]
    raw = st.frames(x)
    f = (w0 + 120) // 160 + 1
    X = st.forward(raw[f : f + 1])
    E = st.smooth(res.streams["env"][f : f + 1])
    g = float(torch.as_tensor(res.streams["g"]).reshape(-1)[f])
    U = X / E / g
    bits = st.alloc(E, st.budget(SR))
    X, E, U, bits = (numpy(v)[0] for v in (X, E, U, bits))
    top = np.abs(X).max()
    db = lambda v, ref: r(
        np.clip(20 * np.log10(np.abs(v) / ref + 1e-9) + 60, 0, 60) / 60, 3
    )
    stages = [
        {
            "sym": "x[n]",
            "label": "speech",
            "plot": {"kind": "wave", "v": wave_of(x, slice(w0, w0 + 240))},
            "src": "/audio/speech-compression/pipe-orig.wav",
        },
        {
            "sym": "X[k]",
            "label": "DCT",
            "note": "160 bins per 20 ms",
            "plot": {"kind": "bars", "v": db(X, top)},
        },
        {
            "sym": "E_k",
            "label": "blurred |X|",
            "note": "20 band means, 30 bits",
            "plot": {"kind": "curve", "v": db(E, E.max())},
        },
        {
            "sym": "U[k]",
            "label": "X / E",
            "note": "flat",
            "plot": {"kind": "bars", "v": db(U, np.abs(U).max())},
        },
        {
            "sym": "b_k",
            "label": "bits per bin",
            "note": "from E, so free",
            "plot": {"kind": "bars", "v": r(bits / 6, 3), "steps": True},
        },
        {
            "sym": "x̂[n]",
            "label": "decoded",
            "note": f"{res.kbps:.0f} kbps",
            "plot": {"kind": "wave", "v": wave_of(y, slice(w0, w0 + 240))},
            "src": save(f"blurdct-{kbps}", y),
        },
    ]
    return {"codec": codec.name, "kbps": kbps, **quality(x, y), "stages": stages}


def clips():
    """The lowest bitrates of the results section: 12 kbps at 8 kHz (rate-distortion
    allocation) and 24 kbps at 16 kHz, on the clips of the other players."""
    from make_rd import rd_codec
    from make_wideband import DEMO

    out = []
    x = load("en-male")
    y = numpy(rd_codec(12)(x, SR).audio)[: len(x)]
    out.append({"label": "12 kbps", "kbps": 12, "src": save("mdctlpc-12", y)})
    x = load(DEMO, 16000)
    y = numpy(lpc_codec("wb", 24)(x, 16000).audio)[: len(x)]
    out.append({"label": "24 kbps", "kbps": 24, "src": save("wb-dctlpc-24", y, 16000)})
    return out


def main(retrain=True):
    for tag in SETUPS:
        for tr in ("dct", "mdct"):
            if retrain or not (BOOKS / f"blur-{tag}-{tr}.pt").exists():
                train(tag, tr)
    out = {"bands": BANDS, "split": SPLIT, "bits": BITS}
    for tag, (rate, hop, grid) in SETUPS.items():
        rows = []
        for tr in ("dct", "mdct"):
            for env, make in (("blur", blur_codec), ("lpc", lpc_codec)):
                cells = {kb: mean_q(make(tag, kb, tr), tag) for kb in grid}
                rows.append({"transform": tr, "envelope": env, "cells": cells})
                print(tag, tr, env, {k: c["pesq"] for k, c in cells.items()}, flush=True)
        out[tag] = {"points": grid, "rows": rows}
    out["view"] = envelope_view()
    out["pipeline"] = pipeline()
    out["clips"] = clips()
    (DATA / "blur.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(retrain="--eval" not in sys.argv)
