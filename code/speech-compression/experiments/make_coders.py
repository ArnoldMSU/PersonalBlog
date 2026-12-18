"""Figures and sounds for the coder sections of the write-up: adaptive quantization on
wavelet bands and the LPC envelope in the MDCT domain.

    python make_coders.py        # after fetch_clips.py; about two minutes

Writes audio to public/audio/speech-compression/ and the data the page draws (curves,
pipelines, tables) to src/content/writing/speech-compression/data/coders.json.
"""

import json
import pathlib

import numpy as np
import pywt
import torch
from make_assets import DATA, SR, load, numpy, quality, r, save, voiced_window
from scipy.interpolate import make_smoothing_spline
from scipy.signal import welch

from codecflow import (
    DCTLPC,
    LAR,
    AdaptiveDelta,
    Codec,
    LogUniform,
    LSFSplitVQ,
    Wavelet,
)

NAMES = ["en-male", "en-female", "en-male-2", "en-female-2"]
LAR10 = LAR([5, 5, 5, 5, 4, 4, 4, 4, 3, 2])  # 41 bits for 10 reflection coefficients
BOOKS = pathlib.Path(__file__).resolve().parents[1] / "codebooks"


def lsf_vq(name: str) -> LSFSplitVQ:
    """Trained split VQ of the LSFs (make_lsf.py): "nb-30" at 8 kHz, "wb-30" at 16 kHz,
    3 + 3 + 4 LSFs with 10 bits each."""
    books = torch.load(BOOKS / f"lsf-{name}.pt")
    return LSFSplitVQ([b.to(torch.float64) for b in books])


# --------------------------------------------------------------------------------------
# Codecs
# --------------------------------------------------------------------------------------
SCALE = LogUniform(5, 1e-4, 2.0)  # 5-bit log RMS per band and 20 ms frame


def wavelet_codec(bits=None, kbps=None, low="pcm", levels=3, frame=160) -> Codec:
    """Fixed `bits` per band (low band first), or, with `kbps`, bits chosen per frame
    from the band scales by reverse water-filling inside a fixed budget (the decoder has
    the scales, so the allocation costs no bits)."""
    n = levels + 1
    budget = None
    if kbps is not None:
        fps = SR * 2 ** (levels - 3) / frame
        budget = int(round(kbps * 1000 / fps)) - SCALE.bits * n
        bits = (0,) * n
    coder = AdaptiveDelta(
        bits,
        budget=budget,
        frame=frame,
        modes=(low,) + ("pcm",) * levels,
        weights=(0.0,) * n,
        scale_quant=SCALE,
    )
    split = Wavelet("db5", levels=levels)
    return (split >> coder).named("Wavelet + adaptive quantizer")


def dct_lpc_codec(kbps=20, transform="mdct") -> Codec:
    stage = DCTLPC(
        hop=160,
        kbps=kbps,
        lpc_quant=lsf_vq("nb-30"),
        gain_quant=LogUniform(6, 1e-4, 10.0),
        shape=1.6,
        noise_fill=0.3,
        transform=transform,
    )
    name = "MDCT-domain LPC" if transform == "mdct" else "Block-DCT LPC"
    return Codec([stage], name)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def mean_quality(fn):
    rows = [quality(x, fn(x)[: len(x)]) for x in (load(n) for n in NAMES)]
    return {k: round(float(np.mean([q[k] for q in rows])), 3) for k in rows[0]}


def wave_of(x, win):
    s = np.asarray(x)[win][::2]
    return r(s / (np.abs(s).max() + 1e-9), 3)


# --------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------
def wavelet_section():
    x = load("en-male")
    w0 = voiced_window(x)
    codec = wavelet_codec((5, 4, 3, 2))  # 24 kbps
    res = codec(x, SR)
    y = numpy(res.audio)[: len(x)]
    bands = [numpy(b) for b in res.streams["bands"]]
    names = ["0–0.5 kHz", "0.5–1 kHz", "1–2 kHz", "2–4 kHz"]
    bits = codec.stages[1].bits
    stages = [
        {
            "sym": "x[n]",
            "label": "speech",
            "plot": {"kind": "wave", "v": wave_of(x, slice(w0, w0 + 240))},
            "src": "/audio/speech-compression/pipe-orig.wav",
        }
    ]
    for j, (band, name) in enumerate(zip(bands, names)):
        step = [8, 8, 4, 2][j]
        alone = [np.zeros_like(b) for b in bands]
        alone[j] = band

        heard = pywt.waverec(alone, "db5", mode="periodization")[: len(x)]
        lo = w0 // step
        stages.append(
            {
                "sym": f"band {j + 1}",
                "label": name,
                "note": f"{bits[j]} bits per sample",
                "plot": {
                    "kind": "wave",
                    "v": r(
                        band[lo : lo + 240 // step]
                        / (np.abs(band[lo : lo + 240 // step]).max() + 1e-9),
                        3,
                    ),
                },
                "src": save(f"wax-band{j + 1}", heard),
            }
        )
    stages.append(
        {
            "sym": "x̂[n]",
            "label": "decoded",
            "note": "24 kbps",
            "plot": {"kind": "wave", "v": wave_of(y, slice(w0, w0 + 240))},
            "src": save("wax", y),
        }
    )
    adaptive = {kb: wavelet_codec(kbps=kb) for kb in (32, 24)}
    return {
        "pipeline": {
            "codec": codec.name,
            "kbps": 24,
            **quality(x, y),
            "stages": stages,
        },
        "audio": [
            {"label": "Original", "src": "/audio/speech-compression/pipe-orig.wav"},
            *[
                {
                    "label": f"{kb} kbps, adaptive bits",
                    "kbps": kb,
                    "src": save(f"wax-adapt-{kb}", numpy(c(x, SR).audio)[: len(x)]),
                }
                for kb, c in adaptive.items()
            ],
            {
                "label": "24 kbps, fixed bits 5·4·3·2",
                "kbps": 24,
                "src": "/audio/speech-compression/wax.wav",
            },
        ],
    }


def dct_lpc_section():
    x = load("en-male")
    w0 = voiced_window(x)
    codec = dct_lpc_codec(16)
    res = codec(x, SR)
    y = numpy(res.audio)[: len(x)]
    st = codec.stages[0]
    f = (w0 + 120) // 160 + 1
    k = numpy(res.streams["k"])[f]
    g = float(np.ravel(numpy(res.streams["g"]))[f])
    E = numpy(st.envelope(k))
    win, C = map(numpy, st.mdct())
    xp = np.pad(x, (160, 160 * len(numpy(res.streams["g"])) - len(x)))
    X = C @ (win * xp[f * 160 : f * 160 + 320])
    U = X / E / g
    bits = numpy(st.alloc(torch.tensor(E), st.budget(SR)))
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
            "label": "MDCT",
            "note": "160 bins per 20 ms",
            "plot": {"kind": "bars", "v": db(X, top)},
        },
        {
            "sym": "E_k",
            "label": "LPC envelope",
            "note": "1/|A| at each bin, 30 bits",
            "plot": {"kind": "curve", "v": db(E, E.max())},
        },
        {
            "sym": "U[k]",
            "label": "X / E",
            "note": "flat: the source",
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
            "src": save("dctlpc", y),
        },
    ]
    # Long-term spectra of the speech and of the coding noise: noise follows the envelope.
    # Short Welch segments (16 ms, 62.5 Hz bins) average the harmonics away.
    fr, Px = welch(x, SR, nperseg=128)
    _, Pn = welch(x - y, SR, nperseg=128)
    # dB values as a smoothing spline on a fine grid, so the plotted lines are smooth
    ref = Px.max()
    ff = np.linspace(0, fr[-1], 401)

    def dB(P):
        return make_smoothing_spline(fr, 10 * np.log10(P / ref + 1e-12), lam=3e7)(ff)

    spectra = {"f": r(ff / 1000, 4), "speech": r(dB(Px), 2), "noise": r(dB(Pn), 2)}
    best = dct_lpc_codec(24)
    return {
        "pipeline": {
            "codec": codec.name,
            "kbps": 16,
            **quality(x, y),
            "stages": stages,
        },
        "spectra": spectra,
        "audio": [
            {"label": "Original", "src": "/audio/speech-compression/pipe-orig.wav"},
            {
                "label": "24 kbps",
                "kbps": 24,
                "src": save("dctlpc-24", numpy(best(x, SR).audio)[: len(x)]),
            },
            {
                "label": "16 kbps",
                "kbps": 16,
                "src": "/audio/speech-compression/dctlpc.wav",
            },
        ],
    }


def main():
    out = {
        "wavelet": wavelet_section(),
        "dct_lpc": dct_lpc_section(),
    }
    wav = mean_quality(lambda s: numpy(wavelet_codec(kbps=24)(s, SR).audio))
    dct = mean_quality(lambda s: numpy(dct_lpc_codec(16)(s, SR).audio))
    out["table"] = [  # rows for the league table at the top of the post
        {
            "codec": "Wavelet, adaptive bits",
            "family": "waveform",
            "kbps": 24,
            "stoi": wav["stoi"],
            "pesq": round(wav["pesq"], 2),
        },
        {
            "codec": "MDCT-domain LPC",
            "family": "transform",
            "kbps": 16,
            "stoi": dct["stoi"],
            "pesq": round(dct["pesq"], 2),
        },
    ]
    (DATA / "coders.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
