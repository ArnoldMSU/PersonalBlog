"""Figures and sounds for the coder sections of the write-up: adaptive quantization on
wavelet bands and the LPC envelope in the DCT domain.

    python make_coders.py        # after fetch_clips.py; about two minutes

Writes audio to public/audio/speech-compression/ and the data the page draws (curves,
pipelines, tables) to src/content/writing/speech-compression/data/coders.json.
"""

import json

import numpy as np
import pywt
from scipy.interpolate import PchipInterpolator
from scipy.signal import welch

from codecflow import (
    LAR,
    AdaptiveDelta,
    Codec,
    DCTLPC,
    LogUniform,
    Wavelet,
)
from make_assets import DATA, SR, load, quality, r, save, voiced_window

NAMES = ["en-male", "en-female", "en-male-2", "en-female-2"]
LAR10 = LAR([5, 5, 5, 5, 4, 4, 4, 4, 3, 2])  # 41 bits for 10 reflection coefficients


# --------------------------------------------------------------------------------------
# Codecs
# --------------------------------------------------------------------------------------
def wavelet_codec(
    bits=(5, 4, 4, 2), low="pcm"
) -> Codec:
    modes = (low, "pcm", "pcm", "pcm")
    scale = LogUniform(5, 1e-4, 2.0)  # RMS
    coder = AdaptiveDelta(
        bits, modes=modes, scale_quant=scale
    )
    split = Wavelet("db5", levels=3)
    name = "Wavelet + adaptive quantizer"
    return (split >> coder).named(name)


def dct_lpc_codec(kbps=20) -> Codec:
    stage = DCTLPC(
        hop=160,
        kbps=kbps,
        lpc_quant=LAR10,
        gain_quant=LogUniform(6, 1e-4, 10.0),
        shape=1.6,
        noise_fill=0.3,
    )
    return Codec([stage], "DCT-domain LPC")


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
    codec = wavelet_codec()
    res = codec(x, SR)
    y = res.audio[: len(x)]
    bands = res.streams["bands"]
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
            "note": f"{res.kbps:.0f} kbps",
            "plot": {"kind": "wave", "v": wave_of(y, slice(w0, w0 + 240))},
            "src": save("wax", y),
        }
    )
    ladder = []
    for b in [(4, 4, 3, 2), (5, 4, 4, 2), (5, 5, 4, 3)]:
        row = {"bits": list(b)}
        for low in ("pcm", "delta"):
            c = wavelet_codec(b, low)
            q = mean_quality(lambda s: c(s, SR).audio)
            row[low] = q["pesq"]
            row[f"{low}_stoi"] = q["stoi"]
        row["kbps"] = round(wavelet_codec(b)(x, SR).kbps, 1)
        ladder.append(row)
        print("wavelet", row, flush=True)
    best = wavelet_codec((5, 5, 4, 3))
    return {
        "pipeline": {
            "codec": codec.name,
            "kbps": round(res.kbps, 1),
            **quality(x, y),
            "stages": stages,
        },
        "ladder": ladder,
        "audio": [
            {"label": "Original", "src": "/audio/speech-compression/pipe-orig.wav"},
            {
                "label": f"{res.kbps:.0f} kbps",
                "meta": "bits 5·4·4·2",
                "src": "/audio/speech-compression/wax.wav",
            },
            {
                "label": f"{best(x, SR).kbps:.0f} kbps",
                "meta": "bits 5·5·4·3",
                "src": save("wax-31", best(x, SR).audio[: len(x)]),
            },
        ],
    }


def dct_lpc_section():
    x = load("en-male")
    w0 = voiced_window(x)
    codec = dct_lpc_codec(20)
    res = codec(x, SR)
    y = res.audio[: len(x)]
    st = codec.stages[0]
    f = (w0 + 120) // 160 + 1
    k = res.streams["k"][f]
    g = float(np.ravel(res.streams["g"])[f])
    E = st.envelope(k)
    win, C = st.mdct()
    xp = np.pad(x, (160, 160 * len(res.streams["g"]) - len(x)))
    X = C @ (win * xp[f * 160 : f * 160 + 320])
    U = X / E / g
    bits = st.alloc(E, st.budget(SR))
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
            "note": "1/|A| at each bin, 41 bits",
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
    # dB values on a 4x finer grid (monotone cubic), so the plotted lines are smooth
    ref = Px.max()
    ff = np.linspace(0, fr[-1], 4 * len(fr) - 3)
    dB = lambda P: PchipInterpolator(fr, 10 * np.log10(P / ref + 1e-12))(ff)  # noqa: E731
    spectra = {"f": r(ff / 1000, 3), "speech": r(dB(Px), 1), "noise": r(dB(Pn), 1)}
    ladder = []
    for kb in (12, 16, 20, 24):
        c = dct_lpc_codec(kb)
        ladder.append({"kbps": kb, **mean_quality(lambda s: c(s, SR).audio)})
        print("dctlpc", ladder[-1], flush=True)
    best = dct_lpc_codec(24)
    return {
        "pipeline": {
            "codec": codec.name,
            "kbps": round(res.kbps, 1),
            **quality(x, y),
            "stages": stages,
        },
        "spectra": spectra,
        "ladder": ladder,
        "audio": [
            {"label": "Original", "src": "/audio/speech-compression/pipe-orig.wav"},
            {
                "label": "20 kbps",
                "meta": f"PESQ {ladder[2]['pesq']:.2f}",
                "src": "/audio/speech-compression/dctlpc.wav",
            },
            {
                "label": "24 kbps",
                "meta": f"PESQ {ladder[3]['pesq']:.2f}",
                "src": save("dctlpc-24", best(x, SR).audio[: len(x)]),
            },
        ],
    }


def main():
    out = {
        "wavelet": wavelet_section(),
        "dct_lpc": dct_lpc_section(),
    }
    wav = out["wavelet"]["ladder"][1]
    dct = out["dct_lpc"]["ladder"][2]
    out["table"] = [  # rows for the league table at the top of the post
        {
            "codec": "Wavelet + adaptive quantizer",
            "family": "waveform",
            "kbps": wav["kbps"],
            "stoi": wav["pcm_stoi"],
            "pesq": wav["pcm"],
        },
        {
            "codec": "DCT-domain LPC",
            "family": "transform",
            "kbps": dct["kbps"],
            "stoi": dct["stoi"],
            "pesq": dct["pesq"],
        },
    ]
    (DATA / "coders.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
