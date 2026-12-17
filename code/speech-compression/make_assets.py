"""Every figure and sound in the first section of the write-up.

    python fetch_clips.py && python make_assets.py

Writes audio to public/audio/speech-compression/ and figure data (JSON + PNGs) next to the
post in src/content/writing/speech-compression/data/. Figures are drawn by the site's own
components from this data, so they share its fonts and colours.
"""

import json
import pathlib

import numpy as np
import soundfile as sf
import torch
from pesq import pesq
from pystoi import stoi
from scipy.fft import dct
from scipy.signal import resample_poly

from codecflow import (
    ADPCM,
    LAR,
    LPC,
    PCM,
    Codec,
    Excitation,
    Frames,
    Gain,
    LogUniform,
    MDCTCoder,
    MuLaw,
    Pitch,
    PreEmphasis,
    ResidualCoder,
    Sync,
)
from codecflow import dsp

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLIPS = pathlib.Path(__file__).parent / "data" / "clips"
AUDIO = ROOT / "public" / "audio" / "speech-compression"
DATA = ROOT / "src" / "content" / "writing" / "speech-compression" / "data"
SR = 8000  # narrowband: the telephone world of the first section

# ---------------------------------------------------------------------------- codecs
# One codec per family, each at the lowest bitrate that still sounds good.
lar = LAR([5, 5, 5, 5, 4, 4, 4, 4, 3, 2])  # 41 bits for 10 reflection coefficients

mulaw = (Frames(180) >> PCM(MuLaw(8))).named("μ-law PCM (G.711)")
adpcm = (Frames(180) >> ADPCM(4)).named("ADPCM (IMA)")


def transform(kbps, noise_fill=True) -> Codec:
    stage = MDCTCoder(
        hop=160,
        kbps=kbps,
        noise_fill=noise_fill,
    )
    name = "MDCT transform coder"
    return Codec([stage], name)


# 5-bit log gain; 7-bit F0 (0 = unvoiced)
GAIN5 = LogUniform(5, 1e-4, 1.0)
PITCH7 = LogUniform(7, 60, 400, zero=True)

# 22.5 ms frames; the vocal tract in 41 bits;
# the source coded in a closed loop
# (pitch lag, gain, 2 bits per sample).
hybrid = (
    PreEmphasis(0.9375)
    >> Frames(180)
    >> LPC(10, quant=lar, gamma=0.9)
    >> ResidualCoder(
        lar,
        bits=2,
        subframes=4,
        gain_quant=GAIN5,
    )
).named("LPC + coded residual")
hybrid3 = hybrid.replace(
    ResidualCoder,
    ResidualCoder(lar, bits=3, subframes=4, gain_quant=GAIN5),
)

# region: vocoder
vocoder = (
    PreEmphasis(0.9375)
    >> Frames(180)  # 22.5 ms at 8 kHz
    >> LPC(10, quant=lar)  # 41 bits
    >> Pitch(60, 400, quant=PITCH7)  # 7 bits
    >> Gain(quant=GAIN5)  # 5 bits
    >> Excitation()  # pulses or noise
    >> Sync(1)  # 1 bit: 54 bits = 2.4 kbps
).named("LPC vocoder")
# endregion

TABLE = [  # (codec, family)
    (mulaw, "waveform"),
    (adpcm, "waveform"),
    (hybrid3, "hybrid"),
    (hybrid, "hybrid"),
    (transform(24), "transform"),
    (transform(16), "transform"),
    (transform(12), "transform"),
    (vocoder, "parametric"),
]


# ---------------------------------------------------------------------------- helpers
def numpy(v) -> np.ndarray:
    """A codec tensor (on any device) or array-like as a NumPy array, for files, plots
    and the PESQ/STOI tools."""
    return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)


def load(name, rate=SR):
    x, sr = sf.read(CLIPS / f"{name}.wav")
    x = resample_poly(x, rate, sr) if sr != rate else x
    return 0.5 * x / np.abs(x).max()


def save(name, x, rate=SR):
    AUDIO.mkdir(parents=True, exist_ok=True)
    x = numpy(x)
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    sf.write(AUDIO / f"{name}.wav", x, rate, subtype="PCM_16")
    return f"/audio/speech-compression/{name}.wav"


def r(v, d=1):
    return [round(float(a), d) for a in numpy(v)]


def quality(x, y, rate=SR):
    x, y = numpy(x), numpy(y)[: len(x)]
    return {
        "stoi": round(float(stoi(x, y, rate)), 3),
        "pesq": round(float(pesq(rate, x, y, "nb")), 2),
    }


# ---------------------------------------------------------------------------- table
def league_table():
    names = ["en-male", "en-female", "en-male-2", "en-female-2"]
    rows = []
    for codec, family in TABLE:
        q = {"stoi": [], "pesq": []}
        for n in names:
            x = load(n)
            out = codec(x, SR)
            for k, v in quality(x, numpy(out.audio)).items():
                q[k].append(v)
        rows.append(
            {
                "codec": codec.name,
                "family": family,
                "kbps": round(out.kbps, 1),
                **{
                    k: round(float(np.mean(v)), 2 if k == "pesq" else 3)
                    for k, v in q.items()
                },
            }
        )
        print(
            f"{codec.name:28s} {out.kbps:6.1f} kbps  "
            f"STOI {rows[-1]['stoi']:.3f}  PESQ {rows[-1]['pesq']:.2f}"
        )
    return rows


# ---------------------------------------------------------------------------- pipelines
def voiced_window(x, n=240):
    """Start of the loudest clearly voiced 30 ms window: where the sparklines look."""
    best, at = -1.0, 0
    for i in range(0, len(x) - n, 80):
        f = x[i : i + n]
        _, s = dsp.pitch_autocorr(f, SR, 60, 400)
        score = np.mean(f**2) * s**4
        if score > best:
            best, at = score, i
    return at


def pipelines():
    x = load("en-male")
    w0 = voiced_window(x)
    win = slice(w0, w0 + 240)
    wave = lambda s: r(
        np.asarray(s)[win][::2] / (np.abs(np.asarray(s)[win]).max() + 1e-9), 3
    )
    out = {}

    # waveform: ADPCM --------------------------------------------------------------
    res = adpcm(x, SR)
    y = numpy(res.audio)[: len(x)]
    d = x - np.r_[0, y[:-1]]  # IMA predicts the next sample as the last decoded one
    out["waveform"] = {
        "codec": adpcm.name,
        "kbps": round(res.kbps, 1),
        **quality(x, y),
        "stages": [
            {
                "sym": "x[n]",
                "label": "speech",
                "plot": {"kind": "wave", "v": wave(x)},
                "src": save("pipe-orig", x),
            },
            {
                "sym": "x̂[n−1]",
                "label": "prediction",
                "note": "last decoded sample",
                "plot": {"kind": "wave", "v": wave(np.r_[0, y[:-1]])},
            },
            {
                "sym": "d[n]",
                "label": "difference, 4 bits",
                "note": "step adapts to loudness",
                "plot": {"kind": "wave", "v": wave(d)},
                "src": save("pipe-adpcm-diff", d),
            },
            {
                "sym": "x̂[n]",
                "label": "decoded",
                "note": f"{res.kbps:.0f} kbps",
                "plot": {"kind": "wave", "v": wave(y)},
                "src": save("pipe-adpcm", y),
            },
        ],
    }

    # transform: MDCT ---------------------------------------------------------------
    codec = transform(16)
    res = codec(x, SR)
    y = numpy(res.audio)[: len(x)]
    bare = numpy(transform(16, noise_fill=False)(x, SR).audio)[: len(x)]
    st = codec.stages[0]
    frame = (w0 + 120) // 160 + 1
    X = np.abs(numpy(res.streams["shape"])[frame])
    win_, C = map(numpy, st.mdct_mats())
    xp = np.pad(x, (160, 160 * (len(numpy(res.streams["band_db"]))) - len(x)))
    Xtrue = np.abs(C @ (win_ * xp[frame * 160 : frame * 160 + 320]))
    bits = numpy(st.alloc(res.streams["band_db"][frame], st.budget(SR)))
    db = lambda v: r(
        np.clip(20 * np.log10(v / (Xtrue.max() + 1e-12) + 1e-9) + 60, 0, 60) / 60, 3
    )
    out["transform"] = {
        "codec": codec.name,
        "kbps": round(res.kbps, 1),
        **quality(x, y),
        "stages": [
            {
                "sym": "x[n]",
                "label": "speech",
                "plot": {"kind": "wave", "v": wave(x)},
                "src": "/audio/speech-compression/pipe-orig.wav",
            },
            {
                "sym": "X[k]",
                "label": "MDCT",
                "note": "160 coefficients per 20 ms",
                "plot": {"kind": "bars", "v": db(Xtrue)},
            },
            {
                "sym": "b_j",
                "label": "bits per band",
                "note": "loud bands get more",
                "plot": {
                    "kind": "bars",
                    "v": r(np.repeat(bits, np.diff(st.edges)) / 7, 3),
                    "steps": True,
                },
            },
            {
                "sym": "X̂[k]",
                "label": "quantized",
                "note": "empty bands stay silent",
                "plot": {"kind": "bars", "v": db(X)},
                "src": save("pipe-mdct-bare", bare),
            },
            {
                "sym": "x̂[n]",
                "label": "decoded",
                "note": f"{res.kbps:.0f} kbps, noise in empty bands",
                "plot": {"kind": "wave", "v": wave(y)},
                "src": save("pipe-mdct", y),
            },
        ],
    }

    # hybrid: LPC + coded residual ----------------------------------------------------
    wire, enc = hybrid.encode(x, SR)
    y = hybrid.decode(wire, SR, len(x))
    res_ = hybrid(x, SR)
    e = numpy(enc["residual"]).reshape(-1)[: len(x)]
    eq = numpy(enc["_exc"]).reshape(-1)[: len(x)]
    k = numpy(enc["k"])[(w0 + 120) // 180]
    env = envelope(k)
    out["hybrid"] = {
        "codec": hybrid.name,
        "kbps": round(res_.kbps, 1),
        **quality(x, y),
        "stages": [
            {
                "sym": "x[n]",
                "label": "speech",
                "plot": {"kind": "wave", "v": wave(x)},
                "src": "/audio/speech-compression/pipe-orig.wav",
            },
            {
                "sym": "A(z)",
                "label": "vocal tract",
                "note": "10 numbers, 41 bits",
                "plot": {"kind": "curve", "v": env},
            },
            {
                "sym": "e[n]",
                "label": "residual",
                "note": "what prediction misses",
                "plot": {"kind": "wave", "v": wave(e)},
                "src": save("pipe-residual", e),
            },
            {
                "sym": "ê[n]",
                "label": "coded residual",
                "note": "pitch copy + 2 bits/sample",
                "plot": {"kind": "wave", "v": wave(eq)},
                "src": save("pipe-residual-q", eq),
            },
            {
                "sym": "x̂[n]",
                "label": "1 / A(z)",
                "note": f"{res_.kbps:.1f} kbps",
                "plot": {"kind": "wave", "v": wave(y)},
                "src": save("pipe-hybrid", y),
            },
        ],
    }

    # parametric: LPC vocoder ---------------------------------------------------------
    wire, enc = vocoder.encode(x, SR)
    dec = vocoder.decode_streams(wire, SR, len(x))
    y = numpy(dec["signal"])[: len(x)]
    ex = numpy(dec["excitation"]).reshape(-1)[: len(x)]
    res_ = vocoder(x, SR)
    k = numpy(enc["k"])[(w0 + 120) // 180]
    out["parametric"] = {
        "codec": vocoder.name,
        "kbps": round(res_.kbps, 1),
        **quality(x, y),
        "stages": [
            {
                "sym": "x[n]",
                "label": "speech",
                "plot": {"kind": "wave", "v": wave(x)},
                "src": "/audio/speech-compression/pipe-orig.wav",
            },
            {
                "sym": "A(z), F₀, G",
                "label": "describe",
                "note": "54 bits per 22.5 ms",
                "plot": {"kind": "curve", "v": envelope(k)},
            },
            {
                "sym": "e[n]",
                "label": "made-up source",
                "note": "pulses at F₀ or noise",
                "plot": {"kind": "wave", "v": wave(ex)},
                "src": save("pipe-vocoder-source", ex),
            },
            {
                "sym": "x̂[n]",
                "label": "1 / A(z)",
                "note": f"{res_.kbps:.1f} kbps",
                "plot": {"kind": "wave", "v": wave(y)},
                "src": save("pipe-vocoder", y),
            },
        ],
    }
    return out


def envelope(k, n=64):
    """|1/A(e^jω)| in dB from reflection coefficients, scaled to [0, 1] for a
    sparkline."""
    a = numpy(dsp.k_to_a(k))
    h = 1 / np.abs(np.fft.rfft(np.r_[1, -a], 2 * n))[:n]
    h = 20 * np.log10(h + 1e-9)
    return r(np.clip((h - h.max() + 40) / 40, 0, 1), 3)


# ---------------------------------------------------------------------------- source swap
def melody(n, rate):
    """A bowed-string-like line: sawtooth with vibrato over a few notes."""
    notes = [220, 246.9, 261.6, 293.7, 329.6, 293.7, 261.6, 246.9]
    t = np.arange(n) / rate
    f = np.repeat(notes, int(np.ceil(n / len(notes))))[:n] * (
        1 + 0.006 * np.sin(2 * np.pi * 5.5 * t)
    )
    ph = np.cumsum(f) / rate
    return 2 * (ph % 1) - 1


def chord(n, rate):
    t = np.arange(n) / rate
    return sum(2 * ((t * f) % 1) - 1 for f in (110, 130.81, 164.81))


def source_swap():
    x = load("en-female")
    n = len(x)
    wire, enc = vocoder.encode(x, SR)
    resid = numpy(enc["residual"]).reshape(-1)[:n]
    sources = [
        ("residual", "Real source", "the residual e[n] itself", resid),
        ("pulses", "Pulses or noise", "the vocoder's guess, 0 extra bits", None),
        ("noise", "Noise only", "a whisper", "noise"),
        ("robot", "Fixed pitch", "pulses at 110 Hz", "pulse"),
        ("chord", "Chord", "three sawtooth notes", chord(n, SR)),
        ("melody", "Melody", "a bowed-string line", melody(n, SR)),
    ]
    items = []
    for key, label, note, src in sources:
        if src is None:
            codec = vocoder
        elif isinstance(src, str):
            codec = vocoder.replace(Excitation, Excitation(src, f0=110))
        else:
            codec = vocoder.replace(Excitation, Excitation(source=src))
        dec = codec.decode_streams(wire, SR, n)
        e, y = numpy(dec["excitation"]).reshape(-1)[:n], numpy(dec["signal"])[:n]
        items.append(
            {
                "id": key,
                "label": label,
                "note": note,
                "src": save(f"swap-{key}-src", e),
                "out": save(f"swap-{key}-out", y),
            }
        )
    return {
        "orig": save("swap-orig", x),
        "items": items,
    }


# ---------------------------------------------------------------------------- languages
def languages():
    sources = json.loads((CLIPS / "sources.json").read_text())
    out = []
    for s in sources:
        if s["lang"] == "English":
            continue
        name = s["file"][:-4]
        x = load(name)
        out.append(
            {
                "language": s["lang"],
                "source": s["source"],
                "items": [
                    {
                        "label": "original, 128 kbps",
                        "kbps": None,
                        "src": save(f"{name}-orig", x),
                    },
                    {
                        "label": "16 kbps",
                        "kbps": 16,
                        "src": save(f"{name}-mdct", numpy(transform(16)(x, SR).audio)),
                    },
                    {
                        "label": "2.4 kbps",
                        "kbps": 2.4,
                        "src": save(f"{name}-vocoder", numpy(vocoder(x, SR).audio)),
                    },
                ],
            }
        )
    return out


# ---------------------------------------------------------------------------- figures
def frame_views():
    """Three 32 ms frames, seen as a waveform, a spectrum with its LPC envelope, and DCT
    coefficients."""
    rate, n = 16000, 512
    picks = []
    for name, want in [
        ("en-male", "voiced"),
        ("en-female", "voiced"),
        ("en-male", "unvoiced"),
    ]:
        x = load(name, rate)
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::160]
        energy = (frames**2).mean(1)
        zc = (np.diff(np.sign(frames), axis=1) != 0).mean(1)
        strength = np.array([dsp.pitch_autocorr(f, rate, 60, 400)[1] for f in frames])
        score = (
            np.where(zc < 0.1, energy * strength**4, 0)
            if want == "voiced"
            else np.where(zc > 0.3, energy, 0)
        )
        picks.append((name, want, frames[int(np.argmax(score))]))
    views = []
    w = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / rate)
    for name, kind, f in picks:
        f = f / (np.abs(f).max() + 1e-9)
        spec = 20 * np.log10(np.abs(np.fft.rfft(f * w)) + 1e-6)
        pre = np.r_[f[0], f[1:] - 0.9 * f[:-1]]
        a, _, err = map(numpy, dsp.levinson(dsp.autocorr(pre * w, 18), 18))
        # the envelope on an 8x finer grid, so its formant peaks draw as smooth curves
        fe = np.fft.rfftfreq(8 * n, 1 / rate)

        def envelope(fq, m):
            h = np.abs(np.fft.rfft(np.r_[1, -a], m))
            de = np.abs(1 - 0.9 * np.exp(-2j * np.pi * fq / rate)) ** 2
            return 10 * np.log10(err / (h**2 + 1e-12)) - 10 * np.log10(de + 1e-12)

        shift = np.median(spec - envelope(freqs, n)) + 6
        env = envelope(fe, 8 * n) + shift
        f0, _ = dsp.pitch_autocorr(f, rate, 60, 400)
        views.append(
            {
                "label": {"voiced": "vowel", "unvoiced": "/s/ hiss"}[kind]
                + (
                    ", female"
                    if "female" in name
                    else ", male"
                    if kind == "voiced"
                    else ""
                ),
                "kind": kind,
                "f0": round(f0) if kind == "voiced" else None,
                "wave": r(f, 3),
                "freqs": r(freqs, 1),
                "spec": r(spec, 2),
                "envFreqs": r(fe[::2], 1),
                "env": r(env[::2], 2),
                "dct": r(dct(f * w, norm="ortho")[:256], 3),
            }
        )
    return {"rate": rate, "n": n, "views": views}


def spectrogram():
    """Pitch and formant tracks of one clean sentence. The spectrogram itself is a vector
    grid written by make_visuals.py."""
    rate = 16000
    x = load("en-female", rate)
    out = (
        PreEmphasis()
        >> Frames(160)
        >> LPC(18)
        >> Pitch(60, 400)
        >> Gain()
        >> Excitation()
    )(x, rate)
    f0 = out.streams["f0"]
    n = len(f0)
    F = np.full((n, 3), np.nan)  # F1..F3 from LPC roots, clearly voiced frames only
    for i, (k, v, s) in enumerate(zip(out.streams["k"], f0, out.streams["voicing"])):
        if v <= 0 or s < 0.6:
            continue
        roots = np.roots(np.r_[1, -numpy(dsp.k_to_a(k))])
        roots = roots[np.imag(roots) > 0]
        fr = np.angle(roots) * rate / (2 * np.pi)
        bw = -rate / np.pi * np.log(np.abs(roots))
        keep = np.sort(fr[(fr > 200) & (fr < 4000) & (bw < 400)])[:3]
        F[i, : len(keep)] = keep
    G = np.full_like(F, np.nan)  # median-smooth, drop runs shorter than 50 ms
    for i in range(n):
        w = F[max(0, i - 2) : i + 3]
        ok = ~np.isnan(w).all(axis=1)
        if not np.isnan(F[i, 0]) and ok.sum() >= 3:
            G[i] = np.nanmedian(w[ok], axis=0)
    voiced, i = ~np.isnan(G[:, 0]), 0
    while i < n:
        j = i
        while j < n and voiced[j] == voiced[i]:
            j += 1
        if voiced[i] and j - i < 5:
            G[i:j] = np.nan
        i = j
    formants = [
        None if np.isnan(g[0]) else r([v for v in g if not np.isnan(v)], 0) for g in G
    ]
    return {
        "rate": rate,
        "seconds": round(len(x) / rate, 3),
        "fmax": rate / 2,
        "hop": 0.01,
        "f0": r(f0, 0),
        "formants": formants,
        "audio": save("en-female-orig16", x, rate),
    }


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    sources = json.loads((CLIPS / "sources.json").read_text())
    audio = {
        "table": league_table(),
        "pipelines": pipelines(),
        "swap": source_swap(),
        "languages": languages(),
        "wideband": save("en-male-orig16", load("en-male", 16000), 16000),
        "sources": sources,
    }
    (DATA / "audio.json").write_text(json.dumps(audio, ensure_ascii=False, indent=1))
    (DATA / "frames.json").write_text(json.dumps(frame_views()))
    (DATA / "spectrogram.json").write_text(json.dumps(spectrogram()))
    print(vocoder, vocoder(load("en-male"), SR).table(), sep="\n")


if __name__ == "__main__":
    main()
