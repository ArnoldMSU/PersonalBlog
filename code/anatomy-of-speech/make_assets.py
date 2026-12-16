"""Everything Part 1 shows: audio ladder, frame views, spectrogram, codec table.

    python fetch_clips.py && python make_assets.py

Writes audio to public/audio/anatomy-of-speech/ and figure data (JSON + one PNG) next to
the post in src/content/writing/anatomy-of-speech/data/. Figures are drawn by the site's
own components from this data, so they share its fonts and colours.
"""

import json
import pathlib

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly, stft

from codecflow import LAR, LPC, PCM, Excitation, Frames, Gain, LogUniform, MuLaw, Pitch, PreEmphasis, Sync, Uniform
from codecflow import dsp
from codecflow.metrics import log_spectral_distance, segsnr, snr

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLIPS = pathlib.Path(__file__).parent / "data" / "clips"
AUDIO = ROOT / "public" / "audio" / "anatomy-of-speech"
DATA = ROOT / "src" / "content" / "writing" / "anatomy-of-speech" / "data"
SR = 8000  # narrowband, the telephone world of this part

# ---------------------------------------------------------------------------- codecs
# The whole LPC vocoder of the post, as one readable chain.
vocoder = (
    PreEmphasis(0.9375)
    >> Frames(180)                                         # 22.5 ms at 8 kHz
    >> LPC(10, quant=LAR([5, 5, 5, 5, 4, 4, 4, 4, 3, 2]))  # 41 bits: the vocal tract
    >> Pitch(60, 400, quant=LogUniform(7, 60, 400, zero=True))  # 7 bits: F0, 0 = unvoiced
    >> Gain(quant=LogUniform(5, 1e-4, 1.0))                # 5 bits: loudness
    >> Excitation()                                        # decoder: pulses or noise
    >> Sync(1)                                             # 1 bit: 54 bits/frame = 2.4 kbps
).named("LPC vocoder, 2.4 kbps")

unquantized = (PreEmphasis() >> Frames(180) >> LPC(10) >> Pitch(60, 400) >> Gain() >> Excitation()).named(
    "LPC vocoder, unquantized"
)
whisper = vocoder.replace(Excitation, Excitation("noise")).named("whisper: noise only")
robot = vocoder.replace(Excitation, Excitation("pulse", f0=110)).named("robot: fixed 110 Hz")


def buzz_chord(n, rate):
    """A sawtooth A-minor chord: the 'instrument' we drive the vocal tract with."""
    t = np.arange(n) / rate
    saw = lambda f: 2 * ((t * f) % 1) - 1
    return saw(110) + saw(130.81) + saw(164.81)


pcm8 = (Frames(180) >> PCM(Uniform(8))).named("PCM, 8 bit")
mulaw8 = (Frames(180) >> PCM(MuLaw(8))).named("μ-law, 8 bit (G.711)")
pcm4 = (Frames(180) >> PCM(Uniform(4))).named("PCM, 4 bit")


# ---------------------------------------------------------------------------- helpers
def load(name, rate=SR):
    x, sr = sf.read(CLIPS / f"{name}.wav")
    return resample_poly(x, rate, sr) if sr != rate else x


def save(name, x, rate=SR):
    AUDIO.mkdir(parents=True, exist_ok=True)
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    sf.write(AUDIO / f"{name}.wav", x, rate, subtype="PCM_16")
    return f"/audio/anatomy-of-speech/{name}.wav"


def r(v, d=1):
    return [round(float(a), d) for a in v]


# ---------------------------------------------------------------------------- audio
def audio_assets():
    sources = json.loads((CLIPS / "sources.json").read_text())
    ladder = []
    x16 = load("en-male", 16000)
    x = load("en-male")
    ladder.append({"id": "orig16", "label": "Original, 16 kHz", "kbps": 256, "src": save("en-male-orig16", x16, 16000)})
    ladder.append({"id": "orig8", "label": "Telephone band, 8 kHz", "kbps": 128, "src": save("en-male-orig8", x)})
    for key, codec in [("pcm8", pcm8), ("mulaw8", mulaw8), ("pcm4", pcm4), ("lpc-ideal", unquantized),
                       ("lpc", vocoder), ("whisper", whisper), ("robot", robot)]:
        out = codec(x, SR)
        ladder.append({"id": key, "label": codec.name, "kbps": round(out.kbps, 2) if out.bits else None,
                       "src": save(f"en-male-{key}", out.audio)})
    cello = vocoder.replace(Excitation, Excitation(source=buzz_chord(len(x), SR))).named("vocal tract × buzz chord")
    ladder.append({"id": "buzz", "label": cello.name, "kbps": None, "src": save("en-male-buzz", cello(x, SR).audio)})
    # residual: what is left after the vocal tract is removed
    res = vocoder(x, SR).streams["residual"].reshape(-1)[: len(x)]
    ladder.append({"id": "residual", "label": "Prediction residual e[n]", "kbps": None, "src": save("en-male-residual", res)})

    # every language: original vs vocoder
    langs = []
    for s in sources:
        name = s["file"][:-4]
        y = load(name)
        langs.append({**s, "orig": save(f"{name}-orig8", y), "lpc": save(f"{name}-lpc", vocoder(y, SR).audio)})

    # the first rows of the league table, measured on all 12 clips
    rows = []
    for codec in [pcm8, mulaw8, pcm4, unquantized, vocoder]:
        m = {"snr": [], "segsnr": [], "lsd": []}
        for s in sources:
            y = load(s["file"][:-4])
            out = codec(y, SR)
            m["snr"].append(snr(y, out.audio)), m["segsnr"].append(segsnr(y, out.audio))
            m["lsd"].append(log_spectral_distance(y, out.audio, SR))
        rows.append({"codec": codec.name, "kbps": round(out.kbps, 2) if codec is not unquantized else None,
                     **{k: round(float(np.mean(v)), 1) for k, v in m.items()}})
    print(vocoder, vocoder(x, SR).table(), sep="\n")
    return {"ladder": ladder, "languages": langs, "table": rows}


# ---------------------------------------------------------------------------- figures
def frame_views():
    """Four views of three 32 ms frames: a male vowel, a female vowel and an /s/-like hiss."""
    rate, n = 16000, 512
    picks = []
    for name, want in [("en-male", "voiced"), ("en-female", "voiced"), ("en-male", "unvoiced")]:
        x = load(name, rate)
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::160]
        energy = (frames**2).mean(1)
        zc = (np.diff(np.sign(frames), axis=1) != 0).mean(1)
        strength = np.array([dsp.pitch_autocorr(f, rate, 60, 400)[1] for f in frames])
        if want == "voiced":
            score = np.where(zc < 0.1, energy * strength**4, 0)
        else:
            score = np.where(zc > 0.3, energy, 0)
        picks.append((name, want, frames[int(np.argmax(score))]))

    views = []
    w = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / rate)
    for name, kind, f in picks:
        f = f / (np.abs(f).max() + 1e-9)
        spec = 20 * np.log10(np.abs(np.fft.rfft(f * w)) + 1e-6)
        pre = np.r_[f[0], f[1:] - 0.9 * f[:-1]]
        a, _, err = dsp.levinson(dsp.autocorr(pre * w, 18), 18)
        h = np.abs(np.fft.rfft(np.r_[1, -a], 2 * (len(freqs) - 1)))
        env = 10 * np.log10(err / (h**2 + 1e-12)) - 10 * np.log10(np.abs(1 - 0.9 * np.exp(-2j * np.pi * freqs / rate)) ** 2 + 1e-12)
        env += np.median(spec - env) + 6  # align the envelope above the harmonics
        f0, s = dsp.pitch_autocorr(f, rate, 60, 400)
        coeffs = dct(f * w, norm="ortho")
        views.append({
            "label": {"voiced": "vowel", "unvoiced": "/s/ hiss"}[kind] + (", female" if "female" in name else ", male" if kind == "voiced" else ""),
            "kind": kind, "f0": round(f0) if kind == "voiced" else None,
            "wave": r(f[::2], 3), "freqs": r(freqs[::2], 0), "spec": r(spec[::2]), "env": r(env[::2]),
            "dct": r(coeffs[:256], 3),
        })
    return {"rate": rate, "n": n, "views": views}


def spectrogram():
    """Grayscale spectrogram PNG (ink on white) + pitch and formant tracks as JSON."""
    from PIL import Image

    rate = 16000
    x = load("en-female", rate)
    f, t, Z = stft(x, rate, nperseg=512, noverlap=512 - 80)
    S = 20 * np.log10(np.abs(Z) + 1e-7)
    S = np.clip((S - (S.max() - 70)) / 70, 0, 1) ** 1.3
    img = (255 * (1 - S[::-1])).astype(np.uint8)  # dark = loud, like ink
    (DATA).mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).resize((1400, 400), Image.BICUBIC).save(DATA / "spectrogram.png")

    out = (PreEmphasis() >> Frames(160) >> LPC(18) >> Pitch(60, 400) >> Gain() >> Excitation())(x, rate)
    f0 = out.streams["f0"]
    # Formant tracks: LPC root angles, kept only in clearly voiced runs,
    # limited to F1..F3 below 4 kHz, then median-smoothed so the overlay reads as lines.
    n = len(f0)
    F = np.full((n, 3), np.nan)
    for i, (k, v, s) in enumerate(zip(out.streams["k"], f0, out.streams["voicing"])):
        if v <= 0 or s < 0.6:
            continue
        roots = np.roots(np.r_[1, -dsp.k_to_a(k)])
        roots = roots[np.imag(roots) > 0]
        fr = np.angle(roots) * rate / (2 * np.pi)
        bw = -rate / np.pi * np.log(np.abs(roots))
        keep = np.sort(fr[(fr > 200) & (fr < 4000) & (bw < 400)])[:3]
        F[i, :len(keep)] = keep
    G = np.full_like(F, np.nan)
    for i in range(n):
        w = F[max(0, i - 2):i + 3]
        ok = ~np.isnan(w).all(axis=1)
        if not np.isnan(F[i, 0]) and ok.sum() >= 3:
            G[i] = np.nanmedian(w[ok], axis=0)
    # drop runs shorter than 5 frames (50 ms)
    voiced = ~np.isnan(G[:, 0])
    i = 0
    while i < n:
        if voiced[i]:
            j = i
            while j < n and voiced[j]:
                j += 1
            if j - i < 5:
                G[i:j] = np.nan
            i = j
        else:
            i += 1
    formants = [None if np.isnan(g[0]) else r([v for v in g if not np.isnan(v)], 0) for g in G]
    return {"rate": rate, "seconds": round(len(x) / rate, 3), "fmax": rate / 2, "hop": 0.01,
            "f0": r(f0, 0), "formants": formants, "audio": save("en-female-orig16", x, rate)}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "audio.json").write_text(json.dumps(audio_assets(), ensure_ascii=False, indent=1))
    (DATA / "frames.json").write_text(json.dumps(frame_views()))
    (DATA / "spectrogram.json").write_text(json.dumps(spectrogram()))


if __name__ == "__main__":
    main()
