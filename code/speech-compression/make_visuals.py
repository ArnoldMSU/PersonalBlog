"""Data for the explanatory figures of the write-up: the wavelet split, the quantizer
close-up, one transform frame per coder, and every spectrogram as a grid of numbers that
the page draws as SVG (no images).

    python make_visuals.py        # after make_assets.py and make_coders.py; ~20 s

Writes src/content/writing/speech-compression/data/visuals.json and the spectrogram
grids to public/data/speech-compression/spec-*.json.
"""

import base64
import json

import numpy as np
import torch
import pywt
import soundfile as sf
from scipy.signal import resample, stft

from make_assets import DATA, ROOT, SR, load, numpy, r, transform, voiced_window
from make_coders import dct_lpc_codec

SPEC = ROOT / "public" / "data" / "speech-compression"
AUDIO = ROOT / "public"


# --------------------------------------------------------------------------------------
# Spectrograms as numbers
# --------------------------------------------------------------------------------------
def cell(S, fi, ti, a, b):
    """Mean of grid cell (a, b): rows fi[a]…fi[a+1], columns ti[b]…ti[b+1]."""
    rows = slice(fi[a], max(fi[a + 1], fi[a] + 1))
    cols = slice(ti[b], max(ti[b + 1], ti[b] + 1))
    return S[rows, cols].mean()


def spec_grid(x, rate, fmax, cols, rows, floor=60.0, hop_ms=10):
    """Log-magnitude STFT on a cols × rows grid, 0 (silent) … 255 (loudest), low rows =
    low frequencies. Sent as base64 bytes, drawn as SVG rectangles by the page."""
    hop = int(rate * hop_ms / 1000)
    n = 4 * hop if rate <= 8000 else 2 * 256
    f, _, Z = stft(x, rate, nperseg=n, noverlap=n - hop)
    S = 20 * np.log10(np.abs(Z[f <= fmax]) + 1e-7)
    S = np.clip((S - (S.max() - floor)) / floor, 0, 1) ** 1.3
    # resample to the grid by block averaging
    fi = np.linspace(0, S.shape[0], rows + 1).astype(int)
    ti = np.linspace(0, S.shape[1], cols + 1).astype(int)
    G = np.array([[cell(S, fi, ti, a, b) for b in range(cols)] for a in range(rows)])
    v = (255 * G).astype(np.uint8)
    return {
        "cols": cols,
        "rows": rows,
        "fmax": fmax,
        "seconds": round(len(x) / rate, 3),
        "v": base64.b64encode(v.tobytes()).decode(),
    }


def write_spec(name, x, rate, fmax, cols, rows, floor=60.0):
    SPEC.mkdir(parents=True, exist_ok=True)
    grid = spec_grid(x, rate, fmax, cols, rows, floor)
    (SPEC / f"spec-{name}.json").write_text(json.dumps(grid))
    return f"/data/speech-compression/spec-{name}.json"


def wav(url):
    x, rate = sf.read(AUDIO / url.lstrip("/"))
    return x, rate


def spectrograms():
    audio = json.loads((DATA / "audio.json").read_text())
    spec = json.loads((DATA / "spectrogram.json").read_text())
    out = {}
    x, rate = wav(spec["audio"])
    out["sentence"] = write_spec("sentence", x, rate, rate / 2, 420, 110, floor=70)
    swap = {}
    x, rate = wav(audio["swap"]["orig"])
    swap["orig"] = write_spec("swap-orig", x, rate, 4000, 300, 56)
    for it in audio["swap"]["items"]:
        for side in ("src", "out"):
            y, rate = wav(it[side])
            key = f"{it['id']}-{side}"
            swap[key] = write_spec(f"swap-{key}", y, rate, 4000, 300, 56)
    out["swap"] = swap
    return out


# --------------------------------------------------------------------------------------
# Wavelet split
# --------------------------------------------------------------------------------------
def vowel(n, f0=125.0, formants=((700, 80), (1150, 90), (2600, 120), (3400, 150))):
    """An idealized vowel /a/: harmonics of f0 weighted by a formant envelope (one
    resonance per formant, -9 dB/octave source tilt). Periodic in n samples when
    SR / f0 divides n, so the periodized wavelet transform has no edge."""
    t = np.arange(n) / SR
    x = np.zeros(n)
    for k in range(1, int(SR / 2 / f0)):
        f = k * f0
        g = k**-1.5
        for fc, bw in formants:
            g *= 1.0 / abs(1 - (f / fc) ** 2 + 1j * f * bw / fc**2)
        x += g * np.cos(2 * np.pi * f * t - 0.6 * k)
    return x


def wavelet_split():
    """20 ms of an idealized vowel split by three levels of the db5 filter bank: every
    node's signal (band-limited, 4x upsampled for a smooth curve), its own samples (the
    decimated coefficients), and the magnitude response of the four final bands."""
    n, up = 2048, 4
    seg = vowel(n)
    coeffs = pywt.wavedec(seg, "db5", level=3, mode="periodization")
    names = ["a3", "d3", "d2", "d1"]

    def alone(j):
        c = [np.zeros_like(cc) for cc in coeffs]
        c[j] = coeffs[j]
        return pywt.waverec(c, "db5", mode="periodization")

    full = {"x": seg} | {nm: alone(j) for j, nm in enumerate(names)}
    w0, wn = 512, 160  # 20 ms at 8 kHz
    peak = np.abs(seg[w0 : w0 + wn]).max()
    nodes = {}
    for k, v in full.items():
        fine = resample(v, n * up)  # exact for a periodic band-limited signal
        nodes[k] = r(fine[w0 * up : (w0 + wn) * up + 1] / peak, 3)
    # the decimated samples of the four bands inside the window
    samples = {}
    for j, nm in enumerate(names):
        step = [8, 8, 4, 2][j]
        v = coeffs[j][w0 // step : (w0 + wn) // step]
        samples[nm] = {"step": step, "v": r(v / (np.abs(v).max() + 1e-9), 3)}
    # band responses, analytic: the tree's analysis filters at 401 frequencies,
    # d1 = G(w), d2 = H(w) G(2w), d3 = H(w) H(2w) G(4w), a3 = H(w) H(2w) H(4w); linear
    # gain with 4 decimals (rounded dB made visible steps near the top)
    wl = pywt.Wavelet("db5")
    w = np.linspace(0, np.pi, 401)

    def H(c, k):
        return np.abs(np.exp(-1j * np.outer(k * w, np.arange(len(c)))) @ np.array(c))

    lo, hi = wl.dec_lo, wl.dec_hi
    chains = {
        "a3": H(lo, 1) * H(lo, 2) * H(lo, 4),
        "d3": H(lo, 1) * H(lo, 2) * H(hi, 4),
        "d2": H(lo, 1) * H(hi, 2),
        "d1": H(hi, 1),
    }
    resp = {k: r(v / v.max(), 4) for k, v in chains.items()}
    f = r(w / np.pi * 4, 4)
    return {"nodes": nodes, "up": up, "n": wn, "samples": samples, "gain": resp, "f": f}


# --------------------------------------------------------------------------------------
# Quantizer close-up
# --------------------------------------------------------------------------------------
def quantizer_piece():
    """Raw samples the page quantizes live: the lowest wavelet band (smooth) and the
    top band (rough), 60 samples each, from the same vowel."""
    x = load("en-male")
    w0 = voiced_window(x)
    c = pywt.wavedec(x[: len(x) // 64 * 64], "db5", level=3, mode="periodization")
    low = c[0][w0 // 8 : w0 // 8 + 60]
    full = x[w0 : w0 + 60]
    high = c[3][w0 // 2 : w0 // 2 + 60]
    return {"low": r(low, 4), "full": r(full, 4), "high": r(high, 4)}


# --------------------------------------------------------------------------------------
# One transform frame per coder
# --------------------------------------------------------------------------------------
def db(v):
    return 20 * np.log10(np.abs(v) + 1e-9)


def smooth(v, k=5):
    return np.convolve(v, np.ones(k) / k, mode="same")


def transform_frames():
    x = load("en-male")
    w0 = voiced_window(x)
    # an unvoiced frame: the one with the highest share of energy above 2 kHz
    N = 160
    out = {}
    mdct = transform(16)
    res = mdct(x, SR)
    st = mdct.stages[0]
    win, C = map(numpy, st.mdct_mats())
    count = len(numpy(res.streams["band_db"]))
    xp = np.pad(x, (N, N * count - len(x)))
    frames = [(w0 + 120) // N + 1]
    hi = [
        np.sum(np.abs(C @ (win * xp[i * N : i * N + 2 * N]))[80:] ** 2)
        / (np.sum((C @ (win * xp[i * N : i * N + 2 * N])) ** 2) + 1e-12)
        * (np.sum(xp[i * N : i * N + 2 * N] ** 2) > 1e-3)
        for i in range(count)
    ]
    frames.append(int(np.argmax(hi)))
    mrows = []
    for f in frames:
        X = C @ (win * xp[f * N : f * N + 2 * N])
        q = numpy(res.streams["shape"])[f]
        e_db = numpy(res.streams["band_db"])[f]
        widths = np.diff(st.edges)
        bits = numpy(st.alloc(torch.tensor(e_db), st.budget(SR)))
        level = np.repeat(e_db, widths)
        err = np.where(np.repeat(bits, widths) == 0, X, X - q)
        mrows.append(
            {
                "X": r(db(X), 1),
                "Xq": r(db(q), 1),
                "level": r(level, 1),
                "noise": r(10 * np.log10(smooth(err**2, 15) + 1e-18), 1),
                "bits": [int(b) for b in np.repeat(bits, widths)],
                "edges": list(map(int, st.edges)),
            }
        )
    out["mdct"] = mrows

    codec = dct_lpc_codec(16)
    res = codec(x, SR)
    st = codec.stages[0]
    win, C = map(numpy, st.mdct())
    drows = []
    for f in frames:
        X = C @ (win * xp[f * N : f * N + 2 * N])
        k = numpy(res.streams["k"])[f]
        g = float(np.ravel(numpy(res.streams["g"]))[f])
        E = numpy(st.envelope(k))
        bits = numpy(st.alloc(torch.tensor(E), st.budget(SR)))
        Xq = g * E * numpy(res.streams["u"])[f]
        err = np.where(bits == 0, X, X - Xq)
        drows.append(
            {
                "X": r(db(X), 1),
                "Xq": r(db(Xq), 1),
                "level": r(db(g * E), 1),
                "noise": r(10 * np.log10(smooth(err**2, 15) + 1e-18), 1),
                "bits": [int(b) for b in bits],
            }
        )
    out["dctlpc"] = drows
    out["frames"] = ["voiced (vowel)", "unvoiced (/s/-like)"]
    return out


def main():
    out = {
        "spec": spectrograms(),
        "wavelet": wavelet_split(),
        "quant": quantizer_piece(),
        "frames": transform_frames(),
    }
    (DATA / "visuals.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
