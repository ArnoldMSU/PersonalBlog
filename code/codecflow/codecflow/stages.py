"""Stages for classic speech codecs. Each one is small enough to read in the blog post."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, lfiltic, medfilt

from . import dsp
from .core import Context, Param, Quantizer, Stage


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
# Optimal uniform step for a unit-variance Gaussian at b bits (Max 1960, uniform case).
GAUSS_STEP = {1: 1.596, 2: 0.996, 3: 0.586, 4: 0.335, 5: 0.188, 6: 0.104, 7: 0.057}


def _midrise(u, bits, step):
    """b-bit midrise quantizer: indices 0..2^b-1, levels (i - 2^(b-1) + ½)·step."""
    top = 2 ** (bits - 1)
    i = np.clip(np.floor(u / step), -top, top - 1)
    return (i + 0.5) * step


# --------------------------------------------------------------------------------------
# Framing, vocal tract and source
# --------------------------------------------------------------------------------------
class PreEmphasis(Stage):
    """y_n = x_n - α x_{n-1}: tilts the spectrum up so LPC fits the formants, not the
    slope.
    """

    def __init__(self, alpha: float = 0.9375):
        self.alpha = alpha

    def analyze(self, ctx: Context):
        ctx["signal"] = lfilter([1, -self.alpha], [1], ctx["signal"])

    def synthesize(self, ctx: Context):
        ctx["signal"] = lfilter([1], [1, -self.alpha], ctx["signal"])


class Frames(Stage):
    """Cuts the signal into frames of `size` samples (analysis looks at a longer
    `window`).
    """

    def __init__(self, size: int = 180, window: int | None = None):
        self.size, self.window = size, window or int(1.5 * size)

    def analyze(self, ctx: Context):
        x, n = ctx["signal"], self.size
        count = int(np.ceil(len(x) / n))
        pad = (self.window - n) // 2
        xp = np.pad(x, (pad, count * n - len(x) + self.window))
        ctx["frames"] = np.pad(x, (0, count * n - len(x))).reshape(count, n)
        ctx["windows"] = np.stack([xp[i * n : i * n + self.window] for i in range(count)])

    def synthesize(self, ctx: Context):
        ctx["signal"] = ctx["frames"].reshape(-1)[: ctx["n_samples"]]


class LPC(Stage):
    """Linear prediction s_n ≈ Σ a_k s_{n-k}. Sends reflection coefficients `k` (stable
    after quantization); the decoder filters the excitation through 1/A(z) with state kept
    across frames.
    """

    def __init__(
        self, order: int = 10, quant: Quantizer | None = None, gamma: float = 1.0
    ):
        self.order = order
        self.quant = quant
        self.gamma = gamma  # gamma < 1 widens formants a little

    def params(self):
        return [Param("k", self.quant)]

    def coeffs(self, k):
        """Predictor a_k from reflection coefficients, bandwidth-expanded: a_k γ^k."""
        return dsp.k_to_a(k) * self.gamma ** np.arange(1, len(k) + 1)

    def analyze(self, ctx: Context):
        w = np.hamming(ctx["windows"].shape[1])
        ks, res, zi = [], [], np.zeros(self.order)
        for frame, win in zip(ctx["frames"], ctx["windows"]):
            r = dsp.autocorr(win * w, self.order)
            r *= np.exp(
                -0.5 * (2 * np.pi * 60 / ctx.rate * np.arange(self.order + 1)) ** 2
            )  # lag window
            a, k, _ = dsp.levinson(r, self.order)
            a = self.coeffs(k)
            e, zi = lfilter(np.r_[1, -a], [1], frame, zi=zi)  # residual = A(z) s
            ks.append(k), res.append(e)
        ctx["k"], ctx["residual"] = np.array(ks), np.array(res)
        ctx["lpc"] = self

    def synthesize(self, ctx: Context):
        out, past = [], np.zeros(self.order)  # last outputs, newest first
        for k, e in zip(ctx["k"], ctx["excitation"]):
            a = self.coeffs(k)
            den = np.r_[1, -a]
            y, _ = lfilter(
                [1], den, e, zi=lfiltic([1], den, past)
            )  # state from past outputs
            past = np.r_[y[::-1], past][: self.order]
            out.append(y)
        ctx["frames"] = np.array(out)


class Pitch(Stage):
    """F0 per frame by normalised autocorrelation; 0 means unvoiced. Sent as `f0`."""

    def __init__(
        self, fmin=60.0, fmax=400.0, threshold=0.3, quant: Quantizer | None = None
    ):
        self.fmin = fmin
        self.fmax = fmax
        self.threshold = threshold
        self.quant = quant

    def params(self):
        return [Param("f0", self.quant)]

    def analyze(self, ctx: Context):
        low = dsp.lowpass(ctx["signal"], ctx.rate, 900)
        n, w = ctx["frames"].shape[1], ctx["windows"].shape[1]
        lowp = np.pad(low, ((w - n) // 2, len(ctx["frames"]) * n + w))
        energy = np.sqrt((ctx["windows"] ** 2).mean(1))
        floor = 0.02 * energy.max()
        f0, strength = [], []
        for i in range(len(ctx["frames"])):
            f, s = dsp.pitch_autocorr(
                lowp[i * n : i * n + w], ctx.rate, self.fmin, self.fmax
            )
            voiced = s > self.threshold and energy[i] > floor
            f0.append(f if voiced else 0.0), strength.append(s)
        f0 = np.array(f0)
        smooth = medfilt(f0, 3)  # removes isolated octave jumps
        ctx["f0"] = np.where(f0 > 0, np.where(smooth > 0, smooth, f0), 0.0)
        ctx["voicing"] = np.array(strength)


class Gain(Stage):
    """RMS of the prediction residual per frame, sent as `gain`."""

    def __init__(self, quant: Quantizer | None = None):
        self.quant = quant

    def params(self):
        return [Param("gain", self.quant)]

    def analyze(self, ctx: Context):
        ctx["gain"] = np.sqrt((ctx["residual"] ** 2).mean(1)) + 1e-6


class Excitation(Stage):
    """Decoder-side source: pulses at F0 for voiced frames, white noise for unvoiced ones,
    scaled to unit power, times `gain`. Sends nothing.

    kind="auto"  pulses or noise from the sent f0 (classic LPC vocoder) kind="noise"
    always noise ("whisper") kind="pulse" always pulses at `f0` Hz, ignoring the sent
    pitch ("robot") source=array any signal as the source (e.g. a buzz or an instrument),
    whitened per frame
    """

    def __init__(
        self,
        kind: str = "auto",
        f0: float = 110.0,
        source: np.ndarray | None = None,
        seed: int = 0,
    ):
        self.kind = kind
        self.f0 = f0
        self.seed = seed
        self.__source = source

    def synthesize(self, ctx: Context):
        rng = np.random.default_rng(self.seed)
        gains, n = ctx["gain"], None
        count = len(gains)
        n = int(np.ceil(ctx["n_samples"] / count))
        pitch = ctx.get("f0", np.zeros(count))
        out, phase = [], 0.0
        for i in range(count):
            if self.__source is not None:
                seg = np.resize(self.__source[i * n : (i + 1) * n], n)
                a, _, _ = dsp.levinson(dsp.autocorr(seg * np.hanning(n), 16), 16)
                e = lfilter(
                    np.r_[1, -a], [1], seg
                )  # whiten: keep the source's pitch, drop its timbre
                e = e / (np.sqrt((e**2).mean()) + 1e-9)
            else:
                f = (
                    self.f0
                    if self.kind == "pulse"
                    else (0.0 if self.kind == "noise" else pitch[i])
                )
                if f > 0:
                    period = ctx.rate / f
                    e = np.zeros(n)
                    while phase < n:
                        e[int(phase)] = np.sqrt(period)  # unit average power
                        phase += period
                    phase -= n
                else:
                    e = rng.standard_normal(n)
            out.append(gains[i] * e)
        ctx["excitation"] = np.array(out)


class Sync(Stage):
    """Frame sync bit(s): costs bits, carries nothing. Kept to match LPC-10's 54-bit
    frame.
    """

    def __init__(self, bits: int = 1):
        self.bits = bits

    def params(self):
        return [Param("sync", None, bits_per_frame=self.bits)]

    def analyze(self, ctx: Context):
        ctx["sync"] = np.zeros(len(ctx["frames"]))


# --------------------------------------------------------------------------------------
# Waveform coders
# --------------------------------------------------------------------------------------
class PCM(Stage):
    """Waveform coder: quantize every sample,
    e.g. with Uniform(8) or MuLaw(8)."""

    def __init__(self, quant: Quantizer):
        self.quant = quant

    def params(self):
        return [Param("samples", self.quant)]

    def analyze(self, ctx: Context):
        ctx["samples"] = ctx["frames"]

    def synthesize(self, ctx: Context):
        ctx["frames"] = ctx["samples"]


class ADPCM(Stage):
    """Waveform coder with prediction: send the quantized *difference* from a prediction
    of the next sample, with a step size that adapts to loudness (IMA ADPCM rules). 4 bits
    per sample at 8 kHz = 32 kbps.
    """

    STEPS = np.round(7 * 1.1 ** np.arange(89)).astype(int)
    INDEX = [-1, -1, -1, -1, 2, 4, 6, 8]

    def __init__(self, bits: int = 4):
        assert bits == 4, "IMA ADPCM tables are for 4 bits"
        self.bits = bits

    def params(self):
        return [Param("codes", None, bits_per_frame=0)]

    def wire_bits(self, name, streams):
        return streams["codes"].shape[1] * self.bits

    @classmethod
    def __run(cls, x=None, codes=None):
        pred, idx = 0, 0
        out_codes, out = [], []
        n = len(x) if x is not None else len(codes)
        for i in range(n):
            step = int(cls.STEPS[idx])
            if x is not None:
                d = int(x[i]) - pred
                c = 8 if d < 0 else 0
                d = abs(d)
                q = min(7, (4 * d) // step)
                c |= q
            else:
                c = int(codes[i])
            q = c & 7
            diff = ((2 * q + 1) * step) // 8
            pred = pred - diff if c & 8 else pred + diff
            pred = max(-32768, min(32767, pred))
            idx = max(0, min(88, idx + cls.INDEX[q]))
            out_codes.append(c), out.append(pred)
        return np.array(out_codes), np.array(out) / 32768.0

    def analyze(self, ctx: Context):
        x = np.round(np.clip(ctx["frames"].reshape(-1), -1, 1) * 32767)
        codes, _ = self.__run(x=x)
        ctx["codes"] = codes.reshape(ctx["frames"].shape)

    def synthesize(self, ctx: Context):
        _, y = self.__run(codes=ctx["codes"].reshape(-1))
        ctx["frames"] = y.reshape(ctx["codes"].shape)


class NoiseShapedPCM(Stage):
    """Adaptive PCM with noise shaping (sigma-delta style error feedback).

    Per frame: scale σ = RMS (sent), samples quantized with b bits. The encoder feeds the
    past output errors r = ŷ − x back through the frame's LPC filter, so that
        R(z) = Q(z) / A(z/γ):
    the quantization noise takes the shape of the speech envelope and hides under the
    formants. The filter lives only in the encoder, so shaping costs no bits. γ = 0 is
    plain PCM.
    """

    def __init__(
        self,
        bits: int = 4,
        frame: int = 160,
        order: int = 10,
        gamma: float = 0.9,
        scale_quant: Quantizer | None = None,
    ):
        self.bits = bits
        self.frame = frame
        self.order = order
        self.gamma = gamma
        self.scale_quant = scale_quant

    def params(self):
        return [Param("scale", self.scale_quant), Param("pcm", None)]

    def wire_bits(self, name, streams):
        return self.scale_quant.bits if name == "scale" else self.bits * self.frame

    def analyze(self, ctx: Context):
        x, N, b = ctx["signal"], self.frame, self.bits
        x = np.pad(x, (0, -len(x) % N))
        step, top = GAUSS_STEP[b], 2 ** (b - 1)
        r = np.zeros(self.order)  # past output errors, newest first
        scales, out = [], []
        for f in range(len(x) // N):
            seg = x[f * N : (f + 1) * N]
            ctxw = x[max(0, f * N - N // 2) : (f + 1) * N + N // 2]
            ac = dsp.autocorr(ctxw * np.hanning(len(ctxw)), self.order)
            ac[0] = ac[0] * 1.0001 + 1e-12
            a, _, _ = dsp.levinson(ac, self.order)
            a = a * self.gamma ** np.arange(1, self.order + 1)
            s = self.scale_quant.decode(
                self.scale_quant.encode(np.array([np.sqrt(np.mean(seg**2)) + 1e-9]))
            )[0]
            y = np.zeros(N)
            for n in range(N):
                v = seg[n] + np.dot(a, r)
                y[n] = (np.clip(np.floor(v / s / step), -top, top - 1) + 0.5) * step * s
                r = np.r_[y[n] - seg[n], r[:-1]]
            scales.append(s), out.append(y / s)
        ctx["scale"], ctx["pcm"] = np.array(scales), np.array(out)

    def synthesize(self, ctx: Context):
        y = (ctx["pcm"] * np.ravel(ctx["scale"])[:, None]).reshape(-1)
        ctx["signal"] = y[: ctx["n_samples"]]


# --------------------------------------------------------------------------------------
# Hybrid coders
# --------------------------------------------------------------------------------------
class ResidualCoder(Stage):
    """Hybrid coder: instead of replacing the residual with pulses, quantize it.

    Closed loop (like ADPCM): every sample is predicted from the *decoded* past, so the
    encoder and decoder stay in step. Per subframe:

    - pitch predictor (ltp=True): the excitation is first predicted from itself one pitch
      period ago, e_n ≈ β ê_{n-T}; sends `lag` (7 bits) and `beta` (3 bits);
    - what is left is scaled by a gain and rounded to `bits` levels (Gaussian-optimal),
      gain picked by analysis-by-synthesis; sends `sub_gain` and `codes`.
    """

    LEVELS = {1: [0.798], 2: [0.453, 1.510], 3: [0.245, 0.756, 1.344, 2.152]}
    LAG_MIN, LAG_BITS, BETAS = (
        20,
        7,
        np.linspace(0.0, 0.95, 8),
    )  # β < 1 keeps the loop stable

    def __init__(
        self,
        lpc_quant: Quantizer,
        bits: int = 2,
        subframes: int = 4,
        gain_quant: Quantizer | None = None,
        ltp: bool = True,
    ):
        self.lpc_quant = lpc_quant
        self.bits = bits
        self.subframes = subframes
        self.gain_quant = gain_quant
        self.ltp = ltp
        pos = np.array(self.LEVELS[bits])
        self.__levels = np.r_[-pos[::-1], pos]

    def params(self):
        ps = [Param("codes", None), Param("sub_gain", self.gain_quant)]
        if self.ltp:
            ps += [Param("lag", None), Param("beta", None)]
        return ps

    def wire_bits(self, name, streams):
        n = self.subframes
        return {
            "codes": streams["codes"].shape[1] * self.bits,
            "lag": n * self.LAG_BITS,
            "beta": n * 3,
            "sub_gain": n * (self.gain_quant.bits if self.gain_quant else 32),
        }[name]

    def __qg(self, g):
        if self.gain_quant is None:
            return g
        return float(self.gain_quant.decode(self.gain_quant.encode(np.array([g])))[0])

    def __pitch(self, target, past, m):
        """Best (lag, beta) so that beta * past_excitation[n - lag] matches target."""
        if not self.ltp or not past.any():
            return 0, 0.0
        best = (0, 0.0, 0.0)
        L = len(past)
        for T in range(self.LAG_MIN, self.LAG_MIN + 2**self.LAG_BITS):
            if T > L:
                break
            v = np.array([past[L - T + (i % T)] for i in range(m)])  # repeat if T < m
            den = v @ v
            if den <= 0:
                continue
            c = target @ v
            score = c * c / den if c > 0 else 0.0
            if score > best[2]:
                best = (T, c / den, score)
        T, beta, _ = best
        bi = int(np.argmin(np.abs(self.BETAS - beta)))
        return T, float(self.BETAS[bi])

    def analyze(self, ctx: Context):
        frames = ctx["frames"]
        n = frames.shape[1]
        m = n // self.subframes
        k = self.lpc_quant.decode(
            self.lpc_quant.encode(ctx["k"])
        )  # what the decoder will have
        order = k.shape[1]
        hist = np.zeros(order)  # decoded output, newest first
        past = np.zeros(self.LAG_MIN + 2**self.LAG_BITS + m)  # decoded excitation
        out = {"codes": [], "sub_gain": [], "lag": [], "beta": [], "_exc": []}
        lpc = ctx["lpc"]
        for f, kk in zip(frames, k):
            a = lpc.coeffs(kk)
            row = {key: [] for key in out}
            for s in range(self.subframes):
                seg = f[s * m : (s + 1) * m]
                h, target = hist.copy(), []
                for x in seg:  # open-loop residual from the decoded past
                    target.append(x - a @ h)
                    h = np.r_[x, h[:-1]]
                target = np.array(target)
                T, beta = self.__pitch(target, past, m)
                best = None
                # analysis by synthesis over (pitch copy on/off) x a few gains; the
                # decoded
                # error decides. A gain too small for the subframe would let the loop
                # drift.
                for T_, b_ in ((T, beta), (0, 0.0)) if T else ((0, 0.0),):
                    v = (
                        np.array([past[len(past) - T_ + (i % T_)] for i in range(m)])
                        if T_
                        else np.zeros(m)
                    )
                    g0 = np.sqrt(np.mean((target - b_ * v) ** 2)) + 1e-6
                    for mult in (0.25, 0.4, 0.6, 0.85, 1.2, 1.7, 2.4, 3.4, 4.8, 6.8, 9.6):
                        g = self.__qg(g0 * mult)
                        h, ex, cs, err = hist.copy(), list(past), [], 0.0
                        for x in seg:
                            p_ltp = b_ * ex[-T_] if T_ else 0.0
                            pred = a @ h + p_ltp
                            c = int(np.argmin(np.abs(self.__levels - (x - pred) / g)))
                            e = p_ltp + g * self.__levels[c]
                            h = np.r_[a @ h + e, h[:-1]]
                            ex.append(e), cs.append(c)
                            err += (x - h[0]) ** 2
                        if best is None or err < best[0]:
                            best = (err, g, h, ex, cs, T_, b_)
                _, g, hist, ex, cs, T, beta = best
                row["_exc"] += ex[len(past) :]
                past = np.array(ex[-len(past) :])
                row["codes"] += cs
                row["sub_gain"].append(g), row["lag"].append(T), row["beta"].append(beta)
            for key in out:
                out[key].append(row[key])
        for key in out:
            ctx[key] = np.array(out[key], dtype=float)
        ctx["k"] = k

    def synthesize(self, ctx: Context):
        codes, gains = ctx["codes"], ctx["sub_gain"]
        lags = ctx.get("lag", np.zeros_like(gains))
        betas = ctx.get("beta", np.zeros_like(gains))
        m = codes.shape[1] // self.subframes
        ex = list(np.zeros(self.LAG_MIN + 2**self.LAG_BITS + m))
        start = len(ex)
        for c_row, g_row, t_row, b_row in zip(codes, gains, lags, betas):
            for s in range(self.subframes):
                T, beta, g = int(t_row[s]), b_row[s], g_row[s]
                for c in c_row[s * m : (s + 1) * m]:
                    ex.append((beta * ex[-T] if T else 0.0) + g * self.__levels[int(c)])
        ctx["excitation"] = np.array(ex[start:]).reshape(codes.shape)


# --------------------------------------------------------------------------------------
# Transform coders
# --------------------------------------------------------------------------------------
class MDCTCoder(Stage):
    """Transform coder: MDCT (sine window, 50 % overlap), coefficients grouped in bands.

    Per frame it sends each band's log energy (`band_db`, 1.5 dB steps) and the band
    shapes, with bits given to bands by reverse water-filling: a band gets ½·log2(energy /
    θ) bits per coefficient, θ chosen to fit `bits_per_frame`. Bands that get 0 bits are
    filled with noise at their energy.
    """

    def __init__(
        self,
        hop: int = 160,
        kbps: float = 16.0,
        max_bits: int = 7,
        seed: int = 0,
        noise_fill: bool = True,
    ):
        self.hop = hop
        self.kbps = kbps
        self.max_bits = max_bits
        self.seed = seed
        self.noise_fill = noise_fill
        edges = [
            0,
            4,
            8,
            12,
            16,
            20,
            24,
            28,
            32,
            38,
            44,
            50,
            58,
            66,
            76,
            88,
            102,
            118,
            136,
            160,
        ]
        self.edges = [int(e * hop / 160) for e in edges]

    def params(self):
        return [
            Param("band_db", None, bits_per_frame=5 * (len(self.edges) - 1)),
            Param("shape", None, bits_per_frame=0),
        ]

    def wire_bits(self, name, streams):
        bands = len(self.edges) - 1
        return 5 * bands if name == "band_db" else self.budget(streams.rate)

    def budget(self, rate):
        return int(self.kbps * 1000 * self.hop / rate) - 5 * (len(self.edges) - 1)

    def mdct_mats(self):
        N = self.hop
        n, k = np.arange(2 * N), np.arange(N)
        win = np.sin(np.pi * (n + 0.5) / (2 * N))
        C = np.sqrt(2 / N) * np.cos(
            np.pi / N * (n[None, :] + 0.5 + N / 2) * (k[:, None] + 0.5)
        )
        return win, C

    def alloc(self, e_db, widths, budget):
        lo, hi = -200.0, 60.0
        for _ in range(40):
            th = (lo + hi) / 2
            b = np.clip(np.floor((e_db - th) / 6.02 + 0.5), 0, self.max_bits)
            if (b * widths).sum() > budget:
                lo = th
            else:
                hi = th
        return np.clip(np.floor((e_db - hi) / 6.02 + 0.5), 0, self.max_bits).astype(int)

    def analyze(self, ctx: Context):
        x, N = ctx["signal"], self.hop
        win, C = self.mdct_mats()
        count = int(np.ceil(len(x) / N)) + 1
        xp = np.pad(x, (N, count * N - len(x)))
        budget = self.budget(ctx.rate)
        widths = np.diff(self.edges)
        dbs, shapes = [], []
        for i in range(count):
            X = C @ (win * xp[i * N : i * N + 2 * N])
            e = np.array(
                [
                    np.sqrt(np.mean(X[a:b] ** 2)) + 1e-9
                    for a, b in zip(self.edges[:-1], self.edges[1:])
                ]
            )
            e_db = np.round(20 * np.log10(e) / 1.5) * 1.5
            bits = self.alloc(e_db, widths, budget)
            q = np.zeros(N)
            for j, (a, b) in enumerate(zip(self.edges[:-1], self.edges[1:])):
                if bits[j] == 0:
                    continue
                g = 10 ** (e_db[j] / 20)
                step = 2 * 3.0 / 2 ** bits[j]  # uniform on ±3 band RMS
                q[a:b] = (
                    np.clip(
                        np.round(X[a:b] / g / step),
                        -(2 ** (bits[j] - 1)),
                        2 ** (bits[j] - 1) - 1,
                    )
                    * step
                    * g
                )
            dbs.append(e_db), shapes.append(q)
        ctx["band_db"], ctx["shape"] = np.array(dbs), np.array(shapes)

    def synthesize(self, ctx: Context):
        N = self.hop
        win, C = self.mdct_mats()
        rng = np.random.default_rng(self.seed)
        widths = np.diff(self.edges)
        budget = self.budget(ctx.rate)
        count = len(ctx["band_db"])
        y = np.zeros((count + 1) * N)
        for i, (e_db, q) in enumerate(zip(ctx["band_db"], ctx["shape"])):
            bits = self.alloc(e_db, widths, budget)
            X = q.copy()
            for j, (a, b) in enumerate(zip(self.edges[:-1], self.edges[1:])):
                if bits[j] == 0 and self.noise_fill:  # noise filling
                    X[a:b] = rng.standard_normal(b - a) * 10 ** (e_db[j] / 20) * 0.7
            y[i * N : i * N + 2 * N] += win * (C.T @ X)
        ctx["signal"] = y[N : N + ctx["n_samples"]]


class DCTLPC(Stage):
    """The vocal tract applied in the DCT domain (our 2023 idea; TCX in AMR-WB+ works the
    same way).

    Each MDCT frame X is divided by the LPC envelope E_k = 1/|A(e^{jω_k})| sampled at the
    bin frequencies. What is left, U = X / (g E), is flat ("whitened") and is quantized
    bin by bin. The decoder knows E and g, so it can recompute how many bits each bin got:
    bins under a loud formant get more, bins in a valley get none and are filled with
    noise at the envelope level. Sends: reflection coefficients `k`, a gain `g` and the
    bins `u`.

    With `bands` > 1 the gain is sent per band (equal-width bands), which corrects the
    envelope where the LPC fit is poor. At 16 kHz this keeps U flat: with one gain,
    U/g peaks at 15–18 and a 6-bit quantizer overloads.
    """

    def __init__(
        self,
        hop: int = 160,
        kbps: float = 16.0,
        order: int = 10,
        lpc_quant: Quantizer | None = None,
        gain_quant: Quantizer | None = None,
        shape: float = 0.6,
        max_bits: int = 6,
        noise_fill: float = 0.5,
        bands: int = 1,
        seed: int = 0,
    ):
        self.bands = bands
        self.hop = hop
        self.kbps = kbps
        self.order = order
        self.lpc_quant = lpc_quant
        self.gain_quant = gain_quant
        self.shape = shape
        self.max_bits = max_bits
        self.noise_fill = noise_fill
        self.seed = seed

    def params(self):
        return [Param("k", self.lpc_quant), Param("g", self.gain_quant), Param("u", None)]

    def wire_bits(self, name, streams):
        if name == "k":
            return self.lpc_quant.total_bits(self.order)
        if name == "g":
            return self.gain_quant.bits * self.bands
        return self.budget(streams.rate)

    def budget(self, rate):
        side = self.lpc_quant.total_bits(self.order) + self.gain_quant.bits * self.bands
        return int(self.kbps * 1000 * self.hop / rate) - side

    def mdct(self):
        N = self.hop
        n, k = np.arange(2 * N), np.arange(N)
        win = np.sin(np.pi * (n + 0.5) / (2 * N))
        C = np.sqrt(2 / N) * np.cos(
            np.pi / N * (n[None, :] + 0.5 + N / 2) * (k[:, None] + 0.5)
        )
        return win, C

    def envelope(self, k):
        """E_k = 1/|A(e^{jω_k})| at ω_k = π(k+½)/N."""
        a = dsp.k_to_a(k)
        w = np.pi * (np.arange(self.hop) + 0.5) / self.hop
        A = 1 - np.exp(-1j * np.outer(w, np.arange(1, len(a) + 1))) @ a
        return 1 / np.abs(A)

    def band_of(self):
        """Band index of every bin."""
        return np.minimum(np.arange(self.hop) * self.bands // self.hop, self.bands - 1)

    def alloc(self, E, budget):
        """Water-filling on shape·log2 E: bits_k = round(shape·log2 E_k − θ), θ fits the
        budget.
        """
        level = self.shape * np.log2(E)
        lo, hi = level.min() - self.max_bits - 1, level.max() + 1
        for _ in range(40):
            th = (lo + hi) / 2
            b = np.clip(np.round(level - th), 0, self.max_bits)
            lo, hi = (th, hi) if b.sum() > budget else (lo, th)
        return np.clip(np.round(level - hi), 0, self.max_bits).astype(int)

    def analyze(self, ctx: Context):
        x, N = ctx["signal"], self.hop
        win, C = self.mdct()
        count = int(np.ceil(len(x) / N)) + 1
        xp = np.pad(x, (N, count * N - len(x)))
        budget = self.budget(ctx.rate)
        ks, gs, us, envs = [], [], [], []
        for i in range(count):
            seg = win * xp[i * N : i * N + 2 * N]
            r = dsp.autocorr(seg, self.order)
            r[0] = r[0] * 1.0001 + 1e-9
            r *= np.exp(
                -0.5 * (2 * np.pi * 60 / ctx.rate * np.arange(self.order + 1)) ** 2
            )
            _, k, _ = dsp.levinson(r, self.order)
            # quantize now, so the encoder works with the decoder's envelope
            k = self.lpc_quant.decode(self.lpc_quant.encode(k[None]))[0]
            E = self.envelope(k)
            X = C @ seg
            U = X / E
            band = self.band_of()
            g = np.array([np.sqrt(np.mean(U[band == j] ** 2)) for j in range(self.bands)])
            g = self.gain_quant.decode(self.gain_quant.encode(g + 1e-9))
            G = g[band]  # gain of each bin
            bits = self.alloc(E * G / g.mean(), budget)
            q = np.zeros(N)
            for b in range(1, self.max_bits + 1):
                m = bits == b
                q[m] = _midrise(U[m] / G[m], b, GAUSS_STEP[b])
            ks.append(k), gs.append(g), us.append(q), envs.append(E)
        ctx["k"], ctx["g"], ctx["u"] = np.array(ks), np.array(gs), np.array(us)
        ctx["envelope"] = np.array(envs)

    def synthesize(self, ctx: Context):
        N = self.hop
        win, C = self.mdct()
        rng = np.random.default_rng(self.seed)
        budget = self.budget(ctx.rate)
        count = len(ctx["g"])
        y = np.zeros((count + 1) * N)
        gains = np.reshape(ctx["g"], (count, self.bands))
        rows = zip(ctx["k"], gains, ctx["u"])
        for i, (k, g, q) in enumerate(rows):
            E = self.envelope(k)
            G = g[self.band_of()]
            bits = self.alloc(E * G / g.mean(), budget)
            U = q.copy()
            hole = bits == 0
            m = int(hole.sum())
            noise = rng.standard_normal(m)
            U[hole] = self.noise_fill * noise
            frame = win * (C.T @ (G * E * U))
            y[i * N : i * N + 2 * N] += frame
        n = ctx["n_samples"]
        ctx["signal"] = y[N : N + n]


# --------------------------------------------------------------------------------------
# Wavelet coders
# --------------------------------------------------------------------------------------
class Wavelet(Stage):
    """Splits the signal into octave bands with a `levels`-deep wavelet tree (db5 by
    default): at 8 kHz and 3 levels, 0–0.5, 0.5–1, 1–2 and 2–4 kHz. Writes `bands`, low
    band first.
    """

    def __init__(self, wavelet: str = "db5", levels: int = 3):
        self.wavelet = wavelet
        self.levels = levels

    def analyze(self, ctx: Context):
        import pywt

        x = ctx["signal"]
        step = 2**self.levels * 160
        x = np.pad(x, (0, -len(x) % step))
        ctx["bands"] = pywt.wavedec(
            x, self.wavelet, level=self.levels, mode="periodization"
        )

    def synthesize(self, ctx: Context):
        import pywt

        y = pywt.waverec(ctx["bands"], self.wavelet, mode="periodization")
        ctx["signal"] = y[: ctx["n_samples"]]


class AdaptiveDelta(Stage):
    """Adaptive quantization of wavelet bands, built on our closed-loop delta quantizer
    (garch `AdaptiveDeltaQuantizer`).

    Per frame and band the encoder sends a scale σ (5 bits, log), and every sample is
    coded with b bits on the grid s·(k + ½), s = c·σ:
        pcm:    σ = RMS of the band, c = GAUSS_STEP[b];  d_n = Q_b(x_n/σ)
        delta:  σ = max |x_n − x_{n−1}| (garch LowPassEncoder), c = 1/(2^{b−1} − ½),
                so the loop never overloads (Proposition 1); σ is rounded up.
                d_n = Q_b(x_n/σ − x̂_{n−1}),  x̂_n = x̂_{n−1} + d_n   (decoder = running sum,
                carried over from the previous frame)
    With `budget` set, b is chosen per frame and band from the scales (which the decoder
    has): b_j = round(log2 σ_j + w_j − θ), θ fitted to the budget. Loud bands get more
    bits, quiet bands none (sent as noise at σ). `shaping` adds error feedback (sigma-
    delta noise shaping).
    """

    def __init__(
        self,
        bits=(4, 3, 2, 1),
        budget: int | None = None,
        frame: int = 160,
        modes=("delta", "pcm", "pcm", "pcm"),
        weights=(0.0, 0.0, 0.0, 0.0),
        max_bits: int = 6,
        scale_quant: Quantizer | None = None,
        shaping=None,
        seed: int = 0,
    ):
        self.bits = tuple(bits)
        self.budget = budget
        self.frame = frame
        self.modes = tuple(modes)
        self.weights = np.array(weights, float)
        self.max_bits = max_bits
        self.scale_quant = scale_quant
        self.shaping, self.seed = (
            shaping,
            seed,
        )  # shaping: per band list of feedback taps, or None

    def params(self):
        return [Param("scales", self.scale_quant), Param("codes", None)]

    def __sizes(self):
        n = len(self.modes)
        return [self.frame >> (n - 1)] + [self.frame >> (n - j) for j in range(1, n)]

    def wire_bits(self, name, streams):
        if name == "scales":
            return self.scale_quant.bits * len(self.modes)
        return self.budget if self.budget else int(np.dot(self.bits, self.__sizes()))

    def __alloc(self, scales):
        if not self.budget:
            return np.array(self.bits)
        sizes, level = np.array(self.__sizes()), np.log2(scales + 1e-12) + self.weights
        lo, hi = level.min() - self.max_bits - 1, level.max() + 1
        for _ in range(40):
            th = (lo + hi) / 2
            b = np.clip(np.round(level - th), 0, self.max_bits)
            lo, hi = (th, hi) if (b * sizes).sum() > self.budget else (lo, th)
        return np.clip(np.round(level - hi), 0, self.max_bits).astype(int)

    @staticmethod
    def __quantize(xt, b, mode, h, prev=0.0):
        """Closed loop: each step sees the decoder's own reconstruction (and, with h, past
        errors). `prev` is the decoder's last value, in units of this frame's scale.
        """
        top = 2 ** (b - 1)
        step = 1 / (top - 0.5) if mode == "delta" else GAUSS_STEP[b]
        out, err = np.zeros_like(xt), np.zeros(len(h) if h else 0)
        for n in range(len(xt)):
            base = prev if mode == "delta" else 0.0
            v = xt[n] - base - (np.dot(h, err) if h else 0.0)
            d = (np.clip(np.floor(v / step), -top, top - 1) + 0.5) * step
            if h:
                err = np.r_[d - v, err[:-1]]
            out[n] = prev = base + d
        return out

    def analyze(self, ctx: Context):
        bands, sizes = ctx["bands"], self.__sizes()
        frames = len(bands[-1]) // sizes[-1]
        scales, codes = np.zeros((frames, len(bands))), []
        last = np.zeros(len(bands))  # decoder's last value per band (delta mode)
        q = self.scale_quant
        for f in range(frames):
            chunks = [b[f * m : (f + 1) * m] for b, m in zip(bands, sizes)]
            for j, (c, mode) in enumerate(zip(chunks, self.modes)):
                if mode == "delta":
                    prev = bands[j][f * len(c) - 1] if f else 0.0
                    sigma = np.abs(np.diff(np.r_[prev, c])).max() + 1e-9
                    idx = q.encode(sigma)
                    idx = min(idx + (q.decode(idx) < sigma), 2**q.bits - 1)
                    scales[f, j] = q.decode(idx)
                else:
                    sigma = np.sqrt(np.mean(c**2)) + 1e-9
                    scales[f, j] = q.decode(q.encode(sigma))
            alloc, row = self.__alloc(scales[f]), []
            for j, (c, mode) in enumerate(zip(chunks, self.modes)):
                h = None if self.shaping is None else self.shaping[j]
                if not alloc[j]:
                    row.append(np.zeros_like(c))
                    continue
                s = scales[f, j]
                out = self.__quantize(c / s, alloc[j], mode, h, last[j] / s)
                last[j] = out[-1] * s
                row.append(out)
            codes.append(np.concatenate(row))
        ctx["scales"], ctx["codes"] = scales, np.array(codes)

    def synthesize(self, ctx: Context):
        rng = np.random.default_rng(self.seed)
        sizes = self.__sizes()
        cuts = np.cumsum([0] + sizes)
        bands = [[] for _ in sizes]
        for s, row in zip(ctx["scales"], ctx["codes"]):
            alloc = self.__alloc(s)
            for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                if alloc[j] == 0 and self.modes[j] == "pcm":
                    bands[j].append(rng.standard_normal(b - a) * s[j])
                else:
                    bands[j].append(row[a:b] * s[j])
        ctx["bands"] = [np.concatenate(b) for b in bands]
