"""Stages for classic speech codecs. Each one is small enough to read in the blog post."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, medfilt

from . import dsp
from .core import Context, Param, Quantizer, Stage


class PreEmphasis(Stage):
    """y_n = x_n - α x_{n-1}: tilts the spectrum up so LPC fits the formants, not the slope."""

    def __init__(self, alpha: float = 0.9375):
        self.alpha = alpha

    def analyze(self, ctx: Context):
        ctx["signal"] = lfilter([1, -self.alpha], [1], ctx["signal"])

    def synthesize(self, ctx: Context):
        ctx["signal"] = lfilter([1], [1, -self.alpha], ctx["signal"])


class Frames(Stage):
    """Cuts the signal into frames of `size` samples (analysis looks at a longer `window`)."""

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
    """Linear prediction s_n ≈ Σ a_k s_{n-k}. Sends reflection coefficients `k` (stable after
    quantization); the decoder filters the excitation through 1/A(z) with state kept across frames."""

    def __init__(self, order: int = 10, quant: Quantizer | None = None):
        self.order, self.quant = order, quant

    def params(self):
        return [Param("k", self.quant)]

    def analyze(self, ctx: Context):
        w = np.hamming(ctx["windows"].shape[1])
        ks, res, zi = [], [], np.zeros(self.order)
        for frame, win in zip(ctx["frames"], ctx["windows"]):
            r = dsp.autocorr(win * w, self.order)
            r *= np.exp(-0.5 * (2 * np.pi * 60 / ctx.rate * np.arange(self.order + 1)) ** 2)  # lag window
            a, k, _ = dsp.levinson(r, self.order)
            e, zi = lfilter(np.r_[1, -a], [1], frame, zi=zi)  # residual = A(z) s
            ks.append(k), res.append(e)
        ctx["k"], ctx["residual"] = np.array(ks), np.array(res)

    def synthesize(self, ctx: Context):
        out, zi = [], np.zeros(self.order)
        for k, e in zip(ctx["k"], ctx["excitation"]):
            a = dsp.k_to_a(k)
            y, zi = lfilter([1], np.r_[1, -a], e, zi=zi)
            out.append(y)
        ctx["frames"] = np.array(out)


class Pitch(Stage):
    """F0 per frame by normalised autocorrelation; 0 means unvoiced. Sent as `f0`."""

    def __init__(self, fmin=60.0, fmax=400.0, threshold=0.3, quant: Quantizer | None = None):
        self.fmin, self.fmax, self.threshold, self.quant = fmin, fmax, threshold, quant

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
            f, s = dsp.pitch_autocorr(lowp[i * n : i * n + w], ctx.rate, self.fmin, self.fmax)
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

    kind="auto"  pulses or noise from the sent f0 (classic LPC vocoder)
    kind="noise" always noise ("whisper")
    kind="pulse" always pulses at `f0` Hz, ignoring the sent pitch ("robot")
    source=array any signal as the source (e.g. a buzz or an instrument), whitened per frame
    """

    def __init__(self, kind: str = "auto", f0: float = 110.0, source: np.ndarray | None = None, seed: int = 0):
        self.kind, self.f0, self.seed = kind, f0, seed
        self._source = source

    def synthesize(self, ctx: Context):
        rng = np.random.default_rng(self.seed)
        gains, n = ctx["gain"], None
        count = len(gains)
        n = int(np.ceil(ctx["n_samples"] / count))
        pitch = ctx.get("f0", np.zeros(count))
        out, phase = [], 0.0
        for i in range(count):
            if self._source is not None:
                seg = np.resize(self._source[i * n : (i + 1) * n], n)
                a, _, _ = dsp.levinson(dsp.autocorr(seg * np.hanning(n), 16), 16)
                e = lfilter(np.r_[1, -a], [1], seg)  # whiten: keep the source's pitch, drop its timbre
                e = e / (np.sqrt((e**2).mean()) + 1e-9)
            else:
                f = self.f0 if self.kind == "pulse" else (0.0 if self.kind == "noise" else pitch[i])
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
    """Frame sync bit(s): costs bits, carries nothing. Kept to match LPC-10's 54-bit frame."""

    def __init__(self, bits: int = 1):
        self.bits = bits

    def params(self):
        return [Param("sync", None, bits_per_frame=self.bits)]

    def analyze(self, ctx: Context):
        ctx["sync"] = np.zeros(len(ctx["frames"]))


class PCM(Stage):
    """Waveform coder: quantize every sample (e.g. Uniform(8) or MuLaw(8))."""

    def __init__(self, quant: Quantizer):
        self.quant = quant

    def params(self):
        return [Param("samples", self.quant)]

    def analyze(self, ctx: Context):
        ctx["samples"] = ctx["frames"]

    def synthesize(self, ctx: Context):
        ctx["frames"] = ctx["samples"]
