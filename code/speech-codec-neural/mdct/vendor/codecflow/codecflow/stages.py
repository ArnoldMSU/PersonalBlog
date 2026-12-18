"""Stages for classic speech codecs. Each one is small enough to read in the blog post."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import dsp
from .core import DTYPE, Context, Param, Quantizer, Stage, device, tensor
from .quant import Indices

# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
# Optimal uniform step for a unit-variance Gaussian at b bits (Max 1960, uniform case).
GAUSS_STEP = {1: 1.596, 2: 0.996, 3: 0.586, 4: 0.335, 5: 0.188, 6: 0.104, 7: 0.057}


def _midrise(u, bits, step):
    """b-bit midrise quantizer: indices 0..2^b-1, levels (i - 2^(b-1) + ½)·step."""
    top = 2 ** (bits - 1)
    i = torch.floor(u / step).clamp(-top, top - 1)
    return (i + 0.5) * step


# region: compand
def _mu_law(u, bits, span, mu):
    """b-bit μ-law quantizer on [−span, span]: compress c = sgn u · ln(1 + μ|u|/span) /
    ln(1 + μ), quantize c uniformly, expand. Small values get fine steps, large ones
    coarse steps, the same relative error at every size."""
    c = torch.sign(u) * torch.log1p(mu * (u.abs() / span).clamp(max=1)) / math.log1p(mu)
    c = _midrise(c, bits, 1 / 2 ** (bits - 1))
    return torch.sign(c) * span * torch.expm1(c.abs() * math.log1p(mu)) / mu


# endregion


# region: bark
def _bark(f):
    """Critical-band rate z(f) in Bark (Zwicker and Terhardt 1980)."""
    return 13 * torch.atan(0.00076 * f) + 3.5 * torch.atan((f / 7500) ** 2)


def _bark_density(N, rate):
    """dz/df at the N bin centres, normalized to mean 1: how many critical bands one
    bin covers. High bins cover a small part of a band, so the ear resolves them less."""
    f = (torch.arange(N, dtype=DTYPE, device=device()) + 0.5) * rate / (2 * N)
    df = rate / (2 * N)
    d = (_bark(f + df / 2) - _bark(f - df / 2)) / df
    return d / d.mean()


def _masking(E2, N, rate, low=25.0, high=10.0):
    """Masking curve: the power E² spread over Bark, −`low` dB per Bark towards low
    frequencies and −`high` dB per Bark towards high ones (Schroeder 1979 slopes)."""
    f = (torch.arange(N, dtype=DTYPE, device=device()) + 0.5) * rate / (2 * N)
    dz = _bark(f)[None, :] - _bark(f)[:, None]  # z_target − z_masker
    att = torch.where(dz >= 0, -high * dz, low * dz)  # dB, masker in rows
    return E2 @ (10 ** (att / 10))


# endregion


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _randn(gen: torch.Generator, *shape) -> torch.Tensor:
    """Gaussian noise from a seeded CPU generator, so every device gets the same draw."""
    return torch.randn(*shape, generator=gen, dtype=DTYPE).to(device())


def _mdct_mats(N: int):
    """Sine window and the MDCT matrix C (N x 2N), orthogonal with 50 % overlap."""
    n = torch.arange(2 * N, dtype=DTYPE, device=device())
    k = torch.arange(N, dtype=DTYPE, device=device())
    win = torch.sin(math.pi * (n + 0.5) / (2 * N))
    C = math.sqrt(2 / N) * torch.cos(
        math.pi / N * (n[None] + 0.5 + N / 2) * (k[:, None] + 0.5)
    )
    return win, C


def _overlap_add(frames: torch.Tensor, hop: int) -> torch.Tensor:
    """Sum of frames of length 2·hop placed every hop samples."""
    count, size = frames.shape
    y = frames.new_zeros((count + 1) * hop)
    for i in range(count):
        y[i * hop : i * hop + size] += frames[i]
    return y


# region: waterfill
def _dct4(N: int) -> torch.Tensor:
    """Orthonormal DCT-IV matrix (N x N): the MDCT's kernel without the folding."""
    n = torch.arange(N, dtype=DTYPE, device=device())
    return math.sqrt(2 / N) * torch.cos(math.pi / N * torch.outer(n + 0.5, n + 0.5))


def _bisect(level, cost, budget, bmax, n=40):
    """b = clip(round(level − θ), 0, bmax) bits,
    with the water level θ found by bisection,
    so that cost(b) fits the budget. Works on
    a batch of frames at once."""

    def bits(th):
        b = torch.round(level - th[..., None])
        return b.clamp(0, bmax)

    lo = level.min(-1).values - bmax - 1
    hi = level.max(-1).values + 1
    for _ in range(n):
        th = (lo + hi) / 2
        over = cost(bits(th)) > budget
        lo = torch.where(over, th, lo)
        hi = torch.where(over, hi, th)
    return bits(hi).long()


# endregion


# --------------------------------------------------------------------------------------
# Framing, vocal tract and source
# --------------------------------------------------------------------------------------

def _least_squares(atoms, x):
    """Per-frame least squares min ||atoms @ a - x|| via the normal equations (batched).
    The systems are tiny (one row per atom), so they are solved in float64 at any DTYPE."""
    a64 = atoms.double()
    At = a64.transpose(1, 2)
    G = At @ a64
    eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
    G = G + 1e-12 * G.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye
    return torch.linalg.solve(G, At @ x.double()[:, :, None])[..., 0].to(atoms.dtype)

class PreEmphasis(Stage):
    """y_n = x_n - α x_{n-1}: tilts the spectrum up so LPC fits the formants, not the
    slope.
    """

    def __init__(self, alpha: float = 0.9375):
        self.alpha = alpha

    def analyze(self, ctx: Context):
        ctx["signal"] = dsp.fir([1, -self.alpha], ctx["signal"])

    def synthesize(self, ctx: Context):
        ctx["signal"] = dsp.all_pole([self.alpha], ctx["signal"])


class Frames(Stage):
    """Cuts the signal into frames of `size` samples (analysis looks at a longer
    `window`).
    """

    def __init__(self, size: int = 180, window: int | None = None):
        self.size, self.window = size, window or int(1.5 * size)

    def analyze(self, ctx: Context):
        x, n = ctx["signal"], self.size
        count = math.ceil(len(x) / n)
        pad = (self.window - n) // 2
        xp = F.pad(x, (pad, count * n - len(x) + self.window))
        ctx["frames"] = F.pad(x, (0, count * n - len(x))).reshape(count, n)
        ctx["windows"] = xp.unfold(0, self.window, n)[:count]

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
        gamma = self.gamma ** torch.arange(1, k.shape[-1] + 1, device=k.device)
        return dsp.k_to_a(k) * gamma

    def analyze(self, ctx: Context):
        w = dsp.hamming(ctx["windows"].shape[1])
        # all frames at once: autocorrelation, lag window, Levinson
        r = dsp.autocorr(ctx["windows"] * w, self.order)
        r = r * dsp.gaussian_lag_window(self.order, ctx.rate)
        _, k, _ = dsp.levinson(r, self.order)
        a = self.coeffs(k)
        frames, res = ctx["frames"], []
        past = frames.new_zeros(self.order)  # inputs before the frame
        for f in range(len(frames)):
            # residual e = A(z) s, with the previous frame's samples as history
            ones = torch.ones(1, dtype=DTYPE, device=a.device)
            res.append(dsp.fir(torch.cat([ones, -a[f]]), frames[f], past))
            past = torch.cat([past, frames[f]])[-self.order :]
        ctx["k"], ctx["residual"] = k, torch.stack(res)
        ctx["lpc"] = self

    def synthesize(self, ctx: Context):
        out, past = [], [0.0] * self.order  # last outputs, newest first
        for k, e in zip(ctx["k"], ctx["excitation"]):
            y = dsp.all_pole(self.coeffs(k), e, past)
            past = (y.flip(0).tolist() + past)[: self.order]
            out.append(y)
        ctx["frames"] = torch.stack(out)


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
        lowp = F.pad(low, ((w - n) // 2, len(ctx["frames"]) * n + w))
        energy = (ctx["windows"] ** 2).mean(1).sqrt()
        floor = 0.02 * energy.max()
        f0, strength = [], []
        for i in range(len(ctx["frames"])):
            f, s = dsp.pitch_autocorr(
                lowp[i * n : i * n + w], ctx.rate, self.fmin, self.fmax
            )
            voiced = s > self.threshold and energy[i] > floor
            f0.append(f if voiced else 0.0), strength.append(s)
        f0 = tensor(f0)
        smooth = dsp.median3(f0)  # removes isolated octave jumps
        ctx["f0"] = torch.where(f0 > 0, torch.where(smooth > 0, smooth, f0), 0.0)
        ctx["voicing"] = tensor(strength)


class Gain(Stage):
    """RMS of the prediction residual per frame, sent as `gain`."""

    def __init__(self, quant: Quantizer | None = None):
        self.quant = quant

    def params(self):
        return [Param("gain", self.quant)]

    def analyze(self, ctx: Context):
        ctx["gain"] = (ctx["residual"] ** 2).mean(1).sqrt() + 1e-6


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
        source: torch.Tensor | None = None,
        seed: int = 0,
    ):
        self.kind = kind
        self.f0 = f0
        self.seed = seed
        self.__source = None if source is None else tensor(source)

    def synthesize(self, ctx: Context):
        gen = torch.Generator().manual_seed(self.seed)
        gains = ctx["gain"]
        count = len(gains)
        n = math.ceil(ctx["n_samples"] / count)
        pitch = ctx.get("f0", torch.zeros(count)).tolist()
        out, phase = [], 0.0
        for i in range(count):
            if self.__source is not None:
                seg = self.__source[i * n : (i + 1) * n]
                seg = seg.repeat(math.ceil(n / max(1, len(seg))))[:n]
                a, _, _ = dsp.levinson(dsp.autocorr(seg * dsp.hann(n), 16), 16)
                # whiten: keep the source's pitch, drop its timbre
                ones = torch.ones(1, dtype=DTYPE, device=a.device)
                e = dsp.fir(torch.cat([ones, -a]), seg)
                e = e / ((e**2).mean().sqrt() + 1e-9)
            else:
                f = (
                    self.f0
                    if self.kind == "pulse"
                    else (0.0 if self.kind == "noise" else pitch[i])
                )
                if f > 0:
                    period = ctx.rate / f
                    e = torch.zeros(n, dtype=DTYPE, device=device())
                    while phase < n:
                        e[int(phase)] = math.sqrt(period)  # unit average power
                        phase += period
                    phase -= n
                else:
                    e = _randn(gen, n)
            out.append(gains[i] * e)
        ctx["excitation"] = torch.stack(out)


class Sync(Stage):
    """Frame sync bit(s): costs bits, carries nothing. Kept to match LPC-10's 54-bit
    frame.
    """

    def __init__(self, bits: int = 1):
        self.bits = bits

    def params(self):
        return [Param("sync", None, bits_per_frame=self.bits)]

    def analyze(self, ctx: Context):
        ctx["sync"] = torch.zeros(len(ctx["frames"]), dtype=DTYPE, device=device())


# --------------------------------------------------------------------------------------
# Waveform coders
# --------------------------------------------------------------------------------------
# region: pcm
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


# endregion


class ADPCM(Stage):
    """Waveform coder with prediction: send the quantized *difference* from a prediction
    of the next sample, with a step size that adapts to loudness (IMA ADPCM rules). 4 bits
    per sample at 8 kHz = 32 kbps.
    """

    STEPS = [round(7 * 1.1**i) for i in range(89)]
    INDEX = [-1, -1, -1, -1, 2, 4, 6, 8]

    def __init__(self, bits: int = 4):
        assert bits == 4, "IMA ADPCM tables are for 4 bits"
        self.bits = bits

    def params(self):
        return [Param("codes", None, bits_per_frame=0)]

    def wire_bits(self, name, streams):
        return streams["codes"].shape[1] * self.bits

    # region: adpcm
    @classmethod
    def __step(cls, c, pred, idx):
        """Decoder: a 4-bit code c moves the
        prediction by ±(q + ½)·step/4 and
        moves the step up or down its table."""
        step = cls.STEPS[idx]
        q = c & 7  # magnitude; bit 3 is the sign
        diff = (2 * q + 1) * step // 8
        pred += -diff if c & 8 else diff
        pred = max(-32768, min(32767, pred))
        idx = max(0, min(88, idx + cls.INDEX[q]))
        return pred, idx

    @classmethod
    def __encode(cls, x):
        pred, idx, codes = 0, 0, []
        for s in x:
            d = s - pred  # prediction error
            c = 8 if d < 0 else 0
            step = cls.STEPS[idx]
            c |= min(7, 4 * abs(d) // step)
            # closed loop: follow the decoder
            pred, idx = cls.__step(c, pred, idx)
            codes.append(c)
        return codes

    # endregion

    @classmethod
    def __decode(cls, codes):
        pred, idx, out = 0, 0, []
        for c in codes:
            pred, idx = cls.__step(c, pred, idx)
            out.append(pred)
        return out

    def analyze(self, ctx: Context):
        x = torch.round(ctx["frames"].reshape(-1).clamp(-1, 1) * 32767)
        codes = self.__encode(x.long().tolist())
        ctx["codes"] = tensor(codes).reshape(ctx["frames"].shape)

    def synthesize(self, ctx: Context):
        y = tensor(self.__decode(ctx["codes"].reshape(-1).long().tolist())) / 32768.0
        ctx["frames"] = y.reshape(ctx["codes"].shape)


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
        [0.95 * i / 7 for i in range(8)],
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
        pos = self.LEVELS[bits]
        self.__levels = [-v for v in pos[::-1]] + pos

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
        return float(self.gain_quant.decode(self.gain_quant.encode([g]))[0])

    def __pitch(self, target, past, m):
        """Best (lag, beta) so that beta * past_excitation[n - lag] matches target."""
        if not self.ltp or not any(past):
            return 0, 0.0
        best = (0, 0.0, 0.0)
        L = len(past)
        for T in range(self.LAG_MIN, self.LAG_MIN + 2**self.LAG_BITS):
            if T > L:
                break
            v = [past[L - T + (i % T)] for i in range(m)]  # repeat if T < m
            den = sum(u * u for u in v)
            if den <= 0:
                continue
            c = sum(t * u for t, u in zip(target, v))
            score = c * c / den if c > 0 else 0.0
            if score > best[2]:
                best = (T, c / den, score)
        T, beta, _ = best
        bi = min(range(len(self.BETAS)), key=lambda i: abs(self.BETAS[i] - beta))
        return T, self.BETAS[bi]

    # region: abs
    def __trial(self, seg, a, h0, past, T, b, g):
        """Run the decoder over one subframe
        with gain g; return its squared error
        and the decoder's state."""
        h, ex = list(h0), list(past)
        codes, err = [], 0.0
        for x in seg:
            # pitch copy + vocal tract prediction
            p = b * ex[-T] if T else 0.0
            lp = _dot(a, h)
            c = self.__nearest((x - lp - p) / g)
            e = p + g * self.__levels[c]
            h = [lp + e] + h[:-1]  # decoded
            ex.append(e), codes.append(c)
            err += (x - h[0]) ** 2
        return err, h, ex, codes

    # endregion

    def __nearest(self, u):
        levels = self.__levels
        return min(range(len(levels)), key=lambda i: abs(levels[i] - u))

    def analyze(self, ctx: Context):
        # the loop runs on Python floats: one sample at a time, closed over the decoder
        frames = ctx["frames"].tolist()
        n = len(frames[0])
        m = n // self.subframes
        # what the decoder will have
        k = self.lpc_quant.decode(self.lpc_quant.encode(ctx["k"]))
        A = ctx["lpc"].coeffs(k).tolist()
        order = len(A[0])
        hist = [0.0] * order  # decoded output, newest first
        past = [0.0] * (self.LAG_MIN + 2**self.LAG_BITS + m)  # decoded excitation
        out = {"codes": [], "sub_gain": [], "lag": [], "beta": [], "_exc": []}
        for f, a in zip(frames, A):
            row = {key: [] for key in out}
            for s in range(self.subframes):
                seg = f[s * m : (s + 1) * m]
                h, target = list(hist), []
                for x in seg:  # open-loop residual from the decoded past
                    target.append(x - _dot(a, h))
                    h = [x] + h[:-1]
                T, beta = self.__pitch(target, past, m)
                best = None
                # analysis by synthesis over (pitch copy on/off) x a few gains; the
                # decoded error decides. A gain too small for the subframe would let the
                # loop drift.
                for T_, b_ in ((T, beta), (0, 0.0)) if T else ((0, 0.0),):
                    L = len(past)
                    v = [past[L - T_ + (i % T_)] for i in range(m)] if T_ else [0.0] * m
                    g0 = math.sqrt(sum((t - b_ * u) ** 2 for t, u in zip(target, v)) / m)
                    for mult in (0.25, 0.4, 0.6, 0.85, 1.2, 1.7, 2.4, 3.4, 4.8, 6.8, 9.6):
                        g = self.__qg((g0 + 1e-6) * mult)
                        err, h, ex, cs = self.__trial(seg, a, hist, past, T_, b_, g)
                        if best is None or err < best[0]:
                            best = (err, g, h, ex, cs, T_, b_)
                _, g, hist, ex, cs, T, beta = best
                row["_exc"] += ex[len(past) :]
                past = ex[-len(past) :]
                row["codes"] += cs
                row["sub_gain"].append(g), row["lag"].append(T), row["beta"].append(beta)
            for key in out:
                out[key].append(row[key])
        for key in out:
            ctx[key] = tensor(out[key])
        ctx["k"] = k

    def synthesize(self, ctx: Context):
        codes, gains = ctx["codes"], ctx["sub_gain"]
        lags = ctx.get("lag", torch.zeros_like(gains)).tolist()
        betas = ctx.get("beta", torch.zeros_like(gains)).tolist()
        m = codes.shape[1] // self.subframes
        ex = [0.0] * (self.LAG_MIN + 2**self.LAG_BITS + m)
        start = len(ex)
        rows = zip(codes.long().tolist(), gains.tolist(), lags, betas)
        for c_row, g_row, t_row, b_row in rows:
            for s in range(self.subframes):
                T, beta, g = int(t_row[s]), b_row[s], g_row[s]
                for c in c_row[s * m : (s + 1) * m]:
                    ex.append((beta * ex[-T] if T else 0.0) + g * self.__levels[c])
        ctx["excitation"] = tensor(ex[start:]).reshape(codes.shape)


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
        self.spans = list(zip(self.edges, self.edges[1:]))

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
        return _mdct_mats(self.hop)

    def alloc(self, e_db, budget):
        """Bits per band for one frame or a batch: ½·log2 of energy over θ."""
        widths = tensor(self.edges).diff()
        level = e_db / 6.02 + 0.5

        def cost(b):
            return (b * widths).sum(-1)

        # floor(x + ½) and round(x) differ only at exact halves
        return _bisect(level - 0.5, cost, budget, self.max_bits)

    def __bands(self, X):
        """RMS of every band of every frame: (frames, bands)."""
        return torch.stack(
            [X[:, a:b].pow(2).mean(1).sqrt() for a, b in zip(self.edges, self.edges[1:])],
            1,
        )

    # region: mdct
    @staticmethod
    def __q(u, b):
        """b bits, uniform on ±3 band RMS."""
        b = b.to(DTYPE)
        step, top = 6.0 / 2**b, 2 ** (b - 1)
        v = torch.round(u / step)
        v = torch.clamp(v, -top, top - 1)
        return torch.where(b > 0, v * step, 0.0)

    def analyze(self, ctx: Context):
        x, N = ctx["signal"], self.hop
        win, C = self.mdct_mats()
        # frames of 2N samples, hop N
        n = math.ceil(len(x) / N) + 1
        xp = F.pad(x, (N, n * N - len(x)))
        fr = xp.unfold(0, 2 * N, N)[:n] * win
        X = fr @ C.T  # N coefficients per frame
        # band energies in 1.5 dB steps: sent
        rms = self.__bands(X)
        e = 20 * torch.log10(rms + 1e-9)
        e_db = torch.round(e / 1.5) * 1.5
        # bits per band, from the energies only
        budget = self.budget(ctx.rate)
        B = self.alloc(e_db, budget)
        q = torch.zeros_like(X)
        for j, (a, b) in enumerate(self.spans):
            g = 10 ** (e_db[:, j : j + 1] / 20)
            u = X[:, a:b] / g  # unit-RMS shape
            bj = B[:, j : j + 1]
            q[:, a:b] = self.__q(u, bj) * g
        ctx["band_db"], ctx["shape"] = e_db, q

    # endregion

    def synthesize(self, ctx: Context):
        N = self.hop
        win, C = self.mdct_mats()
        gen = torch.Generator().manual_seed(self.seed)
        e_db, X = ctx["band_db"], ctx["shape"].clone()
        bits = self.alloc(e_db, self.budget(ctx.rate))
        if self.noise_fill:  # bands with no bits get noise at their energy
            for j, (a, b) in enumerate(zip(self.edges, self.edges[1:])):
                noise = _randn(gen, len(X), b - a) * 10 ** (e_db[:, j : j + 1] / 20) * 0.7
                X[:, a:b] = torch.where(bits[:, j : j + 1] == 0, noise, X[:, a:b])
        ctx["signal"] = _overlap_add(win * (X @ C), N)[N : N + ctx["n_samples"]]


class DCTLPC(Stage):
    """The vocal tract applied in the MDCT domain (TCX in AMR-WB+ works the same way).

    Each MDCT frame X is divided by the LPC envelope E_k = 1/|A(e^{jω_k})| sampled at the
    bin frequencies. What is left, U = X / (g E), is flat ("whitened") and is quantized
    bin by bin. The decoder knows E and g, so it can recompute how many bits each bin got:
    bins under a loud formant get more, bins in a valley get none and are filled with
    noise at the envelope level. Sends: reflection coefficients `k`, a gain `g` and the
    bins `u`.

    With `bands` > 1 the gain is sent per band (equal-width bands), which corrects the
    envelope where the LPC fit is poor. At 16 kHz this keeps U flat: with one gain,
    U/g peaks at 15–18 and a 6-bit quantizer overloads.

    transform="dct" replaces the MDCT by a block DCT-IV: frames of N samples, no
    window and no overlap, same bin frequencies. Everything else is unchanged, so the
    two differ only in how frames meet.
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
        transform: str = "mdct",
        search: int = 0,
        compand: float = 0.0,
        bark: float = 0.0,
        mask: float = 0.0,
    ):
        assert transform in ("mdct", "dct")
        self.compand, self.bark, self.mask = compand, bark, mask
        self.search = search
        self.transform = transform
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
        return [
            Param("k", self.wire(self.lpc_quant)),
            Param("g", self.gain_quant),
            Param("u", None),
        ]

    def wire(self, vq):
        """With `search`, the encoder picks the indices and sends them as they are."""
        return Indices(vq) if self.search else vq

    def wire_bits(self, name, streams):
        if name == "k":
            return self.lpc_quant.total_bits(self.order)
        if name == "g":
            return self.gain_quant.bits * self.bands
        return self.budget(streams.rate)

    def budget(self, rate):
        side = self.lpc_quant.total_bits(self.order) + self.gain_quant.bits * self.bands
        return int(self.kbps * 1000 * self.hop / rate) - side

    def frame_budget(self, ctx):
        """Bits for the bins of every frame (one number here; per frame in RDLPC)."""
        return self.budget(ctx.rate)

    def mdct(self):
        return _mdct_mats(self.hop)

    def forward(self, raw):
        """Coefficients of raw 2N-sample frames (hop N): (frames, N)."""
        N = self.hop
        if self.transform == "dct":  # the central N samples, no window
            return raw[:, N // 2 : N // 2 + N] @ _dct4(N).T
        win, C = self.mdct()
        return (raw * win) @ C.T

    def inverse(self, X, m):
        """Signal of m samples from coefficients: inverse MDCT and overlap-add, or the
        inverse DCT-IV of each block, blocks side by side."""
        N = self.hop
        if self.transform == "dct":
            y = (X @ _dct4(N)).reshape(-1)
            return y[N // 2 : N // 2 + m]
        win, C = self.mdct()
        return _overlap_add(win * (X @ C), N)[N : N + m]

    def envelope(self, k):
        """E_k = 1/|A(e^{jω_k})| at ω_k = π(k+½)/N, for one frame or a batch."""
        a = dsp.k_to_a(tensor(k))
        w = math.pi * (torch.arange(self.hop, dtype=DTYPE, device=a.device) + 0.5)
        lags = torch.arange(1, a.shape[-1] + 1, dtype=DTYPE, device=a.device)
        phase = torch.outer(w / self.hop, lags)
        re = 1 - a @ torch.cos(phase).T
        im = a @ torch.sin(phase).T
        return 1 / torch.sqrt(re**2 + im**2)

    def band_of(self):
        """Band index of every bin."""
        bins = torch.arange(self.hop, device=device())
        return (bins * self.bands // self.hop).clamp(max=self.bands - 1)

    def alloc(self, E, budget, rate=None):
        """Water-filling on shape·log2 E: bits_k = round(shape·log2 E_k − θ), θ fits the
        budget. Two optional ear terms, both known to the decoder: bark·log2(dz/df)
        gives fewer bits where one bin is a small part of a critical band (high
        frequencies), and mask·log2(E_k/√M_k) adds bits by the signal-to-mask ratio,
        M the masking curve of the envelope's own peaks.
        """
        level = self.shape * torch.log2(E)
        if rate and self.bark:
            level = level + self.bark * torch.log2(_bark_density(self.hop, rate))
        if rate and self.mask:
            M = _masking(E**2, self.hop, rate)
            M = M / M.mean(-1, keepdim=True)
            level = level + self.mask * torch.log2(E / M.sqrt())
        return _bisect(level, lambda b: b.sum(-1), budget, self.max_bits)

    def quantize(self, u, b):
        """b-bit quantizer of the flat bins: Gaussian-optimal uniform, or μ-law."""
        if self.compand and b > 1:
            span = 1.5 * 2 ** (b - 1) * GAUSS_STEP[b]  # μ-law tolerates a wider range
            return _mu_law(u, b, span, self.compand)
        return _midrise(u, b, GAUSS_STEP[b])

    def _band_rms(self, U):
        """RMS of U in every band: (frames, bands)."""
        band = self.band_of()
        return torch.stack(
            [U[:, band == j].pow(2).mean(1).sqrt() for j in range(self.bands)], 1
        )

    def frames(self, x):
        """Raw frames of 2N samples every N samples (the first one centred on 0)."""
        N = self.hop
        count = math.ceil(len(x) / N) + 1
        xp = F.pad(tensor(x), (N, count * N - len(x)))
        return xp.unfold(0, 2 * N, N)[:count]

    def reflection(self, raw, rate):
        """Unquantized reflection coefficients of every frame: the sine window (for both
        transforms), a little white noise and a Gaussian lag window."""
        win, _ = self.mdct()
        r = dsp.autocorr(raw * win, self.order)
        r[:, 0] = r[:, 0] * 1.0001 + 1e-9
        r = r * dsp.gaussian_lag_window(self.order, rate)
        return dsp.levinson(r, self.order)[1]

    def encode_envelope(self, ctx, raw, X):
        """Encoder: quantized reflection coefficients into ctx["k"]; returns E."""
        k = self.reflection(raw, ctx.rate)
        if self.search:
            idx = self.search_envelope(X, self.lpc_quant, k, self.envelope, ctx.rate)
            ctx["k"], ctx["k_hat"] = idx, self.lpc_quant.decode(idx)
            return self.envelope(ctx["k_hat"])
        # quantize now, so the encoder works with the decoder's envelope
        ctx["k"] = self.lpc_quant.decode(self.lpc_quant.encode(k))
        return self.envelope(ctx["k"])

    def decoded_envelope(self, ctx):
        """Decoder: E from what was sent."""
        return self.envelope(ctx["k"])

    def search_envelope(self, X, vq, v, env_of, rate):
        """Analysis by synthesis for the envelope: start from the nearest entry of every
        sub-vector, then try the `search` nearest entries of each sub-vector in turn and
        keep, per frame, the one whose fully coded frame is closest to X."""
        # region: envelope-search
        cand = vq.nearest(vq.vector(v), self.search)
        idx = torch.stack([c[:, 0] for c in cand], -1)
        E = env_of(vq.decode(idx))
        best = self.frame_error(X, E, rate)
        for s, c in enumerate(cand):
            for j in range(1, self.search):
                trial = idx.clone()
                trial[:, s] = c[:, j]
                E = env_of(vq.decode(trial))
                err = self.frame_error(X, E, rate)
                win = err < best
                idx[win, s] = c[win, j]
                best = torch.where(win, err, best)
        return idx
        # endregion

    def frame_error(self, X, E, rate):
        """Squared error of every frame coded with envelope E; a bin with no bits counts
        as X² plus the noise the decoder puts there."""
        _, _, bits, Xq, level = self.code(X, E, rate)
        fill = (self.noise_fill * level) ** 2
        return torch.where(bits == 0, X**2 + fill, (X - Xq) ** 2).sum(1)

    def code(self, X, E, rate):
        """Gain, quantized bins, bits per bin, the decoder's X before noise fill, and the
        level g·E of every bin, for the envelope E."""
        U = X / E
        g = self.gain_quant.decode(self.gain_quant.encode(self._band_rms(U) + 1e-9))
        G = g[:, self.band_of()]  # gain of every bin
        bits = self.alloc(E * G / g.mean(1, keepdim=True), self.budget(rate), rate)
        q = torch.zeros_like(U)
        for b in range(1, self.max_bits + 1):
            q = torch.where(bits == b, self.quantize(U / G, b), q)
        return g, q, bits, G * E * q, G * E

    def analyze(self, ctx: Context):
        raw = self.frames(ctx["signal"])  # all frames at once
        X = self.forward(raw)
        E = self.encode_envelope(ctx, raw, X)
        g, q = self.code(X, E, ctx.rate)[:2]
        ctx["g"], ctx["u"], ctx["envelope"] = g, q, E

    # region: dctlpc-decoder
    def synthesize(self, ctx: Context):
        N, n = self.hop, len(ctx["g"])
        g = ctx["g"].reshape(n, self.bands)
        # envelope E from the sent LPC
        E = self.decoded_envelope(ctx)
        G = g[:, self.band_of()]  # gain per bin
        # same bits per bin as the encoder had
        w = E * G / g.mean(1, keepdim=True)
        budget = self.frame_budget(ctx)
        bits = self.alloc(w, budget, ctx.rate)
        # bins with no bits: noise at E
        gen = _gen(self.seed)
        z = _randn(gen, n, N) * self.noise_fill
        U = torch.where(bits == 0, z, ctx["u"])
        # X = g · E · U, then the inverse MDCT
        X = G * E * U
        m = ctx["n_samples"]
        ctx["signal"] = self.inverse(X, m)

    # endregion


class BlurDCT(DCTLPC):
    """The envelope taken straight from the transform: the magnitudes |X_k| averaged
    over `env_bands` equal bands (a blur followed by downsampling), sent on a log scale
    with the mean removed (`env_quant`, a split VQ), and interpolated back to every bin.
    Everything after the envelope is the DCTLPC coder: U = X / (g E), bits from E,
    noise in the bins that get none. No filter is fitted: the envelope is whatever the
    blurred spectrum is.
    """

    def __init__(self, env_bands: int = 20, env_quant: Quantizer | None = None, **kw):
        super().__init__(**kw)
        self.env_bands = env_bands
        self.env_quant = env_quant

    def params(self):
        return [
            Param("env", self.wire(self.env_quant)),
            Param("g", self.gain_quant),
            Param("u", None),
        ]

    def wire_bits(self, name, streams):
        if name == "env":
            return self.env_quant.total_bits(self.env_bands)
        return super().wire_bits(name, streams)

    def budget(self, rate):
        side = (
            self.env_quant.total_bits(self.env_bands) + self.gain_quant.bits * self.bands
        )
        return int(self.kbps * 1000 * self.hop / rate) - side

    def levels(self, X):
        """log2 of the mean |X_k| in every band, mean over bands removed."""
        mag = X.abs().reshape(len(X), self.env_bands, -1).mean(-1)
        lv = torch.log2(mag + 1e-9)
        return lv - lv.mean(1, keepdim=True)

    def smooth(self, lv):
        """Band levels to every bin: a Catmull-Rom spline on the log scale through the
        band centres (smooth, no kinks), flat beyond the first and last centre."""
        N, B = self.hop, self.env_bands
        pos = (torch.arange(N, dtype=DTYPE, device=lv.device) + 0.5) * B / N - 0.5
        pos = pos.clamp(0, B - 1)
        i = pos.floor().long().clamp(max=B - 2)
        t = pos - i
        p0, p1 = lv[:, (i - 1).clamp(min=0)], lv[:, i]
        p2, p3 = lv[:, i + 1], lv[:, (i + 2).clamp(max=B - 1)]
        m1, m2 = (p2 - p0) / 2, (p3 - p1) / 2
        h = (
            2 * t**3 - 3 * t**2 + 1,
            t**3 - 2 * t**2 + t,
            -2 * t**3 + 3 * t**2,
            t**3 - t**2,
        )
        return 2 ** (h[0] * p1 + h[1] * m1 + h[2] * p2 + h[3] * m2)

    def encode_envelope(self, ctx, raw, X):
        q = self.env_quant
        if self.search:
            idx = self.search_envelope(X, q, self.levels(X), self.smooth, ctx.rate)
            ctx["env"], ctx["env_hat"] = idx, q.decode(idx)
            return self.smooth(ctx["env_hat"])
        ctx["env"] = q.decode(q.encode(self.levels(X)))
        return self.smooth(ctx["env"])

    def decoded_envelope(self, ctx):
        return self.smooth(ctx["env"])


class Pulses:
    """Sparse pulses in place of the bin-by-bin coding of the flat spectrum U.

    Dividing by the envelope leaves U close to a regular comb, and the cosine transform
    of a comb is a few pulses, one every pitch period. So the coder sends the flat
    spectrum as a pulse signal p with X ≈ g·E·(B p): B maps pulses to coefficients.
    With domain="time" the pulses live on the 2N samples the frame was cut from
    (B = MDCT of the windowed samples); with domain="folded" on N positions (B = the
    DCT-IV, its own inverse).

    The pulse signal is one optional pitch train (period T, phase φ: 7 + 8 bits, all
    pulses one amplitude) plus K single pulses. Single positions are either interleaved
    tracks (position j in track j mod T, as in ACELP) or one set of K out of P,
    numbered in ⌈log2 C(P, K)⌉ bits. Every amplitude gets `amp_bits` (sign included)
    against one scale per frame (scale_quant=None folds it into the frame gain); a
    noise level covers what the pulses miss. K is the largest count that fits.

    Pulses are chosen by analysis by synthesis on the frame itself: the train with the
    best correlation, then one pulse at a time, each step refitting all amplitudes by
    least squares. Mix this class in before a DCTLPC coder.
    """

    LTP_GAINS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1)  # 3 bits

    def lag_range(self):
        """(shortest lag, bits): 20..147 samples at 8 kHz, 40..295 at 16 kHz."""
        wide = self.hop >= 320
        return (40, 8) if wide else (20, 7)

    def ltp_bits(self):
        return self.lag_range()[1] + 3 if self.ltp else 0

    def __init__(
        self,
        tracks: int = 0,
        amp_bits: int = 3,
        scale_quant: Quantizer | None = None,
        noise_bits: int = 3,
        domain: str = "time",
        train: bool = True,
        ltp: bool = False,
        ltp_cutoff: float = 0.4,
        weight: float = 0.0,
        refine: int = 0,
        alpha: float = 1.0,
        **kw,
    ):
        super().__init__(**kw)
        self.weight, self.refine, self.alpha = weight, refine, alpha
        self.ltp, self.ltp_cutoff = ltp, ltp_cutoff
        self._trains = None
        self.tracks, self.amp_bits, self.noise_bits = tracks, amp_bits, noise_bits
        self.scale_quant, self.domain, self.train = scale_quant, domain, train

    def basis(self):
        """B (N × P): coefficients of a unit pulse at each of the P positions."""
        N = self.hop
        if self.domain == "folded" or self.transform == "dct":
            return _dct4(N)
        win, C = self.mdct()
        return C * win

    def scale_bits(self):
        """Bits of the pulse scale; none when it is folded into the frame gain."""
        return self.scale_quant.bits if self.scale_quant else 0

    def positions(self):
        return self.basis().shape[1]

    def pulse_bits(self, K):
        """Bits of the train and K pulses: positions plus amplitudes."""
        P = self.positions()
        if self.tracks:
            pos = K * math.ceil(math.log2(P // self.tracks))
        else:
            pos = math.ceil(math.log2(math.comb(P, K))) if K else 0
        t_min, t_bits = self.lag_range()
        phase_bits = math.ceil(math.log2(t_min + 2**t_bits))
        head = t_bits + phase_bits + self.amp_bits if self.train else 0
        return head + pos + K * self.amp_bits

    def count(self, rate):
        """The largest K whose pulses, scale and noise level fit the budget."""
        free = self.budget(rate) - self.scale_bits() - self.noise_bits - self.ltp_bits()
        K = 0
        while self.pulse_bits(K + 1) <= free and K < self.positions() // 2:
            K += 1
        if self.tracks:  # the same count in every track
            K -= K % self.tracks
        return K

    def amp_levels(self, a):
        """Midrise amplitude levels in (−1, 1]: top level 1, sign included."""
        if self.compand:
            return _mu_law(a, self.amp_bits, 1.0, self.compand)
        step = 1 / (2 ** (self.amp_bits - 1) - 0.5)
        return _midrise(a, self.amp_bits, step).clamp(-1, 1)

    def trains(self):
        """Every pitch train as a 0/1 matrix (P × count), with its (T, φ)."""
        if self._trains is not None:
            return self._trains
        P = self.positions()
        t_min, t_bits = self.lag_range()
        cols, keys = [], []
        for T in range(t_min, t_min + 2**t_bits):
            for phase in range(T):
                cols.append(torch.arange(phase, P, T))
                keys.append((T, phase))
        M = torch.zeros(P, len(cols), dtype=DTYPE, device=device())
        for i, col in enumerate(cols):
            M[col, i] = 1.0
        self._trains = M, keys
        return self._trains

    def pursuit(self, X, L, K):
        """Atoms (frames, N, count) and amplitudes: the train first, then K pulses.

        Atom j of frame t is L[t] * B[:, j] (B = basis), so every correlation with all atoms
        is one matmul (r * L) @ B; the (frames, N, positions) atom tensor is never built.
        Amplitudes come from the normal equations (atoms are few and independent)."""
        n, N = X.shape
        B = self.basis()
        P = B.shape[1]
        norm = (L * L) @ (B * B) + 1e-12
        atoms = torch.zeros(n, N, 0, dtype=DTYPE, device=X.device)
        if self.train:
            M, _ = self.trains()
            BM = self.__train_atoms()
            # rough ranking of all trains in float32 (the biggest matmul), exact score below
            M32 = self.__trains32()
            c = ((X * L) @ B).float() @ M32
            rough = c**2 / (norm.float() @ M32)  # cross terms left out
            top = rough.topk(16, 1).indices
            exact = L[:, :, None] * BM[:, top].permute(1, 0, 2)
            score = (torch.einsum("tk,tkc->tc", X, exact) ** 2) / (
                exact.pow(2).sum(1) + 1e-12
            )
            best = top.gather(1, score.argmax(1, keepdim=True))[:, 0]
            atoms = (L * BM[:, best].T)[:, :, None]
            self._train = best
        taken = torch.zeros(n, P, dtype=torch.bool, device=X.device)
        T = max(self.tracks, 1)
        per = torch.zeros(n, T, device=X.device)
        track = torch.arange(P, device=X.device) % T
        cap = K // self.tracks if self.tracks else K
        support = torch.zeros(n, 0, dtype=torch.long, device=X.device)
        r = X
        if atoms.shape[2]:
            amp = _least_squares(atoms, X)
            r = X - (atoms @ amp[:, :, None])[..., 0]
        rows = torch.arange(n, device=X.device)
        for _ in range(K):
            score = ((r * L) @ B) ** 2 / norm
            score = score.masked_fill(taken | (per[:, track] >= cap), -1.0)
            j = score.argmax(1)
            taken[rows, j] = True
            per[rows, track[j]] += 1
            support = torch.cat([support, j[:, None]], 1)
            atoms = torch.cat([atoms, (L * B.T[j])[:, :, None]], 2)
            amp = _least_squares(atoms, X)
            r = X - (atoms @ amp[:, :, None])[..., 0]
        head = atoms.shape[2] - support.shape[1]  # the train, if any
        for _ in range(self.refine):  # move each pulse to its best place, the rest fixed
            for i in range(support.shape[1]):
                col = head + i
                r = r + atoms[:, :, col] * amp[:, col : col + 1]
                score = ((r * L) @ B) ** 2 / norm
                others = taken.clone()
                others[rows, support[:, i]] = False
                score = score.masked_fill(others, -1.0)
                j = score.argmax(1)
                taken = others
                taken[rows, j] = True
                support[:, i] = j
                atoms[:, :, col] = L * B.T[j]
                amp = _least_squares(atoms, X)
                r = X - (atoms @ amp[:, :, None])[..., 0]
        return atoms, amp, support

    def __trains32(self):
        if getattr(self, "_trains32", None) is None:
            self._trains32 = self.trains()[0].float()
        return self._trains32

    def __train_atoms(self):
        """B @ M: every pitch train as an MDCT-domain shape (N, trains), cached."""
        if getattr(self, "_train_atoms", None) is None:
            self._train_atoms = self.basis() @ self.trains()[0]
        return self._train_atoms

    # region: pulse-compand
    def compress(self, X, E):
        """Power-law companding of the flat spectrum before the pulse search:
        U -> sgn U · |U/s|^α · s (s the frame RMS). With α < 1 the harmonic peaks and
        the bins between them are closer in size, so the pulses fit the whole comb."""
        if self.alpha == 1.0:
            return X
        U = X / E
        s = U.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
        return torch.sign(U) * (U.abs() / s) ** self.alpha * s * E

    def expand(self, V):
        """Decoder: the inverse power law on the pulse spectrum, frame RMS kept."""
        if self.alpha == 1.0:
            return V
        s = V.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
        return torch.sign(V) * (V.abs() / s) ** (1 / self.alpha) * s

    # endregion

    def code(self, X, E, rate):
        X = self.compress(X, E)
        U = X / E
        g = self.gain_quant.decode(self.gain_quant.encode(self._band_rms(U) + 1e-9))
        G = g[:, self.band_of()]
        L = G * E  # level of every bin
        n, N = X.shape
        p = torch.zeros(n, self.positions(), dtype=DTYPE, device=X.device)
        K = self.count(rate)
        if K or self.train:
            # perceptual weight E^(-weight): error in valleys counts more (as CELP's W(z))
            w = E ** (-self.weight)
            if self.bark:  # less weight where the ear resolves less (high bins)
                w = w * _bark_density(N, rate) ** self.bark
            if self.mask:  # less weight under the masking curve of the peaks
                M = _masking(E**2, N, rate)
                w = w * (M / M.mean(1, keepdim=True)) ** (-self.mask / 2)
            w = w / w.mean(1, keepdim=True)
            Xw = X * w
            atoms, amp, support = self.pursuit(Xw, L * w, K)
            lv = self.amp_levels(amp / (amp.abs().amax(1, keepdim=True) + 1e-12))
            shape = (atoms @ lv[:, :, None])[..., 0]
            s = (Xw * shape).sum(1) / (shape.pow(2).sum(1) + 1e-12)  # best scale
            if self.scale_quant is None:  # the scale goes into the frame gain
                g = self.gain_quant.decode(self.gain_quant.encode(s[:, None] * g))
                G, L, sq = g[:, self.band_of()], g[:, self.band_of()] * E, 1.0
            else:
                sq = self.scale_quant.decode(self.scale_quant.encode(s.clamp(min=1e-6)))
                sq = sq[:, None]
            amps = sq * lv
            if self.train:
                M, _ = self.trains()
                p = p + amps[:, :1] * M[:, self._train].T
                amps = amps[:, 1:]
            p = p.scatter_add(1, support, amps)
        V = p @ self.basis().T  # flat spectrum made by the pulses
        rest = (U / G - V).pow(2).mean(1).sqrt()
        top = max(2**self.noise_bits - 1, 1)
        rho = torch.round(rest.clamp(0, 1) * top) / top * bool(self.noise_bits)
        return g, p, rho, L * V, L

    def frame_error(self, X, E, rate):
        _, _, rho, Xq, L = self.code(X, E, rate)
        noise = (self.noise_fill * rho[:, None] * L) ** 2
        return ((self.compress(X, E) - Xq) ** 2).sum(1) + noise.sum(1)

    def params(self):
        head = super().params()[:-1]
        tail = [Param("ltp", None)] if self.ltp else []
        return head + [Param("u", None), Param("rho", None)] + tail

    def wire_bits(self, name, streams):
        if name == "u":
            K = self.count(streams.rate)
            return self.pulse_bits(K) + self.scale_bits()
        if name == "rho":
            return self.noise_bits
        if name == "ltp":
            return self.ltp_bits()
        return super().wire_bits(name, streams)

    def analyze(self, ctx: Context):
        raw = self.frames(ctx["signal"])
        X = self.forward(raw)
        E = self.encode_envelope(ctx, raw, X)
        if self.ltp:
            return self.analyze_ltp(ctx, X, E)
        g, p, rho = self.code(X, E, ctx.rate)[:3]
        ctx["g"], ctx["u"], ctx["rho"], ctx["envelope"] = g, p, rho, E

    # region: pitch-predictor
    def predictions(self, y, t):
        """MDCT of the past decoded speech repeated with every lag: the last T
        samples before frame t, tiled over its 2N samples. (lags, N)."""
        N = self.hop
        t_min, t_bits = self.lag_range()
        lags = torch.arange(t_min, t_min + 2**t_bits, device=y.device)
        n = torch.arange(2 * N, device=y.device)
        idx = t * N - lags[:, None] + n[None] % lags[:, None]
        ext = torch.where(idx >= 0, y[idx.clamp(min=0)], 0.0)
        win, C = self.mdct()
        P = (ext * win) @ C.T
        top = int(N * self.ltp_cutoff)  # pitch stays coherent only at low frequencies
        return F.pad(P[:, :top], (0, N - top))

    def analyze_ltp(self, ctx, X, E):
        """Frame by frame: predict X from the speech decoded so far (lag and gain
        by analysis by synthesis), code what is left with pulses, decode the frame
        exactly as the decoder will."""
        n, N = X.shape
        y = X.new_zeros((n + 1) * N)
        win, C = self.mdct()
        levels = tensor(self.LTP_GAINS)
        out = {k: [] for k in ("g", "u", "rho", "ltp")}
        for t in range(n):
            P = self.predictions(y, t)
            c = P @ X[t]
            e = P.pow(2).sum(1) + 1e-12
            lag = int((c.clamp(min=0) ** 2 / e).argmax())
            b = int((levels - c[lag] / e[lag]).abs().argmin())
            target = X[t] - levels[b] * P[lag]
            g, p, rho, Xq, _ = self.code(target[None], E[t : t + 1], ctx.rate)
            Xt = levels[b] * P[lag] + Xq[0]
            y[t * N : t * N + 2 * N] += win * (Xt @ C)
            for k, v in zip(out, (g[0], p[0], rho[0], tensor([lag, b]))):
                out[k].append(v)
        for k, v in out.items():
            ctx[k] = torch.stack(v)
        ctx["envelope"] = E

    # endregion

    def synthesize(self, ctx: Context):
        N, n = self.hop, len(ctx["g"])
        g = ctx["g"].reshape(n, self.bands)
        E = self.decoded_envelope(ctx)
        G = g[:, self.band_of()]
        z = _randn(_gen(self.seed), n, N)
        V = self.expand(ctx["u"] @ self.basis().T)
        V = V + self.noise_fill * ctx["rho"][:, None] * z
        if not self.ltp:
            ctx["signal"] = self.inverse(G * E * V, ctx["n_samples"])
            return
        y = V.new_zeros((n + 1) * N)
        win, C = self.mdct()
        levels = tensor(self.LTP_GAINS)
        for t in range(n):
            lag, b = ctx["ltp"][t].long().tolist()
            Xt = levels[b] * self.predictions(y, t)[lag] + G[t] * E[t] * V[t]
            y[t * N : t * N + 2 * N] += win * (Xt @ C)
        ctx["signal"] = y[N : N + ctx["n_samples"]]


class PulseLPC(Pulses, DCTLPC):
    """MDCT-domain LPC with the flat spectrum sent as sparse pulses."""


class PulseBlur(Pulses, BlurDCT):
    """The blurred-|DCT| envelope with the flat spectrum sent as sparse pulses."""


class RDLPC(DCTLPC):
    """MDCT-domain LPC whose bits are chosen per frame by rate-distortion optimization.

    Every frame may use any option (filter quantizer, gain quantizer, frame rate) from
    the lists given; the option index is sent with `mode_bits`. The encoder codes the
    frame with every option, measures the error in the MDCT domain and picks:
      - target_snr set: the cheapest option whose frame SNR reaches the target (the
        best one if none does): minimum bits for a given quality;
      - kbps set: the option that minimizes 10·log10 D_t + λ·R_t, with one λ for the
        whole clip, found by bisection so that the mean rate is `kbps`: the best mean
        frame SNR for a given bitrate.
    The error D_t is Σ_k w_k (X_k − X̂_k)² with w_k = E_k^(−2·weight) (weight 0: plain
    error); bins filled with noise count as X_k² + noise power. The filter and gain go
    on the wire already decoded; their bits are counted from the chosen option.
    """

    def __init__(
        self,
        filters,
        gains,
        rates,
        kbps: float | None = None,
        target_snr: float | None = None,
        weight: float = 0.0,
        **kw,
    ):
        assert (kbps is None) != (target_snr is None), "set kbps or target_snr"
        super().__init__(lpc_quant=filters[0], gain_quant=gains[0], kbps=max(rates), **kw)
        self.options = [(f, g, r) for r in rates for f in filters for g in gains]
        self.mode_bits = (
            math.ceil(math.log2(len(self.options))) if len(self.options) > 1 else 0
        )
        self.target_kbps, self.target_snr, self.weight = kbps, target_snr, weight

    def params(self):
        return [Param("k", None), Param("g", None), Param("u", None), Param("mode", None)]

    def split(self, option, rate):
        """(filter, gain, bins) bits of one frame under an option."""
        f, g, r = option
        total = int(r * 1000 * self.hop / rate)
        fb, gb = f.total_bits(self.order), g.bits * self.bands
        return fb, gb, total - fb - gb - self.mode_bits

    def wire_bits(self, name, streams):
        parts = torch.tensor(
            [self.split(o, streams.rate) for o in self.options], dtype=DTYPE
        )[streams["mode"].long()]
        col = {"k": 0, "g": 1, "u": 2}
        return self.mode_bits if name == "mode" else float(parts[:, col[name]].mean())

    def frame_budget(self, ctx):
        bins = [self.split(o, ctx.rate)[2] for o in self.options]
        return tensor(bins)[ctx["mode"].long()]

    def __try(self, X, k, option, rate):
        """Code every frame with one option: decoded k, g, bins, error and bits."""
        fq, gq, _ = option
        kq = fq.decode(fq.encode(k))
        E = self.envelope(kq)
        U = X / E
        g = gq.decode(gq.encode(self._band_rms(U) + 1e-9))
        G = g[:, self.band_of()]
        budget = self.split(option, rate)[2]
        bits = self.alloc(E * G / g.mean(1, keepdim=True), budget)
        q = torch.zeros_like(U)
        for b in range(1, self.max_bits + 1):
            q = torch.where(bits == b, _midrise(U / G, b, GAUSS_STEP[b]), q)
        fill = (self.noise_fill * G * E) ** 2
        err = torch.where(bits == 0, X**2 + fill, (X - G * E * q) ** 2)
        D = (err * E ** (-2 * self.weight)).sum(1) + 1e-12
        S = (X**2 * E ** (-2 * self.weight)).sum(1) + 1e-12
        return kq, g, q, D, S, sum(self.split(option, rate)) + self.mode_bits

    def analyze(self, ctx: Context):
        raw = self.frames(ctx["signal"])
        k = self.reflection(raw, ctx.rate)
        X = self.forward(raw)
        tries = [self.__try(X, k, o, ctx.rate) for o in self.options]
        D = torch.stack([t[3] for t in tries], 1)  # (frames, options)
        S = tries[0][4]
        R = tensor([t[5] for t in tries])
        snr = 10 * torch.log10(S[:, None] / D)
        if self.target_snr is not None:
            ok = snr >= self.target_snr
            cost = torch.where(ok, R, R + 1e6 - snr)  # cheapest that reaches it
            mode = cost.argmin(1)
        else:
            goal = self.target_kbps * 1000 * self.hop / ctx.rate
            lo, hi = 0.0, 10.0  # dB per bit
            for _ in range(50):
                lam = (lo + hi) / 2
                mode = (-snr + lam * R).argmin(1)
                if R[mode].mean() > goal:
                    lo = lam
                else:
                    hi = lam
            mode = (-snr + hi * R).argmin(1)
            ctx["lambda"] = torch.tensor(hi)
        pick = lambda i: torch.stack(
            [tries[m][i][t] for t, m in enumerate(mode.tolist())]
        )
        ctx["k"], ctx["g"], ctx["u"] = pick(0), pick(1), pick(2)
        ctx["mode"], ctx["snr"] = mode.to(DTYPE), snr[torch.arange(len(mode)), mode]
        ctx["envelope"] = self.envelope(ctx["k"])


# --------------------------------------------------------------------------------------
# Wavelet coders
# --------------------------------------------------------------------------------------
class Wavelet(Stage):
    """Splits the signal into octave bands with a `levels`-deep wavelet tree (db5 by
    default): at 8 kHz and 3 levels, 0–0.5, 0.5–1, 1–2 and 2–4 kHz. Writes `bands`, low
    band first. Periodic extension, so a band half as wide has exactly half the samples.
    """

    # Daubechies low-pass analysis filters; the other three follow from it
    TAPS = {
        "db5": [
            0.0033357252854737712, -0.012580751999081999, -0.006241490212798274,
            0.07757149384004572, -0.032244869584638375, -0.24229488706638203,
            0.13842814590132074, 0.7243085284377729, 0.6038292697971896,
            0.16010239797419293,
        ],
    }  # fmt: skip

    def __init__(self, wavelet: str = "db5", levels: int = 3):
        self.wavelet = wavelet
        self.levels = levels

    def filters(self):
        """Analysis low/high and synthesis low/high filters (quadrature mirror)."""
        lo = tensor(self.TAPS[self.wavelet])
        sign = (-1.0) ** torch.arange(1, len(lo) + 1, device=lo.device)
        hi = sign * lo.flip(0)
        return lo, hi, lo.flip(0), hi.flip(0)

    @staticmethod
    def __circ(h, x):
        """Circular convolution y_n = Σ_j h_j x_{(n−j) mod N}."""
        xp = torch.cat([x[len(x) - (len(h) - 1) :], x])
        return F.conv1d(xp[None, None], h.flip(0)[None, None])[0, 0]

    def __split(self, x):
        lo, hi, _, _ = self.filters()
        off = len(lo) // 2
        a = torch.roll(self.__circ(lo, x), -off)[::2]
        d = torch.roll(self.__circ(hi, x), -off)[::2]
        return a, d

    def __merge(self, a, d):
        _, _, rlo, rhi = self.filters()
        up_a, up_d = a.new_zeros(2 * len(a)), d.new_zeros(2 * len(d))
        up_a[::2], up_d[::2] = a, d
        v = self.__circ(rlo, up_a) + self.__circ(rhi, up_d)
        return torch.roll(v, -(len(rlo) // 2 - 1))

    def analyze(self, ctx: Context):
        x = ctx["signal"]
        step = 2**self.levels * 160
        x = F.pad(x, (0, -len(x) % step))
        details = []
        for _ in range(self.levels):
            x, d = self.__split(x)
            details.append(d)
        ctx["bands"] = [x] + details[::-1]

    def synthesize(self, ctx: Context):
        bands = ctx["bands"]
        x = bands[0]
        for d in bands[1:]:
            x = self.__merge(x, d)
        ctx["signal"] = x[: ctx["n_samples"]]


class AdaptiveDelta(Stage):
    """Adaptive quantization of wavelet bands (the WAX codec), with an optional
    closed-loop delta quantizer on any band.

    Per frame and band the encoder sends a scale σ (5 bits, log), and every sample is
    coded with b bits on the grid s·(k + ½), s = c·σ:
        pcm:    σ = RMS of the band, c = GAUSS_STEP[b];  d_n = Q_b(x_n/σ)
        delta:  σ = max |x_n − x_{n−1}| (largest step), c = 1/(2^{b−1} − ½),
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
        self.weights = list(map(float, weights))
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
        return self.budget if self.budget else int(_dot(self.bits, self.__sizes()))

    def __alloc(self, scales):
        """Bits per band for every frame: (frames, bands). Fixed, or water-filling on
        log2 σ inside the budget."""
        scales = tensor(scales)
        if not self.budget:
            return tensor(self.bits, torch.long).expand(*scales.shape)
        sizes = tensor(self.__sizes())
        level = torch.log2(scales + 1e-12) + tensor(self.weights)
        return _bisect(level, lambda b: (b * sizes).sum(-1), self.budget, self.max_bits)

    @staticmethod
    def __quantize(xt, b, mode, h, prev=0.0):
        """Closed loop: each step sees the decoder's own reconstruction (and, with h, past
        errors). `prev` is the decoder's last value, in units of this frame's scale.
        """
        top = 2 ** (b - 1)
        step = 1 / (top - 0.5) if mode == "delta" else GAUSS_STEP[b]
        if mode != "delta" and not h:  # no feedback: all samples at once
            return _midrise(xt, b, step)
        out, err = [], [0.0] * (len(h) if h else 0)
        for x in xt.tolist():
            base = prev if mode == "delta" else 0.0
            v = x - base - (_dot(h, err) if h else 0.0)
            d = (min(max(math.floor(v / step), -top), top - 1) + 0.5) * step
            if h:
                err = [d - v] + err[:-1]
            prev = base + d
            out.append(prev)
        return tensor(out)

    def analyze(self, ctx: Context):
        sizes, q = self.__sizes(), self.scale_quant
        frames = len(ctx["bands"][-1]) // sizes[-1]
        # every band as (frames, samples per frame)
        chunks = [b[: frames * m].reshape(frames, m) for b, m in zip(ctx["bands"], sizes)]
        cols = []
        for c, mode in zip(chunks, self.modes):
            if mode == "delta":
                # largest step, including the one from the previous frame's last sample
                prev = F.pad(c[:-1, -1], (1, 0))
                sigma = torch.cat([prev[:, None], c], 1).diff(dim=1).abs().amax(1) + 1e-9
                idx = q.encode(sigma)
                idx = (idx + (q.decode(idx) < sigma).long()).clamp(max=2**q.bits - 1)
                cols.append(q.decode(idx))  # rounded up: the loop never overloads
            else:
                sigma = c.pow(2).mean(1).sqrt() + 1e-9
                cols.append(q.decode(q.encode(sigma)))
        scales = torch.stack(cols, 1)
        alloc = self.__alloc(scales).tolist()
        last = [0.0] * len(chunks)  # decoder's last value per band (delta mode)
        rows = []
        for f in range(frames):
            row = []
            for j, (c, mode) in enumerate(zip(chunks, self.modes)):
                h = None if self.shaping is None else self.shaping[j]
                if not alloc[f][j]:
                    row.append(torch.zeros_like(c[f]))
                    continue
                s = float(scales[f, j])
                out = self.__quantize(c[f] / s, alloc[f][j], mode, h, last[j] / s)
                last[j] = float(out[-1]) * s
                row.append(out)
            rows.append(torch.cat(row))
        ctx["scales"], ctx["codes"] = scales, torch.stack(rows)

    def synthesize(self, ctx: Context):
        gen = torch.Generator().manual_seed(self.seed)
        sizes = self.__sizes()
        scales, codes = ctx["scales"], ctx["codes"]
        alloc = self.__alloc(scales)
        bands, start = [], 0
        for j, m in enumerate(sizes):
            s = scales[:, j : j + 1]
            band = codes[:, start : start + m] * s
            if self.modes[j] == "pcm":  # no bits: noise at the band's RMS
                noise = _randn(gen, len(codes), m) * s
                band = torch.where(alloc[:, j : j + 1] == 0, noise, band)
            bands.append(band.reshape(-1))
            start += m
        ctx["bands"] = bands
