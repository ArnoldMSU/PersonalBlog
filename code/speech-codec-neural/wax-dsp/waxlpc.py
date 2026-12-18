"""WAX-LPC: the 2023 wavelet decomposition as a DSP-only codec at 16 kHz.

Wavelet(levels=4) splits 16 kHz speech into octave bands 0-0.5 | 0.5-1 | 1-2 | 2-4 | 4-8 kHz.
Per 20 ms frame (band lengths 20, 20, 40, 80, 160 samples):

  low band (0-0.5 kHz):  closed-loop adaptive delta quantizer, b bits per sample, 5-bit scale
                         (the largest step, rounded up, so the loop never overloads)
  every other band:      2-pole LPC (reflection coefficients, `k_bits` each, arcsin domain)
                         + band RMS (5-bit log) + excitation:
                           T > 0 tracks: interleaved tracks (ISPP, as in AMR), one signed
                                         pulse per track at the largest residual sample
                           T = 0:        Gaussian noise
                         The decoder runs the excitation through 1/A(z) (state carried across
                         frames) and scales the frame to the sent RMS.

Bits per frame are counted exactly from the layout; kbps = bits / 20 ms.
"""
import math

import torch
import torch.nn.functional as F

from codecflow import dsp
from codecflow.core import Param, Stage, tensor
from codecflow.quant import LogUniform

SCALE = LogUniform(5, 1e-5, 2.0)


def _ceil_log2(n):
    return max(0, math.ceil(math.log2(n))) if n > 1 else 0


def _k_quant(k, bits):
    """Reflection coefficient on a uniform arcsin grid (finer near |k| = 1)."""
    n = 2**bits
    t = torch.asin(k.clamp(-0.999, 0.999)) / (math.pi / 2)          # (-1, 1)
    idx = torch.clamp(torch.floor((t + 1) / 2 * n), 0, n - 1)
    return torch.sin(((idx + 0.5) / n * 2 - 1) * math.pi / 2)


def _k_to_a2(k1, k2):
    """Order-2 step-up: predictor a (y_n = x_n + a1 y_{n-1} + a2 y_{n-2})."""
    return torch.stack([k1 * (1 - k2), k2], -1)


class WaxLPC(Stage):
    def __init__(self, frame=320, lp_bits=2, tracks=(4, 4, 4, 0), k_bits=3, seed=0,
                 lp_mode="delta", abs_search=False):
        self.frame, self.lp_bits, self.tracks, self.k_bits, self.seed = (
            frame, lp_bits, tuple(tracks), k_bits, seed)
        self.lp_mode = lp_mode
        self.abs = abs_search

    def sizes(self):
        n = len(self.tracks) + 1
        return [self.frame >> (n - 1)] + [self.frame >> (n - j) for j in range(1, n)]

    # -- bit budget ---------------------------------------------------------------------
    def layout(self):
        s = self.sizes()
        out = {"lp": 5 + self.lp_bits * s[0] if self.lp_bits else 5}
        for j, (T, m) in enumerate(zip(self.tracks, s[1:]), 1):
            pulse = T * (_ceil_log2(m // T) + 1) if T else 0
            out[f"band{j}"] = 2 * self.k_bits + 5 + pulse
        return out

    def params(self):
        return [Param("wax", None)]

    def wire_bits(self, name, streams):
        return sum(self.layout().values())

    # -- encoder ------------------------------------------------------------------------
    def analyze(self, ctx):
        s = self.sizes()
        bands = ctx["bands"]
        F_ = len(bands[-1]) // s[-1]
        ctx["wax_lp"] = self.__code_lp(bands[0][: F_ * s[0]].reshape(F_, s[0]))
        coded = []
        for j, (T, m) in enumerate(zip(self.tracks, s[1:]), 1):
            coded.append(self.__code_band(bands[j][: F_ * m].reshape(F_, m), T))
        ctx["wax_bands"] = coded
        ctx["wax"] = torch.zeros(F_, 1)

    def __code_lp(self, c):
        F_, m = c.shape
        if not self.lp_bits:
            rms = SCALE.decode(SCALE.encode(c.pow(2).mean(1).sqrt() + 1e-9))
            return ("noise", rms)
        if self.lp_mode == "pcm":
            return ("delta", self.__pcm(c))
        b, top = self.lp_bits, 2 ** (self.lp_bits - 1)
        step = 1 / (top - 0.5)
        prev = F.pad(c[:-1, -1], (1, 0))
        sig = torch.cat([prev[:, None], c], 1).diff(dim=1).abs().amax(1) + 1e-9
        idx = SCALE.encode(sig)
        idx = (idx + (SCALE.decode(idx) < sig).long()).clamp(max=2**SCALE.bits - 1)
        sig = SCALE.decode(idx)
        out, last = torch.zeros_like(c), 0.0
        for f in range(F_):
            sc, p = float(sig[f]), last / float(sig[f])
            row = []
            for x in (c[f] / sc).tolist():
                d = (min(max(math.floor((x - p) / step), -top), top - 1) + 0.5) * step
                p = p + d
                row.append(p)
            out[f] = tensor(row) * sc
            last = float(out[f, -1])
        del b
        return ("delta", out)

    def __pcm(self, c):
        """Uniform b-bit quantizer per frame on the RMS scale, step chosen for a Gaussian
        (Max-Lloyd uniform steps)."""
        STEP = {1: 1.596, 2: 0.996, 3: 0.586, 4: 0.335, 5: 0.188, 6: 0.104}
        top, step = 2 ** (self.lp_bits - 1), STEP[self.lp_bits]
        rms = SCALE.decode(SCALE.encode(c.pow(2).mean(1).sqrt() + 1e-9))[:, None]
        q = (torch.floor(c / rms / step).clamp(-top, top - 1) + 0.5) * step
        return q * rms

    def __code_band(self, c, T):
        F_, m = c.shape
        win = torch.hamming_window(m, periodic=False, dtype=c.dtype, device=c.device)
        ks, pulses, rms = [], [], []
        hist = c.new_zeros(2)                      # last 2 input samples (for the residual)
        for f in range(F_):
            x = c[f]
            r = dsp.autocorr(x * win, 2)
            r0 = r[0] * (1 + 1e-4) + 1e-12
            k1 = r[1] / r0
            e1 = r0 * (1 - k1**2)
            k2 = (r[2] - k1 * r[1]) / (e1 + 1e-12)
            k1q, k2q = _k_quant(k1, self.k_bits), _k_quant(k2, self.k_bits)
            a = _k_to_a2(k1q, k2q)
            res = dsp.fir(torch.cat([tensor([1.0]), -a]), x, hist)
            hist = x[-2:]
            p = torch.zeros(m, dtype=c.dtype, device=c.device)
            if T:
                for t in range(T):
                    tr = res[t::T]
                    i = int(tr.abs().argmax())
                    p[t + i * T] = torch.sign(tr[i]) if tr[i] != 0 else 1.0
            ks.append(torch.stack([k1q, k2q]))
            pulses.append(p)
            rms.append(x.pow(2).mean().sqrt() + 1e-9)
        rms = SCALE.decode(SCALE.encode(torch.stack(rms)))
        if self.abs and T:
            return self.__abs(c, torch.stack(ks), T)
        return torch.stack(ks), torch.stack(pulses), rms

    def __abs(self, c, ks, T):
        """Analysis by synthesis: per frame, remove the zero-input response of 1/A(z) (the
        decoder's own state), pick one signed pulse per track greedily against the target
        filtered by H (impulse response matrix), then fit one gain by least squares.
        Gains are sent as LogUniform 5 bit (the rms slot); the decoder adds g·H p to its ZIR."""
        F_, m = c.shape
        past = [0.0, 0.0]
        pulses, gains = [], []
        for f in range(F_):
            a = _k_to_a2(ks[f, 0], ks[f, 1])
            zir = dsp.all_pole(a, c.new_zeros(m), past)
            h = dsp.all_pole(a, F.one_hot(torch.tensor(0), m).to(c.dtype))
            idx = torch.arange(m)
            H = torch.where(idx[:, None] >= idx[None, :], h[(idx[:, None] - idx[None, :]).clamp(min=0)], 0.0)
            t = c[f] - zir
            p = c.new_zeros(m)
            for tr in range(T):
                pos = torch.arange(tr, m, T)
                # pick the pulse that most reduces the error with a joint LS gain
                best, bi, bs = -1.0, 0, 1.0
                for i in pos.tolist():
                    for sgn in (1.0, -1.0):
                        q = p.clone(); q[i] = sgn
                        y = H @ q
                        sc = float((t @ y) ** 2 / (y @ y + 1e-12)) if float(t @ y) > 0 else 0.0
                        if sc > best:
                            best, bi, bs = sc, i, sgn
                p[bi] = bs
            y = H @ p
            g = float((t @ y) / (y @ y + 1e-12))
            g = float(SCALE.decode(SCALE.encode(tensor([max(g, 1e-5)]))))
            out = zir + g * y
            past = [float(out[-1]), float(out[-2])]
            pulses.append(p); gains.append(g)
        return ks, torch.stack(pulses), ("abs", tensor(gains))

    # -- decoder ------------------------------------------------------------------------
    def synthesize(self, ctx):
        gen = torch.Generator().manual_seed(self.seed)
        s = self.sizes()
        kind, lp = ctx["wax_lp"]
        if kind == "noise":
            lp = torch.randn(len(lp), s[0], generator=gen, dtype=lp.dtype) * lp[:, None]
        bands = [lp.reshape(-1)]
        for (ks, pulses, rms), T, m in zip(ctx["wax_bands"], self.tracks, s[1:]):
            out, past = [], [0.0, 0.0]
            if isinstance(rms, tuple):                         # analysis-by-synthesis band
                for f in range(len(ks)):
                    a = _k_to_a2(ks[f, 0], ks[f, 1])
                    y = dsp.all_pole(a, pulses[f] * float(rms[1][f]), past)
                    past = [float(y[-1]), float(y[-2])]
                    out.append(y)
                bands.append(torch.cat(out))
                continue
            for f in range(len(ks)):
                a = _k_to_a2(ks[f, 0], ks[f, 1])
                e = pulses[f] if T else torch.randn(m, generator=gen, dtype=ks.dtype)
                y = dsp.all_pole(a, e, past)
                g = float(rms[f]) / (float(y.pow(2).mean().sqrt()) + 1e-12)
                y = y * g
                past = [float(y[-1]), float(y[-2])]
                out.append(y)
            bands.append(torch.cat(out))
        ctx["bands"] = bands
