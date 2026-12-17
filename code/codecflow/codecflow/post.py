"""Decoder-side post-processing as in AMR and G.729, in the STFT domain.

Nothing here costs bits: the filter is fitted again on the decoded speech. Each 40 ms
frame (hop 20 ms, Hann window) gets, in order:
  - a formant postfilter A(z/γn)/A(z/γd) that deepens the valleys between formants,
    with a first-order tilt correction 1 − μ z⁻¹ (μ from its own impulse response);
  - a pitch postfilter (1 + g z^(−T))/(1 + g) that deepens the valleys between
    harmonics, with g from the voicing of the frame;
  - automatic gain control: the frame keeps its energy.
Anti-sparseness (AMR's phase dispersion) then smears every pulse over a few
milliseconds above 1 kHz with a fixed all-pass FIR, so sparse excitations stop
sounding buzzy.
"""

from __future__ import annotations

import math

import torch

from . import dsp
from .core import DTYPE, device, tensor


def _response(a: torch.Tensor, gamma: float, n_fft: int) -> torch.Tensor:
    """A(z/γ) on the rfft grid, for every frame: (frames, n_fft/2 + 1)."""
    k = torch.arange(1, a.shape[-1] + 1, dtype=DTYPE, device=a.device)
    coef = torch.cat([torch.ones_like(a[:, :1]), -a * gamma**k], 1)
    return torch.fft.rfft(coef, n_fft)


def dispersion(rate: int, taps: int = 32, above: float = 1000.0, seed: int = 0):
    """A fixed all-pass-like FIR: flat magnitude, random phase above `above` Hz."""
    n_fft = 4 * taps
    f = torch.fft.rfftfreq(n_fft, 1 / rate).to(device())
    g = torch.Generator().manual_seed(seed)
    phase = (torch.rand(len(f), generator=g, dtype=DTYPE) * 2 - 1).to(device()) * math.pi
    phase = torch.where(f > above, phase * ((f - above) / (rate / 2 - above)), 0.0)
    h = torch.fft.irfft(torch.polar(torch.ones_like(phase), phase), n_fft)
    return h[:taps] * dsp.hann(2 * taps)[taps:].to(h.device)  # keep the start


def postprocess(
    y,
    rate: int,
    order: int = 10,
    gn: float = 0.55,
    gd: float = 0.70,
    tilt: float = 0.8,
    pitch: float = 0.5,
    disperse: bool = True,
) -> torch.Tensor:
    y = tensor(y)
    hop, win = rate // 50, rate // 25
    n_fft = 2 ** math.ceil(math.log2(win))
    w = dsp.hann(win).to(y.device)
    S = torch.stft(y, n_fft, hop, win, w, return_complex=True).T  # (frames, bins)
    frames = torch.nn.functional.pad(y, (win // 2, win // 2)).unfold(0, win, hop)
    frames = frames[: len(S)] * w
    a = dsp.lpc(frames + 1e-6 * torch.randn_like(frames), order)
    H = _response(a, gn, n_fft) / _response(a, gd, n_fft)
    if tilt:
        h = torch.fft.irfft(H, n_fft)[:, :64]
        r0, r1 = (h * h).sum(1), (h[:, 1:] * h[:, :-1]).sum(1)
        mu = (tilt * r1 / r0).clamp(min=0)[:, None]
        z = torch.exp(-2j * math.pi * torch.arange(H.shape[1], device=y.device) / n_fft)
        H = H * (1 - mu * z)
    if pitch:
        z = torch.arange(H.shape[1], device=y.device) / n_fft
        for i, fr in enumerate(frames):
            f0, v = dsp.pitch_autocorr(fr, rate, 60.0, 400.0)
            if f0 and v > 0.5:
                g = pitch * v
                comb = (1 + g * torch.exp(-2j * math.pi * z * rate / f0)) / (1 + g)
                H[i] = H[i] * comb
    P = S * H
    e0 = S.abs().pow(2).sum(1, keepdim=True)
    e1 = P.abs().pow(2).sum(1, keepdim=True) + 1e-12
    P = P * (e0 / e1).sqrt()  # automatic gain control
    out = torch.istft(P.T, n_fft, hop, win, w, length=len(y))
    if disperse:
        h = dispersion(rate)
        out = dsp.fir(h, out) * (h.pow(2).sum().rsqrt())
    return out
