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


BANDS = 32  # resolution of the learned correction


def envelope_features(a: torch.Tensor, n_fft: int) -> torch.Tensor:
    """log |1/A| at BANDS equally spaced frequencies, mean removed: (frames, BANDS)."""
    E = -torch.log(_response(a, 1.0, n_fft).abs() + 1e-9)
    idx = torch.linspace(0, E.shape[1] - 1, BANDS, device=a.device).round().long()
    f = E[:, idx]
    return f - f.mean(1, keepdim=True)


def learned_curve(feats: torch.Tensor, learned: dict, bins: int) -> torch.Tensor:
    """Log-gain per bin from the envelope: one shared matrix and one shared EQ, both
    learned once for all speech (no bits)."""
    bands = feats @ learned["mix"] + learned["eq"]
    return torch.nn.functional.interpolate(
        bands[:, None], size=bins, mode="linear", align_corners=True
    )[:, 0]


def analysis(y, rate, order=10, gn=0.55, gd=0.70, tilt=0.0, pitch=0.5, hop_ms=20.0):
    """STFT of y and the per-frame AMR-style postfilter H, with what is needed to
    resynthesize and to learn a correction."""
    y = tensor(y)
    hop = int(rate * hop_ms / 1000)
    win = 2 * hop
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
        lag, v = _pitch(frames, rate)
        g = (pitch * v * (v > 0.5))[:, None]
        z = torch.arange(H.shape[1], device=y.device) / n_fft
        H = H * (1 + g * torch.exp(-2j * math.pi * z * lag[:, None])) / (1 + g)
    shape = dict(n_fft=n_fft, hop=hop, win=win, w=w, length=len(y))
    return S, H, envelope_features(a, n_fft), shape


def _pitch(frames, rate, fmin=60.0, fmax=400.0):
    """Autocorrelation pitch of every frame at once (centre-clipped, as in
    dsp.pitch_autocorr): lag in samples and voicing strength in [0, 1]."""
    x = frames - frames.mean(1, keepdim=True)
    c = 0.3 * x.abs().amax(1, keepdim=True)
    x = torch.where(x.abs() > c, x - torch.sign(x) * c, 0.0)
    n = 1 << (2 * x.shape[1] - 1).bit_length()
    r = torch.fft.irfft(torch.fft.rfft(x, n).abs() ** 2, n)
    lo, hi = int(rate / fmax), int(rate / fmin)
    lag = lo + torch.argmax(r[:, lo : hi + 1], 1)
    v = r.gather(1, lag[:, None])[:, 0] / r[:, 0].clamp(min=1e-12)
    return lag.to(frames.dtype), torch.where(r[:, 0] > 0, v, 0.0)


def agc(S, P):
    """Every frame keeps its energy."""
    e0 = S.abs().pow(2).sum(1, keepdim=True)
    e1 = P.abs().pow(2).sum(1, keepdim=True) + 1e-12
    return P * (e0 / e1).sqrt()


def postprocess(
    y,
    rate: int,
    order: int = 10,
    gn: float = 0.55,
    gd: float = 0.70,
    tilt: float = 0.8,
    pitch: float = 0.5,
    disperse: bool = True,
    hop_ms: float = 20.0,
    learned: dict | None = None,
) -> torch.Tensor:
    S, H, feats, sh = analysis(y, rate, order, gn, gd, tilt, pitch, hop_ms)
    if learned is not None:
        H = H * torch.exp(learned_curve(feats, learned, H.shape[1]))
    P = agc(S, S * H)
    out = torch.istft(
        P.T, sh["n_fft"], sh["hop"], sh["win"], sh["w"], length=sh["length"]
    )
    if disperse:
        h = dispersion(rate)
        out = dsp.fir(h, out) * (h.pow(2).sum().rsqrt())
    return out


def master(
    y,
    rate: int,
    level_db: float = -20.0,
    low_cut: float = 70.0,
    presence_db: float = 2.0,
    ratio: float = 2.0,
    threshold_db: float = -26.0,
) -> torch.Tensor:
    """Mastering for speech: a low cut, a gentle presence lift (a high shelf from
    2 kHz), a soft compressor (RMS over 10 ms, attack 5 ms, release 60 ms) and the
    level set to `level_db` RMS (dB of full scale)."""
    y = tensor(y)
    n_fft = 2 ** math.ceil(math.log2(len(y) + 1))
    f = torch.fft.rfftfreq(n_fft, 1 / rate).to(y.device)
    cut = 1 / torch.sqrt(1 + (low_cut / (f + 1e-9)) ** 4)  # 2nd-order high-pass
    shelf = 10 ** (presence_db / 20 * torch.sigmoid((f - 2000.0) / 400.0))
    y = torch.fft.irfft(torch.fft.rfft(y, n_fft) * cut * shelf, n_fft)[: len(y)]
    # compressor on a smoothed RMS envelope
    k = max(1, rate // 100)
    env = torch.sqrt(
        torch.nn.functional.avg_pool1d(
            (y**2)[None, None], k, 1, k // 2, count_include_pad=False
        )[0, 0][: len(y)]
    )
    level = 20 * torch.log10(env / (y.pow(2).mean().sqrt() + 1e-12) + 1e-9)
    over = (level - (threshold_db - level_db)).clamp(min=0)  # dB above threshold
    gain_db = -over * (1 - 1 / ratio)
    att, rel = math.exp(-1 / (0.005 * rate)), math.exp(-1 / (0.060 * rate))
    g, prev = [], 0.0
    for v in gain_db.tolist():  # one-pole smoother, plain floats (fast)
        a = att if v < prev else rel
        prev = a * prev + (1 - a) * v
        g.append(prev)
    g = torch.tensor(g, dtype=y.dtype, device=y.device)
    y = y * 10 ** (g / 20)
    return y * (10 ** (level_db / 20) / (y.pow(2).mean().sqrt() + 1e-12))
