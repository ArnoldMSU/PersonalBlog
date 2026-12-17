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


def _pitch(frames, rate, fmin=60.0, fmax=400.0, fractional=False):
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
    v = torch.where(r[:, 0] > 0, v, 0.0)
    if not fractional:
        return lag.to(frames.dtype), v
    a, b, c = (r.gather(1, (lag + d)[:, None])[:, 0] for d in (-1, 0, 1))
    den = a - 2 * b + c
    shift = torch.where(den.abs() > 1e-12, 0.5 * (a - c) / den, 0.0).clamp(-0.5, 0.5)
    return lag.to(frames.dtype) + shift, v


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
    # region: postfilter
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
    # endregion
    return out


def _one_pole(x, up: float, down: float) -> torch.Tensor:
    """Smooth x with one coefficient when it rises and another when it falls."""
    out, prev = [], float(x[0])
    for v in x.tolist():  # plain floats: fast enough for a few seconds of audio
        a = up if v > prev else down
        prev = a * prev + (1 - a) * v
        out.append(prev)
    return torch.tensor(out, dtype=x.dtype, device=x.device)


def edge_smooth(y, rate: int, frames: int = 2, sigma_db: float = 4.0) -> torch.Tensor:
    """Edge-preserving smoothing of the spectrogram, like a bilateral filter on an
    image: each |S| cell is averaged with its neighbours in time (±`frames`) and
    frequency (±1 bin), weighted by how close their levels are (Gaussian, `sigma_db`).
    Small flickers (codec grain) are averaged away; big steps (onsets, formant
    edges) have no close neighbours across them and stay sharp. Phase is kept."""
    n_fft = 2 ** round(math.log2(0.032 * rate))
    hop = n_fft // 4
    w = dsp.hann(n_fft).to(y.device)
    S = torch.stft(y, n_fft, hop, n_fft, w, return_complex=True)  # (bins, frames)
    L = 20 * torch.log10(S.abs() + 1e-9)
    pad = torch.nn.functional.pad(L[None, None], (frames, frames, 1, 1), mode="replicate")
    num, den = torch.zeros_like(L), torch.zeros_like(L)
    nb, nt = L.shape
    for df in (-1, 0, 1):
        for dt in range(-frames, frames + 1):
            near = pad[0, 0, 1 + df : 1 + df + nb, frames + dt : frames + dt + nt]
            close = torch.exp(-0.5 * ((near - L) / sigma_db) ** 2)
            wgt = close * math.exp(-0.5 * (dt / frames) ** 2)
            num += wgt * near
            den += wgt
    S = S * 10 ** ((num / den - L) / 20)
    return torch.istft(S, n_fft, hop, n_fft, w, length=len(y))


def dehiss(y, rate: int, cut: float = 2000.0, depth: float = 0.6) -> torch.Tensor:
    """Codec grain above `cut` in voiced speech: deepen the valleys between
    harmonics. In every frame each bin is divided by the local mean over about one
    harmonic spacing (7 bins, 32 ms frames) and raised to `depth` x voicing, never
    above 0 dB and never below -12 dB. Harmonic peaks stay, the noise between them
    drops; unvoiced frames (fricatives) are left alone."""
    n_fft = 2 ** round(math.log2(0.032 * rate))
    hop = n_fft // 4
    w = dsp.hann(n_fft).to(y.device)
    S = torch.stft(y, n_fft, hop, n_fft, w, return_complex=True)  # (bins, frames)
    frames = torch.nn.functional.pad(y, (n_fft // 2, n_fft // 2)).unfold(0, n_fft, hop)
    _, v = _pitch(frames[: S.shape[1]] * w, rate)
    v = (v - 0.3).clamp(min=0) / 0.7  # voicing 0..1
    m = S.abs()
    local = torch.nn.functional.avg_pool1d(m.T[:, None], 7, 1, 3, count_include_pad=False)
    ratio = (m / (local[:, 0].T + 1e-12)).clamp(max=1.0)
    f = torch.fft.rfftfreq(n_fft, 1 / rate).to(y.device)
    above = torch.sigmoid((f - cut) / 200.0)[:, None]
    g = (ratio ** (depth * v[None, :] * above)).clamp(min=10 ** (-12 / 20))
    return torch.istft(S * g, n_fft, hop, n_fft, w, length=len(y))


def harmonize(
    y, rate: int, cut: float = 2500.0, floor_db: float = -15.0, power: float = 2.0
) -> torch.Tensor:
    """Codec hiss in vowels: above `cut` the coder fills bins it had no bits for with
    flat noise, which the ear hears as "sss" under a vowel. In voiced frames this shapes
    that region into the frame's harmonics: a comb ((1 + cos 2πfT/fs) / 2)^power at
    the pitch period T (fractional, from the autocorrelation peak), never below
    `floor_db`, applied in proportion to the voicing. Fricatives are unvoiced and pass
    unchanged. 64 ms frames, so neighbouring harmonics are several bins apart."""
    n_fft = 2 ** round(math.log2(0.064 * rate))
    hop = n_fft // 4
    w = dsp.hann(n_fft).to(y.device)
    S = torch.stft(y, n_fft, hop, n_fft, w, return_complex=True)  # (bins, frames)
    frames = torch.nn.functional.pad(y, (n_fft // 2, n_fft // 2)).unfold(0, n_fft, hop)
    lag, v = _pitch(frames[: S.shape[1]] * w, rate, fractional=True)
    v = ((v - 0.4) / 0.4).clamp(0, 1)  # voicing 0..1
    f = torch.fft.rfftfreq(n_fft, 1 / rate).to(y.device)
    comb = ((1 + torch.cos(2 * math.pi * f[:, None] * lag[None, :] / rate)) / 2) ** power
    comb = comb.clamp(min=10 ** (floor_db / 20))
    above = torch.sigmoid((f - cut) / 200.0)[:, None]
    g = 1 - above * v[None, :] * (1 - comb)
    return torch.istft(S * g, n_fft, hop, n_fft, w, length=len(y))


def limit(y, rate: int, ceiling_db: float = -1.0, look_ms: float = 5.0) -> torch.Tensor:
    """Look-ahead peak limiter: the gain that keeps every peak under the ceiling is
    taken as the minimum over the next `look_ms`, ramped in over that time (fully
    down when the peak arrives) and released over 80 ms."""
    ceil = 10 ** (ceiling_db / 20)
    n = len(y)
    k = max(1, int(look_ms * rate / 1000))
    need = (ceil / (y.abs() + 1e-12)).clamp(max=1.0)
    need = torch.nn.functional.pad(need, (0, k), value=1.0)
    ahead = -torch.nn.functional.max_pool1d(-need[None, None], k + 1, 1)[0, 0][:n]
    ramp = torch.nn.functional.pad(ahead, (k, 0), value=1.0)
    ramp = torch.nn.functional.avg_pool1d(ramp[None, None], k + 1, 1)[0, 0][:n]
    g = _one_pole(ramp, math.exp(-1 / (0.080 * rate)), 0.0)
    return (y * g).clamp(-ceil, ceil)


def master(
    y,
    rate: int,
    level_db: float = -20.0,
    low_cut: float = 70.0,
    presence_db: float = 2.0,
    ratio: float = 2.0,
    threshold_db: float = -26.0,
    lowpass: float | None = None,
    smooth: bool = False,
    ceiling_db: float | None = None,
    dehiss_depth: float = 0.0,
    harmonic: bool = False,
) -> torch.Tensor:
    """Mastering for speech: a low cut, a gentle presence lift (a high shelf from
    2 kHz), a soft compressor (RMS over 10 ms, attack 5 ms, release 60 ms) and the
    level set to `level_db` RMS (dB of full scale). Optional:
    `smooth` = edge-preserving spectrogram smoothing first, `lowpass` = a very light
    2nd-order roll-off with its -3 dB point at that fraction of Nyquist, `ceiling_db`
    = a look-ahead peak limiter at the end, so loud compressed speech never
    overloads, `dehiss_depth` = deeper valleys between harmonics above 2 kHz,
    `harmonic` = the noise above 2.5 kHz in vowels shaped into harmonics."""
    y = tensor(y)
    if smooth:
        y = edge_smooth(y, rate)
    if dehiss_depth:
        y = dehiss(y, rate, depth=dehiss_depth)
    if harmonic:
        y = harmonize(y, rate)
    n_fft = 2 ** math.ceil(math.log2(len(y) + 1))
    f = torch.fft.rfftfreq(n_fft, 1 / rate).to(y.device)
    cut = 1 / torch.sqrt(1 + (low_cut / (f + 1e-9)) ** 4)  # 2nd-order high-pass
    shelf = 10 ** (presence_db / 20 * torch.sigmoid((f - 2000.0) / 400.0))
    lp = 1.0
    if lowpass:
        lp = 1 / torch.sqrt(1 + (f / (lowpass * rate / 2)) ** 4)
    y = torch.fft.irfft(torch.fft.rfft(y, n_fft) * cut * shelf * lp, n_fft)[: len(y)]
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
    g = _one_pole(gain_db, rel, att)  # gain falls fast (attack), rises slowly
    y = y * 10 ** (g / 20)
    y = y * (10 ** (level_db / 20) / (y.pow(2).mean().sqrt() + 1e-12))
    return limit(y, rate, ceiling_db) if ceiling_db is not None else y
