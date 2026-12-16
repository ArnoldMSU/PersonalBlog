"""Classical half of the codec, batched in PyTorch (port of garch-speech-codec
`build_lpc_dct_codec`, branch wavelet_dct_codec_dev).

Per 40 ms frame (N=320 at 8 kHz, hop 300):
  energy  : frame peak, 6-bit codebook 0.4/k            (6 bit)
  envelope: |DCT| area-averaged into 20 bands, 4 x VQ     (32 bit)
  voicing : normalized autocorrelation > threshold       (1 bit)
  pulses  : ISPP, G interleaved groups x P pulses x (b + ceil(log2(N/G))) bit, voiced only
Unvoiced frames use Gaussian noise (0 bit).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dct as sdct

N_BANDS = 20


def dct_matrix(n):
    """Orthonormal DCT-II matrix Phi (X = Phi @ x)."""
    return torch.tensor(sdct(np.eye(n), norm='ortho', axis=0), dtype=torch.float32)


def frame_signal(x, n, hop):
    """x: (B, T) -> frames (B, F, n), zero-padded at the end."""
    T = x.shape[-1]
    nf = 1 + max(0, math.ceil((T - n) / hop))
    x = F.pad(x, (0, (nf - 1) * hop + n - T))
    return x.unfold(-1, n, hop)


def overlap_add(frames, hop):
    """Trapezoidal overlap-add as in the repo. frames (B, F, n) -> (B, T)."""
    B, nf, n = frames.shape
    ov = n - hop
    w = torch.linspace(0, 1, ov, device=frames.device)
    out = frames.clone()
    out[:, :-1, hop:] = frames[:, :-1, hop:] * (1 - w) + frames[:, 1:, :ov] * w
    return torch.cat([out[:, 0], out[:, 1:, ov:].reshape(B, -1)], dim=-1)


ENERGY_CB = 0.4 / torch.arange(1, 64, dtype=torch.float32)


def quantize_energy(peak):
    idx = (peak[..., None] - ENERGY_CB.to(peak.device)).abs().argmin(-1)
    return ENERGY_CB.to(peak.device)[idx], idx


def band_envelope(X):
    """X (..., N) -> (..., 20) mean |X| per band."""
    return X.abs().unflatten(-1, (N_BANDS, X.shape[-1] // N_BANDS)).mean(-1)


def upsample_envelope(e, n):
    return e.repeat_interleave(n // N_BANDS, dim=-1)


def voicing(frames, fs=8000, thr=0.45, fmin=50, fmax=400):
    f = frames - frames.mean(-1, keepdim=True)
    n = f.shape[-1]
    spec = torch.fft.rfft(f, 2 * n)
    ac = torch.fft.irfft(spec.abs() ** 2, 2 * n)[..., :n]
    ac = ac / (ac[..., :1] + 1e-9)
    lo, hi = fs // fmax, fs // fmin
    rms = f.pow(2).mean(-1).sqrt()
    return (ac[..., lo:hi + 1].amax(-1) > thr) & (rms > 1e-3)


class EnvelopeVQ(torch.nn.Module):
    """4 split codebooks (dim 5, 256 words) on log-envelope: 32 bit/frame."""

    def __init__(self, n_split=4, size=256):
        super().__init__()
        self.n_split = n_split
        self.register_buffer('codebooks', torch.zeros(n_split, size, N_BANDS // n_split))
        self.register_buffer('trained', torch.tensor(False))

    @torch.no_grad()
    def fit(self, envs, iters=30, seed=0):
        g = torch.Generator().manual_seed(seed)
        le = envs.clamp_min(1e-6).log().reshape(-1, self.n_split, N_BANDS // self.n_split)
        for c in range(self.n_split):
            d = le[:, c]
            cb = d[torch.randperm(len(d), generator=g)[: self.codebooks.shape[1]]].clone()
            for _ in range(iters):
                a = torch.cdist(d, cb).argmin(-1)
                s = torch.zeros_like(cb).index_add_(0, a, d)
                cnt = torch.bincount(a, minlength=len(cb)).clamp_min(1)[:, None]
                cb = torch.where(cnt > 1, s / cnt, cb)
            self.codebooks[c] = cb
        self.trained.fill_(True)

    def forward(self, e):
        if not bool(self.trained):
            return e, None
        shp = e.shape
        le = e.clamp_min(1e-6).log().reshape(-1, self.n_split, N_BANDS // self.n_split)
        idx = torch.stack([torch.cdist(le[:, c], self.codebooks[c]).argmin(-1) for c in range(self.n_split)], -1)
        q = torch.stack([self.codebooks[c][idx[:, c]] for c in range(self.n_split)], 1)
        return q.reshape(shp).exp(), idx.reshape(*shp[:-1], self.n_split)


def ispp_pulses(u, G, P, b):
    """Keep the P largest samples in each of G interleaved groups; b-bit amplitude.
    u: (M, N) excitation frames. Returns pulse train (M, N)."""
    M, N = u.shape
    u = u / (u.abs().amax(-1, keepdim=True) + 1e-8)
    grp = u.reshape(M, N // G, G).transpose(1, 2)            # (M, G, N/G): group g = u[g::G]
    top = grp.abs().topk(P, dim=-1).indices
    vals = grp.gather(-1, top)
    if b == 1:
        vals = torch.sign(vals)
    else:
        q = 2 ** (b - 1)
        vals = torch.clamp(torch.round(vals * q), -q, q - 1) / q
    out = torch.zeros_like(grp).scatter(-1, top, vals)
    return out.transpose(1, 2).reshape(M, N)


def pulse_bits(G, P, b, n):
    return G * P * (b + math.ceil(math.log2(n / G)))


class DCTLPCEncoder(torch.nn.Module):
    """Analysis + quantization. Returns the decoder-side parameters only
    (what the bitstream carries), plus the bit count."""

    def __init__(self, n=320, hop=300, fs=8000):
        super().__init__()
        self.n, self.hop, self.fs = n, hop, fs
        self.register_buffer('phi', dct_matrix(n))
        self.vq = EnvelopeVQ()

    def analyze(self, x):
        fr = frame_signal(x, self.n, self.hop)                 # (B, F, N)
        X = fr @ self.phi.T
        return fr, X

    @torch.no_grad()
    def forward(self, x, G=4, P=4, b=4, seed=None):
        fr, X = self.analyze(x)
        B, nf, n = fr.shape
        peak, _ = quantize_energy(fr.abs().amax(-1))
        env, _ = self.vq(band_envelope(X))
        E = upsample_envelope(env, n) + 1e-8
        u = (X / E) @ self.phi                                 # whitened excitation, time domain
        v = voicing(fr, self.fs)
        pulses = ispp_pulses(u.reshape(-1, n), G, P, b).reshape(B, nf, n)
        gen = torch.Generator(device=x.device)
        if seed is not None:
            gen.manual_seed(seed)
        noise = torch.randn(B, nf, n, generator=gen, device=x.device)
        exc = torch.where(v[..., None], pulses, noise)
        bits = (6 + 32 + 1) * nf + pulse_bits(G, P, b, n) * int(v.sum())
        return dict(env=env, E=E, peak=peak, voiced=v.float(), exc=exc, bits=bits, frames=fr)

    def dsp_decode(self, p):
        """Non-neural decoder: x_hat = Phi^T (E * Phi u), scaled to the coded peak."""
        y = (p['E'] * (p['exc'] @ self.phi.T)) @ self.phi
        y = y * (p['peak'] / (y.abs().amax(-1) + 1e-8))[..., None]
        return overlap_add(y, self.hop)
