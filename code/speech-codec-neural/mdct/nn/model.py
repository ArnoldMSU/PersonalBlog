"""Streaming networks on top of the MDCT-domain LPC decoder.

    features (per 20 ms frame) -> backbone (causal, one frame at a time) -> excitation head
    -> X = g · E · U_hat  -> mastering (EQ, compressor in the MDCT domain; short FIR after)
    -> inverse MDCT + overlap-add

The excitation head predicts the whitened bins U_hat = U_sent · m + R, where m marks the bins
that got bits and R is the predicted residual: a correction where bits were sent, the whole
excitation where they were not (those bins were noise in the DSP decoder).

Two backbones, both strictly streaming (state of fixed size, no look-ahead beyond the one
MDCT frame the DSP decoder already has):
    gru        2-layer GRU over frames
    retention  "recurrent transformer": multi-scale retention (RetNet). Trains in parallel
               like a transformer, runs as an RNN: S_t = γ S_{t-1} + k_t v_tᵀ, o_t = q_t S_t.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N = 160          # bins per 20 ms frame at 8 kHz; 320 at 16 kHz, 480 at 24 kHz


# ----------------------------------------------------------------------------- MDCT
def mdct_mats(n=N, device=None):
    t = torch.arange(2 * n, dtype=torch.float32, device=device)
    k = torch.arange(n, dtype=torch.float32, device=device)
    win = torch.sin(math.pi * (t + 0.5) / (2 * n))
    C = math.sqrt(2 / n) * torch.cos(math.pi / n * (t[None] + 0.5 + n / 2) * (k[:, None] + 0.5))
    return win, C


def imdct_ola(X, win, C):
    """(B, T, N) bins -> (B, (T-1)·N) samples: the part where every sample got both of
    its overlapping frames (global samples s·N .. (s+T-1)·N for frames s .. s+T-1)."""
    B, T, n = X.shape
    fr = (X @ C) * win                                     # (B, T, 2N)
    y = F.fold(fr.transpose(1, 2), (1, (T + 1) * n), (1, 2 * n), stride=(1, n))
    return y.reshape(B, -1)[:, n : T * n]


# ----------------------------------------------------------------------------- backbones
class GRUBackbone(nn.Module):
    def __init__(self, d=512, layers=2):
        super().__init__()
        self.rnn = nn.GRU(d, d, layers, batch_first=True)

    def forward(self, h, state=None):
        return self.rnn(h, state)


class Retention(nn.Module):
    """Multi-scale retention, one decay γ per head (RetNet, Sun et al. 2023)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.GroupNorm(heads, d)
        # γ from 1 - 2^-5 (≈ 0.6 s memory) to 1 - 2^-9 (≈ 10 s) at 50 frames/s
        self.register_buffer("gamma", 1 - 2.0 ** -torch.linspace(5, 9, heads))

    def forward(self, x, state=None):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        k = k / math.sqrt(self.dk)
        if state is None and T > 1:                        # parallel form (training)
            t = torch.arange(T, device=x.device, dtype=x.dtype)
            lg = torch.log(self.gamma)[:, None, None]
            D = torch.exp(lg * (t[:, None] - t[None])) * (t[:, None] >= t[None])
            o = (q @ k.transpose(-1, -2) * D) @ v             # (B, h, T, dk)
            S = (k * torch.exp(lg[..., 0] * (T - 1 - t))[..., None]).transpose(-1, -2) @ v
        else:                                              # recurrent form (streaming)
            S = state if state is not None else x.new_zeros(B, self.h, self.dk, self.dk)
            outs = []
            g = self.gamma[None, :, None, None]
            for i in range(T):
                S = g * S + k[:, :, i, :, None] * v[:, :, i, None, :]
                outs.append((q[:, :, i, None, :] @ S).squeeze(2))
            o = torch.stack(outs, 2)
        o = o.transpose(1, 2).reshape(B, T, d)
        o = self.norm(o.reshape(B * T, d)).reshape(B, T, d)   # per frame: causal
        return self.out(F.silu(self.gate(x)) * o), S


class RetentionBackbone(nn.Module):
    def __init__(self, d=256, layers=6, heads=4):
        super().__init__()
        self.ret = nn.ModuleList(Retention(d, heads) for _ in range(layers))
        self.ffn = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(layers)
        )
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))

    def forward(self, h, state=None):
        new = []
        for i, (r, f) in enumerate(zip(self.ret, self.ffn)):
            o, s = r(self.n1[i](h), None if state is None else state[i])
            h = h + o
            h = h + f(self.n2[i](h))
            new.append(s)
        return h, new


# ----------------------------------------------------------------------------- mastering
class Mastering(nn.Module):
    """Learned "mastering": three simple, readable transforms.

    1. EQ: per-frame smooth gain curve exp(B c_t) over the bins, B = 16 cosine shapes,
       c_t predicted from the backbone state (starts flat).
    2. Compressor: soft-knee gain on the frame level, threshold and ratio learned.
    3. Room / anti-sparseness: one causal 64-tap FIR on the waveform (starts as a delta).
    """

    def __init__(self, d, n=N, shapes=16, taps=64):
        super().__init__()
        f = (torch.arange(n) + 0.5) / n
        self.register_buffer("basis", torch.stack([torch.cos(math.pi * j * f) for j in range(shapes)], 1))
        self.eq = nn.Linear(d, shapes)
        nn.init.zeros_(self.eq.weight); nn.init.zeros_(self.eq.bias)
        self.thresh = nn.Parameter(torch.tensor(-2.0))     # log RMS of the knee
        self.log_ratio = nn.Parameter(torch.tensor(0.0))   # ratio = 1 + exp(.) - 1 -> starts at 1:1
        fir = torch.zeros(taps); fir[0] = 1.0
        self.fir = nn.Parameter(fir)

    def spectral(self, X, h):
        X = X * torch.exp(self.eq(h) @ self.basis.T)
        lvl = 0.5 * torch.log(X.pow(2).mean(-1, keepdim=True) + 1e-8)
        over = F.softplus(lvl - self.thresh)               # soft knee
        ratio = torch.exp(self.log_ratio)
        return X * torch.exp(-over * (1 - 1 / ratio))

    def waveform(self, y):
        k = self.fir.flip(0)[None, None]
        return F.conv1d(F.pad(y[:, None], (len(self.fir) - 1, 0)), k)[:, 0]


# ----------------------------------------------------------------------------- full model
SIZES = {
    "gru": dict(d=512, layers=2),
    "gru-M": dict(d=768, layers=2),
    "gru-L": dict(d=1024, layers=3),
    "retention": dict(d=256, layers=6, heads=4),
    "retention-M": dict(d=384, layers=8, heads=6),
    "retention-L": dict(d=512, layers=10, heads=8),
}


class ExcitationNet(nn.Module):
    def __init__(self, arch="gru", mastering=True, n=N, bands=1):
        super().__init__()
        cfg = SIZES[arch]
        d = cfg["d"]
        self.n, self.bands = n, bands
        self.inp = nn.Sequential(nn.Linear(3 * n + bands, d), nn.GELU(), nn.Linear(d, d))
        self.body = GRUBackbone(**cfg) if arch.startswith("gru") else RetentionBackbone(**cfg)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.master = Mastering(d, n) if mastering else None
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)

    def bins(self, feats, state=None):
        """feats (B, T, 481) -> MDCT bins X_hat (B, T, N), new state."""
        n = self.n
        logE, u, m, logg = feats.split([n, n, n, self.bands], -1)
        h, state = self.body(self.inp(feats), state)
        U = u * m + self.head(h)                          # residual excitation
        X = torch.exp(logE + logg.repeat_interleave(n // self.bands, -1)) * U
        if self.master is not None:
            X = self.master.spectral(X, h)
        return X, state

    def forward(self, feats):
        X, _ = self.bins(feats)
        y = imdct_ola(X, self.win, self.C)
        return self.master.waveform(y) if self.master is not None else y


def dsp_decode(feats, win, C, noise=0.3, seed=0, bands=1):
    """The DSP decoder on the same features (noise in the empty bins), for reference."""
    n = C.shape[0]
    logE, u, m, logg = feats.split([n, n, n, bands], -1)
    logg = logg.repeat_interleave(n // bands, -1)
    gen = torch.Generator(device=feats.device).manual_seed(seed)
    z = torch.randn(u.shape, generator=gen, device=feats.device) * noise
    return imdct_ola(torch.exp(logE + logg) * torch.where(m > 0, u, z), win, C)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
