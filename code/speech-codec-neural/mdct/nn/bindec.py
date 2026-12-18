"""Per-bin conv decoder: a small conv net along the frequency axis of each MDCT frame.

Inputs per 20 ms frame, every one kept at full resolution (N = 320 bins) and stacked as
channels: the sent pulses' flat spectrum V_p, log envelope, the DSP estimate, the bitrate, the
previous output frame and a memory of past output spectra averaged over 12 learned time scales.
Bins are folded 4 -> 1 (N/4 positions, 4x the channels). Then K refinement blocks: each block
predicts a correction of the flat excitation V, the corrected V goes back into the next block.
The recurrence is only through the previous output and the spectral memory (no RNN cell), so
one frame is one conv pass and streaming is exact.

    V_0 = V_p,  V_k = V_{k-1} + D2L(conv_k(h_{k-1})),   X = g E V_K   (k = 1..K)

All spectra going into the net are divided by the frame gain g (level-invariant) and
compressed with sign(x) log(1 + |x|).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Mastering, PostNet, imdct_ola, mdct_mats


def _l2d(x, b=4):
    """(B, C, L) -> (B, b·C, L/b): b neighbouring bins become channels."""
    B, C, L = x.shape
    return x.reshape(B, C, L // b, b).permute(0, 3, 1, 2).reshape(B, b * C, L // b)


def _d2l(x, b=4):
    """Inverse of _l2d."""
    B, C, L = x.shape
    return x.reshape(B, b, C // b, L).permute(0, 2, 3, 1).reshape(B, C // b, L * b)


def _c(x):
    return torch.sign(x) * torch.log1p(x.abs())


class _ConvBlock(nn.Module):
    """conv k7 -> ReLU -> conv k3 -> ReLU -> conv k1, residual (replicate padding)."""

    def __init__(self, ch, inner):
        super().__init__()
        self.a = nn.Conv1d(ch, inner, 7, padding=3, padding_mode="replicate")
        self.b = nn.Conv1d(inner, inner, 3, padding=1, padding_mode="replicate")
        self.c = nn.Conv1d(inner, ch, 1)

    def forward(self, x):
        return x + self.c(F.relu(self.b(F.relu(self.a(x)))))


class BinConvDecoder(nn.Module):
    """API-compatible with ExcitationNet: forward(feats, detach_feedback) -> (V, waveform),
    where V is (blocks, B, T, N) for deep supervision; init_state / step for streaming."""

    def __init__(self, n=320, ch=64, inner=128, blocks=5, decays=12, mastering=True,
                 postnet=True, noise=False, noise_synth=False):
        super().__init__()
        self.n, self.K, self.D, self.noise = n, blocks, decays, noise
        c_in = 5 + decays + int(noise)             # V_p, logE, DSP est., kbps, prev X, EMA (+ z)
        self.c_in = c_in
        self.gate = nn.Sequential(nn.Conv1d(4 * c_in, 32, 7, padding=3, padding_mode="replicate"),
                                  nn.ReLU(), nn.Conv1d(32, 4 * c_in, 3, padding=1))
        self.conv_in = nn.Conv1d(4 * c_in, ch, 5, padding=2, padding_mode="replicate")
        self.blocks = nn.ModuleList(_ConvBlock(ch, inner) for _ in range(blocks))
        self.synth = nn.ModuleList(nn.Conv1d(ch, 4, 3, padding=1) for _ in range(blocks))
        self.short = nn.ModuleList(nn.Conv1d(ch + 4, ch, 3, padding=1) for _ in range(blocks))
        for s in self.synth:                       # every block starts as "no correction"
            nn.init.zeros_(s.weight); nn.init.zeros_(s.bias)
        d = torch.linspace(0.6, 0.999, decays)     # EMA weights of the newest frame: 1 - d
        self.decay_logit = nn.Parameter(torch.log(d / (1 - d)))
        self.master = Mastering(ch * n // 4, n) if mastering else None
        if self.master is not None:                # EQ driven by the pooled last block
            self.master.eq = nn.Linear(ch, self.master.eq.out_features)
            nn.init.zeros_(self.master.eq.weight); nn.init.zeros_(self.master.eq.bias)
        self.post = PostNet() if postnet else None
        self.noise_synth = noise_synth
        if noise_synth:   # explicit noise in the synthesis: V + sigma * z, sigma >= 0 per bin
            self.noise_head = nn.Conv1d(ch, 4, 3, padding=1)   # frame-dependent part (voicing)
            nn.init.zeros_(self.noise_head.weight); nn.init.zeros_(self.noise_head.bias)
            # starting level per bin: 0.002 at DC rising to 0.03 at Nyquist. The flat
            # excitation's RMS is ~0.11, so that is -35 dB at the bottom, -11 dB at the top:
            # a little noise, more at high frequencies; training then sets it per frame
            s0 = 0.002 * (0.03 / 0.002) ** torch.linspace(0, 1, n)
            self.noise_bias = nn.Parameter(torch.log(torch.expm1(s0)))
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)

    # ------------------------------------------------------------------ one frame
    def split(self, feats):
        n = self.n
        logE, p, logg, kb = feats.split([n, 2 * n, 1, 1], -1)
        return logE + logg, p

    def frame(self, feat, x_prev, ema):
        """feat (B, 3N+2); x_prev (B, N) and ema (B, D, N) in units of the frame gain."""
        n = self.n
        logE, p, logg, kb = feat.split([n, 2 * n, 1, 1], -1)
        g = torch.exp(logg)
        E = torch.exp(logE)
        Vp = p @ self.B.T
        chans = [Vp, logE, _c(E * Vp), kb.expand(-1, n), _c(x_prev / g)]
        x = torch.cat([torch.stack(chans, 1), _c(ema / g[:, :, None])], 1)   # (B, c_in, N)
        if self.noise:   # white noise per bin in the flat domain: texture for fricatives
            x = torch.cat([x, torch.randn_like(Vp)[:, None]], 1)
        x = _l2d(x)
        x = x * torch.sigmoid(self.gate(x))
        h = self.conv_in(x)
        V, Vs = Vp, []
        for blk, syn, sh in zip(self.blocks, self.synth, self.short):
            h = blk(h)
            V = V + _d2l(syn(h))[:, 0]
            Vs.append(V)
            h = sh(torch.cat([h, _l2d(_c(V)[:, None])], 1))
        if self.noise_synth:
            sigma = F.softplus(_d2l(self.noise_head(h))[:, 0] + self.noise_bias)
            X = g * E * (V + sigma * torch.randn_like(V))
        else:
            X = g * E * V
        if self.master is not None:
            X = self.master.spectral(X, h.mean(-1))
        return torch.stack(Vs), X

    def _update(self, X, x_prev, ema, detach):
        a = 1 - torch.sigmoid(self.decay_logit)[None, :, None]      # weight of the new frame
        ema = a * X[:, None] + (1 - a) * ema
        if detach:
            return X.detach(), ema.detach()
        return X, ema

    def load_expanding(self, sd):
        """Load a checkpoint made without the noise channel: the new input channel starts
        with zero weights (the network ignores it until training gives it a use)."""
        own = self.state_dict()
        sd = {**{k: v for k, v in own.items() if k.startswith("noise_")}, **sd}   # new head
        c_new, c_old = self.c_in, self.c_in - 1
        old_idx = torch.tensor([b * c_new + c for b in range(4) for c in range(c_old)])
        for k, v in sd.items():
            if k not in own or own[k].shape == v.shape:
                continue
            w = torch.zeros_like(own[k])
            if k in ("gate.0.weight", "conv_in.weight"):       # input channels
                w[:, old_idx] = v
            elif k == "gate.2.weight":                         # output channels
                w[old_idx] = v
            elif k == "gate.2.bias":
                w[old_idx] = v
            else:
                raise ValueError(f"cannot expand {k}: {tuple(v.shape)} -> {tuple(w.shape)}")
            sd = {**sd, k: w}
        self.load_state_dict(sd)

    # ------------------------------------------------------------------ segment
    def forward(self, feats, detach_feedback=False):
        Bsz, T, _ = feats.shape
        x_prev = feats.new_zeros(Bsz, self.n)
        ema = feats.new_zeros(Bsz, self.D, self.n)
        Vs, Xs = [], []
        for t in range(T):
            V, X = self.frame(feats[:, t], x_prev, ema)
            Vs.append(V); Xs.append(X)
            x_prev, ema = self._update(X, x_prev, ema, detach_feedback is True)
        V = torch.stack(Vs, 2)                                        # (K, B, T, N)
        X = torch.stack(Xs, 1)
        return V, self.waveform(imdct_ola(X, self.win, self.C))

    def waveform(self, y):
        if self.post is not None:
            y = self.post(y)
        return self.master.waveform(y) if self.master is not None else y

    # ------------------------------------------------------------------ streaming
    def init_state(self, B=1, device="cpu"):
        return {"x": torch.zeros(B, self.n, device=device),
                "ema": torch.zeros(B, self.D, self.n, device=device)}

    @torch.no_grad()
    def step(self, feat, state):
        _, X = self.frame(feat[:, 0], state["x"], state["ema"])
        x, ema = self._update(X, state["x"], state["ema"], True)
        state["x"].copy_(x); state["ema"].copy_(ema)
        return X[:, None]
