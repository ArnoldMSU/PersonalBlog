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


class _PastAttention(nn.Module):
    """Causal attention of the current frame over the last `ctx` frames. Each frame is one
    token (its first hidden layer pooled over bins); the result modulates that layer (FiLM).
    The FiLM output starts at zero, so a checkpoint without it decodes exactly as before."""

    def __init__(self, ch, d=256, layers=2, heads=4, ctx=32):
        super().__init__()
        self.d, self.h, self.ctx = d, heads, ctx
        self.tok = nn.Linear(2 * ch, d)
        self.pos = nn.Parameter(torch.zeros(ctx + 1, d))          # age of each cached token
        self.ln1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.ln2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                 for _ in range(layers))
        self.film = nn.Linear(d, 2 * ch)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, h, cache):
        """h (B, ch, L); cache: list of per-layer (B, ctx, d) inputs of past frames.
        Returns modulated h and the new cache (current frame appended, oldest dropped)."""
        x = self.tok(torch.cat([h.mean(-1), h.amax(-1)], 1))          # (B, d)
        new = []
        for i, (ln1, qkv, o, ln2, mlp) in enumerate(zip(self.ln1, self.qkv, self.o, self.ln2, self.mlp)):
            # fixed-size cache, zeros before the first frame (same in training and streaming,
            # so a streaming step has fixed shapes and can be a CUDA Graph)
            past = cache[i] if cache else x.new_zeros(x.shape[0], self.ctx, self.d)
            seq = torch.cat([past, x[:, None]], 1)                         # oldest .. current
            new.append(seq[:, 1:])
            z = ln1(seq + self.pos)
            q, k, v = qkv(z).chunk(3, -1)
            B, T, _ = k.shape
            q = q[:, -1:].reshape(B, 1, self.h, -1).transpose(1, 2)
            k = k.reshape(B, T, self.h, -1).transpose(1, 2)
            v = v.reshape(B, T, self.h, -1).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, self.d)
            x = x + o(a)
            x = x + mlp(ln2(x))
        g, b = self.film(x).chunk(2, -1)
        return h * (1 + g[:, :, None]) + b[:, :, None], new


class _GRUMemory(nn.Module):
    """Recurrent memory carried across frames, in one of two shapes:
    "vec":  the frame's first hidden layer pooled over bins -> stacked GRU cells (hidden H)
            -> per-channel FiLM and a per-position gain on that layer;
    "conv": a convolutional GRU along the bins: the state keeps one vector per position
            (B, H, L), so the memory has the same frequency detail as the decoder.
    Outputs start at zero, so a checkpoint without the memory decodes exactly as before."""

    def __init__(self, ch, L, kind="vec", H=512, layers=2):
        super().__init__()
        self.kind, self.H, self.nl, self.L = kind, H, layers, L
        if kind == "vec":
            self.tok = nn.Linear(2 * ch, H)
            self.cells = nn.ModuleList(nn.GRUCell(H, H) for _ in range(layers))
            self.film = nn.Linear(H, 2 * ch)
            self.pos = nn.Linear(H, L)
            for m in (self.film, self.pos):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        elif kind == "conv":
            self.zr = nn.ModuleList(nn.Conv1d((ch if i == 0 else H) + H, 2 * H, 3, padding=1)
                                    for i in range(layers))
            self.cand = nn.ModuleList(nn.Conv1d((ch if i == 0 else H) + H, H, 3, padding=1)
                                      for i in range(layers))
            self.out = nn.Conv1d(H, ch, 1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        else:
            raise ValueError(kind)

    def init_state(self, B, device):
        shape = (B, self.H) if self.kind == "vec" else (B, self.H, self.L)
        return [torch.zeros(*shape, device=device) for _ in range(self.nl)]

    def forward(self, h, state):
        if state is None:
            state = self.init_state(h.shape[0], h.device)
        new = []
        if self.kind == "vec":
            x = self.tok(torch.cat([h.mean(-1), h.amax(-1)], 1))
            for cell, s in zip(self.cells, state):
                x = cell(x, s)
                new.append(x)
            g, b = self.film(x).chunk(2, -1)
            h = h * (1 + g[:, :, None]) + b[:, :, None] + self.pos(x)[:, None, :]
        else:
            x = h
            for zr, cand, s in zip(self.zr, self.cand, state):
                z, r = torch.sigmoid(zr(torch.cat([x, s], 1))).chunk(2, 1)
                s = (1 - z) * s + z * torch.tanh(cand(torch.cat([x, r * s], 1)))
                new.append(s)
                x = s
            h = h + self.out(x)
        return h, new


class BinConvDecoder(nn.Module):
    """API-compatible with ExcitationNet: forward(feats, detach_feedback) -> (V, waveform),
    where V is (blocks, B, T, N) for deep supervision; init_state / step for streaming."""

    def __init__(self, n=320, ch=64, inner=128, blocks=5, decays=12, mastering=True,
                 postnet=True, noise=False, noise_synth=False, attn="", gru=""):
        super().__init__()
        self.n, self.K, self.D, self.noise = n, blocks, decays, noise
        c_in = 5 + decays + int(noise)             # V_p, logE, DSP est., kbps, prev X, EMA (+ z)
        self.c_in = c_in
        self.gate = nn.Sequential(nn.Conv1d(4 * c_in, 32, 7, padding=3, padding_mode="replicate"),
                                  nn.ReLU(), nn.Conv1d(32, 4 * c_in, 3, padding=1))
        self.conv_in = nn.Conv1d(4 * c_in, ch, 5, padding=2, padding_mode="replicate")
        self.attn_cfg = attn
        self.attn = None
        if attn:   # "ctx,d,layers,heads": causal attention over past frames
            c, d, nl, nh = (int(v) for v in attn.split(","))
            self.attn = _PastAttention(ch, d, nl, nh, c)
        self.gru_cfg = gru
        self.gru = None
        if gru:   # "vec,H,layers" or "conv,H,layers": recurrent memory across frames
            kind, H, nl = gru.split(",")
            self.gru = _GRUMemory(ch, n // 4, kind, int(H), int(nl))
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

    def frame(self, feat, x_prev, ema, cache=None):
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
        mem = self.attn is not None or self.gru is not None
        if mem:
            cache = dict(cache or {})
        if self.attn is not None:
            h, cache["attn"] = self.attn(h, cache.get("attn"))
        if self.gru is not None:
            h, cache["gru"] = self.gru(h, cache.get("gru"))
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
        if mem:
            return torch.stack(Vs), X, cache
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
        sd = {**{k: v for k, v in own.items() if k.startswith(("noise_", "attn.", "gru."))}, **sd}   # new parts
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
        Vs, Xs, cache = [], [], None
        for t in range(T):
            if self.attn is not None or self.gru is not None:
                V, X, cache = self.frame(feats[:, t], x_prev, ema, cache)
                if detach_feedback is True:
                    cache = {k: [c.detach() for c in v] for k, v in cache.items()}
            else:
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
        st = {"x": torch.zeros(B, self.n, device=device),
              "ema": torch.zeros(B, self.D, self.n, device=device)}
        if self.attn is not None:
            st["attn"] = [torch.zeros(B, self.attn.ctx, self.attn.d, device=device)
                          for _ in self.attn.qkv]
        if self.gru is not None:
            st["gru"] = self.gru.init_state(B, device)
        return st

    @torch.no_grad()
    def step(self, feat, state):
        if self.attn is not None or self.gru is not None:
            mem = {k: state[k] for k in ("attn", "gru") if k in state}
            _, X, cache = self.frame(feat[:, 0], state["x"], state["ema"], mem)
            for k in mem:                       # in place: fixed storage for CUDA Graphs
                for c_old, c_new in zip(state[k], cache[k]):
                    c_old.copy_(c_new)
        else:
            _, X = self.frame(feat[:, 0], state["x"], state["ema"])
        x, ema = self._update(X, state["x"], state["ema"], True)
        state["x"].copy_(x); state["ema"].copy_(ema)
        return X[:, None]
