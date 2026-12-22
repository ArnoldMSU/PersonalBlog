"""Streaming networks on top of the MDCT-domain LPC decoder.

    features (per 20 ms frame) -> backbone (causal, one frame at a time) -> excitation head
    -> X = g · E · U_hat -> mastering (EQ, compressor) -> inverse MDCT + overlap-add
    -> optional post-net (small causal conv net on the waveform) -> 64-tap FIR

Excitation: the coder sends pulses p on the 2N samples each frame was cut from (pitch train +
K single pulses). The network predicts a residual r in that same time domain: p_hat = p + r,
then V = B p_hat (B = MDCT of a windowed unit pulse) is the flat spectrum and X = g·E·V.
At 3 kbps p is only a pitch train and r is almost the whole excitation; at 8 kbps it corrects.

Backbones, both strictly streaming (fixed-size state, no look-ahead past the MDCT overlap):
    gru*          cuDNN GRU over frames
    transformer*  causal transformer, PyTorch SDPA (flash / memory-efficient kernels),
                  sliding window of W frames, RoPE. Streaming = a ring KV cache of W frames.

Two ways to run the same weights:
    forward(feats)          whole segment at once (training; torch.compile, static shapes)
    step(feat, state)       one frame, fixed-shape state updated in place -> CUDA Graphs
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N = 160  # bins per 20 ms frame at 8 kHz; 320 at 16 kHz, 480 at 24 kHz


# ----------------------------------------------------------------------------- MDCT
def mdct_mats(n=N, device=None):
    t = torch.arange(2 * n, dtype=torch.float32, device=device)
    k = torch.arange(n, dtype=torch.float32, device=device)
    win = torch.sin(math.pi * (t + 0.5) / (2 * n))
    C = math.sqrt(2 / n) * torch.cos(math.pi / n * (t[None] + 0.5 + n / 2) * (k[:, None] + 0.5))
    return win, C


def mdct(x, win, C):
    """(B, (T+1)·N) samples -> (B, T, N) bins, frames of 2N every N."""
    n = C.shape[0]
    return (x.unfold(-1, 2 * n, n) * win) @ C.T


def imdct_ola(X, win, C):
    """(B, T, N) bins -> (B, (T-1)·N) samples: the part where every sample got both of its
    overlapping frames (samples N .. T·N of the frames' span)."""
    B, T, n = X.shape
    fr = (X @ C) * win
    y = F.fold(fr.transpose(1, 2), (1, (T + 1) * n), (1, 2 * n), stride=(1, n))
    return y.reshape(B, -1)[:, n : T * n]


# ----------------------------------------------------------------------------- GRU
class GRUBackbone(nn.Module):
    def __init__(self, d=512, layers=2):
        super().__init__()
        self.d, self.layers = d, layers
        self.rnn = nn.GRU(d, d, layers, batch_first=True)

    def forward(self, h):
        return self.rnn(h)[0]

    def init_state(self, B, device):
        return {"h": torch.zeros(self.layers, B, self.d, device=device)}

    def step(self, h, state):
        y, hn = self.rnn(h, state["h"])
        state["h"].copy_(hn)
        return y

    # functional one-frame cell for training with output feedback (no in-place state)
    def cell_state(self, B, device):
        return (torch.zeros(self.layers, B, self.d, device=device),)

    def cell(self, x, st, t):
        y, hn = self.rnn(x, st[0])
        return y, (hn,)


# ----------------------------------------------------------------------------- transformer
def rope(x, pos, base=10000.0):
    """Rotary position embedding. x (..., T, dk), pos (T,) float."""
    dk = x.shape[-1]
    inv = base ** (-torch.arange(0, dk, 2, device=x.device, dtype=x.dtype) / dk)
    ang = pos[:, None] * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, window):
        super().__init__()
        self.h, self.dk, self.W = heads, d // heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T, device=x.device, dtype=x.dtype)
        q, k = rope(q, pos), rope(k, pos)
        if T <= self.W:   # window covers the whole segment: plain causal -> flash kernel
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            i = torch.arange(T, device=x.device)
            mask = (i[:, None] >= i[None]) & (i[:, None] - i[None] < self.W)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, T, d))

    def init_state(self, B, device):
        z = torch.zeros(B, self.h, self.W, self.dk, device=device)
        return {"k": z.clone(), "v": z.clone()}

    def step(self, x, state, t):
        """x (B, 1, d); t: frame index (0-dim long tensor). The ring cache keeps the last W
        keys/values; slot t mod W gets this frame. All shapes fixed -> CUDA-Graph friendly."""
        B, _, d = x.shape
        q, k, v = self.qkv(x).view(B, 1, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        pos = t.to(x.dtype).reshape(1)
        q, k = rope(q, pos), rope(k, pos)
        slot = (t % self.W).reshape(1)
        state["k"].index_copy_(2, slot, k)
        state["v"].index_copy_(2, slot, v)
        valid = torch.arange(self.W, device=x.device) <= t
        o = F.scaled_dot_product_attention(q, state["k"], state["v"], attn_mask=valid[None, None, None])
        return self.out(o.transpose(1, 2).reshape(B, 1, d))


def _cell_attention(a, x, k_c, v_c, t):
    """One frame through attention `a` with a fixed-size cache of the last W frames, shifted
    (not in place) so autograd can go through it. Slot W-1 is the newest frame."""
    B, _, d = x.shape
    q, k, v = a.qkv(x).view(B, 1, 3, a.h, a.dk).permute(2, 0, 3, 1, 4)
    pos = t.to(x.dtype).reshape(1)
    q, k = rope(q, pos), rope(k, pos)
    k_c, v_c = torch.cat([k_c[:, :, 1:], k], 2), torch.cat([v_c[:, :, 1:], v], 2)
    valid = torch.arange(a.W, device=x.device) >= a.W - 1 - t
    o = F.scaled_dot_product_attention(q, k_c, v_c, attn_mask=valid[None, None, None])
    return a.out(o.transpose(1, 2).reshape(B, 1, d)), k_c, v_c


class TransformerBackbone(nn.Module):
    def __init__(self, d=256, layers=6, heads=4, window=64):
        super().__init__()
        self.att = nn.ModuleList(Attention(d, heads, window) for _ in range(layers))
        self.ffn = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(layers)
        )
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))

    def forward(self, h):
        for a, f, n1, n2 in zip(self.att, self.ffn, self.n1, self.n2):
            h = h + a(n1(h))
            h = h + f(n2(h))
        return h

    def init_state(self, B, device):
        s = {f"{i}{k}": v for i, a in enumerate(self.att) for k, v in a.init_state(B, device).items()}
        s["t"] = torch.zeros((), dtype=torch.long, device=device)
        return s

    def step(self, h, state):
        t = state["t"]
        for i, (a, f, n1, n2) in enumerate(zip(self.att, self.ffn, self.n1, self.n2)):
            kv = {"k": state[f"{i}k"], "v": state[f"{i}v"]}
            h = h + a.step(n1(h), kv, t)
            h = h + f(n2(h))
        state["t"].add_(1)
        return h

    def cell_state(self, B, device):
        return tuple(torch.zeros(B, a.h, a.W, a.dk, device=device)
                     for a in self.att for _ in range(2))

    def cell(self, h, st, t):
        new = []
        for i, (a, f, n1, n2) in enumerate(zip(self.att, self.ffn, self.n1, self.n2)):
            o, k_c, v_c = _cell_attention(a, n1(h), st[2 * i], st[2 * i + 1], t)
            new += [k_c, v_c]
            h = h + o
            h = h + f(n2(h))
        return h, tuple(new)


# ----------------------------------------------------------------------------- mastering
class Mastering(nn.Module):
    """Learned "mastering": simple, readable transforms, all identity at init.

    1. EQ: per-frame smooth gain curve exp(B c_t), B = 16 cosine shapes, c_t from the backbone.
    2. Compressor: soft-knee gain on the frame level, learned threshold and ratio.
    3. Room / anti-sparseness: one causal 64-tap FIR on the waveform.
    """

    def __init__(self, d, n=N, shapes=16, taps=64):
        super().__init__()
        f = (torch.arange(n) + 0.5) / n
        self.register_buffer("basis", torch.stack([torch.cos(math.pi * j * f) for j in range(shapes)], 1))
        self.eq = nn.Linear(d, shapes)
        nn.init.zeros_(self.eq.weight); nn.init.zeros_(self.eq.bias)
        self.thresh = nn.Parameter(torch.tensor(-2.0))
        self.log_ratio = nn.Parameter(torch.tensor(0.0))   # gain exponent 1 - 1/ratio, ratio 1 at init
        fir = torch.zeros(taps); fir[0] = 1.0
        self.fir = nn.Parameter(fir)

    def spectral(self, X, h):
        X = X * torch.exp(self.eq(h) @ self.basis.T)
        lvl = 0.5 * torch.log(X.pow(2).mean(-1, keepdim=True) + 1e-8)
        over = F.softplus(lvl - self.thresh)
        return X * torch.exp(-over * (1 - torch.exp(-self.log_ratio)))

    def waveform(self, y):
        k = self.fir.flip(0)[None, None]
        return F.conv1d(F.pad(y[:, None], (len(self.fir) - 1, 0)), k)[:, 0]


class PostNet(nn.Module):
    """Optional waveform post-net: causal dilated convs, residual, zero-init output (starts
    as identity). Receptive field 127 samples (8 ms at 16 kHz), no look-ahead."""

    def __init__(self, ch=64, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(1, ch, 1)
        self.convs = nn.ModuleList(nn.Conv1d(ch, ch, 3, dilation=d) for d in dilations)
        self.out = nn.Conv1d(ch, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.pads = [2 * d for d in dilations]

    def forward(self, y):
        h = self.inp(y[:, None])
        for c, p in zip(self.convs, self.pads):
            h = h + F.gelu(c(F.pad(h, (p, 0))))
        return y + self.out(h)[:, 0]

    def init_cache(self, B, device):
        ch = self.inp.out_channels
        return [torch.zeros(B, ch, p, device=device) for p in self.pads]

    def stream(self, y, cache):
        """Same as forward on a block of samples, with each layer's past kept in `cache`."""
        h = self.inp(y[:, None])
        for c, p, mem in zip(self.convs, self.pads, cache):
            buf = torch.cat([mem, h], 2)
            mem.copy_(buf[:, :, -p:])
            h = h + F.gelu(c(buf))
        return y + self.out(h)[:, 0]


# ----------------------------------------------------------------------------- full model
# Start large (~15 M params at 16 kHz, ~22x the 2023 decoder's 0.68 M) and prune later;
# "-S" (~6.6 M) is the size we expect to prune down to.
SIZES = {
    "gru": dict(d=992, layers=2),
    "gru-S": dict(d=640, layers=2),
    "gru-XS": dict(d=512, layers=2),
    "gru-L": dict(d=1024, layers=3),
    "transformer": dict(d=384, layers=8, heads=6, window=64),
    "transformer-S": dict(d=288, layers=6, heads=4, window=64),
    "transformer-L": dict(d=512, layers=10, heads=8, window=64),
}


class ConvHead(nn.Module):
    """Frame vector -> the 2N-sample excitation residual through upsampling convs, with the
    sent pulses as an extra input channel at full resolution (the net shapes the excitation
    around each pulse, as an LPCNet-style excitation model does, but a frame at a time)."""

    def __init__(self, d, n2, ch=128, start=16, ups=(5, 8)):
        super().__init__()
        assert start * math.prod(ups) == n2
        self.ch, self.start = ch, start
        self.lin = nn.Linear(d, ch * start)
        self.ups = ups
        self.blocks = nn.ModuleList()
        c = ch
        for u in ups:
            self.blocks.append(nn.ModuleList([nn.Conv1d(c, c // 2, 7, padding=3),
                                              nn.Conv1d(c // 2, c // 2, 7, padding=3)]))
            c //= 2
        self.inp_p = nn.Conv1d(1, c, 7, padding=3)
        self.mix = nn.Conv1d(c, c, 7, padding=3)
        self.out = nn.Conv1d(c, 1, 7, padding=3)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, h, p):
        B, T, _ = h.shape
        x = self.lin(h).reshape(B * T, self.ch, self.start)
        for u, (c1, c2) in zip(self.ups, self.blocks):
            x = F.interpolate(x, scale_factor=u, mode="nearest")
            x = F.gelu(c1(x))
            x = x + F.gelu(c2(x))
        x = x + self.inp_p(p.reshape(B * T, 1, -1))
        x = x + F.gelu(self.mix(x))
        return self.out(x).reshape(B, T, -1)


class ExcitationNet(nn.Module):
    """feedback=True: the previous frame's predicted flat excitation V_hat (n bins) goes back
    in as an input (as in the 2023 codec). Training then runs frame by frame (`cell`);
    detach_feedback=True cuts the gradient through that loop (pretraining), as the 2023
    code did, and False is full backprop through the rollout."""

    def __init__(self, arch="gru", mastering=True, n=N, postnet=False, feedback=False,
                 head="linear"):
        super().__init__()
        cfg = SIZES[arch]
        d = cfg["d"]
        self.n = n
        # features: log E (n) | pulses p (2n) | log g (1) | kbps/8 (1)
        self.inp = nn.Sequential(nn.Linear(3 * n + 2, d), nn.GELU(), nn.Linear(d, d))
        self.body = GRUBackbone(**cfg) if arch.startswith("gru") else TransformerBackbone(**cfg)
        # feedback input is log-compressed and normalized, so a loud frame can't drive the
        # loop to blow up; zero-init output: starts as no feedback
        self.fb = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, d)) if feedback else None
        if feedback:
            nn.init.zeros_(self.fb[1].weight); nn.init.zeros_(self.fb[1].bias)
        if head == "conv":
            self.head = ConvHead(d, 2 * n)
        else:
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * n))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.head_kind = head
        self.master = Mastering(d, n) if mastering else None
        self.post = PostNet() if postnet else None
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)          # (n, 2n): pulse position -> MDCT bins

    def split(self, feats):
        """log(g·E) per bin (B, T, n) and the sent pulses (B, T, 2n)."""
        n = self.n
        logE, p, logg, _ = feats.split([n, 2 * n, 1, 1], -1)
        return logE + logg, p

    def excitation(self, feats, h):
        """Flat spectrum V (B, T, n) from pulses + predicted residual, and the bins X_hat."""
        logGE, p = self.split(feats)
        r = self.head(h, p) if self.head_kind == "conv" else self.head(h)
        V = (p + r) @ self.B.T                        # residual in the pulse (time) domain
        X = torch.exp(logGE) * V
        if self.master is not None:
            X = self.master.spectral(X, h)
        return V, X

    def waveform(self, y):
        if self.post is not None:
            y = self.post(y)
        return self.master.waveform(y) if self.master is not None else y

    def forward(self, feats, detach_feedback=False):
        """Whole segment: V_hat (for excitation pretraining) and the waveform."""
        if self.fb is None:
            V, X = self.excitation(feats, self.body(self.inp(feats)))
        else:
            V, X = self.rollout(feats, detach_feedback)
        return V, self.waveform(imdct_ola(X, self.win, self.C))

    def frame(self, e, feat, v_prev, st, t):
        """One frame with feedback: embedded features e (B,1,d), previous V_hat (B,1,n)."""
        h, st = self.body.cell(e + self.fb(_compress(v_prev)), st, t)
        V, X = self.excitation(feat, h)
        return V, X, st

    def rollout(self, feats, detach_feedback=False):
        """detach_feedback: True cuts the gradient through the fed-back excitation; a float
        in [0, 1] scales it (a gradual handover from detached to full backprop)."""
        B, T, _ = feats.shape
        e = self.inp(feats)                               # all frames at once
        st = self.body.cell_state(B, feats.device)
        v = torch.zeros(B, 1, self.n, device=feats.device, dtype=e.dtype)
        Vs, Xs = [], []
        for t in range(T):
            V, X, st = self.frame_fn(e[:, t : t + 1], feats[:, t : t + 1], v, st,
                                     torch.tensor(t, device=feats.device))
            Vs.append(V); Xs.append(X)
            if detach_feedback is True:
                v = V.detach()
            elif detach_feedback is False:
                v = V
            else:   # value of V, gradient scaled by (1 - detach_feedback)
                v = V.detach() + (1.0 - detach_feedback) * (V - V.detach())
        return torch.cat(Vs, 1), torch.cat(Xs, 1)

    @property
    def frame_fn(self):
        """The per-frame function; train.py may swap in a torch.compile'd version."""
        return getattr(self, "_frame_compiled", None) or self.frame

    # streaming: one frame in -> that frame's bins out (the caller overlap-adds)
    def init_state(self, B=1, device="cpu"):
        st = self.body.init_state(B, device)
        if self.fb is not None:
            st["v_prev"] = torch.zeros(B, 1, self.n, device=device)
        return st

    @torch.no_grad()
    def step(self, feat, state):
        e = self.inp(feat)
        if self.fb is not None:
            e = e + self.fb(_compress(state["v_prev"]))
        h = self.body.step(e, state)
        V, X = self.excitation(feat, h)
        if self.fb is not None:
            state["v_prev"].copy_(V)
        return X


def _compress(v):
    """sign(v) log(1 + |v|): bounded growth for the fed-back excitation."""
    return torch.sign(v) * torch.log1p(v.abs())


def dsp_decode(feats, win, C):
    """The DSP decoder on the same features: X = g·E·(B p), for reference."""
    n = C.shape[0]
    logE, p, logg, _ = feats.split([n, 2 * n, 1, 1], -1)
    return imdct_ola(torch.exp(logE + logg) * (p @ (C * win).T), win, C)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def build_from_checkpoint(ck):
    """The network a train.py checkpoint describes (either decoder family)."""
    if ck["arch"] == "waxdec":
        from .waxdec import BandSplitDecoder
        return BandSplitDecoder(ck["cfg"]["hop"], mastering=ck["mastering"],
                                postnet=ck.get("postnet", False))
    if ck["arch"] == "hybrid":
        from .hybrid import HybridDecoder
        ch, inner, nb = (int(v) for v in ck.get("bd_size", "160,320,6").split(","))
        h1, h2 = (int(v) for v in ck.get("lpcrnn", "1024,32").split(","))
        return HybridDecoder(ck["cfg"]["hop"], ch, inner, nb, h1, h2, mastering=ck["mastering"],
                             postnet=ck.get("postnet", False), noise=ck.get("noise_in", False),
                             noise_synth=ck.get("noise_synth", False))
    if ck["arch"] == "lpcrnn":
        from .lpcrnn import LPCRNNDecoder
        h1, h2 = (int(v) for v in ck.get("lpcrnn", "512,32").split(","))
        return LPCRNNDecoder(ck["cfg"]["hop"], h1=h1, h2=h2, mastering=ck["mastering"],
                             postnet=ck.get("postnet", False), conv=ck.get("lpcrnn_conv", ""),
                             noise=ck.get("lpcrnn_noise", ""))
    if ck["arch"] == "bindec":
        from .bindec import BinConvDecoder
        ch, inner, nb = (int(v) for v in ck.get("bd_size", "64,128,5").split(","))
        return BinConvDecoder(ck["cfg"]["hop"], ch=ch, inner=inner, blocks=nb, mastering=ck["mastering"],
                              noise=ck.get("noise_in", False),
                              noise_synth=ck.get("noise_synth", False),
                              attn=ck.get("attn", ""), gru=ck.get("gru", ""),
                              postnet=ck.get("postnet", False))
    return ExcitationNet(ck["arch"], ck["mastering"], ck["cfg"]["hop"], ck.get("postnet", False),
                         ck.get("feedback", False), ck.get("head", "linear"))
