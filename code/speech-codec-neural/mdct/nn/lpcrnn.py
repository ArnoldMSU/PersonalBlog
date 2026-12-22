"""LPCNet-style recurrent excitation decoder on our MDCT-LPC pulse features (16 kHz).

A port of a 2023 design: two GRUs step through the excitation in short sample blocks
(16 samples = 1 ms at 16 kHz, 20 blocks per 20 ms hop) and predict a correction that is
added to the decoded pulses; the result is shaped by the sent envelope in the MDCT domain.

Per hop t (N new samples, the second half of frame t's 2N-sample MDCT window):
    inputs per block   pulses, pulses shaped by the envelope, pitch-aligned past excitation
                       (16 samples each), an MLP embedding of those 48, the envelope (log and
                       linear, pooled to 60 bands), log gain, bitrate
    GRU 1 (H1)         over the 20 blocks of the hop, state carried across hops
    GRU 2 (H2)         GRU 1 output + pulses + envelope
    head               1x1 convs H2 -> 32 -> 32 -> 16 samples per block: correction r
    excitation         MDCT of the windowed [r_{t-1}, r_t] added to the pulse spectrum Vp
    output             X = g E (Vp + MDCT(r)), mastering, IMDCT + overlap-add
The pitch-aligned past excitation is the stretch of the decoder's own past excitation (lag
2.5-25 ms) that correlates best with the current pulses: an adaptive codebook, as in CELP.
The head starts at zero, so at init the decoder equals the DSP-only decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bindec import _ConvBlock, _c, _d2l, _l2d
from .model import Mastering, PostNet, imdct_ola, mdct_mats

BLOCK = 16          # samples per GRU step
BANDS = 60          # envelope features per frame
LAG_MIN, LAG_MAX = 40, 400   # pitch-lag search range in samples (2.5-25 ms at 16 kHz)


class LPCRNNDecoder(nn.Module):
    """API-compatible with BinConvDecoder: forward(feats, detach_feedback) -> (V, waveform),
    V is (1, B, T, N); init_state / step for streaming."""

    def __init__(self, n=320, h1=512, h2=32, emb=224, mastering=True, postnet=True, conv="", noise=""):
        super().__init__()
        assert n % BLOCK == 0
        self.n, self.K, self.h1, self.h2 = n, n // BLOCK, h1, h2
        self.emb = nn.Sequential(nn.Linear(3 * BLOCK, emb), nn.Tanh())
        d1 = 3 * BLOCK + emb + 2 * BANDS + 2
        self.gru1 = nn.GRU(d1, h1, batch_first=True)
        self.gru2 = nn.GRU(h1 + BLOCK + 2 * BANDS, h2, batch_first=True)
        self.head = nn.Sequential(nn.Conv1d(h2, 32, 1), nn.Tanh(), nn.Conv1d(32, 32, 1), nn.Tanh(),
                                  nn.Conv1d(32, BLOCK, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        # optional conv layers (--lpcrnn-conv "front,ch,inner,blocks"), all zero at the output
        # so a GRU-only checkpoint loads and decodes exactly as before:
        #  front  conv stack along the hop's 20 blocks, added to the GRU 1 input
        #  post   per-bin conv stack on the frame's spectrum after the GRUs: a correction dV
        #         to the excitation spectrum (high bands, fricatives)
        self.conv_cfg, self.front, self.post_conv = conv, None, None
        if conv:
            fc, ch, inner, nb = (int(v) for v in conv.split(","))
            if fc:
                self.front = nn.Sequential(nn.Conv1d(d1, fc, 3, padding=1), nn.GELU(),
                                           nn.Conv1d(fc, fc, 3, padding=1), nn.GELU(),
                                           nn.Conv1d(fc, d1, 3, padding=1))
                nn.init.zeros_(self.front[-1].weight); nn.init.zeros_(self.front[-1].bias)
            if nb:
                self.post_in = nn.Conv1d(4 * 5, ch, 5, padding=2, padding_mode="replicate")
                self.post_ctx = nn.Linear(h1 + h2, ch)
                self.post_conv = nn.ModuleList(_ConvBlock(ch, inner) for _ in range(nb))
                self.post_out = nn.Conv1d(ch, 4, 3, padding=1)
                nn.init.zeros_(self.post_out.weight); nn.init.zeros_(self.post_out.bias)
        # optional noise (--lpcrnn-noise "in", "synth" or "in,synth"), zero at init so a
        # checkpoint without it decodes exactly as before:
        #  in     white noise per bin as an extra input of the spectral conv stack
        #  synth  X = g E (V + sigma z), sigma per bin = amp * softplus(per-bin level
        #         + band level from the GRU state + per-bin term from the spectral convs),
        #         so the GRU can turn it down on voiced frames (harmonics) and up on S/T/F
        self.noise_cfg = noise
        modes = set(filter(None, noise.split(",")))
        self.noise_in = self.noise_synth = None
        if modes:
            assert self.post_conv is not None, "--lpcrnn-noise needs the spectral convs"
        if "in" in modes:
            self.noise_in = nn.Conv1d(4, ch, 5, padding=2)
            nn.init.zeros_(self.noise_in.weight); nn.init.zeros_(self.noise_in.bias)
        if "synth" in modes:
            self.noise_synth = nn.Linear(h1 + h2, BANDS)          # voicing from the GRU state
            nn.init.zeros_(self.noise_synth.weight); nn.init.zeros_(self.noise_synth.bias)
            self.noise_bin = nn.Conv1d(ch, 4, 3, padding=1)        # per-bin detail
            nn.init.zeros_(self.noise_bin.weight); nn.init.zeros_(self.noise_bin.bias)
            # starting shape 0.002 (DC) .. 0.03 (Nyquist) of the flat excitation (RMS ~0.11),
            # times amp, which starts at 0 (its sign does not matter: z is symmetric)
            s0 = 0.002 * (0.03 / 0.002) ** torch.linspace(0, 1, n)
            self.noise_bias = nn.Parameter(torch.log(torch.expm1(s0)))
            self.noise_amp = nn.Parameter(torch.zeros(()))
        self.master = Mastering(h1, n) if mastering else None
        self.post = PostNet() if postnet else None
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)

    def split(self, feats):
        n = self.n
        logE, p, logg, kb = feats.split([n, 2 * n, 1, 1], -1)
        return logE + logg, p

    # ------------------------------------------------------------------ one hop
    def _pitch(self, p_new, buf):
        """Best-correlating N-sample stretch of the past excitation buffer (lag >= LAG_MIN)."""
        n = self.n
        win = buf.unfold(1, n, 1)                           # (B, n_win, N), oldest first
        win = win[:, : win.shape[1] - LAG_MIN]          # stretches ending >= LAG_MIN ago
        corr = (win * p_new[:, None]).sum(-1) / (win.pow(2).sum(-1).sqrt() + 1e-6)
        i = corr.detach().argmax(1)
        return win[torch.arange(len(i), device=i.device), i]

    def frame(self, feat, state, V_base=None):
        """feat (B, 3N+2); state: h1 (1, B, H1), h2 (1, B, H2), r_prev (B, N),
        buf (B, LAG_MAX + N) past excitation in units of the frame gain."""
        n, K = self.n, self.K
        logE, p, logg, kb = feat.split([n, 2 * n, 1, 1], -1)
        g, E = torch.exp(logg), torch.exp(logE)
        if V_base is None:      # standalone: refine the decoded pulses
            Vp = p @ self.B.T
            p_new = p[:, n:]                                  # the hop's new samples
        else:                   # second stage: refine another decoder's excitation
            Vp = V_base
            p_new = (V_base @ self.B)[:, n:]
        shaped = ((E * Vp) @ self.B)[:, n:]                   # pulses through the envelope
        past = self._pitch(p_new, state["buf"])
        Bsz = feat.shape[0]
        blk = lambda x: x.reshape(Bsz, K, BLOCK)
        x48 = torch.cat([blk(shaped), blk(p_new), blk(past)], -1)
        envl = F.adaptive_avg_pool1d(logE[:, None], BANDS)[:, 0]
        envs = F.adaptive_avg_pool1d(E[:, None], BANDS)[:, 0]
        envs = envs / (envs.mean(-1, keepdim=True) + 1e-6)
        env = torch.cat([envl, envs], -1)[:, None].expand(-1, K, -1)
        glob = torch.cat([logg, kb], -1)[:, None].expand(-1, K, -1)
        x1 = torch.cat([x48, self.emb(x48), env, glob], -1)
        if self.front is not None:
            x1 = x1 + self.front(x1.transpose(1, 2)).transpose(1, 2)
        o1, h1 = self.gru1(x1, state["h1"])
        o2, h2 = self.gru2(torch.cat([o1, blk(p_new), env], -1), state["h2"])
        r = self.head(o2.transpose(1, 2)).transpose(1, 2).reshape(Bsz, n)   # (B, N)
        V = Vp + torch.cat([state["r"], r], -1) @ self.B.T
        if self.post_conv is not None:
            ch = torch.stack([V, Vp, logE, _c(E * V), kb.expand(-1, n)], 1)   # (B, 5, N)
            ctx = torch.cat([o1[:, -1], o2[:, -1]], -1)
            h = self.post_in(_l2d(ch)) + self.post_ctx(ctx)[:, :, None]
            if self.noise_in is not None:
                h = h + self.noise_in(_l2d(torch.randn_like(V)[:, None]))
            for blk in self.post_conv:
                h = blk(h)
            V = V + _d2l(self.post_out(h))[:, 0]
        if self.noise_synth is not None:
            band = F.interpolate(self.noise_synth(ctx)[:, None], size=n, mode="linear",
                                 align_corners=True)[:, 0]
            sigma = self.noise_amp * F.softplus(self.noise_bias + band
                                                      + _d2l(self.noise_bin(h))[:, 0])
            X = g * E * (V + sigma * torch.randn_like(V))
            state = {**state, "sigma": sigma.detach()}   # for logging; not kept between hops
        else:
            X = g * E * V
        if self.master is not None and V_base is None:
            X = self.master.spectral(X, o1[:, -1])
        ex = p_new + r                                        # this hop's excitation
        buf = torch.cat([state["buf"][:, n:], ex], -1)
        new = {"h1": h1, "h2": h2, "r": r, "buf": buf}
        if "sigma" in state:
            self.last_sigma = state["sigma"]
        return V, X, new

    def load_expanding(self, sd):
        """Load a checkpoint without the conv layers: the new layers keep their init (zero
        output), so the model decodes exactly as the checkpoint did."""
        own = self.state_dict()
        self.load_state_dict({**{k: v for k, v in own.items() if k not in sd}, **sd})

    def init_state(self, B=1, device="cpu"):
        return {"h1": torch.zeros(1, B, self.h1, device=device),
                "h2": torch.zeros(1, B, self.h2, device=device),
                "r": torch.zeros(B, self.n, device=device),
                "buf": torch.zeros(B, LAG_MAX + self.n, device=device)}

    # ------------------------------------------------------------------ segment
    def forward(self, feats, detach_feedback=False):
        Bsz, T, _ = feats.shape
        st = self.init_state(Bsz, feats.device)
        st = {k: v.to(feats.dtype) for k, v in st.items()}
        Vs, Xs = [], []
        for t in range(T):
            V, X, st = self.frame(feats[:, t], st)
            if detach_feedback is True:
                st = {k: v.detach() for k, v in st.items()}
            Vs.append(V); Xs.append(X)
        V = torch.stack(Vs, 1)[None]                                  # (1, B, T, N)
        X = torch.stack(Xs, 1)
        return V, self.waveform(imdct_ola(X, self.win, self.C))

    def waveform(self, y):
        if self.post is not None:
            y = self.post(y)
        return self.master.waveform(y) if self.master is not None else y

    @torch.no_grad()
    def step(self, feat, state):
        _, X, new = self.frame(feat[:, 0], state)
        for k in state:                       # in place: fixed storage for CUDA Graphs
            state[k].copy_(new[k])
        return X[:, None]
