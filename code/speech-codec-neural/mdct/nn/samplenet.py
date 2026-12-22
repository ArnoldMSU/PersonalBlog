"""Sample-by-sample excitation decoder on our MDCT-LPC features (LPCNet-style, ~1M params).

One GRU step makes ONE output sample, fed back at the next step, and the output is a
distribution (256 mu-law levels) that is sampled, not one fixed value: random parts of speech
(S, T, F, breath) stay noisy instead of being averaged into a muffled mean.

Inputs are only what our decoder already has (nothing extra on the wire):
  frame rate   the decoded envelope g·E (pooled to 20 bands), log gain, bitrate
  sample rate  d_t  the DSP decoder's own output sample (IMDCT of g·E·B·p),
               u_t  the flat pulse excitation (IMDCT of B·p): pulse positions and signs
  prediction   p_t = -sum_k a_k s_{t-k}: a 16th-order predictor computed in the decoder from the
               decoded MDCT envelope (power spectrum -> autocorrelation -> Levinson); it is
               derived from our envelope, nothing like reflection coefficients is sent.
               --sn-lpc none drops it (p_t = 0, the net predicts the sample itself).
The network predicts the residual e_t = s_t - p_t; s_t = p_t + e_t.

Everything runs on the pre-emphasised signal (1 - 0.85 z^-1); output is de-emphasised.

Training is teacher-forced (true past samples, with noise injected into them so the model learns
to recover from its own errors), which runs in parallel through cuDNN: no slow rollout loop.
Decoding is sequential: decode() for whole clips, step() for streaming.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import imdct_ola, mdct_mats

Q, MU = 256, 255.0
ORDER, PRE = 16, 0.85
BANDS = 20


def ulaw(x):
    return torch.sign(x) * torch.log1p(MU * x.abs().clamp(max=1.0)) / math.log1p(MU)


def ulaw_inv(u):
    return torch.sign(u) * ((1 + MU) ** u.abs() - 1) / MU


def q(x):
    return ((ulaw(x) + 1) * 0.5 * (Q - 1)).round().long().clamp(0, Q - 1)


def dq(i):
    return ulaw_inv(i.float() / (Q - 1) * 2 - 1)


def preemph(x, prev=None):
    x0 = torch.zeros_like(x[:, :1]) if prev is None else prev
    return x - PRE * torch.cat([x0, x[:, :-1]], 1)


def deemph(x, state=None):
    """y_t = x_t + PRE·y_{t-1} (sequential IIR; done in float64 blocks via a scan)."""
    y = torch.empty_like(x)
    s = torch.zeros_like(x[:, 0]) if state is None else state
    for t in range(x.shape[1]):
        s = x[:, t] + PRE * s
        y[:, t] = s
    return y


def deemph_fast(x):
    """Same as deemph from zero state, as a long FIR (PRE^k decays below 1e-7 by k=100)."""
    k = torch.arange(100, device=x.device, dtype=x.dtype)
    h = (PRE ** k).flip(0)[None, None]
    return F.conv1d(F.pad(x[:, None], (99, 0)), h)[:, 0]


def levinson(r, order=ORDER):
    """r (B, order+1) autocorrelation -> a (B, order), A(z) = 1 + sum a_k z^-k."""
    r = r.double()
    a = torch.zeros(r.shape[0], order, dtype=r.dtype, device=r.device)
    err = r[:, 0].clone()
    for i in range(order):
        acc = r[:, i + 1] + (a[:, :i] * r[:, 1 : i + 1].flip(1)).sum(1)
        k = -acc / err.clamp_min(1e-12)
        a_new = a.clone()
        a_new[:, i] = k
        if i:
            a_new[:, :i] = a[:, :i] + k[:, None] * a[:, :i].flip(1)
        a = a_new
        err = err * (1 - k * k).clamp_min(1e-6)
    return a.float()


class SampleNet(nn.Module):
    def __init__(self, n=320, fs=16000, h_a=384, h_b=32, emb=32, cond=128, lpc="env"):
        super().__init__()
        self.n, self.fs, self.h_a, self.h_b, self.lpc = n, fs, h_a, h_b, lpc
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)
        # envelope -> autocorrelation of the pre-emphasised signal (bins at w_k = pi(k+.5)/n)
        w = math.pi * (torch.arange(n) + 0.5) / n
        pe = 1 - 2 * PRE * torch.cos(w) + PRE * PRE
        lag = torch.arange(ORDER + 1)
        lagwin = torch.exp(-0.5 * (2 * math.pi * 60.0 * lag / fs) ** 2)
        self.register_buffer("acf", pe[:, None] * torch.cos(w[:, None] * lag[None]) * lagwin)
        # frame-rate conditioning: 20 bands of log(gE), log g, bitrate -> causal convs
        self.fconv1 = nn.Conv1d(BANDS + 2, cond, 3)
        self.fconv2 = nn.Conv1d(cond, cond, 3)
        self.fdense = nn.Linear(cond, cond)
        # sample-rate network
        self.emb = nn.Embedding(4 * Q, emb)          # tables for s_{t-1}, p_t, e_{t-1}, d_t
        d_in = 4 * emb + 1 + cond
        self.gru_a = nn.GRU(d_in, h_a, batch_first=True)
        self.gru_b = nn.GRU(h_a + cond, h_b, batch_first=True)
        self.fc = nn.Linear(h_b, 2 * Q)               # dual fully connected (LPCNet)
        self.fc_a = nn.Parameter(torch.ones(2, Q))

    # ------------------------------------------------------------------ per frame
    def frames(self, feats):
        """feats (B, T, 3N+2) -> per output hop (T-1 hops): cond (B, T-1, C), lpc (B, T-1, 16),
        plus per sample d (DSP output) and u (flat excitation), pre-emphasised, (B, (T-1)N)."""
        n = self.n
        logE, p, logg, kb = feats.split([n, 2 * n, 1, 1], -1)
        Vp = p @ self.B.T
        d = imdct_ola(torch.exp(logE + logg) * Vp, self.win, self.C)
        u = imdct_ola(Vp, self.win, self.C)
        lge = logE + logg
        x = torch.cat([F.avg_pool1d(lge, n // BANDS), logg, kb], -1).transpose(1, 2)
        h = torch.tanh(self.fconv1(F.pad(x, (2, 0))))
        h = torch.tanh(self.fconv2(F.pad(h, (2, 0))))
        c = torch.tanh(self.fdense(h.transpose(1, 2)))[:, 1:]        # hop j uses frames <= j+1
        if self.lpc == "env":   # power of hop j ~ mean of frames j and j+1
            P = torch.exp(2 * lge.float())
            P = 0.5 * (P[:, :-1] + P[:, 1:])
            r = P @ self.acf
            r = r / r[..., :1].clamp_min(1e-12)
            r[..., 0] = r[..., 0] * 1.0001
            a = levinson(r.reshape(-1, ORDER + 1)).reshape(*r.shape[:2], ORDER)
        else:
            a = torch.zeros(*c.shape[:2], ORDER, device=c.device)
        return c, a, preemph(d), u

    def predict(self, s_past, a):
        """p_t = -sum_k a_k s_{t-k} for a whole sequence. s_past (B, L) are the samples the
        prediction may see (s_{t-1} at index t-1); a (B, H, 16) per hop."""
        B, L = s_past.shape
        x = F.pad(s_past, (ORDER, 0)).unfold(1, ORDER, 1)[:, :L].flip(-1)   # s_{t-1..t-16}
        a_s = a.repeat_interleave(self.n, 1)[:, :L]
        return -(x * a_s).sum(-1)

    def _inputs(self, s_prev, p, e_prev, d):
        idx = torch.stack([q(s_prev), q(p) + Q, q(e_prev) + 2 * Q, q(d) + 3 * Q], -1)
        return self.emb(idx).flatten(-2)

    def _logits(self, hb):
        z = torch.tanh(self.fc(hb)).unflatten(-1, (2, Q))
        return (z * self.fc_a).sum(-2)

    # ------------------------------------------------------------------ training
    def forward(self, feats, target, noise=0.0):
        """Teacher-forced: target (B, (T-1)N) the true signal. Returns logits (B, L, Q) and the
        residual class targets (B, L). noise = mu-law levels of noise injected into the past."""
        c, a, d, u = self.frames(feats)
        s = preemph(target)
        if noise > 0:   # past samples as the decoder might have made them
            lv = q(s) + torch.round(noise * torch.distributions.Laplace(0.0, 1.0).sample(s.shape).to(s.device)).long()
            s_in = dq(lv.clamp(0, Q - 1))
        else:
            s_in = s
        p = self.predict(s_in, a)
        e_in = s_in - p                                   # past residuals, as fed back
        s_prev = F.pad(s_in, (1, 0))[:, :-1]
        e_prev = F.pad(e_in, (1, 0))[:, :-1]
        cs = c.repeat_interleave(self.n, 1)
        x = torch.cat([self._inputs(s_prev, p, e_prev, d), u[..., None], cs], -1)
        ha, _ = self.gru_a(x)
        hb, _ = self.gru_b(torch.cat([ha, cs], -1))
        return self._logits(hb), q(s - p)

    # ------------------------------------------------------------------ decoding
    def init_state(self, B=1, device="cpu"):
        return {"ha": torch.zeros(1, B, self.h_a, device=device),
                "hb": torch.zeros(1, B, self.h_b, device=device),
                "hist": torch.zeros(B, ORDER, device=device),       # s_{t-1} first
                "e": torch.zeros(B, device=device)}

    @torch.no_grad()
    def run(self, c, a, d, u, st, temp=1.0, force=None):
        """Sample (B, L) outputs for hops given by c, a and samples d, u; updates st.
        force (B, L): feed these (pre-emphasised) samples back instead (test: equals forward)."""
        B, L = d.shape
        cs = c.repeat_interleave(self.n, 1)
        a_s = a.repeat_interleave(self.n, 1)
        out = torch.empty_like(d)
        # the input-side work of GRU A that does not depend on the fed-back sample
        Wih = self.gru_a.weight_ih_l0
        e_dim = self.emb.embedding_dim
        gi_static = (torch.cat([u[..., None], cs], -1) @ Wih[:, 4 * e_dim :].T) + self.gru_a.bias_ih_l0
        gb_static = cs @ self.gru_b.weight_ih_l0[:, self.h_a :].T + self.gru_b.bias_ih_l0
        # per-slot embedding tables projected through GRU A's input weights: (4, Q, 3H)
        proj = torch.stack([self.emb.weight[k * Q : (k + 1) * Q] @ Wih[:, k * e_dim : (k + 1) * e_dim].T
                            for k in range(4)])
        ha, hb, hist, e = st["ha"][0], st["hb"][0], st["hist"], st["e"]
        Whh_a, bhh_a = self.gru_a.weight_hh_l0, self.gru_a.bias_hh_l0
        Wib_b = self.gru_b.weight_ih_l0[:, : self.h_a]
        Whh_b, bhh_b = self.gru_b.weight_hh_l0, self.gru_b.bias_hh_l0
        dq_tab = dq(torch.arange(Q, device=d.device))
        self.last_logits = [] if force is not None else None

        def cell(gi, h, Whh, bhh):
            gh = h @ Whh.T + bhh
            ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
            r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
            return (1 - z) * torch.tanh(inn + r * hn) + z * h

        for t in range(L):
            p = -(hist * a_s[:, t]).sum(-1)
            gi = (gi_static[:, t] + proj[0][q(hist[:, 0])] + proj[1][q(p)]
                  + proj[2][q(e)] + proj[3][q(d[:, t])])
            ha = cell(gi, ha, Whh_a, bhh_a)
            hb = cell(ha @ Wib_b.T + gb_static[:, t], hb, Whh_b, bhh_b)
            logits = self._logits(hb)
            if force is None:
                k = torch.multinomial(torch.softmax(logits / temp, -1), 1)[:, 0]
                e = dq_tab[k]
                s = (p + e).clamp(-1, 1)
            else:
                self.last_logits.append(logits)
                s = force[:, t]; e = s - p
            out[:, t] = s
            hist = torch.cat([s[:, None], hist[:, :-1]], 1)
        st.update(ha=ha[None], hb=hb[None], hist=hist, e=e)
        return out

    @torch.no_grad()
    def decode(self, feats, temp=1.0):
        """Whole clips: feats (B, T, F) -> waveform (B, (T-1)N), like the other decoders."""
        c, a, d, u = self.frames(feats)
        st = self.init_state(len(feats), feats.device)
        return deemph_fast(self.run(c, a, d, u, st, temp))
