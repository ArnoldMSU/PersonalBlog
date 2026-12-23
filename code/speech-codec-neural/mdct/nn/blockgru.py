"""BlockGRU: a stacked-GRU decoder that rebuilds the waveform inside its layers.

One step = a block of 16 samples (1 ms; 20 steps per 20 ms hop, no added delay: hop j only
uses frames <= j+1, like the DSP decoder). Per step, the DSP decode block d, the DSP excitation
block e_dsp, the flat pulse block u and the model's own previous output block, each relative to
the hop level, go through learned 16x16 analysis matrices (initialised as the DCT-II). The
envelope (all 320 bins of the hop) and the block position condition every layer.

    x_0 = d                               (the DSP waveform block)
    h_l = h_(l-1) + GRU_l([h_(l-1), A_l x_(l-1), A'_l e_dsp, env, pos])       l = 1..L
    x_l = x_(l-1) + S_l head_l(h_l)        S_l: learned synthesis (init inverse DCT)
    out = x_L * hop level

So every layer sees the current waveform estimate in a transform domain and corrects it; the
start (small, non-zero heads) is the DSP decode.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn.samplenet import mdct_mats, imdct_ola, levinson, preemph, PRE, ORDER

BLK = 16


def dct_matrix(n):
    k = torch.arange(n)[:, None]; i = torch.arange(n)[None]
    m = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m          # orthonormal: m @ m.T = I


class BlockGRU(nn.Module):
    def __init__(self, n=320, fs=16000, width=256, layers=3, env=64, head_init=0.01,
                 out="wave", env_res=False, noise_in=False, ortho=False, learn_h0=False):
        super().__init__()
        # out="exc": the layers refine our DSP EXCITATION (envelope-LPC residual of the DSP decode,
        # relative to its hop level); the output is that excitation through the envelope's
        # synthesis filter (= excitation x envelope), then de-emphasis: like the DSP decoder.
        # env_res: a small bounded log residual on the envelope (20 bands per hop), applied
        # before the synthesis filter and gain are derived from it.
        self.out, self.env_res, self.noise_in = out, env_res, noise_in
        # noise_in: a white-noise block (16 samples) into the first layer, for the GAN stage
        self.n, self.fs, self.width, self.layers = n, fs, width, layers
        self.H = n // BLK
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)
        w = math.pi * (torch.arange(n) + 0.5) / n
        pe = 1 - 2 * PRE * torch.cos(w) + PRE * PRE
        lag = torch.arange(ORDER + 1)
        lagwin = torch.exp(-0.5 * (2 * math.pi * 60.0 * lag / fs) ** 2)
        self.register_buffer("acf", pe[:, None] * torch.cos(w[:, None] * lag[None]) * lagwin)
        D = dct_matrix(BLK)
        self.env = nn.Linear(n + 2, env)
        if env_res:
            self.env_delta = nn.Linear(env, 20)
            with torch.no_grad():
                self.env_delta.weight.normal_(0, 0.01 / math.sqrt(env)); self.env_delta.bias.zero_()
        self.pos = nn.Embedding(self.H, 16)
        # analysis of the 4 input blocks (d, e_dsp, u, own previous output) for layer 1
        self.ana_in = nn.ModuleList(nn.Linear(BLK, BLK, bias=False) for _ in range(4))
        self.ana = nn.ModuleList(nn.Linear(BLK, BLK, bias=False) for _ in range(layers))
        self.ana_e = nn.ModuleList(nn.Linear(BLK, BLK, bias=False) for _ in range(layers))
        self.ana_z = nn.Linear(BLK, BLK, bias=False) if noise_in else None
        self.syn = nn.ModuleList(nn.Linear(BLK, BLK, bias=False) for _ in range(layers))
        self.head = nn.ModuleList(nn.Linear(width, BLK) for _ in range(layers))
        cond = env + 16
        self.cells = nn.ModuleList(
            nn.GRUCell(((5 if noise_in else 4) * BLK if l == 0 else width) + 2 * BLK + cond, width) for l in range(layers))
        with torch.no_grad():
            for m in list(self.ana_in) + list(self.ana) + list(self.ana_e):
                m.weight.copy_(D)
            for m in self.syn:
                m.weight.copy_(D.T)
            if noise_in:
                self.ana_z.weight.copy_(0.1 * D)
            for h in self.head:          # small, non-zero: the start is close to the DSP decode
                h.weight.normal_(0, head_init / math.sqrt(width)); h.bias.zero_()
        if ortho:   # orthogonal recurrent weights per gate; update-gate bias +1 (keep memory)
            with torch.no_grad():
                for cell in self.cells:
                    for g in range(3):
                        nn.init.orthogonal_(cell.weight_hh[g * width : (g + 1) * width])
                    cell.bias_ih[width : 2 * width].fill_(1.0)
        # learned initial hidden state per layer (start of a stream)
        self.h0 = nn.Parameter(torch.zeros(layers, width)) if learn_h0 else None
        self.aux = None

    # ------------------------------------------------------------------ per hop
    def frames(self, feats):
        n = self.n
        logE, p, logg, kb = feats.split([n, 2 * n, 1, 1], -1)
        Vp = p @ self.B.T
        lge = logE + logg
        d = imdct_ola(torch.exp(lge) * Vp, self.win, self.C)
        u = imdct_ola(Vp, self.win, self.C)
        # hop j: frames j and j+1 (all 320 bins), log gain, bitrate
        fr = torch.cat([(lge + 4.0) / 3.0, (logg + 5.0) / 2.0, kb], -1)
        env = torch.tanh(self.env(0.5 * (fr[:, :-1] + fr[:, 1:])))    # (B, Hops, env)

        def lpc(P):
            r = P @ self.acf.float()
            r = r / r[..., :1].clamp_min(1e-12)
            r[..., 0] = r[..., 0] * 1.0001
            a = levinson(r.reshape(-1, ORDER + 1)).reshape(*r.shape[:2], ORDER)
            err = r[..., 0] + (a * r[..., 1:]).sum(-1)               # prediction error (rel.)
            return a, err.clamp_min(1e-9)

        with torch.autocast(lge.device.type, enabled=False):
            P = torch.exp(2 * lge.float())
            P = 0.5 * (P[:, :-1] + P[:, 1:])
            a, err = lpc(P)
            self.a_syn, self.gain_syn = a, None
            if self.env_res:     # bounded log-amplitude residual per band (+-1 = +-8.7 dB)
                dl = torch.tanh(self.env_delta(env.float()))            # (B, Hops, 20)
                Pm = P * torch.exp(2 * dl.repeat_interleave(n // 20, -1))
                a2, err2 = lpc(Pm)
                self.a_syn = a2
                self.gain_syn = torch.sqrt(Pm.sum(-1) / P.sum(-1) * err2 / err)   # (B, Hops)
        dp = preemph(d)
        x = F.pad(dp, (ORDER, 0)).unfold(1, ORDER, 1)[:, : dp.shape[1]].flip(-1)
        e = dp - (-(x * a.repeat_interleave(n, 1)[:, : dp.shape[1]]).sum(-1))
        self.a = a
        return d, e, u, env

    @staticmethod
    def _level(x, n):
        B, L = x.shape
        return x[:, : L // n * n].unflatten(1, (-1, n)).pow(2).mean(-1).add(1e-10).sqrt()

    def generate(self, feats, st=None, keep_aux=False, target=None, tf_p=0.0, tf_noise=0.0):
        """target/tf_p: teacher forcing of the fed-back block (the network input only; the
        synthesis filter always runs on the model's own output): per block and example, with
        probability tf_p the true previous block (relative, + tf_noise x N(0,1)) replaces the
        model's own."""
        n, H = self.n, self.H
        d, e, u, env = self.frames(feats)
        B, L = d.shape
        hops = L // n
        lv_d, lv_e = self._level(d, n), self._level(e, n)            # (B, hops)
        rel = lambda x, lv: (x[:, : hops * n].unflatten(1, (hops, H, BLK)) / lv[..., None, None])
        D, E, U = rel(d, lv_d), rel(e, lv_e), u[:, : hops * n].unflatten(1, (hops, H, BLK)) * 4.0
        D_l, E_l, U_l = D.unbind(1), E.unbind(1), U.unbind(1)
        env_l = env.unbind(1)
        pos = self.pos.weight
        h = ([self.h0[l].expand(B, -1) for l in range(self.layers)] if self.h0 is not None
             else [torch.zeros(B, self.width, device=d.device) for _ in range(self.layers)])
        fb = torch.zeros(B, BLK, device=d.device)
        exc = self.out == "exc"
        if exc:
            a_l = self.a_syn.unbind(1)
            g_l = self.gain_syn.unbind(1) if self.gain_syn is not None else None
            hist = torch.zeros(B, ORDER, device=d.device)        # s_{t-1} .. s_{t-16}
            xw = torch.zeros(B, device=d.device)                  # last de-emphasised sample
        outs, aux = [], [[] for _ in range(self.layers)] if keep_aux else None
        for j in range(hops):
            Dj, Ej, Uj = D_l[j].unbind(1), E_l[j].unbind(1), U_l[j].unbind(1)
            for k in range(H):
                c = torch.cat([env_l[j], pos[k].expand(B, -1)], -1)
                x = Ej[k] if exc else Dj[k]
                inp = torch.cat([self.ana_in[0](x), self.ana_in[1](Ej[k]), self.ana_in[2](Uj[k]),
                                 self.ana_in[3](fb)], -1)
                zb = self.ana_z(torch.randn_like(fb)) if self.noise_in else None
                below = None
                for l, cell in enumerate(self.cells):
                    zin = inp if l == 0 else below
                    # every layer: the current estimate x and our DSP excitation, transform domain
                    xin = [zin, self.ana[l](x), self.ana_e[l](Ej[k]), c]
                    if l == 0 and zb is not None:   # noise LAST, so a model grown from a
                        xin.append(zb)              # checkpoint keeps its input columns
                    hn = cell(torch.cat(xin, -1), h[l])
                    h[l] = hn
                    top = hn if below is None else below + hn       # residual link upward
                    x = x + self.syn[l](self.head[l](top))
                    below = top
                    if keep_aux:
                        aux[l].append(x)
                tf_blk = None
                if target is not None and tf_p > 0:
                    t0 = (j * H + k) * BLK
                    tb_ = target[:, t0 : t0 + BLK] / lv_d[:, j, None]
                    tb_ = tb_ + tf_noise * torch.randn_like(tb_)
                    tf_m = (torch.rand(B, 1, device=d.device) < tf_p).to(tb_.dtype)
                if not exc:
                    fb = x if not (target is not None and tf_p > 0) else tf_m * tb_ + (1 - tf_m) * x
                    outs.append(x * lv_d[:, j, None])
                    continue
                ev = x * lv_e[:, j, None]                           # refined excitation
                if g_l is not None:
                    ev = ev * g_l[j][:, None]
                aj, blk = a_l[j], []
                for i in range(BLK):                                # envelope synthesis filter
                    st = (ev[:, i] - (hist * aj).sum(-1)).clamp(-2, 2)   # no blow-up to inf
                    hist = torch.cat([st[:, None], hist[:, :-1]], 1)
                    xw = (st + PRE * xw).clamp(-1, 1)               # de-emphasis
                    blk.append(xw)
                wb = torch.stack(blk, 1)
                fb = wb / lv_d[:, j, None]
                if getattr(self, "trace", None) is not None and k == H - 1:
                    self.trace.append([float(hl.norm(dim=-1).mean()) for hl in h])
                if target is not None and tf_p > 0:
                    fb = tf_m * tb_ + (1 - tf_m) * fb
                outs.append(wb)
        y = torch.stack(outs, 1).flatten(1)
        if keep_aux and exc:
            self.aux = []          # per-layer estimates are excitations: not supervised here
        elif keep_aux:
            self.aux = [torch.stack(a_, 1).flatten(1) * lv_d.repeat_interleave(n, 1)[:, : hops * n]
                        for a_ in aux]
        return y

    def forward(self, feats, target=None, noise=0.0):
        return self.generate(feats), (None, None, None)

    @torch.no_grad()
    def decode(self, feats):
        return self.generate(feats)

    def residual(self, y):
        """Envelope-LPC residual of a waveform (pre-emphasised): the excitation domain."""
        yp = preemph(y)
        n = self.n
        x = F.pad(yp, (ORDER, 0)).unfold(1, ORDER, 1)[:, : yp.shape[1]].flip(-1)
        a = self.a.repeat_interleave(n, 1)[:, : yp.shape[1]]
        return yp + (x * a).sum(-1)
