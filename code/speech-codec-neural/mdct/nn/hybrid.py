"""Per-bin conv decoder + LPCNet-style GRU stage (two-stage excitation decoder).

Stage 1, the per-bin conv decoder, gives the excitation spectrum V1 of each frame (what our
best model outputs). Stage 2, the GRU decoder over 1 ms blocks, reads V1's time-domain hop
(instead of the raw pulses), the envelope and its own pitch-aligned past excitation, and adds
a time-domain correction r:  X = X1 + g E MDCT([r_{t-1}, r_t]).
Stage 2's last layer starts at zero, so the hybrid starts exactly as stage 1. Both stages can
start from trained checkpoints (load_parts), so only the joint fine-tune has to be trained.
"""

import torch
import torch.nn as nn

from .bindec import BinConvDecoder
from .lpcrnn import LPCRNNDecoder
from .model import imdct_ola


class HybridDecoder(nn.Module):
    def __init__(self, n=320, ch=160, inner=320, blocks=6, h1=1024, h2=32, mastering=True,
                 postnet=False, noise=False, noise_synth=False):
        super().__init__()
        self.n = n
        self.conv = BinConvDecoder(n, ch=ch, inner=inner, blocks=blocks, mastering=mastering,
                                   postnet=postnet, noise=noise, noise_synth=noise_synth)
        self.rnn = LPCRNNDecoder(n, h1=h1, h2=h2, mastering=False, postnet=False)
        self.post, self.master = self.conv.post, self.conv.master

    @property
    def win(self):            # the conv stage's buffers, so they follow .to(device)
        return self.conv.win

    @property
    def C(self):
        return self.conv.C

    def split(self, feats):
        return self.conv.split(feats)

    def load_parts(self, conv_sd=None, rnn_sd=None, zero_rnn_head=True):
        if conv_sd is not None:
            self.conv.load_expanding(conv_sd)
        if rnn_sd is not None:
            self.rnn.load_state_dict(rnn_sd)
        if zero_rnn_head:       # start exactly as stage 1, keep the GRUs' trained features
            nn.init.zeros_(self.rnn.head[-1].weight); nn.init.zeros_(self.rnn.head[-1].bias)

    def load_expanding(self, sd):
        if any(k.startswith("conv.") for k in sd):
            self.load_state_dict(sd)
        else:                   # a plain conv-decoder checkpoint
            self.load_parts(conv_sd=sd, zero_rnn_head=False)

    def frame(self, feat, x_prev, ema, rstate):
        n = self.n
        Vs, X1 = self.conv.frame(feat, x_prev, ema)
        logE, _, logg, _ = feat.split([n, 2 * n, 1, 1], -1)
        V2, _, rstate = self.rnn.frame(feat, rstate, V_base=Vs[-1])
        dX = torch.exp(logg) * torch.exp(logE) * (V2 - Vs[-1])      # g E MDCT([r_prev, r])
        return torch.cat([Vs, V2[None]]), X1 + dX, X1, rstate

    def forward(self, feats, detach_feedback=False):
        Bsz, T, _ = feats.shape
        x_prev = feats.new_zeros(Bsz, self.n)
        ema = feats.new_zeros(Bsz, self.conv.D, self.n)
        rs = self.rnn.init_state(Bsz, feats.device)
        Vs, Xs = [], []
        for t in range(T):
            V, X, _, rs = self.frame(feats[:, t], x_prev, ema, rs)
            if detach_feedback is True:
                rs = {k: v.detach() for k, v in rs.items()}
            Vs.append(V); Xs.append(X)
            x_prev, ema = self.conv._update(X, x_prev, ema, detach_feedback is True)
        V = torch.stack(Vs, 2)
        X = torch.stack(Xs, 1)
        return V, self.waveform(imdct_ola(X, self.win, self.C))

    def waveform(self, y):
        return self.conv.waveform(y)

    def init_state(self, B=1, device="cpu"):
        st = self.conv.init_state(B, device)
        st.update({"rnn_" + k: v for k, v in self.rnn.init_state(B, device).items()})
        return st

    @torch.no_grad()
    def step(self, feat, state):
        rs = {k[4:]: v for k, v in state.items() if k.startswith("rnn_")}
        _, X, _, new = self.frame(feat[:, 0], state["x"], state["ema"], rs)
        x, ema = self.conv._update(X, state["x"], state["ema"], True)
        state["x"].copy_(x); state["ema"].copy_(ema)
        for k, v in new.items():
            state["rnn_" + k].copy_(v)
        return X[:, None]
