"""Recurrent neural decoder for the DCT-LPC bitstream.

Two GRUs run over 16-sample blocks (LPCNet's dual-GRU idea at block rate),
conditioned by a causal frame-rate network on the decoded parameters.
Output: a correction of the excitation; the envelope is applied by a
multiply in the DCT domain, x_hat = Phi^T (E * Phi (u + delta)).
"""
import torch
import torch.nn as nn
from .dsp import dct_matrix, overlap_add, N_BANDS

SIZES = {            # GRU-A, GRU-B, frame-net width
    'S': (384, 32, 64),
    'M': (768, 64, 128),
    'L': (1024, 128, 128),
    'XL': (1536, 256, 192),
}


class FrameNet(nn.Module):
    """Causal conditioning over the last `k` frames of decoded parameters."""

    def __init__(self, width, k=3):
        super().__init__()
        d_in = N_BANDS + 2                                    # log-envelope, log-peak, voicing
        self.k = k
        self.conv1 = nn.Conv1d(d_in, width, k)
        self.conv2 = nn.Conv1d(width, width, k)
        self.fc = nn.Linear(width, width)

    def forward(self, env, peak, voiced):
        f = torch.cat([env.clamp_min(1e-6).log(), peak.clamp_min(1e-6).log()[..., None], voiced[..., None]], -1)
        h = f.transpose(1, 2)                                 # (B, C, F)
        h = torch.tanh(self.conv1(nn.functional.pad(h, (self.k - 1, 0))))
        h = torch.tanh(self.conv2(nn.functional.pad(h, (self.k - 1, 0))))
        return torch.tanh(self.fc(h.transpose(1, 2)))         # (B, F, width)


class RNNDecoder(nn.Module):
    def __init__(self, size='M', n=320, hop=300, block=16):
        super().__init__()
        ha, hb, w = SIZES[size]
        self.n, self.hop, self.block = n, hop, block
        self.register_buffer('phi', dct_matrix(n))
        self.frame_net = FrameNet(w)
        self.gru_a = nn.GRU(2 * block + w, ha, batch_first=True)
        self.gru_b = nn.GRU(ha + 2 * block + w, hb, batch_first=True)
        self.out = nn.Linear(hb, block)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)                          # starts as the DSP decoder
        for g in (self.gru_a, self.gru_b):
            nn.init.orthogonal_(g.weight_hh_l0)

    def synth(self, E, u):
        return (E * (u @ self.phi.T)) @ self.phi

    def forward(self, p, state=None):
        """p: dict from DCTLPCEncoder. Returns waveform (B, T) and GRU states."""
        E, exc, peak = p['E'], p['exc'], p['peak']
        B, nf, n = exc.shape
        nb = n // self.block
        s0 = self.synth(E, exc)
        gain = (peak / (s0.abs().amax(-1) + 1e-8))[..., None]   # same scale for s0 and output
        s0 = s0 * gain
        cond = self.frame_net(p['env'], peak, p['voiced'])      # (B, F, w)
        cond = cond.repeat_interleave(nb, dim=1)                # (B, F*nb, w)
        blk = lambda t: t.reshape(B, nf * nb, self.block)
        xa = torch.cat([blk(s0), blk(exc), cond], -1)
        ha, hb = (None, None) if state is None else state
        ya, ha = self.gru_a(xa, ha)
        yb, hb = self.gru_b(torch.cat([ya, blk(s0), blk(exc)] + [cond], -1), hb)
        delta = self.out(yb).reshape(B, nf, n)
        y = self.synth(E, exc + delta) * gain
        return overlap_add(y, self.hop), (ha, hb)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
