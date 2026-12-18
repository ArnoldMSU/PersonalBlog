"""Band-split decoder: the per-bin conv idea run coarse to fine over octave bands.

The 320 MDCT bins (25 Hz each at 16 kHz) are split into octaves: 0-1, 1-2, 2-4, 4-8 kHz.
Each band has its own small net, run from the lowest band up. A band sees its own slice of
the per-bin inputs (as in the per-bin conv decoder) plus the corrected excitation and output
of the band below, resampled to its length. Per band:

    conv k7 -> 2 residual conv blocks along the bins -> 1x1 conv -> residual MLP across the
    bins -> correction dV,   V_band = V_p,band + dV

Lower bands get more channels (96, 64, 48, 32). Recurrence, streaming, mastering and the
post-net are those of BinConvDecoder (previous output frame + learned multi-scale memory).
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from .bindec import BinConvDecoder, _c, _ConvBlock
from .model import Mastering


class _ResMLP(nn.Module):
    """Residual dense blocks across the bins of one band; the last layer starts at zero."""

    def __init__(self, length, blocks=3):
        super().__init__()
        self.fc = nn.ModuleList(
            nn.Sequential(weight_norm(nn.Linear(length, length)), nn.LeakyReLU(0.2),
                          weight_norm(nn.Linear(length, length)))
            for _ in range(blocks))
        self.out = nn.Linear(length, length)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        for f in self.fc:
            x = x + f(x)
        return self.out(F.leaky_relu(x, 0.2))


class _Band(nn.Module):
    def __init__(self, c_in, ch, length):
        super().__init__()
        self.conv_in = nn.Conv1d(c_in, ch, 7, padding=3, padding_mode="replicate")
        self.blocks = nn.Sequential(_ConvBlock(ch, ch), _ConvBlock(ch, ch))
        self.conv_out = nn.Conv1d(ch, 1, 1)
        self.mlp = _ResMLP(length)

    def forward(self, x):
        h = self.blocks(F.relu(self.conv_in(x)))
        return self.mlp(self.conv_out(h)[:, 0]), h.mean(-1)


class BandSplitDecoder(BinConvDecoder):
    """Same interface as BinConvDecoder; V is returned as (1, B, T, N)."""

    def __init__(self, n=320, channels=(96, 64, 48, 32), decays=12, mastering=True,
                 postnet=True):
        super().__init__(n, blocks=1, decays=decays, mastering=mastering, postnet=postnet)
        del self.gate, self.conv_in, self.blocks, self.synth, self.short
        self.K = 1
        self.edges = [0, n // 8, n // 4, n // 2, n]
        c_in = 5 + decays + 2                      # + V and X of the band below
        self.bands = nn.ModuleList(
            _Band(c_in, ch, e - s)
            for ch, s, e in zip(channels, self.edges[:-1], self.edges[1:]))
        if self.master is not None:
            self.master = Mastering(sum(channels), n)

    def frame(self, feat, x_prev, ema):
        n = self.n
        logE, p, logg, kb = feat.split([n, 2 * n, 1, 1], -1)
        g, E = torch.exp(logg), torch.exp(logE)
        Vp = p @ self.B.T
        chans = [Vp, logE, _c(E * Vp), kb.expand(-1, n), _c(x_prev / g)]
        x = torch.cat([torch.stack(chans, 1), _c(ema / g[:, :, None])], 1)   # (B, c_in, N)
        Vs, pooled, low = [], [], None
        for band, s, e in zip(self.bands, self.edges[:-1], self.edges[1:]):
            if low is None:
                ctx = x.new_zeros(x.shape[0], 2, e - s)
            else:
                ctx = F.interpolate(low, size=e - s, mode="linear", align_corners=False)
            dV, h = band(torch.cat([x[..., s:e], ctx], 1))
            V = Vp[:, s:e] + dV
            low = torch.stack([_c(V), _c(E[:, s:e] * V)], 1)
            Vs.append(V); pooled.append(h)
        V = torch.cat(Vs, -1)
        X = g * E * V
        if self.master is not None:
            X = self.master.spectral(X, torch.cat(pooled, -1))
        return V[None], X
