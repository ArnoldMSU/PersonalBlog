"""Discriminators and GAN losses, the same as the codec's (STFT discriminators + HiFi-GAN periods)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTDiscriminator(nn.Module):
    """One scale: 2-D convs over the complex STFT (real, imag), as in the 2023 codec."""

    def __init__(self, n_fft, hop, ch=32, sn=False, cond=False):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        k, s = (3, 9), (1, 2)
        layers = [
            nn.Conv2d(4 if cond else 2, ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 3), padding=1),
        ]
        if sn:   # spectral norm, as the 2023 discriminators
            layers = [nn.utils.parametrizations.spectral_norm(l) for l in layers]
        self.layers = nn.ModuleList(layers)
        self.post = nn.Conv2d(ch, 1, (3, 3), padding=1)

    def forward(self, x, c=None):
        """c: the noisy input (conditional D sees what the denoiser started from)."""
        w = torch.hann_window(self.n_fft, device=x.device)
        S = torch.stft(x, self.n_fft, self.hop, window=w, return_complex=True)
        parts = [S.real, S.imag]
        if c is not None:
            C = torch.stft(c, self.n_fft, self.hop, window=w, return_complex=True)
            parts += [C.real, C.imag]
        h = torch.stack(parts, 1).transpose(2, 3)               # (B, 2 or 4, T, F)
        feats = []
        for l in self.layers:
            h = F.leaky_relu(l(h), 0.2)
            feats.append(h)
        return self.post(h), feats


class PeriodDiscriminator(nn.Module):
    """HiFi-GAN style: the waveform folded into (T/p, p), 2-D convs along time. Sees the
    fine periodic structure (pitch pulses, phase) that magnitude-STFT losses ignore."""

    def __init__(self, period, ch=(32, 64, 128, 256), cond=False):
        super().__init__()
        self.p = period
        chans = (2 if cond else 1,) + ch
        self.layers = nn.ModuleList(
            nn.Conv2d(a, b, (5, 1), (3, 1), padding=(2, 0)) for a, b in zip(chans[:-1], chans[1:]))
        self.layers.append(nn.Conv2d(ch[-1], ch[-1], (5, 1), padding=(2, 0)))
        self.post = nn.Conv2d(ch[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, x, c=None):
        if c is not None:
            x = torch.stack([x, c], 1)                          # (B, 2, L)
        else:
            x = x[:, None]
        B, C, L = x.shape
        if L % self.p:
            x = F.pad(x, (0, self.p - L % self.p), mode="reflect")
        h = x.view(B, C, -1, self.p)
        feats = []
        for l in self.layers:
            h = F.leaky_relu(l(h), 0.1)
            feats.append(h)
        return self.post(h), feats


class MultiScaleSTFTDiscriminator(nn.Module):
    """STFT discriminators (2023 codec) plus, with periods, HiFi-GAN period discriminators."""

    def __init__(self, scales=((128, 32), (256, 64), (512, 128)), periods=(), sn=False, cond=False,
                 ch=32):
        """ch: STFT channels; period discriminators scale with it (32 -> 32..256)."""
        super().__init__()
        pch = tuple(c * ch // 32 for c in (32, 64, 128, 256))
        self.discs = nn.ModuleList([STFTDiscriminator(n, h, ch=ch, sn=sn, cond=cond) for n, h in scales]
                                   + [PeriodDiscriminator(p, ch=pch, cond=cond) for p in periods])

    def forward(self, x, c=None):
        return [d(x, c) for d in self.discs]


def lsgan_d_loss(real_out, fake_out):
    return sum(((r - 1) ** 2).mean() + (f ** 2).mean() for (r, _), (f, _) in zip(real_out, fake_out)) / len(real_out)


def lsgan_g_loss(fake_out):
    return sum(((f - 1) ** 2).mean() for f, _ in fake_out) / len(fake_out)


def feature_matching(real_out, fake_out):
    loss, n = 0.0, 0
    for (_, rf), (_, ff) in zip(real_out, fake_out):
        for a, b in zip(rf, ff):
            loss = loss + (a.detach() - b).abs().mean() / (a.detach().abs().mean() + 1e-5)
            n += 1
    return loss / n
