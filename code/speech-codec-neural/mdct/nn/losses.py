import torch
import torch.nn as nn
import torch.nn.functional as F


def stft_mag(x, n_fft, hop):
    w = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x, n_fft, hop, window=w, return_complex=True).abs().clamp_min(1e-7)


def multires_stft_loss(x, y, scales=((128, 32), (256, 64), (512, 128), (1024, 256))):
    """Scales whose window is longer than twice the clip are skipped (short rollouts)."""
    loss = 0.0
    scales = [(n, h) for n, h in scales if n // 2 < x.shape[-1]] or [min(scales)]
    for n_fft, hop in scales:
        X, Y = stft_mag(x, n_fft, hop), stft_mag(y, n_fft, hop)
        loss = loss + (X - Y).abs().mean() / X.mean() + (X.log() - Y.log()).abs().mean()
    return loss / len(scales)


class STFTDiscriminator(nn.Module):
    """One scale: 2-D convs over the complex STFT (real, imag), as in the 2023 codec."""

    def __init__(self, n_fft, hop, ch=32, sn=False):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        k, s = (3, 9), (1, 2)
        layers = [
            nn.Conv2d(2, ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, k, stride=s, padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 3), padding=1),
        ]
        if sn:   # spectral norm, as the 2023 discriminators
            layers = [nn.utils.parametrizations.spectral_norm(l) for l in layers]
        self.layers = nn.ModuleList(layers)
        self.post = nn.Conv2d(ch, 1, (3, 3), padding=1)

    def forward(self, x):
        w = torch.hann_window(self.n_fft, device=x.device)
        S = torch.stft(x, self.n_fft, self.hop, window=w, return_complex=True)
        h = torch.stack([S.real, S.imag], 1).transpose(2, 3)    # (B, 2, T, F)
        feats = []
        for l in self.layers:
            h = F.leaky_relu(l(h), 0.2)
            feats.append(h)
        return self.post(h), feats


class PeriodDiscriminator(nn.Module):
    """HiFi-GAN style: the waveform folded into (T/p, p), 2-D convs along time. Sees the
    fine periodic structure (pitch pulses, phase) that magnitude-STFT losses ignore."""

    def __init__(self, period, ch=(32, 64, 128, 256)):
        super().__init__()
        self.p = period
        chans = (1,) + ch
        self.layers = nn.ModuleList(
            nn.Conv2d(a, b, (5, 1), (3, 1), padding=(2, 0)) for a, b in zip(chans[:-1], chans[1:]))
        self.layers.append(nn.Conv2d(ch[-1], ch[-1], (5, 1), padding=(2, 0)))
        self.post = nn.Conv2d(ch[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, x):
        B, L = x.shape
        if L % self.p:
            x = F.pad(x, (0, self.p - L % self.p), mode="reflect")
        h = x.view(B, 1, -1, self.p)
        feats = []
        for l in self.layers:
            h = F.leaky_relu(l(h), 0.1)
            feats.append(h)
        return self.post(h), feats


class MultiScaleSTFTDiscriminator(nn.Module):
    """STFT discriminators (2023 codec) plus, with periods, HiFi-GAN period discriminators."""

    def __init__(self, scales=((128, 32), (256, 64), (512, 128)), periods=(), sn=False):
        super().__init__()
        self.discs = nn.ModuleList([STFTDiscriminator(n, h, sn=sn) for n, h in scales]
                                   + [PeriodDiscriminator(p) for p in periods])

    def forward(self, x):
        return [d(x) for d in self.discs]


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


def _haar(x):
    """One Haar analysis level: (B, L) -> low, high (B, L/2)."""
    x = x[:, : x.shape[1] // 2 * 2]
    a, b = x[:, 0::2], x[:, 1::2]
    return (a + b) / 2 ** 0.5, (a - b) / 2 ** 0.5


def wavelet_loss(y, x, levels=3, weights=(0.2, 0.4, 0.4)):
    """Wavelet perceptual loss in the 2023 codec's form (Haar here, db11 there): L1 on the
    low band, and per high band L1 on the coefficients and on their max-pooled magnitudes,
    with the target's smaller half of each band set to zero (only salient detail counts)."""
    loss = 0.0
    for i in range(levels):
        y, yh = _haar(y)
        x, xh = _haar(x)
        thr = xh.abs().quantile(0.5, dim=-1, keepdim=True) if xh.shape[-1] < 2**24 else 0
        xh = torch.where(xh.abs() < thr, torch.zeros_like(xh), xh)
        pool = lambda v: F.max_pool1d(v.abs()[:, None], 5, 3)[:, 0]
        loss = loss + weights[i] * ((pool(yh) - pool(xh)).abs().mean() + (yh - xh).abs().mean())
    return loss + (y - x).abs().mean()
