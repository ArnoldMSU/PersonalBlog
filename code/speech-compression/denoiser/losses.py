"""Supervised denoising losses.

spectral(): multi-resolution, on power-law compressed spectra |S|^0.3 (magnitude and complex),
with an extra penalty where speech was removed (|Y| < |S|): removing speech costs more than
leaving noise. si_sdr(): scale-invariant SDR, a small waveform-level term."""
import torch


def _spec(x, n_fft):
    w = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x, n_fft, n_fft // 4, window=w, return_complex=True)


def spectral(y, s, scales=(256, 512, 1024), c=0.3, w_cplx=0.3, w_asym=1.0):
    loss = 0.0
    for n in scales:
        Y, S = _spec(y, n), _spec(s, n)
        my, ms = Y.abs().clamp_min(1e-8), S.abs().clamp_min(1e-8)
        cy, cs = my ** c, ms ** c
        mag = (cy - cs).pow(2).mean()
        cplx = (Y / my * cy - S / ms * cs).abs().pow(2).mean()
        asym = torch.relu(cs - cy).pow(2).mean()
        loss = loss + mag + w_cplx * cplx + w_asym * asym
    return loss / len(scales)


def si_sdr(y, s, cap_db=30.0, eps=1e-8):
    """Negative SI-SDR in dB, averaged (lower is better), soft-capped at cap_db:
    -10 log10(|e|^2/|t|^2 + 10^(-cap/10)). Without the cap, items the net already gets
    almost right (clean input) have SI-SDR -> inf and a gradient ~ 1/|e|^2 that swamps the
    batch and pins the net to pass-through (it collapsed to a constant gain that way)."""
    s = s - s.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    a = (y * s).sum(-1, keepdim=True) / (s.pow(2).sum(-1, keepdim=True) + eps)
    t = a * s
    ratio = (y - t).pow(2).sum(-1) / (t.pow(2).sum(-1) + eps)
    return (10 * torch.log10(ratio + 10 ** (-cap_db / 10))).mean()
