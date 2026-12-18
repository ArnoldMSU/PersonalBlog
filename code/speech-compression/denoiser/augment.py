"""Builds (noisy, target) batches on the GPU from raw clean speech, noise and room responses.

Noisy  = EQ( speech * rir  + noise_mix )      clipped sometimes, random level
Target = EQ( speech * rir_early )             same EQ and level, never clipped
rir_early keeps the direct sound and the first 50 ms, so the net removes noise and the late
tail but never has to make a room sound anechoic. EQ and band limit hit both sides: the
net is not an equalizer and is never asked to invent a missing high band."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import dsp


@dataclass
class Aug:
    snr_db: tuple = (-5.0, 30.0)
    p_clean: float = 0.10          # no noise at all
    p_high_snr: float = 0.20       # SNR in [20, 40] dB
    p_reverb: float = 0.5
    p_noise_reverb: float = 0.3
    early_ms: float = 50.0
    p_eq: float = 0.5
    p_lowpass: float = 0.1
    lowpass_hz: tuple = (6000.0, 11000.0)
    level_dbfs: tuple = (-35.0, -5.0)
    p_clip: float = 0.05
    p_echo: float = 0.2            # echo-canceller residue: another talker, quiet
    echo_db: tuple = (-30.0, -15.0)


def fftconv(x, h):
    """Causal linear convolution, (B, N) * (B, L) -> (B, N)."""
    n = x.shape[-1] + h.shape[-1]
    n = 1 << (n - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)
    return y[..., :x.shape[-1]]


def active_rms(x, frame=480, floor_db=-40.0):
    """RMS over frames within floor_db of the loudest frame (speech-active level)."""
    f = x[..., : x.shape[-1] // frame * frame].unflatten(-1, (-1, frame))
    e = f.pow(2).mean(-1)                                            # (B, frames)
    keep = e > e.amax(-1, keepdim=True) * 10 ** (floor_db / 10)
    return ((e * keep).sum(-1) / keep.sum(-1).clamp_min(1)).sqrt() + 1e-8


def random_eq(B, n, device, g):
    """Smooth random magnitude response: sum of a few random-width bumps in log frequency, +-6 dB."""
    f = torch.linspace(0, 1, n // 2 + 1, device=device)
    logf = torch.log2(f * dsp.SR / 2 + 50.0)
    db = torch.zeros(B, f.numel(), device=device)
    for _ in range(3):
        c = torch.empty(B, 1, device=device).uniform_(6, 13.5, generator=g)   # 64 Hz .. 11 kHz
        w = torch.empty(B, 1, device=device).uniform_(0.5, 2.5, generator=g)
        a = torch.empty(B, 1, device=device).uniform_(-6, 6, generator=g)
        db = db + a * torch.exp(-0.5 * ((logf - c) / w) ** 2)
    return 10 ** (db / 20)


def apply_response(x, H):
    n = x.shape[-1]
    nf = (H.shape[-1] - 1) * 2
    if nf < n:
        H = F.interpolate(H[:, None], size=n // 2 + 1, mode="linear", align_corners=True)[:, 0]
    return torch.fft.irfft(torch.fft.rfft(x) * H, n)


def lowpass(B, n, cut_hz, device):
    f = torch.fft.rfftfreq(n, 1 / dsp.SR).to(device)
    return torch.sigmoid((cut_hz[:, None] - f) / 150.0)              # ~1 kHz soft edge


def early(rir, early_ms):
    """Keep the direct sound and early reflections (RIRs are stored with the direct peak near 0)."""
    n = int(early_ms * dsp.SR / 1000)
    w = torch.ones(rir.shape[-1], device=rir.device)
    w[n:] = 0
    w[n - 120:n] = torch.linspace(1, 0, 120, device=rir.device)     # 5 ms fade
    return rir * w


def mix(speech, noises, rir_s, rir_n, echo, a: Aug, g: torch.Generator):
    """speech (B, N); noises (B, K, N) (zeros where absent); rir_s, rir_n (B, L), unit direct
    sound; echo (B, N) another utterance. Returns noisy, target (B, N)."""
    B, N = speech.shape
    dev = speech.device
    u = lambda *s: torch.rand(*s, device=dev, generator=g)
    uni = lambda lo, hi, *s: lo + (hi - lo) * u(*s)

    rev = (u(B) < a.p_reverb)[:, None]
    wet = fftconv(speech, rir_s)
    target = torch.where(rev, fftconv(speech, early(rir_s, a.early_ms)), speech)
    noisy_speech = torch.where(rev, wet, speech)

    # noise: 1..K sources at random relative levels, sometimes through a room
    rel = 10 ** (uni(-10, 0, B, noises.shape[1]) / 20)
    noise = (noises * rel[..., None]).sum(1)
    nrev = (u(B) < a.p_noise_reverb)[:, None]
    noise = torch.where(nrev, fftconv(noise, rir_n), noise)
    snr = uni(*a.snr_db, B)
    snr = torch.where(u(B) < a.p_high_snr, uni(20, 40, B), snr)
    s_rms, n_rms = active_rms(target), noise.pow(2).mean(-1).sqrt() + 1e-8
    noise = noise * (s_rms / n_rms * 10 ** (-snr / 20))[:, None]
    noise = noise * (u(B) >= a.p_clean)[:, None]
    # echo-canceller residue: a far talker through a short room, quiet
    e_rms = echo.pow(2).mean(-1).sqrt() + 1e-8
    e = fftconv(echo, rir_n[:, : dsp.SR // 4]) * (s_rms / e_rms * 10 ** (uni(*a.echo_db, B) / 20))[:, None]
    noise = noise + e * (u(B) < a.p_echo)[:, None]
    noisy = noisy_speech + noise

    # microphone: EQ and band limit on both sides
    H = torch.where((u(B) < a.p_eq)[:, None], random_eq(B, N, dev, g), torch.ones(1, N // 2 + 1, device=dev))
    lp = lowpass(B, N, uni(*a.lowpass_hz, B), dev)
    H = torch.where((u(B) < a.p_lowpass)[:, None], H * lp, H)
    noisy, target = apply_response(noisy, H), apply_response(target, H)

    # level, then soft clipping on the input only
    gain = 10 ** (uni(*a.level_dbfs, B) / 20) / active_rms(target)
    noisy, target = noisy * gain[:, None], target * gain[:, None]
    clip = (u(B) < a.p_clip)[:, None]
    drive = uni(1.5, 4.0, B)[:, None]
    noisy = torch.where(clip, torch.tanh(noisy * drive) / drive, noisy)
    peak = noisy.abs().amax(-1, keepdim=True).clamp_min(1.0)          # keep inside [-1, 1]
    return noisy / peak, target / peak
