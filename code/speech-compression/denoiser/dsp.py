"""STFT, ERB bands and the deep filter, shared by training, eval and export.

24 kHz, 20 ms sqrt-Hann window, 10 ms hop: 241 bins of 50 Hz. Analysis and synthesis use the
same sqrt-Hann, so with 50% overlap the windows sum to one and unit gains reconstruct exactly
(after one hop of delay)."""
import math

import torch

SR = 24000
WIN = 480          # 20 ms
HOP = 240          # 10 ms
BINS = WIN // 2 + 1
N_ERB = 32
DF_BINS = 100      # 0..4950 Hz get the deep filter
DF_ORDER = 5       # taps over the current and 4 past frames


def window(device=None):
    return torch.hann_window(WIN, periodic=True, device=device).sqrt()


def stft(x):
    """(B, N) -> (B, T, F) complex. Frame t covers samples [t*HOP - HOP, t*HOP + HOP) of the
    input padded with HOP zeros on the left, so the transform is causal."""
    x = torch.nn.functional.pad(x, (HOP, 0))
    X = torch.stft(x, WIN, HOP, WIN, window(x.device), center=False, return_complex=True)
    return X.transpose(1, 2)


def istft(X, length):
    """(B, T, F) complex -> (B, length). Inverse of stft() for unit gains, delay HOP samples."""
    B, T, _ = X.shape
    w = window(X.device)
    frames = torch.fft.irfft(X, n=WIN) * w                           # (B, T, WIN)
    y = torch.nn.functional.fold(frames.transpose(1, 2), (1, (T + 1) * HOP), (1, WIN),
                                 stride=(1, HOP)).reshape(B, -1)
    return y[:, HOP:HOP + length] if y.shape[1] >= HOP + length else \
        torch.nn.functional.pad(y[:, HOP:], (0, HOP + length - y.shape[1]))


def erb_matrix(device=None):
    """(N_ERB, BINS) triangular-ish rectangular bands, equal width on the ERB scale, each band
    at least 2 bins. Rows sum to 1 (band mean); the 0/1 copy spreads band gains to bins (g @ S)."""
    erb = lambda f: 21.4 * math.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    hz = SR / WIN
    edges, lo = [0], 0
    top = erb(SR / 2)
    for b in range(1, N_ERB):
        e = int(round(inv(top * b / N_ERB) / hz))
        e = max(e, edges[-1] + 2)
        edges.append(e)
    edges.append(BINS)
    # if minimum widths pushed edges past the end, squeeze the last bands
    for i in range(len(edges) - 2, 0, -1):
        edges[i] = min(edges[i], edges[i + 1] - 1)
    M = torch.zeros(N_ERB, BINS, device=device)
    for b in range(N_ERB):
        M[b, edges[b]:edges[b + 1]] = 1
    return M / M.sum(1, keepdim=True), M


def deep_filter(X, coefs):
    """X: (B, T, F) complex, coefs: (B, T, DF_BINS, DF_ORDER) complex.
    Y[t, f] = sum_k coefs[t, f, k] * X[t - k, f] for f < DF_BINS; other bins pass through."""
    lo = X[..., :DF_BINS]
    pad = torch.nn.functional.pad(lo.transpose(1, 2), (DF_ORDER - 1, 0))   # (B, F, T+K-1)
    win = pad.unfold(-1, DF_ORDER, 1).flip(-1)                             # (B, F, T, K): k=0 is t
    y = (win.permute(0, 2, 1, 3) * coefs).sum(-1)
    return torch.cat([y, X[..., DF_BINS:]], -1)


RATES = (8000, 16000, 24000)


def n_bins(rate):
    """Bins below Nyquist at `rate`: 81, 161, 241. The 20 ms window keeps 50 Hz bins at every
    rate, so an 8 or 16 kHz signal is the first 81 or 161 bins of the 24 kHz grid."""
    return int(0.02 * rate) // 2 + 1


def stft_at(x, rate):
    """STFT of a signal sampled at `rate`, on the 24 kHz grid: (B, T, 241), bins above Nyquist
    zero, scaled so a tone has the same magnitude at every rate. One model serves 8/16/24 kHz."""
    win, hop = int(0.02 * rate), int(0.01 * rate)
    w = torch.hann_window(win, periodic=True, device=x.device).sqrt()
    x = torch.nn.functional.pad(x, (hop, 0))
    X = torch.stft(x, win, hop, win, w, center=False, return_complex=True).transpose(1, 2)
    X = X * (WIN / win)
    return torch.nn.functional.pad(X, (0, BINS - X.shape[-1]))


def istft_at(X, length, rate):
    win, hop = int(0.02 * rate), int(0.01 * rate)
    X = X[..., :n_bins(rate)] * (win / WIN)
    B, T, _ = X.shape
    w = torch.hann_window(win, periodic=True, device=X.device).sqrt()
    frames = torch.fft.irfft(X, n=win) * w
    y = torch.nn.functional.fold(frames.transpose(1, 2), (1, (T + 1) * hop), (1, win),
                                 stride=(1, hop)).reshape(B, -1)
    y = y[:, hop:hop + length]
    return torch.nn.functional.pad(y, (0, length - y.shape[1]))


def band_limit(X, rate):
    """Zero the bins a `rate` signal cannot have (training: simulate 8/16 kHz input)."""
    k = n_bins(rate)
    return torch.cat([X[..., :k], torch.zeros_like(X[..., k:])], -1)
