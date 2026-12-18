"""Causal recurrent denoiser: ERB band gains everywhere + a residual deep filter below 5 kHz.

Per 10 ms frame the net sees the log ERB energies and the compressed low-band complex spectrum
(both normalized by slow running statistics, so input level does not matter), runs a causal
conv + GRU stack and outputs
  g  in [0, 1]^32           band gains, spread to bins            -> Y = g * X
  c  complex (100 bins x 5) residual deep-filter taps, |c| <= 1   -> Y_lo += sum_k c_k X_lo[t-k]
The output is bounded by the input, so the net can remove but not invent sound.

forward() takes any number of frames and a state, so streaming (one frame at a time) and
training (whole segments) run the same code; test_denoiser.py checks they agree."""
import math

import torch
import torch.nn as nn

import dsp

SIZES = {  # name: (hidden, gru layers)
    "S": (256, 3),   # ~1.4M, phones
    "M": (512, 3),   # ~5.0M
}


def ema(x, m0, a, chunk=64):
    """Running mean y_t = a y_(t-1) + (1-a) x_t over dim 1, from y_(-1) = m0 (B, C).
    Exact, in chunks: one small matmul per 64 frames instead of a Python step per frame.
    Returns (last value, all values (B, T, C))."""
    B, T, C = x.shape
    n = min(chunk, T)
    i = torch.arange(n, device=x.device, dtype=x.dtype)
    W = torch.tril(a ** (i[:, None] - i[None, :]).clamp_min(0)) * (1 - a)      # (n, n)
    decay = a ** (i + 1)                                                    # (n,)
    out, m = [], m0
    for s in range(0, T, n):
        xc = x[:, s:s + n]
        k = xc.shape[1]
        y = torch.einsum("ts,bsc->btc", W[:k, :k], xc) + decay[:k, None] * m[:, None]
        out.append(y)
        m = y[:, -1]
    return m, torch.cat(out, 1)


class Denoiser(nn.Module):
    def __init__(self, size="M", tau_s=1.0):
        super().__init__()
        H, L = SIZES[size]
        self.size, self.H, self.L = size, H, L
        M, Mt = dsp.erb_matrix()
        self.register_buffer("M", M, persistent=False)
        self.register_buffer("Mt", Mt, persistent=False)
        self.alpha = math.exp(-dsp.HOP / dsp.SR / tau_s)       # running-statistics decay per frame
        n_in = dsp.N_ERB + 2 * dsp.DF_BINS + len(dsp.RATES)
        self.conv = nn.Conv1d(n_in, H, 3)                       # causal: 2 past frames + current
        self.norm = nn.LayerNorm(H)
        self.gru = nn.GRU(H, H, L, batch_first=True)
        self.gain = nn.Linear(H, dsp.N_ERB)
        self.df = nn.Linear(H, dsp.DF_BINS * dsp.DF_ORDER * 2)
        nn.init.zeros_(self.df.weight), nn.init.zeros_(self.df.bias)
        nn.init.constant_(self.gain.bias, 3.0)                  # start near pass-through (g = 0.95)

    def init_state(self, B, device):
        z = lambda *s: torch.zeros(*s, device=device)
        return {
            "erb_mean": z(B, dsp.N_ERB) - 6.0,                  # log10 energy, about -60 dB
            "df_pow": z(B, 1) + 1e-6,
            "conv": z(B, self.conv.in_channels, 2),
            "h": z(self.L, B, self.H),
            "x": torch.zeros(B, dsp.DF_ORDER - 1, dsp.DF_BINS, dtype=torch.complex64, device=device),
        }

    def features(self, X, st, rate):
        """X (B, T, F) complex -> (B, T, n_in), updates running statistics in st.
        rate: int or (B,) tensor of sample rates (8000/16000/24000), given as a one-hot."""
        P = X.real ** 2 + X.imag ** 2
        erb = torch.log10(P @ self.M.T + 1e-10)                   # (B, T, 32)
        lo = X[..., :dsp.DF_BINS]
        lo_pow = P[..., :dsp.DF_BINS].mean(-1, keepdim=True)      # (B, T, 1)
        st["erb_mean"], m = ema(erb, st["erb_mean"], self.alpha)
        st["df_pow"], p = ema(lo_pow, st["df_pow"], self.alpha)
        erb_n = (erb - m) / 2.0               # ~ +-1 for +-20 dB
        lo_n = lo / (p.sqrt() + 1e-5)
        lo_n = lo_n * (lo_n.abs() + 1e-6) ** -0.5                 # magnitude compression |.|^0.5
        r = torch.as_tensor(rate, device=X.device).expand(X.shape[0])
        onehot = torch.stack([(r == q).float() for q in dsp.RATES], -1)[:, None].expand(-1, X.shape[1], -1)
        return torch.cat([erb_n, lo_n.real, lo_n.imag, onehot], -1)

    def forward(self, X, state=None, rate=24000):
        """X (B, T, F) complex STFT on the 24 kHz grid (dsp.stft / dsp.stft_at). Returns
        (Y, state, gains); bins above the rate's Nyquist stay zero."""
        B, T, _ = X.shape
        st = dict(state) if state is not None else self.init_state(B, X.device)
        with torch.autocast(X.device.type, enabled=False):         # running stats in fp32
            f = self.features(X, st, rate).transpose(1, 2)         # (B, C, T)
        f = torch.cat([st["conv"], f], -1)
        st["conv"] = f[..., -2:]
        h = torch.relu(self.norm(self.conv(f).transpose(1, 2)))
        h, st["h"] = self.gru(h, st["h"].contiguous())
        return self._heads(X, h, st)

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def _heads(self, X, h, st):
        """Heads and filtering in fp32 (complex math has no bf16)."""
        B, T, _ = X.shape
        h = h.float()
        st["h"] = st["h"].float()
        g = torch.sigmoid(self.gain(h))                           # (B, T, 32)
        Y = X * (g @ self.Mt)
        c = torch.tanh(self.df(h).view(B, T, dsp.DF_BINS, dsp.DF_ORDER, 2))
        c = torch.complex(c[..., 0], c[..., 1]) / math.sqrt(2 * dsp.DF_ORDER)
        lo = torch.cat([st["x"], X[..., :dsp.DF_BINS]], 1)        # (B, K-1+T, 100)
        st["x"] = lo[:, -(dsp.DF_ORDER - 1):]
        win = lo.unfold(1, dsp.DF_ORDER, 1).flip(-1)              # (B, T, 100, K), k=0 is frame t
        Y = torch.cat([Y[..., :dsp.DF_BINS] + (win * c).sum(-1), Y[..., dsp.DF_BINS:]], -1)
        return Y, st, g

    def denoise(self, x, rate=24000):
        """Waveform at 8, 16 or 24 kHz in, waveform out, sample-aligned (the last 10 ms are
        incomplete: streaming outputs them one hop later)."""
        Y, _, _ = self(dsp.stft_at(x, rate), rate=rate)
        return dsp.istft_at(Y, x.shape[-1], rate)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
