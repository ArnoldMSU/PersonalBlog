"""Pulse coding on the fly, batched on the GPU, inside the training loop.

All frames of all segments in a batch go through the coder in one call: frames are
independent (no long-term predictor), so a (B, T) batch is just B·T frames. Each segment gets
its own random bitrate; segments with the same bitrate are coded together (one call per rate).
Runs in float64 and gives the reference bits exactly: the pursuit never builds the
(frames, N, positions) atom tensor (correlations are plain matmuls) and only the rough
ranking of the ~43k pitch trains runs in float32. float32 throughout (CODECFLOW_FP32=1)
is faster but picks other pulses in up to 87 % of 8 kbps frames and loses ~1.4 dB SNR.

    coder = OnTheFlyCoder(kbps=(3, 4, 5, 6, 7, 8), device="cuda")
    feats, kbps = coder(audio)    # audio (B, (T+2)·N) -> feats (B, T, 3N+2)
"""
import torch

import features
from codecflow import Context, core


class OnTheFlyCoder:
    def __init__(self, kbps=features.KBPS, device="cuda"):
        self.kbps = tuple(kbps)
        self.stages = {k: features.coder(k) for k in self.kbps}
        self.N, self.device = features.HOP, device

    @torch.no_grad()
    def code(self, frames, k, block=2048):
        """frames (n, 2N) -> features (n, 3N+2) at k kbps, in blocks of frames (bounded memory).
        TF32 is off while coding, so the pulse search picks the same pulses as in float32."""
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return torch.cat([self.__code(frames[i : i + block], k)
                              for i in range(0, len(frames), block)])
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def __code(self, frames, k):
        st = self.stages[k]
        ctx = Context(features.FS, signal=None)
        raw = frames.to(core.DTYPE)
        X = st.forward(raw)
        E = st.encode_envelope(ctx, raw, X)
        g, p, _ = st.code(X, E, features.FS)[:3]
        p = features.feature_p(st, p)
        g = g.reshape(len(E), -1)
        kb = torch.full((len(E), 1), k / 8, dtype=E.dtype, device=E.device)
        return torch.cat([E.log(), p, g.log(), kb], 1).float()

    def __call__(self, audio, rates=None):
        B, L = audio.shape
        N = self.N
        T = L // N - 2
        frames = audio[:, : (T + 1) * N].unfold(-1, 2 * N, N)          # (B, T, 2N)
        if rates is None:
            rates = torch.tensor(self.kbps, device=audio.device)[
                torch.randint(len(self.kbps), (B,), device=audio.device)]
        out = torch.empty(B, T, 3 * N + 2, device=audio.device)
        for k in self.kbps:
            idx = (rates == k).nonzero()[:, 0]
            if len(idx):
                out[idx] = self.code(frames[idx].reshape(-1, 2 * N), k).reshape(len(idx), T, -1)
        return out, rates
