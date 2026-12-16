"""NumPy port of the DSP half of the 2023 'lpcdct' codec (garch-speech-codec,
branch wavelet_dct_codec_dev, build_lpc_dct_codec + run_lpcdct_codec --no-rnn).

Frame 320 / hop 300 at 8 kHz, trapezoidal overlap-add.
Per frame: peak energy (6 bit), 20-band |DCT| envelope (4 x VQ dim 5, 256 words
= 32 bit, or unquantized), voicing (1 bit), ISPP pulses on voiced frames
(G interleaved groups x P pulses x (b + ceil(log2(320/G))) bit), Gaussian noise
on unvoiced frames. Decoder: x_hat = IDCT(E * DCT(u)), rescaled to the peak.
The trained neural post-network (AIExcitationGenerator) is NOT included:
its weights live only in lpcdct.pth.
"""
import numpy as np
from scipy.fft import dct, idct
from scipy.cluster.vq import kmeans2, vq

N, H, FS = 320, 300, 8000
NB = 20


def frames_of(x):
    n = 1 + max(0, int(np.ceil((len(x) - N) / H)))
    x = np.pad(x, (0, (n - 1) * H + N - len(x)))
    return np.stack([x[i * H:i * H + N] for i in range(n)])


def overlap_add(fr):
    w = np.linspace(0, 1, N - H)
    out = fr.copy()
    out[:-1, H:] = fr[:-1, H:] * (1 - w) + fr[1:, :N - H] * w
    return np.concatenate([out[0], out[1:, N - H:].ravel()])


def envelope(X):
    return np.abs(X).reshape(-1, NB, N // NB).mean(-1)            # area downsample


def up(e):                                                        # area upsample = repeat
    return np.repeat(e, N // NB, axis=-1)


def voicing(fr, thr=0.45):
    v = []
    for f in fr:
        f = f - f.mean()
        e = (f ** 2).sum() + 1e-9
        ac = np.correlate(f, f, 'full')[N - 1:] / e
        v.append(ac[20:161].max() > thr and np.sqrt(e / N) > 1e-3)
    return np.array(v)


def ispp(u, G, P, b):
    u = u / (np.abs(u).max() + 1e-8)
    out = np.zeros_like(u)
    q = 2 ** (b - 1)
    for g in range(G):
        idx = np.arange(g, N, G)
        top = idx[np.argsort(-np.abs(u[idx]))[:P]]
        if b == 1:
            out[top] = np.sign(u[top])
        else:
            out[top] = np.clip(np.round(u[top] * q), -q, q - 1) / q
    return out


def bits_per_frame(voiced, G, P, b):
    pulse = G * P * (b + int(np.ceil(np.log2(N / G))))
    return 6 + 32 + 1 + (pulse if voiced else 0)


ECB = 0.4 / np.arange(1, 64)                                      # 6-bit peak codebook


def qenergy(p):
    return ECB[np.argmin(np.abs(ECB - p))]


def train_vq(envs, k=256, seed=0):
    rng = np.random.default_rng(seed)
    books = []
    le = np.log(envs + 1e-6)
    for c in range(4):
        d = le[:, c * 5:(c + 1) * 5]
        kk = min(k, len(d))
        cb, _ = kmeans2(d, d[rng.choice(len(d), kk, replace=False)], iter=50, minit='matrix', seed=seed)
        books.append(cb)
    return books


def apply_vq(e, books):
    le = np.log(e + 1e-6)
    out = np.concatenate([books[c][vq(le[:, c * 5:(c + 1) * 5], books[c])[0]] for c in range(4)], -1)
    return np.exp(out)


def codec(x, G=4, P=4, b=4, books=None, force_unvoiced=False, seed=0):
    rng = np.random.default_rng(seed)
    fr = frames_of(x)
    voiced = np.zeros(len(fr), bool) if force_unvoiced else voicing(fr)
    out, bits = [], 0
    for f, v in zip(fr, voiced):
        peak = qenergy(np.abs(f).max())
        X = dct(f, norm='ortho')
        e = envelope(X[None])[0]
        if books is not None:
            e = apply_vq(e[None], books)[0]
        E = up(e) + 1e-8
        u = idct(X / E, norm='ortho')
        uh = ispp(u, G, P, b) if v else rng.standard_normal(N)
        y = idct(E * dct(uh, norm='ortho'), norm='ortho')
        y = y * peak / (np.abs(y).max() + 1e-8)
        out.append(y)
        bits += bits_per_frame(v, G, P, b)
    y = overlap_add(np.stack(out))[:len(x)]
    return y, bits / (len(x) / FS), voiced.mean()
