"""Does BlockGRU drift along a long clip? (CPU)
Decodes whole test clips (state carried for seconds, as at inference) and reports per
second: hidden-state norm per layer, and noise between harmonics (2-6 kHz flatness in voiced
frames, net/orig) for the whole-clip decode vs a decode restarted from zero every R frames
(what training sees)."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
from features import FS, coder, encode
from nn.blockgru import BlockGRU

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--kbps", nargs="+", type=float, default=[4, 8])
ap.add_argument("--restart", type=int, default=16, help="frames per chunk for the restarted decode")
ap.add_argument("--out", required=True)
a = ap.parse_args()
features.set_version("v2")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
c = ck["cfg"]
bw, bl = (int(v) for v in c.get("bg_size", "256,3").split(","))
net = BlockGRU(c["hop"], c["fs"], bw, bl, out=c.get("bg_out", "wave"),
               env_res=c.get("bg_env_res", False), noise_in=c.get("bg_noise", False),
               learn_h0=c.get("bg_h0", False))
net.load_state_dict(ck["net"]); net.eval()
N = c["hop"]


def flat_ratio(t, y, n_fft=512, hop=128):
    def S(v):
        fr = np.lib.stride_tricks.sliding_window_view(v, n_fft)[::hop] * np.hanning(n_fft)
        return np.abs(np.fft.rfft(fr, axis=1)) ** 2
    X, Y = S(t), S(y)
    f = np.fft.rfftfreq(n_fft, 1 / FS)
    e = X.sum(1); lo = X[:, f < 1000].sum(1); hi = X[:, f > 3000].sum(1)
    v = (e > 1e-3 * e.max()) & (lo > 3 * hi)
    if v.sum() < 3:
        return float("nan")
    sel = (f >= 2000) & (f < 6000)
    fl = lambda M: np.mean(np.exp(np.log(M[v][:, sel] + 1e-12).mean(1)) / (M[v][:, sel] + 1e-12).mean(1))
    return float(fl(Y) / fl(X))


res = []
for p in a.clips:
    x, sr = sf.read(p, dtype="float32")
    x = resample_poly(x, FS, sr) if sr != FS else x
    x = (0.5 * x / np.abs(x).max()).astype(np.float64)
    for k in a.kbps:
        f, _ = encode(coder(k), x)
        f = torch.from_numpy(f).float()[None]
        with torch.no_grad():
            net.trace = []
            y = net.generate(f)[0].numpy()
            norms = np.array(net.trace); net.trace = None
            R = a.restart
            parts = [net.generate(f[:, j : j + R + 1])[0].numpy() for j in range(0, f.shape[1] - 1, R)]
            yr = np.concatenate(parts)[: len(y)]
        sec = FS
        rows = []
        for s0 in range(0, len(y) - sec // 2, sec):
            sl = slice(s0, min(len(y), s0 + sec))
            hs = norms[s0 // N : sl.stop // N].mean(0).round(2).tolist() if len(norms) else []
            rows.append({"t_s": s0 / FS, "h_norm_per_layer": hs,
                         "hnoise_whole": flat_ratio(x[sl], y[sl]), "hnoise_restarted": flat_ratio(x[sl], yr[sl])})
        row = {"clip": Path(p).stem, "kbps": k, "seconds": rows}
        print(json.dumps(row), flush=True)
        res.append(row)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
