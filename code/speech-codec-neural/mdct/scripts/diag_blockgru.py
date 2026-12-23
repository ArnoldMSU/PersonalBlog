"""Is BlockGRU (--bg-out exc) really changing our excitation? (CPU)

Per checkpoint, on the fixed sentences at the given bitrates:
  - per layer l: the correction Delta_l added to the excitation, in dB vs e_dsp, overall and
    in 4 bands (0-1, 1-2, 2-4, 4-8 kHz);
  - final excitation vs e_dsp, output waveform vs DSP (dB);
  - output-head and synthesis weights vs their initial values (norm, relative change);
  - layer switched off (its Delta = 0): how much the output changes, and PESQ-WB with/without.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
from features import FS, coder, encode
from nn.blockgru import BlockGRU, BLK
from pesq import pesq

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--kbps", nargs="+", type=float, default=[3, 4, 8])
ap.add_argument("--out", required=True)
a = ap.parse_args()
features.set_version("v2")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
c = ck["cfg"]
bw, bl = (int(v) for v in c.get("bg_size", "256,3").split(","))
mk = lambda: BlockGRU(c["hop"], c["fs"], bw, bl, out=c.get("bg_out", "wave"),
                      env_res=c.get("bg_env_res", False), noise_in=c.get("bg_noise", False),
                       ortho=False, learn_h0=c.get("bg_h0", False))
net = mk(); net.load_state_dict(ck["net"]); net.eval()
torch.manual_seed(0); init = mk()          # same init recipe (heads: small random)
res = {"step": ck.get("step"), "weights": {}, "clips": []}
for name in ("head", "syn", "ana", "ana_e"):
    for l in range(bl):
        w, w0 = getattr(net, name)[l].weight, getattr(init, name)[l].weight
        r = {"norm": float(w.norm()), "init_norm": float(w0.norm())}
        if name != "head":      # deterministic init (DCT): change from the start values
            r["rel_change"] = float((w - w0).norm() / w0.norm())
        res["weights"][f"{name}{l}"] = r

# hook: record each layer's correction (in excitation units, relative to the hop level)
deltas, kill = {}, set()
for l in range(bl):
    def mk_hook(l):
        def hook(mod, inp, out):
            deltas.setdefault(l, []).append(out.detach())
            return torch.zeros_like(out) if l in kill else out
        return hook
    net.syn[l].register_forward_hook(mk_hook(l))

N = c["hop"]
def band_db(dx, ref):
    """dB of dx vs ref in 4 bands (rfft over the whole clip)."""
    X, R = np.abs(np.fft.rfft(dx)) ** 2, np.abs(np.fft.rfft(ref)) ** 2
    f = np.fft.rfftfreq(len(dx), 1 / FS)
    return {f"{lo}-{hi}Hz": float(10 * np.log10(X[(f >= lo) & (f < hi)].sum() / (R[(f >= lo) & (f < hi)].sum() + 1e-20) + 1e-20))
            for lo, hi in ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000))}

for p in a.clips:
    x, sr = sf.read(p, dtype="float32")
    x = resample_poly(x, FS, sr) if sr != FS else x
    x = (0.5 * x / np.abs(x).max()).astype(np.float64)
    for k in a.kbps:
        f, _ = encode(coder(k), x)
        f = torch.from_numpy(f).float()[None]
        with torch.no_grad():
            deltas.clear(); kill.clear()
            y = net.generate(f)[0].numpy()
            d, e, u, env = net.frames(f)
            d, e = d[0, : len(y)].numpy(), e[0, : len(y)].numpy()
            hops = len(y) // N
            lv_e = np.sqrt((e[: hops * N].reshape(hops, N) ** 2).mean(1) + 1e-10)
            row = {"clip": Path(p).stem, "kbps": k}
            tot = 0
            for l in range(bl):     # deltas[l]: list of (1,16) per block, relative units
                dl = torch.cat(deltas[l], 0).numpy().reshape(hops, -1) * lv_e[:, None]
                dl = dl.reshape(-1)
                tot = tot + dl
                row[f"delta{l}_vs_edsp_db"] = float(10 * np.log10((dl ** 2).sum() / (e[: len(dl)] ** 2).sum()))
                row[f"delta{l}_bands_db"] = band_db(dl, e[: len(dl)])
            row["exc_change_vs_edsp_db"] = float(10 * np.log10((tot ** 2).sum() / (e[: len(tot)] ** 2).sum()))
            row["out_vs_dsp_db"] = float(10 * np.log10(((y - d) ** 2).sum() / (d ** 2).sum()))
            t = x[: len(y)]
            row["pesq_net"] = float(pesq(FS, t, y, "wb")); row["pesq_dsp"] = float(pesq(FS, t, d, "wb"))
            for l in range(bl):
                deltas.clear(); kill.clear(); kill.add(l)
                y2 = net.generate(f)[0].numpy()
                row[f"without_layer{l}"] = {"out_change_db": float(10 * np.log10(((y2 - y) ** 2).sum() / (y ** 2).sum())),
                                            "pesq": float(pesq(FS, t, y2, "wb"))}
            kill.clear()
        res["clips"].append(row)
        print(json.dumps(row), flush=True)
print(json.dumps(res["weights"], indent=1))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
