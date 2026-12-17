"""Decode test clips: original, DSP-only MDCT-LPC, and the network. Writes wavs + PESQ/STOI.

    python eval.py --ckpt runs/gru-6k/last.pt --rate 6k --clips test/*.flac --out eval/gru-6k
"""
import argparse, json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from features import coder, config, encode
from nn.model import ExcitationNet

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--rate", default="6k")
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ck = torch.load(a.ckpt, map_location="cpu")
cfg = config(a.rate); SR = cfg["fs"]
net = ExcitationNet(ck["arch"], ck["mastering"], cfg["hop"], cfg["bands"], ck.get("postnet", False))
net.load_state_dict(ck["net"]); net.eval()
stage = coder(a.rate)
try:
    from pesq import pesq
except ImportError:
    pesq = None
from pystoi import stoi

rows = []
for p in a.clips:
    x, sr = sf.read(p, dtype="float32")
    x = resample_poly(x, SR, sr) if sr != SR else x
    x = 0.5 * x / np.abs(x).max()
    f, y_dsp = encode(stage, x.astype(np.float64), SR)
    with torch.no_grad():
        y = net(torch.from_numpy(f)[None])[1].numpy()[0]   # samples 0 .. (T-1)·N
    L = min(len(x), len(y))
    name = Path(p).stem
    r = {"clip": name}
    for tag, z in (("dsp", y_dsp[:L]), ("net", y[:L])):
        sf.write(out / f"{name}__{a.rate}_{tag}.wav", z, SR)
        if pesq:
            r[f"pesq_{tag}"] = round(float(pesq(SR, x[:L], z, "wb" if SR == 16000 else "nb")), 3)
        r[f"stoi_{tag}"] = round(float(stoi(x[:L], z, SR)), 3)
    sf.write(out / f"{name}__orig.wav", x[:L], SR)
    rows.append(r); print(r, flush=True)
mean = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != "clip"}
print("mean", mean)
(out / "metrics.json").write_text(json.dumps({"mean": mean, "clips": rows}, indent=1))
