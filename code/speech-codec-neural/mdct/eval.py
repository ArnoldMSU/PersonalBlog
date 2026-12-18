"""Decode test clips at each bitrate: original, DSP-only (pulses), network. Wavs + PESQ-WB/STOI.

    python eval.py --ckpt runs/gru/last.pt --kbps 3 4 6 8 --clips test/*.flac --out eval/gru
"""
import argparse, json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from features import FS, coder, encode
from nn.model import build_from_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--kbps", nargs="+", type=int, default=[3, 4, 6, 8])
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pulses", default=None, help="v1/v2; default: the checkpoint's")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ck = torch.load(a.ckpt, map_location="cpu")
import features
features.set_version(a.pulses or ck.get("pulses", "v1"))
net = build_from_checkpoint(ck)
net.load_state_dict(ck["net"]); net.eval()
from pesq import pesq
from pystoi import stoi

summary = {}
for k in a.kbps:
    stage, rows = coder(k), []
    for p in a.clips:
        x, sr = sf.read(p, dtype="float32")
        x = resample_poly(x, FS, sr) if sr != FS else x
        x = 0.5 * x / np.abs(x).max()
        f, y_dsp = encode(stage, x.astype(np.float64))
        with torch.no_grad():
            y = net(torch.from_numpy(f)[None])[1].numpy()[0]
        L = min(len(x), len(y), len(y_dsp))
        name, r = Path(p).stem, {"clip": Path(p).stem}
        sf.write(out / f"{name}__orig.wav", x[:L], FS)
        for tag, z in (("dsp", y_dsp[:L]), ("net", y[:L])):
            sf.write(out / f"{name}__{k}kbps_{tag}.wav", z, FS)
            r[f"pesq_{tag}"] = round(float(pesq(FS, x[:L], z, "wb")), 3)
            r[f"stoi_{tag}"] = round(float(stoi(x[:L], z, FS)), 3)
        rows.append(r)
    summary[f"{k}kbps"] = {m: round(float(np.mean([r[m] for r in rows])), 3) for m in rows[0] if m != "clip"}
    print(k, "kbps", summary[f"{k}kbps"], flush=True)
(out / "metrics.json").write_text(json.dumps(summary, indent=1))
