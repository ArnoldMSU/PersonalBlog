"""Decode the same clips with several checkpoints, for side-by-side listening.

    python scripts/compare.py --clips a.flac b.flac --kbps 3 8 --out eval/compare \
        --model conv=runs/bindec-4m9-mix-gan2/last.pt --model gru_conv=runs/x/last.pt ...

Writes <clip>__orig.wav, <clip>__<k>kbps_dsp.wav and <clip>__<k>kbps_<model>.wav, plus
metrics.json (PESQ-WB, STOI per clip, bitrate and model).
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
from nn.model import build_from_checkpoint
from nn.samplenet import SampleNet

ap = argparse.ArgumentParser()
ap.add_argument("--model", action="append", required=True, help="name=checkpoint")
ap.add_argument("--kbps", nargs="+", type=int, default=[3, 8])
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
from pesq import pesq
from pystoi import stoi


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") == "blockgru":
        from nn.blockgru import BlockGRU
        c = ck["cfg"]
        bw, bl = (int(v) for v in c.get("bg_size", "256,3").split(","))
        net = BlockGRU(c["hop"], c["fs"], bw, bl, out=c.get("bg_out", "wave"),
                       env_res=c.get("bg_env_res", False), noise_in=c.get("bg_noise", False),
                       ortho=False, learn_h0=c.get("bg_h0", False))
        net.load_state_dict(ck["net"]); net.eval()
        return net, c.get("pulses", "v2"), lambda f: net.decode(f)
    if ck.get("arch") == "samplenet":
        c = ck["cfg"]
        ha, hb, head, cond = (int(v) for v in c["size"].split(","))
        net = SampleNet(c["hop"], c["fs"], ha, hb, head, cond, c.get("lpc", "env"),
                        c.get("sn_out", "regress"), c.get("sn_base", "exc"),
                        c.get("band_gain", False), c.get("res_scale", "none"), c.get("cond_norm", False), c.get("sconv", 0),
                        c.get("binconv", False))
        net.load_state_dict(ck["net"]); net.eval()
        return net, c.get("pulses", "v2"), lambda f: net.decode(f)
    net = build_from_checkpoint(ck)
    net.load_state_dict(ck["net"]); net.eval()
    return net, ck.get("pulses", "v1"), lambda f: net(f)[1]


models = {}
for m in a.model:
    name, path = m.split("=", 1)
    models[name] = load(path)

clips = []
for p in a.clips:
    x, sr = sf.read(p, dtype="float32")
    x = resample_poly(x, FS, sr) if sr != FS else x
    clips.append((Path(p).stem, (0.5 * x / np.abs(x).max()).astype(np.float64)))

res = {}
for k in a.kbps:
    for cname, x in clips:
        feats, dsp = {}, None
        for v in sorted({pv for _, pv, _ in models.values()} | {"v2"}):
            features.set_version(v)
            f, y = encode(coder(k), x)
            feats[v] = f
            if v == "v2":
                dsp = y
        ys = {"dsp": dsp}
        for name, (net, pv, run) in models.items():
            with torch.no_grad():
                ys[name] = run(torch.from_numpy(feats[pv]).float()[None]).float().numpy()[0]
        L = min(len(x), *(len(y) for y in ys.values()))
        sf.write(out / f"{cname}__orig.wav", x[:L], FS)
        for name, y in ys.items():
            y = np.clip(y[:L], -1, 1)
            sf.write(out / f"{cname}__{k}kbps_{name}.wav", y, FS)
            r = {"pesq_wb": round(float(pesq(FS, x[:L], y, "wb")), 3),
                 "stoi": round(float(stoi(x[:L], y, FS)), 3)}
            res.setdefault(cname, {}).setdefault(f"{k}kbps", {})[name] = r
            print(cname, k, "kbps", name, r, flush=True)
(out / "metrics.json").write_text(json.dumps(res, indent=1))
