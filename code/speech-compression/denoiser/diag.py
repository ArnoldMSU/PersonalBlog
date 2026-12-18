"""Data and model sanity check on the real shards (CPU). python diag.py --data /vol/denoise [--ckpt runs/M/last.pt]
Prints per-item levels, SNR, room stats; with a checkpoint, feature/hidden/gain statistics and
SI-SDR in/out; writes a few wavs to --out."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import augment
import data
import dsp
import losses
import model
import train

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", default="")
ap.add_argument("--out", default="diag")
a = ap.parse_args()
torch.manual_seed(0)
db = lambda v: 20 * torch.log10(v.pow(2).mean(-1).sqrt() + 1e-12)
ds = data.Crops(a.data, 4.0)
print("speech sets", {k: len(v) for k, v in ds.speech.items()})
print("noise sets", {k: len(v) for k, v in ds.noise.items()}, "rir files", ds.rir_files)
for val in (False, True):
    it = iter(data.loader(a.data, 4.0, 8, workers=0, val=val, seed=3))
    speech, noises, rs, rn, echo = next(it)
    print(f"--- val={val}")
    print("speech dBFS", db(speech).numpy().round(1))
    print("noise dBFS (per source)", db(noises).numpy().round(1).tolist())
    k = rs.abs().argmax(-1)
    e = rs.pow(2)
    drr = 10 * torch.log10(e[:, :48].sum(-1) / (e[:, 48:].sum(-1) + 1e-12))
    print("rir peak idx", k.tolist(), "DRR dB", drr.numpy().round(1))
    g = torch.Generator().manual_seed(1)
    noisy, target = augment.mix(speech, noises, rs, rn, echo, augment.Aug(), g)
    snr = db(target) - db(noisy - target)
    print("mix: target dBFS", db(target).numpy().round(1), "input SNR vs target", snr.numpy().round(1))
    print("SI-SDR(noisy, target) per item", [round(-losses.si_sdr(noisy[i:i+1], target[i:i+1]).item(), 1) for i in range(8)])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        sf.write(out / f"{'val' if val else 'train'}_{i}_noisy.wav", noisy[i].numpy(), dsp.SR)
        sf.write(out / f"{'val' if val else 'train'}_{i}_target.wav", target[i].numpy(), dsp.SR)
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu")
        net = model.Denoiser(ck.get("size", "M"))
        net.load_state_dict(ck["net"])
        net.eval()
        print("ckpt step", ck.get("step"))
        X = dsp.stft(noisy)
        with torch.no_grad():
            st = net.init_state(8, "cpu")
            f = net.features(X, dict(st), 24000)
            print("features: mean", f.mean().item(), "std", f.std().item(), "absmax", f.abs().max().item(),
                  "nan", torch.isnan(f).any().item())
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            netd, Xd = net.to(dev), X.to(dev)
            for amp in (False, True):
                with torch.autocast(dev, torch.bfloat16, enabled=amp):
                    st = netd.init_state(8, dev)
                    f = netd.features(Xd, dict(st), 24000).transpose(1, 2)
                    f = torch.cat([st["conv"], f], -1)
                    h0 = torch.relu(netd.norm(netd.conv(f).transpose(1, 2)))
                    h1, _ = netd.gru(h0, st["h"])
                    Yd, _, gd = netd(Xd)
                print(f"{dev} amp={amp}: conv-out std {h0.float().std().item():.4f} dtype {h0.dtype}, "
                      f"gru-out std over time {h1.float().std(1).mean().item():.4f} dtype {h1.dtype}, "
                      f"gains std {gd.std().item():.4f} mean {gd.mean().item():.3f}")
            net = netd.cpu()
            Y, _, gains = net(X)
            print("gains: mean", gains.mean().item(), "std over bands/time", gains.std().item(),
                  "min", gains.min().item(), "max", gains.max().item())
            print("gain per band (mean)", gains.mean((0, 1)).numpy().round(2))
            y = dsp.istft(Y, noisy.shape[-1])
            print("SI-SDR in/out", -losses.si_sdr(noisy, target).item(), -losses.si_sdr(y, target).item())
            for n, p in net.named_parameters():
                if n in ("gain.bias", "gain.weight", "df.weight", "conv.weight"):
                    print(n, "absmean", p.abs().mean().item())
            for i in range(3):
                sf.write(out / f"{'val' if val else 'train'}_{i}_denoised.wav", y[i].numpy(), dsp.SR)
