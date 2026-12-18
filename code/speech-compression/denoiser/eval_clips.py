"""Listening clips: noisy, ours, speex (-12 and -25 dB) and the clean target, on held-out mixes.

    python eval_clips.py --data /vol/denoise --ckpt runs/M-v2/last.pt --out clips --speex /call/build
--speex points at a folder with aec_cli (built from the call demo's C code); without it speex is skipped."""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import augment
import data
import dsp
import losses
import model
import train


def speex(cli, x, rate):
    with tempfile.TemporaryDirectory() as t:
        m, r, o = (Path(t, n) for n in ("m.f32", "r.f32", "o.f32"))
        x.astype(np.float32).tofile(m)
        np.zeros_like(x, np.float32).tofile(r)
        subprocess.run([str(cli), str(m), str(r), str(o), "300", "2", str(rate)], check=True,
                       capture_output=True)
        y = np.fromfile(o, np.float32).astype(np.float64)
    # speex adds a little delay: align to the input by cross-correlation (lag 0..40 ms)
    n = min(len(x), len(y))
    lags = range(0, int(0.04 * rate))
    c = [np.dot(x[: n - k], y[k:n]) for k in lags]
    k = int(np.argmax(c))
    return np.pad(y[k:], (0, k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speex", default="")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    net = model.Denoiser(ck.get("size", "M"))
    net.load_state_dict(ck["net"])
    net.eval()
    it = iter(data.loader(a.data, a.seconds, 32, workers=0, val=True, seed=11))
    g = torch.Generator().manual_seed(5)
    aug = augment.Aug(p_clean=0.0, p_high_snr=0.0, snr_db=(0.0, 12.0), p_clip=0.0, p_lowpass=0.0)
    noisy, target = augment.mix(*next(it), aug, g)
    # pick the items with the most speech (some held-out crops are mostly pauses)
    order = torch.argsort(augment.active_rms(target) / target.pow(2).mean(-1).sqrt().clamp_min(1e-9))[: a.n]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in (24000, 16000):
        for j, i in enumerate(order.tolist()):
            x24, t24 = noisy[i].numpy().astype(np.float64), target[i].numpy().astype(np.float64)
            x = x24 if rate == 24000 else resample_poly(x24, 2, 3)
            t = t24 if rate == 24000 else resample_poly(t24, 2, 3)
            with torch.no_grad():
                y = net.denoise(torch.tensor(x, dtype=torch.float32)[None], rate)[0].numpy()
            clips = {"1_noisy": x, "2_ours": y, "5_clean": t}
            if a.speex:
                for db in (12, 25):
                    cli = Path(a.speex) / f"aec_cli_{db}"
                    if cli.exists():
                        clips[f"{3 if db == 12 else 4}_speex-{db}dB"] = speex(cli, x, rate)[: len(x)]
            peak = max(np.abs(v).max() for v in clips.values())
            for k, v in clips.items():
                sf.write(out / f"{rate // 1000}k_clip{j + 1}_{k}.wav", v / max(peak, 1e-9) * 0.9, rate,
                         subtype="PCM_16")
            T = torch.tensor(t, dtype=torch.float32)[None]
            sc = {k: -losses.si_sdr(torch.tensor(v, dtype=torch.float32)[None], T, cap_db=100).item()
                  for k, v in clips.items() if k != "5_clean"}
            pq = {k: train.pesq_score(resample_poly(t, 24000, rate), resample_poly(v, 24000, rate), rate)
                  for k, v in clips.items() if k != "5_clean"}
            rows.append((rate, j + 1, sc, pq))
            print(rate, j + 1, {k: f"SI-SDR {sc[k]:.1f} PESQ {pq[k]:.2f}" for k in sc}, flush=True)
    with open(out / "metrics.txt", "w") as f:
        for r in rows:
            f.write(repr(r) + "\n")


if __name__ == "__main__":
    main()
