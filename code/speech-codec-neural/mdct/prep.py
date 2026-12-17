"""Encode a folder of speech with the MDCT-LPC coder and store decoder-side features.

    python prep.py --src DIR [DIR ...] --out data/6k --rate 6k --workers 16

Writes shards of ~2000 utterances: shard_XXX_feats.npy (frames, 481) float16,
shard_XXX_audio.npy (frames·hop,) float16 (utterance padded to frames·hop),
shard_XXX_index.npy (utterances, 2) int64 = (first frame, frames).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import json

from features import coder, config, encode

_stage = None


def work(args):
    path, rate = args
    global _stage
    torch.set_num_threads(1)
    if _stage is None:
        _stage = coder(rate)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    c = config(rate)
    if sr != c["fs"]:
        x = resample_poly(x, c["fs"], sr).astype(np.float32)
    if len(x) < c["fs"]:                         # skip clips under 1 s
        return None
    x = 0.5 * x / (np.abs(x).max() + 1e-6)   # peak -6 dBFS; training adds random gain
    f, _ = encode(_stage, x.astype(np.float64), c["fs"])
    a = np.zeros(len(f) * c["hop"], np.float32)
    a[: len(x)] = x
    return f.astype(np.float16), a.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", default="6k")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(p for s in a.src for e in ("*.flac", "*.wav") for p in Path(s).rglob(e))
    if a.limit:
        files = files[: a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config(a.rate) | {"rate": a.rate}))
    print(len(files), "files", flush=True)
    with Pool(a.workers) as pool:
        for si, i0 in enumerate(range(0, len(files), a.shard)):
            if (out / f"shard_{si:03d}_index.npy").exists():
                continue
            res = [r for r in pool.map(work, [(str(p), a.rate) for p in files[i0 : i0 + a.shard]]) if r]
            n = np.array([len(f) for f, _ in res])
            np.save(out / f"shard_{si:03d}_feats.npy", np.concatenate([f for f, _ in res]))
            np.save(out / f"shard_{si:03d}_audio.npy", np.concatenate([x for _, x in res]))
            np.save(out / f"shard_{si:03d}_index.npy", np.stack([np.cumsum(n) - n, n], 1))
            print(f"shard {si}: {len(res)} utts, {n.sum() / 50 / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
