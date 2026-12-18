"""Pulse-code a speech folder once per bitrate and store decoder-side features + audio.

    python prep.py --src DIR --out data/pulses --kbps 3 4 5 6 7 8 --workers 32

The analysis-by-synthesis pulse search costs ~0.15 s per second of audio (CPU), ~25x the bin
coder, so it runs once here instead of in the data loader. Training then draws a random
bitrate per segment from these folders.

Per bitrate: data/pulses/<k>k/shard_XXX_{feats,audio,index}.npy
    feats (frames, 3N+2) float16, audio (frames·N,) float16 at 16 kHz, index (utts, 2)
"""
import argparse, json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from features import FS, HOP, coder, encode

_stages = {}


def work(args):
    path, kbps_list = args
    torch.set_num_threads(1)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != FS:
        x = resample_poly(x, FS, sr).astype(np.float32)
    if len(x) < FS:
        return None
    x = (0.5 * x / (np.abs(x).max() + 1e-6)).astype(np.float64)
    if not kbps_list:                      # audio only: the trainer codes on the GPU
        n = len(x) // HOP
        return {}, x[: n * HOP].astype(np.float16)
    out = {}
    for k in kbps_list:
        st = _stages.setdefault(k, coder(k))
        f, _ = encode(st, x, decode=False)
        out[k] = f.astype(np.float16)
    a = np.zeros(len(next(iter(out.values()))) * HOP, np.float16)
    a[: len(x)] = x
    return out, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kbps", nargs="+", type=int, default=[3, 4, 5, 6, 7, 8])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audio-only", action="store_true",
                    help="store 16 kHz audio shards only (for train.py --on-the-fly --extra-audio)")
    a = ap.parse_args()
    files = sorted(str(p) for s in a.src for e in ("*.flac", "*.wav") for p in Path(s).rglob(e))
    files = files[: a.limit] if a.limit else files
    out = Path(a.out)
    if a.audio_only:
        a.kbps = []
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({"fs": FS, "hop": HOP, "audio_only": True}))
    for k in a.kbps:
        (out / f"{k}k").mkdir(parents=True, exist_ok=True)
        (out / f"{k}k" / "config.json").write_text(json.dumps({"fs": FS, "hop": HOP, "kbps": k}))
    print(len(files), "files", flush=True)
    with Pool(a.workers) as pool:
        for si, i0 in enumerate(range(0, len(files), a.shard)):
            name = f"shard_{si:03d}"
            dirs = [out / f"{k}k" for k in a.kbps] or [out]
            if all((d / f"{name}_index.npy").exists() for d in dirs):
                continue
            res = [r for r in pool.map(work, [(p, a.kbps) for p in files[i0 : i0 + a.shard]]) if r]
            n = np.array([len(x) // HOP for _, x in res])
            index = np.stack([np.cumsum(n) - n, n], 1)
            audio = np.concatenate([x for _, x in res])
            for k, d in zip(a.kbps or [None], dirs):
                if k is not None:
                    np.save(d / f"{name}_feats.npy", np.concatenate([f[k] for f, _ in res]))
                np.save(d / f"{name}_audio.npy", audio)   # same audio in every folder (small)
                np.save(d / f"{name}_index.npy", index)
            print(f"{name}: {len(res)} utts, {n.sum() / 50 / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
