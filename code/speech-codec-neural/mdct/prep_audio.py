"""Resample a speech folder once to 16 kHz and store memory-mapped shards (no coding):
features are made on the fly at a random bitrate during training (nn/data.py).

    python prep_audio.py --src DIR --out data/audio16k --fs 16000 --workers 16

shard_XXX_audio.npy float16 (all utterances, peak -6 dBFS), shard_XXX_index.npy (start, length)
"""
import argparse, json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FS = 16000


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != FS:
        x = resample_poly(x, FS, sr).astype(np.float32)
    if len(x) < FS:
        return None
    return (0.5 * x / (np.abs(x).max() + 1e-6)).astype(np.float16)


def main():
    global FS
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    FS = a.fs
    files = sorted(str(p) for s in a.src for e in ("*.flac", "*.wav") for p in Path(s).rglob(e))
    files = files[: a.limit] if a.limit else files
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"fs": FS}))
    with Pool(a.workers, initializer=_set_fs, initargs=(FS,)) as pool:
        for si, i0 in enumerate(range(0, len(files), a.shard)):
            if (out / f"shard_{si:03d}_index.npy").exists():
                continue
            xs = [x for x in pool.map(load, files[i0 : i0 + a.shard]) if x is not None]
            n = np.array([len(x) for x in xs])
            np.save(out / f"shard_{si:03d}_audio.npy", np.concatenate(xs))
            np.save(out / f"shard_{si:03d}_index.npy", np.stack([np.cumsum(n) - n, n], 1))
            print(f"shard {si}: {len(xs)} utts, {n.sum() / FS / 3600:.2f} h", flush=True)


def _set_fs(fs):
    global FS
    FS = fs


if __name__ == "__main__":
    main()
