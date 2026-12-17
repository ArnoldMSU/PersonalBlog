"""Training segments, coded on the fly at a random bitrate.

Workers read 16 kHz audio from memory-mapped shards (prep_audio.py), pick a bitrate uniformly
in [kbps_min, kbps_max] and a random level, run the MDCT-LPC encoder (codecflow, CPU, one
thread per worker, ~1 % of real time) and return decoder-side features + audio. Batches go
through pinned memory; the trainer copies them with non_blocking=True (DMA, overlaps compute).
"""
import json
import random
from pathlib import Path

import numpy as np
import torch


class OnTheFlySegments(torch.utils.data.IterableDataset):
    def __init__(self, root, frames, rate="wb8k", kbps=(2.0, 8.0), gain_db=(-12, 0)):
        import features
        self.features, self.rate = features, rate
        self.fs, self.hop, self.bands = (features.config(rate)[k] for k in ("fs", "hop", "bands"))
        assert json.loads((Path(root) / "config.json").read_text())["fs"] == self.fs
        self.frames, self.kbps, self.gain_db = frames, kbps, gain_db
        self.shards = sorted(str(p)[: -len("_index.npy")] for p in Path(root).glob("shard_*_index.npy"))
        assert self.shards, f"no shards in {root}"
        self.weights = [np.load(s + "_index.npy")[:, 1].sum() for s in self.shards]

    def __iter__(self):
        torch.set_num_threads(1)
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(None if wi is None else wi.seed)
        stage = self.features.coder(self.rate)
        open_ = {}
        T, N = self.frames, self.hop
        L = (T + 2) * N           # one frame of context either side
        while True:
            s = rng.choices(self.shards, self.weights)[0]
            if s not in open_:
                open_[s] = [np.load(s + f"_{k}.npy", mmap_mode="r") for k in ("audio", "index")]
            A, I = open_[s]
            a0, n = I[rng.randrange(len(I))]
            if n < L:
                continue
            j = a0 + rng.randrange(n - L + 1)
            x = np.asarray(A[j : j + L], np.float64) * 10 ** (rng.uniform(*self.gain_db) / 20)
            stage.kbps = rng.uniform(*self.kbps)
            f, _ = self.features.encode(stage, x, self.fs, decode=False)
            # coder frame i spans x[(i-1)N : (i+1)N]; frames 1..T lie fully inside x
            yield torch.from_numpy(f[1 : T + 1]), torch.from_numpy(x.astype(np.float32)), stage.kbps
