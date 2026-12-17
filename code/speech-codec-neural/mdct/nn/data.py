"""Random training segments from prep.py shards (memory-mapped)."""
import random
from pathlib import Path

import numpy as np
import torch

N = 160


class Segments(torch.utils.data.IterableDataset):
    def __init__(self, root, frames, gain_db=(-12, 0)):
        self.frames, self.gain_db = frames, gain_db
        self.shards = sorted(str(p)[: -len("_index.npy")] for p in Path(root).glob("shard_*_index.npy"))
        assert self.shards, f"no shards in {root}"
        self.weights = [np.load(s + "_index.npy")[:, 1].sum() for s in self.shards]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(None if wi is None else wi.seed)
        open_ = {}
        T = self.frames
        while True:
            s = rng.choices(self.shards, self.weights)[0]
            if s not in open_:
                open_[s] = [np.load(s + f"_{k}.npy", mmap_mode="r") for k in ("feats", "audio", "index")]
            F, A, I = open_[s]
            f0, n = I[rng.randrange(len(I))]
            if n < T:
                continue
            j = f0 + rng.randrange(n - T + 1)
            feats = torch.from_numpy(np.asarray(F[j : j + T], np.float32))
            audio = torch.from_numpy(np.asarray(A[j * N : (j + T) * N], np.float32))
            # random level: scales the gain feature (log g) and the audio together
            g = 10 ** (rng.uniform(*self.gain_db) / 20)
            feats[:, -1] += float(np.log(g))
            yield feats, audio * g
