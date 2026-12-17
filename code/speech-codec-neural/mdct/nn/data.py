"""Random training segments from prep.py shards (memory-mapped)."""
import json
import random
from pathlib import Path

import numpy as np
import torch



class Segments(torch.utils.data.IterableDataset):
    def __init__(self, root, frames, gain_db=(-12, 0)):
        self.frames, self.gain_db = frames, gain_db
        roots = root.split(",")   # several bitrates with the same layout -> one model for all
        cfgs = [json.loads((Path(r) / "config.json").read_text()) for r in roots]
        assert all(c["hop"] == cfgs[0]["hop"] and c["bands"] == cfgs[0]["bands"] for c in cfgs)
        self.cfg = cfgs[0]
        self.hop, self.bands = self.cfg["hop"], self.cfg["bands"]
        self.shards = sorted(str(p)[: -len("_index.npy")] for r in roots for p in Path(r).glob("shard_*_index.npy"))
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
            audio = torch.from_numpy(np.asarray(A[j * self.hop : (j + T) * self.hop], np.float32))
            # random level: scales the gain feature (log g) and the audio together
            g = 10 ** (rng.uniform(*self.gain_db) / 20)
            feats[:, -self.bands :] += float(np.log(g))
            yield feats, audio * g
