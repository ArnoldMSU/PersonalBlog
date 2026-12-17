"""Training segments with a random bitrate per segment.

Each bitrate has its own folder of pre-coded shards (prep.py). Workers pick a folder at random
(= a bitrate), a random utterance and offset, and return features + the audio from one frame
before to one frame after (needed for the MDCT target). Shards are memory-mapped; batches go
through pinned memory and the trainer copies them with non_blocking=True.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch


class Segments(torch.utils.data.IterableDataset):
    def __init__(self, root, frames, kbps=None, gain_db=(-12, 0)):
        dirs = sorted(d for d in Path(root).iterdir() if (d / "config.json").exists())
        cfgs = [json.loads((d / "config.json").read_text()) for d in dirs]
        keep = [i for i, c in enumerate(cfgs) if kbps is None or c["kbps"] in kbps]
        self.dirs, self.kbps = [str(dirs[i]) for i in keep], [cfgs[i]["kbps"] for i in keep]
        assert self.dirs, f"no bitrate folders in {root}"
        self.fs, self.hop = cfgs[0]["fs"], cfgs[0]["hop"]
        self.frames, self.gain_db = frames, gain_db
        self.shards = {d: sorted(str(p)[: -len("_index.npy")] for p in Path(d).glob("shard_*_index.npy"))
                       for d in self.dirs}

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(None if wi is None else wi.seed)
        open_ = {}
        T, N = self.frames, self.hop
        while True:
            d = rng.choice(self.dirs)                         # random bitrate
            s = rng.choice(self.shards[d])
            if s not in open_:
                open_[s] = [np.load(s + f"_{k}.npy", mmap_mode="r") for k in ("feats", "audio", "index")]
            F, A, I = open_[s]
            f0, n = I[rng.randrange(len(I))]
            if n < T + 2:
                continue
            j = f0 + 1 + rng.randrange(n - T - 1)
            feats = torch.from_numpy(np.asarray(F[j : j + T], np.float32))
            audio = torch.from_numpy(np.asarray(A[(j - 1) * N : (j + T + 1) * N], np.float32))
            g = 10 ** (rng.uniform(*self.gain_db) / 20)       # random level: log g and audio together
            feats[:, 2 * N + N] += float(np.log(g))            # the log g column
            yield feats, audio * g

    def examples(self, clips=2, frames=150, seed=0):
        """The same clips coded at every bitrate, for listening: {kbps: (feats, audio)}.
        Audio is identical across bitrate folders, only the features differ."""
        rng = random.Random(seed)
        d0 = self.dirs[0]
        s = sorted(self.shards[d0])[0].split("/")[-1]
        I = np.load(f"{d0}/{s}_index.npy")
        picks = []
        while len(picks) < clips:
            f0, n = I[rng.randrange(len(I))]
            if n >= frames + 2:
                picks.append(f0 + 1 + rng.randrange(n - frames - 1))
        out, N = {}, self.hop
        for d, k in zip(self.dirs, self.kbps):
            F = np.load(f"{d}/{s}_feats.npy", mmap_mode="r")
            A = np.load(f"{d}/{s}_audio.npy", mmap_mode="r")
            feats = np.stack([F[j : j + frames] for j in picks]).astype(np.float32)
            audio = np.stack([A[(j - 1) * N : (j + frames + 1) * N] for j in picks]).astype(np.float32)
            out[k] = (torch.from_numpy(feats), torch.from_numpy(audio))
        return out
