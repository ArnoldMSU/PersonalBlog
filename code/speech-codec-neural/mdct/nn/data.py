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


VAL_UTTS = 128  # the first utterances of shard_000 are held out for validation


class Segments(torch.utils.data.IterableDataset):
    """audio_only=True: yield audio segments only, the trainer codes them on the GPU."""

    def __init__(self, root, frames, kbps=None, gain_db=(-12, 0), audio_only=False,
                 extra_audio=()):
        dirs = sorted(d for d in Path(root).iterdir() if (d / "config.json").exists())
        cfgs = [json.loads((d / "config.json").read_text()) for d in dirs]
        keep = [i for i, c in enumerate(cfgs) if kbps is None or c["kbps"] in kbps]
        self.dirs, self.kbps = [str(dirs[i]) for i in keep], [cfgs[i]["kbps"] for i in keep]
        assert self.dirs, f"no bitrate folders in {root}"
        self.fs, self.hop = cfgs[0]["fs"], cfgs[0]["hop"]
        self.frames, self.gain_db, self.audio_only = frames, gain_db, audio_only
        self.shards = {d: sorted(str(p)[: -len("_index.npy")] for p in Path(d).glob("shard_*_index.npy"))
                       for d in self.dirs}
        # audio-only shard folders (prep.py --audio-only), pooled with the first folder's audio
        extra = sorted(str(p)[: -len("_index.npy")] for r in extra_audio
                       for p in Path(r).glob("shard_*_index.npy"))
        self.shards[self.dirs[0]] = self.shards[self.dirs[0]] + extra if audio_only else self.shards[self.dirs[0]]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(None if wi is None else wi.seed)
        open_ = {}
        T, N = self.frames, self.hop
        while True:
            # random bitrate (audio is the same in every bitrate folder)
            d = self.dirs[0] if self.audio_only else rng.choice(self.dirs)
            s = rng.choice(self.shards[d])
            if s not in open_:
                keys = ("audio", "index") if self.audio_only else ("feats", "audio", "index")
                arrs = [np.load(s + f"_{k}.npy", mmap_mode="r") for k in keys]
                open_[s] = [None] + arrs if self.audio_only else arrs
            F, A, I = open_[s]
            u = rng.randrange(min(VAL_UTTS, len(I) // 4) if s.endswith("shard_000") else 0, len(I))
            f0, n = I[u]
            if n < T + 2:
                continue
            j = f0 + 1 + rng.randrange(n - T - 1)
            audio = torch.from_numpy(np.asarray(A[(j - 1) * N : (j + T + 1) * N], np.float32))
            g = 10 ** (rng.uniform(*self.gain_db) / 20)       # random level: log g and audio together
            if self.audio_only:
                yield audio * g
                continue
            feats = torch.from_numpy(np.asarray(F[j : j + T], np.float32))
            feats[:, 2 * N + N] += float(np.log(g))            # the log g column
            yield feats, audio * g

    def examples(self, clips=2, frames=150):
        """Held-out clips (never trained on) coded at every bitrate: {kbps: (feats, audio)}.
        One clip per held-out utterance, in order; audio is identical across bitrate folders."""
        d0 = self.dirs[0]
        s = sorted(self.shards[d0])[0].split("/")[-1]
        I = np.load(f"{d0}/{s}_index.npy")
        picks = [f0 + 1 for f0, n in I[: min(VAL_UTTS, len(I) // 4)] if n >= frames + 2][:clips]
        out, N = {}, self.hop
        for d, k in zip(self.dirs, self.kbps):
            F = np.load(f"{d}/{s}_feats.npy", mmap_mode="r")
            A = np.load(f"{d}/{s}_audio.npy", mmap_mode="r")
            feats = np.stack([F[j : j + frames] for j in picks]).astype(np.float32)
            audio = np.stack([A[(j - 1) * N : (j + frames + 1) * N] for j in picks]).astype(np.float32)
            out[k] = (torch.from_numpy(feats), torch.from_numpy(audio))
        return out
