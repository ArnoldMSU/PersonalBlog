"""Random crops of clean speech, noise and room responses from 24 kHz int16 shards.

Layout (prep.py writes it):
  root/speech/<set>/shard_###.npy   int16, utterances concatenated
  root/noise/<set>/shard_###.npy    int16, noise clips concatenated
  root/rir/<set>.npy                float16 (n, L), direct peak at sample 24, unit direct energy
The first shard of each speech set is held out for validation (first 10%), so is
noise/<set>/shard_000 (first 10%)."""
import random
from pathlib import Path

import numpy as np
import torch

import dsp


def _shards(d):
    return sorted(str(p) for p in Path(d).glob("shard_*.npy"))


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, root, seconds, max_noises=3, speech_weights=None, noise_weights=None,
                 val=False, seed=0):
        root = Path(root)
        self.seconds, self.K, self.val, self.seed = seconds, max_noises, val, seed
        self.speech = {d.name: _shards(d) for d in sorted((root / "speech").iterdir()) if _shards(d)}
        self.noise = {d.name: _shards(d) for d in sorted((root / "noise").iterdir()) if _shards(d)}
        self.rir_files = sorted(str(p) for p in (root / "rir").glob("*.npy"))
        self.sw = speech_weights or {k: 1.0 for k in self.speech}
        self.nw = noise_weights or {k: 1.0 for k in self.noise}

    def _crop(self, rng, cache, files, n):
        f = files[0] if self.val else rng.choice(files)          # held-out audio is in shard_000
        if f not in cache:
            cache[f] = np.load(f, mmap_mode="r")
        a = cache[f]
        held = len(a) // 10 if f.endswith("shard_000.npy") else 0
        lo, hi = (0, held) if self.val else (held, len(a))
        if hi - lo <= n:
            x = np.zeros(n, np.float32)
            seg = np.asarray(a[lo:hi], np.float32)
            x[: len(seg)] = seg
        else:
            i = rng.randrange(lo, hi - n)
            x = np.asarray(a[i:i + n], np.float32)
        return torch.from_numpy(x / 32768.0)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (wi.id if wi else 0) + (10**6 if self.val else 0))
        cache = {}
        rirs = [np.load(f, mmap_mode="r") for f in self.rir_files]
        n = int(self.seconds * dsp.SR)
        sk, sw = list(self.sw), [self.sw[k] for k in self.sw]
        nk, nw = list(self.nw), [self.nw[k] for k in self.nw]
        L = dsp.SR
        while True:
            speech = self._crop(rng, cache, self.speech[rng.choices(sk, sw)[0]], n)
            echo = self._crop(rng, cache, self.speech[rng.choices(sk, sw)[0]], n)
            k = rng.randint(1, self.K)
            noises = torch.zeros(self.K, n)
            for j in range(k):
                noises[j] = self._crop(rng, cache, self.noise[rng.choices(nk, nw)[0]], n)
            def rir():
                r = rng.choice(rirs)
                h = np.zeros(L, np.float32)
                v = np.asarray(r[rng.randrange(len(r))], np.float32)[:L]
                h[: len(v)] = v
                return torch.from_numpy(h)
            yield speech, noises, rir(), rir(), echo


def loader(root, seconds, batch, workers=8, val=False, **kw):
    ds = Crops(root, seconds, val=val, **kw)
    return torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True,
                                       persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
