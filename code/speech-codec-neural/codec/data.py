"""Speech segments from a folder of audio files (wav/flac/ogg), resampled once and cached."""
import random
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

EXTS = {'.wav', '.flac', '.ogg', '.mp3'}


def load(path, fs):
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != fs:
        g = gcd(sr, fs)
        x = resample_poly(x, fs // g, sr // g).astype(np.float32)
    return x


def build_cache(src_dirs, out_file, fs=8000, min_rms=1e-3, limit=None):
    """Concatenate all audio into one float16 array + an index of utterances."""
    files = sorted(p for d in src_dirs for p in Path(d).rglob('*') if p.suffix.lower() in EXTS)
    if limit:
        files = files[:limit]
    chunks, index, pos = [], [], 0
    for f in files:
        try:
            x = load(f, fs)
        except Exception:
            continue
        if len(x) < fs or np.sqrt((x ** 2).mean()) < min_rms:
            continue
        x = 0.9 * x / (np.abs(x).max() + 1e-8)
        chunks.append(x.astype(np.float16))
        index.append((pos, len(x)))
        pos += len(x)
    np.save(out_file, np.concatenate(chunks))
    np.save(str(out_file).replace('.npy', '_index.npy'), np.array(index, dtype=np.int64))
    return pos / fs / 3600


class SegmentDataset(torch.utils.data.Dataset):
    def __init__(self, cache_file, seg_len, items_per_epoch=100000, gain_db=(-12, 0)):
        self.audio = np.load(cache_file, mmap_mode='r')
        self.index = np.load(str(cache_file).replace('.npy', '_index.npy'))
        self.seg_len, self.n, self.gain_db = seg_len, items_per_epoch, gain_db

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        start, length = self.index[random.randrange(len(self.index))]
        if length > self.seg_len:
            start += random.randrange(length - self.seg_len)
        x = np.zeros(self.seg_len, np.float32)
        seg = np.asarray(self.audio[start:start + min(length, self.seg_len)], np.float32)
        x[:len(seg)] = seg
        g = 10 ** (random.uniform(*self.gain_db) / 20)
        return torch.from_numpy(x * g)
