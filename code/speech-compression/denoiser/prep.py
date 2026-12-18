"""Fetch public speech, noise and room responses and write 24 kHz training shards (data.py layout).

    python prep.py --source dns_noise --out /vol/denoise          # one source per call
    sources: libritts_r (needs --libritts-raw), ears, dns_noise, dns_rir, demand, wham, musan

Licenses: LibriTTS-R CC BY 4.0; DNS Challenge noise/RIR CC BY 4.0 (HF humanify/DNS-Noise);
DEMAND CC BY 4.0; MUSAN CC BY 4.0 (mostly); EARS and WHAM! CC BY-NC 4.0."""
import argparse
import io
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
SHARD = SR * 1800          # 30 minutes per shard


def to24k(x, sr):
    x = np.asarray(x, np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x


class ShardWriter:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.buf, self.n, self.i, self.total = [], 0, len(list(self.out.glob("shard_*.npy"))), 0

    def add(self, x, rms_dbfs=None):
        if rms_dbfs is not None:                         # noise: common level, avoids int16 hiss
            r = np.sqrt(np.mean(x ** 2)) + 1e-9
            x = x * (10 ** (rms_dbfs / 20) / r)
        peak = np.abs(x).max() + 1e-9
        if peak > 0.99:
            x = x * (0.99 / peak)
        self.buf.append((x * 32767).astype(np.int16))
        self.n += len(x)
        self.total += len(x)
        if self.n >= SHARD:
            self.flush()

    def flush(self):
        if self.buf:
            tmp = self.out / f".shard_{self.i:03d}.tmp.npy"            # training may list the folder
            np.save(tmp, np.concatenate(self.buf))                        # meanwhile: rename when whole
            tmp.replace(self.out / f"shard_{self.i:03d}.npy")
            print(self.out, f"shard {self.i}: {self.n / SR / 3600:.2f} h", flush=True)
            self.i, self.buf, self.n = self.i + 1, [], 0

    def close(self):
        self.flush()
        print(self.out, f"total {self.total / SR / 3600:.1f} h", flush=True)


def hf_parquet(repo, prefix):
    """Yield (array, sr) for every row of the repo's parquet files under prefix."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".parquet"))
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset")
        t = pq.read_table(p, columns=["audio"])
        for a in t.column("audio").to_pylist():
            raw = a if isinstance(a, (bytes, bytearray)) else a["bytes"]   # philgzl/* store raw bytes
            x, sr = sf.read(io.BytesIO(raw), always_2d=False)
            yield x, sr
        Path(p).unlink(missing_ok=True)
        print(repo, f, "done", flush=True)


def rir_bank(items, out, limit):
    """Direct peak moved to sample 24, unit direct energy (+-1 ms), 1 s long, float16."""
    bank = []
    for x, sr in items:
        h = to24k(x, sr)
        k = int(np.argmax(np.abs(h)))
        h = h[max(0, k - 24):]
        if len(h) < 600:
            continue
        h = np.pad(h, (24 - min(k, 24), 0))[:SR]
        h = h / (np.sqrt(np.sum(h[:48] ** 2)) + 1e-9)
        bank.append(np.pad(h, (0, SR - len(h))).astype(np.float16))
        if len(bank) >= limit:
            break
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack(bank))
    print(out, len(bank), "RIRs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--libritts-raw", default="/vol/raw/libritts_r")
    ap.add_argument("--rir-limit", type=int, default=30000)
    a = ap.parse_args()
    out = Path(a.out)
    s = a.source
    if s == "libritts_r":
        w = ShardWriter(out / "speech" / s)
        for split in ("train.clean.100", "train.clean.360"):
            for f in sorted(Path(a.libritts_raw, split).glob("*.flac")):
                x, sr = sf.read(f)
                w.add(to24k(x, sr))
        w.close()
    elif s == "ears":
        w = ShardWriter(out / "speech" / s)
        for x, sr in hf_parquet("philgzl/ears", "data/train"):
            w.add(to24k(x, sr))
        w.close()
    elif s == "dns_noise":
        w = ShardWriter(out / "noise" / s)
        for x, sr in hf_parquet("humanify/DNS-Noise", "noise/"):
            w.add(to24k(x, sr), rms_dbfs=-25)
        w.close()
    elif s == "dns_rir":
        rir_bank(hf_parquet("humanify/DNS-Noise", "rir/"), out / "rir" / "dns.npy", a.rir_limit)
    elif s in ("demand", "wham"):
        repo, prefix = {"demand": ("philgzl/demand", "data/48k"), "wham": ("philgzl/wham", "data/train")}[s]
        w = ShardWriter(out / "noise" / s)
        for x, sr in hf_parquet(repo, prefix):
            w.add(to24k(x, sr), rms_dbfs=-25)
        w.close()
    elif s == "musan":
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download("FluidInference/musan", repo_type="dataset",
                                      allow_patterns=["noise/**/*.wav"]))
        for kind in ("noise",):                 # the HF mirror has no music audio
            w = ShardWriter(out / "noise" / f"musan_{kind}")
            for f in sorted((root / kind).rglob("*.wav")):
                x, sr = sf.read(f)
                w.add(to24k(x, sr), rms_dbfs=-25)
            w.close()
    else:
        raise SystemExit(f"unknown source {s}")


if __name__ == "__main__":
    main()
