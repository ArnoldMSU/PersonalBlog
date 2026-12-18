"""The MDCT-domain LPC coders at 24 kHz: companded pulses (v2) and bins with ear
quantization, around 16 kbps, sweeping the frame size and the LPC order.

LibriTTS-R is recorded at 24 kHz, so nothing is resampled. Training speech (LSF
codebooks only): train-clean-100; test: 12 dev-clean clips (the write-up's four plus
eight more speakers), none of them in training.

PESQ has no 24 kHz mode, so the scores are
    pesq_wb   PESQ-WB of the clip resampled to 16 kHz (judges 0-8 kHz only)
    lsd_hi    log-spectral distance (dB) between coded and original in 8-12 kHz,
              the band only a 24 kHz codec carries
    dnsmos    DNSMOS OVRL of the mastered clip (the model listens at 16 kHz)
Every clip goes through the AMR-style post (no learned part) and mastering v4.

    python make_fullband.py fetch    # data/fullband/{train,test}
    python make_fullband.py books    # codebooks/lsf-fb-*.pt
    python make_fullband.py sweep    # data/fullband/sweep.jsonl
    python make_fullband.py clips    # data/fullband/clips/*.wav for the best configs
Workers: FB_WORKERS (default: all cores but one).
"""

import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pesq import pesq
from scipy.signal import resample_poly

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from dnsmos import dnsmos  # noqa: E402
from make_lsf import kmeans, lsf_frames  # noqa: E402
from make_master import VERSIONS  # noqa: E402

from codecflow import (  # noqa: E402
    DCTLPC,
    Codec,
    LogUniform,
    LSFSplitVQ,
    PulseLPC,
    master,
    postprocess,
)
from codecflow.core import DTYPE  # noqa: E402

RATE = 24000
OUT = HERE / "data" / "fullband"
BOOKS = HERE / "codebooks"
ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=mythicinfinity/libritts_r"
    "&config=clean&split={split}&offset={i}&length=1"
)
TEST_ROWS = [835, 386, 1136, 1195]  # the write-up's clips; 8 more are picked below
DEMO = "dev-386"  # en-female, the 16 kHz demo voice
BOOK_DESIGNS = {  # name: (order, split, bits)
    "fb-30": (10, (3, 3, 4), (10, 10, 10)),
    "fb-40": (16, (4, 4, 4, 4), (10, 10, 10, 10)),
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def get(url, tries=6):
    import time

    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2**t)


def row(split, i):
    r = json.loads(get(ROWS.format(split=split, i=i)))["rows"][0]["row"]
    x, sr = sf.read(io.BytesIO(get(r["audio"][0]["src"])))
    x = x.mean(1) if x.ndim > 1 else x
    if sr != RATE:
        x = resample_poly(x, RATE, sr)
    return r["speaker_id"], x


def fetch():
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    names, seen = [], set()
    for i in TEST_ROWS:
        spk, x = row("dev.clean", i)
        sf.write(OUT / "test" / f"dev-{i}.wav", x, RATE, subtype="PCM_16")
        names.append(f"dev-{i}")
        seen.add(spk)
    for i in range(100, 5700, 211):  # eight more speakers, 3.5-9 s
        spk, x = row("dev.clean", i)
        if spk in seen or not 3.5 <= len(x) / RATE <= 9:
            continue
        seen.add(spk)
        sf.write(OUT / "test" / f"dev-{i}.wav", x, RATE, subtype="PCM_16")
        names.append(f"dev-{i}")
        if len(names) == 12:
            break
    (OUT / "test" / "names.json").write_text(json.dumps(names))
    train = []
    for i in np.linspace(0, 33231, 300).astype(int):
        try:
            train.append(row("train.clean.100", int(i))[1].astype(np.float32))
        except Exception as e:
            print("skip", i, e)
    np.savez(OUT / "train.npz", x=np.concatenate(train), lens=[len(t) for t in train])
    print(len(names), "test clips,", len(train), "training utterances")


def test_clips():
    names = json.loads((OUT / "test" / "names.json").read_text())
    out = {}
    for n in names:
        x, _ = sf.read(OUT / "test" / f"{n}.wav")
        out[n] = 0.5 * x / np.abs(x).max()
    return out


# --------------------------------------------------------------------------------------
# LSF codebooks at 24 kHz
# --------------------------------------------------------------------------------------
def books():
    d = np.load(OUT / "train.npz")
    BOOKS.mkdir(exist_ok=True)
    for name, (order, split, bits) in BOOK_DESIGNS.items():
        import make_lsf

        make_lsf.analysis = lambda rate, hop, o=order: DCTLPC(  # noqa: B023
            hop=hop, order=o, gain_quant=LogUniform(6, 1e-4, 10.0)
        )
        vecs, start = [], 0
        for n in d["lens"]:
            sig = torch.from_numpy(d["x"][start : start + n].astype(np.float64))
            vecs.append(lsf_frames(sig.to(DTYPE), RATE, 480))
            start += n
        x = torch.cat(vecs)
        print(name, "training vectors", len(x), flush=True)
        cb, s = [], 0
        for size, b in zip(split, bits):
            cb.append(kmeans(x[:, s : s + size], 2**b).float())
            s += size
        torch.save(cb, BOOKS / f"lsf-{name}.pt")


def vq(name):
    return LSFSplitVQ([b.to(torch.float64) for b in torch.load(BOOKS / f"lsf-{name}.pt")])


# --------------------------------------------------------------------------------------
# Coders
# --------------------------------------------------------------------------------------
def coder(kind, kbps, hop, book="fb-30", bands=4, bark=0.5, alpha=0.7):
    order = BOOK_DESIGNS[book][0]
    common = dict(hop=hop, kbps=kbps, order=order, lpc_quant=vq(book), shape=1.6)
    if kind == "bins-ear":
        stage = DCTLPC(
            gain_quant=LogUniform(5, 1e-5, 10.0),
            noise_fill=0.5,
            bands=bands,
            compand=16.0,
            bark=1.0,
            mask=0.5,
            **common,
        )
    else:  # companded pulses, v2
        stage = PulseLPC(
            gain_quant=LogUniform(6, 1e-5, 100.0),
            noise_fill=0.0,
            noise_bits=0,
            amp_bits=3,
            scale_quant=None,
            weight=0.5,
            domain="folded",
            alpha=alpha,
            bark=bark,
            **common,
        )
    return Codec([stage], kind)


def opus(x, kbps):
    """Opus at 24 kHz through ffmpeg (fullband, VoIP mode), as a reference."""
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d, "a.wav"), Path(d, "a.opus"), Path(d, "b.wav")
        sf.write(src, x, RATE, subtype="PCM_16")
        q = ["ffmpeg", "-loglevel", "error", "-y", "-i"]
        subprocess.run(q + [str(src), "-c:a", "libopus", "-b:a", f"{kbps}k",
                            "-application", "voip", str(enc)], check=True)
        subprocess.run(q + [str(enc), "-ar", str(RATE), str(dec)], check=True)
        y, _ = sf.read(dec)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


# --------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------
def lsd_band(x, y, lo=8000, hi=12000, n=1024):
    w = torch.hann_window(n, dtype=torch.float64)
    X = torch.stft(torch.tensor(x), n, n // 4, window=w, return_complex=True).abs()
    Y = torch.stft(torch.tensor(y), n, n // 4, window=w, return_complex=True).abs()
    f = torch.fft.rfftfreq(n, 1 / RATE)
    band = (f >= lo) & (f < hi)
    e = X.pow(2).sum(0)
    keep = e > e.max() * 1e-4  # frames with speech
    d = 10 * torch.log10(X[band][:, keep].pow(2) + 1e-10) - 10 * torch.log10(
        Y[band][:, keep].pow(2) + 1e-10
    )
    return float(d.pow(2).mean(0).sqrt().mean())


def run(y, x):
    """Post, master and scores of one decoded clip."""
    p = postprocess(y, RATE, order=16, tilt=0).numpy()[: len(x)]
    m = master(p, RATE, **VERSIONS["master-v4"]).numpy()[: len(x)]
    to16 = lambda v: resample_poly(v, 2, 3)  # noqa: E731
    return m, {
        "pesq_dry": pesq(16000, to16(x), to16(y), "wb"),
        "pesq_wb": pesq(16000, to16(x), to16(p), "wb"),
        "pesq_master": pesq(16000, to16(x), to16(m), "wb"),
        "lsd_hi": lsd_band(x, p),
        "dnsmos": dnsmos(m, RATE)["ovrl"],
    }


def job(args):
    torch.set_num_threads(1)
    cfg, name = args
    x = test_clips()[name]
    if cfg["kind"] == "opus":
        y = opus(x, cfg["kbps"])
    else:
        c = {k: v for k, v in cfg.items() if k != "kind"}
        y = coder(cfg["kind"], **c)(x, RATE).audio.numpy()[: len(x)]
    _, s = run(y, x)
    return cfg, s


def grid():
    cfgs = []
    for kind in ("pulses-v2", "bins-ear"):
        for kbps in (24, 16, 12):
            for hop in (240, 480, 720, 960):  # 10, 20, 30, 40 ms
                for book in ("fb-30", "fb-40"):
                    cfgs.append(dict(kind=kind, kbps=kbps, hop=hop, book=book))
    # second-order knobs at the headline rate and frame
    for b in (0.0, 1.0):
        cfgs.append(dict(kind="pulses-v2", kbps=16, hop=480, book="fb-30", bark=b))
    for a in (0.6, 0.8):
        cfgs.append(dict(kind="pulses-v2", kbps=16, hop=480, book="fb-30", alpha=a))
    for bands in (1, 8):
        cfgs.append(dict(kind="bins-ear", kbps=16, hop=480, book="fb-30", bands=bands))
    if shutil.which("ffmpeg"):
        cfgs += [dict(kind="opus", kbps=k) for k in (24, 16, 12)]
    return cfgs


def sweep():
    names = list(test_clips())
    done = set()
    path = OUT / "sweep.jsonl"
    if path.exists():
        done = {json.dumps(json.loads(l)["cfg"], sort_keys=True) for l in open(path)}
    workers = int(os.environ.get("FB_WORKERS", max(1, (os.cpu_count() or 2) - 1)))
    with ProcessPoolExecutor(workers) as pool:
        for cfg in grid():
            key = json.dumps(cfg, sort_keys=True)
            if key in done:
                continue
            res = list(pool.map(job, [(cfg, n) for n in names]))
            mean = {k: round(float(np.mean([s[k] for _, s in res])), 3) for k in res[0][1]}
            line = {"cfg": cfg, **mean}
            with open(path, "a") as f:
                f.write(json.dumps(line) + "\n")
            print(line, flush=True)


def best():
    rows = [json.loads(l) for l in open(OUT / "sweep.jsonl")]
    out = {}
    for r in rows:
        c = r["cfg"]
        if c["kind"] == "opus":
            continue
        key = (c["kind"], c["kbps"])
        if key not in out or r["pesq_wb"] > out[key]["pesq_wb"]:
            out[key] = r
    return out


def clips():
    d = OUT / "clips"
    d.mkdir(parents=True, exist_ok=True)
    x = test_clips()[DEMO]
    loud = lambda v: v * 10 ** (-23 / 20) / (np.sqrt(np.mean(v**2)) + 1e-12)  # noqa: E731
    sf.write(d / "fb-original.wav", loud(x), RATE, subtype="PCM_16")
    for (kind, kbps), r in best().items():
        c = {k: v for k, v in r["cfg"].items() if k != "kind"}
        y = coder(kind, **c)(x, RATE).audio.numpy()[: len(x)]
        m, s = run(y, x)
        z = loud(m)
        assert np.isfinite(z).all() and np.abs(z).max() < 1.0
        sf.write(d / f"fb-{kbps}k-{kind}.wav", z, RATE, subtype="PCM_16")
        print(kind, kbps, r["cfg"], {k: round(v, 2) for k, v in s.items()}, flush=True)
    if shutil.which("ffmpeg"):
        for kbps in (16, 12):
            m, s = run(opus(x, kbps), x)
            sf.write(d / f"fb-{kbps}k-opus.wav", loud(m), RATE, subtype="PCM_16")
    (d / "best.json").write_text(
        json.dumps({f"{k[0]}-{k[1]}": v for k, v in best().items()}, indent=1)
    )


if __name__ == "__main__":
    {"fetch": fetch, "books": books, "sweep": sweep, "clips": clips}[sys.argv[1]]()
