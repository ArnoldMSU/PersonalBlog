"""Split vector quantizer for the LPC envelope: trains the LSF codebooks and compares
them with the scalar LAR quantizer (spectral distortion, bits per frame).

The LSFs come from the same analysis as the MDCT-domain LPC coder (sine window of 2N
samples, lag window). Training speech: LibriTTS-R train-clean-100 (fetch_train.py);
test: the four clips of the write-up (dev-clean speakers, none in training).

    python make_lsf.py   # writes codebooks/lsf-*.pt and data/lsf.json
"""

import json
import math
import pathlib

import numpy as np
import torch
from codecflow.core import DTYPE, device
from make_assets import DATA, load
from make_coders import LAR10, NAMES, lsf_vq

from codecflow import DCTLPC, LAR, LogUniform, dsp

HERE = pathlib.Path(__file__).resolve().parents[1]
BOOKS = HERE / "codebooks"
TRAIN = HERE / "data" / "train" / "train.npz"

# (name, rate, hop, LSF split, bits per sub-vector)
DESIGNS = {
    "nb-24": (8000, 160, (4, 6), (12, 12)),
    "nb-30": (8000, 160, (3, 3, 4), (10, 10, 10)),
    "wb-30": (16000, 320, (3, 3, 4), (10, 10, 10)),
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def analysis(rate, hop):
    """The coder's own LPC analysis (no quantizer needed to compute k)."""
    return DCTLPC(hop=hop, lpc_quant=LAR10, gain_quant=LogUniform(6, 1e-4, 10.0))


def lsf_frames(signal, rate, hop, quiet_db=-50.0):
    """LSFs of the frames that carry speech (silence would crowd the codebook)."""
    st = analysis(rate, hop)
    raw = st.frames(signal)
    e = 10 * torch.log10(raw.pow(2).mean(1) + 1e-12)
    raw = raw[e > e.max() + quiet_db]
    return dsp.a_to_lsf(dsp.k_to_a(st.reflection(raw, rate)))


def training_lsfs(rate, hop):
    d = np.load(TRAIN)
    sig, lens = d["nb" if rate == 8000 else "wb"], d["lens"]
    lens = lens if rate == 16000 else lens // 2
    out, start = [], 0
    for n in lens:
        out.append(
            lsf_frames(torch.from_numpy(sig[start : start + n]).to(DTYPE), rate, hop)
        )
        start += n
    return torch.cat(out)


# --------------------------------------------------------------------------------------
# Training: k-means (LBG with splitting)
# --------------------------------------------------------------------------------------
def nearest(x, book, chunk=65536):
    return torch.cat(
        [torch.cdist(x[i : i + chunk], book).argmin(1) for i in range(0, len(x), chunk)]
    )


def kmeans(x, entries, iters=12, seed=0):
    """LBG: start from the mean, split every entry in two, refine, until `entries`."""
    g = torch.Generator().manual_seed(seed)
    book = x.mean(0, keepdim=True)
    while len(book) < entries:
        jitter = 1e-3 * torch.randn(book.shape, generator=g, dtype=DTYPE).to(x.device)
        book = torch.cat([book + jitter, book - jitter])
        for _ in range(iters):
            idx = nearest(x, book)
            sums = torch.zeros_like(book).index_add_(0, idx, x)
            count = torch.bincount(idx, minlength=len(book)).to(DTYPE)[:, None]
            empty = count[:, 0] == 0
            book = torch.where(empty[:, None], book, sums / count.clamp(min=1))
            if empty.any():  # move empty cells onto random training vectors
                pick = torch.randint(len(x), (int(empty.sum()),), generator=g)
                book[empty] = x[pick.to(x.device)]
    return book


def train(name):
    rate, hop, split, bits = DESIGNS[name]
    x = training_lsfs(rate, hop).to(device())
    print(name, "training vectors:", len(x), flush=True)
    books, start = [], 0
    for size, b in zip(split, bits):
        books.append(kmeans(x[:, start : start + size], 2**b).cpu())
        start += size
    BOOKS.mkdir(exist_ok=True)
    torch.save([b.float() for b in books], BOOKS / f"lsf-{name}.pt")
    return books


def load_vq(name):
    return lsf_vq(name)


# --------------------------------------------------------------------------------------
# Evaluation: spectral distortion on the test clips
# --------------------------------------------------------------------------------------
def log_spectrum(a, points=256):
    """10 log10 |1/A(e^jω)|² on (0, π)."""
    w = math.pi * (torch.arange(points, dtype=DTYPE, device=a.device) + 0.5) / points
    lags = torch.arange(1, a.shape[-1] + 1, dtype=DTYPE, device=a.device)
    ph = torch.outer(w, lags)
    re = 1 - a @ torch.cos(ph).T
    im = a @ torch.sin(ph).T
    return -10 * torch.log10(re**2 + im**2)


def spectral_distortion(k, quant):
    kq = quant.decode(quant.encode(k))
    d = log_spectrum(dsp.k_to_a(k)) - log_spectrum(dsp.k_to_a(kq))
    sd = d.pow(2).mean(1).sqrt()
    return {
        "bits": quant.total_bits(k.shape[1]),
        "sd": round(float(sd.mean()), 3),
        "out2": round(100 * float((sd > 2).double().mean()), 2),
        "out4": round(100 * float((sd > 4).double().mean()), 2),
    }


def test_k(rate, hop):
    st = analysis(rate, hop)
    ks = []
    for n in NAMES:
        raw = st.frames(load(n, rate))
        e = 10 * torch.log10(raw.pow(2).mean(1) + 1e-12)
        ks.append(st.reflection(raw[e > e.max() - 50], rate))
    return torch.cat(ks)


def scalar_lar(bits):
    """LAR bits cut down from the 41-bit LPC-10 table, taking from the largest first."""
    bl = [5, 5, 5, 5, 4, 4, 4, 4, 3, 2]
    while sum(bl) > bits:
        i = max(range(10), key=lambda j: (bl[j], j))
        bl[i] -= 1
    return LAR(bl)


def envelope_db(k, points=401):
    """10 log10 |1/A|² on 0..4 kHz (401 points, ends included), for one frame."""
    a = dsp.k_to_a(k[None])
    w = torch.linspace(0, math.pi, points, dtype=DTYPE)
    lags = torch.arange(1, a.shape[-1] + 1, dtype=DTYPE)
    ph = torch.outer(w, lags)
    re = 1 - a @ torch.cos(ph).T
    im = a @ torch.sin(ph).T
    return (-10 * torch.log10(re**2 + im**2))[0]


def view(compare, clip="en-female", slice_hz=60.0):
    """One voiced frame of a test clip through each quantizer, for the figure."""
    st = analysis(8000, 160)
    raw = st.frames(load(clip))
    k_all = st.reflection(raw, 8000)
    # the loudest frame whose envelope has a clear formant (largest peak-to-mean)
    e = raw.pow(2).mean(1)
    loud = torch.nonzero(e > 0.3 * e.max()).flatten()
    peak = torch.stack(
        [envelope_db(k_all[i]).max() - envelope_db(k_all[i]).mean() for i in loud]
    )
    k = k_all[loud[peak.argmax()]]
    hz = 4000 / math.pi
    env = envelope_db(k)
    top = float(env.max())
    vq = load_vq("nb-30")
    lsf = dsp.a_to_lsf(dsp.k_to_a(k[None]))[0]
    modes = []
    for name, q, key, is_vq in (
        ("split VQ, 30 bits", vq, "VQ nb-30", True),
        ("scalar, 30 bits", scalar_lar(30), "LAR 30", False),
        ("scalar, 41 bits", LAR10, "LAR 41", False),
    ):
        kq = q.decode(q.encode(k[None]))[0]
        envq = envelope_db(kq)
        d = log_spectrum(dsp.k_to_a(k[None])) - log_spectrum(dsp.k_to_a(kq[None]))
        modes.append(
            {
                "name": name,
                "bits": q.total_bits(10),
                "envq": [round(float(v) - top, 2) for v in envq],
                "lsfq": [
                    round(float(v) * hz, 1) for v in dsp.a_to_lsf(dsp.k_to_a(kq[None]))[0]
                ],
                "sd": round(float(d.pow(2).mean().sqrt()), 2),
                "mean": compare[key]["sd"],
                "vq": is_vq,
            }
        )
    book = vq.codebooks[0] * hz
    target = lsf[:3] * hz
    pick = book[torch.cdist(lsf[None, :3], vq.codebooks[0]).argmin()]
    near = (book[:, 2] - target[2]).abs() < slice_hz
    return {
        "f": [round(4000 * i / 400, 2) for i in range(401)],
        "env": [round(float(v) - top, 2) for v in env],
        "lsf": [round(float(v) * hz, 1) for v in lsf],
        "split": list(vq.sizes),
        "bits": list(vq.bit_list),
        "modes": modes,
        "book": {
            "x": [round(float(v), 1) for v in book[near, 0]],
            "y": [round(float(v), 1) for v in book[near, 1]],
        },
        "target": [round(float(v), 1) for v in target[:2]],
        "pick": [round(float(v), 1) for v in pick[:2]],
        "slice": int(slice_hz),
    }


def main(retrain=True):
    out = {"designs": {}, "compare": {}}
    for name in DESIGNS:
        if retrain or not (BOOKS / f"lsf-{name}.pt").exists():
            train(name)
    for rate, hop, tag in ((8000, 160, "nb"), (16000, 320, "wb")):
        k = test_k(rate, hop)
        rows = {"LAR 41": spectral_distortion(k, LAR10)}
        for b in (24, 30, 34):  # scalar LARs at fewer bits
            rows[f"LAR {b}"] = spectral_distortion(k, scalar_lar(b))
        for name in DESIGNS:
            if name.startswith(tag):
                rows[f"VQ {name}"] = spectral_distortion(k, load_vq(name))
        out["compare"][tag] = rows
        for r_, v in rows.items():
            print(tag, r_, v, flush=True)
    for name, (rate, hop, split, bits) in DESIGNS.items():
        out["designs"][name] = {"rate": rate, "split": split, "bits": bits}
    out["view"] = view(out["compare"]["nb"])
    (DATA / "lsf.json").write_text(json.dumps(out))


if __name__ == "__main__":
    import sys

    main(retrain="--eval" not in sys.argv)
