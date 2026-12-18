"""One fixed post-filter for the decoder, learned once and shared by every clip, so it
costs no bits: a few small convolutions around the decoded speech plus a soft
compression, fitted to pull decoded speech toward the original.

    y = c · tanh(d · (x + f(x))) / d,   f = conv → tanh → conv → tanh → conv

f is about 4k weights. One filter per sample rate and coder (pulses or bins), shared by
16, 12 and 8 kbps; one fitted on the raw decoded speech (used instead of the AMR chain)
and one on the output of the AMR chain (used after it). Fitted (600 Adam steps on
half-second pieces) on 40 utterances of LibriTTS-R train-clean-100, tested on the
four dev-clean speakers of the write-up. The loss is a multi-resolution log-spectral
distance.

    python make_fixed_post.py               # decodes, fits, writes data/fixed_post.json
    python make_fixed_post.py --clips DIR   # also clips of the test speakers
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from make_assets import DATA, load, numpy
from make_grid import KBPS, SETUPS, bins, post, pulses, score
from make_wideband import NAMES

HERE = Path(__file__).resolve().parents[1]
TRAIN = HERE / "data" / "train"
FILTERS = HERE / "filters"
CODERS = {"bins": bins, "pulses": pulses}
COUNT, SECONDS = 40, 6.0


# --------------------------------------------------------------------------------------
# Data: training utterances through every coder
# --------------------------------------------------------------------------------------
def utterances(tag):
    """COUNT utterances spread over the training split, at most SECONDS long."""
    d = np.load(TRAIN / "train.npz")
    lens = d["lens"] if tag == "wb" else (d["lens"] + 1) // 2
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    rate = SETUPS[tag][0]
    pick = np.linspace(0, len(lens) - 1, COUNT).astype(int)
    out = []
    for i in pick:
        x = d[tag][starts[i] : starts[i] + min(lens[i], int(SECONDS * rate))]
        out.append(x.astype(np.float64))
    return out


def decode_job(args):
    tag, coder, kb = args
    torch.set_num_threads(1)
    rate = SETUPS[tag][0]
    codec = CODERS[coder](tag, kb)
    ys = [numpy(codec(x, rate).audio)[: len(x)] for x in utterances(tag)]
    return args, ys


def decoded(tag, coder):
    """{kbps: [decoded utterances]}, cached in data/train."""
    path = TRAIN / f"decoded-{tag}-{coder}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return {kb: list(d[str(kb)]) for kb in KBPS}
    jobs = [(tag, coder, kb) for kb in KBPS]
    with ProcessPoolExecutor(3) as ex:
        out = {a[2]: ys for a, ys in ex.map(decode_job, jobs)}
    arrays = {str(kb): np.array(v, dtype=object) for kb, v in out.items()}
    np.savez(path, **arrays)
    return out


# --------------------------------------------------------------------------------------
# The filter
# --------------------------------------------------------------------------------------
class FixedPost(torch.nn.Module):
    """x + f(x) through a soft compression; f is three convolutions."""

    def __init__(self, width=12, kernel=31):
        super().__init__()
        pad = kernel // 2
        self.f = torch.nn.Sequential(
            torch.nn.Conv1d(1, width, kernel, padding=pad),
            torch.nn.Tanh(),
            torch.nn.Conv1d(width, width, kernel, padding=pad),
            torch.nn.Tanh(),
            torch.nn.Conv1d(width, 1, kernel, padding=pad),
        )
        torch.nn.init.zeros_(self.f[-1].weight)
        torch.nn.init.zeros_(self.f[-1].bias)
        self.c = torch.nn.Parameter(torch.tensor(1.0))
        self.d = torch.nn.Parameter(torch.tensor(0.1))  # starts almost linear

    def forward(self, x):  # x: (batch, samples), unit RMS
        z = x + self.f(x[:, None])[:, 0]
        return self.c * torch.tanh(self.d * z) / self.d


def spectral_loss(y, x):
    """Log-magnitude distance at three STFT sizes."""
    loss = 0.0
    for n in (128, 256, 512):
        w = torch.hann_window(n, dtype=y.dtype)
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        X = torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (torch.log(Y + 1e-2) - torch.log(X + 1e-2)).abs().mean()
    return loss


def rms(v):
    return math.sqrt(float(np.mean(v**2))) + 1e-9


def fit(pairs, rate, steps=600, seed=0):
    """Fit one filter on (decoded, original) pairs, both at unit RMS."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    model = FixedPost()
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    seg = rate // 2  # half-second pieces
    pairs = [(y, x) for y, x in pairs if len(x) > seg]
    for step in range(steps):
        ys, xs = [], []
        for _ in range(8):
            y, x = pairs[g.integers(len(pairs))]
            i = g.integers(0, len(x) - seg)
            s = rms(x)
            ys.append(y[i : i + seg] / s)
            xs.append(x[i : i + seg] / s)
        y = torch.tensor(np.stack(ys), dtype=torch.float32)
        x = torch.tensor(np.stack(xs), dtype=torch.float32)
        loss = spectral_loss(model(y), x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"  step {step} loss {loss.item():.4f}", flush=True)
    return model


def apply(model, y):
    s = rms(y)
    with torch.no_grad():
        out = model(torch.tensor(y / s, dtype=torch.float32)[None])[0].numpy()
    return out * s


# --------------------------------------------------------------------------------------
# Fit and test
# --------------------------------------------------------------------------------------
def main(clips=None):
    FILTERS.mkdir(exist_ok=True)
    rows = []
    for tag, (rate, *_, demo) in SETUPS.items():
        xs_train = utterances(tag)
        xs_test = {n: load(n, rate) for n in NAMES}
        for coder, make in CODERS.items():
            dec = decoded(tag, coder)
            models = {}
            for base in ("raw", "amr"):
                prep = (lambda y: y) if base == "raw" else (lambda y: post(y, rate))
                pairs = [(prep(y), x) for kb in KBPS for y, x in zip(dec[kb], xs_train)]
                print(tag, coder, base, "fitting", flush=True)
                models[base] = fit(pairs, rate)
                path = FILTERS / f"{tag}-{coder}-{base}.pt"
                torch.save(models[base].state_dict(), path)
            for kb in KBPS:
                codec = make(tag, kb)
                ys = {
                    n: numpy(codec(x, rate).audio)[: len(x)] for n, x in xs_test.items()
                }
                outs = {
                    "none": ys,
                    "amr": {n: post(y, rate) for n, y in ys.items()},
                }
                outs["fixed"] = {n: apply(models["raw"], y) for n, y in ys.items()}
                outs["amr + fixed"] = {
                    n: apply(models["amr"], y) for n, y in outs["amr"].items()
                }
                row = {"rate": tag, "coder": coder, "kbps": kb}
                for k, v in outs.items():
                    q = [score(xs_test[n], v[n], rate) for n in xs_test]
                    row[k] = round(float(np.mean(q)), 2)
                rows.append(row)
                print(row, flush=True)
                if clips:
                    for k in ("amr", "amr + fixed", "fixed"):
                        z = outs[k][demo]
                        name = k.replace(" + ", "-")
                        path = f"{clips}/{tag}-{coder}-{kb}k-{name}.wav"
                        sf.write(path, 0.9 * z / np.abs(z).max(), rate)
    (DATA / "fixed_post.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
