"""Direct blur schedule vs SGD with momentum on a Fashion-MNIST MLP (Fig. 9, right).

Run `python mlp.py <sgdm|ell> <hp,...> <epochs> <seed,...> <val|test>`.
`val` trains on 50k training images and scores the 10k held out from them (used to
pick the step size); `test` trains on all 60k and scores the official test set, e.g.
`python mlp.py ell 1 8 1,2,3 test >> mlp_results.jsonl`. Data: the Fashion-MNIST
idx files in ./data (from storage.googleapis.com/tensorflow/tf-keras-datasets/).
Runs on the GPU when one is available.
"""

import gzip
import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, BETA = 128, 0.9


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load(path, offset):
    raw = bytearray(gzip.open(path).read())
    return torch.frombuffer(raw, dtype=torch.uint8)[offset:]


def dataset(split):
    x_tr = load("data/train-images-idx3-ubyte.gz", 16).reshape(-1, 784).float() / 255
    y_tr = load("data/train-labels-idx1-ubyte.gz", 8).long()
    x_te = load("data/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784).float() / 255
    y_te = load("data/t10k-labels-idx1-ubyte.gz", 8).long()
    if split == "val":  # hold out a fixed 10k of the training images
        perm = torch.randperm(60000, generator=torch.Generator().manual_seed(12345))
        x_te, y_te = x_tr[perm[50000:]], y_tr[perm[50000:]]
        x_tr, y_tr = x_tr[perm[:50000]], y_tr[perm[:50000]]
    mu, sd = x_tr.mean(0), x_tr.std() + 1e-6
    norm = lambda x: ((x - mu) / sd).to(DEVICE)
    return norm(x_tr), y_tr.to(DEVICE), norm(x_te), y_te.to(DEVICE)


# ----------------------------------------------------------------------------------------
# Model and the two update rules
# ----------------------------------------------------------------------------------------
def make_model(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10)
    )
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # std sqrt(2 / fan_in)
            nn.init.zeros_(m.bias)
    return model.to(DEVICE)


@torch.no_grad()
def sgdm_step(params, vel, lr):
    """Heavy ball: v <- beta v + g, x <- x - lr v."""
    for p, v in zip(params, vel):
        v.mul_(BETA).add_(p.grad)
        p.sub_(lr * v)


@torch.no_grad()
def blur_step(params, vel, ell):
    """Normalized heavy ball: v <- beta v + (1 - beta) g, x <- x - ell (1 - beta) v/|v|.

    The norm is over all parameters together, so every step has length ell (1 - beta)
    and the blur length is ell.
    """
    for p, v in zip(params, vel):
        v.mul_(BETA).add_(p.grad, alpha=1 - BETA)
    norm = torch.sqrt(sum((v * v).sum() for v in vel)) + 1e-12
    for p, v in zip(params, vel):
        p.sub_(ell * (1 - BETA) * v / norm)


@torch.no_grad()
def evaluate(model, x_tr, y_tr, x_te, y_te):
    acc = (model(x_te).argmax(1) == y_te).double().mean()
    loss = sum(
        F.cross_entropy(model(x_tr[i : i + 5000]), y_tr[i : i + 5000], reduction="sum")
        for i in range(0, len(y_tr), 5000)
    )
    return float(acc), float(loss / len(y_tr))


def run(kind, hp, seed, epochs, data):
    x_tr, y_tr, x_te, y_te = data
    n = len(y_tr)
    model = make_model(seed)
    params = list(model.parameters())
    vel = [torch.zeros_like(p) for p in params]
    order = torch.Generator().manual_seed(100 + seed)
    total, t = epochs * (n // BATCH), 0
    for _ in range(epochs):
        idx = torch.randperm(n, generator=order).to(DEVICE)
        for i in range(0, n - BATCH + 1, BATCH):
            b = idx[i : i + BATCH]
            model.zero_grad()
            F.cross_entropy(model(x_tr[b]), y_tr[b]).backward()
            c = 0.5 * (1 + math.cos(math.pi * t / total))  # cosine schedule
            (sgdm_step if kind == "sgdm" else blur_step)(params, vel, hp * c)
            t += 1
    return evaluate(model, *data)


if __name__ == "__main__":
    kind = sys.argv[1]
    hps = [float(h) for h in sys.argv[2].split(",")]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    seeds = [int(s) for s in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["0"])]
    split = sys.argv[5] if len(sys.argv) > 5 else "test"
    data = dataset(split)
    for hp in hps:
        for s in seeds:
            t0 = time.time()
            acc, loss = run(kind, hp, s, epochs, data)
            loss = loss if math.isfinite(loss) else None  # diverged runs: null in JSON
            row = dict(kind=kind, split=split, hp=hp, seed=s, acc=acc, train_loss=loss)
            print(json.dumps(row | {"sec": round(time.time() - t0)}), flush=True)
