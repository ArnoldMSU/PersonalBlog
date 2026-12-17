"""Direct blur schedule vs SGD with momentum on a Fashion-MNIST MLP (Fig. 9, right).

Run `python mlp.py <sgdm|ell> <hp,...> <epochs> <seed,...> <val|test>`.
`val` trains on 50k training images and scores the 10k held out from them (used to
pick the step size); `test` trains on all 60k and scores the official test set, e.g.
`python mlp.py ell 1 8 1,2,3 test >> mlp_results.jsonl`. Data: the Fashion-MNIST
idx files in ./data (from storage.googleapis.com/tensorflow/tf-keras-datasets/).
"""

import numpy as np, gzip, sys, json, time


def load(p, off):
    return np.frombuffer(gzip.open(p).read(), np.uint8, offset=off)


Xtr = (
    load("data/train-images-idx3-ubyte.gz", 16).reshape(-1, 784).astype(np.float32) / 255
)
ytr = load("data/train-labels-idx1-ubyte.gz", 8)
Xte = load("data/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784).astype(np.float32) / 255
yte = load("data/t10k-labels-idx1-ubyte.gz", 8)
SPLIT = sys.argv[5] if len(sys.argv) > 5 else "test"
if SPLIT == "val":
    perm = np.random.default_rng(12345).permutation(60000)
    Xte, yte = Xtr[perm[50000:]], ytr[perm[50000:]]
    Xtr, ytr = Xtr[perm[:50000]], ytr[perm[:50000]]
N = len(ytr)
mu = Xtr.mean(0)
sd = Xtr.std() + 1e-6
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
B = 128
BETA = 0.9


def init(seed):
    r = np.random.default_rng(seed)
    s = [784, 256, 256, 10]
    return [
        a
        for i in range(3)
        for a in (
            r.normal(0, np.sqrt(2 / s[i]), (s[i], s[i + 1])).astype(np.float32),
            np.zeros(s[i + 1], np.float32),
        )
    ]


def fwd(P, X):
    h1 = np.maximum(X @ P[0] + P[1], 0)
    h2 = np.maximum(h1 @ P[2] + P[3], 0)
    z = h2 @ P[4] + P[5]
    return h1, h2, z


def loss_grad(P, X, y):
    h1, h2, z = fwd(P, X)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    n = len(y)
    l = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p
    d[np.arange(n), y] -= 1
    d /= n
    g5 = h2.T @ d
    g6 = d.sum(0)
    d2 = (d @ P[4].T) * (h2 > 0)
    g3 = h1.T @ d2
    g4 = d2.sum(0)
    d1 = (d2 @ P[2].T) * (h1 > 0)
    return l, [X.T @ d1, d1.sum(0), g3, g4, g5, g6]


def evaluate(P):
    acc = np.mean(fwd(P, Xte)[2].argmax(1) == yte)
    l = np.mean(
        [loss_grad(P, Xtr[i : i + 5000], ytr[i : i + 5000])[0] for i in range(0, N, 5000)]
    )
    return float(acc), float(l)


def run(kind, hp, seed):
    P = init(seed)
    V = [np.zeros_like(p) for p in P]
    r = np.random.default_rng(100 + seed)
    T = EPOCHS * (N // B)
    t = 0
    for ep in range(EPOCHS):
        idx = r.permutation(N)
        for i in range(0, N - B + 1, B):
            b = idx[i : i + B]
            _, G = loss_grad(P, Xtr[b], ytr[b])
            c = 0.5 * (1 + np.cos(np.pi * t / T))
            if kind == "sgdm":
                for k in range(6):
                    V[k] = BETA * V[k] + G[k]
                    P[k] -= hp * c * V[k]
            else:
                for k in range(6):
                    V[k] = BETA * V[k] + (1 - BETA) * G[k]
                nv = np.sqrt(sum((v * v).sum() for v in V)) + 1e-12
                ell = hp * c
                for k in range(6):
                    P[k] -= ell * (1 - BETA) * V[k] / nv
            t += 1
    return evaluate(P)


kind = sys.argv[1]
hps = [float(h) for h in sys.argv[2].split(",")]
seeds = [int(s) for s in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["0"])]
for hp in hps:
    for s in seeds:
        t0 = time.time()
        acc, l = run(kind, hp, s)
        print(
            json.dumps(
                {
                    "kind": kind,
                    "split": SPLIT,
                    "hp": hp,
                    "seed": s,
                    "acc": acc,
                    "train_loss": l,
                    "sec": round(time.time() - t0),
                }
            ),
            flush=True,
        )
