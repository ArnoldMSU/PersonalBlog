"""Blur schedule vs SGD + momentum, AdamW and SAM on real training tasks.

One run = one task, one method, one tuned value, one seed:

    python bench.py <task> <method> <value> <seed> <val|test>

`val` trains on the training set minus a fixed held-out tenth and scores that tenth
(used to pick the value); `test` trains on the full training set and scores the test
set. Prints one JSON line. Tasks: mnist, fmnist, cifar_resnet, cifar_vit, chargpt.
Methods: sgdm, adamw, sam, blur, blur_block, blur_adam; a _sq suffix squares the
cosine schedule, _hold keeps the peak for half the run, then a cosine tail.
BENCH_WARMUP=0.05 adds a
linear warmup over the first 5% of the run for every method. modal_app.py runs the
grid on Modal GPUs.
"""

import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("/data") if Path("/data").exists() else Path("data")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE = float(os.environ.get("BENCH_SCALE", "1"))  # < 1: smoke test
WARMUP = float(os.environ.get("BENCH_WARMUP", "0"))  # fraction of the run


# ----------------------------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------------------------
class Blur(torch.optim.Optimizer):
    """Normalized heavy ball: the step length is set by the blur length ell.

    v <- beta v + (1 - beta) g,   x <- x - ell (1 - beta) v / ||v||,
    with the norm over all parameters together and ell = ell0 * schedule(t).
    Heavy ball blurs the loss over ell ~ step / (1 - beta); here ell is set directly.
    """

    def __init__(self, params, ell, beta=0.9, wd=0.0):
        super().__init__(params, dict(ell=ell, beta=beta, wd=wd))

    @torch.no_grad()
    def step(self):
        ps = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
        g0 = self.param_groups[0]
        vs = []
        for p in ps:
            st = self.state[p]
            if "v" not in st:
                st["v"] = torch.zeros_like(p)
            d = p.grad + g0["wd"] * p
            st["v"].mul_(g0["beta"]).add_(d, alpha=1 - g0["beta"])
            vs.append(st["v"])
        norm = torch.sqrt(sum((v * v).sum() for v in vs)) + 1e-12
        k = g0["ell"] * (1 - g0["beta"]) / norm
        for p, v in zip(ps, vs):
            p.sub_(k * v)


class BlockBlur(torch.optim.Optimizer):
    """Blur schedule with one blur length per parameter tensor, relative to its scale.

    Each tensor (block) b moves the same relative distance per step:
        u_b = v_b                       (adam=False: momentum of the gradient)
        u_b = m_b / (sqrt(s_b) + eps)   (adam=True: Adam's preconditioned momentum)
        u_b <- u_b + wd * p_b           (decoupled decay, inside the normalization)
        p_b <- p_b - ell (1 - beta) rho_b sqrt(n_b) u_b / ||u_b||,
    with rho_b = max(rms(p_b), RHO_MIN). The loss is then blurred with a product kernel,
    one length ell * rho_b per block, instead of one length for all parameters.
    """

    RHO_MIN = 1e-2

    def __init__(self, params, ell, beta=0.9, beta2=0.999, wd=0.0, adam=False):
        super().__init__(params, dict(ell=ell, beta=beta, beta2=beta2, wd=wd))
        self.adam, self.t = adam, 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        for g in self.param_groups:
            b1, b2 = g["beta"], g["beta2"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "v" not in st:
                    st["v"] = torch.zeros_like(p)
                    if self.adam:
                        st["s"] = torch.zeros_like(p)
                st["v"].mul_(b1).add_(p.grad, alpha=1 - b1)
                if self.adam:
                    st["s"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    s_hat = st["s"] / (1 - b2**self.t)
                    u = st["v"] / (s_hat.sqrt() + 1e-8)
                else:
                    u = st["v"].clone()
                u.add_(p, alpha=g["wd"])
                n = p.numel()
                # tensors, not floats: no GPU sync per parameter
                rho = (p.norm() / math.sqrt(n)).clamp_min(self.RHO_MIN)
                k = g["ell"] * (1 - b1) * math.sqrt(n) * rho / (u.norm() + 1e-12)
                p.sub_(u * k)


class SAM:
    """Sharpness-aware minimization (Foret et al., 2021) around a base optimizer."""

    def __init__(self, params, base, rho=0.05):
        self.params, self.base, self.rho = list(params), base, rho

    @torch.no_grad()
    def perturb(self):
        gs = [p.grad for p in self.params if p.grad is not None]
        norm = torch.sqrt(sum((g * g).sum() for g in gs)) + 1e-12
        self.eps = []
        for p in self.params:
            e = torch.zeros_like(p) if p.grad is None else p.grad * (self.rho / norm)
            p.add_(e)
            self.eps.append(e)

    @torch.no_grad()
    def restore(self):
        for p, e in zip(self.params, self.eps):
            p.sub_(e)


# ----------------------------------------------------------------------------------------
# Tasks: data, model, budget
# ----------------------------------------------------------------------------------------
def vision(name):
    import torchvision as tv
    import torchvision.transforms as T

    if name in ("mnist", "fmnist"):
        cls = tv.datasets.MNIST if name == "mnist" else tv.datasets.FashionMNIST
        tf = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
        return cls(DATA, True, tf, download=True), cls(DATA, False, tf, download=True), tf
    mean, std = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
    aug = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    plain = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    tr = tv.datasets.CIFAR10(DATA, True, aug, download=True)
    te = tv.datasets.CIFAR10(DATA, False, plain, download=True)
    return tr, te, plain


def mlp():
    return nn.Sequential(
        nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )  # fmt: skip


def small_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Linear(128, 10),
    )  # fmt: skip


def resnet18():
    import torchvision as tv

    m = tv.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)  # CIFAR stem
    m.maxpool = nn.Identity()
    return m


class TinyViT(nn.Module):
    """ViT for 32x32 images: patch 4, width 256, 6 layers, 8 heads."""

    def __init__(self, w=256, depth=6, heads=8):
        super().__init__()
        self.patch = nn.Conv2d(3, w, 4, 4)
        self.cls = nn.Parameter(torch.zeros(1, 1, w))
        self.pos = nn.Parameter(torch.randn(1, 65, w) * 0.02)
        layer = nn.TransformerEncoderLayer(
            w, heads, 2 * w, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 10))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        return self.head(self.enc(x)[:, 0])


class CharGPT(nn.Module):
    """Decoder-only transformer on characters: width 256, 6 layers, context 128."""

    def __init__(self, vocab, w=256, depth=6, heads=8, ctx=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, w), nn.Embedding(ctx, w)
        layer = nn.TransformerEncoderLayer(
            w, heads, 4 * w, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, vocab))
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(ctx))

    def forward(self, x):
        n = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(n, device=x.device))
        return self.head(self.enc(h, mask=self.mask[:n, :n], is_causal=True))


TASKS = {
    # name: (model, epochs or steps, batch, weight decay for SGD-type methods)
    "mnist": (mlp, 10, 128, 0.0),
    "fmnist": (small_cnn, 15, 128, 5e-4),
    "cifar_resnet": (resnet18, 50, 256, 5e-4),
    "cifar_vit": (TinyViT, 50, 256, 5e-4),
    "chargpt": (None, 5000, 64, 0.0),
}
SPLIT_SEED = 12345


def loaders(task, split):
    tr, te, plain = vision("cifar" if task.startswith("cifar") else task)
    n = len(tr)
    if split == "val":
        g = torch.Generator().manual_seed(SPLIT_SEED)
        idx = torch.randperm(n, generator=g)
        hold = idx[: n // 10]
        ev = torch.utils.data.Subset(type(tr)(DATA, True, plain), hold.tolist())
        tr = torch.utils.data.Subset(tr, idx[n // 10 :].tolist())
    else:
        ev = te
    b = TASKS[task][2]
    kw = dict(num_workers=8, pin_memory=True, persistent_workers=True)
    return (
        torch.utils.data.DataLoader(tr, b, shuffle=True, drop_last=True, **kw),
        torch.utils.data.DataLoader(ev, 1000, **kw),
    )


def shakespeare(split):
    p = DATA / "tinyshakespeare.txt"
    if not p.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        url = (
            "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
            "data/tinyshakespeare/input.txt"
        )
        urllib.request.urlretrieve(url, p)
    text = p.read_text()
    chars = sorted(set(text))
    ids = torch.tensor([chars.index(c) for c in text])
    n = len(ids)
    # 80% train, 10% validation (tuning), 10% test
    tr, va, te = (
        ids[: int(0.8 * n)],
        ids[int(0.8 * n) : int(0.9 * n)],
        ids[int(0.9 * n) :],
    )
    if split == "test":
        tr = torch.cat([tr, va])
    return tr, (va if split == "val" else te), len(chars)


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def make_opt(method, params, value, wd, total):
    params = list(params)
    method = method.removesuffix("_sq").removesuffix("_hold")  # schedule variants
    if method == "adamw":
        return torch.optim.AdamW(params, lr=value, weight_decay=0.05), value
    if method == "blur":
        return Blur(params, ell=value, beta=0.9, wd=wd), value
    if method in ("blur_block", "blur_adam"):
        # same decoupled decay as AdamW, applied inside the per-block normalization
        opt = BlockBlur(params, ell=value, wd=0.05, adam=method == "blur_adam")
        return opt, value
    base = torch.optim.SGD(params, lr=value, momentum=0.9, weight_decay=wd)
    return base, value


def set_rate(opt, value, frac, power=1, hold=0.0):
    """Cosine decay; power 2 front-loads the step (stable step ~ blur^2 on a blurred
    ripple); hold > 0 keeps the peak for that fraction of the run, then a cosine tail.
    Each shape is the same for every method that uses it."""
    f = max(0.0, (frac - hold) / (1 - hold)) if hold else frac
    c = (0.5 * (1 + math.cos(math.pi * f))) ** power
    if WARMUP > 0 and frac < WARMUP:  # warmup on the real run fraction
        c *= frac / WARMUP  # linear warmup, the same for every method
    for g in opt.param_groups:
        g["ell" if "ell" in g else "lr"] = value * c


def run(task, method, value, seed, split):
    torch.manual_seed(seed)
    t0 = time.time()
    build, budget, bsz, wd = TASKS[task]
    if task == "chargpt":
        tr, ev, vocab = shakespeare(split)
        model = CharGPT(vocab).to(DEV)
        total = max(1, int(budget * SCALE))

        def batches():
            while True:
                i = torch.randint(len(tr) - 129, (bsz,))
                x = torch.stack([tr[j : j + 129] for j in i]).to(DEV)
                yield x[:, :-1], x[:, 1:]

        it = batches()
    else:
        trl, evl = loaders(task, split)
        model = build().to(DEV, memory_format=torch.channels_last)
        total = max(1, int(budget * len(trl) * SCALE))

        def batches():
            while True:
                for x, y in trl:
                    yield x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)

        it = batches()
    opt, _ = make_opt(method, model.parameters(), value, wd, total)
    base = method.removesuffix("_sq").removesuffix("_hold")
    sam = SAM(model.parameters(), opt) if base == "sam" else None
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda")

    def loss_of(x, y):
        with torch.autocast(**amp):
            out = model(x)
            return F.cross_entropy(out.reshape(-1, out.shape[-1]).float(), y.reshape(-1))

    model.train()
    for t in range(total):
        set_rate(
            opt,
            value,
            t / total,
            power=2 if method.endswith("_sq") else 1,
            hold=0.5 if method.endswith("_hold") else 0.0,
        )
        x, y = next(it)
        loss = loss_of(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if sam:
            sam.perturb()
            opt.zero_grad(set_to_none=True)
            loss_of(x, y).backward()
            sam.restore()
        opt.step()
        if not torch.isfinite(loss):
            break
    model.eval()
    with torch.no_grad():
        if task == "chargpt":
            n = (len(ev) - 1) // 128 * 128
            x = ev[:n].view(-1, 128).to(DEV)
            y = ev[1 : n + 1].view(-1, 128).to(DEV)
            score = float(sum(loss_of(a, b) for a, b in zip(x.split(64), y.split(64))))
            score /= len(x.split(64))  # validation loss in nats per character
        else:
            right = sum(
                (model(a.to(DEV)).argmax(1) == b.to(DEV)).sum().item() for a, b in evl
            )
            score = right / len(evl.dataset)
    return dict(
        task=task,
        method=method,
        value=value,
        seed=seed,
        split=split,
        score=score,
        final_loss=float(loss),
        sec=round(time.time() - t0),
    )


if __name__ == "__main__":
    task, method, value, seed, split = sys.argv[1:6]
    print(json.dumps(run(task, method, float(value), int(seed), split)), flush=True)
