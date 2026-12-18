"""Direct blur schedule vs heavy ball on the 1D loss of Fig. 4 (Fig. 9, left).

Run `python ball.py > ball_results.txt`. Each line: method, hyperparameter, share of
401 starts that end within 0.15 of the global minimum, mean final loss.
"""

import math

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def L(x):
    return (
        0.15 * x * x
        + 0.12 * (1 - torch.cos(12 * x))
        - 0.45 * torch.exp(-((x - 3) ** 2) / (2 * 0.15**2))
        - 0.45 * torch.exp(-((x - 1.6) ** 2) / (2 * 0.15**2))
        - 1.0 * torch.exp(-((x + 1.5) ** 2) / (2 * 0.5**2))
    )


def G(x):
    return (
        0.3 * x
        + 1.44 * torch.sin(12 * x)
        + 0.45 * (x - 3) / 0.15**2 * torch.exp(-((x - 3) ** 2) / (2 * 0.15**2))
        + 0.45 * (x - 1.6) / 0.15**2 * torch.exp(-((x - 1.6) ** 2) / (2 * 0.15**2))
        + 1.0 * (x + 1.5) / 0.25 * torch.exp(-((x + 1.5) ** 2) / (2 * 0.25))
    )


X = torch.linspace(-4.5, 4.5, 401, dtype=torch.float64, device=DEVICE)
T = 3000
beta = 0.9
XMIN = -1.535


def finish(x):
    for _ in range(4000):
        x = x - 0.005 * G(x)
    return x


def hb_cos(eta0):
    x = X.clone()
    v = torch.zeros_like(x)
    for t in range(T):
        eta = eta0 * 0.5 * (1 + math.cos(math.pi * t / T))
        v = beta * v + G(x)
        x = x - eta * (1 - beta) * v
    return finish(x)


def ell_sched(l0):
    x = X.clone()
    v = torch.zeros_like(x)
    for t in range(T):
        l = l0 * (1 - t / T)
        v = beta * v + (1 - beta) * G(x)
        x = x - l * (1 - beta) * torch.sign(
            v
        )  # step length s = l(1-beta) so s/(1-beta)=l
    return finish(x)


def score(x):
    hit = ((x - XMIN).abs() < 0.15).double().mean()
    return round(float(hit), 3), round(float(L(x).mean()), 3)


for e in [0.01, 0.03, 0.1, 0.3, 1.0]:
    print("hb cos eta0", e, *score(hb_cos(e)))
for l in [0.25, 0.5, 1, 1.5, 2, 3]:
    print("ell sched l0", l, *score(ell_sched(l)))
print("--- controls")


def ell_const(l):
    x = X.clone()
    v = torch.zeros_like(x)
    for t in range(T):
        v = beta * v + (1 - beta) * G(x)
        x = x - l * (1 - beta) * torch.sign(v)
    return finish(x)


def hb_const(eta):
    x = X.clone()
    v = torch.zeros_like(x)
    for t in range(T):
        v = beta * v + G(x)
        x = x - eta * (1 - beta) * v
    return finish(x)


for l in [0.05, 0.1, 0.25, 0.5, 1, 2]:
    print("ell const", l, *score(ell_const(l)))
for e in [0.01, 0.03, 0.1, 0.3, 1.0]:
    print("hb const", e, *score(hb_const(e)))
print("--- other optimizers, cosine decay")


def gd_cos(eta0):
    x = X.clone()
    for t in range(T):
        x = x - eta0 * 0.5 * (1 + math.cos(math.pi * t / T)) * G(x)
    return finish(x)


def sam_cos(eta0, rho):
    x = X.clone()
    v = torch.zeros_like(x)
    for t in range(T):
        eta = eta0 * 0.5 * (1 + math.cos(math.pi * t / T))
        g = G(x)
        g = G(x + rho * torch.sign(g))  # 1D: g/|g| is the sign
        v = beta * v + g
        x = x - eta * (1 - beta) * v
    return finish(x)


def adam_cos(eta0, b2=0.999, eps=1e-8):
    x = X.clone()
    m = torch.zeros_like(x)
    s = torch.zeros_like(x)
    for t in range(T):
        eta = eta0 * 0.5 * (1 + math.cos(math.pi * t / T))
        g = G(x)
        m = beta * m + (1 - beta) * g
        s = b2 * s + (1 - b2) * g * g
        mh = m / (1 - beta ** (t + 1))
        sh = s / (1 - b2 ** (t + 1))
        x = x - eta * mh / (sh.sqrt() + eps)
    return finish(x)


for e in [0.01, 0.03, 0.1, 0.3, 1.0]:
    print("gd cos eta0", e, *score(gd_cos(e)))
for e in [0.03, 0.1, 0.3, 1.0]:
    for r in [0.05, 0.1, 0.2, 0.4, 0.8]:
        print("sam cos eta0", e, "rho", r, *score(sam_cos(e, r)))
for e in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    print("adam cos eta0", e, *score(adam_cos(e)))
