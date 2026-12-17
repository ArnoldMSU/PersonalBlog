"""Data for Fig. 8: gradient descent vs Adam on one rotated quadratic.

Run `python make_adam2d.py`; it writes adam2d.json next to the other figure data.
Both step fields are measured from runs (as in Fig. 5), then split by the Poisson
solver into the closest surface and the swirl that no surface explains.
"""

import math

import torch

from figdata import contours, quantile, save
from geometry import DEVICE, adam, heavy_ball, integrate_2d, linspace, step_field, tensor

# ----------------------------------------------------------------------------------------
# Loss: a quadratic rotated by 20 degrees, Hessian eigenvalues 1 and 0.12
# ----------------------------------------------------------------------------------------
TH = math.radians(20)
C, S = math.cos(TH), math.sin(TH)
A_ALONG, A_ACROSS = 0.12, 1.0


def loss(x, y):
    u, v = C * x + S * y, -S * x + C * y
    return 0.5 * (A_ALONG * u**2 + A_ACROSS * v**2)


def grad(x, y):
    u, v = C * x + S * y, -S * x + C * y
    gu, gv = A_ALONG * u, A_ACROSS * v
    return C * gu - S * gv, S * gu + C * gv


# ----------------------------------------------------------------------------------------
# Step fields from runs, and their split into surface + swirl
# ----------------------------------------------------------------------------------------
EXT, N, LR = 3.0, 41, 0.02
edges = linspace(-EXT, EXT, N + 1)
c = 0.5 * (edges[1:] + edges[:-1])
d = float(c[1] - c[0])
YY, XX = torch.meshgrid(c, c, indexing="ij")
gen = torch.Generator(device=DEVICE).manual_seed(0)
X0 = (
    torch.rand(30000, 2, generator=gen, device=DEVICE, dtype=torch.float64) * 2 - 1
) * EXT


def split(traj):
    field, cnt = step_field(traj, LR, [edges, edges])
    gx, gy, mask = field[0].T, field[1].T, cnt.T >= 5
    phi, res = integrate_2d(gx, gy, d, mask)
    py, px = torch.gradient(phi, spacing=d, dim=(0, 1))
    return gx, gy, phi, px, py, res


def arrows(fx, fy, step=4):
    out = []
    for a in range(2, N, step):
        for b in range(2, N, step):
            if torch.isfinite(fx[a, b]) and torch.isfinite(fy[a, b]):
                out.append([round(float(v), 3) for v in (c[b], c[a], fx[a, b], fy[a, b])])
    return out


def g2(p):
    return torch.stack(grad(p[:, 0], p[:, 1]), dim=1)


LL = loss(XX, YY)
lev = quantile(LL, torch.linspace(0.02, 0.85, 9))
START = tensor([[2.6, -1.6]])
out = {"extent": [-EXT, EXT], "loss": contours(LL, c, c, lev)}
for name, run, path in (
    (
        "gd",
        lambda x: heavy_ball(g2, x, LR, 0.0, 300),
        lambda: heavy_ball(g2, START, LR, 0.0, 400),
    ),
    ("adam", lambda x: adam(grad, x, LR, 300), lambda: adam(grad, START, LR, 400)),
):
    gx, gy, phi, px, py, res = split(run(X0))
    phi = phi - phi.nan_to_num(float("inf")).min()
    out[name] = {
        "field": arrows(gx, gy),
        "surface": contours(phi, c, c, quantile(phi, torch.linspace(0.02, 0.85, 9))),
        "swirl_arrows": arrows(gx - px, gy - py),
        "swirl": round(res, 3),
        "path": [[round(a, 3), round(b, 3)] for a, b in path()[::5, 0].tolist()],
    }
    print(name, "swirl", out[name]["swirl"])
save("adam2d", out)
