"""Data for Fig. 8: gradient descent vs Adam on one tilted valley.

Run `python make_adam2d.py`; it writes adam2d.json next to the other figure data.
Both step fields are measured from runs (as in Fig. 5), then split by the Poisson
solver into the closest surface and the swirl that no surface explains.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry import adam, heavy_ball, integrate_2d, step_field

OUT = Path(__file__).resolve().parents[2] / "src/content/writing/optimizer-geometry/data"


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    print("wrote", name)


def contours(Z, xs, ys, levels):
    """Contour lines as polylines in data coordinates (matplotlib only finds them)."""
    fig, ax = plt.subplots()
    cs = ax.contour(xs, ys, np.ma.masked_invalid(Z), levels=levels)
    lines = [
        [[round(float(a), 3), round(float(b), 3)] for a, b in s[:: max(1, len(s) // 60)]]
        for segs in cs.allsegs
        for s in segs
        if len(s) > 2
    ]
    plt.close(fig)
    return lines


# ----------------------------------------------------------------------------------------
# Loss: a valley tilted by 20 degrees, 8 times steeper across than along
# ----------------------------------------------------------------------------------------
TH = np.radians(20)
C, S = np.cos(TH), np.sin(TH)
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
edges = np.linspace(-EXT, EXT, N + 1)
c = 0.5 * (edges[1:] + edges[:-1])
d = c[1] - c[0]
XX, YY = np.meshgrid(c, c)
rng = np.random.default_rng(0)
X0 = rng.uniform(-EXT, EXT, (30000, 2))


def split(traj):
    F, cnt = step_field(traj, LR, [edges, edges])
    gx, gy, mask = F[0].T, F[1].T, cnt.T >= 5
    phi, res = integrate_2d(gx, gy, d, mask)
    px, py = np.gradient(phi, d, axis=1), np.gradient(phi, d, axis=0)
    return gx, gy, phi, px, py, res


def arrows(fx, fy, step=4):
    out = []
    for a in range(2, N, step):
        for b in range(2, N, step):
            if np.isfinite(fx[a, b]) and np.isfinite(fy[a, b]):
                out.append([round(float(v), 3) for v in (c[b], c[a], fx[a, b], fy[a, b])])
    return out


def r3(p):
    return [[round(float(a), 3), round(float(b), 3)] for a, b in p]


def g2(p):
    return np.stack(grad(p[:, 0], p[:, 1]), axis=1)


LL = loss(XX, YY)
lev = np.quantile(LL, np.linspace(0.02, 0.85, 9))
START = np.array([[2.6, -1.6]])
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
    phi = phi - np.nanmin(phi)
    out[name] = {
        "field": arrows(gx, gy),
        "surface": contours(
            phi, c, c, np.quantile(phi[np.isfinite(phi)], np.linspace(0.02, 0.85, 9))
        ),
        "swirl_arrows": arrows(gx - px, gy - py),
        "swirl": round(float(res), 3),
        "path": r3(path()[::5, 0]),
    }
    print(name, "swirl", out[name]["swirl"])
save("adam2d", out)
