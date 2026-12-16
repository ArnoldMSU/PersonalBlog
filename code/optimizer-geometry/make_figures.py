"""Builds the data behind every figure of the post "What surface does your optimizer descend?".

    python make_figures.py            # writes JSON into src/content/writing/optimizer-geometry/data/
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry import (Ripple1D, GolfHole1D, Ripple2D, heavy_ball, adam, step_field,
                      integrate_1d, integrate_2d, blur_1d, blur_2d_grad,
                      local_minima_1d, local_minima_2d)

OUT = Path(__file__).resolve().parents[2] / "src/content/writing/optimizer-geometry/data"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def r(a, k=4):
    return [None if not np.isfinite(v) else round(float(v), k) for v in np.ravel(a)]


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    print("wrote", name)


def contours(Z, xs, ys, levels):
    """Contour lines as polylines in data coordinates (matplotlib only finds them)."""
    fig, ax = plt.subplots()
    cs = ax.contour(xs, ys, np.ma.masked_invalid(Z), levels=levels)
    lines = []
    for segs in cs.allsegs:
        for s in segs:
            if len(s) > 2:
                lines.append([[round(float(a), 3), round(float(b), 3)] for a, b in s[:: max(1, len(s) // 120)]])
    plt.close(fig)
    return lines


# ------------------------------------------------------------ Fig. 1: normals of a 1D surface
L1 = Ripple1D(c=0.35, A=0.08, w=4.0)
x = np.linspace(-2.6, 2.6, 300)
xn = np.linspace(-2.4, 2.4, 17)
save("normals", {"x": r(x), "L": r(L1(x)), "xn": r(xn), "Ln": r(L1(xn)), "g": r(L1.grad(xn))})

# ------------------------------------------------------------ Fig. 3: 1D surface solved from measured steps
L1 = Ripple1D()                     # 17 local minima on [-8, 8]
edges = np.linspace(-6, 6, 241)
xc = 0.5 * (edges[1:] + edges[:-1]); dx = xc[1] - xc[0]
starts = np.linspace(-7, 7, 401)
recon = {}
for name, beta in (("gd", 0.0), ("hb", 0.99)):
    eta = 0.005
    tr = heavy_ball(L1.grad, starts, eta, beta, 3000)[:, :, None]
    F, cnt = step_field(tr, eta, [edges])
    phi = integrate_1d(F[0], dx)
    phi -= np.nanmin(phi)
    recon[name] = {"phi": r(phi), "minima": len(local_minima_1d(phi)), "visited": r(cnt > 0, 0)}
Lx = L1(xc)
save("recon1d", {"x": r(xc), "L": r(Lx - Lx.min()), "minimaL": len(local_minima_1d(Lx)), **recon})

# ------------------------------------------------------------ Fig. 4 and 6: 2D surfaces solved from measured steps
L2 = Ripple2D()
g2 = lambda P: np.stack(L2.grad(P[..., 0], P[..., 1]), -1)
X0 = rng.uniform(-4, 4, (30000, 2))
edges2 = np.linspace(-3, 3, 49)
c2 = 0.5 * (edges2[1:] + edges2[:-1]); d2 = c2[1] - c2[0]
XX, YY = np.meshgrid(c2, c2)
LL = L2(XX, YY)
levels = np.quantile(LL, np.linspace(0.02, 0.9, 14))


def panel(phi, res=None, field=None):
    phi = phi - np.nanmin(phi)
    lev = np.quantile(phi[np.isfinite(phi)], np.linspace(0.02, 0.9, 14))
    i, j = local_minima_2d(phi)
    out = {"lines": contours(phi, c2, c2, lev), "minima": [[round(float(c2[b]), 3), round(float(c2[a]), 3)] for a, b in zip(i, j)]}
    if res is not None:
        out["swirl"] = round(float(res), 3)
    if field is not None:   # leftover swirl arrows (g - grad phi) on a coarse grid
        gx, gy = field
        px, py = np.gradient(phi, d2, axis=1), np.gradient(phi, d2, axis=0)
        rx, ry = gx - px, gy - py
        s = slice(2, None, 4)
        pts = []
        for a in range(XX.shape[0])[s]:
            for b in range(XX.shape[1])[s]:
                if np.isfinite(rx[a, b]) and np.isfinite(ry[a, b]):
                    pts.append([round(float(XX[a, b]), 3), round(float(YY[a, b]), 3), round(float(rx[a, b]), 3), round(float(ry[a, b]), 3)])
        out["arrows"] = pts
    return out


panels = {"L": panel(LL)}
runs = {
    "gd": lambda: heavy_ball(g2, X0, 0.02, 0.0, 300),
    "hb": lambda: heavy_ball(g2, X0, 0.02, 0.9, 300)[10:],
    "rmsprop": lambda: adam(L2.grad, X0, 0.02, 300, b1=0.0),
    "adam": lambda: adam(L2.grad, X0, 0.02, 300),
}
for name, run in runs.items():
    F, cnt = step_field(run(), 0.02, [edges2, edges2])
    gx, gy, mask = F[0].T, F[1].T, cnt.T >= 5
    phi, res = integrate_2d(gx, gy, d2, mask)
    panels[name] = panel(phi, res, (np.where(mask, gx, np.nan), np.where(mask, gy, np.nan)))
for ell in (0.2, 0.4):
    gx, gy = blur_2d_grad(L2.grad, XX, YY, ell)
    phi, res = integrate_2d(gx, gy, d2)
    panels[f"pred{ell}"] = panel(phi, res)
save("recon2d", {"extent": [-3, 3], "panels": panels})
for k, v in panels.items():
    print(k, "minima", len(v["minima"]), "swirl", v.get("swirl"))

# ------------------------------------------------------------ Fig. 5: golf hole
G = GolfHole1D()
xg = np.linspace(-5, 5, 600)
laplace = lambda f, ell: 0.5 * (blur_1d(f, xg, ell, -1) + blur_1d(f, xg, ell, +1))
golf = {"x": r(xg), "L": r(G(xg))}
for ell in (0.15, 0.4, 1.0):
    b = laplace(G, ell)
    golf[f"b{ell}"] = r(b)
    golf[f"m{ell}"] = [round(float(xg[i]), 3) for i in local_minima_1d(b)]
save("golf", golf)
