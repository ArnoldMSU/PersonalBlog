"""Builds the data behind every figure of the post
"What surface does your optimizer descend?".

Run `python make_figures.py`; it writes JSON into
src/content/writing/optimizer-geometry/data/.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry import (
    Ripple1D,
    GolfHole1D,
    Ripple2D,
    heavy_ball,
    adam,
    step_field,
    integrate_1d,
    integrate_2d,
    blur_1d,
    blur_2d_grad,
    local_minima_1d,
    local_minima_2d,
)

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
                lines.append(
                    [
                        [round(float(a), 3), round(float(b), 3)]
                        for a, b in s[:: max(1, len(s) // 60)]
                    ]
                )
    plt.close(fig)
    return lines


# ----------------------------------------------------------------------------------------
# Normals of a 1D surface
# ----------------------------------------------------------------------------------------
L1 = Ripple1D(c=0.35, A=0.08, w=4.0)
x = np.linspace(-2.6, 2.6, 300)
xn = np.linspace(-2.4, 2.4, 9)
save(
    "normals",
    {"x": r(x), "L": r(L1(x)), "xn": r(xn), "Ln": r(L1(xn)), "g": r(L1.grad(xn))},
)

# ----------------------------------------------------------------------------------------
# Hero: one ball without, one with momentum, and the surfaces solved from their steps
# ----------------------------------------------------------------------------------------
L1 = Ripple1D()
ETA1 = 0.01
edges = np.linspace(-5, 5, 201)
xc = 0.5 * (edges[1:] + edges[:-1])
dx = xc[1] - xc[0]
hero = {"x": r(xc), "L": r(L1(xc))}
for name, beta in (("gd", 0.0), ("hb", 0.99)):
    path = heavy_ball(L1.grad, np.array([4.5]), ETA1, beta, 6000)[:, 0]
    keep, last = [0], path[0]
    for i, p in enumerate(path):  # one point every 0.12 of travelled distance
        if abs(p - last) >= 0.12:
            keep.append(i)
            last = p
    keep.append(len(path) - 1)
    # starts beyond the plotted range, and the first 1/(1-beta) steps
    # (while the ball speeds up) are dropped
    tr = heavy_ball(L1.grad, np.linspace(-9, 9, 601), ETA1, beta, 4000)[
        int(round(1 / (1 - beta))) - 1 :, :, None
    ]
    F, cnt = step_field(tr, ETA1, [edges])
    phi = integrate_1d(F[0], dx)
    phi -= np.nanmin(phi)  # a potential is defined up to a constant: put its bottom at 0
    hero[name] = {
        "path": r(path[keep], 3),
        "end": round(float(path[-1]), 3),
        "phi": r(phi),
        "minima": [
            round(float(xc[i]), 3) for i in local_minima_1d(phi) if abs(xc[i]) < 4.6
        ],
    }
hero["minimaL"] = int(
    sum(abs(xc[i]) < 4.6 for i in local_minima_1d(L1(xc)))
)  # wells inside the plotted window
save("hero", hero)

# ----------------------------------------------------------------------------------------
# Fig. 5, 6 and 8: 2D surfaces solved from measured steps
# ----------------------------------------------------------------------------------------
L2 = Ripple2D()
g2 = lambda P: np.stack(L2.grad(P[..., 0], P[..., 1]), -1)
X0 = rng.uniform(-4, 4, (30000, 2))
edges2 = np.linspace(-3, 3, 49)
c2 = 0.5 * (edges2[1:] + edges2[:-1])
d2 = c2[1] - c2[0]
XX, YY = np.meshgrid(c2, c2)
LL = L2(XX, YY)
levels = np.quantile(LL, np.linspace(0.02, 0.9, 14))


def mesh3d(phi, step=2, az=np.radians(-35), el=np.radians(38), zs=0.32):
    """Wireframe quads of a surface, projected and sorted far to near, in a unit box.

    The few grid cells no run visited are filled from their nearest visited
    neighbour (display only).
    """
    from scipy.ndimage import distance_transform_edt

    from scipy.ndimage import gaussian_filter, zoom

    _, (ii, jj) = distance_transform_edt(~np.isfinite(phi), return_indices=True)
    phi = phi[ii, jj]
    # display only: a light blur (0.6 cells) and cubic upsampling by 2, so the
    # wireframe is drawn with smooth, fine cells; minima come from phi itself
    fine = zoom(gaussian_filter(phi, 0.6), 2, order=3)
    xf = np.linspace(XX[0, 0], XX[0, -1], fine.shape[1])
    XF, YF = np.meshgrid(xf, xf)
    P = fine[::step, ::step] - np.nanmin(fine)
    X, Y = XF[::step, ::step], YF[::step, ::step]
    xr = X * np.cos(az) - Y * np.sin(az)
    yr = X * np.sin(az) + Y * np.cos(az)
    sx, sy = xr, P * zs * np.cos(el) + yr * np.sin(el)
    quads = []
    for i in range(P.shape[0] - 1):
        for j in range(P.shape[1] - 1):
            idx = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            if any(not np.isfinite(P[a, b]) for a, b in idx):
                continue
            quads.append(
                (
                    np.mean([yr[a, b] for a, b in idx]),
                    [[float(sx[a, b]), float(sy[a, b])] for a, b in idx],
                )
            )
    quads.sort(key=lambda q: -q[0])
    allp = np.array([p for _, q in quads for p in q])
    lo, hi = allp.min(0), allp.max(0)
    sc = 1 / max(hi - lo)
    i, j = local_minima_2d(phi)
    mins = []
    for a, b in zip(i, j):
        xr0 = XX[a, b] * np.cos(az) - YY[a, b] * np.sin(az)
        yr0 = XX[a, b] * np.sin(az) + YY[a, b] * np.cos(az)
        z0 = (phi[a, b] - np.nanmin(fine)) * zs * np.cos(el) + yr0 * np.sin(el)
        mins.append([round((xr0 - lo[0]) * sc, 4), round((z0 - lo[1]) * sc, 4)])
    return {
        "quads": [
            [[round((x - lo[0]) * sc, 3), round((y - lo[1]) * sc, 3)] for x, y in q]
            for _, q in quads
        ],
        "h": round(float((hi[1] - lo[1]) * sc), 4),
        "w": round(float((hi[0] - lo[0]) * sc), 4),
        "minima": mins,
    }


def panel(phi, res=None, field=None):
    phi = phi - np.nanmin(phi)
    lev = np.quantile(phi[np.isfinite(phi)], np.linspace(0.02, 0.9, 14))
    i, j = local_minima_2d(phi)
    out = {
        "lines": contours(phi, c2, c2, lev),
        "minima": [
            [round(float(c2[b]), 3), round(float(c2[a]), 3)] for a, b in zip(i, j)
        ],
    }
    if res is not None:
        out["swirl"] = round(float(res), 3)
    if field is not None:  # leftover swirl arrows (g - grad phi) on a coarse grid
        gx, gy = field
        px, py = np.gradient(phi, d2, axis=1), np.gradient(phi, d2, axis=0)
        rx, ry = gx - px, gy - py
        s = slice(2, None, 4)
        pts = []
        for a in range(XX.shape[0])[s]:
            for b in range(XX.shape[1])[s]:
                if np.isfinite(rx[a, b]) and np.isfinite(ry[a, b]):
                    pts.append(
                        [
                            round(float(XX[a, b]), 3),
                            round(float(YY[a, b]), 3),
                            round(float(rx[a, b]), 3),
                            round(float(ry[a, b]), 3),
                        ]
                    )
        out["arrows"] = pts
    return out


panels = {"L": panel(LL)}
surfaces = {"L": LL}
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
    panels[name] = panel(
        phi, res, (np.where(mask, gx, np.nan), np.where(mask, gy, np.nan))
    )
    surfaces[name] = phi
meshes = {k: mesh3d(surfaces[k], step=3) for k in ("L", "gd", "hb")}
for ell in (0.2, 0.4):
    gx, gy = blur_2d_grad(L2.grad, XX, YY, ell)
    phi, res = integrate_2d(gx, gy, d2)
    panels[f"pred{ell}"] = panel(phi, res)
th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
S0 = np.stack([2.7 * np.cos(th), 2.7 * np.sin(th)], 1)
trajs = {}
for name, beta in (("gd", 0.0), ("hb", 0.9)):
    tr = heavy_ball(g2, S0, 0.02, beta, 400)
    trajs[name] = [
        [[round(float(a), 3), round(float(b), 3)] for a, b in tr[::3, k]]
        for k in range(len(S0))
    ]
save("recon2d", {"extent": [-3, 3], "panels": panels, "trajs": trajs, "meshes": meshes})
for k, v in panels.items():
    print(k, "minima", len(v["minima"]), "swirl", v.get("swirl"))

# ----------------------------------------------------------------------------------------
# Fig. 7: golf hole
# ----------------------------------------------------------------------------------------
G = GolfHole1D()
xg = np.linspace(-5, 5, 600)
laplace = lambda f, ell: 0.5 * (blur_1d(f, xg, ell, -1) + blur_1d(f, xg, ell, +1))
golf = {"x": r(xg), "L": r(G(xg))}
for ell in (0.15, 0.4, 1.0):
    b = laplace(G, ell)
    golf[f"b{ell}"] = r(b)
    golf[f"m{ell}"] = [round(float(xg[i]), 3) for i in local_minima_1d(b)]
save("golf", golf)
