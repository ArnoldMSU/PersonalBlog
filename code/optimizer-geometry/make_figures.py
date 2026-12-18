"""Builds the data behind every figure of the post
"What surface does your optimizer descend?".

Run `python make_figures.py`; it writes JSON into
src/content/writing/optimizer-geometry/data/. Runs on the GPU when one is available.
"""

import math

import torch
import torch.nn.functional as F

from figdata import contours, quantile, r, save
from geometry import (
    DEVICE,
    GolfHole1D,
    Ripple1D,
    Ripple2D,
    adam,
    blur_1d,
    blur_2d_grad,
    heavy_ball,
    integrate_1d,
    integrate_2d,
    linspace,
    local_minima_1d,
    local_minima_2d,
    step_field,
)

gen = torch.Generator(device=DEVICE).manual_seed(0)


# ----------------------------------------------------------------------------------------
# Normals of a 1D surface
# ----------------------------------------------------------------------------------------
L1 = Ripple1D(c=0.35, A=0.08, w=4.0)
x = linspace(-2.6, 2.6, 300)
xn = linspace(-2.4, 2.4, 9)
save(
    "normals",
    {"x": r(x), "L": r(L1(x)), "xn": r(xn), "Ln": r(L1(xn)), "g": r(L1.grad(xn))},
)

# ----------------------------------------------------------------------------------------
# Hero: one ball without, one with momentum, and the surfaces solved from their steps
# ----------------------------------------------------------------------------------------
L1 = Ripple1D()
ETA1 = 0.01
edges = linspace(-5, 5, 201)
xc = 0.5 * (edges[1:] + edges[:-1])
dx = float(xc[1] - xc[0])
hero = {"x": r(xc), "L": r(L1(xc))}
for name, beta in (("gd", 0.0), ("hb", 0.99)):
    path = heavy_ball(L1.grad, [4.5], ETA1, beta, 6000)[:, 0].tolist()
    keep, last = [0], path[0]
    for i, p in enumerate(path):  # one point every 0.12 of travelled distance
        if abs(p - last) >= 0.12:
            keep.append(i)
            last = p
    keep.append(len(path) - 1)
    # starts beyond the plotted range, and the first 1/(1-beta) steps
    # (while the ball speeds up) are dropped
    tr = heavy_ball(L1.grad, linspace(-9, 9, 601), ETA1, beta, 4000)
    tr = tr[int(round(1 / (1 - beta))) - 1 :, :, None]
    field, cnt = step_field(tr, ETA1, [edges])
    phi = integrate_1d(field[0], dx)
    phi -= phi.nan_to_num(float("inf")).min()  # defined up to a constant: bottom at 0
    hero[name] = {
        "path": r([path[i] for i in keep], 3),
        "end": round(path[-1], 3),
        "phi": r(phi),
        "minima": [
            round(float(xc[i]), 3) for i in local_minima_1d(phi) if abs(xc[i]) < 4.6
        ],
    }
# wells inside the plotted window
hero["minimaL"] = sum(int(abs(xc[i]) < 4.6) for i in local_minima_1d(L1(xc)))
save("hero", hero)

# ----------------------------------------------------------------------------------------
# Fig. 5, 6 and 8: 2D surfaces solved from measured steps
# ----------------------------------------------------------------------------------------
L2 = Ripple2D()


def g2(P):
    return torch.stack(L2.grad(P[..., 0], P[..., 1]), -1)


X0 = (torch.rand(30000, 2, generator=gen, device=DEVICE, dtype=torch.float64) * 8) - 4
edges2 = linspace(-3, 3, 49)
c2 = 0.5 * (edges2[1:] + edges2[:-1])
d2 = float(c2[1] - c2[0])
YY, XX = torch.meshgrid(c2, c2, indexing="ij")
LL = L2(XX, YY)


def fill_nearest(phi):
    """Fill unvisited (nan) cells from visited neighbours, one ring at a time."""
    phi = phi.clone()
    while torch.isnan(phi).any():
        known = torch.isfinite(phi)
        v = F.pad(phi.nan_to_num(0)[None, None], (1, 1, 1, 1), mode="replicate")
        k = F.pad(known[None, None].double(), (1, 1, 1, 1), mode="replicate")
        box = torch.ones(1, 1, 3, 3, dtype=phi.dtype, device=phi.device)
        s, n = F.conv2d(v * k, box)[0, 0], F.conv2d(k, box)[0, 0]
        new = ~known & (n > 0)
        phi[new] = (s / n.clamp(min=1))[new]
    return phi


def gaussian_blur(phi, sigma):
    """Gaussian blur with reflected borders, kernel radius 4 sigma."""
    rad = int(4 * sigma + 0.5)
    t = torch.arange(-rad, rad + 1, dtype=phi.dtype, device=phi.device)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    z = F.pad(phi[None, None], (rad, rad, rad, rad), mode="reflect")
    z = F.conv2d(z, k.view(1, 1, 1, -1))
    return F.conv2d(z, k.view(1, 1, -1, 1))[0, 0]


def mesh3d(phi, step=2, az=math.radians(-35), el=math.radians(38), zs=0.32):
    """Wireframe quads of a surface, projected and sorted far to near, in a unit box.

    The few grid cells no run visited are filled from their visited neighbours
    (display only).
    """
    # display only: a light blur (0.6 cells) and bicubic upsampling by 2, so the
    # wireframe is drawn with smooth, fine cells; minima come from phi itself
    fine = gaussian_blur(fill_nearest(phi), 0.6)[None, None]
    fine = F.interpolate(fine, scale_factor=2, mode="bicubic", align_corners=True)[0, 0]
    xf = linspace(float(XX[0, 0]), float(XX[0, -1]), fine.shape[1])
    YF, XF = torch.meshgrid(xf, xf, indexing="ij")
    P = fine[::step, ::step] - fine.min()
    X, Y = XF[::step, ::step], YF[::step, ::step]
    xr = X * math.cos(az) - Y * math.sin(az)
    yr = X * math.sin(az) + Y * math.cos(az)
    sx, sy = xr, P * zs * math.cos(el) + yr * math.sin(el)
    # each quad: corners (i, j), (i, j+1), (i+1, j+1), (i+1, j), depth = mean yr
    cx = torch.stack([sx[:-1, :-1], sx[:-1, 1:], sx[1:, 1:], sx[1:, :-1]], -1)
    cy = torch.stack([sy[:-1, :-1], sy[:-1, 1:], sy[1:, 1:], sy[1:, :-1]], -1)
    depth = torch.stack([yr[:-1, :-1], yr[:-1, 1:], yr[1:, 1:], yr[1:, :-1]], -1).mean(-1)
    order = torch.argsort(-depth.flatten(), stable=True)
    cx, cy = cx.reshape(-1, 4)[order], cy.reshape(-1, 4)[order]
    lo = torch.stack([cx.min(), cy.min()])
    hi = torch.stack([cx.max(), cy.max()])
    sc = 1 / float((hi - lo).max())
    i, j = local_minima_2d(phi)
    xr0 = XX[i, j] * math.cos(az) - YY[i, j] * math.sin(az)
    yr0 = XX[i, j] * math.sin(az) + YY[i, j] * math.cos(az)
    z0 = (phi[i, j] - fine.min()) * zs * math.cos(el) + yr0 * math.sin(el)
    mins = torch.stack([(xr0 - lo[0]) * sc, (z0 - lo[1]) * sc], -1)
    quads = torch.stack([(cx - lo[0]) * sc, (cy - lo[1]) * sc], -1)
    return {
        "quads": [[[round(a, 3), round(b, 3)] for a, b in q] for q in quads.tolist()],
        "h": round(float((hi[1] - lo[1]) * sc), 4),
        "w": round(float((hi[0] - lo[0]) * sc), 4),
        "minima": [[round(a, 4), round(b, 4)] for a, b in mins.tolist()],
    }


def grad_2d(phi, d):
    """Central differences inside, one-sided at the border (like numpy.gradient)."""
    gy, gx = torch.gradient(phi, spacing=d, dim=(0, 1))
    return gx, gy


def panel(phi, res=None, field=None):
    phi = phi - phi.nan_to_num(float("inf")).min()
    lev = quantile(phi, torch.linspace(0.02, 0.9, 14))
    i, j = local_minima_2d(phi)
    out = {
        "lines": contours(phi, c2, c2, lev),
        "minima": [
            [round(float(c2[b]), 3), round(float(c2[a]), 3)] for a, b in zip(i, j)
        ],
    }
    if res is not None:
        out["swirl"] = round(res, 3)
    if field is not None:  # leftover swirl arrows (g - grad phi) on a coarse grid
        gx, gy = field
        px, py = grad_2d(phi, d2)
        rx, ry = gx - px, gy - py
        pts = []
        for a in range(2, XX.shape[0], 4):
            for b in range(2, XX.shape[1], 4):
                if torch.isfinite(rx[a, b]) and torch.isfinite(ry[a, b]):
                    pts.append(
                        [
                            round(float(v), 3)
                            for v in (XX[a, b], YY[a, b], rx[a, b], ry[a, b])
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
nan = float("nan")
for name, run in runs.items():
    field, cnt = step_field(run(), 0.02, [edges2, edges2])
    gx, gy, mask = field[0].T, field[1].T, cnt.T >= 5
    phi, res = integrate_2d(gx, gy, d2, mask)
    masked = (torch.where(mask, gx, nan), torch.where(mask, gy, nan))
    panels[name] = panel(phi, res, masked)
    surfaces[name] = phi
meshes = {k: mesh3d(surfaces[k], step=3) for k in ("L", "gd", "hb")}
for ell in (0.2, 0.4):
    gx, gy = blur_2d_grad(L2.grad, XX, YY, ell)
    phi, res = integrate_2d(gx, gy, d2)
    panels[f"pred{ell}"] = panel(phi, res)
th = torch.arange(12, dtype=torch.float64, device=DEVICE) * (2 * math.pi / 12)
S0 = torch.stack([2.7 * torch.cos(th), 2.7 * torch.sin(th)], 1)
trajs = {}
for name, beta in (("gd", 0.0), ("hb", 0.9)):
    tr = heavy_ball(g2, S0, 0.02, beta, 400)[::3]
    trajs[name] = [
        [[round(a, 3), round(b, 3)] for a, b in tr[:, k].tolist()] for k in range(len(S0))
    ]
save("recon2d", {"extent": [-3, 3], "panels": panels, "trajs": trajs, "meshes": meshes})
for k, v in panels.items():
    print(k, "minima", len(v["minima"]), "swirl", v.get("swirl"))

# ----------------------------------------------------------------------------------------
# Fig. 7: golf hole
# ----------------------------------------------------------------------------------------
G = GolfHole1D()
xg = linspace(-5, 5, 600)
golf = {"x": r(xg), "L": r(G(xg))}
for ell in (0.15, 0.4, 1.0):
    b = 0.5 * (blur_1d(G, xg, ell, -1) + blur_1d(G, xg, ell, +1))  # symmetric blur
    golf[f"b{ell}"] = r(b)
    golf[f"m{ell}"] = [round(float(xg[i]), 3) for i in local_minima_1d(b)]
save("golf", golf)
