"""Cover image: a rippled loss surface that gets smoother from left to right,
the way heavy-ball momentum blurs it (ripple amplitude x 1/sqrt(1 + w^2 l^2)),
with a heavy-ball path rolling over it. Site palette, dotted background.

    python make_cover.py   # writes src/content/writing/optimizer-geometry/cover.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

INK, BG, DOT = "#1d1d1f", "#f5f5f7", "#d2d2d7"
OUT = Path(__file__).resolve().parents[2] / "src/content/writing/optimizer-geometry/cover.png"
W, H, DPI = 1600, 1000, 100

A, w = 0.45, 5.0
R, TH = np.meshgrid(np.linspace(0.08, 3, 28), np.linspace(0, 2 * np.pi, 73))
X, Y = R * np.cos(TH), R * np.sin(TH)
n_a, n_b = X.shape
ell = np.clip((X + 3) / 6, 0, 1) ** 1.3 * 1.2          # blur length grows to the right
amp = 1 / np.sqrt(1 + (w * ell) ** 2)
Z = 0.12 * (X**2 + Y**2) + A * amp * (2 - np.cos(w * X) - np.cos(w * Y))

az, el = np.radians(-30), np.radians(40)
def project(x, y, z):
    xr = x * np.cos(az) - y * np.sin(az)
    yr = x * np.sin(az) + y * np.cos(az)
    return xr, z * np.cos(el) * 0.9 + yr * np.sin(el), yr          # screen x, screen y, depth

px, py, depth = project(X, Y, Z)
quads, depths = [], []
for i in range(n_a - 1):
    for j in range(n_b - 1):
        idx = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        quads.append([(px[a, b], py[a, b]) for a, b in idx])
        depths.append(np.mean([depth[a, b] for a, b in idx]))
order = np.argsort(depths)[::-1]                     # far to near (painter's algorithm)

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
fig.patch.set_facecolor(BG)
# dotted background, 24 px grid like the site's .dots
gx, gy = np.meshgrid(np.arange(12, W, 24), np.arange(12, H, 24))
bg = fig.add_axes([0, 0, 1, 1], zorder=-1); bg.set_axis_off(); bg.set_xlim(0, W); bg.set_ylim(0, H)
bg.scatter(gx.ravel(), gy.ravel(), s=2.2, c=DOT, linewidths=0)
ax.patch.set_alpha(0)

pc = PolyCollection([quads[k] for k in order], facecolors="#ffffff", edgecolors=INK, linewidths=0.7)
ax.add_collection(pc)

# heavy-ball path on the shown surface, from the far-left corner towards the bottom
def gradZ(x, y):
    e = np.clip((x + 3) / 6, 0, 1) ** 1.3 * 1.2
    a = A / np.sqrt(1 + (w * e) ** 2)
    return 0.24 * x + a * w * np.sin(w * x), 0.24 * y + a * w * np.sin(w * y)
p, v, beta, h = np.array([-1.8, -2.0]), np.zeros(2), 0.97, 0.01
path = [p.copy()]
for _ in range(3000):
    v = beta * v + np.array(gradZ(*p)); p = p - h * v; path.append(p.copy())
path = np.array(path)[::2]
zp = 0.12 * (path[:, 0]**2 + path[:, 1]**2) + A / np.sqrt(1 + (w * np.clip((path[:, 0] + 3) / 6, 0, 1) ** 1.3 * 1.2) ** 2) * (2 - np.cos(w * path[:, 0]) - np.cos(w * path[:, 1]))
qx, qy, _ = project(path[:, 0], path[:, 1], zp + 0.06)
ax.plot(qx, qy, color=INK, lw=2.4, alpha=0.9, zorder=5)
ax.scatter(qx[-1:], qy[-1:], s=140, c=INK, zorder=6, edgecolors="#ffffff", linewidths=1.5)

inside = np.ones_like(X, bool)
cx, cy = (px[inside].min() + px[inside].max()) / 2, (py[inside].min() + py[inside].max()) / 2
span = max(np.ptp(px[inside]), np.ptp(py[inside]) * W / H) * 0.56

ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span * H / W, cy + span * H / W)
fig.savefig(OUT, dpi=DPI, facecolor=BG)
print("wrote", OUT)
