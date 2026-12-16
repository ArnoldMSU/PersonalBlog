"""Cover image: one loss, two balls. The rippled curve is the loss; gradient descent
(hollow ball) stops in its first well. The smooth curve is the surface rebuilt from
heavy-ball steps; the momentum ball (black) rolls along it to the bottom.

    python make_cover.py   # writes src/content/writing/optimizer-geometry/cover.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BG, DOT = "#1d1d1f", "#f5f5f7", "#d2d2d7"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/content/writing/optimizer-geometry/cover.png"
hero = json.loads((ROOT / "src/content/writing/optimizer-geometry/data/hero.json").read_text())
W, H, DPI = 1600, 1000, 100

x = np.array(hero["x"]); L = 0.5 * x**2 + 0.5 * (1 - np.cos(10 * x))
phi = np.array(hero["hb"]["phi"], float)
xf = np.linspace(-5, 5, 2000); Lf = 0.5 * xf**2 + 0.5 * (1 - np.cos(10 * xf))
k = np.exp(-np.arange(-6, 7) ** 2 / 8.0); k /= k.sum()          # light smoothing of the binned surface, cover only
phi = np.convolve(np.pad(phi, 6, mode='edge'), k, 'valid')
phif = np.interp(xf, x, phi)

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_axis_off(); bg.set_xlim(0, W); bg.set_ylim(0, H)
gx, gy = np.meshgrid(np.arange(12, W, 24), np.arange(12, H, 24))
bg.scatter(gx.ravel(), gy.ravel(), s=2.2, c=DOT, linewidths=0)
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0.08, 0.1, 0.84, 0.8]); ax.set_axis_off(); ax.patch.set_alpha(0)
ax.set_xlim(-4.6, 4.6); ax.set_ylim(-0.9, 11.0)

ax.plot(xf, Lf, color=INK, lw=2.2, alpha=0.45, solid_capstyle="round")       # the loss
ax.plot(xf, phif, color=INK, lw=6, solid_capstyle="round")                   # what momentum descends
# momentum ball: fading trail along the smooth surface, ending at the bottom
trail = np.linspace(4.2, 0.35, 9)
for k, t in enumerate(trail):
    ax.scatter([t], [np.interp(t, x, phi) + 0.38], s=260, color=INK, alpha=0.08 + 0.06 * k, linewidths=0, zorder=4)
ax.scatter([0], [np.interp(0, x, phi) + 0.5], s=900, color=INK, edgecolors=BG, linewidths=3, zorder=6)
# gradient-descent ball: stuck in the first ripple of the loss
xs = hero["gd"]["end"]
ax.scatter([xs], [0.5 * xs**2 + 0.5 * (1 - np.cos(10 * xs)) + 0.5], s=900, color=BG, edgecolors=INK, linewidths=3, zorder=6)
fig.savefig(OUT, dpi=DPI, facecolor=BG)
print("wrote", OUT)
