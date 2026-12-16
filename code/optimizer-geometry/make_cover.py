"""Cover image: one loss, two balls. The rippled curve is the loss; gradient descent
(hollow ball) stops in its first well. The smooth curve is the surface rebuilt from
heavy-ball steps; the momentum ball (black) rolls along it to the bottom.

    python make_cover.py   # writes src/content/writing/optimizer-geometry/cover.svg
"""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BG, DOT = "#1d1d1f", "#f5f5f7", "#d2d2d7"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/content/writing/optimizer-geometry/cover.svg"
hero = json.loads(
    (ROOT / "src/content/writing/optimizer-geometry/data/hero.json").read_text()
)
W, H, DPI = 1600, 1000, 100

x = np.array(hero["x"])
L = 0.5 * x**2 + 0.5 * (1 - np.cos(10 * x))
phi = np.array(hero["hb"]["phi"], float)
xf = np.linspace(-5, 5, 2000)
Lf = 0.5 * xf**2 + 0.5 * (1 - np.cos(10 * xf))
k = np.exp(-(np.arange(-6, 7) ** 2) / 8.0)
k /= k.sum()  # light smoothing of the binned surface, cover only
phi = np.convolve(np.pad(phi, 6, mode="edge"), k, "valid")
phif = np.interp(xf, x, phi)

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["svg.fonttype"] = "path"  # text as outlines: the SVG needs no fonts
SANS = "Inter"
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
bg = fig.add_axes([0, 0, 1, 1])
bg.set_axis_off()
bg.set_xlim(0, W)
bg.set_ylim(0, H)
BG = "#ffffff"  # plain white: the post header shows the image whole inside a white card
fig.patch.set_facecolor(BG)
# Shown whole in the post header (coverFit: contain). Cards crop to 4:3,
# so keep x within 9-91 %.
ax = fig.add_axes([0.14, 0.07, 0.72, 0.68])
ax.set_axis_off()
ax.patch.set_alpha(0)
ax.set_xlim(-4.6, 4.6)
ax.set_ylim(-0.9, 11.0)

ax.plot(xf, Lf, color=INK, lw=2.4, alpha=0.4, solid_capstyle="round")  # the loss
ax.plot(xf, phif, color=INK, lw=7, solid_capstyle="round")  # what momentum descends
trail = np.linspace(4.2, 0.45, 8)
for k, t in enumerate(trail):
    ax.scatter(
        [t],
        [np.interp(t, x, phi) + 0.5],
        s=260,
        color=INK,
        alpha=0.08 + 0.06 * k,
        linewidths=0,
        zorder=4,
    )
ax.scatter(
    [0],
    [np.interp(0, x, phi) + 0.62],
    s=900,
    color=INK,
    edgecolors=BG,
    linewidths=2.5,
    zorder=6,
)
xs = hero["gd"]["end"]
ys = 0.5 * xs**2 + 0.5 * (1 - np.cos(10 * xs)) + 0.62
ax.scatter([xs], [ys], s=900, color=BG, edgecolors=INK, linewidths=2.5, zorder=6)
ax.annotate(
    "gradient descent: stuck",
    (xs, ys),
    xytext=(-26, 4),
    textcoords="offset points",
    ha="right",
    va="center",
    fontsize=21,
    family="DejaVu Sans Mono",
    color="#6e6e73",
)
ax.annotate(
    "momentum: bottom",
    (0, 0.3),
    xytext=(0, -34),
    textcoords="offset points",
    ha="center",
    va="top",
    fontsize=21,
    family="DejaVu Sans Mono",
    color="#6e6e73",
)


# legend: each curve with its equation
def entry(x0, y, lw, alpha, name, eq):
    bg.plot([x0, x0 + 70], [y, y], color=INK, lw=lw, alpha=alpha, solid_capstyle="round")
    bg.text(
        x0 + 96,
        y + 22,
        name,
        fontsize=20,
        family="DejaVu Sans Mono",
        color="#6e6e73",
        va="bottom",
    )
    bg.text(x0 + 96, y - 8, eq, fontsize=34, color=INK, va="center")


entry(170, 880, 2.4, 0.4, "THE LOSS", r"$L(x)=\frac{x^2}{2}+\frac{1-\cos 10x}{2}$")
entry(
    850,
    880,
    7,
    1.0,
    "WHAT MOMENTUM DESCENDS",
    r"$\tilde L = K_\ell * L,\ \ \ell\approx\frac{s}{1-\beta}$",
)
fig.savefig(
    OUT, facecolor=BG
)  # vector: used by the post header, cards and the link-preview card
print("wrote", OUT)
