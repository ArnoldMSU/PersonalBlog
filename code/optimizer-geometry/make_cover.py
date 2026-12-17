"""Cover image: the loss morphs into the surface momentum descends.

A wireframe surface in the style of the site's 3D meshes. One axis is the parameter x,
the other is the blur length ell. Each slice is the 1D loss
L(x) = x^2/2 + (1 - cos 10x)/2 blurred with the kernel e^{-|r|/ell}/(2 ell), which
scales cos(10x) by 1/(1 + 100 ell^2) and adds ell^2/2 to the bowl. The rippled loss is
in front (ink), the smooth bowl at the back (orange). The orange path is the
coarse-to-fine schedule: it starts on the smooth bowl and follows the minimum while the
blur shrinks, ending in the global minimum of the rippled loss. The hollow ball is
plain gradient descent from the same start, stuck in a small well of the raw loss.

    python make_cover.py   # writes src/content/writing/optimizer-geometry/cover.svg
"""

import math
from pathlib import Path

import torch

OUT = (
    Path(__file__).resolve().parents[2]
    / "src/content/writing/optimizer-geometry/cover.svg"
)
W, H, MARGIN_X, MARGIN_Y = 1600, 1200, 60, 110
INK, ACCENT = "#1d1d1f", "#E8682A"
ELL_MAX, X_MAX = 0.5, 2.7
YAW, PITCH, DIST, X_SCALE = 0.2, 0.55, 3.4, 1.5
SLICES, RIBS, X_START = 30, 28, 2.5


# ----------------------------------------------------------------------------------------
# Surface and paths
# ----------------------------------------------------------------------------------------


def blurred_loss(x, ell):
    return (
        0.5 * x * x + 0.5 * (1 - torch.cos(10 * x) / (1 + 100 * ell * ell)) + 0.5 * ell**2
    )


def blurred_grad(x, ell):
    return x + 5 * torch.sin(10 * x) / (1 + 100 * ell * ell)


def ell_of(t):
    return ELL_MAX * t**1.4


def project(x, t):
    """Screen points of surface points (x, blur level t in [0, 1]); t = 0 is in front."""
    t = torch.as_tensor(t, dtype=torch.float64).expand_as(x)
    p = (X_SCALE * x / X_MAX, 0.2 * blurred_loss(x, ell_of(t)) - 0.45, (0.5 - t) * 2.2)
    xr = p[0] * math.cos(YAW) - p[2] * math.sin(YAW)
    zr = p[0] * math.sin(YAW) + p[2] * math.cos(YAW)
    yr = p[1] * math.cos(PITCH) - zr * math.sin(PITCH)
    zr = p[1] * math.sin(PITCH) + zr * math.cos(PITCH)
    f = DIST / (DIST + zr)
    return torch.stack([xr * f, -yr * f], dim=-1)


def schedule_path(steps=700, lr=0.012, hold=0.3):
    """Coarse-to-fine descent: full blur for the first `hold` of the run, then the blur
    shrinks to 0."""
    x, xs, ts = torch.tensor(X_START, dtype=torch.float64), [], []
    for k in range(steps):
        t = min(1.0, (1 - k / (steps - 1)) / (1 - hold))
        x = x - lr * blurred_grad(x, torch.tensor(ell_of(t)))
        xs.append(x.clone())
        ts.append(t)
    return torch.stack(xs), torch.tensor(ts, dtype=torch.float64)


def plain_gd(steps=700, lr=0.012):
    x = torch.tensor(X_START, dtype=torch.float64)
    for _ in range(steps):
        x = x - lr * blurred_grad(x, torch.tensor(0.0))
    return x


# ----------------------------------------------------------------------------------------
# SVG
# ----------------------------------------------------------------------------------------


def path_d(points, fit):
    q = fit(points).tolist()
    return "M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in q)


def main():
    xs = torch.linspace(-X_MAX, X_MAX, 240, dtype=torch.float64)
    ts = torch.linspace(0, 1, 80, dtype=torch.float64)
    slices = [project(xs, i / (SLICES - 1)) for i in range(SLICES)]
    rib_x = torch.linspace(-X_MAX, X_MAX, RIBS, dtype=torch.float64)
    ribs = [project(torch.full_like(ts, float(x)), ts) for x in rib_x]
    px, pt = schedule_path()
    path = project(px, pt)
    stuck = project(plain_gd().reshape(1), 0.0)[0]

    allp = torch.cat(slices + ribs)
    lo, hi = allp.min(0).values, allp.max(0).values
    sc = min((W - 2 * MARGIN_X) / (hi[0] - lo[0]), (H - 2 * MARGIN_Y) / (hi[1] - lo[1]))
    off = torch.tensor([W, H], dtype=torch.float64) / 2 - sc * (lo + hi) / 2

    def fit(p):
        return p * sc + off

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<g fill="none" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for r in ribs:
        out.append(
            f'<path d="{path_d(r, fit)}" stroke="{INK}" stroke-opacity="0.14" '
            'stroke-width="1.4"/>'
        )
    for i, s in enumerate(slices):
        col, op, w = INK, 0.28, 1.4
        if i == 0:
            op, w = 0.85, 2.4
        elif i == SLICES - 1:
            col, op, w = ACCENT, 0.6, 2.2
        out.append(
            f'<path d="{path_d(s, fit)}" stroke="{col}" stroke-opacity="{op}" '
            f'stroke-width="{w}"/>'
        )
    # The path fades in from the smooth start to the sharp end.
    s0, s1, g = fit(path[0]).tolist(), fit(path[-1]).tolist(), fit(stuck).tolist()
    out.append(
        f'<linearGradient id="run" gradientUnits="userSpaceOnUse" x1="{s0[0]:.2f}" '
        f'y1="{s0[1]:.2f}" x2="{s1[0]:.2f}" y2="{s1[1]:.2f}">'
        f'<stop offset="0" stop-color="{ACCENT}" stop-opacity="0.25"/>'
        f'<stop offset="1" stop-color="{ACCENT}"/></linearGradient>'
    )
    out.append(f'<path d="{path_d(path, fit)}" stroke="url(#run)" stroke-width="5.5"/>')
    out.append("</g>")
    out.append(
        f'<circle cx="{s0[0]:.2f}" cy="{s0[1]:.2f}" r="9" fill="#ffffff" '
        f'stroke="{ACCENT}" stroke-width="3" stroke-opacity="0.6"/>'
    )
    out.append(
        f'<circle cx="{g[0]:.2f}" cy="{g[1] - 14:.2f}" r="13" fill="#ffffff" '
        f'stroke="{INK}" stroke-width="3.2"/>'
    )
    out.append(f'<circle cx="{s1[0]:.2f}" cy="{s1[1] - 15:.2f}" r="15" fill="{ACCENT}"/>')
    out.append("</svg>")
    OUT.write_text("\n".join(out) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
