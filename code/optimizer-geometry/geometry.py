"""Optimizers as surfaces: step fields, surface reconstruction, momentum blur.

Everything here is plain numpy/scipy so each function can be read next to the post.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


# ----------------------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------------------
class Ripple1D:
    """Wide bowl plus small ripples: L = c/2 x^2 + A (1 - cos w x)."""

    def __init__(self, c=1.0, A=0.5, w=10.0):
        self.c, self.A, self.w = c, A, w

    def __call__(self, x):
        return 0.5 * self.c * x**2 + self.A * (1 - np.cos(self.w * x))

    def grad(self, x):
        return self.c * x + self.A * self.w * np.sin(self.w * x)


class GolfHole1D:
    """Wide shallow bowl at x=-2 plus a narrow deep hole at x=+2 (the global minimum)."""

    def __init__(self, depth=1.6, width=0.12):
        self.d, self.s = depth, width

    def __call__(self, x):
        return 0.08 * (x + 2) ** 2 - self.d * np.exp(-((x - 2) ** 2) / (2 * self.s**2))

    def grad(self, x):
        return 0.16 * (x + 2) + self.d * (x - 2) / self.s**2 * np.exp(
            -((x - 2) ** 2) / (2 * self.s**2)
        )


class Ripple2D:
    """Tilted elliptic bowl plus an egg-crate of small wells."""

    def __init__(self, A=0.5, w=6.0):
        self.A, self.w = A, w

    def __call__(self, x, y):
        return (
            0.5 * (x**2 + 2 * y**2)
            + 0.3 * x * y
            + self.A * (2 - np.cos(self.w * x) - np.cos(self.w * y))
        )

    def grad(self, x, y):
        k = self.A * self.w
        return x + 0.3 * y + k * np.sin(self.w * x), 2 * y + 0.3 * x + k * np.sin(
            self.w * y
        )


# ----------------------------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------------------------
def heavy_ball(grad, x0, eta, beta, steps):
    """Heavy ball with effective learning rate eta = h / (1 - beta).

    v <- beta v + grad(x),  x <- x - h v.   Returns positions, shape (steps+1, *x0.shape).
    """
    h = eta * (1 - beta)
    x, v = np.array(x0, float), np.zeros_like(x0, dtype=float)
    out = [x.copy()]
    for _ in range(steps):
        v = beta * v + grad(x)
        x = x - h * v
        out.append(x.copy())
    return np.array(out)


def adam(grad2, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on a 2D loss.

    x0 has shape (N, 2). Returns positions, shape (steps + 1, N, 2).
    """
    x = np.array(x0, float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    out = [x.copy()]
    for t in range(1, steps + 1):
        g = np.stack(grad2(x[:, 0], x[:, 1]), axis=1)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1**t), v / (1 - b2**t)
        x = x - lr * mh / (np.sqrt(vh) + eps)
        out.append(x.copy())
    return np.array(out)


# ----------------------------------------------------------------------------------------
# Step field
# ----------------------------------------------------------------------------------------
def step_field(traj, lr, edges):
    """Average step -dx/lr in each grid cell, from an ensemble of trajectories.

    traj: (T+1, N, d). edges: list of d arrays of bin edges.
    Returns field (d, *cells) and visit counts (*cells).
    """
    pos = traj[:-1].reshape(-1, traj.shape[-1])
    g = -(traj[1:] - traj[:-1]).reshape(-1, traj.shape[-1]) / lr
    shape = tuple(len(e) - 1 for e in edges)
    idx = [np.digitize(pos[:, k], edges[k]) - 1 for k in range(len(edges))]
    ok = np.all([(i >= 0) & (i < n) for i, n in zip(idx, shape)], axis=0)
    flat = np.ravel_multi_index([i[ok] for i in idx], shape)
    cnt = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
    field = np.stack(
        [
            np.bincount(flat, g[ok, k], int(np.prod(shape))).reshape(shape)
            / np.maximum(cnt, 1)
            for k in range(len(edges))
        ]
    )
    return field, cnt


# ----------------------------------------------------------------------------------------
# Reconstruction
# ----------------------------------------------------------------------------------------
def integrate_1d(g, dx, mask=None):
    """Solve Phi' = g by cumulative trapezoid sums (the 1D case is an ODE)."""
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * dx)])
    if mask is not None:
        phi[~mask] = np.nan
    return phi


def integrate_2d(gx, gy, d, mask=None):
    """Least-squares surface from slopes: min ||D phi - g||^2 (discrete Neumann Poisson).

    gx, gy: slopes at grid nodes, shape (ny, nx). Slopes are averaged onto edges, and
    only edges between two visited nodes (mask) enter the fit.
    Returns phi (nan outside mask) and the relative residual ||D phi - g|| / ||g||,
    i.e. the share of the field that no surface explains (the swirl part).
    """
    ny, nx = gx.shape
    if mask is None:
        mask = np.ones((ny, nx), bool)
    ids = -np.ones((ny, nx), int)
    ids[mask] = np.arange(mask.sum())
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for (a, b), g in (((0, 1), gx), ((1, 0), gy)):
        i0, j0 = np.nonzero(mask[: ny - a, : nx - b] & mask[a:, b:])
        p, q = ids[i0, j0], ids[i0 + a, j0 + b]
        k = np.arange(r, r + len(p))
        rows += [k, k]
        cols += [p, q]
        vals += [-np.ones(len(p)) / d, np.ones(len(p)) / d]
        rhs.append(0.5 * (g[i0, j0] + g[i0 + a, j0 + b]))
        r += len(p)
    D = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(r, mask.sum()),
    )
    b = np.concatenate(rhs)
    M = (D.T @ D + 1e-9 * sp.identity(mask.sum())).tocsc()
    sol = spl.spsolve(M, D.T @ b)
    res = np.linalg.norm(D @ sol - b) / np.linalg.norm(b)
    phi = np.full((ny, nx), np.nan)
    phi[mask] = sol
    return phi, res


# ----------------------------------------------------------------------------------------
# Predicted blur
# ----------------------------------------------------------------------------------------
def blur_1d(f, x, ell, direction=-1, n=400):
    """One-sided exponential blur along the path: E_r[f(x - direction*r)], r ~ Exp(ell).

    direction=-1 means the ball moves to the left, so its memory lies to the right.
    """
    if ell <= 0:
        return f(x)
    r = -ell * np.log1p(-(np.arange(n) + 0.5) / n)  # quantiles of Exp(ell)
    return np.mean([f(x - direction * ri) for ri in r], axis=0)


def blur_2d_grad(grad2, x, y, ell, n_dir=48, n_r=24):
    """Gradient of L * K_ell, with K_ell(r) = exp(-r/ell) / (2 pi ell r).

    K_ell is the one-sided blur along a ray, averaged over all directions.
    """
    if ell <= 0:
        return grad2(x, y)
    r = -ell * np.log1p(-(np.arange(n_r) + 0.5) / n_r)
    gx = np.zeros_like(x)
    gy = np.zeros_like(y)
    for t in np.linspace(0, 2 * np.pi, n_dir, endpoint=False):
        for ri in r:
            a, b = grad2(x - ri * np.cos(t), y - ri * np.sin(t))
            gx += a
            gy += b
    return gx / (n_dir * n_r), gy / (n_dir * n_r)


def local_minima_1d(phi):
    p = np.where(np.isnan(phi), np.inf, phi)
    return np.nonzero((p[1:-1] < p[:-2]) & (p[1:-1] < p[2:]))[0] + 1


def local_minima_2d(phi):
    p = np.where(np.isnan(phi), np.inf, phi)
    c = p[1:-1, 1:-1]
    nb = [
        p[1 + a : p.shape[0] - 1 + a, 1 + b : p.shape[1] - 1 + b]
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        if a or b
    ]
    m = np.isfinite(c) & np.all([(c < q) & np.isfinite(q) for q in nb], axis=0)
    i, j = np.nonzero(m)
    return i + 1, j + 1
