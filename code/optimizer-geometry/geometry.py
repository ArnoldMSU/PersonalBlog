"""Optimizers as surfaces: step fields, surface reconstruction, momentum blur.

Everything is plain PyTorch, in float64, so each function can be read next to the post.
Tensors live on DEVICE: the GPU when one is available, otherwise the CPU.
"""

import math

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64


def tensor(a):
    """Any array-like as a float64 tensor on DEVICE."""
    return torch.as_tensor(a, dtype=DTYPE, device=DEVICE)


def linspace(a, b, n):
    return torch.linspace(a, b, n, dtype=DTYPE, device=DEVICE)


# ----------------------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------------------
class Ripple1D:
    """Wide bowl plus small ripples: L = c/2 x^2 + A (1 - cos w x)."""

    def __init__(self, c=1.0, A=0.5, w=10.0):
        self.c, self.A, self.w = c, A, w

    def __call__(self, x):
        return 0.5 * self.c * x**2 + self.A * (1 - torch.cos(self.w * x))

    def grad(self, x):
        return self.c * x + self.A * self.w * torch.sin(self.w * x)


class GolfHole1D:
    """Wide shallow bowl at x=-2 plus a narrow deep hole at x=+2 (the global minimum)."""

    def __init__(self, depth=1.6, width=0.12):
        self.d, self.s = depth, width

    def __call__(self, x):
        return 0.08 * (x + 2) ** 2 - self.d * torch.exp(-((x - 2) ** 2) / (2 * self.s**2))

    def grad(self, x):
        hole = torch.exp(-((x - 2) ** 2) / (2 * self.s**2))
        return 0.16 * (x + 2) + self.d * (x - 2) / self.s**2 * hole


class Ripple2D:
    """Tilted elliptic bowl plus an egg-crate of small wells."""

    def __init__(self, A=0.5, w=6.0):
        self.A, self.w = A, w

    def __call__(self, x, y):
        bowl = 0.5 * (x**2 + 2 * y**2) + 0.3 * x * y
        return bowl + self.A * (2 - torch.cos(self.w * x) - torch.cos(self.w * y))

    def grad(self, x, y):
        k = self.A * self.w
        gx = x + 0.3 * y + k * torch.sin(self.w * x)
        gy = 2 * y + 0.3 * x + k * torch.sin(self.w * y)
        return gx, gy


# ----------------------------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------------------------
def heavy_ball(grad, x0, eta, beta, steps):
    """Heavy ball with effective learning rate eta = h / (1 - beta).

    v <- beta v + grad(x),  x <- x - h v.   Returns positions, shape (steps+1, *x0.shape).
    """
    h = eta * (1 - beta)
    x = tensor(x0).clone()
    v = torch.zeros_like(x)
    out = [x.clone()]
    for _ in range(steps):
        v = beta * v + grad(x)
        x = x - h * v
        out.append(x.clone())
    return torch.stack(out)


def adam(grad2, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on a 2D loss.

    x0 has shape (N, 2). Returns positions, shape (steps + 1, N, 2).
    """
    x = tensor(x0).clone()
    m, v = torch.zeros_like(x), torch.zeros_like(x)
    out = [x.clone()]
    for t in range(1, steps + 1):
        g = torch.stack(grad2(x[:, 0], x[:, 1]), dim=1)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1**t), v / (1 - b2**t)
        x = x - lr * mh / (torch.sqrt(vh) + eps)
        out.append(x.clone())
    return torch.stack(out)


# ----------------------------------------------------------------------------------------
# Step field
# ----------------------------------------------------------------------------------------
def step_field(traj, lr, edges):
    """Average step -dx/lr in each grid cell, from an ensemble of trajectories.

    traj: (T+1, N, d). edges: list of d tensors of bin edges.
    Returns field (d, *cells) and visit counts (*cells).
    """
    d = traj.shape[-1]
    pos = traj[:-1].reshape(-1, d).T.contiguous()
    g = -(traj[1:] - traj[:-1]).reshape(-1, d) / lr
    shape = tuple(len(e) - 1 for e in edges)
    idx = [torch.bucketize(pos[k], edges[k], right=True) - 1 for k in range(d)]
    ok = torch.stack([(i >= 0) & (i < n) for i, n in zip(idx, shape)]).all(0)
    flat = torch.zeros_like(idx[0][ok])
    for i, n in zip(idx, shape):  # row-major cell index
        flat = flat * n + i[ok]
    size = math.prod(shape)
    cnt = torch.bincount(flat, minlength=size)
    field = torch.stack(
        [
            torch.bincount(flat, g[ok, k], minlength=size) / cnt.clamp(min=1)
            for k in range(d)
        ]
    )
    return field.reshape(d, *shape), cnt.reshape(shape)


# ----------------------------------------------------------------------------------------
# Reconstruction
# ----------------------------------------------------------------------------------------
def integrate_1d(g, dx, mask=None):
    """Solve Phi' = g by cumulative trapezoid sums (the 1D case is an ODE)."""
    phi = torch.cat([g.new_zeros(1), torch.cumsum(0.5 * (g[1:] + g[:-1]) * dx, 0)])
    if mask is not None:
        phi[~mask] = float("nan")
    return phi


def conjugate_gradient(A, b, iters=5000, tol=1e-10):
    """Solve A x = b for a symmetric positive definite operator A (a function)."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r @ r
    for _ in range(iters):
        Ap = A(p)
        a = rr / (p @ Ap)
        x += a * p
        r -= a * Ap
        rr_new = r @ r
        if rr_new.sqrt() < tol * b.norm():
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x


def integrate_2d(gx, gy, d, mask=None):
    """Least-squares surface from slopes: min ||D phi - g||^2 (discrete Neumann Poisson).

    gx, gy: slopes at grid nodes, shape (ny, nx). Slopes are averaged onto edges, and
    only edges between two visited nodes (mask) enter the fit. D is the sparse
    difference matrix; the normal equations D^T D phi = D^T g are the discrete
    Poisson problem, solved by conjugate gradients.
    Returns phi (nan outside mask) and the relative residual ||D phi - g|| / ||g||,
    i.e. the share of the field that no surface explains (the swirl part).
    """
    ny, nx = gx.shape
    if mask is None:
        mask = torch.ones(ny, nx, dtype=torch.bool, device=gx.device)
    n = int(mask.sum())
    ids = torch.full((ny, nx), -1, dtype=torch.long, device=gx.device)
    ids[mask] = torch.arange(n, device=gx.device)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for (a, b), g in (((0, 1), gx), ((1, 0), gy)):
        i0, j0 = torch.nonzero(mask[: ny - a, : nx - b] & mask[a:, b:], as_tuple=True)
        p, q = ids[i0, j0], ids[i0 + a, j0 + b]
        k = torch.arange(r, r + len(p), device=gx.device)
        rows += [k, k]
        cols += [p, q]
        vals += [torch.full_like(g[i0, j0], -1 / d), torch.full_like(g[i0, j0], 1 / d)]
        rhs.append(0.5 * (g[i0, j0] + g[i0 + a, j0 + b]))
        r += len(p)
    ij = torch.stack([torch.cat(rows), torch.cat(cols)])
    D = torch.sparse_coo_tensor(ij, torch.cat(vals), (r, n), check_invariants=True)
    Dt = D.t().coalesce()
    b = torch.cat(rhs)
    sol = conjugate_gradient(lambda v: Dt @ (D @ v) + 1e-9 * v, Dt @ b)
    res = torch.linalg.norm(D @ sol - b) / torch.linalg.norm(b)
    phi = torch.full((ny, nx), float("nan"), dtype=gx.dtype, device=gx.device)
    phi[mask] = sol
    return phi, float(res)


# ----------------------------------------------------------------------------------------
# Predicted blur
# ----------------------------------------------------------------------------------------
def exp_quantiles(ell, n):
    """n evenly spaced quantiles of the exponential distribution with mean ell."""
    u = (torch.arange(n, dtype=DTYPE, device=DEVICE) + 0.5) / n
    return -ell * torch.log1p(-u)


def blur_1d(f, x, ell, direction=-1, n=400):
    """One-sided exponential blur along the path: E_r[f(x - direction*r)], r ~ Exp(ell).

    direction=-1 means the ball moves to the left, so its memory lies to the right.
    """
    if ell <= 0:
        return f(x)
    r = exp_quantiles(ell, n)
    return f(x[None, :] - direction * r[:, None]).mean(0)


def blur_2d_grad(grad2, x, y, ell, n_dir=48, n_r=24):
    """Gradient of L * K_ell, with K_ell(r) = exp(-r/ell) / (2 pi ell r).

    K_ell is the one-sided blur along a ray, averaged over all directions.
    """
    if ell <= 0:
        return grad2(x, y)
    r = exp_quantiles(ell, n_r)
    t = torch.arange(n_dir, dtype=DTYPE, device=DEVICE) * (2 * math.pi / n_dir)
    ox = (r[:, None] * torch.cos(t)[None, :]).reshape(-1, 1, 1)
    oy = (r[:, None] * torch.sin(t)[None, :]).reshape(-1, 1, 1)
    gx, gy = grad2(x[None] - ox, y[None] - oy)
    return gx.mean(0), gy.mean(0)


def local_minima_1d(phi):
    p = torch.nan_to_num(phi, nan=float("inf"))
    c = p[1:-1]
    return torch.nonzero((c < p[:-2]) & (c < p[2:])).flatten() + 1


def local_minima_2d(phi):
    p = torch.nan_to_num(phi, nan=float("inf"))
    c = p[1:-1, 1:-1]
    m = torch.isfinite(c)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                q = p[1 + a : p.shape[0] - 1 + a, 1 + b : p.shape[1] - 1 + b]
                m &= (c < q) & torch.isfinite(q)
    i, j = torch.nonzero(m, as_tuple=True)
    return i + 1, j + 1
