"""Small helpers shared by the figure scripts: rounding, JSON output, contour lines."""

import json
import math
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "src/content/writing/optimizer-geometry/data"


def r(a, k=4):
    """Flatten to a list of rounded floats, None for nan or inf (valid JSON)."""
    vals = torch.as_tensor(a).flatten().tolist()
    return [round(v, k) if math.isfinite(v) else None for v in vals]


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    print("wrote", name)


def contours(Z, xs, ys, levels):
    """Contour lines as polylines in data coordinates (matplotlib only traces them)."""
    import numpy as np  # matplotlib's own input format

    to_np = lambda t: torch.as_tensor(t).detach().cpu().numpy()
    fig, ax = plt.subplots()
    cs = ax.contour(
        to_np(xs), to_np(ys), np.ma.masked_invalid(to_np(Z)), levels=to_np(levels)
    )
    lines = [
        [[round(float(a), 3), round(float(b), 3)] for a, b in s[:: max(1, len(s) // 60)]]
        for segs in cs.allsegs
        for s in segs
        if len(s) > 2
    ]
    plt.close(fig)
    return lines


def quantile(t, qs):
    """Quantiles of the finite entries of t."""
    t = t[torch.isfinite(t)].flatten()
    return torch.quantile(t, torch.as_tensor(qs, dtype=t.dtype, device=t.device))
