"""Resample a smooth weight matrix to a new size.

A toy illustration for the post "Why neural networks should be continuous":
if a layer's weights are samples of a smooth function W(x_in, x_out), a narrower
layer is just a coarser sampling of the same function.

    python resample.py
"""

import numpy as np


def smooth_weights(n_out: int, n_in: int) -> np.ndarray:
    """Sample a smooth function W(x_in, x_out) on a uniform grid in [-1, 1]^2."""
    x_out = np.linspace(-1, 1, n_out)[:, None]
    x_in = np.linspace(-1, 1, n_in)[None, :]
    return 0.32 * np.sin(2.1 * x_in + 0.8) * np.cos(1.7 * x_out) + 0.3 * np.exp(
        -((x_in - 0.3) ** 2 + (x_out + 0.25) ** 2) * 2.4
    )


def resample(w: np.ndarray, n_out: int, n_in: int) -> np.ndarray:
    """Bilinear resampling of a weight matrix to (n_out, n_in).

    The factor n_in_old / n_in keeps the layer's output scale: the layer is a
    quadrature of an integral, so fewer nodes means larger weights per node.
    """
    old_out, old_in = w.shape
    rows = np.linspace(0, old_out - 1, n_out)
    cols = np.linspace(0, old_in - 1, n_in)
    tmp = np.stack([np.interp(cols, np.arange(old_in), r) for r in w])
    out = np.stack([np.interp(rows, np.arange(old_out), c) for c in tmp.T]).T
    return out * (old_in / n_in)


if __name__ == "__main__":
    x = np.sin(np.linspace(-1, 1, 64) * 3)  # an input signal, sampled at 64 points
    w_full = smooth_weights(64, 64)
    y_full = w_full @ x

    w_half = resample(w_full, 32, 32)  # half the channels, no retraining
    x_half = np.interp(np.linspace(0, 63, 32), np.arange(64), x)
    y_half = w_half @ x_half

    y_ref = np.interp(np.linspace(0, 63, 32), np.arange(64), y_full)
    err = np.abs(y_half - y_ref).max() / np.abs(y_ref).max()
    print(f"full: {w_full.shape}, half: {w_half.shape}, relative error: {err:.3%}")
