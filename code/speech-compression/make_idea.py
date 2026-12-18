"""The idea behind the DCT-domain envelope coder, as one idealized figure: a vowel is
harmonics of F0 on a vocal-tract envelope; blurring the magnitudes gives the envelope;
dividing by it leaves a regular comb across frequency, close to periodic; one more
cosine transform of that comb gives a few pulses, one per pitch period.

The spectrum is analytic, not measured: harmonics of 125 Hz, each drawn as the main lobe
of a long window, under the envelope of the vowel /a/ (three formants).

    python make_idea.py   # writes data/idea.json
"""

import json
import math

import torch
from codecflow.core import DTYPE
from make_assets import DATA

F0 = 125.0
FS = 8000
FORMANTS = [(700.0, 130.0), (1220.0, 70.0), (2600.0, 160.0)]  # (Hz, bandwidth Hz)
LOBE = 6.0  # Hz, width of one harmonic's peak (a long window)
BLUR = 160.0  # Hz, width of the blur (more than one harmonic spacing)


def envelope(f):
    """|1/A(e^{jω})| of an all-pole filter with one pole pair per formant."""
    z = torch.exp(-1j * 2 * math.pi * f.to(torch.complex128) / FS)
    a = torch.ones_like(z)
    for fc, bw in FORMANTS:
        r = math.exp(-math.pi * bw / FS)
        p = r * complex(math.cos(2 * math.pi * fc / FS), math.sin(2 * math.pi * fc / FS))
        a = a * (1 - p * z) * (1 - p.conjugate() * z)
    e = 1 / a.abs()
    tilt = 1 / (1 + (f / 3000.0) ** 2)  # glottal roll-off
    return e * tilt


def main():
    f = torch.linspace(0, 4000, 1601, dtype=DTYPE)
    E = envelope(f)
    harm = torch.arange(1, int(4000 / F0) + 1, dtype=DTYPE) * F0
    comb = torch.exp(-0.5 * ((f[:, None] - harm[None]) / LOBE) ** 2).sum(1)
    X = E * comb
    # the blur: a Gaussian average of |X| over frequency, then rescaled so that it
    # touches the peaks (one constant for the whole frame)
    df = float(f[1] - f[0])
    k = torch.arange(-int(3 * BLUR / df), int(3 * BLUR / df) + 1, dtype=DTYPE) * df
    w = torch.exp(-0.5 * (k / (BLUR / 2.355)) ** 2)
    w = w / w.sum()
    pad = len(k) // 2
    Xp = torch.cat([X[1 : pad + 1].flip(0), X, X[-pad - 1 : -1].flip(0)])
    B = torch.nn.functional.conv1d(Xp[None, None], w.flip(0)[None, None])[0, 0]
    B = B * float((X / B).max())
    U = X / B
    top = float(X.max())
    # the transform of the comb: u(t) = Σ_f U(f) cos(2π f t), pulses every 1/F0
    t = torch.linspace(0, 0.03, 601, dtype=DTYPE)
    u = (U[None] * torch.cos(2 * math.pi * f[None] * t[:, None])).sum(1)

    def r(v, d=4):
        return [round(float(a), d) for a in v]

    out = {
        "f": r(f / 1000, 4),
        "x": r(X / top),
        "env": r(B / top),
        "true": r(E / float(E.max()) * float(B.max()) / top),
        "u": r(U / float(U.max())),
        "t": r(t * 1000, 3),
        "pulses": r(u / float(u.abs().max())),
        "f0": F0,
    }
    (DATA / "idea.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
