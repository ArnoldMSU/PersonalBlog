"""Before and after μ-law: where 8 bits put their noise. One 8 kHz clip, quantized with
8 uniform bits and with 8 bits of μ-law (μ = 255); per 20 ms, the level of the speech
and of each coder's error. Also the companding curve F on [0, 1].

    python make_mulaw_view.py   # writes data/mulaw.json
"""

import json
import math

import torch
from make_assets import DATA, SR, load

MU, BITS, SECONDS = 255.0, 8, 6.0


def uniform(x):
    step = 2 / 2**BITS
    return (
        torch.floor(x / step).clamp(-(2 ** (BITS - 1)), 2 ** (BITS - 1) - 1) + 0.5
    ) * step


def mu_law(x):
    y = torch.sign(x) * torch.log1p(MU * x.abs()) / math.log1p(MU)
    y = uniform(y)
    return torch.sign(y) * torch.expm1(y.abs() * math.log1p(MU)) / MU


def level_db(v, hop):
    """RMS level of 20 ms frames every `hop` samples, in dB, lightly smoothed."""
    fr = v.unfold(0, SR // 50, hop)
    db = 10 * torch.log10(fr.pow(2).mean(1) + 1e-10)
    kernel = torch.ones(1, 1, 5, dtype=db.dtype) / 5
    return torch.nn.functional.conv1d(db[None, None], kernel)[0, 0]  # no padded ends


def main():
    x = torch.tensor(load("en-male")[: int(SECONDS * SR)])
    x = x / x.abs().max()
    hop = SR // 200  # 5 ms
    s = level_db(x, hop)
    eu = level_db(uniform(x) - x, hop)
    em = level_db(mu_law(x) - x, hop)
    t = (torch.arange(len(s)) + 2) * hop / SR
    a = torch.linspace(0, 1, 400, dtype=torch.float64)
    curve = torch.log1p(MU * a) / math.log1p(MU)
    r = lambda v: [round(float(u), 2) for u in v]  # noqa: E731
    out = {
        "t": r(t),
        "speech": r(s),
        "uniform": r(eu),
        "mulaw": r(em),
        "a": [round(float(u), 4) for u in a],
        "F": [round(float(u), 4) for u in curve],
    }
    (DATA / "mulaw.json").write_text(json.dumps(out) + "\n")
    print(
        "uniform noise",
        round(float(eu.mean()), 1),
        "mulaw noise range",
        round(float(em.min()), 1),
        round(float(em.max()), 1),
        "speech",
        round(float(s.min()), 1),
        round(float(s.max()), 1),
    )


if __name__ == "__main__":
    main()
