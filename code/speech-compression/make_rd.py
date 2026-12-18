"""Bit allocation as an optimization problem, for the MDCT-domain LPC coder.

Each 20 ms frame may choose its filter quantizer (split VQ, 24 or 30 bits), its gain
quantizer (4 or 6 bits) and its rate (0.5x to 2x the target), sent with a 5-bit mode.
The encoder picks, per frame, the option that minimizes −SNR_t + λ·R_t, with λ found by
bisection so that the mean rate is the target (codecflow RDLPC). Also: the cheapest
option per frame that reaches a target SNR.

    python make_rd.py   # writes data/rd.json
"""

import json

import torch
from make_assets import DATA, SR, load, numpy
from make_coders import NAMES, dct_lpc_codec, lsf_vq, mean_quality

from codecflow import RDLPC, Codec, LogUniform

GRID = [24, 16, 12]
FACTORS = (0.5, 0.75, 1, 1.25, 1.5, 2)
GAINS = [LogUniform(4, 1e-4, 10.0), LogUniform(6, 1e-4, 10.0)]


def rd_codec(kbps=None, target_snr=None, variable=True):
    rates = [kbps * f for f in FACTORS] if variable and kbps else [kbps or 16]
    if target_snr is not None:
        rates = [8, 12, 16, 20, 24, 32]
    stage = RDLPC(
        [lsf_vq("nb-24"), lsf_vq("nb-30")],
        GAINS,
        rates,
        kbps=kbps if target_snr is None else None,
        target_snr=target_snr,
        hop=160,
        shape=1.6,
        noise_fill=0.3,
    )
    return Codec([stage], "MDCT-domain LPC, RD-optimized")


def kbps_of(codec):
    """Mean steady rate over the test clips."""
    rates = []
    for n in NAMES:
        out = codec(load(n), SR)
        rates.append(sum(out.bits.values()) * SR / 160 / 1000)
    return round(sum(rates) / len(rates), 2)


def q(codec):
    return mean_quality(lambda s: numpy(codec(s, SR).audio))


def frames_view(clip="en-female", kbps=16, seconds=(0.5, 2.5)):
    """Per frame: level, bits (filter, gain, bins) and SNR, fixed vs optimized."""
    x = load(clip)
    out = {}
    for name, codec in (("fixed", None), ("rd", rd_codec(kbps))):
        if codec is None:
            st = dct_lpc_codec(kbps).stages[0]
            raw = st.frames(torch.as_tensor(x, dtype=torch.float64))
            fb, gb = st.lpc_quant.total_bits(10), st.gain_quant.bits
            n = len(raw)
            parts = torch.tensor([[fb, gb, st.budget(SR)]] * n, dtype=torch.float64)
            # SNR of the fixed coder, measured like the optimizer's
            ref = rd_codec(kbps, variable=False).stages[0]
            ref.options = [(st.lpc_quant, st.gain_quant, kbps)]
            ref.mode_bits = 0
            _, ctx = Codec([ref]).encode(x, SR)
            snr = ctx["snr"]
        else:
            st = codec.stages[0]
            _, ctx = codec.encode(x, SR)
            table = torch.tensor(
                [st.split(o, SR) for o in st.options], dtype=torch.float64
            )
            parts = table[ctx["mode"].long()]
            parts[:, 2] += st.mode_bits  # count the mode with the bins' side
            snr = ctx["snr"]
            out["lambda"] = round(float(ctx["lambda"]), 4)
        out[name] = {"bits": parts.tolist(), "snr": snr.tolist()}
    st = dct_lpc_codec(kbps).stages[0]
    raw = st.frames(torch.as_tensor(x, dtype=torch.float64))
    level = 10 * torch.log10(raw.pow(2).mean(1) + 1e-10)
    a, b = int(seconds[0] * 50), int(seconds[1] * 50)
    r = lambda v, d=2: [round(float(u), d) for u in v]  # noqa: E731
    total = torch.tensor(out["rd"]["bits"], dtype=torch.float64).sum(1)
    t_s, smooth = smooth_rate(total, a, b)
    return {
        "ts": r(t_s, 4),
        "rd_smooth": r(smooth, 2),
        "t": r(torch.arange(a, b) * 0.02, 2),
        "level": r(level[a:b] - level.max(), 2),
        "fixed": {
            "bits": [r(p, 1) for p in out["fixed"]["bits"][a:b]],
            "snr": r(out["fixed"]["snr"][a:b]),
        },
        "rd": {
            "bits": [r(p, 1) for p in out["rd"]["bits"][a:b]],
            "snr": r(out["rd"]["snr"][a:b]),
        },
        "lambda": out["lambda"],
    }


def smooth_rate(bits, a, b, sigma=2.5, points=401):
    """Bits per frame averaged with a Gaussian of `sigma` frames (≈ 100 ms wide), on a
    fine time grid: frame t is centred at 20·t ms."""
    t = torch.linspace(a, b - 1, points, dtype=torch.float64)
    frames = torch.arange(len(bits), dtype=torch.float64)
    w = torch.exp(-0.5 * ((t[:, None] - frames[None]) / sigma) ** 2)
    return t * 0.02, (w * bits[None]).sum(1) / w.sum(1)


def main():
    rows = []
    for kb in GRID:
        row = {
            "kbps": kb,
            "fixed": q(dct_lpc_codec(kb)),
            "modes": q(rd_codec(kb, variable=False)),
            "rd": q(rd_codec(kb)),
            "rd_kbps": kbps_of(rd_codec(kb)),
        }
        print(row, flush=True)
        rows.append(row)
    targets = []
    for snr in (6, 9, 12, 15):
        c = rd_codec(target_snr=snr)
        t = {"snr": snr, "kbps": kbps_of(c), **q(c)}
        print(t, flush=True)
        targets.append(t)
    data = {"grid": rows, "targets": targets, "view": frames_view()}
    (DATA / "rd.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
