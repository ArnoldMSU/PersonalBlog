"""Cover options for the speech write-up, in the style of the site's figures.

A synthetic voice glides from /a/ to /i/ while its pitch rises and falls. Its spectrum
at time t is the vocal-tract envelope (three formant resonances and a spectral tilt)
times a harmonic comb at the pitch, which is the source-filter model of the post.

    a  waterfall: spectra over time as a 3D wireframe, envelopes in orange
    b  source x filter: one spectrum, harmonics under the orange envelope
    c  waveform to bits: a vowel sampled, quantized and sent as bits
    d  dot spectrogram: dots sized by energy, formant tracks in orange

    python make_cover.py OUT_DIR   # writes cover-a.svg ... cover-d.svg
"""

import math
import sys
from pathlib import Path

import torch

W, H = 1600, 1200
INK, SOFT, ACCENT, BG = "#1d1d1f", "#b8b8bd", "#E8682A", "#ffffff"
F_MAX = 4000.0


# ----------------------------------------------------------------------------------------
# Synthetic voice
# ----------------------------------------------------------------------------------------


def formants(t):
    """Formant frequencies and bandwidths gliding from /a/ (t = 0) to /i/ (t = 1)."""
    s = 0.5 - 0.5 * math.cos(math.pi * t)
    f = [700 + (300 - 700) * s, 1220 + (2300 - 1220) * s, 2600 + (3000 - 2600) * s]
    return f, [90.0, 110.0, 160.0]


def pitch(t):
    return 125 + 45 * math.sin(math.pi * (0.2 + 0.9 * t))


def envelope(f, t):
    """Vocal-tract envelope in dB: three resonances and a -6 dB per octave tilt."""
    fs, bs = formants(t)
    e = torch.zeros_like(f)
    for k, (fk, bk) in enumerate(zip(fs, bs)):
        e = e + (1.0 - 0.25 * k) / (1 + ((f - fk) / bk) ** 2)
    return 20 * torch.log10(e + 0.03) - 6 * torch.log2(1 + f / 500)


def spectrum(f, t, width=18.0):
    """Log spectrum of the voiced frame: the envelope times a harmonic comb."""
    f0 = pitch(t)
    comb = torch.zeros_like(f)
    for k in range(1, int(F_MAX / f0) + 2):
        comb = comb + torch.exp(-(((f - k * f0) / width) ** 2))
    return envelope(f, t) + 20 * torch.log10(comb + 0.02)


def unit(x, lo, hi):
    return ((x - lo) / (hi - lo)).clamp(0, 1)


# ----------------------------------------------------------------------------------------
# SVG helpers
# ----------------------------------------------------------------------------------------


def path(points):
    """Smooth path through points (Catmull-Rom as cubic Beziers)."""
    p = [(float(x), float(y)) for x, y in points]
    d = [f"M{p[0][0]:.2f},{p[0][1]:.2f}"]
    for i in range(len(p) - 1):
        a, b, c, e = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]
        c1 = (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6)
        c2 = (c[0] - (e[0] - b[0]) / 6, c[1] - (e[1] - b[1]) / 6)
        d.append(
            f"C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {c[0]:.2f},{c[1]:.2f}"
        )
    return " ".join(d)


def stroke(d, color=INK, width=1.4, opacity=1.0, extra=""):
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-opacity="{opacity}" stroke-linecap="round" stroke-linejoin="round"'
        f"{extra}/>"
    )


def svg(body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="{BG}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


# ----------------------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------------------


def waterfall(frames=30, bins=500):
    """Spectra over time as a wireframe; back frames fade, envelopes in orange."""
    f = torch.linspace(60, F_MAX, bins, dtype=torch.float64)
    body = []
    for i in range(frames):
        t = i / (frames - 1)
        depth = 1 - t  # t = 0 at the back
        x0, y0 = 170 + 230 * depth, 1000 - 560 * depth
        width = 1150 - 260 * depth
        height = 430 - 120 * depth
        s = unit(spectrum(f, t, width=40.0), -55, 12)
        e = unit(envelope(f, t) + 4, -55, 12)
        xs = x0 + width * (f / F_MAX)
        line = torch.stack([xs, y0 - height * s], -1)
        env = torch.stack([xs, y0 - height * e], -1)
        fade = 0.18 + 0.82 * t**1.5
        # mask what is behind this frame
        poly = torch.cat([line, torch.tensor([[xs[-1], y0 + 4], [xs[0], y0 + 4]])])
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in poly.tolist())
        body.append(f'<polygon points="{pts}" fill="{BG}"/>')
        body.append(stroke(path(line), INK, 1.3, 0.55 * fade))
        body.append(stroke(path(env), ACCENT, 2.2 if i == frames - 1 else 1.2, fade))
    return svg(body)


def source_filter(bins=900):
    """One frame: harmonic lines under the orange envelope, a pulse train at left."""
    t = 0.35
    f = torch.linspace(60, F_MAX, bins, dtype=torch.float64)
    x0, y0, width, height = 520, 930, 960, 640
    lo, hi = -62, 6
    e = unit(envelope(f, t), lo, hi)
    xs = x0 + width * f / F_MAX
    body = []
    f0 = pitch(t)
    for k in range(1, int(F_MAX / f0) + 1):
        fk = torch.tensor([k * f0], dtype=torch.float64)
        xk = float(x0 + width * fk / F_MAX)
        yk = float(y0 - height * unit(envelope(fk, t), lo, hi))
        body.append(stroke(f"M{xk:.2f},{y0} L{xk:.2f},{yk:.2f}", INK, 3, 0.85))
        body.append(
            f'<circle cx="{xk:.2f}" cy="{yk:.2f}" r="8" fill="{INK}" '
            f'stroke="{BG}" stroke-width="3"/>'
        )
    body.append(stroke(path(torch.stack([xs, y0 - height * e], -1)), ACCENT, 5))
    body.append(stroke(f"M{x0 - 10},{y0} L{x0 + width + 10},{y0}", SOFT, 1.5))
    # source: a glottal pulse train, decaying into the filter
    for k in range(6):
        xk = 110 + 58 * k
        body.append(stroke(f"M{xk},{y0} L{xk},{y0 - 360}", INK, 3, 0.85))
        body.append(
            f'<circle cx="{xk}" cy="{y0 - 360}" r="8" fill="{INK}" '
            f'stroke="{BG}" stroke-width="3"/>'
        )
    body.append(stroke(f"M90,{y0} L430,{y0}", SOFT, 1.5))
    return svg(body)


def vowel(n, t0=0.3):
    """A short vowel waveform: harmonics weighted by the envelope, with an onset."""
    t = torch.linspace(0, 1, n, dtype=torch.float64)
    f0 = pitch(t0)
    x = torch.zeros_like(t)
    for k in range(1, 20):
        a = 10 ** (float(envelope(torch.tensor([k * f0]), t0)) / 20)
        x = x + a * torch.sin(2 * math.pi * k * 3.2 * t + 0.7 * k)
    x = x * torch.sin(math.pi * t) ** 0.6
    return t, x / x.abs().max()


def waveform_bits():
    """A vowel drawn smooth, then sampled and quantized, then sent as bits."""
    body = []
    t, x = vowel(1400)
    yc, amp = 600, 330
    left, right = 80, 1520
    split1, split2 = 0.42, 0.7
    xs = left + (right - left) * t
    smooth = t <= split1
    pts = torch.stack([xs[smooth], yc - amp * x[smooth]], -1)
    body.append(stroke(path(pts), INK, 3.2))
    # sampled and quantized
    levels = 16
    ts = torch.arange(split1, split2, 0.0085, dtype=torch.float64)
    idx = (ts * (len(t) - 1)).round().long()
    q = torch.round(x[idx] * (levels / 2)) / (levels / 2)
    for tk, qk in zip(ts.tolist(), q.tolist()):
        xk = left + (right - left) * tk
        yk = yc - amp * qk
        body.append(stroke(f"M{xk:.2f},{yc} L{xk:.2f},{yk:.2f}", SOFT, 2))
        body.append(
            f'<circle cx="{xk:.2f}" cy="{yk:.2f}" r="7" fill="{INK}" '
            f'stroke="{BG}" stroke-width="3"/>'
        )
    # bits
    gen = torch.Generator().manual_seed(7)
    cols, rows, size, gap = 12, 14, 18, 8
    bx0 = left + (right - left) * split2 + 40
    by0 = yc - rows * (size + gap) / 2
    for c in range(cols):
        for r in range(rows):
            on = bool(torch.rand(1, generator=gen) < 0.5)
            fade = 1 - c / cols * 0.7
            keep = abs(r - rows / 2 + 0.5) < (rows / 2) * (1 - 0.6 * c / cols) + 0.5
            if not keep:
                continue
            x = bx0 + c * (size + gap)
            y = by0 + r * (size + gap)
            fill = ACCENT if on else BG
            body.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{size}" height="{size}" rx="4" '
                f'fill="{fill}" fill-opacity="{fade:.2f}" stroke="{ACCENT}" '
                f'stroke-opacity="{fade:.2f}" stroke-width="2"/>'
            )
    body.append(stroke(f"M{left},{yc} L{bx0 - 30:.0f},{yc}", SOFT, 1.2, 0.8))
    return svg(body)


def dot_spectrogram(cols=60, rows=44):
    """Dots sized by energy over time and frequency; formant tracks in orange."""
    x0, x1, y0, y1 = 110, 1490, 1060, 140
    f = torch.linspace(80, F_MAX, rows, dtype=torch.float64)
    body = []
    for c in range(cols):
        t = c / (cols - 1)
        s = unit(spectrum(f, t, width=70.0), -48, 8) ** 1.6
        x = x0 + (x1 - x0) * t
        for r in range(rows):
            y = y0 + (y1 - y0) * r / (rows - 1)
            rad = 1.5 + 11 * float(s[r])
            body.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{rad:.2f}" fill="{INK}" '
                f'fill-opacity="{0.25 + 0.7 * float(s[r]):.2f}"/>'
            )
    ts = torch.linspace(0, 1, 200, dtype=torch.float64)
    for k in range(3):
        pts = [
            (x0 + (x1 - x0) * t, y0 + (y1 - y0) * (formants(t)[0][k] - 80) / (F_MAX - 80))
            for t in ts.tolist()
        ]
        body.append(stroke(path(pts), ACCENT, 5, 0.95))
    return svg(body)


OPTIONS = {
    "a": waterfall,
    "b": source_filter,
    "c": waveform_bits,
    "d": dot_spectrogram,
}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in OPTIONS.items():
        (out / f"cover-{name}.svg").write_text(draw())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
