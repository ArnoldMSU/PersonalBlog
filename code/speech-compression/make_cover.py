"""Cover of the speech write-up: the source-filter chain of the vocoder video flowing into
the real spectrogram of a spoken sentence, drawn as halftone dots on the site's dark card
(as in the home page hero).

Top row, left to right: the excitation (a glottal pulse train with a little aspiration
noise), the vocal-tract envelope 1/|A| over the harmonics (the real LPC envelope and pitch
of the loudest vowel of the demo clip), and a room's impulse response h[n]. Below: the
spectrogram of the demo clip, one dot per time-frequency cell sized by loudness; the
left half is the original, the right half the same moments after our 12 kbps coder.

Text is converted to outlines with the site's fonts (src/og/fonts), so the SVG looks the
same everywhere, also as an <img> and in link previews.

    python make_cover.py ../../src/content/writing/speech-compression/cover.svg
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[2]
AUDIO = ROOT / "public/audio/speech-compression"
MONO = TTFont(ROOT / "src/og/fonts/JetBrainsMono-Regular.ttf")
W, H = 1600, 1200
BG, NIGHT, INK, INK2, SOFT, ACCENT = (
    "#f5f5f7",
    "#131416",
    "#1d1d1f",
    "#6e6e73",
    "#c7c7cc",
    "#E8682A",
)
S = 2.6  # cover pixels per CSS pixel when the card shows it about 600 px wide


# ----------------------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------------------


def text(x, y, s, size, fill, font=MONO):
    """Text as outlines: x, y is the left end of the baseline."""
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    k = size / font["head"].unitsPerEm
    out, pen_x = [], x
    for ch in s:
        name = cmap.get(ord(ch), ".notdef")
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(TransformPen(pen, (k, 0, 0, -k, pen_x, y)))
        if pen.getCommands():
            out.append(pen.getCommands())
        pen_x += glyphs[name].width * k
    return f'<path d="{" ".join(out)}" fill="{fill}"/>', pen_x - x


def smooth(points):
    """Path through the points as Catmull-Rom curves in cubic Bezier form."""
    p = np.asarray(points, dtype=float)
    d = [f"M{p[0, 0]:.2f},{p[0, 1]:.2f}"]
    for i in range(len(p) - 1):
        a, b, c, e = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]
        c1, c2 = b + (c - a) / 6, c - (e - b) / 6
        d.append(
            f"C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {c[0]:.2f},{c[1]:.2f}"
        )
    return " ".join(d)


def line(x0, y0, x1, y1, color, width, extra=""):
    return (
        f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="{color}" '
        f'stroke-width="{width}" stroke-linecap="round"{extra}/>'
    )


def arrow(x0, y0, x1, y1):
    """A thin arrow with an open chevron head."""
    v = np.array([x1 - x0, y1 - y0], dtype=float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x1, y1])
    a, b = tip - 16 * v + 9 * n, tip - 16 * v - 9 * n
    return line(x0, y0, x1, y1, INK, 2.6 * 1.0) + (
        f'<path d="M{a[0]:.1f},{a[1]:.1f} L{x1},{y1} L{b[0]:.1f},{b[1]:.1f}" '
        f'fill="none" stroke="{INK}" stroke-width="2.6" stroke-linecap="round" '
        'stroke-linejoin="round"/>'
    )


def dot(x, y, r=7.0):
    """The site's chart dot: ink with a white ring."""
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{INK}" stroke="#ffffff" '
        'stroke-width="3"/>'
    )


def pill(x, y, s, dark):
    """The hero's mono pill: 12 px text, 8 x 16 px padding, scaled to the cover."""
    size, px, py = 11 * S, 14 * S, 7 * S
    probe, w = text(0, 0, s, size, "#000")
    h = size + 2 * py
    bg, fg = ("#2b2c2f", BG) if dark else ("rgba(255,255,255,0.92)", INK)
    body, _ = text(x + px, y + py + 0.78 * size, s, size, fg)
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w + 2 * px:.1f}" height="{h:.1f}" '
        f'rx="{h / 2:.1f}" fill="{bg}"/>' + body,
        w + 2 * px,
        h,
    )


# ----------------------------------------------------------------------------------------
# Data: the demo clip
# ----------------------------------------------------------------------------------------


def load(name):
    x, sr = sf.read(AUDIO / name)
    return np.asarray(x, dtype=np.float64), sr


def vowel(n=512, order=18):
    """Pitch and LPC envelope (dB over 0-4 kHz) of the loudest frame of the clip."""
    x, sr = load("board-orig.wav")
    x = np.append(x[0], x[1:] - 0.9 * x[:-1])
    start = max(
        range(0, len(x) - n, n // 2), key=lambda i: float(x[i : i + n] @ x[i : i + n])
    )
    f = x[start : start + n] * np.hanning(n)
    r = np.correlate(f, f, "full")[n - 1 :]
    lag = 60 + int(np.argmax(r[60:200]))
    R = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
    a = np.linalg.solve(R + 1e-9 * r[0] * np.eye(order), r[1 : order + 1])
    freqs = np.linspace(0, 4000, 800)
    z = np.exp(-2j * np.pi * freqs[:, None] / sr * np.arange(1, order + 1)[None, :])
    return sr / lag, freqs, -20 * np.log10(np.abs(1 - z @ a))


def grid(name, rows, cols, start=0.35, dur=1.5, f_max=4000.0):
    """Power in dB on a rows x cols grid over [start, start + dur] s and 60 Hz..f_max."""
    x, sr = load(name)
    x = torch.tensor(x[int(start * sr) : int((start + dur) * sr)])
    n_fft, hop = 1024, 128
    win = torch.hann_window(n_fft, dtype=torch.float64)
    P = torch.stft(x, n_fft, hop, window=win, return_complex=True).abs().pow(2).numpy()
    f_edges = (np.linspace(60, f_max, rows + 1) / (sr / 2) * (P.shape[0] - 1)).astype(int)
    t_edges = np.linspace(0, P.shape[1], cols + 1).astype(int)
    G = np.zeros((rows, cols))
    for r in range(rows):
        band = P[f_edges[r] : max(f_edges[r + 1], f_edges[r] + 1)]
        for c in range(cols):
            G[r, c] = band[:, t_edges[c] : max(t_edges[c + 1], t_edges[c] + 1)].mean()
    return 10 * np.log10(G + 1e-12)


# ----------------------------------------------------------------------------------------
# The cover
# ----------------------------------------------------------------------------------------


def excitation(x0, base, w, h):
    """Glottal pulses (Rosenberg-like opening, sharp closure) plus smoothed noise."""
    rng = np.random.default_rng(5)
    t = np.linspace(0, 1, 900)
    period = 0.225
    ph = (t + 0.06) / period % 1
    open_ = np.where(ph < 0.4, 0.5 - 0.5 * np.cos(np.pi * ph / 0.4), 0.0)
    close = np.where((ph >= 0.4) & (ph < 0.5), np.cos(np.pi * (ph - 0.4) / 0.2), 0.0)
    flow = open_ * (ph < 0.4) + close
    d = np.gradient(flow)  # the derivative: the sharp negative spike at closure
    d = -d / np.abs(d).max()
    noise = np.convolve(rng.standard_normal(len(t)), np.ones(9) / 9, "same")
    y = d + 0.07 * noise
    pts = np.stack([x0 + w * t, base - h * (0.12 + 0.75 * y)], -1)
    out = [line(x0, base, x0 + w, base, SOFT, 2)]
    out.append(
        f'<path d="{smooth(pts)}" fill="none" stroke="{INK}" stroke-width="3.2" '
        'stroke-linejoin="round"/>'
    )
    # T0 bracket between two closures
    k = np.where((ph[1:] < ph[:-1]))[0]
    closures = [x0 + w * t[i] - w * 0.5 * period * 0.0 for i in k]
    if len(closures) >= 3:
        a, b = closures[1] - 0.55 * period * w, closures[2] - 0.55 * period * w
        top = base - h - 18
        out.append(
            f'<path d="M{a:.1f},{top + 14} V{top} H{b:.1f} V{top + 14}" fill="none" '
            f'stroke="{ACCENT}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        t0, tw = text(0, 0, "T₀", 12 * S, ACCENT)
        lab, _ = text((a + b) / 2 - tw / 2, top - 14, "T₀", 12 * S, ACCENT)
        out.append(lab)
    return out


def envelope(x0, base, w, h):
    f0, freqs, env = vowel()
    lo, hi = env.max() - 42, env.max() + 2
    y = lambda e: base - h * np.clip((e - lo) / (hi - lo), 0, 1)  # noqa: E731
    out = [line(x0, base, x0 + w, base, SOFT, 2)]
    k = 1
    while k * f0 < 4000:
        xk = x0 + w * k * f0 / 4000
        yk = y(np.interp(k * f0, freqs, env))
        out.append(line(xk, base, xk, yk, INK, 2.6))
        k += 1
    pts = np.stack([x0 + w * freqs / 4000, y(env)], -1)
    out.append(
        f'<path d="{smooth(pts[::4])}" fill="none" stroke="{ACCENT}" '
        'stroke-width="4.6" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    return out


def reverb(x0, base, w, h):
    rng = np.random.default_rng(11)
    out = [line(x0, base, x0 + w, base, SOFT, 2)]
    n = 64
    for i in range(n):
        t = i / n
        v = (0.7 + 0.3 * rng.random()) * np.exp(-4.0 * t)
        xi = x0 + 70 + (w - 70) * t
        out.append(line(xi, base, xi, base - 0.62 * h * v, SOFT, 2))
    for dx, v in ((0, 1.0), (22, 0.66), (38, 0.52), (58, 0.42)):
        out.append(line(x0 + 8 + dx, base, x0 + 8 + dx, base - h * v, INK, 3.2))
    return out


def card(x0, y0, w, h, pitch=10.5):
    """The dark card with the halftone spectrogram, original | ours."""
    cols, rows = int((w - 2 * 36) / pitch), int((h - 2 * 36) / pitch)
    a, b = grid("board-orig.wav", rows, cols), grid("board-pulses-12.wav", rows, cols)
    G = np.concatenate([a[:, : cols // 2], b[:, cols // 2 :]], 1)
    q = np.clip((G - (G.max() - 48)) / 48, 0, 1) ** 1.25
    out = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="{20 * S}" fill="{NIGHT}"/>'
    ]
    gx = x0 + (w - cols * pitch) / 2
    gy = y0 + (h - rows * pitch) / 2
    rmax = 0.47 * pitch
    for r in range(rows):
        cy = gy + (rows - 0.5 - r) * pitch
        for c in range(cols):
            cx = gx + (c + 0.5) * pitch
            v = q[r, c]
            rad = 1.05 + (rmax - 1.05) * v
            op = 0.16 + 0.84 * v**0.8
            out.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rad:.2f}" '
                f'fill="#ffffff" fill-opacity="{op:.3f}"/>'
            )
    mid = gx + cols // 2 * pitch
    out.append(
        line(
            mid,
            y0 + 30,
            mid,
            y0 + h - 30,
            ACCENT,
            2.6,
            ' stroke-dasharray="0.1 11" stroke-opacity="0.9"',
        )
    )
    p1, _, _ = pill(x0 + 24 * S, y0 + 24 * S, "PCM · 256 kbps", dark=True)
    p2, w2, h2 = pill(0, 0, "ours · 12 kbps", dark=True)
    p2, _, _ = pill(
        x0 + w - 24 * S - w2, y0 + 24 * S, "ours · 12 kbps", dark=True
    )
    return out + [p1, p2]


def cover():
    body = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    top, base, ph = 128, 400, 190
    for x, s in ((96, "pulses + noise"), (600, "envelope 1/A"), (1150, "reverb h[n]")):
        body.append(text(x, top, s, 12 * S, INK2)[0])
    body += excitation(96, base, 400, ph)
    body.append(arrow(520, base - ph / 2, 575, base - ph / 2))
    body += envelope(600, base, 440, ph)
    body.append(arrow(1065, base - ph / 2, 1120, base - ph / 2))
    body += reverb(1150, base, 354, ph)
    cx0, cy0, cw, ch = 96, 520, 1408, 600
    body.append(
        f'<path d="M1327,{base + 22} C1327,{base + 70} 1327,{cy0 - 60} 1327,{cy0 - 18}" '
        f'fill="none" stroke="{INK}" stroke-width="2.6" stroke-linecap="round"/>'
        f'<path d="M1318,{cy0 - 34} L1327,{cy0 - 18} L1336,{cy0 - 34}" fill="none" '
        f'stroke="{INK}" stroke-width="2.6" stroke-linecap="round" '
        'stroke-linejoin="round"/>'
    )
    body += card(cx0, cy0, cw, ch)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}">\n' + "\n".join(body) + "\n</svg>\n"
    )


if __name__ == "__main__":
    Path(sys.argv[1] if len(sys.argv) > 1 else "cover.svg").write_text(cover())
