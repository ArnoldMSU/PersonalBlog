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

    python make_cover.py ../../../src/content/writing/speech-compression/cover.svg
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[3]
AUDIO = ROOT / "public/audio/speech-compression"
MONO = TTFont(ROOT / "src/og/fonts/JetBrainsMono-Regular.ttf")
W, H = 1600, 1000
BG, NIGHT, INK, INK2, SOFT, ACCENT = (
    "#f5f5f7",
    "#131416",
    "#1d1d1f",
    "#6e6e73",
    "#c7c7cc",
    "#E8682A",
)
S = 1600 / 680  # cover pixels per CSS pixel: the home card shows it 680 px wide (16:10)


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
    a *= 0.985 ** np.arange(1, order + 1)  # widen the formant peaks a little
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
# Every width below is a CSS width times S, so the card shows the site's chart strokes:
# 2 px ink, 1.25 px soft, 3.5 px accent (docs/writing-template.md, chart style).
INK_W, SOFT_W, ACC_W = 2.0 * S, 1.25 * S, 3.5 * S


def curve(pts, color, width):
    return (
        f'<path d="{smooth(pts)}" fill="none" stroke="{color}" '
        f'stroke-width="{width:.2f}" stroke-linejoin="round" stroke-linecap="round"/>'
    )


def excitation(x0, base, w, h, periods=4.4):
    """An idealized voiced excitation: one smooth pulse per pitch period (a Gaussian
    peak with a soft undershoot after it) over a faint, slow breath ripple. Analytic,
    so the curve is smooth at any zoom."""
    t = np.linspace(0, 1, 2400)
    ph = (t * periods + 0.35) % 1
    pulse = np.exp(-(((ph - 0.5) / 0.045) ** 2)) - 0.16 * np.exp(
        -(((ph - 0.62) / 0.07) ** 2)
    )
    ripple = 0.04 * np.sin(2 * np.pi * 7.3 * t) + 0.025 * np.sin(2 * np.pi * 23.1 * t + 1)
    y = pulse + ripple
    pts = np.stack([x0 + w * t, base - 0.2 * h - 0.75 * h * y], -1)
    out = [line(x0, base, x0 + w, base, SOFT, SOFT_W), curve(pts, INK, INK_W)]
    # T0 bracket over the second and third peaks
    peaks = [x0 + w * ((k + 0.5 - 0.35) / periods) for k in range(int(periods) + 1)]
    peaks = [p for p in peaks if x0 <= p <= x0 + w]
    a, b = peaks[1], peaks[2]
    top = base - h - 26
    out.append(
        f'<path d="M{a:.2f},{top + 16} V{top} H{b:.2f} V{top + 16}" fill="none" '
        f'stroke="{ACCENT}" stroke-width="{SOFT_W * 1.4:.2f}" stroke-linejoin="round" '
        'stroke-linecap="round"/>'
    )
    _, tw = text(0, 0, "T₀", 11 * S, ACCENT)
    out.append(text((a + b) / 2 - tw / 2, top - 14, "T₀", 11 * S, ACCENT)[0])
    return out


def envelope(x0, base, w, h, f_max=4000.0):
    """Harmonics of the loudest vowel under its LPC envelope (bandwidth-expanded a
    little, so the formant peaks are round as in a textbook figure)."""
    f0, freqs, env = vowel()
    lo, hi = env.max() - 40, env.max() + 1
    y = lambda e: base - h * np.clip((e - lo) / (hi - lo), 0, 1)  # noqa: E731
    out = [line(x0, base, x0 + w, base, SOFT, SOFT_W)]
    k = 1
    while k * f0 < f_max:
        xk = x0 + w * k * f0 / f_max
        out.append(line(xk, base, xk, y(np.interp(k * f0, freqs, env)), SOFT, SOFT_W))
        k += 1
    pts = np.stack([x0 + w * freqs / f_max, y(env)], -1)
    out.append(curve(pts, ACCENT, ACC_W))
    return out


def reverb(x0, base, w, h):
    """A room's impulse response: the direct sound, three early reflections, then a
    smooth exponential tail of evenly spaced late reflections."""
    out = [line(x0, base, x0 + w, base, SOFT, SOFT_W)]
    for dx, v in ((0, 1.0), (34, 0.64), (58, 0.5), (90, 0.4)):
        out.append(line(x0 + 10 + dx, base, x0 + 10 + dx, base - h * v, INK, INK_W))
    n = 16
    for i in range(n):
        t = i / (n - 1)
        xi = x0 + 128 + (w - 140) * t
        v = 0.34 * np.exp(-3.2 * t) * (1 - 0.18 * (i % 2))
        out.append(line(xi, base, xi, base - h * v, SOFT, SOFT_W * 1.4))
    return out


def card(x0, y0, w, h, pitch=6.5 * S):
    """The dark card with the halftone spectrogram, original | ours. Dots on the hero's
    scale: a cell of about 6.5 CSS px, radius growing with loudness, quiet cells empty."""
    pad = 28 * S
    cols, rows = int((w - 2 * pad / 2) / pitch), int((h - pad * 1.9) / pitch)
    a, b = grid("board-orig.wav", rows, cols), grid("board-pulses-12.wav", rows, cols)
    G = np.concatenate([a[:, : cols // 2], b[:, cols // 2 :]], 1)
    q = np.clip((G - (G.max() - 50)) / 50, 0, 1) ** 1.3
    out = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="{20 * S:.1f}" '
        f'fill="{NIGHT}"/>'
    ]
    gx = x0 + (w - cols * pitch) / 2
    gy = y0 + h - pad * 0.55 - rows * pitch
    for r in range(rows):
        cy = gy + (rows - 0.5 - r) * pitch
        for c in range(cols):
            v = q[r, c]
            if v < 0.04:
                continue
            rad = pitch * (0.08 + 0.39 * v)
            out.append(
                f'<circle cx="{gx + (c + 0.5) * pitch:.2f}" cy="{cy:.2f}" r="{rad:.2f}" '
                f'fill="#ffffff" fill-opacity="{0.45 + 0.55 * v:.2f}"/>'
            )
    mid = gx + cols // 2 * pitch
    out.append(
        line(
            mid,
            y0 + pad * 0.6,
            mid,
            y0 + h - pad * 0.6,
            ACCENT,
            ACC_W * 0.7,
            f' stroke-dasharray="0.01 {pitch:.2f}"',
        )
    )
    p1, _, _ = pill(x0 + 20 * S, y0 + 18 * S, "PCM · 256 kbps", dark=True)
    _, w2, _ = pill(0, 0, "ours · 12 kbps", dark=True)
    p2, _, _ = pill(x0 + w - 20 * S - w2, y0 + 18 * S, "ours · 12 kbps", dark=True)
    return out + [p1, p2]


def arrow(x0, y0, x1, y1, color=INK2):
    """A short arrow with an open chevron head."""
    v = np.array([x1 - x0, y1 - y0], dtype=float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    a, b = np.array([x1, y1]) - 18 * v + 11 * n, np.array([x1, y1]) - 18 * v - 11 * n
    return line(x0, y0, x1, y1, color, INK_W * 0.8) + (
        f'<path d="M{a[0]:.2f},{a[1]:.2f} L{x1},{y1} L{b[0]:.2f},{b[1]:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="{INK_W * 0.8:.2f}" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def cover():
    body = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>']  # the card's white
    top, base, ph = 112, 372, 180
    for x, s in ((96, "pulses + noise"), (600, "envelope 1/A"), (1150, "reverb h[n]")):
        body.append(text(x, top, s, 12 * S, INK2)[0])
    body += excitation(96, base, 400, ph)
    body.append(arrow(522, base - ph / 2, 574, base - ph / 2))
    body += envelope(600, base, 440, ph)
    body.append(arrow(1068, base - ph / 2, 1120, base - ph / 2))
    body += reverb(1150, base, 354, ph)
    cy0 = 470
    body.append(arrow(1327, base + 22, 1327, cy0 - 18))
    body += card(96, cy0, 1408, H - cy0 - 70)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}">\n' + "\n".join(body) + "\n</svg>\n"
    )


if __name__ == "__main__":
    Path(sys.argv[1] if len(sys.argv) > 1 else "cover.svg").write_text(cover())
