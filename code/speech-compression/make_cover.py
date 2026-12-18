"""Cover options for the speech write-up, in the style of the home page hero: a dark
card of halftone dots and a wireframe object in front of it.

The dots are real: the spectrogram of the post's 16 kHz demo clip (left half, 256 kbps
PCM) and of the same clip after our 12 kbps coder (right half), one dot per time-frequency
cell, sized by loudness. The wireframe lips are the mouth from the vocoder video, a
surface over (corner-to-corner, inner edge-to-border), lines darker toward the viewer.

    a  hero: dark card of dots, lips in front of its edge, two pills
    b  light: large lips over the real waveform of the clip
    c  card only: dots with the lips drawn inside in white
    d  the vocoder chain: pulses + noise -> envelope 1/A -> reverb h[n] -> the dots

    python make_cover.py OUT_DIR   # writes cover-a.svg ... cover-d.svg
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

AUDIO = Path(__file__).resolve().parents[2] / "public/audio/speech-compression"
W, H = 1600, 1200
BG, CARD, INK, SOFT, ACCENT = "#f5f5f7", "#111113", "#1d1d1f", "#c7c7cc", "#E8682A"
MONO = "JetBrains Mono, ui-monospace, monospace"
OPEN_A = (200, 0.95, 130, 0.65, 44, 62, 0.0)  # mouth for /a/


# ----------------------------------------------------------------------------------------
# Real spectrogram as halftone dots
# ----------------------------------------------------------------------------------------


def spectrogram(name, start=0.35, dur=1.5, rate=16000, hop=200, n_fft=1024):
    x, sr = sf.read(AUDIO / name)
    assert sr == rate, name
    x = torch.tensor(x[int(start * sr) : int((start + dur) * sr)], dtype=torch.float64)
    win = torch.hann_window(n_fft, dtype=torch.float64)
    S = torch.stft(x, n_fft, hop, window=win, return_complex=True).abs() ** 2
    return 10 * torch.log10(S + 1e-10)  # (freq, time) in dB


def cells(S, rows, cols, f_max=3600, rate=16000):
    """Mean power in dB on a grid, linear in frequency so the harmonics show."""
    n_f = S.shape[0]
    edges = np.linspace(60, f_max, rows + 1)
    bins = (edges / (rate / 2) * (n_f - 1)).round().astype(int)
    t_edges = np.linspace(0, S.shape[1], cols + 1).round().astype(int)
    P = 10 ** (S.numpy() / 10)
    G = np.zeros((rows, cols))
    for r in range(rows):
        b0, b1 = bins[r], max(bins[r + 1], bins[r] + 1)
        for c in range(cols):
            G[r, c] = P[b0:b1, t_edges[c] : max(t_edges[c + 1], t_edges[c] + 1)].mean()
    G = 10 * np.log10(G + 1e-12)
    return G


def dots(G, x0, y0, w, h, top_db, color="#ffffff", rmax=None):
    rows, cols = G.shape
    dx, dy = w / cols, h / rows
    rmax = rmax or 0.46 * min(dx, dy)
    q = np.clip((G - (top_db - 46)) / 46, 0, 1) ** 1.1
    out = []
    for r in range(rows):
        for c in range(cols):
            rad = 0.9 + (rmax - 0.9) * q[r, c]
            op = 0.18 + 0.82 * q[r, c]
            cx, cy = x0 + (c + 0.5) * dx, y0 + h - (r + 0.5) * dy
            out.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.2f}" fill="{color}" '
                f'fill-opacity="{op:.2f}"/>'
            )
    return out


def split_card(x0, y0, w, h, rows=84, cols=84):
    """Left half the original, right half our 12 kbps decode, same moments in time."""
    a = cells(spectrogram("board-orig.wav"), rows, cols)
    b = cells(spectrogram("board-pulses-12.wav"), rows, cols)
    top = max(a.max(), b.max())
    half = cols // 2
    G = np.concatenate([a[:, :half], b[:, half:]], 1)
    return dots(G, x0 + 28, y0 + 28, w - 56, h - 56, top)


# ----------------------------------------------------------------------------------------
# Wireframe lips (the vocoder video's mesh)
# ----------------------------------------------------------------------------------------


def rotate(P, yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    x, z = cy * x + sy * z, -sy * x + cy * z
    y, z = cp * y - sp * z, sp * y + cp * z
    return np.stack([x, y, z], -1)


def lips_mesh(Wc, ratio, h, p, tu, tl, yaw=0.0, pitch=0.12, nu=64, nv=14):
    """Upper and lower lip grids (nu, nv, 3): x right, y up, z toward the viewer."""
    v = np.linspace(0, 1, nv)[None, :]
    s_ = 0.5 - 0.5 * np.cos(np.pi * v)
    a = ratio * Wc
    grids = []
    for sign, b_ in ((1, 0.42 * h), (-1, 0.58 * h)):
        u = np.linspace(-1, 1, nu)
        xi = u * Wc
        yi = sign * b_ * np.clip(1 - (xi / a) ** 2, 0, 1) ** p
        au = np.abs(u)
        if sign > 0:  # Cupid's bow
            bow = (
                1
                + 0.16 * np.exp(-(((au - 0.2) / 0.11) ** 2))
                - 0.22 * np.exp(-((u / 0.075) ** 2))
            )
            T = tu * np.clip(1 - au**2.4, 0, 1) ** 0.75 * bow
            bulge = 0.55 * tu + 6
        else:
            T = tl * np.clip(1 - au**2.0, 0, 1) ** 0.55
            bulge = 0.75 * tl + 8
        d = np.gradient(np.c_[xi, yi], axis=0)
        n = np.c_[-d[:, 1], d[:, 0]] * sign
        n = 0 * n + np.c_[np.zeros(nu), sign * np.ones(nu)]
        X = xi[:, None] + (T * n[:, 0])[:, None] * s_
        Y = yi[:, None] + (T * n[:, 1])[:, None] * s_
        Z = (
            (bulge * T / max(tu, tl))[:, None]
            * np.sin(np.pi * (0.12 + 0.88 * v))
            * (0.35 + 0.65 * (1 - au**2))[:, None]
        )
        back = 0.55 * Wc * (1 - np.sqrt(np.clip(1 - (X / (1.45 * Wc)) ** 2, 0, 1)))
        grids.append(rotate(np.stack([X, Y, Z - back], -1), yaw, pitch))
    return grids


def lips(cx, cy, scale, ink, soft, yaw=-0.35, width=1.0):
    Wc, ratio, h, p, tu, tl, _ = OPEN_A
    grids = lips_mesh(Wc * scale, ratio, h * scale, p, tu * scale, tl * scale, yaw=yaw)
    z_all = np.concatenate([g[..., 2].ravel() for g in grids])
    lo, span = z_all.min(), np.ptp(z_all) + 1e-9
    ink, soft = np.array(hex_rgb(ink)), np.array(hex_rgb(soft))
    segs = []
    for g in grids:
        k = 1800.0 / (1800.0 - g[..., 2])
        P = np.stack([cx + g[..., 0] * k, cy - g[..., 1] * k], -1)
        for A, Z in ((P, g[..., 2]), (P.transpose(1, 0, 2), g[..., 2].T)):
            for i in range(A.shape[0]):
                for j in range(A.shape[1] - 1):
                    q = ((Z[i, j] + Z[i, j + 1]) / 2 - lo) / span
                    segs.append((q, A[i, j], A[i, j + 1]))
    segs.sort(key=lambda s: s[0])
    out = []
    for q, a, b in segs:
        col = soft + (ink - soft) * q**1.2
        out.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="#{"".join(f"{int(c):02x}" for c in col)}" '
            f'stroke-width="{width * (0.6 + 1.1 * q):.2f}" stroke-linecap="round"/>'
        )
    return out


def hex_rgb(h):
    return [int(h[i : i + 2], 16) for i in (1, 3, 5)]


# ----------------------------------------------------------------------------------------
# Pieces and options
# ----------------------------------------------------------------------------------------


def pill(x, y, text, dark=True):
    w = 15.2 * len(text) + 40
    fill, color = ("#2a2a2d", "#f5f5f7") if dark else ("#ffffff", INK)
    return (
        f'<rect x="{x}" y="{y}" width="{w:.0f}" height="52" rx="26" fill="{fill}" '
        f'fill-opacity="0.92"/><text x="{x + 20}" y="{y + 34}" font-family="{MONO}" '
        f'font-size="25" fill="{color}">{text}</text>'
    )


def svg(body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="{BG}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def option_a():
    x0, y0, w, h = 520, 90, 1000, 1020
    body = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="56" fill="{CARD}"/>']
    body += split_card(x0, y0, w, h)
    body.append(
        f'<line x1="{x0 + w / 2}" y1="{y0 + 40}" x2="{x0 + w / 2}" y2="{y0 + h - 40}" '
        f'stroke="{ACCENT}" stroke-width="3" stroke-dasharray="2 10" '
        f'stroke-linecap="round"/>'
    )
    body.append(pill(x0 + 36, y0 + 36, "PCM · 256 kbps"))
    body.append(pill(x0 + w - 330, y0 + h - 88, "ours · 12 kbps"))
    # dark lines on the page, light lines where the lips cross the card (as on the home)
    clip = f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="56"/>'
    body.append(
        f'<defs><clipPath id="in">{clip}</clipPath><mask id="out">'
        f'<rect width="{W}" height="{H}" fill="#fff"/>'
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="56" fill="#000"/>'
        "</mask></defs>"
    )
    args = dict(cx=560, cy=840, scale=1.9, yaw=-0.12, width=1.1)
    body.append('<g mask="url(#out)">')
    body += lips(ink=INK, soft="#b8b8bd", **args)
    body.append('</g><g clip-path="url(#in)">')
    body += lips(ink="#ffffff", soft="#4a4a4e", **args)
    body.append("</g>")
    return svg(body)


def option_b():
    x, sr = sf.read(AUDIO / "board-orig.wav")
    x = x[int(0.35 * sr) : int(1.85 * sr)]
    x = x / np.abs(x).max()
    n = len(x)
    body = []
    step = 6
    for i in range(0, n - step, step):
        seg = x[i : i + step]
        xx = 100 + 1400 * i / n
        hi, lo = seg.max(), seg.min()
        accent = 0.66 < i / n < 0.9
        body.append(
            f'<line x1="{xx:.1f}" y1="{960 - 170 * hi:.1f}" x2="{xx:.1f}" '
            f'y2="{960 - 170 * lo:.1f}" stroke="{ACCENT if accent else INK}" '
            f'stroke-opacity="{1 if accent else 0.55}" stroke-width="1.6"/>'
        )
    body += lips(800, 470, 2.6, INK, "#c7c7cc", yaw=-0.25, width=1.3)
    body.append(pill(100, 90, "/a/ · 198 Hz", dark=False))
    return svg(body)


def option_c():
    x0, y0, w, h = 80, 80, 1440, 1040
    body = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="56" fill="{CARD}"/>']
    body += split_card(x0, y0, w, h, rows=80, cols=120)
    body += lips(800, 610, 2.1, "#ffffff", "#3a3a3e", yaw=-0.3, width=1.2)
    body.append(pill(x0 + 36, y0 + 36, "PCM · 256 kbps"))
    body.append(pill(x0 + w - 330, y0 + h - 88, "ours · 12 kbps"))
    return svg(body)


def vowel_frame(n=512, order=18):
    """The loudest frame of the demo clip: its pitch and LPC envelope in dB."""
    x, sr = sf.read(AUDIO / "board-orig.wav")
    x = np.append(x[0], x[1:] - 0.9 * x[:-1])  # pre-emphasis, so the formants show
    hops = range(0, len(x) - n, n // 2)
    start = max(hops, key=lambda i: float(np.sum(x[i : i + n] ** 2)))
    f = x[start : start + n] * np.hanning(n)
    r = np.correlate(f, f, "full")[n - 1 :]
    lag = 60 + int(np.argmax(r[60:200]))  # 80 to 266 Hz
    a = np.linalg.solve(
        np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
        + 1e-9 * r[0] * np.eye(order),
        r[1 : order + 1],
    )
    freqs = np.linspace(0, 4000, 600)
    z = np.exp(-2j * np.pi * freqs[:, None] / sr * np.arange(1, order + 1)[None, :])
    env = -20 * np.log10(np.abs(1 - z @ a))
    return sr / lag, freqs, env


def label(x, y, text, color="#6e6e73"):
    return (
        f'<text x="{x}" y="{y}" font-family="{MONO}" font-size="26" '
        f'fill="{color}">{text}</text>'
    )


def arrow(x0, y, x1):
    return (
        f'<line x1="{x0}" y1="{y}" x2="{x1 - 6}" y2="{y}" stroke="{INK}" '
        f'stroke-width="2.4" stroke-linecap="round"/><path d="M{x1},{y} l-16,-8 v16 z" '
        f'fill="{INK}"/>'
    )


def option_d():
    f0, freqs, env = vowel_frame()
    body = []
    top, base = 150, 390  # panel row: labels at top, baselines at base
    # 1. pulses + noise, one glottal pulse per period, with a bracket for T0
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 500)
    period = 0.24
    ph = (t / period) % 1
    exc = np.exp(-(((ph - 0.12) / 0.018) ** 2)) - 0.25 * np.exp(
        -(((ph - 0.2) / 0.05) ** 2)
    )
    exc = exc + 0.05 * rng.standard_normal(len(t))
    pts = np.stack([100 + 330 * t, base - 150 * exc], -1)
    body.append(label(100, top, "pulses + noise"))
    body.append(
        f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" '
        f'stroke="{INK}" stroke-width="2.6" stroke-linejoin="round"/>'
    )
    xa, xb = 100 + 330 * (period + 0.12), 100 + 330 * (2 * period + 0.12)
    body.append(
        f'<path d="M{xa:.0f},{top + 48} v-12 H{xb:.0f} v12" fill="none" '
        f'stroke="{ACCENT}" stroke-width="2.4"/>'
    )
    body.append(label((xa + xb) / 2 - 16, top + 26, "T₀", ACCENT))
    body.append(
        f'<line x1="100" y1="{base + 30}" x2="430" y2="{base + 30}" '
        f'stroke="{SOFT}" stroke-width="1.5"/>'
    )
    body.append(arrow(460, base - 40, 540))
    # 2. envelope 1/A with the harmonics under it (real LPC of a vowel of the clip)
    x0, w, h = 570, 420, 230
    lo, hi = env.max() - 45, env.max() + 3
    yy = lambda e: base + 30 - h * np.clip((e - lo) / (hi - lo), 0, 1)  # noqa: E731
    body.append(label(x0, top, "envelope 1/A"))
    k = 1
    while k * f0 < 4000:
        e = np.interp(k * f0, freqs, env)
        xk = x0 + w * k * f0 / 4000
        body.append(
            f'<line x1="{xk:.1f}" y1="{base + 30}" x2="{xk:.1f}" '
            f'y2="{yy(e):.1f}" stroke="{INK}" stroke-width="2.4"/>'
        )
        k += 1
    pts = np.stack([x0 + w * freqs / 4000, yy(env)], -1)
    body.append(
        f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" '
        f'stroke="{ACCENT}" stroke-width="4" stroke-linejoin="round"/>'
    )
    body.append(arrow(1020, base - 40, 1100))
    # 3. reverb: direct sound, early reflections, a decaying tail
    body.append(label(1130, top, "reverb h[n]"))
    tail = np.abs(rng.standard_normal(260)) * np.exp(-np.arange(260) / 70)
    for i, v in enumerate(tail):
        xi = 1150 + 1.35 * i
        body.append(
            f'<line x1="{xi:.1f}" y1="{base + 30}" x2="{xi:.1f}" '
            f'y2="{base + 30 - 70 * v:.1f}" stroke="{SOFT}" stroke-width="1"/>'
        )
    for dx, v in ((0, 1.0), (14, 0.62), (24, 0.5), (36, 0.4)):
        body.append(
            f'<line x1="{1140 + dx}" y1="{base + 30}" x2="{1140 + dx}" '
            f'y2="{base + 30 - 190 * v:.1f}" stroke="{INK}" stroke-width="3"/>'
        )
    # 4. the real speech it makes, as the dot spectrogram on a card below
    cx0, cy0, cw, ch = 80, 520, 1440, 600
    body.append(
        f'<path d="M1300,{base + 60} C1300,{base + 110} 1300,{cy0 - 60} 1300,{cy0 - 18}" '
        f'fill="none" stroke="{INK}" stroke-width="2.4"/>'
        f'<path d="M1300,{cy0 - 4} l-8,-16 h16 z" fill="{INK}"/>'
    )
    body.append(
        f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="48" fill="{CARD}"/>'
    )
    body += split_card(cx0, cy0, cw, ch, rows=60, cols=128)
    body.append(pill(cx0 + 30, cy0 + 30, "speech · 16 kHz"))
    body.append(pill(cx0 + cw - 330, cy0 + ch - 82, "ours · 12 kbps"))
    return svg(body)


OPTIONS = {"a": option_a, "b": option_b, "c": option_c, "d": option_d}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in OPTIONS.items():
        (out / f"cover-{name}.svg").write_text(draw())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
