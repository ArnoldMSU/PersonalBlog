/**
 * 2D canvas visuals: Hopf fibration ("hopf"), winding orbit on an invariant torus ("wind"),
 * Integral Neural Network ("inn": permuted weights → smooth surface → resample), speech spectra over time
 * ("speech": harmonics × vocal tract → envelope → a few numbers). They tilt with the pointer.
 */
import { ptr } from './pointer';
import { animate } from './loop';

type V3 = [number, number, number];
interface Mini {
  ctx: CanvasRenderingContext2D; W: number; H: number; kind: string;
  rx: number; ry: number; ax: number; ay: number; t0: number; perm: number[]; lab: number;
  label: HTMLElement | null;
}

export const INN_LABELS = ['discrete weights · permuted', 'continuous W(x_in, x_out)', 'resample: any size'];
export const SPEECH_LABELS = ['spectrum · harmonics × vocal tract', 'vocal tract · the envelope', 'parameters · 54 bits a frame'];

function proj(p: V3, g: Mini, sc: number): V3 {
  const ay = g.ay, ax = g.ax;
  const x = p[0] * Math.cos(ay) - p[2] * Math.sin(ay); let z = p[0] * Math.sin(ay) + p[2] * Math.cos(ay);
  const y = p[1] * Math.cos(ax) - z * Math.sin(ax); z = p[1] * Math.sin(ax) + z * Math.cos(ax);
  const f = 3.4 / (3.4 + z);
  return [g.W / 2 + x * sc * f, g.H / 2 - y * sc * f, z];
}
function line(g: Mini, a: V3, b: V3, al: number) {
  const c = g.ctx; c.strokeStyle = 'rgba(29,29,31,' + al.toFixed(3) + ')';
  c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke();
}

function draw(g: Mini, m: ReturnType<typeof ptr>, t: number) {
  const c = g.ctx, W = g.W, H = g.H; if (g.t0 < 0) g.t0 = t; const T = (t - g.t0) / 1000;
  g.rx += ((m.on ? (m.y - 0.5) * 0.8 : 0) - g.rx) * 0.06; g.ry += ((m.on ? (m.x - 0.5) * 1.4 : 0) - g.ry) * 0.06;
  c.clearRect(0, 0, W, H); c.lineWidth = 1; const S = Math.min(W, H);
  const dz = (z: number) => Math.max(0.06, Math.min(1, 0.6 - z * 0.45));
  if (g.kind === 'hopf') {
    g.ay = T * 0.15 + g.ry; g.ax = 0.85 + g.rx; const al = Math.sin(T * 0.3) * 0.12;
    const etas = [0.22, 0.4, 0.58], N = 16, K = 110;
    etas.forEach((eta, ei) => {
      for (let j = 0; j < N; j++) {
        const phi = (j / N) * Math.PI * 2 + ei * 0.3; let prev: V3 | null = null;
        for (let k = 0; k <= K; k++) {
          const s = (k / K) * Math.PI * 2;
          let x1 = Math.cos(eta) * Math.cos(s + phi), w = Math.sin(eta) * Math.sin(s);
          const y1 = Math.cos(eta) * Math.sin(s + phi), x2 = Math.sin(eta) * Math.cos(s);
          const ca = Math.cos(al), sa = Math.sin(al); const nx = x1 * ca - w * sa; w = x1 * sa + w * ca; x1 = nx;
          const den = 1 - w; if (den < 0.18) { prev = null; continue; }
          const p = proj([x1 / den, x2 / den, y1 / den], g, S * 0.22);
          if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < S * 0.3) line(g, prev, p, dz(p[2] * 0.3) * (0.4 + 0.2 * ei));
          prev = p;
        }
      }
    });
  } else if (g.kind === 'wind') {
    g.ay = T * 0.12 + g.ry; g.ax = 0.62 + g.rx; const R = 1, r = 0.42, sc = S * 0.3;
    const tp = (u: number, v: number): V3 => [(R + r * Math.cos(v)) * Math.cos(u), r * Math.sin(v), (R + r * Math.cos(v)) * Math.sin(u)];
    for (let i = 0; i < 28; i++) { const u = (i / 28) * Math.PI * 2; let prev: V3 | null = null; for (let k = 0; k <= 32; k++) { const p = proj(tp(u, (k / 32) * Math.PI * 2), g, sc); if (prev) line(g, prev, p, 0.14 * dz(p[2])); prev = p; } }
    for (let i = 0; i < 12; i++) { const v = (i / 12) * Math.PI * 2; let prev: V3 | null = null; for (let k = 0; k <= 72; k++) { const p = proj(tp((k / 72) * Math.PI * 2, v), g, sc); if (prev) line(g, prev, p, 0.14 * dz(p[2])); prev = p; } }
    const cyc = Math.floor(T / 10) % 2, w1 = 1, w2 = cyc ? 1.5 : Math.SQRT2;
    const head = (T % 10) * 9, L = 1600, ds = 0.03; let prev: V3 | null = null; c.lineWidth = 1.4;
    for (let k = 0; k < L; k++) { const s = head - (L - k) * ds; if (s < 0) { prev = null; continue; } const p = proj(tp(w1 * s, w2 * s), g, sc); if (prev) line(g, prev, p, (k / L) * 0.95 * dz(p[2])); prev = p; }
    if (prev) { c.fillStyle = '#1d1d1f'; c.beginPath(); c.arc(prev[0], prev[1], 3, 0, 6.2832); c.fill(); }
    c.lineWidth = 1;
  } else if (g.kind === 'inn') {
    g.ay = 0.7 + Math.sin(T * 0.2) * 0.25 + g.ry; g.ax = 0.55 + g.rx; const sc = S * 0.27;
    const Wf = (x: number, y: number) => 0.32 * Math.sin(2.1 * x + 0.8) * Math.cos(1.7 * y) + 0.3 * Math.exp(-((x - 0.3) ** 2 + (y + 0.25) ** 2) * 2.4) - 0.05;
    const P = (T % 12) / 4; const ph = Math.floor(P), fr = P - ph; const ease = (x: number) => x * x * (3 - 2 * x);
    if (ph >= 1) {
      const a = ph === 1 ? ease(Math.min(1, fr * 1.5)) : 1; const n = 24;
      for (let i = 0; i <= n; i++) {
        let pa: V3 | null = null, pb: V3 | null = null;
        for (let k = 0; k <= n; k++) {
          const x = -1 + 2 * i / n, y = -1 + 2 * k / n;
          const A = proj([x, Wf(x, y), y], g, sc), B = proj([y, Wf(y, x), x], g, sc);
          if (pa) line(g, pa, A, 0.22 * a * dz(A[2])); if (pb) line(g, pb, B, 0.22 * a * dz(B[2])); pa = A; pb = B;
        }
      }
    }
    const n = 8; let nn = n;
    if (ph === 2) { const seq = [8, 14, 5, 8]; const q = fr * 3, qi = Math.floor(q); nn = Math.round(seq[qi] + (seq[qi + 1] - seq[qi]) * ease(q - qi)); }
    const pts: V3[] = [];
    for (let i = 0; i < nn; i++) for (let k = 0; k < nn; k++) {
      const x = -1 + 2 * (i + 0.5) / nn, y = -1 + 2 * (k + 0.5) / nn;
      if (ph === 0) {
        const idx = i * n + k, pi = g.perm[idx % g.perm.length], sx = -1 + 2 * (Math.floor(pi / n) + 0.5) / n, sy = -1 + 2 * ((pi % n) + 0.5) / n;
        const e = ease(Math.max(0, Math.min(1, fr * 1.6 - 0.3))); const h = Wf(x, y);
        pts.push([sx + (x - sx) * e, h, sy + (y - sy) * e]);
      } else pts.push([x, Wf(x, y), y]);
    }
    pts.forEach((p) => {
      const a = proj([p[0], -0.55, p[2]], g, sc), b = proj(p, g, sc); line(g, a, b, 0.35 * dz(b[2]));
      c.fillStyle = 'rgba(29,29,31,' + (0.9 * dz(b[2])).toFixed(3) + ')'; c.beginPath(); c.arc(b[0], b[1], 2.6, 0, 6.2832); c.fill();
    });
    if (g.lab !== ph) { g.lab = ph; if (g.label) g.label.textContent = INN_LABELS[ph]; }
  } else if (g.kind === 'speech') {
    // A waterfall of speech spectra: x = frequency, z = time (scrolling), y = level.
    g.ay = -0.5 + Math.sin(T * 0.15) * 0.12 + g.ry; g.ax = 0.6 + g.rx; const sc = S * 0.3;
    const P = (T % 15) / 5; const ph = Math.floor(P), fr = P - ph; const ease = (x: number) => x * x * (3 - 2 * x);
    const comb = ph === 0 ? 1 : ph === 1 ? 1 - ease(Math.min(1, fr * 2)) : 0;   // harmonics fade out
    const dots = ph === 2 ? ease(Math.min(1, fr * 2)) : 0;                       // parameters fade in
    const rows = 26, cols = 150, speed = 0.9;
    for (let r = 0; r < rows; r++) {
      const u = (r + (T * speed) % 1) / rows;          // 0 = far, 1 = near
      const t = T * speed - (rows - r);                 // time of this frame
      const z = 1.6 - 3.2 * u;
      const F = [520 + 260 * Math.sin(t * 0.37), 1500 + 500 * Math.sin(t * 0.23 + 1), 2550 + 250 * Math.sin(t * 0.19 + 2)];
      const f0 = 120 + 40 * Math.sin(t * 0.29) + 15 * Math.sin(t * 0.83);
      const voiced = Math.sin(t * 0.41) > -0.75 ? 1 : 0;
      const env = (f: number) => F.reduce((a, c, i) => a + (1.0 - i * 0.2) / (1 + ((f - c) / (90 + 40 * i)) ** 2), 0) * Math.exp(-f / 4200);
      const fade = Math.min(1, u * 3) * Math.min(1, (1 - u) * 6);
      let prev: V3 | null = null;
      for (let k = 0; k <= cols; k++) {
        const f = (k / cols) * 4000, x = -1.6 + 3.2 * k / cols;
        const h = voiced ? Math.pow(Math.abs(Math.cos(Math.PI * f / f0)), 14) : 0.35 + 0.25 * Math.sin(k * 7.3 + t * 13);
        const y = -0.5 + 0.9 * env(f) * ((1 - comb) + comb * h);
        const p = proj([x, y, z], g, sc);
        if (prev) line(g, prev, p, 0.5 * fade * dz(p[2] * 0.4));
        prev = p;
      }
      if (dots > 0) F.forEach((fc) => {
        const p = proj([-1.6 + 3.2 * fc / 4000, -0.5 + 0.9 * env(fc), z], g, sc);
        c.fillStyle = 'rgba(29,29,31,' + (0.9 * dots * fade * dz(p[2] * 0.4)).toFixed(3) + ')'; c.beginPath(); c.arc(p[0], p[1], 2.6, 0, 6.2832); c.fill();
      });
    }
    if (g.lab !== ph) { g.lab = ph; if (g.label) g.label.textContent = SPEECH_LABELS[ph]; }
  }
}

export function mountMini(el: HTMLCanvasElement, kind: string, label: HTMLElement | null) {
  const ctx = el.getContext('2d'); if (!ctx) return;
  const g: Mini = { ctx, W: 0, H: 0, kind, rx: 0, ry: 0, ax: 0, ay: 0, t0: -1, perm: [], lab: -1, label };
  const rs = () => {
    const d = Math.min(2, window.devicePixelRatio || 1); g.W = el.clientWidth; g.H = el.clientHeight;
    el.width = g.W * d; el.height = g.H * d; ctx.setTransform(d, 0, 0, d, 0, 0);
  };
  rs(); new ResizeObserver(rs).observe(el);
  if (kind === 'inn') g.perm = Array.from({ length: 64 }, (_, i) => i).sort(() => Math.random() - 0.5);
  const m = ptr(el);
  animate(el, (t) => draw(g, m, t));
}
