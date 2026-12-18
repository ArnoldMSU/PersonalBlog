/**
 * Wireframe geometry for social preview images, drawn as SVG line segments.
 * Same surfaces and projection as the live visuals in src/scripts (Klein bottle, torus with a winding
 * orbit, Hopf fibration, Integral Neural Network surface, a waterfall of speech spectra), frozen at a pleasing angle.
 */

export type OgShape = 'klein' | 'torus' | 'hopf' | 'inn' | 'speech';
export interface Seg { a: [number, number]; b: [number, number]; o: number; w: number }
export interface Dot { p: [number, number]; r: number; o: number }
type V3 = [number, number, number];

const TAU = Math.PI * 2;

/** Rotate around y, then x, then perspective-project into a box of size S centred at (cx, cy). */
function projector(ay: number, ax: number, cx: number, cy: number, sc: number, dist = 3.4) {
  return (p: V3): V3 => {
    const x = p[0] * Math.cos(ay) - p[2] * Math.sin(ay); let z = p[0] * Math.sin(ay) + p[2] * Math.cos(ay);
    const y = p[1] * Math.cos(ax) - z * Math.sin(ax); z = p[1] * Math.sin(ax) + z * Math.cos(ax);
    const f = dist / (dist + z);
    return [cx + x * sc * f, cy - y * sc * f, z];
  };
}
const dz = (z: number) => Math.max(0.06, Math.min(1, 0.6 - z * 0.45));

function torus(cx: number, cy: number, S: number): { segs: Seg[]; dots: Dot[] } {
  const R = 1, r = 0.42;
  const tp = (u: number, v: number): V3 => [(R + r * Math.cos(v)) * Math.cos(u), r * Math.sin(v), (R + r * Math.cos(v)) * Math.sin(u)];
  const pr = projector(0.5, 0.62, cx, cy, S * 0.27);
  const segs: Seg[] = [];
  const line = (pts: V3[], o: (p: V3, k: number) => number, w = 1) => {
    for (let k = 1; k < pts.length; k++) segs.push({ a: [pts[k - 1][0], pts[k - 1][1]], b: [pts[k][0], pts[k][1]], o: o(pts[k], k), w });
  };
  for (let i = 0; i < 28; i++) { const u = (i / 28) * TAU; line(Array.from({ length: 33 }, (_, k) => pr(tp(u, (k / 32) * TAU))), (p) => 0.2 * dz(p[2])); }
  for (let i = 0; i < 12; i++) { const v = (i / 12) * TAU; line(Array.from({ length: 73 }, (_, k) => pr(tp((k / 72) * TAU, v))), (p) => 0.2 * dz(p[2])); }
  // Quasi-periodic orbit: winding numbers 1 : √2, fading in along the trajectory.
  const L = 2200, ds = 0.03, w2 = Math.SQRT2;
  const orbit = Array.from({ length: L }, (_, k) => pr(tp(k * ds, w2 * k * ds)));
  line(orbit, (p, k) => (0.15 + 0.85 * (k / L)) * dz(p[2]), 1.6);
  const head = orbit[orbit.length - 1];
  return { segs, dots: [{ p: [head[0], head[1]], r: 5, o: 1 }] };
}

function hopf(cx: number, cy: number, S: number): { segs: Seg[]; dots: Dot[] } {
  const pr = projector(0.6, 0.85, cx, cy, S * 0.17);
  const segs: Seg[] = []; const al = 0.08;
  [0.22, 0.4, 0.58].forEach((eta, ei) => {
    for (let j = 0; j < 16; j++) {
      const phi = (j / 16) * TAU + ei * 0.3; let prev: V3 | null = null;
      for (let k = 0; k <= 140; k++) {
        const s = (k / 140) * TAU;
        let x1 = Math.cos(eta) * Math.cos(s + phi), w = Math.sin(eta) * Math.sin(s);
        const y1 = Math.cos(eta) * Math.sin(s + phi), x2 = Math.sin(eta) * Math.cos(s);
        const nx = x1 * Math.cos(al) - w * Math.sin(al); w = x1 * Math.sin(al) + w * Math.cos(al); x1 = nx;
        const den = 1 - w; if (den < 0.18) { prev = null; continue; }
        const p = pr([x1 / den, x2 / den, y1 / den]);
        if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < S * 0.3) segs.push({ a: [prev[0], prev[1]], b: [p[0], p[1]], o: dz(p[2] * 0.3) * (0.45 + 0.2 * ei), w: 1 });
        prev = p;
      }
    }
  });
  return { segs, dots: [] };
}

function inn(cx: number, cy: number, S: number): { segs: Seg[]; dots: Dot[] } {
  const pr = projector(0.75, 0.55, cx, cy, S * 0.33);
  const Wf = (x: number, y: number) => 0.32 * Math.sin(2.1 * x + 0.8) * Math.cos(1.7 * y) + 0.3 * Math.exp(-((x - 0.3) ** 2 + (y + 0.25) ** 2) * 2.4) - 0.05;
  const segs: Seg[] = []; const dots: Dot[] = []; const n = 24;
  for (let i = 0; i <= n; i++) {
    let pa: V3 | null = null, pb: V3 | null = null;
    for (let k = 0; k <= n; k++) {
      const x = -1 + 2 * i / n, y = -1 + 2 * k / n;
      const A = pr([x, Wf(x, y), y]), B = pr([y, Wf(y, x), x]);
      if (pa) segs.push({ a: [pa[0], pa[1]], b: [A[0], A[1]], o: 0.26 * dz(A[2]), w: 1 });
      if (pb) segs.push({ a: [pb[0], pb[1]], b: [B[0], B[1]], o: 0.26 * dz(B[2]), w: 1 });
      pa = A; pb = B;
    }
  }
  const m = 8;
  for (let i = 0; i < m; i++) for (let k = 0; k < m; k++) {
    const x = -1 + 2 * (i + 0.5) / m, y = -1 + 2 * (k + 0.5) / m;
    const a = pr([x, -0.55, y]), b = pr([x, Wf(x, y), y]);
    segs.push({ a: [a[0], a[1]], b: [b[0], b[1]], o: 0.4 * dz(b[2]), w: 1 });
    dots.push({ p: [b[0], b[1]], r: 3.4, o: 0.9 * dz(b[2]) });
  }
  return { segs, dots };
}

/** Speech spectra over time: harmonics under a moving formant envelope, with formant dots. */
function speech(cx: number, cy: number, S: number): { segs: Seg[]; dots: Dot[] } {
  const pr = projector(-0.3, 0.55, cx, cy + S * 0.04, S * 0.17);
  const segs: Seg[] = []; const dots: Dot[] = []; const rows = 26, cols = 160;
  for (let r = 0; r < rows; r++) {
    const u = r / (rows - 1), t = r * 0.9, z = 1.6 - 3.2 * u;
    const F = [520 + 260 * Math.sin(t * 0.37), 1500 + 500 * Math.sin(t * 0.23 + 1), 2550 + 250 * Math.sin(t * 0.19 + 2)];
    const f0 = 120 + 40 * Math.sin(t * 0.29) + 15 * Math.sin(t * 0.83);
    const env = (f: number) => F.reduce((a, c, i) => a + (1.0 - i * 0.2) / (1 + ((f - c) / (90 + 40 * i)) ** 2), 0) * Math.exp(-f / 4200);
    const fade = Math.min(1, u * 3 + 0.2) * Math.min(1, (1 - u) * 6 + 0.2);
    const comb = r % 2 === 0 ? 1 : 0.35;
    let prev: V3 | null = null;
    for (let k = 0; k <= cols; k++) {
      const f = (k / cols) * 4000, x = -1.6 + 3.2 * k / cols;
      const h = Math.pow(Math.abs(Math.cos(Math.PI * f / f0)), 14);
      const P = pr([x, -0.5 + 0.9 * env(f) * ((1 - comb) + comb * h), z]);
      if (prev) segs.push({ a: [prev[0], prev[1]], b: [P[0], P[1]], o: 0.5 * fade * dz(P[2] * 0.4), w: 1 });
      prev = P;
    }
    if (r % 3 === 0) F.forEach((fc) => { const P = pr([-1.6 + 3.2 * fc / 4000, -0.5 + 0.9 * env(fc), z]); dots.push({ p: [P[0], P[1]], r: 3, o: 0.85 * fade * dz(P[2] * 0.4) }); });
  }
  return { segs, dots };
}

/** The classic "bottle" immersion of the Klein bottle (neck passing through the side). */
function klein(cx: number, cy: number, S: number, a: number[] = []): { segs: Seg[]; dots: Dot[] } {
  const [ay = -0.5, ax = -0.25, sc = 0.42, dist = 4, NU = 64, NV = 28] = a;
  const P = (u: number, v: number): V3 => {
    const cu = Math.cos(u), su = Math.sin(u), cv = Math.cos(v), sv = Math.sin(v);
    const x = (-2 / 15) * cu * (3 * cv - 30 * su + 90 * cu ** 4 * su - 60 * cu ** 6 * su + 5 * cu * cv * su);
    const y = (-1 / 15) * su * (3 * cv - 3 * cu ** 2 * cv - 48 * cu ** 4 * cv + 48 * cu ** 6 * cv - 60 * su + 5 * cu * cv * su
      - 5 * cu ** 3 * cv * su - 80 * cu ** 5 * cv * su + 80 * cu ** 7 * cv * su);
    const z = (2 / 15) * (3 + 5 * cu * su) * sv;
    return [x, z, y];
  };
  // Grid in parameter space, normalised to a unit box around the origin (y up).
  const grid: V3[][] = [];
  for (let i = 0; i <= NU * 3; i++) { const row: V3[] = []; for (let j = 0; j <= NV * 3; j++) row.push(P((i / (NU * 3)) * Math.PI, (j / (NV * 3)) * TAU)); grid.push(row); }
  const all = grid.flat();
  const lo = [0, 1, 2].map((k) => Math.min(...all.map((p) => p[k]))), hi = [0, 1, 2].map((k) => Math.max(...all.map((p) => p[k])));
  const c = lo.map((l, k) => (l + hi[k]) / 2), half = Math.max(...hi.map((h, k) => h - lo[k])) / 2;
  const n = (p: V3): V3 => [(p[0] - c[0]) / half, (p[2] - c[2]) / half, (p[1] - c[1]) / half];
  const pr = projector(ay, ax, cx, cy, S * sc, dist);
  const alpha = (z: number) => 0.12 + 0.6 * Math.max(0, Math.min(1, (0.8 - z) / 1.6));
  const segs: Seg[] = [];
  const poly = (pts: V3[], k: number) => {
    for (let m = 1; m < pts.length; m++) {
      const A = pr(n(pts[m - 1])), B = pr(n(pts[m]));
      segs.push({ a: [A[0], A[1]], b: [B[0], B[1]], o: alpha((A[2] + B[2]) / 2) * k, w: 1 });
    }
  };
  for (let i = 0; i <= NU * 3; i += 3) poly(grid[i], 1);                                   // rings around the tube
  for (let j = 0; j < NV * 3; j += 6) poly(grid.map((row) => row[j]), 0.85);               // lines along the bottle
  return { segs, dots: [] };
}

export function shape(kind: OgShape, cx: number, cy: number, S: number, a?: number[]) {
  if (kind === 'klein') return klein(cx, cy, S, a);
  return { torus, hopf, inn, speech }[kind](cx, cy, S);
}

/** Segments as a few <path> elements, bucketed by opacity and width (keeps the SVG small). */
export function toSvg(g: { segs: Seg[]; dots: Dot[] }, color = '#1d1d1f'): string {
  const buckets = new Map<string, string[]>();
  for (const s of g.segs) {
    const o = Math.round(Math.max(0, Math.min(1, s.o)) * 40) / 40;
    if (o <= 0) continue;
    const key = `${o}|${s.w}`;
    const d = `M${s.a[0].toFixed(1)} ${s.a[1].toFixed(1)}L${s.b[0].toFixed(1)} ${s.b[1].toFixed(1)}`;
    (buckets.get(key) ?? buckets.set(key, []).get(key)!).push(d);
  }
  const paths = [...buckets].map(([k, ds]) => {
    const [o, w] = k.split('|');
    return `<path d="${ds.join('')}" stroke="${color}" stroke-opacity="${o}" stroke-width="${w}" stroke-linecap="round" fill="none"/>`;
  });
  const dots = g.dots.map((d) => `<circle cx="${d.p[0].toFixed(1)}" cy="${d.p[1].toFixed(1)}" r="${d.r}" fill="${color}" fill-opacity="${d.o.toFixed(2)}"/>`);
  return paths.join('') + dots.join('');
}
