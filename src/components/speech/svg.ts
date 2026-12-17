/**
 * Small helpers for the speech figures. Every figure is drawn as SVG at the real size of its
 * box (no viewBox scaling), so text is always 11–13 px and lines stay crisp; it is redrawn
 * when the box width changes.
 */
export const NS = 'http://www.w3.org/2000/svg';
export const INK = '#1d1d1f';
export const INK2 = '#6e6e73';
export const LINE = '#d2d2d7';
// Design kit (Article v4): the one orange accent marks the point of each chart; soft grey for
// context lines, axis grey for the end values. Main line 2 px ink, context 1.25 px, point 3.5 px.
export const ACCENT = '#E8682A';
export const SOFT = '#b8b8bd';
export const AXIS = '#a1a1a6';
export const W_MAIN = 2, W_SOFT = 1.25, W_ACCENT = 3.5;
export const MONO = 'JetBrains Mono, ui-monospace, monospace';
export const SANS = 'Inter, system-ui, sans-serif';

type Attrs = Record<string, string | number>;

export function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attrs, parent?: Element) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  parent?.appendChild(e);
  return e;
}

/** A label in mono (default) or sans, with a white halo so it reads over lines and dots. */
export function text(parent: Element, x: number, y: number, s: string, a: Attrs = {}) {
  const t = el('text', {
    x, y, fill: INK2, 'font-family': MONO, 'font-size': 11,
    'paint-order': 'stroke', stroke: '#fff', 'stroke-width': 3, 'stroke-linejoin': 'round', ...a,
  }, parent);
  t.textContent = s;
  return t;
}

/** An axis end value: Inter 11 px in axis grey. */
export function axis(parent: Element, x: number, y: number, s: string, a: Attrs = {}) {
  return text(parent, x, y, s, { fill: AXIS, 'font-family': SANS, ...a });
}

/** A fresh svg of the host's width and the given height. */
export function canvas(host: HTMLElement, h: number, label = '') {
  // never wider than the box: a minimum here would push the figure out of the text column
  host.replaceChildren();
  const w = Math.max(120, host.clientWidth || 240);
  const svg = el('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': label }, host);
  svg.style.display = 'block';
  return { svg, w, h };
}

/** Path through (x[i], y[i]); null values lift the pen. */
/**
 * Smooth path through the points: a monotone cubic (Fritsch–Carlson) Bézier, so the curve
 * never overshoots between samples. Null or non-finite values break the line.
 */
export function path(xs: ArrayLike<number>, ys: ArrayLike<number | null>) {
  let d = '';
  let run: [number, number][] = [];
  const flush = () => { d += smoothRun(run); run = []; };
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (y == null || !Number.isFinite(y)) { flush(); continue; }
    run.push([xs[i], y as number]);
  }
  flush();
  return d;
}

/** Straight segments through the points (for staircases and other corners). */
export function poly(xs: ArrayLike<number>, ys: ArrayLike<number | null>) {
  let d = '', pen = false;
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (y == null || !Number.isFinite(y)) { pen = false; continue; }
    d += `${pen ? 'L' : 'M'}${xs[i].toFixed(1)} ${(y as number).toFixed(1)}`;
    pen = true;
  }
  return d;
}

function smoothRun(p: [number, number][]) {
  const n = p.length;
  if (!n) return '';
  const f = (v: number) => v.toFixed(2);
  let d = `M${f(p[0][0])} ${f(p[0][1])}`;
  if (n === 1) return d;
  if (n === 2) return d + `L${f(p[1][0])} ${f(p[1][1])}`;
  // secant slopes, then tangents limited so that each piece stays monotone
  const h: number[] = [], s: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    h.push(p[i + 1][0] - p[i][0] || 1e-9);
    s.push((p[i + 1][1] - p[i][1]) / h[i]);
  }
  const m = new Array<number>(n);
  m[0] = s[0]; m[n - 1] = s[n - 2];
  for (let i = 1; i < n - 1; i++) {
    m[i] = s[i - 1] * s[i] <= 0 ? 0 : (3 * (h[i - 1] + h[i])) /
      ((2 * h[i] + h[i - 1]) / s[i - 1] + (h[i] + 2 * h[i - 1]) / s[i]);
  }
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = p[i], [x1, y1] = p[i + 1], t = h[i] / 3;
    d += `C${f(x0 + t)} ${f(y0 + m[i] * t)} ${f(x1 - t)} ${f(y1 - m[i + 1] * t)} ${f(x1)} ${f(y1)}`;
  }
  return d;
}

/** Step path: value v[i] held over [x(i), x(i+1)). */
export function steps(n: number, X: (i: number) => number, Y: (i: number) => number) {
  let d = '';
  for (let i = 0; i < n; i++) d += `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(i).toFixed(1)}H${X(i + 1).toFixed(1)}`;
  return d;
}

/** Draw now (after fonts load) and again whenever the host's width changes. */
export function mount(host: HTMLElement, draw: () => void) {
  let w = -1;
  const go = () => { if (host.clientWidth !== w) { w = host.clientWidth; draw(); } };
  (document.fonts?.ready ?? Promise.resolve()).then(go);
  new ResizeObserver(go).observe(host);
  return () => { w = -1; go(); };
}

/** Site dot grid, 24 px pitch, behind a figure. */
export function dots(svg: Element, w: number, h: number) {
  const g = el('g', { fill: LINE }, svg);
  for (let y = 12; y < h; y += 24) for (let x = 12; x < w; x += 24) el('circle', { cx: x, cy: y, r: 1 }, g);
}

export interface SpecGrid { cols: number; rows: number; fmax: number; seconds: number; g: Uint8Array }

const specCache = new Map<string, Promise<SpecGrid>>();

/** Spectrogram grid written by make_visuals.py: bytes 0…255, row 0 = lowest frequency. */
export function loadSpec(url: string) {
  if (!specCache.has(url)) {
    specCache.set(url, fetch(url).then((r) => r.json()).then((j) => {
      const bin = atob(j.v), g = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) g[i] = bin.charCodeAt(i);
      return { cols: j.cols, rows: j.rows, fmax: j.fmax, seconds: j.seconds, g };
    }));
  }
  return specCache.get(url)!;
}

/**
 * Draw a spectrogram as vector cells: grey levels are quantized to `levels` steps and runs of
 * equal level in a row are merged, so each level is one <path> of rectangles.
 */
export function drawSpec(parent: Element, s: SpecGrid, x: number, y: number, w: number, h: number, levels = 14) {
  const ds: string[] = Array(levels + 1).fill('');
  const cx = (c: number) => Math.round(x + (c / s.cols) * w);
  for (let r = 0; r < s.rows; r++) {
    const yt = Math.round(y + h - ((r + 1) / s.rows) * h), yb = Math.round(y + h - (r / s.rows) * h);
    let c = 0;
    while (c < s.cols) {
      const L = Math.round((s.g[r * s.cols + c] / 255) * levels);
      let e = c + 1;
      while (e < s.cols && Math.round((s.g[r * s.cols + e] / 255) * levels) === L) e++;
      if (L > 0) ds[L] += `M${cx(c)} ${yt}H${cx(e)}V${yb}H${cx(c)}Z`;
      c = e;
    }
  }
  const g = el('g', { 'shape-rendering': 'crispEdges' }, parent);
  ds.forEach((d, L) => { if (d) el('path', { d, fill: INK, 'fill-opacity': ((L / levels) ** 0.75).toFixed(3) }, g); });
  return g;
}
