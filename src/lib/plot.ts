/**
 * Small SVG plotting helper for post figures. Draws in the browser at the figure's real pixel size,
 * so lines stay sharp and text stays at its true size on every screen (no scaled-down viewBox text).
 * Labels are placed so they never overlap each other, the curves or the edges; a label that had to
 * move away from its point gets a thin leader line. The legend is HTML under the plot.
 *
 * Use it through <Plot spec={…} /> (src/components/mdx/Plot.astro). Spec reference: docs/writing-template.md.
 */

export type LineStyle = 'solid' | 'dashed' | 'dotted';
export interface Series { x: number[]; y: (number | null)[]; /** straight segments instead of a smooth curve (step plots) */ sharp?: boolean; style?: LineStyle; width?: number; opacity?: number; legend?: string; fill?: boolean; /** the point of the chart: orange, 3.5 px. Use on one series at most. */ accent?: boolean; /** light grey context line (spectrum, reference curves) */ soft?: boolean }
export interface Pt { x: number; y: number; r?: number; opacity?: number; hollow?: boolean; /** orange dot with a white ring */ accent?: boolean }
export interface Label { x: number; y: number; text: string; accent?: boolean; sub?: string; kind?: 'note' | 'tag'; prefer?: 'right' | 'left' | 'above' | 'below'; /** drop on narrow screens when the plot is too crowded */ phone?: boolean }
/** Vertical capsule bar from 0 to y (DCT coefficients, spectra as lines). */
export interface Bar { x: number; y: number; accent?: boolean }
/** Measurement bracket between x1 and x2 at height y, e.g. one pitch period "T₀ = 7.2 ms". Drawn in orange. */
export interface Span { x1: number; x2: number; y: number; text: string }
export interface Arrow { x: number; y: number; dx: number; dy: number; opacity?: number }
export interface Axis { label?: string; ticks?: number[]; tickFormat?: (v: number) => string; line?: boolean; /** labels at the two ends of the axis only (the site style), e.g. ['0 ms', '32 ms'] */ ends?: [string, string] }
export interface PlotSpec {
  x: [number, number];
  y: [number, number];
  /** width / height on wide screens, and on phones (under 600 px). */
  aspect?: number;
  aspectPhone?: number;
  series?: Series[];
  points?: Pt[];
  arrows?: Arrow[];
  bars?: Bar[];
  /** bar width in px (default 3) */
  barWidth?: number;
  spans?: Span[];
  labels?: Label[];
  xAxis?: Axis;
  yAxis?: Axis;
  /** Draw a dot grid behind the plot. Off by default: the site's charts have no grid. */
  dots?: boolean;
  /** One dashed reference line, e.g. { y: 0 }. */
  ref?: { x?: number; y?: number };
  /** Hover readout (the design's "hover to read"): a dashed line and an ink pill with the value of series[i]. */
  readout?: { series: number; x: (v: number) => string; y: (v: number) => string } | { series: number; xUnit?: string; yUnit?: string; xDigits?: number; yDigits?: number };
  padLeft?: number;
  padRight?: number;
  ariaLabel?: string;
}

const NS = 'http://www.w3.org/2000/svg';
const INK = '#1d1d1f', INK2 = '#6e6e73', LINE = '#d2d2d7', AXIS = '#a1a1a6', SOFT = '#b8b8bd';
export const ACCENT = '#E8682A';
const dash: Record<LineStyle, string> = { solid: '', dashed: '6 5', dotted: '1.5 4' };

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, parent?: Element) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  parent?.appendChild(e);
  return e;
}

interface Box { x: number; y: number; w: number; h: number }
const hit = (a: Box, b: Box, pad = 3) => a.x < b.x + b.w + pad && b.x < a.x + a.w + pad && a.y < b.y + b.h + pad && b.y < a.y + a.h + pad;

/** Does the segment (x1,y1)-(x2,y2) pass through box o? Sampled, good enough for leaders. */
function segHit(x1: number, y1: number, x2: number, y2: number, o: Box) {
  for (let t = 0.15; t <= 0.85; t += 0.1) {
    const x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;
    if (x >= o.x && x <= o.x + o.w && y >= o.y && y <= o.y + o.h) return true;
  }
  return false;
}

export function render(host: HTMLElement, spec: PlotSpec) {
  const W = Math.max(1, host.clientWidth); // never wider than the box: a minimum width pushes figures into the notes column
  const phone = W < 520;
  const H = Math.round(host.clientHeight || W / ((phone ? spec.aspectPhone : spec.aspect) ?? (phone ? 1.1 : 2)));
  const yEnds = !!spec.yAxis?.ends && !spec.yAxis?.ticks;
  const pad = { l: spec.yAxis ? 44 : spec.padLeft ?? 0, r: spec.padRight ?? 0, t: 12, b: spec.xAxis ? (spec.xAxis.ends && !spec.xAxis.label ? 28 : 40) : 4 };
  const X = (v: number) => pad.l + ((v - spec.x[0]) / (spec.x[1] - spec.x[0])) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - ((v - spec.y[0]) / (spec.y[1] - spec.y[0])) * (H - pad.t - pad.b);
  const inY = (v: number) => v >= spec.y[0] && v <= spec.y[1];

  host.replaceChildren();
  const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': spec.ariaLabel ?? '' }, host);
  svg.style.display = 'block';
  svg.style.overflow = 'visible';

  if (spec.dots) {
    const g = el('g', { fill: LINE }, svg);
    for (let y = 12; y < H; y += 24) for (let x = 12; x < W; x += 24) el('circle', { cx: x, cy: y, r: 1 }, g);
  }

  // obstacles for label placement: sampled curve points and point markers
  const obstacles: Box[] = [];
  const font = phone ? 13 : 12;

  // axes
  const axisText = (x: number, y: number, t: string, anchor: string) => {
    const e = el('text', { x, y, 'text-anchor': anchor, fill: AXIS, 'font-family': 'Inter, system-ui, sans-serif', 'font-size': 11 }, svg);
    e.textContent = t;
  };
  if (spec.xAxis) {
    const y0 = H - pad.b;
    if (spec.xAxis.line === true) el('line', { x1: pad.l, x2: W - pad.r, y1: y0, y2: y0, stroke: LINE }, svg);
    if (spec.xAxis.ends) { axisText(pad.l, y0 + 18, spec.xAxis.ends[0], 'start'); axisText(W - pad.r, y0 + 18, spec.xAxis.ends[1], 'end'); }
    for (const t of spec.xAxis.ticks ?? []) {
      el('line', { x1: X(t), x2: X(t), y1: y0, y2: y0 + 4, stroke: LINE }, svg);
      axisText(X(t), y0 + 17, spec.xAxis.tickFormat?.(t) ?? String(t), 'middle');
    }
    if (spec.xAxis.label) axisText(W - pad.r, y0 + 34, spec.xAxis.label, 'end');
  }
  if (spec.yAxis) {
    if (spec.yAxis.line === true) el('line', { x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b, stroke: LINE }, svg);
    if (spec.yAxis.ends) { axisText(pad.l - 40, H - pad.b + 4, spec.yAxis.ends[0], 'start'); axisText(pad.l - 40, pad.t + 4, spec.yAxis.ends[1], 'start'); }
    for (const t of spec.yAxis.ticks ?? []) {
      el('line', { x1: pad.l - 4, x2: pad.l, y1: Y(t), y2: Y(t), stroke: LINE }, svg);
      axisText(pad.l - 8, Y(t) + 4, spec.yAxis.tickFormat?.(t) ?? String(t), 'end');
    }
    if (spec.yAxis.label) axisText(pad.l + 6, pad.t + 4, spec.yAxis.label, 'start');
  }

  if (spec.ref) {
    const r = spec.ref, a = { stroke: LINE, 'stroke-dasharray': '3 4', 'stroke-width': 1 };
    if (r.y != null) el('line', { x1: pad.l, x2: W - pad.r, y1: Y(r.y), y2: Y(r.y), ...a }, svg);
    if (r.x != null) el('line', { x1: X(r.x), x2: X(r.x), y1: pad.t, y2: H - pad.b, ...a }, svg);
  }

  // curves
  const clip = el('clipPath', { id: `c${Math.random().toString(36).slice(2)}` }, el('defs', {}, svg));
  el('rect', { x: pad.l, y: pad.t - 2, width: W - pad.l - pad.r, height: H - pad.t - pad.b + 4 }, clip);
  const curves = el('g', { 'clip-path': `url(#${clip.id})` }, svg);
  for (const s of spec.series ?? []) {
    let d = '', pen = false, lx = 0, ly = 0;
    const top = pad.t, bot = H - pad.b;
    // Curves are drawn as smooth cubic Béziers through the data points (Catmull-Rom
    // tangents), never as straight segments, so they look drawn, not plotted. Each
    // unbroken run of points becomes one path piece; `sharp: true` keeps straight lines.
    const runs: [number, number][][] = [];
    s.x.forEach((xv, i) => {
      const yv = s.y[i];
      if (yv == null || !Number.isFinite(yv)) { if (runs.length && runs[runs.length - 1].length) runs.push([]); return; }
      if (!runs.length) runs.push([]);
      runs[runs.length - 1].push([X(xv), Y(Math.max(spec.y[0] - 1e3, Math.min(spec.y[1] + 1e3, yv)))]);
    });
    const f = (v: number) => v.toFixed(2);
    for (const r of runs) {
      if (!r.length) continue;
      d += `M${f(r[0][0])} ${f(r[0][1])}`;
      for (let i = 1; i < r.length; i++) {
        const p0 = r[Math.max(0, i - 2)], p1 = r[i - 1], p2 = r[i], p3 = r[Math.min(r.length - 1, i + 1)];
        if (s.sharp || r.length < 3) { d += `L${f(p2[0])} ${f(p2[1])}`; continue; }
        const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6], c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
        d += `C${f(c1[0])} ${f(c1[1])} ${f(c2[0])} ${f(c2[1])} ${f(p2[0])} ${f(p2[1])}`;
      }
    }
    pen = false;
    s.x.forEach((xv, i) => {
      const yv = s.y[i];
      if (yv == null || !Number.isFinite(yv)) { pen = false; return; }
      const px = X(xv), py = Y(Math.max(spec.y[0] - 1e3, Math.min(spec.y[1] + 1e3, yv)));
      // obstacles every ~4 px along the drawn segment, so steep parts are covered too
      const n = pen ? Math.max(1, Math.ceil(Math.hypot(px - lx, py - ly) / 4)) : 1;
      for (let j = 1; j <= n; j++) {
        const qx = pen ? lx + ((px - lx) * j) / n : px, qy = pen ? ly + ((py - ly) * j) / n : py;
        if (qy >= top && qy <= bot) obstacles.push({ x: qx - 1, y: qy - 1, w: 2, h: 2 });
      }
      pen = true; lx = px; ly = py;
    });
    el('path', {
      d, fill: s.fill ? INK : 'none', 'fill-opacity': s.fill ? 0.06 : 0, stroke: s.accent ? ACCENT : s.soft ? SOFT : INK, 'stroke-opacity': s.opacity ?? 1,
      'stroke-width': s.width ?? (s.accent ? 3.5 : s.soft ? 1.25 : s.style && s.style !== 'solid' ? 1.5 : 2), 'stroke-dasharray': dash[s.style ?? 'solid'],
      'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke',
    }, curves);
  }

  if (spec.bars?.length) {
    const g = el('g', { 'stroke-linecap': 'round' }, curves);
    const bw = spec.barWidth ?? 3, y0 = Y(Math.max(spec.y[0], Math.min(spec.y[1], 0)));
    for (const b of spec.bars) {
      const x = X(b.x), y = Y(b.y);
      el('line', { x1: x, x2: x, y1: y0, y2: Math.abs(y - y0) < 1 ? y0 + 0.5 : y, stroke: b.accent ? ACCENT : INK, 'stroke-width': bw }, g);
      obstacles.push({ x: x - bw / 2, y: Math.min(y, y0), w: bw, h: Math.abs(y - y0) });
    }
  }

  for (const sp of spec.spans ?? []) {
    const x1 = X(sp.x1), x2 = X(sp.x2), y = Y(sp.y);
    const g = el('g', { stroke: ACCENT, 'stroke-width': 1.2 }, svg);
    el('line', { x1, x2, y1: y, y2: y }, g);
    el('line', { x1, x2: x1, y1: y - 5, y2: y + 5 }, g);
    el('line', { x1: x2, x2, y1: y - 5, y2: y + 5 }, g);
    const t = el('text', { x: x2 + 8, y: y + 4, fill: ACCENT, 'font-family': 'JetBrains Mono, ui-monospace, monospace', 'font-size': 11 }, svg);
    t.textContent = sp.text;
    obstacles.push({ x: x1, y: y - 6, w: x2 - x1 + 8 + t.getComputedTextLength(), h: 12 });
  }

  for (const a of spec.arrows ?? []) {
    const x1 = X(a.x), y1 = Y(a.y), x2 = X(a.x + a.dx), y2 = Y(a.y + a.dy);
    const ang = Math.atan2(y2 - y1, x2 - x1), hl = 6;
    const g = el('g', { stroke: INK, 'stroke-opacity': a.opacity ?? 1, 'stroke-width': 1.4, fill: 'none', 'stroke-linecap': 'round' }, svg);
    el('line', { x1, y1, x2, y2 }, g);
    el('path', { d: `M${x2 - hl * Math.cos(ang - 0.45)} ${y2 - hl * Math.sin(ang - 0.45)}L${x2} ${y2}L${x2 - hl * Math.cos(ang + 0.45)} ${y2 - hl * Math.sin(ang + 0.45)}` }, g);
  }

  for (const p of spec.points ?? []) {
    const cx = X(p.x), cy = Y(p.y), r = p.r ?? 4;
    if (p.accent) el('circle', { cx, cy, r: r + 0.5, fill: ACCENT, stroke: '#fff', 'stroke-width': 2 }, svg);
    else el('circle', { cx, cy, r, fill: p.hollow ? '#fff' : INK, 'fill-opacity': p.hollow ? 1 : p.opacity ?? 1, stroke: INK, 'stroke-width': p.hollow ? 1.6 : 0 }, svg);
    obstacles.push({ x: cx - r - 2, y: cy - r - 2, w: 2 * r + 4, h: 2 * r + 4 });
  }

  // labels: measure, then try positions around the anchor, nearest first, until one is free
  const placed: Box[] = [];
  const bounds: Box = { x: 2, y: 2, w: W - 4, h: H - 4 };
  const inside = (b: Box) => b.x >= bounds.x && b.y >= bounds.y && b.x + b.w <= bounds.x + bounds.w && b.y + b.h <= bounds.y + bounds.h;
  const lg = el('g', {}, svg);
  for (const l of spec.labels ?? []) {
    if (phone && l.phone === false) continue;
    const ax = Math.min(Math.max(X(l.x), bounds.x), bounds.x + bounds.w), ay = Math.min(Math.max(Y(l.y), bounds.y), bounds.y + bounds.h);
    const g = el('g', {}, lg);
    const t = el('text', { 'font-family': l.kind === 'tag' ? 'JetBrains Mono, ui-monospace, monospace' : 'Inter, system-ui, sans-serif', 'font-size': l.kind === 'tag' ? font - 2 : font, 'font-weight': l.kind === 'tag' ? 400 : 500, fill: l.accent ? ACCENT : INK }, g);
    t.textContent = l.text;
    let s: SVGTextElement | null = null;
    if (l.sub) { s = el('text', { 'font-family': 'JetBrains Mono, ui-monospace, monospace', 'font-size': font - 3, fill: INK2 }, g); s.textContent = l.sub; }
    const tw = t.getComputedTextLength(), sw = s ? s.getComputedTextLength() : 0;
    const lh = font + 3, w = Math.max(tw, sw), h = s ? lh * 2 - 2 : lh;
    const order = { right: [0, 1, 2, 3], left: [1, 0, 2, 3], above: [2, 3, 0, 1], below: [3, 2, 0, 1] }[l.prefer ?? 'right'];
    let best: Box | null = null, bestCost = Infinity;
    for (const r of [10, 22, 40, 64, 96, 140]) {
      const cands: Box[] = [
        { x: ax + r, y: ay - h / 2, w, h }, { x: ax - r - w, y: ay - h / 2, w, h },
        { x: ax - w / 2, y: ay - r - h, w, h }, { x: ax - w / 2, y: ay + r, w, h },
      ];
      // above/below but flush with the point instead of centred, for points near the plot edges
      const flush: Box[] = [
        { x: ax - w + 6, y: ay + r, w, h }, { x: ax - 6, y: ay + r, w, h },
        { x: ax - w + 6, y: ay - r - h, w, h }, { x: ax - 6, y: ay - r - h, w, h },
      ];
      const diag: Box[] = [
        { x: ax + r * 0.7, y: ay - r * 0.7 - h, w, h }, { x: ax + r * 0.7, y: ay + r * 0.7, w, h },
        { x: ax - r * 0.7 - w, y: ay - r * 0.7 - h, w, h }, { x: ax - r * 0.7 - w, y: ay + r * 0.7, w, h },
      ];
      for (const [k, b] of [...order.map((i) => cands[i]), ...flush, ...diag].entries()) {
        if (!inside(b)) continue;
        // overlaps with labels are forbidden in practice, curve hits are bad, and a far label
        // (long leader that may cross curves) costs more on small screens
        const lx = Math.max(b.x, Math.min(ax, b.x + b.w)), ly = Math.max(b.y, Math.min(ay, b.y + b.h));
        const cross = r > 16 ? obstacles.filter((o) => segHit(ax, ay, lx, ly, o)).length * 3 : 0;
        const cost = placed.filter((p) => hit(b, p)).length * 100 + obstacles.filter((o) => hit(b, o, 2)).length + cross + k * 0.01 + r * (phone ? 0.06 : 0.03);
        if (cost < bestCost) { bestCost = cost; best = b; }
      }
      if (bestCost < 1) break;
    }
    best ??= { x: Math.min(Math.max(ax + 10, 2), W - w - 2), y: Math.min(Math.max(ay - h / 2, 2), H - h - 2), w, h };
    const alignRight = best.x + w < ax;
    const tx = alignRight ? best.x + w : best.x;
    const anchor = Math.abs(best.x + w / 2 - ax) < 0.5 ? 'middle' : alignRight ? 'end' : 'start';
    const ox = anchor === 'middle' ? best.x + w / 2 : tx;
    t.setAttribute('x', String(ox)); t.setAttribute('y', String(best.y + font)); t.setAttribute('text-anchor', anchor);
    if (s) { s.setAttribute('x', String(ox)); s.setAttribute('y', String(best.y + font + lh - 1)); s.setAttribute('text-anchor', anchor); }
    // leader line when the label sits away from its point
    const cx = Math.max(best.x, Math.min(ax, best.x + w)), cy = Math.max(best.y, Math.min(ay, best.y + h));
    if (Math.hypot(cx - ax, cy - ay) > 16) g.prepend(el('line', { x1: ax, y1: ay, x2: cx, y2: cy, stroke: INK2, 'stroke-width': 0.8 }));
    // white halo so text stays readable over the dot grid and dashed lines
    g.querySelectorAll('text').forEach((e) => { e.setAttribute('paint-order', 'stroke'); e.setAttribute('stroke', '#fff'); e.setAttribute('stroke-width', '4'); e.setAttribute('stroke-linejoin', 'round'); });
    placed.push(best);
  }

  const ro = spec.readout as { series: number; xUnit?: string; yUnit?: string; xDigits?: number; yDigits?: number } | undefined;
  const rs = ro ? spec.series?.[ro.series] : undefined;
  if (ro && rs) {
    const hv = el('g', { 'pointer-events': 'none', opacity: 0 }, svg);
    const ln = el('line', { y1: pad.t, y2: H - pad.b, stroke: INK, 'stroke-width': 1, 'stroke-dasharray': '3 3' }, hv);
    const pill = el('rect', { y: pad.t + 2, height: 24, rx: 12, fill: INK }, hv);
    const tx = el('text', { y: pad.t + 18, fill: '#fff', 'font-family': 'JetBrains Mono, ui-monospace, monospace', 'font-size': 11 }, hv);
    svg.addEventListener('pointermove', (e) => {
      const r = svg.getBoundingClientRect(), mx = e.clientX - r.left;
      if (mx < pad.l || mx > W - pad.r) { hv.setAttribute('opacity', '0'); return; }
      const xv = spec.x[0] + ((mx - pad.l) / (W - pad.l - pad.r)) * (spec.x[1] - spec.x[0]);
      let k = 0; for (let i = 1; i < rs.x.length; i++) if (Math.abs(rs.x[i] - xv) < Math.abs(rs.x[k] - xv)) k = i;
      const X0 = X(rs.x[k]);
      ln.setAttribute('x1', String(X0 + 0.5)); ln.setAttribute('x2', String(X0 + 0.5));
      tx.textContent = `${rs.x[k].toFixed(ro.xDigits ?? 2)} ${ro.xUnit ?? ''}  ${(rs.y[k] ?? 0).toFixed(ro.yDigits ?? 0)} ${ro.yUnit ?? ''}`.trim();
      const tw = tx.getComputedTextLength() + 16, bx = Math.min(X0 + 8, W - pad.r - tw);
      pill.setAttribute('x', String(bx)); pill.setAttribute('width', String(tw)); tx.setAttribute('x', String(bx + 8));
      hv.setAttribute('opacity', '1');
    });
    svg.addEventListener('pointerleave', () => hv.setAttribute('opacity', '0'));
  }
}

/** Render every [data-plot] element on the page and re-render when its width changes. */
export function mountAll() {
  document.querySelectorAll<HTMLElement>('[data-plot]').forEach((host) => {
    if (host.dataset.mounted) return;
    host.dataset.mounted = '1';
    const spec = JSON.parse(host.dataset.plot!) as PlotSpec;
    let w = 0;
    const draw = () => { const k = host.clientWidth * 10000 + host.clientHeight; if (k !== w) { w = k; render(host, spec); } };
    (document.fonts?.ready ?? Promise.resolve()).then(draw);
    new ResizeObserver(draw).observe(host);
  });
}
