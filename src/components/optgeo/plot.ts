/** Tiny helpers for the SVG figures of the optimizer-geometry post. */
export const scale = (d0: number, d1: number, r0: number, r1: number) => (v: number) =>
  r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/** Polyline path; null values break the line. */
export function path(
  xs: number[],
  ys: (number | null)[],
  X: (v: number) => number,
  Y: (v: number) => number,
  clip?: [number, number],
) {
  let d = '',
    pen = false;
  xs.forEach((x, i) => {
    const y = ys[i];
    if (y === null || y === undefined || (clip && (y < clip[0] || y > clip[1]))) {
      pen = false;
      return;
    }
    d += `${pen ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`;
    pen = true;
  });
  return d;
}

export function localMinima(ys: (number | null)[]) {
  const out: number[] = [];
  for (let i = 1; i < ys.length - 1; i++) {
    const a = ys[i - 1],
      b = ys[i],
      c = ys[i + 1];
    if (a !== null && b !== null && c !== null && b < a && b < c) out.push(i);
  }
  return out;
}

/** A square contour map for the 2D figures, as a spec for src/lib/plot.ts. */
export function contourSpec(
  extent: [number, number],
  lines: number[][][],
  o: {
    opacity?: number;
    width?: number;
    minima?: number[][];
    arrows?: number[][];
    arrowScale?: number;
    arrowMax?: number;
    arrowMin?: number;
    ariaLabel?: string;
  } = {},
) {
  const [a, b] = extent;
  const frame = { x: [a, b, b, a, a], y: [a, a, b, b, a], width: 1, opacity: 0.15 };
  const arrows = (o.arrows ?? []).flatMap(([x, y, u, v]) => {
    const k = o.arrowScale ?? 0.16,
      len = Math.hypot(u, v) * k;
    if (len < (o.arrowMin ?? 0.07)) return [];
    const f = len > (o.arrowMax ?? 0.33) ? (o.arrowMax ?? 0.33) / len : 1;
    return [{ x, y, dx: u * k * f, dy: v * k * f }];
  });
  return {
    x: extent,
    y: extent,
    aspect: 1,
    aspectPhone: 1,
    ariaLabel: o.ariaLabel,
    series: [
      frame,
      ...lines.map((ln) => ({
        x: ln.map((p) => p[0]),
        y: ln.map((p) => p[1]),
        width: o.width ?? 1,
        opacity: o.opacity ?? 0.55,
      })),
    ],
    points: (o.minima ?? []).map(([x, y]) => ({ x, y, r: 3.4, accent: true })),
    arrows,
  };
}
