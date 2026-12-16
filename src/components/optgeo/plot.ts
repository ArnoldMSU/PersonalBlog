/** Tiny helpers for the SVG figures of the optimizer-geometry post. */
export const scale = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/** Polyline path; null values break the line. */
export function path(xs: number[], ys: (number | null)[], X: (v: number) => number, Y: (v: number) => number, clip?: [number, number]) {
  let d = '', pen = false;
  xs.forEach((x, i) => {
    const y = ys[i];
    if (y === null || y === undefined || (clip && (y < clip[0] || y > clip[1]))) { pen = false; return; }
    d += `${pen ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`;
    pen = true;
  });
  return d;
}

export function localMinima(ys: (number | null)[]) {
  const out: number[] = [];
  for (let i = 1; i < ys.length - 1; i++) {
    const a = ys[i - 1], b = ys[i], c = ys[i + 1];
    if (a !== null && b !== null && c !== null && b < a && b < c) out.push(i);
  }
  return out;
}
