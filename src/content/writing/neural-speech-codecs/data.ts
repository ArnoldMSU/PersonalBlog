/** Curves for the figures of this post, computed at build time. */

const lg = Math.log2;

/** Frames per second and bits per frame of the codecs in the review. */
export const codecs = [
  { name: 'LPCNet', fps: 25, bits: 64, prefer: 'right' },
  { name: 'EnCodec', fps: 75, bits: 40, prefer: 'below' },
  { name: 'Mimi', fps: 12.5, bits: 88, prefer: 'right' },
  { name: 'Qwen 12 Hz', fps: 12.5, bits: 176, prefer: 'right' },
  { name: 'Qwen 25 Hz', fps: 25, bits: 15, prefer: 'right' },
  { name: 'NeuCodec', fps: 50, bits: 16, prefer: 'right' },
] as const;

export const rateLines = [0.5, 1, 2, 4].map((kbps) => {
  const x = [lg(9), lg(110)];
  return { x, y: x.map((v) => lg(kbps * 1000) - v), soft: true, sharp: true };
});
export const ratePoints = codecs.map((c) => ({ x: lg(c.fps), y: lg(c.bits), accent: true }));
export const rateLabels = codecs.map((c) => {
  const k = (c.fps * c.bits) / 1000;
  return { x: lg(c.fps), y: lg(c.bits), text: c.name, sub: `${+k.toFixed(k < 1 ? 2 : 1)} kbps`, prefer: c.prefer };
});
export const rateX: [number, number] = [lg(9), lg(110)];
export const rateY: [number, number] = [lg(9), lg(300)];

/** Band-limited noise with unit RMS: one hiss, drawn from seed s. */
const N = 161;
function draw(s: number) {
  let a = (s * 2654435761) >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const M = 14;
  const c = Array.from({ length: M }, () => {
    const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u();
    return [r * Math.cos(p), r * Math.sin(p)];
  });
  return Array.from({ length: N }, (_, n) => {
    let v = 0;
    for (let k = 0; k < M; k++) {
      const w = (2 * Math.PI * (k + 6) * n) / N;
      v += c[k][0] * Math.cos(w) + c[k][1] * Math.sin(w);
    }
    return v / Math.sqrt(M);
  });
}
export const DRAWS = 64;
const all = Array.from({ length: DRAWS }, (_, s) => draw(s + 1));
export const t = Array.from({ length: N }, (_, n) => n / (N - 1));
export const one = all[0];
export const others = [all[1], all[2]];
export const mean = t.map((_, n) => all.reduce((m, d) => m + d[n], 0) / DRAWS);
