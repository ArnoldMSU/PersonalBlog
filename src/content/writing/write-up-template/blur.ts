/** Data for the demo figure: a wide shallow well, a narrow deep hole, and the loss blurred by a
 *  symmetric exponential kernel of length ℓ. Computed at build time; the page only draws it. */
const L = (x: number) => 0.06 * (x + 2) ** 2 - 0.9 * Math.exp(-((x - 2) ** 2) / (2 * 0.12 ** 2));
export const xs = Array.from({ length: 321 }, (_, i) => -5 + (i * 8) / 320);
export const loss = xs.map(L);
export function blurred(ell: number) {
  const h = 0.01, K = Math.ceil((6 * ell) / h);
  return xs.map((x) => {
    let s = 0, wsum = 0;
    for (let k = -K; k <= K; k++) { const w = Math.exp(-Math.abs(k * h) / ell); s += w * L(x + k * h); wsum += w; }
    return s / wsum;
  });
}
export const argmin = (ys: number[]) => {
  const mins: number[] = [];
  for (let i = 1; i < ys.length - 1; i++) if (ys[i] < ys[i - 1] && ys[i] < ys[i + 1]) mins.push(i);
  return mins.map((i) => ({ x: xs[i], y: ys[i] }));
};
