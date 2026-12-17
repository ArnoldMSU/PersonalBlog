/** Shared math for the vowel figures: an all-pole vocal tract made of formant resonators. */
export const VOWELS: Record<string, [number, number, number]> = {
  a: [730, 1090, 2440], e: [530, 1840, 2480], i: [270, 2290, 3010], o: [570, 840, 2410], u: [300, 870, 2240],
};
export const BW = [80, 100, 140];

/** |H(f)| in dB of a cascade of 2-pole resonators at `formants`, plus a −12 dB/oct glottal tilt. */
export function envelopeDb(f: number, formants: number[], fs = 16000, tilt = true): number {
  let mag = 0;
  formants.forEach((F, i) => {
    const r = Math.exp((-Math.PI * BW[i]) / fs), th = (2 * Math.PI * F) / fs, w = (2 * Math.PI * f) / fs;
    // |1 - 2r cos(th) z^-1 + r^2 z^-2| at z = e^{jw}
    const re = 1 - 2 * r * Math.cos(th) * Math.cos(w) + r * r * Math.cos(2 * w);
    const im = 2 * r * Math.cos(th) * Math.sin(w) - r * r * Math.sin(2 * w);
    const dc = (1 - 2 * r * Math.cos(th) + r * r);
    mag += 20 * Math.log10(dc / Math.hypot(re, im));
  });
  // -12 dB/octave above 100 Hz, eased in below it (no corner)
  if (tilt) mag -= 6 * Math.log2(1 + (f / 100) ** 2);
  return mag;
}
