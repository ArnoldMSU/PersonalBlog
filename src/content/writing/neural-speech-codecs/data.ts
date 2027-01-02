/** Curves for the figures of this post, computed at build time. */
import scores from './scores.json';

const lg = Math.log2;

/** Frames per second and bits per frame of the codecs in the review. */
export const codecs = [
  { name: 'Ours', fps: 50, bits: 119, prefer: 'above', accent: true },
  { name: 'LPCNet', fps: 25, bits: 64, prefer: 'right' },
  { name: 'EnCodec', fps: 75, bits: 40, prefer: 'below' },
  { name: 'Mimi', fps: 12.5, bits: 88, prefer: 'right' },
  { name: 'Qwen 12 Hz', fps: 12.5, bits: 176, prefer: 'right' },
  { name: 'Qwen 25 Hz', fps: 25, bits: 15, prefer: 'right' },
  { name: 'NeuCodec', fps: 50, bits: 16, prefer: 'right' },
] as { name: string; fps: number; bits: number; prefer: 'left' | 'right' | 'above' | 'below'; accent?: boolean }[];

export const rateLines = [0.5, 1, 2, 4, 8].map((kbps) => {
  const x = [lg(9), lg(110)];
  return { x, y: x.map((v) => lg(kbps * 1000) - v), soft: true, sharp: true };
});
export const ratePoints = codecs.map((c) => ({ x: lg(c.fps), y: lg(c.bits), accent: !!c.accent }));
export const rateLabels = codecs.map((c) => {
  const k = (c.fps * c.bits) / 1000;
  return { x: lg(c.fps), y: lg(c.bits), text: c.name, sub: `${+k.toFixed(k < 1 ? 2 : 1)} kbps`, prefer: c.prefer, accent: !!c.accent };
});
export const rateX: [number, number] = [lg(9), lg(110)];
export const rateY: [number, number] = [lg(9), lg(300)];

/** PESQ-WB against bitrate on the same six sentences (scores.json, written by code/neural-speech-codecs/score.py). */
type Key = keyof typeof scores;
const q = (k: Key) => scores[k].mean.pesq;
const curve = (pts: [number, Key][]) => ({ x: pts.map(([r]) => lg(r)), y: pts.map(([, k]) => q(k)) });
const oursC = curve([[2, 'ours-2'], [2.8, 'ours-3'], [5.95, 'ours-6'], [7.75, 'ours-8']]);
const encC = curve([[1.5, 'encodec-1.5'], [3, 'encodec-3'], [6, 'encodec-6']]);
const mimiC = curve([[1.1, 'mimi-8'], [2.2, 'mimi-16']]);
const qwenC = curve([[2.2, 'qwen-12hz']]);
const opusC = curve([[12.4, 'opus-12']]);
export const pesqLines = [encC, mimiC].map((c) => ({ ...c, sharp: true })).concat([{ ...oursC, sharp: true, accent: true } as any]);
export const pesqPoints = [encC, mimiC, qwenC, opusC, oursC].flatMap((c) => c.x.map((x, i) => ({ x, y: c.y[i], accent: c === oursC })));
export const pesqLabels = [
  { x: oursC.x[2], y: oursC.y[2], text: 'Ours', sub: '2 to 7.75 kbps', prefer: 'below', accent: true },
  { x: encC.x[1], y: encC.y[1], text: 'EnCodec', sub: '1.5, 3, 6 kbps', prefer: 'below' },
  { x: mimiC.x[0], y: mimiC.y[0], text: 'Mimi', sub: '1.1, 2.2 kbps', prefer: 'above' },
  { x: qwenC.x[0], y: qwenC.y[0], text: 'Qwen 12 Hz', sub: '2.2 kbps', prefer: 'above' },
  { x: opusC.x[0], y: opusC.y[0], text: 'Opus', sub: '12.4 kbps', prefer: 'left' },
];

/** Rows of the listening boards. */
const au = (f: string) => `/audio/neural-speech-codecs/${f}.wav`;
const row = (label: string, note: string, kbps: number | null, k: Key) => ({ label, note, kbps, src: au(`board-${k === 'orig' ? 'original' : k}`), ...scores[k].mean, ref: k === 'orig' });
export const board = [
  row('Original', '24 kHz, 16-bit PCM', null, 'orig'),
  row('Opus', 'libopus, voice mode, 16 kHz', 12.4, 'opus-12'),
  row('Ours', '8 kbps mode, neural decoder', 7.75, 'ours-8'),
  row('Ours', '6 kbps mode, neural decoder', 5.95, 'ours-6'),
  row('EnCodec', 'learned, 8 codebooks', 6, 'encodec-6'),
  row('Ours', '3 kbps mode, neural decoder', 2.8, 'ours-3'),
  row('Qwen 12 Hz', 'learned, 16 codebooks', 2.2, 'qwen-12hz'),
  row('Mimi', 'learned, 16 codebooks', 2.2, 'mimi-16'),
  row('Ours', '2 kbps mode, neural decoder', 2, 'ours-2'),
  row('Mimi', 'learned, 8 codebooks', 1.1, 'mimi-8'),
];
const set = (p: string, sent: number[]) => [null, 8, 6, 3, 2].map((r, i) => ({ label: r ? `${r} kbps mode` : 'Original', kbps: r && sent[i - 1], src: au(`${p}-${r ? `ours-${r}` : 'original'}`) }));
export const clips = [
  { language: '24 kHz, second voice', source: '', items: set('voice', [7.75, 5.95, 2.8, 2]) },
  { language: '16 kHz', source: '', items: set('wb', [7.8, 5.75, 2.8, 2]) },
  { language: '8 kHz', source: '', items: set('nb', [7.75, 5.7, 2.95, 1.9]) },
];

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
