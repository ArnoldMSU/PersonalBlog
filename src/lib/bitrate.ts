/**
 * Size facts for an audio clip, read at build time from the WAV in public/.
 * The reference is uncompressed 16-bit PCM at the file's sample rate:
 * 8 kHz is 128 kbps, 16 kHz is 256 kbps.
 *   rate('/audio/x.wav')        -> original: 128 kbps, 95 KB
 *   rate('/audio/x.wav', 26.5)  -> coded: 26.5 kbps, 4.8x smaller, 20 KB
 */
import fs from 'node:fs';
import path from 'node:path';

export interface Rate {
  kbps: number;
  pcm: number;
  ratio: number;
  kb: number;
  sec: number;
  original: boolean;
}

function wav(src: string) {
  const b = fs.readFileSync(path.join(process.cwd(), 'public', src));
  const sr = b.readUInt32LE(24);
  const bits = b.readUInt16LE(34);
  let i = 12;
  while (i + 8 <= b.length) {
    const id = b.toString('ascii', i, i + 4);
    const n = b.readUInt32LE(i + 4);
    if (id === 'data') return { sr, sec: n / (sr * (bits / 8)) };
    i += 8 + n + (n % 2);
  }
  throw new Error(`no data chunk in ${src}`);
}

export function rate(src: string, kbps?: number | null): Rate {
  const { sr, sec } = wav(src);
  const pcm = (sr * 16) / 1000;
  const k = kbps ?? pcm;
  return { kbps: k, pcm, ratio: pcm / k, kb: (k * sec) / 8, sec, original: kbps == null };
}

const num = (v: number) => (v >= 10 ? v.toFixed(v % 1 && v < 100 ? 1 : 0) : v.toFixed(1));

/** "26.5 kbps" */
export const kbpsText = (r: Rate) => `${num(r.kbps)} kbps`;

/** "4.8× smaller · 20 KB" or "16-bit PCM · 95 KB" */
export function sizeText(r: Rate) {
  const kb = `${Math.round(r.kb)} KB`;
  if (r.original) return `16-bit PCM · ${kb}`;
  const x = r.ratio >= 10 ? Math.round(r.ratio) : r.ratio.toFixed(1);
  return `${x}× smaller · ${kb}`;
}

/** Both in one line: "26.5 kbps · 4.8× smaller · 20 KB" */
export const rateText = (src: string, kbps?: number | null) => {
  const r = rate(src, kbps);
  return `${kbpsText(r)} · ${sizeText(r)}`;
};
