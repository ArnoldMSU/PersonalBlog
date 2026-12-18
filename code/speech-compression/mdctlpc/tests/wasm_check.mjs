// The WebAssembly build against the native one: the same .mlpc bytes, and the same
// decoded samples, for a 16-bit mono WAV at the codec's rate.
//
//   build/mdctlpc encode -q -r 16000 -b 12 clip.wav -o a.mlpc
//   build/mdctlpc decode -q --float a.mlpc -o a.wav
//   node tests/wasm_check.mjs clip.wav a.mlpc a.wav
import { readFileSync } from 'node:fs';
import { loadMdctlpc, readHeader } from '../web/mdctlpc.js';

const [clip, nativeFile, nativeWav] = process.argv.slice(2);
const codec = await loadMdctlpc(readFileSync(new URL('../web/mdctlpc.wasm', import.meta.url)));

/** Samples of a 16-bit mono or a float WAV (the data chunk only, as wav.c reads it). */
function readWav(path) {
  const b = readFileSync(path);
  const v = new DataView(b.buffer, b.byteOffset, b.length);
  let at = 12, bits = 16;
  while (at + 8 <= b.length) {
    const id = b.toString('latin1', at, at + 4), size = v.getUint32(at + 4, true);
    if (id === 'fmt ') bits = v.getUint16(at + 22, true);
    if (id === 'data') {
      const n = Math.min(size, b.length - at - 8) / (bits / 8), out = new Float32Array(n);
      for (let i = 0; i < n; i++)
        out[i] = bits === 32 ? v.getFloat32(at + 8 + 4 * i, true) : v.getInt16(at + 8 + 2 * i, true) / 32768;
      return out;
    }
    at += 8 + size + (size & 1);
  }
  throw new Error(`${path}: no data`);
}

const native = new Uint8Array(readFileSync(nativeFile));
const h = readHeader(native);
const t0 = performance.now();
const file = codec.encode(readWav(clip), { rate: h.rate, bps: h.bps, sourceRate: h.sourceRate });
const t1 = performance.now();
const same = file.length === native.length && file.every((x, i) => x === native[i]);
const { pcm } = codec.decode(file);
const t2 = performance.now();
const ref = readWav(nativeWav);
let worst = pcm.length === ref.length ? 0 : Infinity;
for (let i = 0; i < Math.min(pcm.length, ref.length); i++) worst = Math.max(worst, Math.abs(pcm[i] - ref[i]));
const seconds = h.samples / h.rate;
console.log(
  `${h.rate} Hz ${h.bps / 1000} kbps: file ${same ? 'identical' : 'DIFFERENT'}, decoded max |diff| ${worst}, ` +
    `encode ${(seconds / ((t1 - t0) / 1000)).toFixed(0)}x, decode ${(seconds / ((t2 - t1) / 1000)).toFixed(0)}x real time`,
);
if (!same || worst > 1e-6) process.exit(1);
