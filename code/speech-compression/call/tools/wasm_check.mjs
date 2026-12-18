// Runs the WebAssembly codecs in Node on a raw float32 file and compares them with the
// native tool, sample for sample; prints the encoder time per frame.
//
//     node tools/wasm_check.mjs in.f32 kind bps [rate]
//
// kind: 1 mu-law, 2 WAX, 3 pulses v1, 4 Opus, 5 bins, 6 pulses (rate 16000, or 24000)
import { readFileSync, writeFileSync } from "node:fs";

const [file, kind, bps, rate = "16000"] = process.argv.slice(2);
const bytes = readFileSync(new URL("../web/codecs.wasm", import.meta.url));
const stub = () => 0;
const { instance } = await WebAssembly.instantiate(bytes, {
  env: { emscripten_notify_memory_growth: stub },
  wasi_snapshot_preview1: { fd_close: stub, fd_write: stub, fd_seek: stub },
});
const w = instance.exports;
w._initialize();

const raw = readFileSync(file);
const x = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
const codec = w.vc_create(+kind, +rate, +bps);
const N = w.vc_frame(codec), delay = w.vc_delay(codec);
const pcm = w.vc_malloc(4 * N), out = w.vc_malloc(4 * N), wire = w.vc_malloc(4096);
const frames = Math.ceil((x.length + delay) / N) + 1;
const y = new Float32Array(frames * N);
let bytesTotal = 0, t = 0;
for (let f = 0; f < frames; f++) {
  const chunk = new Float32Array(N);
  chunk.set(x.subarray(f * N, f * N + N));
  new Float32Array(w.memory.buffer, pcm, N).set(chunk);
  const t0 = performance.now();
  const n = w.vc_encode(codec, pcm, wire);
  t += performance.now() - t0;
  bytesTotal += n;
  w.vc_decode(codec, wire, n, out);
  y.set(new Float32Array(w.memory.buffer, out, N), f * N);
}
const z = y.subarray(delay, delay + x.length);
writeFileSync(file + ".wasm.f32", Buffer.from(z.buffer, z.byteOffset, z.byteLength));
console.log(`frames ${frames} kbps ${((bytesTotal * 8) / frames / N * (+rate / 1000)).toFixed(2)} ` +
  `encode ${(t / frames).toFixed(2)} ms/frame`);
