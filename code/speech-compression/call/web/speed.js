const log = (s) => (document.getElementById('log').textContent += s + '\n');
const q = new URLSearchParams(location.search);
/** A 16 kHz model file (codec/neural.c) with small random weights. */
function randomModel() {
  const parts = [], rand = (n, k) => Float32Array.from({ length: n }, () => k * (Math.random() - 0.5));
  const norm = (D) => parts.push(new Float32Array(D).fill(1), new Float32Array(D));
  const linear = (inn, out) => parts.push(new Int32Array([4, 16]), new Uint16Array(Math.ceil(inn / 16) * out).fill(toHalf(0.07 / Math.sqrt(inn))), rand(out, 0.1), Uint8Array.from({ length: (inn * out) / 2 }, () => 256 * Math.random()));
  const attention = (D) => (norm(D), norm(D), linear(D, 3 * D), linear(D, D), linear(D, 4 * D), linear(4 * D, D));
  parts.push(new TextEncoder().encode('NPC2'), new Int32Array([16000]), rand(2560, 0.02), rand(1024, 0.02));
  linear(64, 128), linear(322, 256), linear(322, 512);
  for (let i = 0; i < 4; i++) norm(128), linear(256, 256), linear(256, 128);
  for (const D of [256, 256, 512, 512]) attention(D);
  linear(640, 256), linear(1024, 512), linear(512, 1024), linear(256, 640), norm(128), linear(128, 16);
  return new Blob(parts).arrayBuffer();
}
async function main() {
  const wasm = await (await fetch(q.get('wasm') ?? 'neural.wasm')).arrayBuffer();
  const file = q.get('model') ? await new Response((await fetch(q.get('model'))).body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : await randomModel();
  const stub = () => 0;
  const { instance } = await WebAssembly.instantiate(wasm, { env: { emscripten_notify_memory_growth: stub }, wasi_snapshot_preview1: { fd_close: stub, fd_write: stub, fd_seek: stub } });
  const w = instance.exports; w._initialize();
  const p = w.nc_malloc(file.byteLength); new Uint8Array(w.memory.buffer, p, file.byteLength).set(new Uint8Array(file));
  const rate = w.nc_load(p, file.byteLength), blk = rate / 1000, N = 20 * blk; w.nc_free(p);
  const frames = +(q.get('frames') ?? 400), people = +(q.get('people') ?? 1);
  const mk = () => w.nc_create(rate, 6000);
  const enc = mk(), pcm = w.nc_malloc(4 * N), wire = w.nc_malloc(4096), packets = [];
  let t = 0, encMs = 0;
  for (let f = 0; f < frames; f++) { // a voice-like test signal: a buzzing pitch through two resonances
    const x = new Float32Array(N);
    for (let i = 0; i < N; i++, t++) { const s = t / rate, f0 = 120 + 30 * Math.sin(5 * s); for (let h = 1; h < 25; h++) x[i] += 0.03 * Math.sin(2 * Math.PI * f0 * h * s) / (1 + Math.abs(h - 5)); x[i] += 0.002 * (Math.random() - 0.5); }
    new Float32Array(w.memory.buffer, pcm, N).set(x);
    const t0 = performance.now(); const n = w.nc_encode(enc, pcm, wire); encMs += performance.now() - t0;
    packets.push(new Uint8Array(w.memory.buffer, wire, n).slice());
  }
  const stat = (v) => { v = v.slice(50).sort((a, b) => a - b); return `median ${v[v.length >> 1].toFixed(2)} ms, 95% ${v[Math.floor(v.length * .95)].toFixed(2)} ms, worst ${v.at(-1).toFixed(2)} ms`; };
  log(`${navigator.userAgent}\n${rate / 1000} kHz, ${frames} frames of 20 ms. Encoder: ${(encMs / frames).toFixed(2)} ms per frame`);
  w.nc_noise(0);
  const ref = [], cpu = mk(), times = [];
  for (const b of packets) { new Uint8Array(w.memory.buffer, wire, b.length).set(b); const t0 = performance.now(); w.nc_decode(cpu, wire, b.length, pcm); times.push(performance.now() - t0); ref.push(new Float32Array(w.memory.buffer, pcm, N).slice()); }
  log(`WebAssembly, whole decoder: ${stat(times)}`);
  for (const half of [true, false]) {
  const t1 = performance.now(), gpu = await NeuralGpu.create(file, { half });
  if (!gpu) return log('no WebGPU here'), 'done';
  const kind = `WebGPU float${8 * gpu.size}`;
  if (half && !gpu.half) { log('no float16 on this GPU'); continue; }
  log(`${kind} ready after ${(performance.now() - t1).toFixed(0)} ms`);
  for (const paced of [false, true]) { // back to back, then one frame every 20 ms as in a call
    const list = Array.from({ length: people }, () => ({ c: mk(), s: gpu.stream() })), times = [], split = [];
    let err = 0, sig = 0, next = performance.now();
    for (let f = 0; f < (paced ? Math.min(frames, 250) : frames); f++) {
      if (paced) { next += 20; await new Promise((r) => setTimeout(r, Math.max(0, next - performance.now()))); }
      const t0 = performance.now();
      const ins = list.map(({ c }) => { const b = packets[f]; new Uint8Array(w.memory.buffer, wire, b.length).set(b); w.nc_parse(c, wire, b.length); return new Float32Array(w.memory.buffer, w.nc_prepare(c, 0), 4 * N + N + 2).slice(); });
      const outs = await Promise.all(list.map(({ s }, i) => s.run(ins[i])));
      list.forEach(({ c }, i) => { new Float32Array(w.memory.buffer, w.nc_answer(c), N).set(outs[i]); w.nc_finish(c, pcm); });
      times.push(performance.now() - t0);
      const y = new Float32Array(w.memory.buffer, pcm, N); for (let i = 0; i < N; i++) err += (y[i] - ref[f][i]) ** 2, sig += ref[f][i] ** 2;
    }
    log(`${kind}, ${people} at once, ${paced ? 'a frame every 20 ms' : 'back to back'}: ${stat(times)}; same as WebAssembly to ${(10 * Math.log10(sig / err)).toFixed(0)} dB`);
  }
  }
  return 'done';
}
main().catch((e) => log('error: ' + e.stack)).then(() => (document.title = 'done'));
