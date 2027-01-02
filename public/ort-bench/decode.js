// shared by the page and node: our DSP (neural.wasm) with the network in onnxruntime-web or in our own code
const stub = () => 0, T = [[80, 4], [250, 1]];
async function dsp(bytes, model) {
  const { instance } = await WebAssembly.instantiate(bytes, { env: { emscripten_notify_memory_growth: stub }, wasi_snapshot_preview1: { fd_close: stub, fd_write: stub, fd_seek: stub } });
  const w = instance.exports; w._initialize(); const p = w.nc_malloc(model.length); new Uint8Array(w.memory.buffer, p, model.length).set(model);
  if (w.nc_load(p, model.length) !== 24000) throw new Error('model'); w.nc_free(p); w.nc_noise(0);
  w.pcm = undefined; return { w, pcm: w.nc_malloc(4 * 960), wire: w.nc_malloc(4096) };
}
function encode({ w, pcm, wire }, x, bps) {
  const c = w.nc_create(24000, bps), F = w.nc_frame(c), out = [];
  for (let i = 0; i + F <= x.length; i += F) { new Float32Array(w.memory.buffer, pcm, F).set(x.subarray(i, i + F)); const n = w.nc_encode(c, pcm, wire); out.push(new Uint8Array(w.memory.buffer, wire, n).slice()); }
  w.nc_destroy(c); return out;
}
/** The network in onnxruntime-web. The caches are rings in JavaScript; the distances say which slot holds what. */
class Ort {
  constructor(ort, s) {
    this.ort = ort, this.s = s, this.f = 0;
    const t = (d) => new ort.Tensor('float32', new Float32Array(d.reduce((a, b) => a * b)), d), i = (this.i = { rows: t([20, 96]), cond: t([1, 482]), d1: t([1, 4, 84]), d2: t([1, 1, 251]) });
    for (let k = 0; k < 4; k++) { i['l' + k] = t([1, 128]); i['k' + k] = t(k < 2 ? [4, 64, 80] : [8, 64, 250]); i['v' + k] = t(k < 2 ? [4, 80, 64] : [8, 250, 64]); }
  }
  async run(input) {
    const { i, f } = this; i.rows.data.set(input.subarray(0, 1920)); i.cond.data.set(input.subarray(1920, 2402));
    for (const [n, [L, t]] of [['d1', T[0]], ['d2', T[1]]]) { // new steps are t*f .. t*f+t-1, slot s holds the newest step = s mod L
      const d = i[n].data, S = L + t, now = t * f;
      for (let q = 0; q < t; q++) { for (let s = 0; s < L; s++) { const back = ((now - 1 - s) % L + L) % L, step = now - 1 - back; d[q * S + s] = step < 0 ? 1e6 : now + q - step; } for (let s = 0; s < t; s++) d[q * S + L + s] = Math.abs(q - s); }
    }
    const o = await this.s.run(i);
    for (let k = 0; k < 4; k++) {
      i['l' + k].data.set(o['L' + k].data);
      const [L, t] = T[k >> 1], h = k < 2 ? 4 : 8, K = i['k' + k].data, V = i['v' + k].data, kn = o['K' + k].data, vn = o['V' + k].data;
      for (let q = 0; q < t; q++) { const s = (t * f + q) % L; for (let g = 0; g < h; g++) { for (let c = 0; c < 64; c++) K[(g * 64 + c) * L + s] = kn[(g * 64 + c) * t + q]; V.set(vn.subarray((g * t + q) * 64, (g * t + q + 1) * 64), (g * L + s) * 64); } }
    }
    this.f++; return o.out.data;
  }
}
async function decode({ w, pcm, wire }, packets, bps, net) {
  const c = w.nc_create(24000, bps), ms = [], out = [];
  for (const b of packets) {
    new Uint8Array(w.memory.buffer, wire, b.length).set(b); const t0 = performance.now(), n = w.nc_parse(c, wire, b.length);
    for (let k = 0; k < n; k++) {
      const t = performance.now(), p = w.nc_prepare(c, k);
      if (net) { const y = await net.run(new Float32Array(w.memory.buffer, p, 2402)); new Float32Array(w.memory.buffer, w.nc_answer(c), 480).set(y); } else w.nc_network(c);
      w.nc_finish(c, pcm); out.push(new Float32Array(w.memory.buffer, pcm, 480).slice()); ms.push(performance.now() - (k ? t : t0));
    }
  }
  w.nc_destroy(c); const y = new Float32Array(out.length * 480); out.forEach((v, i) => y.set(v, i * 480)); return { y, ms };
}
const snr = (a, b) => { let s = 0, e = 0; for (let i = 0; i < a.length; i++) s += a[i] ** 2, e += (a[i] - b[i]) ** 2; return 10 * Math.log10(s / e); };
const med = (v) => { v = v.slice(50).sort((a, b) => a - b); return `${v[v.length >> 1].toFixed(2)} ms (95%: ${v[v.length * .95 | 0].toFixed(2)})`; };
