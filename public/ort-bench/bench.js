// ?net=relaxed|plain|fp32|uint8|int8|w4b32 &threads=1|2|4 &rounds=3 : whole decoder per 20 ms frame, one after another, in a worker-free page
const q = new URLSearchParams(location.search), nets = (q.get('net') || 'relaxed').split(','), threads = +(q.get('threads') || 1), rounds = +(q.get('rounds') || 3);
const get = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer()), say = (s) => (document.getElementById('o').textContent += '\n' + s);
function weights({ size, parts }) { // random values with the real sizes and scales: the speed is the same
  const b = new ArrayBuffer(size);
  for (const [o, n, t, s] of parts) { if (t === 'f4') { const a = new Float32Array(b, o, n / 4); for (let i = 0; i < a.length; i++) a[i] = (Math.random() * 4 - 2) * s; } else { const a = new Uint8Array(b, o, n); for (let i = 0; i < n; i++) a[i] = Math.random() * 256; } }
  return new Uint8Array(b);
}
(async () => {
  const gz = (await fetch('/call/neural-24k.bin.gz')).body.pipeThrough(new DecompressionStream('gzip')), model = new Uint8Array(await new Response(gz).arrayBuffer());
  const x = new Float32Array((await get('speech.bin')).buffer), eng = {}; say(`${navigator.userAgent.match(/Chrome\/\d+/)} cores ${navigator.hardwareConcurrency} isolated ${crossOriginIsolated} threads ${threads}`);
  const own = { relaxed: 'neural-relaxed', plain: 'neural' }, base = await dsp(await get('/call/neural-relaxed.wasm'), model), packets = encode(base, x, 6000);
  ort.env.wasm.numThreads = threads; ort.env.wasm.wasmPaths = new URL('.', location.href).href;
  for (const n of nets) eng[n] = n === 'dsp' ? { d: base, z: { run: async () => new Float32Array(480) } } : own[n] ? { d: await dsp(await get(`/call/${own[n]}.wasm`), model) } : { d: base, s: await ort.InferenceSession.create(await get(n + '.onnx'), { executionProviders: ['wasm'], graphOptimizationLevel: 'all', externalData: [{ path: 'w.data', data: weights(await (await fetch(n + '.json')).json()) }] }) };
  for (let r = 0; r < rounds; r++) for (const n of nets) { const e = eng[n], o = await decode(e.d, packets, 6000, e.z || (e.s && new Ort(ort, e.s))); say(`${n}: ${med(o.ms)} finite ${o.y.every(Number.isFinite)}`); await new Promise((k) => setTimeout(k, 200)); }
  say('done');
})().catch((e) => say('error ' + e + '\ndone'));
