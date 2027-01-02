// The neural codec, in a worker of its own so that the network never holds up the
// microphone: neural-relaxed.wasm (codec/neural.c), or neural.wasm where the browser has no
// relaxed SIMD, and a 6 MB model file per sample rate, all fetched when someone first picks
// the codec.
//
//   page         -> { type: 'load', rate }                 <- { type: 'progress' | 'ready' | 'failed', rate }
//   codec worker -> { encode: pcm, kind, rate, bps }       <- { packet, kind, bps, ms }
//   (by port)       { decode: id, key, rate, bps, payload, at }  <- { id, key, pcm, ms }
//                   { gone: id }
//
// The network runs in WebAssembly, or on WebGPU (neural-gpu.js) where WebAssembly needs more
// than a quarter of real time and the GPU is quicker. ?neural=cpu or gpu on the page decides
// it by hand. A frame that has waited too long skips the network: what is left is the plain
// DSP decoder, which costs almost nothing, so a slow device falls back instead of lagging.

importScripts('neural-gpu.js');

const LATE_MS = 120;       // older packets skip the network
const SLOW_MS = 5;         // per 20 ms frame: try the GPU
const loading = new Map(); // rate -> promise
const gpus = new Map();    // rate -> NeuralGpu, where it is used
const decoders = new Map(); // person -> { key, codec, stream }
let w = null, port = null, engine = 'auto';
let encoder = { key: '', codec: 0 };
let pcm = 0, wire = 0; // buffers in the module's memory

const f32 = (ptr, n) => new Float32Array(w.memory.buffer, ptr, n);
const u8 = (ptr, n) => new Uint8Array(w.memory.buffer, ptr, n);
const now = () => performance.timeOrigin + performance.now(); // comparable between workers

async function startModule() {
  const stub = () => 0;
  // a module of one relaxed SIMD instruction: does it pass?
  const relaxed = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0,
    10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11]));
  const bytes = await (await fetch(relaxed ? 'neural-relaxed.wasm' : 'neural.wasm')).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {
    env: { emscripten_notify_memory_growth: stub },
    wasi_snapshot_preview1: { fd_close: stub, fd_write: stub, fd_seek: stub },
  });
  w = instance.exports;
  w._initialize();
  pcm = w.nc_malloc(4 * 960), wire = w.nc_malloc(4096);
}

async function fetchModel(rate) {
  const res = await fetch(`neural-${rate / 1000}k.bin.gz`);
  if (!res.ok) throw new Error(`model file: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 5.7e6;
  const parts = [], reader = res.body.getReader();
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value), (size += value.length);
    postMessage({ type: 'progress', rate, part: Math.min(1, size / total) });
  }
  const file = new Blob(parts).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(file).arrayBuffer();
}

/** Milliseconds per frame (median), decoding `n` lost packets: the cost is the same. */
async function time(rate, gpu, n = 40) {
  const d = { codec: w.nc_create(rate, 6000), stream: gpu?.stream() }, ms = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    await decode(d, rate, null, false);
    ms.push(performance.now() - t0);
  }
  closeDecoder(d);
  return ms.sort((a, b) => a - b)[n >> 1];
}

async function load(rate) {
  const [file] = await Promise.all([fetchModel(rate), w ? null : startModule()]);
  const p = w.nc_malloc(file.byteLength);
  u8(p, file.byteLength).set(new Uint8Array(file));
  const got = w.nc_load(p, file.byteLength);
  w.nc_free(p);
  if (got !== rate) throw new Error('not a model file');
  const cpuMs = await time(rate, null);
  let used = 'cpu', ms = cpuMs;
  if (engine === 'gpu' || (engine === 'auto' && cpuMs > SLOW_MS)) {
    const gpu = await NeuralGpu.create(file).catch(() => null);
    const gpuMs = gpu ? await time(rate, gpu).catch(() => Infinity) : Infinity;
    if (gpuMs < cpuMs || (engine === 'gpu' && gpuMs < Infinity)) gpus.set(rate, gpu), (used = 'gpu'), (ms = gpuMs);
  }
  return { used, ms };
}

// --------------------------------------------------------------------------------------
function encode({ encode: x, kind, rate, bps }) {
  const key = `${rate}:${bps}`;
  if (key !== encoder.key) {
    if (encoder.codec) w.nc_destroy(encoder.codec);
    encoder = { key, codec: w.nc_create(rate, bps) };
  }
  const t0 = performance.now();
  f32(pcm, x.length).set(x);
  const n = w.nc_encode(encoder.codec, pcm, wire), packet = u8(wire, n).slice();
  port.postMessage({ packet, kind, bps, ms: performance.now() - t0 }, [packet.buffer]);
}

function closeDecoder(d) {
  if (d.codec) w.nc_destroy(d.codec);
  d.stream?.close();
}

/** One packet (null: lost) -> its samples. skip: without the network. */
async function decode(d, rate, payload, skip) {
  const N = rate / 50, blk = N / 20, inputs = 4 * N + N + 2;
  if (payload) u8(wire, payload.length).set(payload);
  const frames = w.nc_parse(d.codec, wire, payload ? payload.length : 0);
  const out = new Float32Array(frames * N);
  for (let i = 0; i < frames; i++) {
    const input = w.nc_prepare(d.codec, i);
    if (skip) f32(w.nc_answer(d.codec), 20 * blk).fill(0);
    else if (d.stream) {
      const y = await d.stream.run(f32(input, inputs).slice());
      f32(w.nc_answer(d.codec), 20 * blk).set(y);
    } else w.nc_network(d.codec);
    w.nc_finish(d.codec, pcm);
    out.set(f32(pcm, N), i * N);
  }
  return out;
}

async function onDecode({ decode: id, key, rate, bps, payload, at }) {
  let d = decoders.get(id);
  if (!d || d.key !== key) {
    if (d) closeDecoder(d);
    d = { key, codec: w.nc_create(rate, bps), stream: gpus.get(rate)?.stream() };
    decoders.set(id, d);
  }
  const t0 = performance.now(), gpu = gpus.get(rate);
  if (gpu?.lost) gpus.delete(rate);
  if (d.stream?.g.lost) d.stream = null; // the GPU went away: on with WebAssembly
  const skip = now() - at > LATE_MS;
  const y = await decode(d, rate, payload, skip).catch(() => null);
  if (y) port.postMessage({ id, key, pcm: y, ms: performance.now() - t0, skipped: skip }, [y.buffer]);
}

/** Messages of one person one after the other (the GPU answers later). */
const queues = new Map();
function inOrder(id, job) {
  const next = (queues.get(id) ?? Promise.resolve()).then(job);
  queues.set(id, next);
}

function onPort({ data: m }) {
  if (m.encode) encode(m);
  else if (m.decode !== undefined) inOrder(m.decode, () => onDecode(m));
  else if (m.gone !== undefined) {
    inOrder(m.gone, () => {
      const d = decoders.get(m.gone);
      if (d) closeDecoder(d), decoders.delete(m.gone);
      queues.delete(m.gone);
    });
  }
}

onmessage = async ({ data: m }) => {
  if (m.type === 'init') {
    engine = m.engine, port = m.port;
    port.onmessage = onPort;
  } else if (m.type === 'load') {
    const { rate } = m;
    if (!loading.has(rate)) loading.set(rate, load(rate));
    try {
      postMessage({ type: 'ready', rate, ...(await loading.get(rate)) });
    } catch (err) {
      loading.delete(rate);
      postMessage({ type: 'failed', rate, error: err.message });
    }
  }
};
