// The network of the neural codec (codec/network.c) on WebGPU: the same layers in the same
// order, one compute pass per 20 ms frame. The DSP around it stays in neural.wasm, which
// hands over the network's input (nc_prepare) and takes its output back (nc_finish).
//
//   const gpu = await NeuralGpu.create(modelFile);     null where there is no WebGPU
//   const stream = gpu.stream();                       one person's past
//   const out = await stream.run(input);               Float32Array(20 * samples per ms)
//
// The file's 4-bit weights are expanded once, at load. Weights and activations are float16
// where the GPU has it (shader-f16), otherwise float32; sums, norms and attention weights are
// float32 always. Everything is a vec4. A matrix is stored in 4x4 blocks, so one invocation computes four
// outputs; all layer sizes are multiples of 4 (the N + 2 conditioning values are padded).

const D0 = 128, D1 = 256, D2 = 512, T0 = 20, T1 = 4, L1 = 80, L2 = 250;

const wgsl = (half) => /* wgsl */ `
${half ? 'enable f16; alias num = f16;' : 'alias num = f32;'}
alias vec = vec4<num>;
struct Op { // what one dispatch works on; offsets count vec4s
  x: u32, y: u32, w: u32, b: u32,       // input and output (S), weights and bias (W)
  inn: u32, out: u32, rows: u32, seg: u32, // sizes; inputs from seg on come from one row up
  add: u32, wide: u32, pos: u32, gelu: u32, // added: S by row, S for all rows, W by row
  D: u32, cap: u32, level: u32, heads: u32, // attention: width, ring size, 5 ms or 20 ms
}
struct Frame { at: vec2<u32>, past: vec2<u32> } // steps written so far, steps visible
@group(0) @binding(0) var<storage, read> W: array<vec>;
@group(0) @binding(1) var<storage, read_write> S: array<vec>;
@group(0) @binding(2) var<uniform> op: Op;
@group(0) @binding(3) var<uniform> frame: Frame;
const NONE = 0xffffffffu;

// x Phi(x), Phi from the error function's rational fit (Abramowitz and Stegun 7.1.26)
fn gelu(x: vec4<f32>) -> vec4<f32> {
  let z = abs(x) * 0.70710678;
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  let tail = 0.5 * p * exp(-z * z); // Phi(-|x|)
  return x * select(tail, 1.0 - tail, x > vec4(0.0));
}

@compute @workgroup_size(32)
fn linear(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = id.x; let r = id.y;
  if (o >= op.out) { return; }
  var s = vec4<f32>(W[op.b + o]);
  let row = op.x + r * op.inn;
  for (var i = 0u; i < op.inn; i++) {
    var at = row + i;
    if (op.seg > 0u) { at = op.x + r * op.seg + i - select(0u, 2u * op.seg, i >= op.seg); }
    let v = S[at];
    let q = op.w + (o * op.inn + i) * 4u;
    s += vec4<f32>(vec(dot(W[q], v), dot(W[q + 1u], v), dot(W[q + 2u], v), dot(W[q + 3u], v)));
  }
  if (op.gelu > 0u) { s = gelu(s); }
  let k = r * op.out + o;
  if (op.add != NONE) { s += vec4<f32>(S[op.add + k]); }
  if (op.wide != NONE) { s += vec4<f32>(S[op.wide + o]); }
  if (op.pos != NONE) { s += vec4<f32>(W[op.pos + k]); }
  S[op.y + k] = vec(s);
}

@compute @workgroup_size(1)
fn norm(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = op.x + id.x * op.D; let y = op.y + id.x * op.D;
  let n = f32(op.D * 4u);
  var sum = vec4(0.0);
  for (var i = 0u; i < op.D; i++) { sum += vec4<f32>(S[x + i]); }
  let mean = dot(sum, vec4(1.0)) / n;
  var e = 0.0;
  for (var i = 0u; i < op.D; i++) { let v = vec4<f32>(S[x + i]) - mean; e += dot(v, v); }
  let k = 1.0 / sqrt(e / n + 1e-5);
  for (var i = 0u; i < op.D; i++) { S[y + i] = vec((vec4<f32>(S[x + i]) - mean) * k) * W[op.w + i] + W[op.b + i]; }
}

@compute @workgroup_size(32)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < op.out) { S[op.y + id.x] = S[op.x + id.x]; }
}

// keys and values of the new steps into their ring (keys first, then cap rows of values)
@compute @workgroup_size(32)
fn remember(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= op.D) { return; }
  let slot = (frame.at[op.level] + id.y) % op.cap;
  let src = op.x + id.y * 3u * op.D + op.D + id.x;
  S[op.w + slot * op.D + id.x] = S[src];
  S[op.w + (op.cap + slot) * op.D + id.x] = S[src + op.D];
}

var<private> score: array<f32, 256>;
@compute @workgroup_size(1)
fn attend(@builtin(global_invocation_id) id: vec3<u32>) {
  let head = id.x; let t = id.y;
  let past = frame.past[op.level]; let steps = past + op.rows;
  let first = frame.at[op.level] - past;
  let q = op.x + t * 3u * op.D + head * 16u;
  let slope = exp2(-8.0 * f32(head + 1u) / f32(op.heads));
  var top = -1e30;
  for (var s = 0u; s < steps; s++) {
    let k = op.w + ((first + s) % op.cap) * op.D + head * 16u;
    var d = 0.0;
    for (var i = 0u; i < 16u; i++) { d += f32(dot(S[q + i], S[k + i])); }
    score[s] = d / 8.0 - slope * abs(f32(past + t) - f32(s));
    top = max(top, score[s]);
  }
  var sum = 0.0;
  for (var s = 0u; s < steps; s++) { score[s] = exp(score[s] - top); sum += score[s]; }
  var o: array<vec4<f32>, 16>;
  for (var s = 0u; s < steps; s++) {
    let v = op.w + (op.cap + (first + s) % op.cap) * op.D + head * 16u;
    let p = score[s] / sum;
    for (var i = 0u; i < 16u; i++) { o[i] += p * vec4<f32>(S[v + i]); }
  }
  for (var i = 0u; i < 16u; i++) { S[op.y + t * op.D + head * 16u + i] = vec(o[i]); }
}
`;

/** Float32 numbers as the bits of float16, and back. */
const f = new Float32Array(1), bits = new Uint32Array(f.buffer);
function toHalf(x) {
  f[0] = x;
  const b = bits[0], sign = (b >>> 16) & 0x8000, e = ((b >>> 23) & 255) - 112, m = b & 0x7fffff;
  if (e >= 31) return sign | 0x7bff; // no infinities: the largest number
  if (e <= 0) return sign | Math.round(Math.abs(f[0]) * 2 ** 24);
  return sign | Math.min(0x7bff, ((e << 10) | (m >> 13)) + ((m >> 12) & 1));
}
function fromHalf(h) {
  const e = (h >> 10) & 31, v = e ? (1024 + (h & 1023)) * 2 ** (e - 25) : (h & 1023) * 2 ** -24;
  return h & 0x8000 ? -v : v;
}

/** Reads a model file (codec/neural.c) into one array of vec4s and the offsets of its parts. */
function readModel(file, half) {
  const view = new DataView(file);
  const rate = view.getInt32(4, true), blk = rate / 1000;
  let at = 8;
  if (rate === 24000) { // skip the two LSF books
    for (let b = 0; b < 2; b++) {
      const parts = view.getInt32(at, true);
      let n = 0;
      for (let i = 0; i < parts; i++) n += view.getInt32(at + 4 + 4 * i, true);
      at += 20 + 4 * 1024 * n;
    }
  }
  const W = new (half ? Uint16Array : Float32Array)(10.5e6), num = half ? toHalf : (x) => x;
  let end = 0;
  const floats = (n) => {
    const from = at;
    at += 4 * n;
    return new Float32Array(file.slice(from, at));
  };
  const put = (x) => {
    const o = end;
    for (let i = 0; i < x.length; i++) W[o + i] = num(x[i]);
    end += x.length;
    return o / 4;
  };
  const norm = (D) => ({ w: put(floats(D)), b: put(floats(D)), D: D / 4 });
  const linear = (inn, out) => { // see read_linear in codec/network.c
    const bits = view.getInt32(at, true), group = view.getInt32(at + 4, true), groups = Math.ceil(inn / group);
    const scale = new Uint16Array(file.slice(at + 8, at + 8 + 2 * groups * out));
    at += 8 + scale.byteLength;
    const b = put(floats(out)), size = (inn * bits) / 8, q = new Uint8Array(file, at, size * out);
    at += size * out;
    const wide = Math.ceil(inn / 4) * 4, w = end, of16 = new (half ? Uint16Array : Float32Array)(16);
    for (let o = 0; o < out; o++) {
      const row = w + (o >> 2) * wide * 4 + (o & 3) * 4;
      for (let g = 0; g < groups; g++) {
        const s = fromHalf(scale[o * groups + g]), stop = Math.min(inn, (g + 1) * group);
        if (bits === 4) for (let i = 0; i < 16; i++) of16[i] = num(s * ((i ^ 8) - 8));
        for (let i = g * group; i < stop; i++) {
          W[row + (i >> 2) * 16 + (i & 3)] =
            bits === 4 ? of16[(q[o * size + (i >> 1)] >> ((i & 1) * 4)) & 15] : num(s * ((q[o * size + i] << 24) >> 24));
        }
      }
    }
    end += wide * out;
    return { w: w / 4, b, inn: wide / 4, out: out / 4 };
  };
  const attention = (D) => ({
    n1: norm(D), n2: norm(D), qkv: linear(D, 3 * D), o: linear(D, D), a: linear(D, 4 * D), b: linear(4 * D, D),
  });
  const cond = 20 * blk + 2;
  const m = { rate, blk, pos0: put(floats(T0 * D0)), pos1: put(floats(T1 * D1)) };
  m.inp = linear(4 * blk, D0), m.cin1 = linear(cond, D1), m.cin2 = linear(cond, D2);
  m.c = [0, 1, 2, 3].map(() => ({ norm: norm(D0), a: linear(2 * D0, 2 * D0), b: linear(2 * D0, D0) }));
  m.a1 = [0, 1].map(() => attention(D1)), m.a2 = [0, 1].map(() => attention(D2));
  m.d1 = linear((D0 * T0) / T1, D1), m.d2 = linear(D1 * T1, D2);
  m.u2 = linear(D2, D1 * T1), m.u1 = linear(D1, (D0 * T0) / T1);
  m.norm = norm(D0), m.head = linear(D0, blk);
  m.W = W.subarray(0, end);
  return m;
}

/** The dispatches of one frame, as [pipeline, groups x, groups y, Op], and where S holds what. */
function plan(m) {
  const NONE = 0xffffffff;
  let size = 0;
  const room = (floats) => {
    const at = size;
    size += Math.ceil(floats / 4);
    return at;
  };
  const input = room(T0 * 4 * m.blk + 20 * m.blk + 4), output = room(T0 * m.blk);
  const cond = input + T0 * m.blk;
  const x = room(T0 * D0), y = room(T1 * D1), z = room(D2), s0 = room(T0 * D0), s1 = room(T1 * D1);
  const c1 = room(D1), c2 = room(D2), h = room(4 * T1 * D1), n = room(T1 * D1), qkv = room(3 * T1 * D1);
  const ops = [];
  const add = (pipe, gx, gy, op) => ops.push([pipe, gx, gy, { add: NONE, wide: NONE, pos: NONE, ...op }]);
  const linear = (l, from, to, rows, more) =>
    add('linear', Math.ceil(l.out / 32), rows, { x: from, y: to, ...l, rows, ...more });
  const norm = (l, from, to, rows) => add('norm', rows, 1, { x: from, y: to, ...l });
  const copy = (from, to, floats) => add('copy', Math.ceil(floats / 128), 1, { x: from, y: to, out: floats / 4 });
  const conv = (c) => { // rows -1 .. 19: the past's last normed step, then this frame's
    const past = room(D0), rows = room(T0 * D0);
    copy(rows + ((T0 - 1) * D0) / 4, past, D0);
    norm(c.norm, x, rows, T0);
    linear(c.a, rows, h, T0, { seg: D0 / 4, gelu: 1 });
    linear(c.b, h, x, T0, { add: x });
  };
  const attention = (a, v, rows, D, level) => {
    const cap = level ? L2 + 1 : L1 + T1, ring = room(2 * cap * D), heads = D / 64;
    norm(a.n1, v, n, rows);
    linear(a.qkv, n, qkv, rows);
    const ops = { x: qkv, y: n, w: ring, D: D / 4, cap, level, heads, rows };
    add('remember', D / 128, rows, ops);
    add('attend', heads, rows, ops);
    linear(a.o, n, v, rows, { add: v });
    norm(a.n2, v, n, rows);
    linear(a.a, n, h, rows, { gelu: 1 });
    linear(a.b, h, v, rows, { add: v });
  };
  linear(m.cin1, cond, c1, 1), linear(m.cin2, cond, c2, 1);
  linear(m.inp, input, x, T0, { pos: m.pos0 });
  conv(m.c[0]), conv(m.c[1]);
  copy(x, s0, T0 * D0);
  linear(m.d1, x, y, T1, { wide: c1, pos: m.pos1 });
  attention(m.a1[0], y, T1, D1, 0);
  copy(y, s1, T1 * D1);
  linear(m.d2, y, z, 1, { wide: c2 });
  attention(m.a2[0], z, 1, D2, 1), attention(m.a2[1], z, 1, D2, 1);
  linear(m.u2, z, y, 1, { add: s1 });
  attention(m.a1[1], y, T1, D1, 0);
  linear(m.u1, y, x, T1, { add: s0 });
  conv(m.c[2]), conv(m.c[3]);
  norm(m.norm, x, h, T0);
  linear(m.head, h, output, T0);
  return { ops, size, input, output };
}

class NeuralGpu {
  static async create(file, { half = true } = {}) {
    const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    half &&= adapter.features.has('shader-f16');
    const model = readModel(file, half);
    const device = await adapter.requestDevice({ requiredFeatures: half ? ['shader-f16'] : [] });
    const g = new NeuralGpu();
    Object.assign(g, { device, model, half, size: half ? 2 : 4, plan: plan(model), lost: false });
    device.lost.then(() => (g.lost = true));
    const { STORAGE, UNIFORM, COPY_DST } = GPUBufferUsage;
    g.weights = device.createBuffer({ size: model.W.byteLength, usage: STORAGE | COPY_DST });
    device.queue.writeBuffer(g.weights, 0, model.W);
    model.W = null;
    const names = ['x', 'y', 'w', 'b', 'inn', 'out', 'rows', 'seg', 'add', 'wide', 'pos', 'gelu', 'D', 'cap', 'level', 'heads'];
    const ops = new Uint32Array(64 * g.plan.ops.length); // 256 bytes apart
    g.plan.ops.forEach(([, , , op], i) => names.forEach((k, j) => (ops[64 * i + j] = op[k] ?? 0)));
    g.opsBuffer = device.createBuffer({ size: ops.byteLength, usage: UNIFORM | COPY_DST });
    device.queue.writeBuffer(g.opsBuffer, 0, ops);
    const visibility = GPUShaderStage.COMPUTE;
    g.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility, buffer: { type: 'storage' } },
        { binding: 2, visibility, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
        { binding: 3, visibility, buffer: { type: 'uniform' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [g.layout] });
    const module = device.createShaderModule({ code: wgsl(half) });
    g.pipes = {};
    await Promise.all(['linear', 'norm', 'copy', 'remember', 'attend'].map(async (entryPoint) => {
      g.pipes[entryPoint] = await device.createComputePipelineAsync({ layout, compute: { module, entryPoint } });
    }));
    return g;
  }

  stream() {
    return new GpuStream(this);
  }
}

class GpuStream {
  constructor(g) {
    const { device, plan: p } = g, { STORAGE, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    this.g = g, this.frames = 0;
    this.state = device.createBuffer({ size: 4 * g.size * p.size, usage: STORAGE | COPY_DST | COPY_SRC }); // zeros
    this.frame = device.createBuffer({ size: 16, usage: UNIFORM | COPY_DST });
    this.bytes = g.size * T0 * g.model.blk;
    this.back = device.createBuffer({ size: this.bytes, usage: MAP_READ | COPY_DST });
    this.bind = device.createBindGroup({
      layout: g.layout,
      entries: [
        { binding: 0, resource: { buffer: g.weights } }, { binding: 1, resource: { buffer: this.state } },
        { binding: 2, resource: { buffer: g.opsBuffer, size: 64 } }, { binding: 3, resource: { buffer: this.frame } },
      ],
    });
  }

  /** One frame; the next call must wait for this one. */
  async run(input) {
    const { g, frames: f } = this, { device, plan: p } = g;
    device.queue.writeBuffer(this.state, 4 * g.size * p.input, g.half ? Uint16Array.from(input, toHalf) : input);
    device.queue.writeBuffer(this.frame, 0, new Uint32Array([T1 * f, f, Math.min(L1, T1 * f), Math.min(L2, f)]));
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    p.ops.forEach(([pipe, gx, gy], i) => {
      pass.setPipeline(g.pipes[pipe]);
      pass.setBindGroup(0, this.bind, [256 * i]);
      pass.dispatchWorkgroups(gx, gy);
    });
    pass.end();
    enc.copyBufferToBuffer(this.state, 4 * g.size * p.output, this.back, 0, this.bytes);
    device.queue.submit([enc.finish()]);
    this.frames++;
    await this.back.mapAsync(GPUMapMode.READ);
    const y = this.back.getMappedRange();
    const out = g.half ? Float32Array.from(new Uint16Array(y), fromHalf) : new Float32Array(y).slice();
    this.back.unmap();
    return out;
  }

  close() {
    this.state.destroy(), this.frame.destroy(), this.back.destroy();
  }
}

globalThis.NeuralGpu = NeuralGpu;
