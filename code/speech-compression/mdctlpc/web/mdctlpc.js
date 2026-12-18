// mdctlpc for JavaScript: the C library compiled to WebAssembly (mdctlpc.wasm, 200 kB),
// in the browser, a Web Worker or Node. No dependencies.
//
//   import { loadMdctlpc } from './mdctlpc.js';
//   const codec = await loadMdctlpc(new URL('./mdctlpc.wasm', import.meta.url));
//
//   const file = codec.encode(pcm, { rate: 24000, bps: 16000 });   // Float32Array -> .mlpc bytes
//   const { pcm: out, rate } = codec.decode(file);                  // .mlpc bytes -> Float32Array
//
// `pcm` must already be at the codec's rate (16000 or 24000 Hz), mono, in [-1, 1]. For
// long recordings or progress, use the streaming writer and reader (createWriter,
// createReader) or pass `onProgress` (fraction done) to encode/decode. For real-time
// use (one 20 ms packet at a time) there are createEncoder and createDecoder.

export const POST_FILTER = 1; // AMR-style post-filter
export const MASTER = 2; // speech mastering
export const POST = POST_FILTER | MASTER; // what the call demo plays (the default)
export const HEADER_BYTES = 32;

const ERRORS = {
  [-1]: 'sample rate must be 16000 or 24000',
  [-2]: 'bitrate must be 6000 to 32000 bits per second',
  [-3]: 'not an .mlpc file, or its header is damaged',
  [-4]: 'an .mlpc file of a newer format',
  [-5]: 'out of memory',
};

/** Loads the module from a URL, a Response, or the .wasm bytes. */
export async function loadMdctlpc(source) {
  const imports = { env: { emscripten_notify_memory_growth: () => {} } };
  let instance;
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    ({ instance } = await WebAssembly.instantiate(source, imports));
  } else {
    const response = source instanceof Response ? source : await fetch(source);
    if (!response.ok) throw new Error(`mdctlpc.wasm: HTTP ${response.status}`);
    ({ instance } = await WebAssembly.instantiate(await response.arrayBuffer(), imports));
  }
  instance.exports._initialize?.();
  return new Mdctlpc(instance.exports);
}

/** Reads an .mlpc header in plain JavaScript (no checksum test; the reader does that). */
export function readHeader(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (b.length < HEADER_BYTES || String.fromCharCode(...b.subarray(0, 4)) !== 'MLPC') return null;
  const v = new DataView(b.buffer, b.byteOffset, HEADER_BYTES);
  return {
    formatVersion: b[4], codec: b[5], frameBits: v.getUint16(6, true), rate: v.getUint32(8, true),
    bps: v.getUint32(12, true), samples: Number(v.getBigUint64(16, true)), sourceRate: v.getUint32(24, true),
  };
}

class Mdctlpc {
  constructor(x) {
    this.x = x;
  }

  /** Samples per 20 ms frame: 320 at 16 kHz, 480 at 24 kHz (0 for other rates). */
  frameSamples(rate) { return this.x.ml_frame_samples(rate); }

  /** Bits per frame at this rate and bitrate; the real bitrate is frameBits * 50. */
  frameBits(rate, bps) { return check(this.x.ml_frame_bits(rate, bps)); }

  /** Whole signal -> whole .mlpc file. */
  encode(pcm, { rate = 16000, bps = 12000, sourceRate = 0, onProgress } = {}) {
    const w = this.createWriter({ rate, bps, sourceRate });
    const parts = [];
    const step = 50 * this.frameSamples(rate); // 1 s
    try {
      for (let i = 0; i < pcm.length; i += step) {
        parts.push(w.write(pcm.subarray(i, i + step)));
        onProgress?.(Math.min(1, (i + step) / pcm.length));
      }
      parts.push(w.finish());
      const file = concat(parts);
      file.set(w.header(), 0); // the header with the final length
      return file;
    } finally {
      w.close();
    }
  }

  /** Whole .mlpc file -> { pcm, rate, bps, frameBits, sourceRate }. */
  decode(file, { flags = POST, onProgress } = {}) {
    const r = this.createReader(file.subarray(0, HEADER_BYTES), { flags });
    const parts = [];
    const step = 64 * 1024;
    try {
      for (let i = HEADER_BYTES; i < file.length; i += step) {
        parts.push(r.read(file.subarray(i, i + step)));
        onProgress?.(Math.min(1, (i + step) / file.length));
      }
      parts.push(r.finish());
      return { pcm: concatFloat(parts), ...r.info };
    } finally {
      r.close();
    }
  }

  /** Streaming writer: write(pcm) and finish() return the next bytes of the file. */
  createWriter({ rate = 16000, bps = 12000, sourceRate = 0 } = {}) {
    const { x } = this;
    check(x.ml_frame_bits(rate, bps));
    const w = x.ml_writer_create(rate, bps, sourceRate);
    if (!w) throw new Error(ERRORS[-5]);
    const io = new Scratch(x);
    return {
      write(pcm) {
        const out = io.bytes(x.ml_writer_bound(w, pcm.length));
        const inp = io.floats(pcm.length, 1);
        io.f32(inp, pcm.length).set(pcm);
        return io.u8(out, x.ml_writer_write(w, inp, pcm.length, out)).slice();
      },
      finish() {
        const out = io.bytes(x.ml_writer_bound(w, 0));
        return io.u8(out, x.ml_writer_finish(w, out)).slice();
      },
      /** The header with the final sample count, to put over the first 32 bytes. */
      header() {
        const out = io.bytes(HEADER_BYTES);
        x.ml_writer_header(w, out);
        return io.u8(out, HEADER_BYTES).slice();
      },
      close() { x.ml_writer_destroy(w); io.free(); },
    };
  }

  /** Streaming reader from the file's first 32 bytes: read(bytes) and finish() return samples. */
  createReader(header, { flags = POST } = {}) {
    const { x } = this;
    const io = new Scratch(x);
    const h = io.bytes(HEADER_BYTES);
    io.u8(h, HEADER_BYTES).set(header.subarray(0, HEADER_BYTES));
    const r = check(x.ml_reader_create(h, flags));
    const f = (i) => x.ml_reader_field(r, i);
    const info = { rate: f(0), bps: f(1), frameBits: f(2), sourceRate: f(3), samples: (f(4) >>> 0) + (f(5) >>> 0) * 2 ** 32 };
    return {
      info,
      read(bytes) {
        const inp = io.bytes(bytes.length, 1);
        io.u8(inp, bytes.length).set(bytes);
        const out = io.floats(x.ml_reader_bound(r, bytes.length));
        return io.f32(out, x.ml_reader_read(r, inp, bytes.length, out)).slice();
      },
      finish() {
        const out = io.floats(x.ml_reader_bound(r, 0));
        return io.f32(out, x.ml_reader_finish(r, out)).slice();
      },
      close() { x.ml_reader_destroy(r); io.free(); },
    };
  }

  /** Real-time encoder: encode(frame of frameSamples(rate) samples) -> one packet. */
  createEncoder({ rate = 16000, bps = 12000 } = {}) {
    const { x } = this;
    check(x.ml_frame_bits(rate, bps));
    const e = x.ml_encoder_create(rate, bps), n = x.ml_frame_samples(rate);
    const io = new Scratch(x), inp = io.floats(n), out = io.bytes(128, 1);
    return {
      frameSamples: n,
      encode(frame) {
        io.f32(inp, n).set(frame.subarray(0, n));
        return io.u8(out, x.ml_encode(e, inp, out)).slice();
      },
      close() { x.ml_encoder_destroy(e); io.free(); },
    };
  }

  /** Real-time decoder: decode(packet, or null when it was lost) -> one frame. */
  createDecoder({ rate = 16000, bps = 12000, flags = POST } = {}) {
    const { x } = this;
    check(x.ml_frame_bits(rate, bps));
    const d = x.ml_decoder_create(rate, bps, flags), n = x.ml_frame_samples(rate);
    const io = new Scratch(x), inp = io.bytes(128), out = io.floats(n, 1);
    return {
      frameSamples: n,
      delay: x.ml_decoder_delay(d), // samples
      decode(packet) {
        const size = packet ? packet.length : 0;
        if (size) io.u8(inp, size).set(packet);
        x.ml_decode(d, inp, size, out);
        return io.f32(out, n).slice();
      },
      close() { x.ml_decoder_destroy(d); io.free(); },
    };
  }
}

// --------------------------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------------------------
function check(value) {
  if (value < 0) throw new Error(ERRORS[value] ?? `mdctlpc error ${value}`);
  return value;
}

/** Two growable buffers (slots 0 and 1) in the module's memory. Views are made after each
 * call, since the memory may grow and move. */
class Scratch {
  constructor(x) {
    this.x = x;
    this.slots = [{ ptr: 0, size: 0 }, { ptr: 0, size: 0 }];
  }
  get(size, slot) {
    const s = this.slots[slot];
    if (s.size < size) {
      if (s.ptr) this.x.ml_free(s.ptr);
      s.size = Math.max(size, 2 * s.size, 256);
      s.ptr = this.x.ml_malloc(s.size);
      if (!s.ptr) throw new Error(ERRORS[-5]);
    }
    return s.ptr;
  }
  bytes(n, slot = 0) { return this.get(n, slot); }
  floats(n, slot = 0) { return this.get(4 * n, slot); }
  u8(ptr, n) { return new Uint8Array(this.x.memory.buffer, ptr, n); }
  f32(ptr, n) { return new Float32Array(this.x.memory.buffer, ptr, n); }
  free() { for (const s of this.slots) if (s.ptr) this.x.ml_free(s.ptr), (s.ptr = 0), (s.size = 0); }
}

function concat(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) out.set(p, at), (at += p.length);
  return out;
}

function concatFloat(parts) {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) out.set(p, at), (at += p.length);
  return out;
}
