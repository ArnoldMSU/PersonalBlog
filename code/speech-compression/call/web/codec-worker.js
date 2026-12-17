// The codecs, off the audio thread. This worker loads codecs.wasm (the C codecs and
// libopus) and runs both directions of the call:
//
//   send:    microphone blocks from the capture worklet -> 16 kHz -> encoder -> packets
//   receive: packets -> decoder (+ post-filter and mastering) -> the page's sample rate
//            -> the playback worklet
//
// A packet is a 5-byte header (codec, bitrate / 100, sequence number) and the codec's
// bytes for one frame. Lost packets are concealed by the decoder.

const RATE = 16000;
const HEADER = 5;
const KIND = { mulaw: 1, wax: 2, pulses: 3, opus: 4 };
const POST_FILTER = 1, POST_MASTER = 2;

let w = null; // the module's exports
let ctxRate = 48000;
let capturePort = null, playbackPort = null;

// --------------------------------------------------------------------------------------
// WebAssembly helpers
// --------------------------------------------------------------------------------------
async function load(bytes) {
  const stub = () => 0;
  const { instance } = await WebAssembly.instantiate(bytes, {
    env: { emscripten_notify_memory_growth: stub },
    wasi_snapshot_preview1: { fd_close: stub, fd_write: stub, fd_seek: stub },
  });
  w = instance.exports;
  w._initialize();
}

const f32 = (ptr, n) => new Float32Array(w.memory.buffer, ptr, n);
const u8 = (ptr, n) => new Uint8Array(w.memory.buffer, ptr, n);

/** A buffer in the module's memory, reused. */
function scratch(bytes) {
  const ptr = w.vc_malloc(bytes);
  return { ptr, bytes };
}

/** Streaming resampler between two rates. */
function resampler(from, to) {
  const r = w.vc_resampler_create(from, to);
  const inBuf = scratch(4 * 8192), outBuf = scratch(4 * 8192);
  return (x) => {
    const out = [];
    for (let i = 0; i < x.length; i += 4096) {
      const part = x.subarray(i, i + 4096);
      f32(inBuf.ptr, part.length).set(part);
      const n = w.vc_resample(r, inBuf.ptr, part.length, outBuf.ptr);
      out.push(f32(outBuf.ptr, n).slice());
    }
    return out.length === 1 ? out[0] : concat(out);
  };
}

function concat(parts) {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) out.set(p, o), (o += p.length);
  return out;
}

// --------------------------------------------------------------------------------------
// Send: microphone -> packets
// --------------------------------------------------------------------------------------
const send = {
  codec: 0, kind: 0, bps: 0, frame: 0, delay: 0,
  pcm: null, wire: null, pending: new Float32Array(0), seq: 0,
  down: null, bytes: 0, frames: 0, level: 0,
};

function setSendCodec(kind, bps) {
  if (send.codec) w.vc_destroy(send.codec);
  send.codec = w.vc_create(KIND[kind], RATE, bps);
  send.kind = KIND[kind], send.bps = bps;
  send.frame = w.vc_frame(send.codec), send.delay = w.vc_delay(send.codec);
  send.pcm = send.pcm || scratch(4 * 1024);
  send.wire = send.wire || scratch(4096);
}

function onMic(block) {
  if (!send.codec) return;
  const x = send.down(block);
  const all = new Float32Array(send.pending.length + x.length);
  all.set(send.pending), all.set(x, send.pending.length);
  let at = 0;
  while (all.length - at >= send.frame) {
    const frame = all.subarray(at, at + send.frame);
    at += send.frame;
    let e = 0;
    for (const v of frame) e += v * v;
    send.level = Math.max(send.level * 0.8, Math.sqrt(e / frame.length));
    f32(send.pcm.ptr, send.frame).set(frame);
    const n = w.vc_encode(send.codec, send.pcm.ptr, send.wire.ptr);
    const packet = new Uint8Array(HEADER + n);
    const view = new DataView(packet.buffer);
    packet[0] = send.kind;
    view.setUint16(1, Math.round(send.bps / 100));
    view.setUint16(3, send.seq);
    send.seq = (send.seq + 1) & 0xffff;
    packet.set(u8(send.wire.ptr, n), HEADER);
    send.bytes += n, send.frames++;
    postMessage({ type: 'packet', data: packet.buffer }, [packet.buffer]);
  }
  send.pending = all.slice(at);
}

// --------------------------------------------------------------------------------------
// Receive: packets -> speaker
// --------------------------------------------------------------------------------------
const recv = {
  key: '', codec: 0, kind: 0, bps: 0, frame: 0, delay: 0, post: 0, postDelay: 0,
  usePost: true, pcm: null, wire: null, expected: -1, up: null,
  bytes: 0, frames: 0, lost: 0, level: 0,
};

function openDecoder(kind, bps) {
  if (recv.codec) w.vc_destroy(recv.codec);
  if (recv.post) w.vc_post_destroy(recv.post), (recv.post = 0);
  recv.codec = w.vc_create(kind, RATE, bps);
  recv.kind = kind, recv.bps = bps, recv.key = `${kind}:${bps}`;
  recv.frame = w.vc_frame(recv.codec), recv.delay = w.vc_delay(recv.codec);
  recv.postDelay = 0;
  if (kind === KIND.pulses && recv.usePost) {
    recv.post = w.vc_post_create(RATE, POST_FILTER | POST_MASTER, recv.frame);
    recv.postDelay = w.vc_post_delay(recv.post);
  }
  recv.pcm = recv.pcm || scratch(4 * 1024);
  recv.wire = recv.wire || scratch(4096);
  recv.expected = -1;
}

function decodeOne(payload) {
  if (payload) u8(recv.wire.ptr, payload.length).set(payload);
  w.vc_decode(recv.codec, recv.wire.ptr, payload ? payload.length : 0, recv.pcm.ptr);
  if (recv.post) w.vc_post_process(recv.post, recv.pcm.ptr, recv.frame);
  const y = f32(recv.pcm.ptr, recv.frame);
  let e = 0;
  for (const v of y) e += v * v;
  recv.level = Math.max(recv.level * 0.8, Math.sqrt(e / y.length));
  const out = recv.up(y);
  playbackPort?.postMessage(out, [out.buffer]);
}

function onPacket(buffer) {
  const packet = new Uint8Array(buffer);
  if (packet.length < HEADER) return;
  const view = new DataView(buffer);
  const kind = packet[0], bps = view.getUint16(1) * 100, seq = view.getUint16(3);
  if (!Object.values(KIND).includes(kind)) return;
  if (`${kind}:${bps}` !== recv.key) openDecoder(kind, bps);
  if (recv.expected >= 0) {
    const ahead = (seq - recv.expected) & 0xffff;
    if (ahead >= 0x8000) return; // late: already concealed
    const gap = Math.min(ahead, 10);
    for (let i = 0; i < gap; i++) decodeOne(null), recv.lost++;
  }
  recv.expected = (seq + 1) & 0xffff;
  recv.bytes += packet.length - HEADER, recv.frames++;
  decodeOne(packet.subarray(HEADER));
}

// --------------------------------------------------------------------------------------
// Messages from the page
// --------------------------------------------------------------------------------------
onmessage = async ({ data: m }) => {
  if (m.type === 'init') {
    await load(m.wasm);
    ctxRate = m.ctxRate;
    send.down = resampler(ctxRate, RATE);
    recv.up = resampler(RATE, ctxRate);
    capturePort = m.capture;
    playbackPort = m.playback;
    capturePort.onmessage = (e) => onMic(e.data);
    setSendCodec(m.kind, m.bps);
    postMessage({ type: 'ready' });
    setInterval(report, 500);
  } else if (m.type === 'send-codec') {
    setSendCodec(m.kind, m.bps);
  } else if (m.type === 'packet') {
    onPacket(m.data);
  } else if (m.type === 'post') {
    recv.usePost = m.enabled;
    recv.key = ''; // reopen on the next packet
  }
};

let last = performance.now();
function report() {
  const now = performance.now(), dt = (now - last) / 1000;
  last = now;
  postMessage({
    type: 'stats',
    sendKbps: (send.bytes * 8) / dt / 1000,
    sendDelay: (send.delay / RATE) * 1000,
    recvKbps: (recv.bytes * 8) / dt / 1000,
    recvKind: recv.kind, recvBps: recv.bps,
    recvDelay: ((recv.delay + recv.postDelay) / RATE) * 1000,
    lost: recv.lost,
    micLevel: send.level, outLevel: recv.level,
    receiving: recv.frames > 0,
  });
  send.bytes = 0, send.frames = 0, recv.bytes = 0, recv.frames = 0;
}
