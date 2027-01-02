// The codecs, off the audio thread. This worker loads codecs.wasm (the C codecs and
// libopus) and runs both directions of the call:
//
//   send:    microphone blocks from the audio worklet -> the codec's rate (16 kHz, or
//            24 kHz for the fullband coder) -> echo canceller and
//            noise suppression (reference: what the speakers played) -> encoder -> packets
//   receive: packets of each other person -> that person's decoder (+ post-filter and
//            mastering) -> the page's sample rate -> the audio worklet, which mixes them
//
// The neural codec runs in a worker of its own (neural-worker.js), reached through a port:
// this worker hands it frames to encode and packets to decode, and gets the results back.
//
// A packet is a 5-byte header (codec, bitrate / 100, sequence number) and the codec's
// bytes for one frame. Lost packets are concealed by the decoder.
//
// Packets come from other people's browsers, so they are checked before the decoder sees
// them: a codec and bitrate the page offers, at most MAX_PAYLOAD bytes, at most
// MAX_PACKETS_PER_S per person (the shortest frame is 10 ms: 100 packets a second).

const HEADER = 5;
// The kind on the wire. pulsesfb is the C coder of pulses2 (kind 6) run at 24 kHz; neural
// and neuralfb are the neural codec at 16 and 24 kHz.
const KIND = { mulaw: 1, wax: 2, pulses: 3, opus: 4, bins: 5, pulses2: 6, pulsesfb: 7, neural: 8, neuralfb: 9 };
const C_KIND = (kind) => (kind === KIND.pulsesfb ? KIND.pulses2 : kind);
const RATE_OF = (kind) => (kind === KIND.pulsesfb || kind === KIND.neuralfb ? 24000 : 16000);
const isNeural = (kind) => kind === KIND.neural || kind === KIND.neuralfb;
// 2 kbps sends two 20 ms frames per packet
const neuralFrame = (kind, bps) => (RATE_OF(kind) / 50) * (bps === 2000 ? 2 : 1);
const BITRATES = { // kind -> the bitrates the page offers (call.js CODECS), bits/s
  [KIND.mulaw]: [128000], [KIND.wax]: [48000], [KIND.pulses]: [8000, 12000, 16000],
  [KIND.opus]: [8000, 12000, 16000, 24000], [KIND.bins]: [8000, 12000, 16000],
  [KIND.pulses2]: [8000, 12000, 16000], [KIND.pulsesfb]: [12000, 16000, 24000],
  [KIND.neural]: [2000, 3000, 6000, 8000], [KIND.neuralfb]: [2000, 3000, 6000, 8000],
};
const MAX_PAYLOAD = 1275; // Opus's largest frame; the receive buffer holds 4096 bytes
const MAX_PACKETS_PER_S = 150;
const POST_FILTER = 1, POST_MASTER = 2, POST_BINS = 4, POST_PLAIN = 8;

let w = null; // the module's exports
let ctxRate = 48000;
let neuralPort = null; // to the neural worker, once the page has started it
const neuralRates = new Set(); // the sample rates it has a model for
let audioPort = null; // to the audio worklet: mic + played blocks in, decoded audio out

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
  codec: 0, kind: 0, bps: 0, frame: 0, delay: 0, rate: 0,
  pcm: null, wire: null, pending: new Float32Array(0), seq: 0,
  down: null, refDown: null, bytes: 0, frames: 0, level: 0, rawLevel: 0, encodeMs: 0, muted: false,
};

// Echo canceller + noise suppression + level (speexdsp), 10 ms frames at the codec's rate.
const CLEAN_ECHO = 1, CLEAN_NOISE = 2, CLEAN_LEVEL = 4;
const clean = {
  state: 0, flags: 0, frame: 160, mic: null, ref: null, out: null,
  micQ: new Float32Array(0), refQ: new Float32Array(0), ms: 0,
};

function setCleaner(flags) {
  if (clean.state) w.vc_cleaner_destroy(clean.state), (clean.state = 0);
  clean.flags = flags;
  if (flags) {
    clean.state = w.vc_cleaner_create(send.rate, 300, flags);
    clean.frame = w.vc_cleaner_frame(clean.state);
    clean.mic = clean.mic || scratch(4 * 1024);
    clean.ref = clean.ref || scratch(4 * 1024);
  }
  clean.micQ = new Float32Array(0), clean.refQ = new Float32Array(0);
}

const append = (a, b) => {
  const c = new Float32Array(a.length + b.length);
  c.set(a), c.set(b, a.length);
  return c;
};

/** Microphone at the codec's rate (and what the speakers played) -> cleaned microphone. */
function cleanUp(mic, ref) {
  if (!clean.state) return mic;
  clean.micQ = append(clean.micQ, mic), clean.refQ = append(clean.refQ, ref);
  const k = clean.frame, n = Math.floor(Math.min(clean.micQ.length, clean.refQ.length) / k) * k;
  const out = new Float32Array(n);
  const t0 = performance.now();
  for (let i = 0; i < n; i += k) {
    f32(clean.mic.ptr, k).set(clean.micQ.subarray(i, i + k));
    f32(clean.ref.ptr, k).set(clean.refQ.subarray(i, i + k));
    w.vc_cleaner_process(clean.state, clean.mic.ptr, clean.ref.ptr, clean.mic.ptr);
    out.set(f32(clean.mic.ptr, k), i);
  }
  if (n) clean.ms = 0.9 * clean.ms + 0.1 * ((performance.now() - t0) / (n / k));
  clean.micQ = clean.micQ.slice(n), clean.refQ = clean.refQ.slice(n);
  return out;
}

/** The microphone's speech brought to a normal level before the codec: with the browser's own
 * gain control off, a laptop or a phone at arm's length easily gives -45 dBFS. Only speech
 * moves the gain: blocks well above the background noise, while the others are quiet (what is
 * left of their echo must not). What is left of the echo is turned down instead of up. */
const LEVEL = { speech: -20, boost: 32, cut: -12, above: 10, far: -45, echo: -14 }; // dB
const level = { speech: null, floor: null, voiced: 0, db: 0, gain: 1 };

function setLevel(x, ref) {
  if (!x.length) return x;
  const s = x.length / send.rate, dB = (v) => 20 * Math.log10(v + 1e-6), e = dB(rms(x));
  const far = dB(rms(ref)) > LEVEL.far;
  if (e > -90) level.floor = level.floor === null ? e : Math.min(e, level.floor + 1.5 * s); // dB/s up, at once down
  const voice = level.floor !== null && e > Math.max(level.floor + LEVEL.above, -72);
  if (voice && !far) { // power over 1.5 s of speech, sooner at the start
    level.voiced += s;
    const a = Math.exp(-s / Math.min(1.5, level.voiced)), was = level.speech === null ? 0 : 10 ** (level.speech / 10);
    level.speech = 10 * Math.log10(a * was + (1 - a) * 10 ** (e / 10) + 1e-12);
    if (level.voiced > 0.1) level.db = Math.max(LEVEL.cut, Math.min(LEVEL.boost, LEVEL.speech - level.speech));
  }
  const echo = far && (level.speech === null || e < level.speech - 10);
  const goal = 10 ** ((level.db + (echo ? LEVEL.echo : 0)) / 20);
  let peak = 0;
  for (const v of x) peak = Math.max(peak, Math.abs(v));
  const from = Math.min(level.gain, 0.9 / (peak + 1e-9));
  const to = Math.min(from + (goal - from) * (1 - Math.exp(-s / (goal < from ? 0.03 : 0.2))), 0.9 / (peak + 1e-9));
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] * (from + ((to - from) * (i + 1)) / x.length);
  level.gain = to;
  return y;
}

const rms = (x) => {
  let e = 0;
  for (const v of x) e += v * v;
  return x.length ? Math.sqrt(e / x.length) : 0;
};

function setSendCodec(kind, bps) {
  if (send.codec) w.vc_destroy(send.codec);
  const k = KIND[kind], rate = RATE_OF(k);
  send.codec = isNeural(k) ? 0 : w.vc_create(C_KIND(k), rate, bps);
  send.kind = k, send.bps = bps;
  if (rate !== send.rate) { // the whole send path moves to the new rate
    send.rate = rate;
    send.down = resampler(ctxRate, rate);
    send.refDown = resampler(ctxRate, rate);
    send.pending = new Float32Array(0);
    if (clean.flags) setCleaner(clean.flags);
  }
  send.frame = send.codec ? w.vc_frame(send.codec) : neuralFrame(k, bps);
  send.delay = send.codec ? w.vc_delay(send.codec) : send.frame;
  send.pcm = send.pcm || scratch(4 * 1024);
  send.wire = send.wire || scratch(4096);
}

function onMic({ mic, ref }) {
  if (!send.kind) return;
  const raw = send.down(mic);
  send.rawLevel = Math.max(send.rawLevel * 0.8, rms(raw));
  const x = setLevel(cleanUp(raw, send.refDown(ref)), ref); // keeps learning the echo while muted too
  if (send.muted) {
    send.level *= 0.8;
    return;
  }
  const all = new Float32Array(send.pending.length + x.length);
  all.set(send.pending), all.set(x, send.pending.length);
  let at = 0;
  while (all.length - at >= send.frame) {
    const frame = all.subarray(at, at + send.frame);
    at += send.frame;
    let e = 0;
    for (const v of frame) e += v * v;
    send.level = Math.max(send.level * 0.8, Math.sqrt(e / frame.length));
    if (isNeural(send.kind)) { // comes back through onNeural
      const pcm = frame.slice();
      neuralPort.postMessage({ encode: pcm, kind: send.kind, rate: send.rate, bps: send.bps }, [pcm.buffer]);
      continue;
    }
    f32(send.pcm.ptr, send.frame).set(frame);
    const t0 = performance.now();
    const n = w.vc_encode(send.codec, send.pcm.ptr, send.wire.ptr);
    sendPacket(send.kind, send.bps, u8(send.wire.ptr, n), performance.now() - t0);
  }
  send.pending = all.slice(at);
}

function sendPacket(kind, bps, bytes, ms) {
  send.encodeMs = 0.9 * send.encodeMs + 0.1 * ms;
  const packet = new Uint8Array(HEADER + bytes.length);
  const view = new DataView(packet.buffer);
  packet[0] = kind;
  view.setUint16(1, Math.round(bps / 100));
  view.setUint16(3, send.seq);
  send.seq = (send.seq + 1) & 0xffff;
  packet.set(bytes, HEADER);
  send.bytes += bytes.length, send.frames++;
  postMessage({ type: 'packet', data: packet.buffer }, [packet.buffer]);
}

/** Results of the neural worker: a packet to send, or a person's decoded samples. */
function onNeural({ data: m }) {
  if (m.packet) return sendPacket(m.kind, m.bps, m.packet, m.ms);
  const r = peers.get(m.id);
  if (!r || r.key !== m.key) return; // they left, or changed the codec meanwhile
  r.decodeMs = 0.9 * r.decodeMs + 0.1 * m.ms;
  if (m.skipped) r.skipped++;
  play(r, m.pcm);
}

// --------------------------------------------------------------------------------------
// Receive: packets of every other person -> their own decoder -> the mixer
// --------------------------------------------------------------------------------------
const peers = new Map(); // id -> decoder state of that person's stream
// What the receiver runs after the decoder. The post-filter costs 20 ms of delay; the
// mastering of the write-up (smoothing, de-hiss, harmonics, level) about 200 ms, which is
// too much for a conversation, so it is off unless picked.
const post = { filter: true, master: false };
const pcmBuf = () => (pcmBuf.b = pcmBuf.b || scratch(4 * 1024));
const wireBuf = () => (wireBuf.b = wireBuf.b || scratch(4096));

function peer(id) {
  let r = peers.get(id);
  if (!r) {
    r = {
      id, key: '', codec: 0, kind: 0, bps: 0, frame: 320, delay: 0, post: 0, postDelay: 0,
      rate: 16000, expected: -1, up: resampler(16000, ctxRate),
      bytes: 0, frames: 0, lost: 0, late: 0, level: 0, decodeMs: 0,
      skipped: 0, // neural: frames decoded without the network, to catch up
      lastArrival: 0, jitter: 0, // RFC 3550-style interarrival jitter, ms
    };
    peers.set(id, r);
  }
  return r;
}

function closeDecoder(r) {
  if (r.codec) w.vc_destroy(r.codec), (r.codec = 0);
  if (r.post) w.vc_post_destroy(r.post), (r.post = 0);
  r.key = '';
}

function openDecoder(r, kind, bps) {
  closeDecoder(r);
  const rate = RATE_OF(kind);
  if (rate !== r.rate) r.rate = rate, (r.up = resampler(rate, ctxRate));
  r.kind = kind, r.bps = bps, r.key = `${kind}:${bps}`;
  r.postDelay = 0, r.expected = -1;
  if (isNeural(kind)) return void (r.frame = r.delay = neuralFrame(kind, bps));
  r.codec = w.vc_create(C_KIND(kind), rate, bps);
  r.frame = w.vc_frame(r.codec), r.delay = w.vc_delay(r.codec);
  const learned = { // each MDCT-LPC coder with the post-filter that scored best on it
    [KIND.pulses]: 0, [KIND.bins]: POST_BINS, [KIND.pulses2]: POST_PLAIN, [KIND.pulsesfb]: POST_PLAIN,
  }[kind];
  if (learned !== undefined && (post.filter || post.master)) {
    const flags = (post.filter ? POST_FILTER : 0) | (post.master ? POST_MASTER : 0) | learned;
    r.post = w.vc_post_create(rate, flags, r.frame);
    r.postDelay = w.vc_post_delay(r.post);
  }
}

function decodeOne(r, payload) {
  if (isNeural(r.kind)) {
    neuralPort.postMessage({
      decode: r.id, key: r.key, rate: r.rate, bps: r.bps, payload: payload?.slice() ?? null,
      at: performance.timeOrigin + performance.now(),
    });
    return;
  }
  const t0 = performance.now();
  const pcm = pcmBuf(), wire = wireBuf();
  if (payload) u8(wire.ptr, payload.length).set(payload);
  w.vc_decode(r.codec, wire.ptr, payload ? payload.length : 0, pcm.ptr);
  if (r.post) w.vc_post_process(r.post, pcm.ptr, r.frame);
  r.decodeMs = 0.9 * r.decodeMs + 0.1 * (performance.now() - t0);
  play(r, f32(pcm.ptr, r.frame));
}

/** A person's decoded samples -> the page's sample rate -> the mixer. */
function play(r, y) {
  r.level = Math.max(r.level * 0.8, rms(y));
  const block = r.up(y);
  audioPort?.postMessage({ id: r.id, block }, [block.buffer]);
}

/** False when this person sends more than MAX_PACKETS_PER_S (counted per second). */
function withinRate(r) {
  const now = performance.now();
  if (!r.rateSince || now - r.rateSince > 1000) r.rateSince = now, (r.rateCount = 0);
  return ++r.rateCount <= MAX_PACKETS_PER_S;
}

function onPacket(id, buffer) {
  const packet = new Uint8Array(buffer);
  if (packet.length < HEADER) return;
  const view = new DataView(buffer);
  const kind = packet[0], bps = view.getUint16(1) * 100, seq = view.getUint16(3);
  if (!BITRATES[kind]?.includes(bps) || packet.length - HEADER > MAX_PAYLOAD) return;
  const r = peer(id);
  if (!withinRate(r)) return;
  if (isNeural(kind) && !neuralRates.has(RATE_OF(kind))) return void postMessage({ type: 'need-neural', rate: RATE_OF(kind) });
  if (`${kind}:${bps}` !== r.key) openDecoder(r, kind, bps);
  const now = performance.now();
  if (r.lastArrival) {
    const d = Math.abs(now - r.lastArrival - (r.frame / r.rate) * 1000);
    r.jitter += (Math.min(d, 1000) - r.jitter) / 16;
  }
  r.lastArrival = now;
  if (r.expected >= 0) {
    const ahead = (seq - r.expected) & 0xffff;
    if (ahead >= 0x8000) return void r.late++; // late: already concealed
    const gap = Math.min(ahead, 10);
    for (let i = 0; i < gap; i++) decodeOne(r, null), r.lost++;
  }
  r.expected = (seq + 1) & 0xffff;
  r.bytes += packet.length - HEADER, r.frames++;
  decodeOne(r, packet.subarray(HEADER));
}

function dropPeer(id) {
  const r = peers.get(id);
  if (!r) return;
  closeDecoder(r);
  neuralPort?.postMessage({ gone: id });
  peers.delete(id);
  audioPort?.postMessage({ id, gone: true });
}

// --------------------------------------------------------------------------------------
// Messages from the page
// --------------------------------------------------------------------------------------
onmessage = async ({ data: m }) => {
  if (m.type === 'init') {
    await load(m.wasm);
    ctxRate = m.ctxRate;
    audioPort = m.audio;
    audioPort.onmessage = (e) => onMic(e.data);
    setSendCodec(m.kind, m.bps);
    setCleaner(m.clean);
    postMessage({ type: 'ready' });
    setInterval(report, 500);
    setInterval(levels, 100);
  } else if (m.type === 'clean') {
    setCleaner(m.flags);
  } else if (m.type === 'send-codec') {
    setSendCodec(m.kind, m.bps);
  } else if (m.type === 'neural-port') {
    neuralPort = m.port;
    neuralPort.onmessage = onNeural;
  } else if (m.type === 'neural-ready') {
    neuralRates.add(m.rate);
  } else if (m.type === 'mute') {
    send.muted = m.on;
  } else if (m.type === 'packet') {
    onPacket(m.from, m.data);
  } else if (m.type === 'peer-gone') {
    dropPeer(m.id);
  } else if (m.type === 'post') {
    post.filter = m.filter, post.master = m.master;
    for (const r of peers.values()) r.key = ''; // reopen on the next packet
  }
};

/** Speaking indicators: the level of the microphone and of every person, 10 times a second. */
function levels() {
  const out = {};
  for (const r of peers.values()) {
    out[r.id] = r.level;
    r.level *= 0.7; // fades when their packets stop (muted, left)
  }
  postMessage({ type: 'levels', mic: send.muted ? 0 : send.level, peers: out });
}

let last = performance.now();
function report() {
  const now = performance.now(), dt = (now - last) / 1000;
  last = now;
  const recv = {};
  for (const r of peers.values()) {
    recv[r.id] = {
      kind: r.kind, bps: r.bps, kbps: (r.bytes * 8) / dt / 1000,
      delayMs: ((r.delay + r.postDelay) / r.rate) * 1000, rate: r.rate,
      lost: r.lost, late: r.late, jitterMs: r.jitter, decodeMs: r.decodeMs, skipped: r.skipped, receiving: r.frames > 0,
    };
    r.bytes = 0, r.frames = 0;
  }
  postMessage({
    type: 'stats',
    sendKbps: (send.bytes * 8) / dt / 1000,
    sendDelay: (send.delay / send.rate) * 1000, sendRate: send.rate,
    encodeMs: send.encodeMs, cleanMs: clean.ms, cleanFlags: clean.flags,
    rawLevel: send.rawLevel, micLevel: send.level, recv,
  });
  send.bytes = 0, send.frames = 0;
}
