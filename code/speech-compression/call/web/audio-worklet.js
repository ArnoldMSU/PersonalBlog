// The audio-thread side of the call. One node does both directions, so that every block
// of microphone samples is paired with exactly what the speakers played in the same
// render quantum: the echo canceller (in the codec worker) needs that reference.
//
//   in:  microphone ─┐
//                    ├─► blocks of 512 (mic, played) posted to the codec worker
//   out: speakers ◄──┘◄── mix ◄── one jitter buffer per person ◄── decoded audio
//
// A jitter buffer starts once `target` ms are queued, waits again after running dry (an
// underrun), and drops the oldest audio when more than target + 120 ms pile up.
//
// Level: every person's speech is slowly brought to SPEECH_DBFS (phone speakers are quiet
// and raw microphones differ a lot), and a limiter keeps the mix under CEIL instead of
// clipping it. The echo canceller still gets exactly what is played.

const BLOCK = 512;
const SPEECH_DBFS = -18; // speech RMS, about -16 LUFS
const VOICE_DBFS = -50; // quieter blocks are pauses: they don't move the level
const MAX_BOOST_DB = 18, MAX_CUT_DB = -12;
const CEIL = 10 ** (-1 / 20);

class Stream {
  constructor(target) {
    this.target = target;
    this.queue = [];
    this.offset = 0; // read position in queue[0]
    this.queued = 0;
    this.playing = false;
    this.underruns = 0;
    this.dropped = 0; // ms of audio dropped because too much piled up
    this.speech = 0; // running speech power (0: none heard yet)
    this.gain = 1;
    this.tmp = new Float32Array(128);
  }

  push(block) {
    this.queue.push(block);
    this.queued += block.length;
    const limit = this.target + 0.12 * sampleRate;
    while (this.queued > limit && this.queue.length > 1) { // too far behind: catch up
      const head = this.queue.shift();
      const n = head.length - this.offset;
      this.queued -= n;
      this.dropped += (n / sampleRate) * 1000;
      this.offset = 0;
    }
  }

  /** Adds this person's next samples to `out`, at the speech level. */
  mixInto(out) {
    if (!this.playing && this.queued >= this.target) this.playing = true;
    if (this.tmp.length < out.length) this.tmp = new Float32Array(out.length);
    const x = this.tmp;
    let i = 0;
    while (this.playing && i < out.length && this.queue.length) {
      const head = this.queue[0];
      const take = Math.min(out.length - i, head.length - this.offset);
      x.set(head.subarray(this.offset, this.offset + take), i);
      i += take, this.offset += take, this.queued -= take;
      if (this.offset === head.length) this.queue.shift(), (this.offset = 0);
    }
    if (this.playing && i < out.length) this.playing = false, this.underruns++;
    if (!i) return;
    // speech level over about 2 s of voiced blocks; the gain follows it over about 0.5 s
    let e = 0;
    for (let j = 0; j < i; j++) e += x[j] * x[j];
    e /= i;
    if (e > 10 ** (VOICE_DBFS / 10)) {
      const a = Math.exp(-i / (2 * sampleRate));
      this.speech = this.speech ? a * this.speech + (1 - a) * e : e;
    }
    let want = this.gain;
    if (this.speech) {
      const db = SPEECH_DBFS - 10 * Math.log10(this.speech);
      want = 10 ** (Math.max(MAX_CUT_DB, Math.min(MAX_BOOST_DB, db)) / 20);
    }
    const next = this.gain + (want - this.gain) * (1 - Math.exp(-i / (0.5 * sampleRate)));
    for (let j = 0; j < i; j++) out[j] += x[j] * (this.gain + ((next - this.gain) * j) / i);
    this.gain = next;
  }
}

class Duplex extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = ((options.processorOptions?.targetMs ?? 60) * sampleRate) / 1000;
    this.streams = new Map(); // person id -> Stream
    this.ticks = 0;
    this.limit = 1; // the limiter's gain
    this.mic = new Float32Array(BLOCK);
    this.ref = new Float32Array(BLOCK);
    this.n = 0;
    this.worker = null; // a MessagePort to the codec worker
    this.port.onmessage = (e) => {
      if (!e.data.port) return;
      this.worker = e.data.port;
      this.worker.onmessage = ({ data: m }) => {
        if (m.gone) return void this.streams.delete(m.id);
        if (!this.streams.has(m.id)) this.streams.set(m.id, new Stream(this.target));
        this.streams.get(m.id).push(m.block);
      };
    };
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    out.fill(0);
    for (const s of this.streams.values()) s.mixInto(out);
    // limiter: the block's own peak sets the gain (this block is the look-ahead), which
    // then recovers over about 80 ms
    let peak = 0;
    for (let i = 0; i < out.length; i++) peak = Math.max(peak, Math.abs(out[i]));
    const need = Math.min(1, CEIL / (peak + 1e-9));
    const to = need < this.limit ? need : need + (this.limit - need) * Math.exp(-out.length / (0.08 * sampleRate));
    for (let i = 0; i < out.length; i++) {
      out[i] *= Math.min(to, this.limit + ((to - this.limit) * (i + 1)) / out.length);
      out[i] = Math.max(-CEIL, Math.min(CEIL, out[i])); // the ramp's first samples
    }
    this.limit = to;
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    // all microphone channels, averaged: some devices deliver several, and the voice is
    // not always on the first one
    const chans = inputs[0] ?? [];
    const mic = chans[0];
    if (mic && this.worker) {
      for (let i = 0; i < mic.length; i++) {
        let v = 0;
        for (const ch of chans) v += ch[i];
        this.mic[this.n] = v / chans.length;
        this.ref[this.n++] = out[i];
        if (this.n === BLOCK) {
          this.worker.postMessage({ mic: this.mic, ref: this.ref }, [this.mic.buffer, this.ref.buffer]);
          this.mic = new Float32Array(BLOCK), this.ref = new Float32Array(BLOCK);
          this.n = 0;
        }
      }
    }
    if (++this.ticks % 100 === 0) {
      const streams = {};
      for (const [id, s] of this.streams) {
        streams[id] = { bufferMs: (s.queued / sampleRate) * 1000, underruns: s.underruns, droppedMs: s.dropped };
      }
      this.port.postMessage({ streams });
    }
    return true;
  }
}

registerProcessor('duplex', Duplex);
