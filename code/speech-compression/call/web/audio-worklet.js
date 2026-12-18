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

const BLOCK = 512;

class Stream {
  constructor(target) {
    this.target = target;
    this.queue = [];
    this.offset = 0; // read position in queue[0]
    this.queued = 0;
    this.playing = false;
    this.underruns = 0;
    this.dropped = 0; // ms of audio dropped because too much piled up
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

  /** Adds this person's next samples to `out`. */
  mixInto(out) {
    if (!this.playing && this.queued >= this.target) this.playing = true;
    let i = 0;
    while (this.playing && i < out.length && this.queue.length) {
      const head = this.queue[0];
      const take = Math.min(out.length - i, head.length - this.offset);
      for (let j = 0; j < take; j++) out[i + j] += head[this.offset + j];
      i += take, this.offset += take, this.queued -= take;
      if (this.offset === head.length) this.queue.shift(), (this.offset = 0);
    }
    if (this.playing && i < out.length) this.playing = false, this.underruns++;
  }
}

class Duplex extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = ((options.processorOptions?.targetMs ?? 60) * sampleRate) / 1000;
    this.streams = new Map(); // person id -> Stream
    this.ticks = 0;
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
    for (let i = 0; i < out.length; i++) out[i] = Math.max(-1, Math.min(1, out[i]));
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
