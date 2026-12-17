// Two audio-thread processors. They only move samples; the codecs run in the worker.
//
//   capture:  microphone -> blocks of 512 samples posted to the codec worker
//   playback: decoded blocks from the codec worker -> speakers, through a small jitter
//             buffer: it starts once `target` ms are queued, waits again after running
//             dry, and drops the oldest audio when more than target + 120 ms pile up.

class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(512);
    this.n = 0;
    this.out = null; // a MessagePort to the codec worker
    this.port.onmessage = (e) => (this.out = e.data.port);
  }

  process(inputs) {
    const x = inputs[0]?.[0];
    if (!x || !this.out) return true;
    for (let i = 0; i < x.length; i++) {
      this.buf[this.n++] = x[i];
      if (this.n === this.buf.length) {
        this.out.postMessage(this.buf, [this.buf.buffer]);
        this.buf = new Float32Array(512);
        this.n = 0;
      }
    }
    return true;
  }
}

class Playback extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = ((options.processorOptions?.targetMs ?? 60) * sampleRate) / 1000;
    this.queue = [];
    this.offset = 0; // read position in queue[0]
    this.queued = 0;
    this.playing = false;
    this.underruns = 0;
    this.ticks = 0;
    this.port.onmessage = (e) => {
      if (e.data.port) {
        e.data.port.onmessage = (m) => this.push(m.data);
      } else if (e.data.targetMs) {
        this.target = (e.data.targetMs * sampleRate) / 1000;
      }
    };
  }

  push(block) {
    this.queue.push(block);
    this.queued += block.length;
    const limit = this.target + 0.12 * sampleRate;
    while (this.queued > limit && this.queue.length > 1) { // too far behind: catch up
      const dropped = this.queue.shift();
      this.queued -= dropped.length - this.offset;
      this.offset = 0;
    }
  }

  process(_, outputs) {
    const out = outputs[0][0];
    if (!this.playing && this.queued >= this.target) this.playing = true;
    let i = 0;
    while (this.playing && i < out.length && this.queue.length) {
      const head = this.queue[0];
      const take = Math.min(out.length - i, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + take), i);
      i += take, this.offset += take, this.queued -= take;
      if (this.offset === head.length) this.queue.shift(), (this.offset = 0);
    }
    if (this.playing && i < out.length) this.playing = false, this.underruns++;
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    if (++this.ticks % 100 === 0) {
      this.port.postMessage({ bufferMs: (this.queued / sampleRate) * 1000, underruns: this.underruns });
    }
    return true;
  }
}

registerProcessor('capture', Capture);
registerProcessor('playback', Playback);
