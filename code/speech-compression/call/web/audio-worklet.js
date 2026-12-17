// The audio-thread side of the call. One node does both directions, so that every block
// of microphone samples is paired with exactly what the speakers played in the same
// render quantum: the echo canceller (in the codec worker) needs that reference.
//
//   in:  microphone ─┐
//                    ├─► blocks of 512 (mic, played) posted to the codec worker
//   out: speakers ◄──┘◄── jitter buffer ◄── decoded audio from the codec worker
//
// The jitter buffer starts once `target` ms are queued, waits again after running dry
// (an underrun), and drops the oldest audio when more than target + 120 ms pile up.

const BLOCK = 512;

class Duplex extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = ((options.processorOptions?.targetMs ?? 60) * sampleRate) / 1000;
    this.queue = [];
    this.offset = 0; // read position in queue[0]
    this.queued = 0;
    this.playing = false;
    this.underruns = 0;
    this.dropped = 0; // ms of audio dropped because too much piled up
    this.ticks = 0;
    this.mic = new Float32Array(BLOCK);
    this.ref = new Float32Array(BLOCK);
    this.n = 0;
    this.worker = null; // a MessagePort to the codec worker
    this.port.onmessage = (e) => {
      if (e.data.port) {
        this.worker = e.data.port;
        this.worker.onmessage = (m) => this.push(m.data);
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
      const head = this.queue.shift();
      const n = head.length - this.offset;
      this.queued -= n;
      this.dropped += (n / sampleRate) * 1000;
      this.offset = 0;
    }
  }

  play(out) {
    if (!this.playing && this.queued >= this.target) this.playing = true;
    let i = 0;
    while (this.playing && i < out.length && this.queue.length) {
      const head = this.queue[0];
      const take = Math.min(out.length - i, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + take), i);
      i += take, this.offset += take, this.queued -= take;
      if (this.offset === head.length) this.queue.shift(), (this.offset = 0);
    }
    if (i < out.length) {
      out.fill(0, i);
      if (this.playing) this.playing = false, this.underruns++;
    }
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    this.play(out);
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    const mic = inputs[0]?.[0];
    if (mic && this.worker) {
      for (let i = 0; i < mic.length; i++) {
        this.mic[this.n] = mic[i];
        this.ref[this.n++] = out[i];
        if (this.n === BLOCK) {
          this.worker.postMessage({ mic: this.mic, ref: this.ref }, [this.mic.buffer, this.ref.buffer]);
          this.mic = new Float32Array(BLOCK), this.ref = new Float32Array(BLOCK);
          this.n = 0;
        }
      }
    }
    if (++this.ticks % 100 === 0) {
      this.port.postMessage({
        bufferMs: (this.queued / sampleRate) * 1000, underruns: this.underruns, droppedMs: this.dropped,
      });
    }
    return true;
  }
}

registerProcessor('duplex', Duplex);
