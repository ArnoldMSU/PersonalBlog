// The demo page's microphone recorder: passes the raw samples (all channels averaged)
// to the page in blocks of 4096, so the codec gets the recording without any other
// lossy coding in between.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(4096);
    this.fill = 0;
    this.port.onmessage = () => { // "stop": send what is left, then an empty block
      this.flush();
      this.port.postMessage(new Float32Array(0));
    };
  }

  flush() {
    if (!this.fill) return;
    this.port.postMessage(this.block.slice(0, this.fill));
    this.fill = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (channels && channels.length) {
      const n = channels[0].length;
      for (let i = 0; i < n; i++) {
        let sum = 0;
        for (const c of channels) sum += c[i];
        this.block[this.fill++] = sum / channels.length;
        if (this.fill === this.block.length) this.flush();
      }
    }
    return true;
  }
}

registerProcessor('recorder', Recorder);
