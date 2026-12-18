// The demo page's codec thread: encodes and decodes off the main thread, with progress.
//
//   {type: 'encode', pcm, rate, bps, sourceRate, flags} -> .mlpc bytes and the decoded signal
//   {type: 'decode', file, flags}                       -> the decoded signal
import { loadMdctlpc } from './mdctlpc.js';

const ready = loadMdctlpc(new URL('./mdctlpc.wasm', import.meta.url));

onmessage = async ({ data: m }) => {
  try {
    const codec = await ready;
    const progress = (stage) => (p) => postMessage({ type: 'progress', stage, p });
    let file = m.file, encodeMs = 0;
    if (m.type === 'encode') {
      const t0 = performance.now();
      file = codec.encode(m.pcm, { rate: m.rate, bps: m.bps, sourceRate: m.sourceRate, onProgress: progress('encode') });
      encodeMs = performance.now() - t0;
    }
    const t1 = performance.now();
    const out = codec.decode(file, { flags: m.flags, onProgress: progress('decode') });
    const decodeMs = performance.now() - t1;
    postMessage({ type: 'done', file, ...out, encodeMs, decodeMs }, [file.buffer, out.pcm.buffer]);
  } catch (e) {
    postMessage({ type: 'error', message: e.message });
  }
};
