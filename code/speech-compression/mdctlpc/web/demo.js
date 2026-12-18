// The /codec/ page: pick a recording (or an .mlpc file), code it in the browser with
// the WebAssembly codec (worker.js), listen to both, download the .mlpc and the WAV.
// Nothing is uploaded: the file never leaves the page.
import { readHeader, POST } from './mdctlpc.js';

const $ = (id) => document.getElementById(id);
const RATES = { 16000: [8, 12, 16], 24000: [12, 16, 24] };
const SAMPLE = { url: '/audio/speech-compression/board-orig.wav', name: 'sample-speech.wav' };
const MAX_BYTES = 300 * 1024 * 1024;

const state = {
  rate: 24000, kbps: 16, post: true,
  source: null, // { name, bytes, pcm: {16000: Float32Array, 24000: ...}, audio: AudioBuffer, sourceRate }
  mlpc: null, // an .mlpc file that was opened instead of a recording
  busy: false, again: false,
  urls: [],
};
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

// --------------------------------------------------------------------------------------
// Settings
// --------------------------------------------------------------------------------------
function renderChoices() {
  for (const b of document.querySelectorAll('[data-rate]')) b.setAttribute('aria-pressed', String(+b.dataset.rate === state.rate));
  const box = $('kbps');
  box.replaceChildren(
    ...RATES[state.rate].map((k) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'choice';
      b.textContent = `${k} kbps`;
      b.setAttribute('aria-pressed', String(k === state.kbps));
      b.onclick = () => ((state.kbps = k), renderChoices(), run());
      return b;
    }),
  );
}

for (const b of document.querySelectorAll('[data-rate]')) {
  b.onclick = () => {
    state.rate = +b.dataset.rate;
    if (!RATES[state.rate].includes(state.kbps)) state.kbps = state.rate === 24000 ? 16 : 12;
    renderChoices();
    run();
  };
}
$('post').onchange = () => ((state.post = $('post').checked), run());

// --------------------------------------------------------------------------------------
// Input
// --------------------------------------------------------------------------------------
$('file').onchange = () => {
  const f = $('file').files[0];
  if (f) open(f.name, f.arrayBuffer(), f.size);
};
$('sample').onclick = async () => {
  const r = await fetch(SAMPLE.url);
  open(SAMPLE.name, r.arrayBuffer(), +r.headers.get('content-length') || 0);
};
const drop = $('drop');
drop.ondragover = (e) => (e.preventDefault(), drop.classList.add('over'));
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const f = e.dataTransfer.files[0];
  if (f) open(f.name, f.arrayBuffer(), f.size);
};

/** The WAV header's sample rate, when the file is a WAV (other formats: 0). */
function wavRate(bytes) {
  try {
    return wavRateUnsafe(bytes);
  } catch {
    return 0; // a damaged header: let the browser's decoder judge the file
  }
}

function wavRateUnsafe(bytes) {
  const b = new Uint8Array(bytes, 0, Math.min(64, bytes.byteLength));
  if (String.fromCharCode(...b.subarray(0, 4)) !== 'RIFF' || String.fromCharCode(...b.subarray(8, 12)) !== 'WAVE') return 0;
  const v = new DataView(bytes);
  for (let at = 12; at + 8 <= bytes.byteLength;) {
    const id = String.fromCharCode(...new Uint8Array(bytes, at, 4)), size = v.getUint32(at + 4, true);
    if (id === 'fmt ') return v.getUint32(at + 12, true);
    at += 8 + size + (size & 1);
  }
  return 0;
}

async function open(name, bytesPromise, size) {
  if (rec) { // a file picked while recording: drop the recording
    const r = rec;
    rec = null;
    r.finished = true;
    cleanupRecording(r);
    setRecording(false);
  }
  if (size > MAX_BYTES) return fail(`That file is ${(size / 2 ** 20).toFixed(0)} MB; the page takes up to 300 MB (the command-line tool takes any size).`);
  setStatus('Reading…');
  clearResults();
  try {
    const bytes = await bytesPromise;
    const header = readHeader(new Uint8Array(bytes));
    if (header) { // an .mlpc file: decode it
      state.source = null;
      state.mlpc = { name, file: new Uint8Array(bytes), header };
      $('settings').dataset.mode = 'mlpc';
      run();
      return;
    }
    state.mlpc = null;
    $('settings').dataset.mode = 'wav';
    const sourceRate = wavRate(bytes);
    const ctx = new OfflineAudioContext(1, 1, 48000);
    const audio = await ctx.decodeAudioData(bytes.slice(0));
    useAudio(name, audio, sourceRate || audio.sampleRate, bytes.byteLength);
  } catch (e) {
    fail(`Could not read ${name}: ${e.message || 'unknown format'}. Try a WAV, MP3, M4A or FLAC file.`);
  }
}

/** Makes a decoded recording the source and codes it. */
function useAudio(name, audio, sourceRate, bytes) {
  state.mlpc = null;
  $('settings').dataset.mode = 'wav';
  state.source = { name, bytes, audio, sourceRate, pcm: {} };
  if (sourceRate < 24000) state.rate = 16000, (state.kbps = RATES[16000].includes(state.kbps) ? state.kbps : 12);
  renderChoices();
  run();
}

// --------------------------------------------------------------------------------------
// Microphone
// --------------------------------------------------------------------------------------
const MAX_RECORD_S = 600;
let rec = null; // { ctx, stream, node, chunks, n, timer, t0 }

$('record').onclick = () => (rec ? stopRecording() : startRecording());

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    return fail('This browser cannot record here. Try a recent Chrome, Safari or Firefox, or pick a file.');
  }
  // Created inside the click, so Safari lets it run.
  const ctx = new AudioContext();
  const r = { ctx, chunks: [], n: 0, t0: 0 };
  rec = r;
  setRecording(true, 'Allow the microphone…');
  try {
    // Raw microphone: the browser's echo cancellation and noise suppression would colour
    // what the codec gets; automatic gain keeps quiet microphones audible.
    audioSession('play-and-record');
    r.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
    if (rec !== r) return r.stream.getTracks().forEach((t) => t.stop()); // stopped meanwhile
    await ctx.audioWorklet.addModule(new URL('./recorder-worklet.js', import.meta.url));
    await ctx.resume();
    const src = ctx.createMediaStreamSource(r.stream);
    r.node = new AudioWorkletNode(ctx, 'recorder', { numberOfOutputs: 1 });
    const mute = ctx.createGain();
    mute.gain.value = 0; // the worklet must reach the speakers to run, but silently
    src.connect(r.node).connect(mute).connect(ctx.destination);
    r.node.port.onmessage = ({ data }) => {
      if (data.length) r.chunks.push(data), (r.n += data.length);
      if (r.done && !data.length) finishRecording(r);
      if (r.n >= MAX_RECORD_S * ctx.sampleRate && !r.done) stopRecording();
    };
    r.t0 = performance.now();
    r.timer = setInterval(() => setRecording(true, `Recording… ${clock((performance.now() - r.t0) / 1000)}`), 250);
    setRecording(true, 'Recording… 0:00');
  } catch (e) {
    cleanupRecording(r);
    rec = null;
    setRecording(false);
    const denied = e && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
    fail(denied ? 'The microphone was blocked. Allow it for this site in the browser’s settings, then press Record again.'
      : `Could not record: ${e.message || e.name}.`);
  }
}

function stopRecording() {
  const r = rec;
  if (!r) return;
  rec = null;
  if (!r.node) { // stopped before the microphone was allowed
    cleanupRecording(r);
    return setRecording(false);
  }
  r.done = true;
  r.node.port.postMessage('flush'); // the worklet sends what it holds, then an empty block
  setTimeout(() => finishRecording(r), 500); // in case that message never comes
}

function finishRecording(r) {
  if (r.finished) return;
  r.finished = true;
  cleanupRecording(r);
  setRecording(false);
  const rate = r.ctx.sampleRate;
  if (r.n < rate / 4) return fail('The recording is empty. Check that the right microphone is selected and try again.');
  const pcm = new Float32Array(r.n);
  let at = 0;
  for (const c of r.chunks) pcm.set(c, at), (at += c.length);
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) peak = Math.max(peak, Math.abs(pcm[i]));
  if (peak < 1e-4) return fail('The microphone sent only silence. Check that it is not muted and try again.');
  const audio = new AudioBuffer({ length: pcm.length, numberOfChannels: 1, sampleRate: rate });
  audio.copyToChannel(pcm, 0);
  clearResults();
  const wav = wavBlob(pcm, rate);
  useAudio(`recording-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.wav`, audio, rate, wav.size);
}

function cleanupRecording(r) {
  clearInterval(r.timer);
  r.stream?.getTracks().forEach((t) => t.stop());
  r.ctx.close().catch(() => {});
  audioSession('playback');
}

/** iPhone Safari keeps playing at the quieter call volume after the microphone was on,
 * unless the page says it is back to plain playback (navigator.audioSession, Safari 17). */
function audioSession(type) {
  try {
    if (navigator.audioSession) navigator.audioSession.type = type;
  } catch { /* older browsers */ }
}

function setRecording(on, text) {
  const b = $('record');
  b.setAttribute('aria-pressed', String(on));
  b.textContent = on ? 'Stop' : 'Record';
  document.body.dataset.recording = on ? 'yes' : 'no';
  if (text) setStatus(text, 0);
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/** The recording, mono, at the codec's rate (the browser resamples and mixes). */
async function pcmAt(rate) {
  const s = state.source;
  if (!s.pcm[rate]) {
    const a = s.audio, ctx = new OfflineAudioContext(1, Math.ceil(a.duration * rate), rate);
    const node = ctx.createBufferSource();
    node.buffer = a;
    node.connect(ctx.destination);
    node.start();
    s.pcm[rate] = (await ctx.startRendering()).getChannelData(0);
  }
  return s.pcm[rate];
}

// --------------------------------------------------------------------------------------
// Coding
// --------------------------------------------------------------------------------------
async function run() {
  if (!state.source && !state.mlpc) return;
  if (state.busy) return void (state.again = true);
  state.busy = true;
  state.again = false;
  const flags = state.post ? POST : 0;
  if (state.mlpc) {
    setStatus('Decoding…');
    worker.postMessage({ type: 'decode', file: state.mlpc.file.slice(), flags });
  } else {
    setStatus('Resampling…');
    const pcm = (await pcmAt(state.rate)).slice();
    setStatus('Encoding…');
    worker.postMessage({ type: 'encode', pcm, rate: state.rate, bps: state.kbps * 1000, sourceRate: state.source.sourceRate, flags }, [pcm.buffer]);
  }
}

worker.onmessage = ({ data: m }) => {
  if (m.type === 'progress') {
    setStatus(`${m.stage === 'encode' ? 'Encoding' : 'Decoding'}… ${Math.round(100 * m.p)}%`, m.p);
    return;
  }
  state.busy = false;
  if (m.type === 'error') fail(m.message);
  else show(m);
  if (state.again) run();
};

// --------------------------------------------------------------------------------------
// Results
// --------------------------------------------------------------------------------------
function show(m) {
  clearResults();
  const seconds = m.pcm.length / m.rate;
  const kbps = (m.frameBits * 50) / 1000;
  const pcmKbps = (m.rate * 16) / 1000; // 16-bit PCM at the same rate
  const stem = (state.mlpc?.name ?? state.source.name).replace(/\.[^.]+$/, '');
  const fileUrl = url(new Blob([m.file], { type: 'application/octet-stream' }));
  const wavUrl = url(wavBlob(m.pcm, m.rate));
  // the original as the encoder got it: mono, resampled to the codec's rate
  const input = state.source?.pcm[m.rate];
  // The players get louder copies (phone speakers); the download keeps the codec's level.
  const gain = playbackGain(input ?? m.pcm, m.rate);
  $('decoded').src = url(wavBlob(limited(m.pcm, gain, m.rate), m.rate));
  $('original-row').hidden = !input;
  if (input) $('original').src = url(wavBlob(limited(input, gain, m.rate), m.rate));
  $('original-rate').textContent = `${m.rate / 1000} kHz, as the encoder gets it`;
  $('decoded-rate').textContent = `${m.rate / 1000} kHz, ${kbps.toFixed(1)} kbps`;
  $('get-mlpc').href = fileUrl;
  $('get-mlpc').download = `${stem}.mlpc`;
  $('get-mlpc').hidden = !!state.mlpc;
  $('get-wav').href = wavUrl;
  $('get-wav').download = `${stem}.decoded.wav`;

  const rows = [
    ['Length', `${seconds.toFixed(1)} s`],
    ['Coded at', `${m.rate / 1000} kHz, ${kbps.toFixed(2)} kbps`],
    ['.mlpc size', `${size(m.file.length)}`],
    ['vs 16-bit PCM', `${(pcmKbps / kbps).toFixed(0)}× smaller (${pcmKbps} kbps)`],
  ];
  if (state.source) rows.push([state.source.name.startsWith('recording-') ? 'vs the WAV recording' : 'vs your file', `${(state.source.bytes / m.file.length).toFixed(0)}× smaller (${size(state.source.bytes)})`]);
  if (m.encodeMs) rows.push(['Encoding speed', `${(seconds / (m.encodeMs / 1000)).toFixed(0)}× real time`]);
  rows.push(['Decoding speed', `${(seconds / (m.decodeMs / 1000)).toFixed(0)}× real time`]);
  $('stats').replaceChildren(
    ...rows.map(([k, v]) => {
      const tr = document.createElement('tr');
      const th = document.createElement('th'), td = document.createElement('td');
      th.textContent = k;
      td.textContent = v;
      td.className = 'mono';
      tr.append(th, td);
      return tr;
    }),
  );
  $('kbps-now').textContent = kbps.toFixed(1);
  $('results').hidden = false;
  setStatus(state.mlpc ? `Decoded ${state.mlpc.name}` : `Coded ${state.source.name}`, 1);
}

// --------------------------------------------------------------------------------------
// Playback level
// --------------------------------------------------------------------------------------
const SPEECH_DBFS = -18; // speech RMS for playback, about -16 LUFS: loud enough on phones
const CEIL = 10 ** (-1 / 20); // peaks stay under -1 dBFS

/** One gain for the original and the decoded clip, so they stay matched: the speech
 * level (mean power of the 20 ms frames within 30 dB of the loudest) brought to
 * SPEECH_DBFS, between -12 and +24 dB. */
function playbackGain(pcm, rate) {
  const n = Math.round(0.02 * rate), db = [];
  for (let i = 0; i + n <= pcm.length; i += n) {
    let e = 0;
    for (let j = i; j < i + n; j++) e += pcm[j] * pcm[j];
    db.push(10 * Math.log10(e / n + 1e-12));
  }
  const top = Math.max(...db), loud = db.filter((d) => d > top - 30 && d > -70);
  if (!loud.length) return 1;
  const level = 10 * Math.log10(loud.reduce((a, d) => a + 10 ** (d / 10), 0) / loud.length);
  return 10 ** (Math.max(-12, Math.min(24, SPEECH_DBFS - level)) / 20);
}

/** pcm * gain with a look-ahead limiter (3 ms, 80 ms release) that keeps peaks under
 * CEIL: the gain ramps down before each peak instead of clipping it. */
function limited(pcm, gain, rate) {
  const len = pcm.length, la = Math.max(1, Math.round(0.003 * rate));
  const rel = Math.exp(-1 / (0.08 * rate));
  const need = new Float32Array(len);
  for (let i = 0; i < len; i++) need[i] = Math.min(1, CEIL / (Math.abs(pcm[i] * gain) + 1e-9));
  // smallest need over [i, i + la] (monotone queue), then release
  const g = new Float32Array(len), q = new Int32Array(len);
  let head = 0, tail = 0, prev = 1;
  for (let j = 0; j < len + la; j++) {
    if (j < len) {
      while (tail > head && need[q[tail - 1]] >= need[j]) tail--;
      q[tail++] = j;
    }
    const i = j - la;
    if (i < 0) continue;
    while (q[head] < i) head++;
    const a = need[q[head]];
    prev = a < prev ? a : rel * prev + (1 - rel) * a;
    g[i] = prev;
  }
  // moving average over [i - la, i]: every peak still gets the gain it needs
  const out = new Float32Array(len);
  let sum = la + 1; // gain 1 before the start
  for (let i = 0; i < len; i++) {
    sum += g[i] - (i > la ? g[i - la - 1] : 1);
    out[i] = pcm[i] * gain * (sum / (la + 1));
  }
  return out;
}

function url(blob) {
  const u = URL.createObjectURL(blob);
  state.urls.push(u);
  return u;
}

function clearResults() {
  for (const u of state.urls) URL.revokeObjectURL(u);
  state.urls = [];
  $('results').hidden = true;
  $('warning').hidden = true;
}

function wavBlob(pcm, rate) {
  const b = new ArrayBuffer(44 + 2 * pcm.length), v = new DataView(b);
  const text = (at, s) => [...s].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'), v.setUint32(4, 36 + 2 * pcm.length, true), text(8, 'WAVEfmt ');
  v.setUint32(16, 16, true), v.setUint16(20, 1, true), v.setUint16(22, 1, true), v.setUint32(24, rate, true);
  v.setUint32(28, 2 * rate, true), v.setUint16(32, 2, true), v.setUint16(34, 16, true);
  text(36, 'data'), v.setUint32(40, 2 * pcm.length, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(pcm[i] * 32768))), true);
  return new Blob([b], { type: 'audio/wav' });
}

const size = (n) => (n < 1024 ? `${n} B` : n < 2 ** 20 ? `${(n / 1024).toFixed(1)} kB` : `${(n / 2 ** 20).toFixed(1)} MB`);

function setStatus(text, p = 0) {
  $('status').textContent = text;
  $('progress').style.transform = `scaleX(${p})`;
}

function fail(text) {
  state.busy = false;
  $('warning').textContent = text;
  $('warning').hidden = false;
  setStatus('Pick a recording', 0);
}

renderChoices();
setStatus('Pick a recording', 0);
