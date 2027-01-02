// The call page: microphone and speakers, the WebRTC connections, and the controls.
//
// WebRTC cannot carry a codec it does not know, so the audio does not use its audio
// tracks. Each person encodes their microphone once with the codec they picked
// (codec-worker.js) and sends the same packets to everyone else over an unordered,
// unreliable RTCDataChannel (like RTP: a late packet is dropped, not resent). Each
// receiver runs one decoder per person and mixes them. Every pair of people has its own
// connection (a mesh), which suits a handful of people; the codecs are cheap enough to
// decode five streams at once.
//
// The browsers find each other through /call/ws (signaling/worker.ts): it tells everyone
// who is in the room of the page's address and relays offers, answers and ICE candidates.

// rate: the codec's sample rate. Fullband (24 kHz) carries 8-12 kHz too: s, f, th.
// short: the name on the picker's buttons (the full name shows above them)
const CODECS = [
  // the neural codec: shown when the site has its model files (call.astro)
  ...[8, 6, 3, 2].map((k) => ({
    id: `neuralfb-${k}`, kind: 'neuralfb', bps: k * 1000, rate: 24000, name: 'Neural codec', short: 'Neural', group: 'neural',
  })),
  { id: 'pulsesfb-16', kind: 'pulsesfb', bps: 16000, rate: 24000, name: 'MDCT-LPC pulses', short: 'Pulses', group: 'ours' },
  { id: 'pulsesfb-12', kind: 'pulsesfb', bps: 12000, rate: 24000, name: 'MDCT-LPC pulses', short: 'Pulses', group: 'ours' },
  { id: 'pulses2-8', kind: 'pulses2', bps: 8000, rate: 16000, name: 'MDCT-LPC pulses', short: 'Pulses', group: 'ours' },
  { id: 'wax-48', kind: 'wax', bps: 48000, rate: 16000, name: 'WAX', group: 'ours' },
  { id: 'mulaw', kind: 'mulaw', bps: 128000, rate: 16000, name: 'μ-law PCM', short: 'μ-law', group: 'ours' },
  { id: 'opus-12', kind: 'opus', bps: 12000, rate: 16000, name: 'Opus', group: 'ref' },
  { id: 'opus-16', kind: 'opus', bps: 16000, rate: 16000, name: 'Opus', group: 'ref' },
];
const KIND_NAMES = {
  1: 'μ-law PCM', 2: 'WAX', 3: 'MDCT-LPC pulses v1', 4: 'Opus', 5: 'MDCT-LPC bins', 6: 'MDCT-LPC pulses',
  7: 'MDCT-LPC pulses 24 kHz', 8: 'Neural 16 kHz', 9: 'Neural 24 kHz',
};
// default codec: MDCT-LPC pulses (version 2) at 24 kHz and 16 kbps, the best without a download
const DEFAULT = CODECS.find((c) => c.id === 'pulsesfb-16');
const pcmKbps = (rate) => (rate * 16) / 1000; // 16-bit PCM: 256 kbps at 16 kHz, 384 at 24
const BASE = '/call/';
const SELF = 'self'; // "hear yourself": your own packets, decoded like another person's

const $ = (id) => document.getElementById(id);
const state = {
  room: '', name: '', me: '', codec: DEFAULT, wanted: DEFAULT, // wanted: picked, maybe still loading ws: null, worker: null, ctx: null,
  started: false, muted: false, loopback: false, clean: 'ours', speaker: null, source: null,
  people: new Map(), // id -> { id, name, pc, dc, info, diag, rtt, route, connected, pending }
  ice: null, micId: '', checks: { silentSince: 0, unheardSince: 0 }, warning: '',
  neural: null, // the neural worker: { worker, rates: rate -> { ready, done, part, used, ms } }
  mine: { streams: {} }, // this side's diagnostics, sent to everyone
};

// How the microphone is cleaned before the codec (see codec/aec.h):
//   ours:       our echo canceller (reference: exactly what our speakers play), then noise
//               suppression; the browser's own processing is off
//   headphones: no echo to cancel; noise suppression only
//   browser:    the browser's echo canceller, noise suppression and gain control
// (speexdsp's gain control is left off: it lifts leftover echo in pauses. The codec worker
// levels the speech itself, and the receiver once more)
const CLEAN_ECHO = 1, CLEAN_NOISE = 2;
const CLEAN_FLAGS = { ours: CLEAN_ECHO | CLEAN_NOISE, headphones: CLEAN_NOISE, browser: 0 };

const escape = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// --------------------------------------------------------------------------------------
// Room and link
// --------------------------------------------------------------------------------------
function newRoomName() {
  const words = crypto.getRandomValues(new Uint32Array(2));
  return Array.from(words, (v) => v.toString(36)).join('-').slice(0, 13);
}

function setRoom(room, push) {
  const url = new URL(location.href);
  url.searchParams.set('room', room);
  if (push) history.pushState(null, '', url);
  else history.replaceState(null, '', url);
  state.room = room;
  $('link').value = url.href;
}

function roomFromUrl() {
  const room = new URL(location.href).searchParams.get('room');
  setRoom(room && /^[a-z0-9-]{4,40}$/.test(room) ? room : newRoomName(), false);
}

/** A fresh room: a new link to send. During a call, leaves the old room and waits in the new one. */
function newCall() {
  setRoom(newRoomName(), true);
  if (state.started) {
    leaveRoom();
    connectSignaling();
  }
  status(state.started ? 'New call. Send the new link…' : 'New call. Join, then send the new link.');
}

function status(text, live = false) {
  $('status').textContent = text;
  $('status-dot').dataset.live = live ? 'on' : 'off';
}

/** A problem on this side, shown above the call until it goes away ('' clears it). */
function warn(text) {
  state.warning = text;
  $('warning').textContent = text;
  $('warning').hidden = !text;
}

function showCount() {
  const n = [...state.people.values()].filter((p) => p.connected).length;
  if (n) status(n === 1 ? 'In the call with 1 person.' : `In the call with ${n} people.`, true);
  else if (state.people.size) status('Connecting…');
  else status('Waiting for others to open the link…');
}

// --------------------------------------------------------------------------------------
// Audio: microphone -> audio worklet -> worker -> audio worklet (mix) -> speakers
// --------------------------------------------------------------------------------------
async function getMic(mode) {
  const browser = mode === 'browser';
  const audio = { echoCancellation: browser, noiseSuppression: browser, autoGainControl: browser, channelCount: 1 };
  if (state.micId) audio.deviceId = { exact: state.micId };
  const mic = await navigator.mediaDevices.getUserMedia({ audio });
  const track = mic.getAudioTracks()[0];
  track.onended = () => state.started && warn('Your microphone stopped (unplugged or taken by another app). Pick one under Sound.');
  track.onmute = () => state.started && warn('Your microphone is muted by the system or the browser.');
  track.onunmute = () => warn('');
  return mic;
}

/** The microphone into the audio worklet. Firefox can't connect a microphone whose sample
 * rate differs from the page's audio; then the page's audio is reopened at the mic's rate. */
async function connectMic(ctx, mic) {
  try {
    return { ctx, source: ctx.createMediaStreamSource(mic) };
  } catch {
    const rate = mic.getAudioTracks()[0].getSettings().sampleRate;
    ctx.close();
    const again = new AudioContext({ latencyHint: 'interactive', sampleRate: rate });
    await again.resume();
    return { ctx: again, source: again.createMediaStreamSource(mic) };
  }
}

/** ctx: created and resumed during the click on Join (Safari only starts audio there). */
async function startAudio(ctx) {
  const mic = await getMic(state.clean);
  let source;
  ({ ctx, source } = await connectMic(ctx, mic));
  await ctx.resume();
  await ctx.audioWorklet.addModule(`${BASE}audio-worklet.js`);
  // one node for the microphone and the speakers, so the echo canceller gets them in step
  const duplex = new AudioWorkletNode(ctx, 'duplex', {
    numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], processorOptions: { targetMs: 60 },
  });
  source.connect(duplex);

  const channel = new MessageChannel();
  duplex.port.postMessage({ port: channel.port1 }, [channel.port1]);
  duplex.port.onmessage = (e) => (state.mine.streams = e.data.streams);

  const worker = new Worker(`${BASE}codec-worker.js`);
  const wasm = await (await fetch(`${BASE}codecs.wasm`)).arrayBuffer();
  await new Promise((resolve) => {
    worker.onmessage = (e) => e.data.type === 'ready' && resolve();
    worker.postMessage(
      {
        type: 'init', wasm, ctxRate: ctx.sampleRate, audio: channel.port2,
        kind: state.codec.kind, bps: state.codec.bps, clean: CLEAN_FLAGS[state.clean],
      },
      [wasm, channel.port2],
    );
  });
  worker.onmessage = onWorker;
  // the browser may have restored the boxes from an earlier visit
  worker.postMessage({ type: 'post', filter: $('post').checked, master: $('master').checked });
  Object.assign(state, { ctx, worker, mic, playback: duplex, source });
  await routeSpeaker();
}

/** Switches the microphone cleanup; the browser's own processing needs a new microphone stream. */
async function setClean(mode) {
  const was = state.clean;
  state.clean = mode;
  if (!state.started) return;
  if ((was === 'browser') !== (mode === 'browser')) await replaceMic();
  state.worker.postMessage({ type: 'clean', flags: CLEAN_FLAGS[mode] });
  await routeSpeaker();
}

/** A new microphone stream (another device, or other browser processing). */
async function replaceMic() {
  const mic = await getMic(state.clean);
  state.source.disconnect();
  state.mic.getTracks().forEach((t) => t.stop());
  state.source = state.ctx.createMediaStreamSource(mic);
  state.source.connect(state.playback);
  state.mic = mic;
  state.checks.silentSince = 0;
  warn('');
  await listMics();
}

/** The microphone picker (device names are only visible once the microphone is allowed). */
async function listMics() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audioinput');
  const current = state.mic?.getAudioTracks()[0]?.getSettings().deviceId;
  $('mic-device').innerHTML = devices.map((d, i) =>
    `<option value="${escape(d.deviceId)}"${d.deviceId === current ? ' selected' : ''}>${escape(d.label || `Microphone ${i + 1}`)}</option>`).join('');
}

/** Plays the decoded speech. Our echo canceller gets what is played from the audio
 * worklet, so the speech goes straight to the speakers. The browser's echo canceller only
 * hears audio that WebRTC plays: in that mode the speech goes through a local WebRTC
 * loopback (Opus at 510 kbps, transparent) into an <audio> element. */
async function routeSpeaker() {
  const { ctx, playback } = state;
  playback.disconnect();
  state.speaker?.close();
  state.speaker = null;
  $('speaker').srcObject = null;
  if (state.clean !== 'browser') {
    playback.connect(ctx.destination);
    return;
  }
  const dest = ctx.createMediaStreamDestination();
  playback.connect(dest);
  const a = new RTCPeerConnection(), b = new RTCPeerConnection();
  a.onicecandidate = (e) => e.candidate && b.addIceCandidate(e.candidate);
  b.onicecandidate = (e) => e.candidate && a.addIceCandidate(e.candidate);
  b.ontrack = (e) => {
    $('speaker').srcObject = new MediaStream([e.track]);
    $('speaker').play().catch(() => {});
  };
  a.addTrack(dest.stream.getAudioTracks()[0], dest.stream);
  const hifi = (sdp) => sdp.replace(/a=fmtp:(\d+) (.*useinbandfec.*)/, (_, pt, rest) =>
    `a=fmtp:${pt} ${rest};maxaveragebitrate=510000;stereo=0;cbr=1`);
  const offer = await a.createOffer();
  await a.setLocalDescription(offer);
  await b.setRemoteDescription({ type: 'offer', sdp: hifi(offer.sdp) });
  const answer = await b.createAnswer();
  await b.setLocalDescription(answer);
  await a.setRemoteDescription({ type: 'answer', sdp: hifi(answer.sdp) });
  state.speaker = { close: () => (a.close(), b.close()) };
}

function onWorker({ data: m }) {
  if (m.type === 'packet') {
    if (state.loopback) {
      state.worker.postMessage({ type: 'packet', from: SELF, data: m.data }, [m.data]);
      return;
    }
    for (const p of state.people.values()) {
      if (direct(p)) p.dc.send(m.data);
      // over TCP, late audio only delays what follows: leave packets out while the line is full
      else if (p.relay && state.ws?.bufferedAmount < 2000) relay(p.id, AUDIO, new Uint8Array(m.data));
    }
  } else if (m.type === 'levels') {
    showLevels(m);
  } else if (m.type === 'stats') {
    showStats(m);
  } else if (m.type === 'need-neural') {
    loadNeural(m.rate); // someone sends it already
  }
}

// --------------------------------------------------------------------------------------
// The neural codec: a 6 MB download that everybody in the call needs before its packets
// mean anything. Picking it loads it here, asks the others to load it too ('prepare' over
// the info channel, answered by 'prepared'), and switches only when all of them have it;
// until then the previous codec goes on.
// --------------------------------------------------------------------------------------
const NEURAL_FILES = Object.fromEntries( // rate -> version of its model file
  (document.querySelector('[data-neural]')?.dataset.neural ?? '').split(' ').filter(Boolean).map((s) => s.split(':')));
const NEURAL_RATES = Object.keys(NEURAL_FILES).map(Number);
const SAVE_DATA = navigator.connection?.saveData === true; // then only when picked
const downloads = {}; // rate -> { part, file, done, urgent: somebody waits for it }

/** The model file of a sample rate, fetched once. The page starts this as soon as it opens, so
 *  the file is usually there before the first pick; the browser keeps it for the next visit. */
function download(rate) {
  if (downloads[rate]) return downloads[rate];
  const d = (downloads[rate] = { part: 0 });
  d.file = (async () => {
    const res = await fetch(`${BASE}neural-${rate / 1000}k.bin.gz?v=${NEURAL_FILES[rate]}`, { priority: 'low' });
    if (!res.ok) throw new Error(`model file: ${res.status}`);
    const total = Number(res.headers.get('content-length')) || 6.4e6, parts = [], reader = res.body.getReader();
    for (let size = 0; ;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value), (size += value.length);
      d.part = Math.min(1, size / total);
      showPick();
      // during a call, and not waited for: at most 1 Mbit/s, the voices come first
      if (state.started && !d.urgent) await new Promise((r) => setTimeout(r, value.length / 125));
    }
    d.done = true;
    showPick();
    return new Blob(parts);
  })();
  d.file.catch(() => delete downloads[rate]); // the next pick tries again
  return d;
}

/** Loads the model of a sample rate once; resolves to whether it can be used. */
function loadNeural(rate) {
  if (!NEURAL_RATES.includes(rate) || !state.worker) return Promise.resolve(false);
  if (!state.neural) {
    const channel = new MessageChannel(), worker = new Worker(`${BASE}neural-worker.js`);
    const engine = new URL(location.href).searchParams.get('neural') ?? 'auto'; // cpu, gpu: by hand
    worker.postMessage({ type: 'init', port: channel.port1, engine }, [channel.port1]);
    state.worker.postMessage({ type: 'neural-port', port: channel.port2 }, [channel.port2]);
    const n = (state.neural = { worker, rates: {} });
    worker.onmessage = ({ data: m }) => {
      const r = n.rates[m.rate];
      if (m.type === 'ready') {
        r.used = m.used, r.ms = m.ms;
        state.worker?.postMessage({ type: 'neural-ready', rate: m.rate });
        for (const p of state.people.values()) tell(p, { type: 'prepared', rate: m.rate, ok: true });
      }
      if (m.type === 'failed') console.warn('neural codec:', m.error), delete n.rates[m.rate];
      r.done(m.type === 'ready');
      showPick();
    };
    worker.onerror = (e) => { // no SIMD, blocked, out of memory
      console.warn('neural codec:', e.message);
      for (const r of Object.values(n.rates)) r.done(false);
    };
  }
  const rates = state.neural.rates;
  if (!rates[rate]) {
    const r = (rates[rate] = {});
    r.ready = new Promise((resolve) => (r.done = resolve));
    const { worker } = state.neural;
    download(rate).file.then((file) => worker.postMessage({ type: 'load', rate, file }), (err) => {
      console.warn('neural codec:', err.message);
      delete rates[rate], r.done(false);
    });
  }
  return rates[rate].ready;
}

function tell(p, m) {
  if (direct(p) && p.info?.readyState === 'open') p.info.send(JSON.stringify(m));
  else if (p.relay) relay(p.id, INFO, new TextEncoder().encode(JSON.stringify(m)));
}
const isNeural = (c) => c.group === 'neural';
const without = (rate) => [...state.people.values()].filter((p) => p.connected && p.neural?.[rate] !== true);

/** What the others say about the neural codec. */
async function onNeuralInfo(p, m) {
  const { rate } = m;
  if (!NEURAL_RATES.includes(rate)) return tell(p, { type: 'prepared', rate: Number(rate), ok: false });
  if (m.type === 'prepare') download(rate).urgent = true;
  if (m.type === 'prepare') tell(p, { type: 'prepared', rate, ok: await loadNeural(rate) });
  if (m.type === 'prepared') (p.neural ??= {})[rate] = m.ok === true, showPick();
}

/** Someone's info channel opened: they need the model before they can hear a neural codec. */
function greet(p) {
  for (const [rate, r] of Object.entries(state.neural?.rates ?? {})) if (r.used) tell(p, { type: 'prepared', rate: Number(rate), ok: true });
  const c = state.wanted;
  if (!state.started || !isNeural(c)) return;
  if (state.codec === c) setCodec(DEFAULT); // until they have it, so nobody misses a word
  pickCodec(c);
}

/** The line under the neural buttons: what the pick is waiting for. */
function showPick() {
  const c = state.wanted, el = $('neural-note');
  if (c === state.codec || !isNeural(c) || !state.started) {
    const all = Object.values(downloads), tenths = Math.floor(10 * Math.min(...all.map((d) => d.part)));
    const text = el.dataset.text + (!all.length ? '' : all.every((d) => d.done) ? ' It is here already.' : ` Loading in the background: ${10 * tenths}%.`);
    if (el.textContent !== text) el.textContent = text;
    return;
  }
  const mine = state.neural?.rates[c.rate];
  const names = (list) => list.map((p) => p.name).join(', ');
  const refused = without(c.rate).filter((p) => p.neural?.[c.rate] === false), waiting = without(c.rate);
  if (mine && !mine.used) el.textContent = `Loading the neural codec: ${Math.round(100 * (downloads[c.rate]?.part ?? 0))}%. ${state.codec.name} goes on until then.`;
  else if (refused.length) el.textContent = `Not switched: the neural codec does not run for ${names(refused)}.`;
  else if (waiting.length) el.textContent = `Waiting for ${names(waiting)} to load the neural codec. If it takes long, ask them to reload the page.`;
}

function setLoopback(on) {
  state.loopback = on;
  if (!on) state.worker?.postMessage({ type: 'peer-gone', id: SELF });
}

function setMuted(on) {
  state.muted = on;
  state.worker?.postMessage({ type: 'mute', on });
  $('mute').setAttribute('aria-pressed', String(on));
  $('mute').textContent = on ? 'Unmute' : 'Mute';
  renderPeople();
}

// --------------------------------------------------------------------------------------
// Signaling and the peer connections (one per other person)
// --------------------------------------------------------------------------------------
// Packets go straight to the other person over WebRTC. Some networks don't let that happen (a
// router that uses a new port for every destination, a strict firewall); then the same packets
// go through the room on our server, over the WebSocket that is open anyway. Both sides choose
// for themselves what they send, and take what arrives on either way.
const AUDIO = 0, INFO = 1, RELAY_AFTER_MS = 2500;
const direct = (p) => p.pc?.connectionState === 'connected' && p.dc?.readyState === 'open';

/** Bytes to one person through the server: their id, the kind, the content. */
function relay(id, kind, bytes) {
  if (state.ws?.readyState !== WebSocket.OPEN) return;
  const m = new Uint8Array(9 + bytes.length);
  new TextEncoder().encodeInto(id, m), m[8] = kind, m.set(bytes, 9);
  state.ws.send(m);
}

/** The same from the server, which has put the sender's id in front. */
function onRelayed(data) {
  const head = new Uint8Array(data, 0, 9), id = new TextDecoder().decode(head.subarray(0, 8)), rest = data.slice(9);
  const p = state.people.get(id);
  if (!p) return;
  if (head[8] === AUDIO) state.worker?.postMessage({ type: 'packet', from: id, data: rest }, [rest]);
  else onInfo(p, new TextDecoder().decode(rest));
}

/** From now on this person gets our packets through the server while there is no direct way. */
function startRelay(p) {
  if (p.relay || state.people.get(p.id) !== p) return;
  p.relay = true;
  refresh(p);
}

/** After a change of either way: who is connected, and how. */
function refresh(p) {
  p.connected = direct(p) || p.relay === true;
  if (!direct(p) && p.relay) p.route = 'through our server', p.rtt = null;
  if (p.connected && !p.greeted) (p.greeted = true), greet(p);
  renderPeople();
  showCount();
}

function onInfo(p, text) {
  const m = JSON.parse(text);
  if (m.type === 'diag') p.diag = m.diag;
  if (m.type === 'prepare' || m.type === 'prepared') onNeuralInfo(p, m);
}

async function iceServers() {
  try {
    return (await (await fetch('/call/ice')).json()).iceServers;
  } catch {
    return [{ urls: 'stun:stun.cloudflare.com:3478' }];
  }
}

function connectSignaling() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const q = new URLSearchParams({ room: state.room, name: state.name });
  const ws = new WebSocket(`${proto}://${location.host}/call/ws?${q}`);
  state.ws = ws;
  ws.binaryType = 'arraybuffer';
  ws.onmessage = async (e) => {
    if (e.data instanceof ArrayBuffer) return onRelayed(e.data);
    const m = JSON.parse(e.data);
    if (m.type === 'full') {
      ws.full = true;
      status(`This call is full (${m.max} people). Start a new call instead.`);
    } else if (m.type === 'welcome') {
      for (const id of [...state.people.keys()]) dropPerson(id); // after a reconnect
      state.me = m.you;
      for (const p of m.people) addPerson(p); // they will each call us
      showCount();
    } else if (m.type === 'peer-joined') {
      addPerson(m);
      await openPeer(m.id, true);
      showCount();
    } else if (m.type === 'peer-left') {
      dropPerson(m.id);
      showCount();
    } else if (m.type === 'offer') {
      await openPeer(m.from, false);
      const pc = state.people.get(m.from).pc;
      await pc.setRemoteDescription({ type: 'offer', sdp: m.sdp });
      await flushCandidates(m.from);
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      signal(m.from, { type: 'answer', sdp: answer.sdp });
    } else if (m.type === 'answer') {
      await state.people.get(m.from)?.pc?.setRemoteDescription({ type: 'answer', sdp: m.sdp });
      await flushCandidates(m.from);
    } else if (m.type === 'candidate') {
      // a candidate can arrive before its connection or its offer/answer exists: keep it
      const p = state.people.get(m.from) ?? { id: m.from, name: 'Guest', pending: [] };
      state.people.set(m.from, p);
      if ((p.pending ??= []).length < 64) p.pending.push(m.candidate); // a real setup sends a few
      await flushCandidates(m.from);
    }
  };
  ws.onclose = () => {
    if (ws.closedByUs || ws.full || state.ws !== ws) return;
    status('Lost the connection to the call. Reconnecting…');
    setTimeout(() => state.ws === ws && connectSignaling(), 2000);
  };
}

async function flushCandidates(id) {
  const p = state.people.get(id);
  if (!p?.pc?.remoteDescription) return;
  const list = p.pending ?? [];
  p.pending = [];
  for (const c of list) await p.pc.addIceCandidate(c).catch(() => {});
}

function signal(to, m) {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ ...m, to }));
}

function addPerson({ id, name }) {
  const p = state.people.get(id);
  if (p) p.name = name;
  else state.people.set(id, { id, name, connected: false, pending: [] });
  setTimeout(startRelay, RELAY_AFTER_MS, state.people.get(id));
  renderPeople();
}

function dropPerson(id) {
  const p = state.people.get(id);
  if (!p) return;
  p.dc?.close();
  p.info?.close();
  p.pc?.close();
  state.people.delete(id);
  state.worker?.postMessage({ type: 'peer-gone', id });
  renderPeople();
}

async function openPeer(id, offerer) {
  const p = state.people.get(id) ?? { id, name: 'Guest', pending: [] };
  state.people.set(id, p);
  p.pc?.close();
  p.pc = null;
  const pc = new RTCPeerConnection({ iceServers: state.ice ?? (await iceServers()) });
  p.pc = pc;
  p.pending = p.pending ?? [];
  pc.onicecandidate = (e) => e.candidate && signal(id, { type: 'candidate', candidate: e.candidate });
  pc.onconnectionstatechange = () => {
    if (p.pc !== pc) return;
    if (pc.connectionState === 'failed') startRelay(p);
    refresh(p);
  };
  const useChannel = (dc) => {
    if (dc.label === 'info') {
      dc.onmessage = (e) => onInfo(p, e.data);
      p.info = dc;
      dc.onopen = () => refresh(p);
      return;
    }
    dc.binaryType = 'arraybuffer';
    dc.onmessage = (e) => state.worker?.postMessage({ type: 'packet', from: id, data: e.data }, [e.data]);
    dc.onopen = () => refresh(p);
    p.dc = dc;
    refresh(p);
  };
  if (offerer) {
    useChannel(pc.createDataChannel('audio', { ordered: false, maxRetransmits: 0 }));
    useChannel(pc.createDataChannel('info'));
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    signal(id, { type: 'offer', sdp: offer.sdp });
  } else {
    pc.ondatachannel = (e) => useChannel(e.channel);
  }
}

async function pollRtt() {
  for (const p of state.people.values()) {
    if (!direct(p)) continue;
    const stats = await p.pc.getStats();
    stats.forEach((r) => {
      if (r.type === 'candidate-pair' && r.nominated && r.currentRoundTripTime != null) {
        p.rtt = r.currentRoundTripTime * 1000;
        const local = stats.get(r.localCandidateId), remote = stats.get(r.remoteCandidateId);
        const relay = local?.candidateType === 'relay' || remote?.candidateType === 'relay';
        p.route = relay ? 'TURN relay' : 'direct';
      }
    });
  }
}

// --------------------------------------------------------------------------------------
// People: one tile per person, with a ring while they speak
// --------------------------------------------------------------------------------------
function initials(name) {
  const words = name.split(/\s+/).filter(Boolean).slice(0, 2);
  return words.map((w) => [...w][0]).join('').toUpperCase() || '?';
}

function renderPeople() {
  const tiles = [{ id: state.me || 'me', name: state.name, you: true }, ...state.people.values()];
  $('people').innerHTML = tiles.map((p) => {
    const sends = p.you ? `${state.codec.name} ${state.codec.bps / 1000} kbps`
      : p.diag?.sendCodec ? `${p.diag.sendCodec} kbps` : '';
    const muted = p.you ? state.muted : p.diag?.muted;
    const quiet = p.quietSince && performance.now() - p.quietSince > GRACE_MS;
    const note = p.you ? 'you' : !p.connected ? 'connecting…'
      : quiet ? 'no sound arriving' : '';
    return `<li class="tile" data-id="${escape(p.id)}">
      <span class="avatar">${escape(initials(p.name))}</span>
      <span class="who"><span class="name">${escape(p.name)}${note ? ` <span class="note">${escape(note)}</span>` : ''}</span>
        <span class="sends mono">${escape(sends)}</span></span>
      ${muted ? '<span class="muted-tag mono">muted</span>' : ''}
    </li>`;
  }).join('');
}

function showLevels(m) {
  const talking = (level) => level > 0.01; // about -40 dBFS
  for (const tile of document.querySelectorAll('#people .tile')) {
    const id = tile.dataset.id;
    const level = id === state.me || id === 'me' ? m.mic : m.peers[id] ?? 0;
    tile.dataset.speaking = talking(level) ? 'yes' : 'no';
  }
  meter($('mic-meter'), m.mic);
}

// --------------------------------------------------------------------------------------
// Diagnostics: each person sends their own numbers over a second (reliable) data channel,
// so everyone sees both directions of every pair.
// --------------------------------------------------------------------------------------
function device() {
  const ua = navigator.userAgent;
  const browser = /Edg\//.test(ua) ? 'Edge' : /Firefox\//.test(ua) ? 'Firefox'
    : /Chrome\//.test(ua) ? 'Chrome' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  const os = /iPhone|iPad/.test(ua) ? 'iOS' : /Android/.test(ua) ? 'Android'
    : /Mac OS X/.test(ua) ? 'macOS' : /Windows/.test(ua) ? 'Windows' : /Linux/.test(ua) ? 'Linux' : '';
  return `${browser}${os ? `, ${os}` : ''}`;
}

function collect(m) {
  const t = state.mic?.getAudioTracks()[0]?.getSettings?.() ?? {};
  const recv = {};
  for (const [id, r] of Object.entries(m.recv)) {
    const neural = r.kind >= 8 && state.neural?.rates[r.rate]; // where its network runs
    recv[id] = { ...r, ...state.mine.streams?.[id], engine: neural ? { cpu: 'WebAssembly', gpu: 'WebGPU' }[neural.used] : undefined };
  }
  Object.assign(state.mine, {
    id: state.me, device: device(),
    ctxRate: state.ctx?.sampleRate,
    latencyMs: state.ctx ? Math.round(((state.ctx.baseLatency || 0) + (state.ctx.outputLatency || 0)) * 1000) : null,
    micRate: t.sampleRate, micChannels: t.channelCount,
    browserAec: t.echoCancellation, clean: state.clean, muted: state.muted,
    sendCodec: `${state.codec.name} ${state.codec.bps / 1000}`, sendKbps: m.sendKbps,
    encodeMs: m.encodeMs, cleanMs: m.cleanMs, rawLevel: m.rawLevel, micLevel: m.micLevel, recv,
  });
  for (const p of state.people.values()) tell(p, { type: 'diag', diag: state.mine });
}

const fmt = {
  n: (v, d = 0) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d)),
  db: (v) => (v == null ? '—' : `${(20 * Math.log10(v + 1e-6)).toFixed(0)} dB`),
};

/** Rows for one direction: [label, value, looks bad]. tx sends, rx receives; rs is rx's
 * numbers for tx's stream, link the connection between them. */
function direction(tx, rx, rs = {}, link = {}) {
  return [
    ['Sender device', tx.device],
    ['Audio rate (Hz)', tx.ctxRate && `${tx.ctxRate} (mic ${tx.micRate ?? '?'}, ${tx.micChannels ?? '?'} ch)`],
    ['Output latency', tx.latencyMs != null && `${tx.latencyMs} ms`],
    ['Cleanup', tx.clean && `${tx.clean}${tx.browserAec ? ' (browser AEC on)' : ''}${tx.muted ? ', muted' : ''}`],
    ['Mic level in → coded', tx.rawLevel != null && `${fmt.db(tx.rawLevel)} → ${fmt.db(tx.micLevel)}`],
    ['Codec sent', tx.sendCodec && `${tx.sendCodec} kbps (${fmt.n(tx.sendKbps, 1)})`],
    ['Encode, cleanup', tx.encodeMs != null && `${fmt.n(tx.encodeMs, 2)} / ${fmt.n(tx.cleanMs, 2)} ms`],
    ['Codec received', rs.kind && `${KIND_NAMES[rs.kind]} ${rs.bps / 1000} kbps (${fmt.n(rs.kbps, 1)})`],
    ['Codec delay', rs.delayMs != null && `${fmt.n(rs.delayMs + 20)} ms`],
    ['Round trip, route', link.route && `${link.rtt == null ? '' : `${fmt.n(link.rtt)} ms, `}${link.route}`],
    ['Lost / late packets', rs.lost != null && `${rs.lost} / ${rs.late}`, rs.lost > 50],
    ['Arrival jitter', rs.jitterMs != null && `${fmt.n(rs.jitterMs, 1)} ms`, rs.jitterMs > 20],
    ['Jitter buffer', rs.bufferMs != null && `${fmt.n(rs.bufferMs)} ms`],
    ['Dropouts / dropped', rs.underruns != null && `${rs.underruns} / ${fmt.n(rs.droppedMs)} ms`, rs.underruns > 20],
    ['Decode time', rs.decodeMs != null && `${fmt.n(rs.decodeMs, 2)} ms${rs.engine ? ` (${rs.engine})` : ''}`, rs.decodeMs > 10],
    ['Network skipped', rs.engine && `${rs.skipped} frames`, rs.skipped > 50],
    ['Receiver device', rx.device],
  ];
}

function showDiag() {
  const me = state.mine;
  // the other side's numbers arrive from the network: escape them
  const cell = (r) => `<td${r[2] ? ' class="bad"' : ''}>${escape(r[1] || '—')}</td>`;
  const others = state.loopback ? [{ id: SELF, name: 'yourself', diag: { ...me, id: SELF } }]
    : [...state.people.values()];
  $('diag').innerHTML = others.length
    ? others.map((p) => {
      const them = p.diag || {};
      const out = direction(me, them, (p.id === SELF ? me : them).recv?.[p.id === SELF ? SELF : state.me], p);
      const back = direction(them, me, me.recv?.[p.id], p);
      const rows = out.map((r, i) => `<tr><td>${r[0]}</td>${cell(r)}${cell(back[i])}</tr>`).join('');
      const name = escape(p.name);
      return `<table class="mono"><thead><tr><th></th><th>You → ${name}</th><th>${name} → you</th></tr></thead>
        <tbody>${rows}</tbody></table>`;
    }).join('')
    : '<p class="sub dim">Nobody else is in the call yet.</p>';
}

/** Problems people can't see on their own side: a microphone that only sends silence, and
 * everyone else getting nothing from you (they say so in their diagnostics). */
const SILENT = 1e-4; // -80 dBFS: no real microphone is this quiet, even in a silent room
const GRACE_MS = 4000;
function selfCheck(m) {
  const now = performance.now(), c = state.checks;
  const silent = !state.muted && m.rawLevel < SILENT;
  c.silentSince = silent ? c.silentSince || now : 0;
  const listeners = [...state.people.values()].filter((p) => p.connected && p.diag?.recv);
  const unheard = !state.muted && !state.loopback && listeners.length > 0
    && listeners.every((p) => !p.diag.recv[state.me]?.receiving);
  c.unheardSince = unheard ? c.unheardSince || now : 0;
  if (c.silentSince && now - c.silentSince > GRACE_MS) {
    warn('Your microphone sends only silence. Pick another microphone under Sound, or check the system’s input settings.');
  } else if (c.unheardSince && now - c.unheardSince > GRACE_MS) {
    warn('The others get no sound from you. Try Leave and Join again; the diagnostics below show each direction.');
  } else if (state.warning.startsWith('Your microphone sends') || state.warning.startsWith('The others get')) {
    warn('');
  }
  for (const p of state.people.values()) { // their sound doesn't reach you
    const r = state.mine.recv?.[p.id];
    const quiet = p.connected && p.diag && !p.diag.muted && !r?.receiving;
    p.quietSince = quiet ? p.quietSince || now : 0;
  }
}

// --------------------------------------------------------------------------------------
// Controls and readouts
// --------------------------------------------------------------------------------------
function buildPicker() {
  $('neural').hidden = !NEURAL_RATES.length;
  for (const group of ['neural', 'ours', 'ref']) {
    const row = $(`codecs-${group}`);
    for (const c of CODECS.filter((x) => x.group === group && (group !== 'neural' || NEURAL_RATES.includes(x.rate)))) {
      const b = document.createElement('button');
      b.className = 'codec';
      b.type = 'button';
      b.dataset.id = c.id;
      b.innerHTML = `<span>${c.short ?? c.name}</span><span class="mono">${c.bps / 1000} kbps · ${c.rate / 1000} kHz</span>`;
      b.onclick = () => pickCodec(c);
      row.append(b);
    }
  }
  markPicked();
}

function markPicked() {
  for (const b of document.querySelectorAll('.codec')) {
    b.setAttribute('aria-pressed', String(b.dataset.id === state.codec.id));
    b.dataset.loading = String(b.dataset.id === state.wanted.id && state.wanted !== state.codec);
  }
  const c = state.codec, pcm = pcmKbps(c.rate);
  $('send-codec').textContent = `${c.name}, ${c.bps / 1000} kbps, ${c.rate / 1000} kHz`;
  $('send-ratio').textContent = `${Math.round(pcm / (c.bps / 1000))}× smaller than ${pcm} kbps PCM`;
}

async function pickCodec(c) {
  state.wanted = c;
  if (isNeural(c) && state.started) {
    markPicked();
    download(c.rate).urgent = true;
    const ok = loadNeural(c.rate);
    showPick();
    for (const p of without(c.rate)) tell(p, { type: 'prepare', rate: c.rate });
    if (!(await ok)) {
      if (state.wanted === c) state.wanted = state.codec;
      markPicked();
      $('neural-note').textContent = 'The neural codec could not start in this browser.';
      return;
    }
    while (state.started && state.wanted === c && without(c.rate).length) { // answers arrive in onNeuralInfo
      showPick();
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    if (!state.started || state.wanted !== c) return;
  }
  setCodec(c);
}

function setCodec(c) {
  state.codec = c;
  markPicked();
  showPick();
  renderPeople();
  state.worker?.postMessage({ type: 'send-codec', kind: c.kind, bps: c.bps });
}

function meter(el, level) {
  const db = 20 * Math.log10(level + 1e-6);
  el.style.transform = `scaleX(${Math.max(0, Math.min(1, (db + 60) / 60))})`;
}

function showStats(m) {
  $('send-kbps').textContent = state.muted ? '0.0' : m.sendKbps.toFixed(1);
  pollRtt();
  collect(m);
  selfCheck(m);
  if ($('diag-box').open) showDiag();
  renderPeople();
}

async function join() {
  state.name = $('name').value.trim().slice(0, 40) || 'Guest';
  localStorage.setItem('call-name', state.name);
  $('join').disabled = true;
  // Safari starts audio only inside the click itself: create it before anything is awaited
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  ctx.resume();
  status('Asking for the microphone…');
  if (isNeural(state.codec)) state.codec = DEFAULT; // picked before joining: loads below
  try {
    [state.ice] = await Promise.all([iceServers(), startAudio(ctx)]);
  } catch (err) {
    ctx.close();
    $('join').disabled = false;
    status(`No microphone: ${err.message}`);
    return;
  }
  listMics();
  state.started = true;
  document.body.dataset.started = 'yes';
  renderPeople();
  connectSignaling();
  if (isNeural(state.wanted)) pickCodec(state.wanted);
  else if (!SAVE_DATA) NEURAL_RATES.forEach(loadNeural); // ready before anybody picks it
}

function leaveRoom() {
  if (state.ws) state.ws.closedByUs = true;
  state.ws?.close();
  state.ws = null;
  for (const id of [...state.people.keys()]) dropPerson(id);
}

function leave() {
  leaveRoom();
  warn('');
  state.speaker?.close();
  state.mic?.getTracks().forEach((t) => t.stop());
  state.ctx?.close();
  state.worker?.terminate();
  state.worker = null;
  state.neural?.worker.terminate();
  state.neural = null;
  state.started = false;
  document.body.dataset.started = 'no';
  $('join').disabled = false;
  status('You left the call. Join again to come back to the same room.');
}

function init() {
  roomFromUrl();
  buildPicker();
  $('name').value = localStorage.getItem('call-name') ?? '';
  $('join-form').onsubmit = (e) => (e.preventDefault(), join());
  $('leave').onclick = leave;
  $('mute').onclick = () => setMuted(!state.muted);
  for (const b of document.querySelectorAll('[data-action="new-call"]')) b.onclick = newCall;
  for (const b of document.querySelectorAll('[data-action="copy"]')) {
    b.onclick = async () => {
      const label = b.textContent;
      await navigator.clipboard.writeText($('link').value).catch(() => $('link').select());
      b.textContent = 'Copied';
      setTimeout(() => (b.textContent = label), 1500);
    };
  }
  for (const r of document.querySelectorAll('input[name="clean"]')) {
    r.onchange = (e) => e.target.checked && setClean(e.target.value);
  }
  $('loopback').onchange = (e) => setLoopback(e.target.checked);
  $('mic-device').onchange = async (e) => {
    state.micId = e.target.value;
    if (state.started) await replaceMic().catch((err) => warn(`Could not open that microphone: ${err.message}`));
  };
  navigator.mediaDevices?.addEventListener?.('devicechange', () => state.started && listMics());
  const sendPost = () => state.worker?.postMessage({ type: 'post', filter: $('post').checked, master: $('master').checked });
  $('post').onchange = sendPost;
  $('master').onchange = sendPost;
  $('diag-box').ontoggle = showDiag;
  window.addEventListener('popstate', () => location.reload());
  status('Enter your name and join. Then send the link to the people you want to talk to.');
}

// for the end-to-end test: window.call.state
window.call = { state };
init();
const ahead = () => !SAVE_DATA && NEURAL_RATES.forEach(download); // once the page itself is there
document.readyState === 'complete' ? ahead() : addEventListener('load', ahead);
