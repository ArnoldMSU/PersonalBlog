// The call page: microphone and speakers, the WebRTC connection, and the controls.
//
// WebRTC cannot carry a codec it does not know, so the audio does not use its audio
// tracks. Each side encodes its microphone with the chosen codec (codec-worker.js) and
// sends the packets over an unordered, unreliable RTCDataChannel (like RTP: a late packet
// is dropped, not resent). The other side decodes them and plays them out. Each side
// picks the codec it sends with, and can change it during the call.
//
// The two browsers find each other through /call/ws (signaling/worker.ts): it relays the offer,
// the answer and the ICE candidates of the room in the page's address.

const CODECS = [
  { id: 'bins-8', kind: 'bins', bps: 8000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'bins-12', kind: 'bins', bps: 12000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'bins-16', kind: 'bins', bps: 16000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'pulses-8', kind: 'pulses', bps: 8000, name: 'MDCT-LPC pulses', group: 'ours' },
  { id: 'pulses-12', kind: 'pulses', bps: 12000, name: 'MDCT-LPC pulses', group: 'ours' },
  { id: 'pulses-16', kind: 'pulses', bps: 16000, name: 'MDCT-LPC pulses', group: 'ours' },
  { id: 'wax-48', kind: 'wax', bps: 48000, name: 'WAX', group: 'ours' },
  { id: 'mulaw', kind: 'mulaw', bps: 128000, name: 'μ-law PCM', group: 'ours' },
  { id: 'opus-8', kind: 'opus', bps: 8000, name: 'Opus', group: 'ref' },
  { id: 'opus-12', kind: 'opus', bps: 12000, name: 'Opus', group: 'ref' },
  { id: 'opus-16', kind: 'opus', bps: 16000, name: 'Opus', group: 'ref' },
  { id: 'opus-24', kind: 'opus', bps: 24000, name: 'Opus', group: 'ref' },
];
const KIND_NAMES = { 1: 'μ-law PCM', 2: 'WAX', 3: 'MDCT-LPC pulses', 4: 'Opus', 5: 'MDCT-LPC' };
const PCM_KBPS = 256; // 16 kHz x 16 bits
const BASE = '/call/';

const $ = (id) => document.getElementById(id);
const state = {
  // default codec: MDCT-LPC (ear-shaped bins) at 12 kbps
  room: '', codec: CODECS[1], ws: null, pc: null, dc: null, info: null, worker: null, ctx: null,
  started: false, loopback: false, rtt: 0, clean: 'ours', speaker: null, source: null,
  mine: {}, theirs: null, // diagnostics of this side and the other side
};

// How the microphone is cleaned before the codec (see codec/aec.h):
//   ours:       our echo canceller (reference: exactly what our speakers play), then noise
//               suppression; the browser's own processing is off
//   headphones: no echo to cancel; noise suppression only
//   browser:    the browser's echo canceller, noise suppression and gain control
const CLEAN_ECHO = 1, CLEAN_NOISE = 2, CLEAN_LEVEL = 4;
// (CLEAN_LEVEL, speexdsp's gain control, is left off: it lifts leftover echo in pauses, and the
// receiver's mastering already evens out the level)
const CLEAN_FLAGS = { ours: CLEAN_ECHO | CLEAN_NOISE, headphones: CLEAN_NOISE, browser: 0 };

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
  status(state.started ? 'New call. Send the new link…' : 'New call. Press Start, then send the new link.');
}

function status(text, live = false) {
  $('status').textContent = text;
  $('status-dot').dataset.live = live ? 'on' : 'off';
}

// --------------------------------------------------------------------------------------
// Audio: microphone -> capture worklet -> worker -> playback worklet -> speakers
// --------------------------------------------------------------------------------------
async function getMic(mode) {
  const browser = mode === 'browser';
  return navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: browser, noiseSuppression: browser, autoGainControl: browser, channelCount: 1 },
  });
}

async function startAudio() {
  const mic = await getMic(state.clean);
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.resume();
  await ctx.audioWorklet.addModule(`${BASE}audio-worklet.js`);
  // one node for the microphone and the speakers, so the echo canceller gets them in step
  const duplex = new AudioWorkletNode(ctx, 'duplex', {
    numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], processorOptions: { targetMs: 60 },
  });
  const source = ctx.createMediaStreamSource(mic);
  source.connect(duplex);

  const channel = new MessageChannel();
  duplex.port.postMessage({ port: channel.port1 }, [channel.port1]);
  duplex.port.onmessage = (e) => {
    Object.assign(state.mine, e.data);
    $('buffer').textContent = `${Math.round(e.data.bufferMs)} ms`;
  };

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
  Object.assign(state, { ctx, worker, mic, playback: duplex, source });
  await routeSpeaker();
}

/** Switches the microphone cleanup; the browser's own processing needs a new microphone stream. */
async function setClean(mode) {
  const was = state.clean;
  state.clean = mode;
  if (!state.started) return;
  if ((was === 'browser') !== (mode === 'browser')) {
    const mic = await getMic(mode);
    state.source.disconnect();
    state.mic.getTracks().forEach((t) => t.stop());
    state.source = state.ctx.createMediaStreamSource(mic);
    state.source.connect(state.playback);
    state.mic = mic;
  }
  state.worker.postMessage({ type: 'clean', flags: CLEAN_FLAGS[mode] });
  await routeSpeaker();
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
    if (state.loopback) state.worker.postMessage({ type: 'packet', data: m.data }, [m.data]);
    else if (state.dc?.readyState === 'open') state.dc.send(m.data);
  } else if (m.type === 'stats') {
    showStats(m);
  }
}

// --------------------------------------------------------------------------------------
// Diagnostics: each side sends its own numbers over a second (reliable) data channel, so
// both sides see both directions.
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
  Object.assign(state.mine, {
    device: device(),
    ctxRate: state.ctx?.sampleRate,
    latencyMs: state.ctx ? Math.round(((state.ctx.baseLatency || 0) + (state.ctx.outputLatency || 0)) * 1000) : null,
    micRate: t.sampleRate, micChannels: t.channelCount,
    browserAec: t.echoCancellation, clean: state.clean,
    sendCodec: `${state.codec.name} ${state.codec.bps / 1000}`, sendKbps: m.sendKbps,
    encodeMs: m.encodeMs, cleanMs: m.cleanMs, rawLevel: m.rawLevel, micLevel: m.micLevel,
    recvCodec: m.receiving ? `${KIND_NAMES[m.recvKind]} ${m.recvBps / 1000}` : null,
    recvKbps: m.recvKbps, lost: m.lost, late: m.late, jitterMs: m.jitterMs, decodeMs: m.decodeMs,
    outLevel: m.outLevel,
  });
  if (state.info?.readyState === 'open') state.info.send(JSON.stringify({ type: 'diag', diag: state.mine }));
  showDiag();
}

const fmt = {
  n: (v, d = 0) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d)),
  db: (v) => (v == null ? '—' : `${(20 * Math.log10(v + 1e-6)).toFixed(0)} dB`),
};

/** Rows: [label, value on the sending side, value on the receiving side] per direction. */
function showDiag() {
  const me = state.mine, them = state.theirs || {};
  const dir = (tx, rx) => [
    ['Sender device', tx.device],
    ['Audio rate (Hz)', tx.ctxRate && `${tx.ctxRate} (mic ${tx.micRate ?? '?'}, ${tx.micChannels ?? '?'} ch)`],
    ['Output latency', tx.latencyMs != null && `${tx.latencyMs} ms`],
    ['Cleanup', tx.clean && `${tx.clean}${tx.browserAec ? ' (browser AEC on)' : ''}`],
    ['Mic level in → coded', tx.rawLevel != null && `${fmt.db(tx.rawLevel)} → ${fmt.db(tx.micLevel)}`],
    ['Codec sent', tx.sendCodec && `${tx.sendCodec} kbps (${fmt.n(tx.sendKbps, 1)})`],
    ['Encode, cleanup', tx.encodeMs != null && `${fmt.n(tx.encodeMs, 2)} / ${fmt.n(tx.cleanMs, 2)} ms`],
    ['Codec received', rx.recvCodec && `${rx.recvCodec} kbps (${fmt.n(rx.recvKbps, 1)})`],
    ['Lost / late packets', rx.lost != null && `${rx.lost} / ${rx.late}`, rx.lost > 50],
    ['Arrival jitter', rx.jitterMs != null && `${fmt.n(rx.jitterMs, 1)} ms`, rx.jitterMs > 20],
    ['Jitter buffer', rx.bufferMs != null && `${fmt.n(rx.bufferMs)} ms`],
    ['Dropouts / dropped', rx.underruns != null && `${rx.underruns} / ${fmt.n(rx.droppedMs)} ms`, rx.underruns > 20],
    ['Decode time', rx.decodeMs != null && `${fmt.n(rx.decodeMs, 2)} ms`, rx.decodeMs > 10],
    ['Receiver device', rx.device],
  ];
  const a = dir(me, them), b = dir(them, me);
  // the other side's numbers arrive from the network: escape them
  const esc = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const cell = (r) => `<td${r[2] ? ' class="bad"' : ''}>${esc(r[1] || '—')}</td>`;
  $('diag').innerHTML = a.map((r, i) => `<tr><td>${r[0]}</td>${cell(r)}${cell(b[i])}</tr>`).join('');
}

// --------------------------------------------------------------------------------------
// Signaling and the peer connection
// --------------------------------------------------------------------------------------
async function iceServers() {
  try {
    return (await (await fetch('/call/ice')).json()).iceServers;
  } catch {
    return [{ urls: 'stun:stun.cloudflare.com:3478' }];
  }
}

function connectSignaling() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/call/ws?room=${state.room}`);
  state.ws = ws;
  ws.onmessage = async (e) => {
    const m = JSON.parse(e.data);
    if (m.type === 'welcome') {
      status(m.others ? 'Connecting to the other side…' : 'Waiting for the other side to open the link…');
    } else if (m.type === 'peer-joined') {
      await openPeer(true);
    } else if (m.type === 'peer-left') {
      closePeer();
      status('The other side left. Waiting for them to come back…');
    } else if (m.type === 'offer') {
      await openPeer(false);
      await state.pc.setRemoteDescription({ type: 'offer', sdp: m.sdp });
      const answer = await state.pc.createAnswer();
      await state.pc.setLocalDescription(answer);
      signal({ type: 'answer', sdp: answer.sdp });
    } else if (m.type === 'answer') {
      await state.pc.setRemoteDescription({ type: 'answer', sdp: m.sdp });
    } else if (m.type === 'candidate' && state.pc) {
      await state.pc.addIceCandidate(m.candidate).catch(() => {});
    }
  };
  ws.onclose = (e) => {
    if (!ws.closedByUs && state.ws === ws) setTimeout(connectSignaling, 2000);
  };
  ws.onerror = () => status('Could not reach the signaling server. Retrying…');
}

function signal(m) {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(m));
}

async function openPeer(offerer) {
  closePeer();
  const pc = new RTCPeerConnection({ iceServers: await iceServers() });
  state.pc = pc;
  pc.onicecandidate = (e) => e.candidate && signal({ type: 'candidate', candidate: e.candidate });
  pc.onconnectionstatechange = () => {
    const s = pc.connectionState;
    if (s === 'connected') status('Connected. Talk!', true);
    else if (s === 'failed') status('Could not connect: a network between you blocks direct calls (a TURN relay would fix this).');
    else if (s === 'disconnected') status('Connection lost. Reconnecting…');
  };
  const useChannel = (dc) => {
    if (dc.label === 'info') {
      dc.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.type === 'diag') state.theirs = m.diag;
      };
      state.info = dc;
      return;
    }
    dc.binaryType = 'arraybuffer';
    dc.onmessage = (e) => !state.loopback && state.worker.postMessage({ type: 'packet', data: e.data }, [e.data]);
    state.dc = dc;
  };
  if (offerer) {
    useChannel(pc.createDataChannel('audio', { ordered: false, maxRetransmits: 0 }));
    useChannel(pc.createDataChannel('info'));
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    signal({ type: 'offer', sdp: offer.sdp });
  } else {
    pc.ondatachannel = (e) => useChannel(e.channel);
  }
}

function closePeer() {
  state.dc?.close();
  state.info?.close();
  state.pc?.close();
  state.dc = null, state.info = null, state.pc = null, state.theirs = null;
}

async function pollRtt() {
  if (!state.pc) return;
  const stats = await state.pc.getStats();
  stats.forEach((r) => {
    if (r.type === 'candidate-pair' && r.nominated && r.currentRoundTripTime != null) {
      state.rtt = r.currentRoundTripTime * 1000;
      const local = stats.get(r.localCandidateId), remote = stats.get(r.remoteCandidateId);
      const relay = local?.candidateType === 'relay' || remote?.candidateType === 'relay';
      $('route').textContent = relay ? 'through a TURN relay' : 'direct, peer to peer';
    }
  });
}

// --------------------------------------------------------------------------------------
// Controls and readouts
// --------------------------------------------------------------------------------------
function buildPicker() {
  for (const group of ['ours', 'ref']) {
    const row = $(`codecs-${group}`);
    for (const c of CODECS.filter((x) => x.group === group)) {
      const b = document.createElement('button');
      b.className = 'codec';
      b.type = 'button';
      b.dataset.id = c.id;
      b.innerHTML = `<span>${c.name}</span><span class="mono">${c.bps / 1000} kbps</span>`;
      b.onclick = () => pickCodec(c);
      row.append(b);
    }
  }
  markPicked();
}

function markPicked() {
  for (const b of document.querySelectorAll('.codec')) {
    b.setAttribute('aria-pressed', String(b.dataset.id === state.codec.id));
  }
  $('send-codec').textContent = `${state.codec.name}, ${state.codec.bps / 1000} kbps`;
  $('send-ratio').textContent = `${Math.round(PCM_KBPS / (state.codec.bps / 1000))}× smaller than 256 kbps PCM`;
}

function pickCodec(c) {
  state.codec = c;
  markPicked();
  state.worker?.postMessage({ type: 'send-codec', kind: c.kind, bps: c.bps });
}

function meter(el, level) {
  const db = 20 * Math.log10(level + 1e-6);
  el.style.transform = `scaleX(${Math.max(0, Math.min(1, (db + 60) / 60))})`;
}

function showStats(m) {
  $('send-kbps').textContent = m.sendKbps.toFixed(1);
  meter($('mic-meter'), m.micLevel);
  meter($('out-meter'), m.outLevel);
  if (m.receiving) {
    $('recv-codec').textContent = `${KIND_NAMES[m.recvKind]}, ${m.recvBps / 1000} kbps`;
    $('recv-kbps').textContent = m.recvKbps.toFixed(1);
    $('lost').textContent = String(m.lost);
    $('delay').textContent = `${Math.round(m.recvDelay + 20)} ms`;
    $('rtt').textContent = state.loopback ? '—' : `${Math.round(state.rtt)} ms`;
  }
  pollRtt();
  collect(m);
}

async function start() {
  $('start').disabled = true;
  status('Asking for the microphone…');
  try {
    await startAudio();
  } catch (err) {
    $('start').disabled = false;
    status(`No microphone: ${err.message}`);
    return;
  }
  state.started = true;
  document.body.dataset.started = 'yes';
  connectSignaling();
}

function leaveRoom() {
  if (state.ws) state.ws.closedByUs = true;
  state.ws?.close();
  state.ws = null;
  closePeer();
}

function hangUp() {
  leaveRoom();
  state.speaker?.close();
  state.mic?.getTracks().forEach((t) => t.stop());
  state.ctx?.close();
  state.worker?.terminate();
  state.started = false;
  document.body.dataset.started = 'no';
  $('start').disabled = false;
  status('Call ended. Start again to rejoin the same room.');
}

function init() {
  roomFromUrl();
  buildPicker();
  $('new-call').onclick = newCall;
  for (const r of document.querySelectorAll('input[name="clean"]')) {
    r.onchange = (e) => e.target.checked && setClean(e.target.value);
  }
  window.addEventListener('popstate', () => location.reload());
  $('start').onclick = start;
  $('hangup').onclick = hangUp;
  $('copy').onclick = async () => {
    await navigator.clipboard.writeText($('link').value).catch(() => $('link').select());
    $('copy').textContent = 'Copied';
    setTimeout(() => ($('copy').textContent = 'Copy link'), 1500);
  };
  $('loopback').onchange = (e) => (state.loopback = e.target.checked);
  $('post').onchange = (e) => state.worker?.postMessage({ type: 'post', enabled: e.target.checked });
  status('Press Start, then send the link to the person you want to talk to.');
}

// for the end-to-end test: window.call.state
window.call = { state };
init();
