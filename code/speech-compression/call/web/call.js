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
  { id: 'pulses-8', kind: 'pulses', bps: 8000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'pulses-12', kind: 'pulses', bps: 12000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'pulses-16', kind: 'pulses', bps: 16000, name: 'MDCT-LPC', group: 'ours' },
  { id: 'wax-48', kind: 'wax', bps: 48000, name: 'WAX', group: 'ours' },
  { id: 'mulaw', kind: 'mulaw', bps: 128000, name: 'μ-law PCM', group: 'ours' },
  { id: 'opus-8', kind: 'opus', bps: 8000, name: 'Opus', group: 'ref' },
  { id: 'opus-12', kind: 'opus', bps: 12000, name: 'Opus', group: 'ref' },
  { id: 'opus-16', kind: 'opus', bps: 16000, name: 'Opus', group: 'ref' },
  { id: 'opus-24', kind: 'opus', bps: 24000, name: 'Opus', group: 'ref' },
];
const KIND_NAMES = { 1: 'μ-law PCM', 2: 'WAX', 3: 'MDCT-LPC', 4: 'Opus' };
const PCM_KBPS = 256; // 16 kHz x 16 bits
const BASE = '/call/';

const $ = (id) => document.getElementById(id);
const state = {
  room: '', codec: CODECS[1], ws: null, pc: null, dc: null, worker: null, ctx: null,
  started: false, loopback: false, rtt: 0, echoCancel: true, speaker: null,
};

// --------------------------------------------------------------------------------------
// Room and link
// --------------------------------------------------------------------------------------
function roomFromUrl() {
  const url = new URL(location.href);
  let room = url.searchParams.get('room');
  if (!room || !/^[a-z0-9-]{4,40}$/.test(room)) {
    const words = crypto.getRandomValues(new Uint32Array(2));
    room = Array.from(words, (v) => v.toString(36)).join('-').slice(0, 13);
    url.searchParams.set('room', room);
    history.replaceState(null, '', url);
  }
  return room;
}

function status(text, live = false) {
  $('status').textContent = text;
  $('status-dot').dataset.live = live ? 'on' : 'off';
}

// --------------------------------------------------------------------------------------
// Audio: microphone -> capture worklet -> worker -> playback worklet -> speakers
// --------------------------------------------------------------------------------------
async function startAudio() {
  const mic = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.resume();
  await ctx.audioWorklet.addModule(`${BASE}audio-worklet.js`);
  const capture = new AudioWorkletNode(ctx, 'capture', { numberOfOutputs: 0 });
  const playback = new AudioWorkletNode(ctx, 'playback', {
    numberOfInputs: 0, outputChannelCount: [1], processorOptions: { targetMs: 60 },
  });
  ctx.createMediaStreamSource(mic).connect(capture);

  const toWorker = new MessageChannel(), fromWorker = new MessageChannel();
  capture.port.postMessage({ port: toWorker.port1 }, [toWorker.port1]);
  playback.port.postMessage({ port: fromWorker.port2 }, [fromWorker.port2]);
  playback.port.onmessage = (e) => {
    $('buffer').textContent = `${Math.round(e.data.bufferMs)} ms`;
  };

  const worker = new Worker(`${BASE}codec-worker.js`);
  const wasm = await (await fetch(`${BASE}codecs.wasm`)).arrayBuffer();
  await new Promise((resolve) => {
    worker.onmessage = (e) => e.data.type === 'ready' && resolve();
    worker.postMessage(
      {
        type: 'init', wasm, ctxRate: ctx.sampleRate, capture: toWorker.port2,
        playback: fromWorker.port1, kind: state.codec.kind, bps: state.codec.bps,
      },
      [wasm, toWorker.port2, fromWorker.port1],
    );
  });
  worker.onmessage = onWorker;
  Object.assign(state, { ctx, worker, mic, playback });
  await routeSpeaker();
}

/** Plays the decoded speech. Chrome's echo canceller only hears audio that WebRTC plays,
 * so with echo cancellation on the speech goes through a local WebRTC loopback (Opus at
 * 510 kbps, transparent) into an <audio> element; off, straight to the speakers. */
async function routeSpeaker() {
  const { ctx, playback } = state;
  playback.disconnect();
  state.speaker?.close();
  state.speaker = null;
  $('speaker').srcObject = null;
  if (!state.echoCancel) {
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
    dc.binaryType = 'arraybuffer';
    dc.onmessage = (e) => !state.loopback && state.worker.postMessage({ type: 'packet', data: e.data }, [e.data]);
    state.dc = dc;
  };
  if (offerer) {
    useChannel(pc.createDataChannel('audio', { ordered: false, maxRetransmits: 0 }));
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    signal({ type: 'offer', sdp: offer.sdp });
  } else {
    pc.ondatachannel = (e) => useChannel(e.channel);
  }
}

function closePeer() {
  state.dc?.close();
  state.pc?.close();
  state.dc = null, state.pc = null;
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

function hangUp() {
  if (state.ws) state.ws.closedByUs = true;
  state.ws?.close();
  closePeer();
  state.speaker?.close();
  state.mic?.getTracks().forEach((t) => t.stop());
  state.ctx?.close();
  state.worker?.terminate();
  document.body.dataset.started = 'no';
  $('start').disabled = false;
  status('Call ended. Start again to rejoin the same room.');
}

function init() {
  state.room = roomFromUrl();
  $('link').value = location.href;
  buildPicker();
  $('start').onclick = start;
  $('hangup').onclick = hangUp;
  $('copy').onclick = async () => {
    await navigator.clipboard.writeText(location.href).catch(() => $('link').select());
    $('copy').textContent = 'Copied';
    setTimeout(() => ($('copy').textContent = 'Copy link'), 1500);
  };
  $('loopback').onchange = (e) => (state.loopback = e.target.checked);
  $('post').onchange = (e) => state.worker?.postMessage({ type: 'post', enabled: e.target.checked });
  $('echo').onchange = async (e) => {
    state.echoCancel = e.target.checked;
    if (state.started) await routeSpeaker();
  };
  status('Press Start, then send the link to the person you want to talk to.');
}

// for the end-to-end test: window.call.state
window.call = { state };
init();
