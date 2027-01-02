/**
 * The blog's Cloudflare Worker: serves the static site, plus the two small endpoints the
 * call page needs. Audio never passes through here; it goes peer to peer.
 *
 *   GET /call/ws?room=<id>&name=<name>
 *                            WebSocket: the browsers of a room swap their WebRTC offers,
 *                            answers and ICE candidates through it (signaling).
 *   GET /call/ice            ICE servers: Cloudflare's STUN, and TURN relays when the
 *                            TURN_KEY_ID and TURN_KEY_API_TOKEN secrets are set.
 *
 * Each room is one Durable Object, so all browsers of a room reach the same instance
 * wherever they are. It holds up to six people; every message names its recipient.
 *
 * Abuse limits: both endpoints answer only pages of this site (Origin check) and a
 * limited number of requests per visitor and minute (the LIMITER binding, when present).
 * A room relays only offers, answers and ICE candidates, and closes a socket that floods.
 */
import { DurableObject } from 'cloudflare:workers';

interface Env {
  ASSETS: Fetcher;
  LIMITER?: RateLimit; // wrangler.jsonc "ratelimits"; absent in some local setups
  TURN_KEY_ID?: string;
  TURN_KEY_API_TOKEN?: string;
}

const STUN = [{ urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] }];

/** Same headers as the static pages (public/_headers) for what the Worker answers itself. */
const HEADERS = {
  'Cache-Control': 'no-store',
  'X-Content-Type-Options': 'nosniff',
  'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
};

const refuse = (text: string, status: number) => new Response(text, { status, headers: HEADERS });

/** Only pages of this site may use the endpoints. Browsers send Origin on WebSocket
 * upgrades, and Sec-Fetch-Site on fetch() (same-origin GETs carry no Origin). This keeps
 * other sites' pages out; scripts can fake both, so the rate limit is the real guard. */
function sameOrigin(request: Request, url: URL): boolean {
  const origin = request.headers.get('Origin');
  if (origin !== null) return origin === url.origin;
  return request.headers.get('Sec-Fetch-Site') === 'same-origin';
}

/** True while this visitor (IP address) stays under the per-minute limit. */
async function allowed(env: Env, request: Request, what: string): Promise<boolean> {
  if (!env.LIMITER) return true;
  const ip = request.headers.get('CF-Connecting-IP') ?? 'unknown';
  return (await env.LIMITER.limit({ key: `${what}:${ip}` })).success;
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === '/call/ws' || url.pathname === '/call/ice') {
      if (!sameOrigin(request, url)) return refuse('forbidden', 403);
      if (!(await allowed(env, request, url.pathname))) return refuse('too many requests', 429);
    }
    if (url.pathname === '/call/ws') {
      const room = (url.searchParams.get('room') ?? '').toLowerCase();
      if (!/^[a-z0-9-]{4,40}$/.test(room)) return refuse('bad room', 400);
      if (request.headers.get('Upgrade') !== 'websocket') return refuse('expected a WebSocket', 426);
      const exports = (ctx as unknown as { exports: Record<string, DurableObjectNamespace> }).exports;
      return exports.Room.getByName(room).fetch(request);
    }
    if (url.pathname === '/call/ice') {
      return Response.json({ iceServers: await iceServers(env) }, { headers: HEADERS });
    }
    return env.ASSETS.fetch(request);
  },
};

/** STUN always; TURN (short-lived credentials, 4 hours) when a TURN key is configured. */
async function iceServers(env: Env): Promise<object[]> {
  if (!env.TURN_KEY_ID || !env.TURN_KEY_API_TOKEN) return STUN;
  const res = await fetch(
    `https://rtc.live.cloudflare.com/v1/turn/keys/${env.TURN_KEY_ID}/credentials/generate-ice-servers`,
    {
      method: 'POST',
      headers: { Authorization: `Bearer ${env.TURN_KEY_API_TOKEN}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ ttl: 4 * 3600 }),
    },
  );
  if (!res.ok) return STUN;
  const body = (await res.json()) as { iceServers: object[] | object };
  return [...STUN, ...[body.iceServers].flat()];
}

const MAX_PEOPLE = 6;
/** What one browser may send through a room: an SDP is a few kB, a call setup a few dozen
 * messages. A socket over MAX_MESSAGES in WINDOW_MS is closed. */
const MAX_MESSAGE = 16 * 1024;
const MAX_MESSAGES = 200;
const WINDOW_MS = 10_000;
/** Relayed packets on top: 50 a second and person, to five others, with room to spare. */
const MAX_PACKETS = 4000;

interface Person {
  id: string;
  name: string;
}

/** A message a browser may send to another one, with only the fields that type needs. */
function relayable(m: Record<string, unknown>): Record<string, unknown> | null {
  if (typeof m.to !== 'string') return null;
  if ((m.type === 'offer' || m.type === 'answer') && typeof m.sdp === 'string') {
    return { type: m.type, sdp: m.sdp };
  }
  if (m.type === 'candidate' && typeof m.candidate === 'object' && m.candidate !== null) {
    return { type: m.type, candidate: m.candidate };
  }
  return null;
}

/** A display name: printable, trimmed, at most 40 characters. */
function cleanName(raw: string | null): string {
  const name = (raw ?? '').replace(/[\u0000-\u001f\u007f<>]/g, '').trim().slice(0, 40);
  return name || 'Guest';
}

/**
 * One call. Joining gets you an id and the list of who is there; the others hear that
 * you joined, and each of them starts a WebRTC connection to you (so every pair has one
 * connection: a mesh). A message with `to` goes to that person only, stamped with `from`.
 */
export class Room extends DurableObject {
  private counts = new Map<WebSocket, { since: number; n: number; packets: number }>();

  /** False (and the socket closed) once it sends more than MAX_MESSAGES or MAX_PACKETS in WINDOW_MS. */
  private withinRate(ws: WebSocket, packet: boolean): boolean {
    const now = Date.now();
    let c = this.counts.get(ws);
    if (!c || now - c.since > WINDOW_MS) this.counts.set(ws, (c = { since: now, n: 0, packets: 0 }));
    if (packet ? ++c.packets <= MAX_PACKETS : ++c.n <= MAX_MESSAGES) return true;
    ws.close(4008, 'too many messages');
    this.leave(ws);
    return false;
  }

  async fetch(request: Request): Promise<Response> {
    const sockets = this.ctx.getWebSockets();
    if (sockets.length >= MAX_PEOPLE) { // say so, then hang up: the page can show why
      const pair = new WebSocketPair();
      pair[1].accept();
      pair[1].send(JSON.stringify({ type: 'full', max: MAX_PEOPLE }));
      pair[1].close(4000, 'room is full');
      return new Response(null, { status: 101, webSocket: pair[0] });
    }
    const me: Person = {
      id: crypto.randomUUID().slice(0, 8),
      name: cleanName(new URL(request.url).searchParams.get('name')),
    };
    const pair = new WebSocketPair();
    this.ctx.acceptWebSocket(pair[1]);
    pair[1].serializeAttachment(me);
    const people = sockets.map((ws) => ws.deserializeAttachment() as Person);
    pair[1].send(JSON.stringify({ type: 'welcome', you: me.id, people }));
    for (const ws of sockets) ws.send(JSON.stringify({ type: 'peer-joined', ...me }));
    return new Response(null, { status: 101, webSocket: pair[0] });
  }

  async webSocketMessage(ws: WebSocket, message: string | ArrayBuffer): Promise<void> {
    if (!this.withinRate(ws, typeof message !== 'string')) return;
    if (typeof message !== 'string') return this.relay(ws, message);
    if (message.length > MAX_MESSAGE) return;
    let m: Record<string, unknown>;
    try {
      m = JSON.parse(message);
    } catch {
      return;
    }
    const out = m && typeof m === 'object' ? relayable(m) : null;
    if (!out) return; // a page may not fake 'welcome', 'peer-joined' or 'peer-left'
    const me = ws.deserializeAttachment() as Person;
    for (const other of this.ctx.getWebSockets()) {
      if (other !== ws && (other.deserializeAttachment() as Person).id === m.to) {
        other.send(JSON.stringify({ ...out, from: me.id }));
      }
    }
  }

  /** Two people without a direct connection: bytes that start with the 8-letter id of the
   * receiver go to them with the sender's id in its place. Nothing is kept. */
  private relay(ws: WebSocket, message: ArrayBuffer): void {
    if (message.byteLength < 9 || message.byteLength > MAX_MESSAGE) return;
    const head = new Uint8Array(message, 0, 8);
    const to = new TextDecoder().decode(head);
    const me = ws.deserializeAttachment() as Person;
    for (const other of this.ctx.getWebSockets()) {
      if (other !== ws && (other.deserializeAttachment() as Person).id === to) {
        new TextEncoder().encodeInto(me.id, head);
        other.send(message);
        return;
      }
    }
  }

  async webSocketClose(ws: WebSocket): Promise<void> {
    this.leave(ws);
  }

  async webSocketError(ws: WebSocket): Promise<void> {
    this.leave(ws);
  }

  private leave(ws: WebSocket): void {
    this.counts.delete(ws);
    const me = ws.deserializeAttachment() as Person & { left?: boolean };
    if (me.left) return; // closed for flooding, then the close event: say it once
    try {
      ws.serializeAttachment({ ...me, left: true });
    } catch {} // already closed: nothing else will call leave() for it
    this.broadcast(ws, { type: 'peer-left', id: me.id });
  }

  private broadcast(from: WebSocket, m: object): void {
    for (const other of this.ctx.getWebSockets()) {
      if (other !== from) other.send(JSON.stringify(m));
    }
  }
}
