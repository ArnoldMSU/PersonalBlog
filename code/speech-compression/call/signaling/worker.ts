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
 */
import { DurableObject } from 'cloudflare:workers';

interface Env {
  ASSETS: Fetcher;
  TURN_KEY_ID?: string;
  TURN_KEY_API_TOKEN?: string;
}

const STUN = [{ urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] }];

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === '/call/ws') {
      const room = (url.searchParams.get('room') ?? '').toLowerCase();
      if (!/^[a-z0-9-]{4,40}$/.test(room)) return new Response('bad room', { status: 400 });
      if (request.headers.get('Upgrade') !== 'websocket') {
        return new Response('expected a WebSocket', { status: 426 });
      }
      const exports = (ctx as unknown as { exports: Record<string, DurableObjectNamespace> }).exports;
      return exports.Room.getByName(room).fetch(request);
    }
    if (url.pathname === '/call/ice') return Response.json({ iceServers: await iceServers(env) });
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

interface Person {
  id: string;
  name: string;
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
    if (typeof message !== 'string' || message.length > 64 * 1024) return;
    let m: { to?: string };
    try {
      m = JSON.parse(message);
    } catch {
      return;
    }
    const me = ws.deserializeAttachment() as Person;
    for (const other of this.ctx.getWebSockets()) {
      if ((other.deserializeAttachment() as Person).id === m.to) {
        other.send(JSON.stringify({ ...m, from: me.id }));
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
    const me = ws.deserializeAttachment() as Person;
    this.broadcast(ws, { type: 'peer-left', id: me.id });
  }

  private broadcast(from: WebSocket, m: object): void {
    for (const other of this.ctx.getWebSockets()) {
      if (other !== from) other.send(JSON.stringify(m));
    }
  }
}
