/**
 * The blog's Cloudflare Worker: serves the static site, plus the two small endpoints the
 * call page needs. Audio never passes through here; it goes peer to peer.
 *
 *   GET /call/ws?room=<id>   WebSocket: the two browsers of a room swap their WebRTC
 *                            offer, answer and ICE candidates through it (signaling).
 *   GET /call/ice            ICE servers: Cloudflare's STUN, and TURN relays when the
 *                            TURN_KEY_ID and TURN_KEY_API_TOKEN secrets are set.
 *
 * Each room is one Durable Object, so both browsers reach the same instance wherever
 * they are. It holds at most two sockets and forwards every message to the other one.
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

/** One call: up to two WebSockets; whatever one sends, the other gets. */
export class Room extends DurableObject {
  async fetch(request: Request): Promise<Response> {
    const peers = this.ctx.getWebSockets();
    if (peers.length >= 2) return new Response('room is full', { status: 409 });
    const pair = new WebSocketPair();
    this.ctx.acceptWebSocket(pair[1]);
    pair[1].send(JSON.stringify({ type: 'welcome', others: peers.length }));
    for (const ws of peers) ws.send(JSON.stringify({ type: 'peer-joined' }));
    return new Response(null, { status: 101, webSocket: pair[0] });
  }

  async webSocketMessage(ws: WebSocket, message: string | ArrayBuffer): Promise<void> {
    if (typeof message !== 'string' || message.length > 64 * 1024) return;
    for (const other of this.ctx.getWebSockets()) if (other !== ws) other.send(message);
  }

  async webSocketClose(ws: WebSocket): Promise<void> {
    for (const other of this.ctx.getWebSockets()) {
      if (other !== ws) other.send(JSON.stringify({ type: 'peer-left' }));
    }
  }
}
