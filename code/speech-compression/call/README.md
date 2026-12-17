# Call through our codecs: code

A peer-to-peer voice call in the browser that runs the speech codecs of the write-up:
open [solodskikh.dev/call](https://solodskikh.dev/call/), send the link, talk, and switch
codecs during the call.

The codecs are the PyTorch reference (`codecflow`) rewritten in C, compiled to
WebAssembly with Emscripten, and run in a Web Worker. WebRTC cannot carry a codec it does
not know, so the packets go over an unordered, unreliable `RTCDataChannel` (a late packet
is dropped, as in RTP). A small Cloudflare Worker with one Durable Object per room relays
the WebRTC offer, answer and ICE candidates; the audio itself never touches a server.

```
mic → capture worklet → codec worker: resample to 16 kHz, encode ─┐
                                                                  │ data channel, peer to peer
speakers ← playback worklet (jitter buffer) ← codec worker: decode,┘
           post-filter + mastering, resample
```

| Path | What it is |
|---|---|
| `codec/pulses.c` | MDCT-domain LPC with sparse pulses, 8/12/16 kbps (`PulseLPC`) |
| `codec/wax.c` | WAX: wavelet bands with adaptive bits, 48 kbps (`Wavelet` + `AdaptiveDelta`) |
| `codec/mulaw.c` | μ-law PCM, 8 bits per sample (`MuLaw`) |
| `codec/opus.c` | libopus, the reference |
| `codec/post.c` | AMR-style post-filter and mastering v4, streaming (`postprocess`, `master`) |
| `codec/lpc.c`, `fft.c`, `bits.c`, `resample.c` | LPC and LSFs, MDCT via DCT-IV, bit packing and the combinatorial position code, resampling |
| `codec/tables.c` | trained LSF codebooks and post-filter tables, written by `tools/export_tables.py` |
| `codec/api.c` | what the WebAssembly module exports |
| `web/` | the page's scripts (`call.js`, `codec-worker.js`, `audio-worklet.js`) and `codecs.wasm` |
| `signaling/worker.ts` | the Cloudflare Worker: `/call/ws` (signaling) and `/call/ice` (STUN/TURN) |
| `tools/parity.py` | C against PyTorch on the write-up's clips |
| `tools/wasm_check.mjs` | WebAssembly against the native build |

The page itself is `src/pages/call.astro`; `npm run build` copies `web/` to `/call/`.

## Build

```bash
./build.sh                 # build/codec_cli (native) and web/codecs.wasm (needs emcc)
```

## Same numbers as the PyTorch code

```bash
python tools/parity.py ..                      # needs codecflow importable
node tools/wasm_check.mjs clip.f32 3 12000     # 1 μ-law, 2 WAX, 3 MDCT-LPC, 4 Opus
```

On the four clips of the write-up, the C codecs give the PyTorch output to float32
rounding (SNR 152 dB) for μ-law, MDCT-LPC at 8, 12 and 16 kbps, and WAX (WAX away from the
clip's first and last few milliseconds, with the noise in empty bands switched off: the
C code draws its own noise). The WebAssembly build gives the native build's output bit
for bit. The streaming post-filter matches `postprocess` to 102 dB. Mastering works on
running levels instead of the whole clip's RMS, so it is close but not equal: PESQ 2.084
against 2.091 offline at 12 kbps.

The MDCT-LPC encoder takes about 1.3 ms per 20 ms frame in WebAssembly on a laptop CPU;
the MDCT runs as a fold and a DCT-IV through a mixed-radix FFT, and each pulse adds one
row to a Cholesky factor instead of a new least-squares solve.

## Delay

MDCT-LPC: 20 ms frame + 20 ms MDCT overlap; the post-filter adds 20 ms and mastering
about 140 ms (its 64 ms frames and look-ahead). WAX: 20 ms frame + 40 ms for the wavelet
tree's look-ahead. The jitter buffer holds 60 ms. Turning post-processing off brings
MDCT-LPC to about the delay of a phone call.

## TURN

Most calls connect directly. When a network between the two sides blocks that (some
mobile carriers, strict firewalls), a TURN relay is needed: create a TURN key in the
Cloudflare dashboard (Realtime → TURN) and set the Worker secrets `TURN_KEY_ID` and
`TURN_KEY_API_TOKEN`. The first 1,000 GB a month are free; a 16 kbps call uses about
7 MB an hour.
