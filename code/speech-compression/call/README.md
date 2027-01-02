# Call through our codecs: code

A peer-to-peer voice call in the browser, for up to six people, that runs the speech
codecs of the write-up: open [solodskikh.dev/call](https://solodskikh.dev/call/), enter
your name, send the link, talk, and switch codecs during the call.

The codecs are the PyTorch reference (`codecflow`) rewritten in C, compiled to
WebAssembly with Emscripten, and run in a Web Worker. WebRTC cannot carry a codec it does
not know, so the packets go over an unordered, unreliable `RTCDataChannel` (a late packet
is dropped, as in RTP). Every pair of people has its own connection (a mesh): each person
encodes once and sends the same packets to everyone; each receiver runs one decoder per
person and mixes them in the audio worklet, so the echo canceller hears the whole mix.
A small Cloudflare Worker with one Durable Object per room says who is in the room and
relays the WebRTC offers, answers and ICE candidates. The audio goes from browser to browser;
where two networks don't allow that, its packets go through the same Worker's WebSocket.

```
mic ──────┐                 codec worker: resample to 16 kHz, echo canceller
          ├─ audio worklet ─►  (reference = what the speakers played), noise ─────┐
speakers ◄┘  (one node)        suppression, encode                               │ data channel,
     mix ◄ jitter buffer ◄── codec worker: decode, post-filter + mastering, ◄───┘ peer to peer
           (one per person)    resample (one decoder per person)
```

The microphone is cleaned before the codec sees it. One audio worklet node both plays the
decoded speech and records the microphone, so every block of microphone samples comes
with exactly what the speakers played at the same time. The echo canceller (speexdsp's
MDF adaptive filter, 300 ms tail) learns the path from speakers to microphone and
subtracts it; its preprocessor then removes what is left of the echo and steady noise.
The browser's own echo cancellation is switched off in this mode; it can be picked
instead on the page.

Before anyone talks, the page checks the send path. Every input channel is averaged (some
microphones put the voice on the second channel and leave the first silent), and you can
pick another microphone under Sound. If your microphone sends only silence, or the others
report that nothing arrives from you, the page says so in a red box, and a tile whose
person sends no sound shows "no sound arriving". ICE candidates that arrive before the
offer are kept until the connection can take them.

The page has a diagnostics panel: each person sends their numbers (device, sample rates,
codec, encode time, loss, jitter, dropouts) over a second data channel, so everyone sees
both directions of every pair.

| Path | What it is |
|---|---|
| `codec/pulses.c` | MDCT-domain LPC with sparse pulses, 8/12/16 kbps (`PulseLPC`). Version 2 compands the flattened spectrum (power 0.7) before the pulse search, places pulses on the MDCT bins directly and weights the error by the Bark scale. It also runs at 24 kHz (12/16/24 kbps, order-16 LPC); 24 kHz at 16 kbps is the call's default |
| `codec/bins.c` | MDCT-domain LPC, bins with ear-shaped bits and μ-law steps, 8/12/16 kbps (`DCTLPC` with `compand`, `bark`, `mask`); built in, not offered on the page |
| `codec/envelope.c` | the LPC envelope both MDCT-LPC coders send (LSF split VQ: order 10 in 30 bits at 16 kHz, order 16 in 40 bits at 24 kHz) |
| `codec/neural.c` | the neural codec: the pulses of version 2 at 2, 3, 6 and 8 kbps (16 and 24 kHz), decoded by a network between the DSP decoder's excitation and the synthesis filter |
| `codec/network.c` | that network, a 10M-parameter UNet with sliding-window attention, one call per 20 ms frame |
| `codec/aec.c` | echo canceller and noise suppression in front of the encoder (speexdsp) |
| `codec/wax.c` | WAX: wavelet bands with adaptive bits, 48 kbps (`Wavelet` + `AdaptiveDelta`) |
| `codec/mulaw.c` | μ-law PCM, 8 bits per sample (`MuLaw`) |
| `codec/opus.c` | libopus, the reference |
| `codec/post.c` | AMR-style post-filter and mastering v4, streaming (`postprocess`, `master`) |
| `codec/lpc.c`, `fft.c`, `bits.c`, `resample.c` | LPC and LSFs, MDCT via DCT-IV, bit packing and the combinatorial position code, resampling |
| `codec/tables.c` | trained LSF codebooks and post-filter tables, written by `tools/export_tables.py` |
| `codec/api.c` | what the WebAssembly module exports |
| `web/` | the page's scripts (`call.js`, `codec-worker.js`, `audio-worklet.js`) and `codecs.wasm` |
| `web/neural-worker.js`, `web/neural-gpu.js` | the neural codec's own worker (`neural.wasm`, `neural-relaxed.wasm`), and its network on WebGPU |
| `web/speed.html` | times the network in WebAssembly and on WebGPU, at `/call/speed.html` |
| `signaling/worker.ts` | the Cloudflare Worker: `/call/ws` (rooms of up to 6 named people, signaling) and `/call/ice` (STUN/TURN) |
| `tools/wasm_check.mjs` | WebAssembly against the native build |
| `tools/export_neural.py` | PyTorch checkpoint → `web/neural-24k.bin.gz` |
| `tools/aec_check.py` | the echo canceller on a simulated call |

The page itself is `src/pages/call.astro`; `npm run build` copies `web/` to `/call/`.

## Build

```bash
./build.sh   # build/codec_cli, build/aec_cli (native) and web/codecs.wasm (needs emcc)
```

## Same numbers as the PyTorch code

```bash
node tools/wasm_check.mjs clip.f32 6 16000 24000  # kind, bps, rate: 1 μ-law, 2 WAX,
                                                  # 3 pulses v1, 4 Opus, 5 bins, 6 pulses
```

On the four clips of the write-up, the C codecs give the PyTorch output to float32
rounding (SNR 152 dB) for μ-law, all three MDCT-LPC coders at 8, 12 and 16 kbps, and WAX (WAX
away from the clip's first and last few milliseconds). At 24 kHz the pulses coder matches
to 152 dB too, on four LibriTTS-R dev-clean clips (the same speakers, at their native
24 kHz) at 12, 16 and 24 kbps. There the comparison sends the encoder's own LSF indices
on the PyTorch side as well: codecflow quantizes the decoded LSFs a second time for the
wire, and at order 16 that picks a neighbouring entry in a few frames per clip. WAX and the bins coder fill empty
bands with noise, which the C code draws from its own generator, so they are compared
with that noise off. The WebAssembly build gives the native build's output bit for bit
(the bins coder at 12 kbps to 5·10⁻¹⁰: the two builds' `exp` and `log` differ in the last
bit). The streaming post-filter matches `postprocess` to 102 dB (92 to 114 dB at 24 kHz). Mastering works on
running levels instead of the whole clip's RMS, so it is close but not equal: PESQ 2.084
against 2.091 offline at 12 kbps.

The pulses encoder takes 1.2 to 2.2 ms per 20 ms frame in WebAssembly on a laptop CPU
(about 3 ms at 24 kHz), the bins encoder 0.6 ms. Decoding one person at 24 kHz with
post-filter and mastering takes about 2 ms per frame natively: the pitch estimates of
the post-processing run as FFT autocorrelations, as in `post.py`. The MDCT runs as a fold and a DCT-IV through a mixed-radix FFT, and each pulse adds one
row to a Cholesky factor instead of a new least-squares solve.

With the post-filter, PESQ-WB of the C decoder on the four clips (en-female, en-male,
en-female-2, en-male-2):

| kbps | pulses (v2) | bins | pulses v1 |
|---|---|---|---|
| 8 | 2.19, 2.45, 2.22, 2.43 | 1.49, 2.61, 2.04, 2.42 | 1.94, 2.35, 1.98, 2.03 |
| 12 | 2.90, 3.13, 2.76, 3.09 | 2.58, 3.01, 2.50, 3.04 | 2.37, 2.89, 2.42, 2.55 |
| 16 | 3.31, 3.43, 3.03, 3.48 | 3.06, 3.33, 2.87, 3.30 | 2.76, 3.35, 2.69, 2.90 |

Pulses v2 uses the plain AMR-style post-filter; the bins coder's learned post-filter
tables were trained on its own output.

At 24 kHz PESQ only judges 0 to 8 kHz (the clips are resampled to 16 kHz for it), which
is the band where 24 kHz coding spends fewer bits; what it gains is 8 to 12 kHz, where
s, f and th live. PESQ-WB of the C coder on the four dev-clean clips, no post-filter:

| kbps | dev-835 | dev-386 | dev-1136 | dev-1195 |
|---|---|---|---|---|
| 12 | 2.66 | 2.36 | 2.54 | 2.29 |
| 16 | 3.07 | 2.76 | 2.94 | 2.66 |
| 24 | 3.31 | 3.05 | 3.47 | 2.75 |

## Neural codec

```bash
python tools/export_neural.py step149000.pt 24000 web/neural-24k.bin.gz --inputs inputs.pt \
    --books lsf2-24k-30.pt lsf2-24k-40.pt
gunzip -k web/neural-24k.bin.gz
NEURAL_MODEL=web/neural-24k.bin build/codec_cli neural 24000 6000 in.f32 out.f32
```

The packets are the pulse coder's (20 ms; at 2 kbps one packet carries two frames that share
an envelope). The decoder fits an order-16 filter to the decoded spectrum, gives the network
the excitation, the pulses and the waveform of the DSP decoder in 1 ms steps, adds its answer
to the excitation and runs the synthesis filter.

**Weights** travel in 4 bits, one float16 scale for every 16 inputs of an output, rounded with
GPTQ; gzip takes the file to 6.3 MB. On the processor they stay in 4 bits and multiply
activations rounded to 8 bits (min and max of every row), in integers. There are two builds,
`neural-relaxed.wasm` for browsers with relaxed SIMD (one instruction for 16 products) and
`neural.wasm` for the others; both give the same samples as the native build. WebGPU expands
the weights once, to float16 where the GPU has `shader-f16`, else to float32.

PESQ-WB on four clips that were not used for the rounding (two English, German, Spanish):

| kbps | float32 | w4a8, as shipped |
|---|---|---|
| 2 | 2.35 | 2.35 |
| 3 | 2.59 | 2.60 |
| 6 | 3.35 | 3.26 |
| 8 | 3.54 | 3.52 |

The largest loss on one clip is 0.16.

With the weights expanded to float32 (`-DNETWORK_F32`) the C decoder agrees with PyTorch to 90
to 100 dB at all four bitrates, and WebGPU in float32 with the C decoder to about 120 dB.

WebAssembly is the default. The GPU is tried only where the processor needs more than 5 ms for
a 20 ms frame: the network is small, and most of a GPU frame is waiting for its answer.

The page shows the codec when the model file is in `web/`, downloads the file in the background
as soon as it opens (not in a browser set to save data) and prepares the network on joining.
The address carries the file's hash, so browsers keep it for good. Everybody in a call needs
the file, so a pick switches only once all of them have loaded it. A lost packet repeats the last
frame 6 dB lower; a frame that waited more than 120 ms skips the network, which leaves the
DSP decoder.

## Echo

```bash
python tools/aec_check.py ../data/clips          # needs build/aec_cli
python tools/aec_check.py ../data/clips 24000    # the same at 24 kHz
```

A simulated call (the far end talks, the near end answers, twice; 60 ms device delay,
250 ms room): the canceller takes the echo 9 dB down in the first turn, while it is still
learning the room, and 23 dB down in the second. The near talker comes through as well
as with noise suppression alone (PESQ-WB 2.66 and 2.42 against 1.70 and 1.58 for the raw
microphone, which has a little noise added). It costs about 0.1 ms per 10 ms. At 24 kHz
(the send path runs at the codec's rate): 9 and 22 dB.

## Delay

MDCT-LPC: 20 ms frame + 20 ms MDCT overlap, and the post-filter adds 20 ms. Mastering
(the write-up's smoothing, de-hiss, harmonics and level) adds about 140 ms at 16 kHz and
200 ms at 24 kHz (its 64 ms frames and look-ahead), which makes a conversation hard:
with the network and the jitter buffer (60 ms), mouth to ear passes the 400 ms that
ITU-T G.114 calls the limit. So the call runs the post-filter alone by default; mastering
can be switched on under Sound. WAX: 20 ms frame + 40 ms for the wavelet tree's
look-ahead.
