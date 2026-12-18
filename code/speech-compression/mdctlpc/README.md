# mdctlpc: our speech codec as a C library

The low-rate codec of the write-up [Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/),
MDCT-domain LPC with sparse pulses on a companded spectrum, packaged for use outside the
blog: a C API with headers, a compact file format (`.mlpc`), a command-line tool that
codes WAV files of any length, [Python bindings](python/) with examples, a WebAssembly build with a JavaScript wrapper, and a page
where anyone can try it: [solodskikh.dev/codec](https://solodskikh.dev/codec/).

It is the codec the [call demo](https://solodskikh.dev/call/) uses by default. The coding
itself is the C port in [`../call/codec`](../call/codec) (`pulses.c` and the
post-processing in `post.c`), which gives the output of the PyTorch code of the post to
float32 rounding (152 dB SNR, see [`../call/README.md`](../call/README.md)); this folder
adds the interface around it and changes no maths. On the write-up's clips, the library's
decoded output (no post-processing) is identical, sample for sample, to that C port's,
and the WebAssembly build writes the same `.mlpc` bytes as the native one.

| | |
|---|---|
| Sample rates | 16 kHz (order-10 LPC envelope) and 24 kHz (order-16, also carries 8 to 12 kHz) |
| Bitrates | 6 to 32 kbps; tuned and measured at 8, 12, 16 kbps (16 kHz) and 12, 16, 24 kbps (24 kHz). At 32 kbps the pulse count reaches its cap (80), so the real rate is 27.6 kbps at 16 kHz and 30.7 at 24 kHz |
| Frames | 20 ms, every frame of a stream the same number of bits |
| Delay | the decoded speech lags by one frame (20 ms); 40 ms with the post-filter; about 180 ms (16 kHz) or 240 ms (24 kHz) with mastering too, which looks ahead |
| Speed, one core | encode 18x real time at 16 kHz and 12 kbps (55x on 4 threads), decode with post-processing 15x; WebAssembly in Node about 13x and 10x |

## Build and test

```bash
make            # build/libmdctlpc.a and build/mdctlpc (any C99 compiler, pthreads)
make test       # library and command-line tests on a clip of the write-up
make wasm       # web/mdctlpc.wasm, needs Emscripten (the built module is committed)
```

## Command line

```bash
build/mdctlpc encode talk.wav                        # -> talk.mlpc
build/mdctlpc encode -r 16000 -b 12 -j 8 -d coded/ *.wav
build/mdctlpc decode talk.mlpc                       # -> talk.dec.wav at the codec's rate
build/mdctlpc decode --rate source talk.mlpc         # back at the original's rate
build/mdctlpc info talk.mlpc
```

Inputs are WAV files (8 to 32-bit integer or float PCM, any channel count, mixed to mono,
any sample rate, resampled to the codec's). The tool reads and writes in pieces, so a
recording of any length takes constant memory; `-` reads standard input or writes
standard output. Without `-r` it picks 24 kHz at 16 kbps for inputs of 24 kHz and more,
16 kHz at 12 kbps otherwise. `-j N` encodes on N threads and gives the same file as one
thread: the encoder's only memory is the previous frame's samples (the MDCT window spans
two frames), so each thread first codes the frame before its share. Decoding is
sequential (post-processing keeps running levels), `--raw` turns post-processing off and
`--no-master` keeps only the post-filter.

On a 10.7-minute file (the write-up's four clips repeated), 16 kHz at 12 kbps:
20.6 MB of WAV become 0.95 MB (22x smaller; 11.75 kbps), encoded at 18x real time on one
thread and 55x on four, decoded at 15x.

## C API

All of it is in [`include/mdctlpc.h`](include/mdctlpc.h). Real time, one 20 ms packet at
a time:

```c
#include "mdctlpc.h"

mdctlpc_encoder *e = mdctlpc_encoder_create(16000, 12000, NULL);
mdctlpc_decoder *d = mdctlpc_decoder_create(16000, 12000, MDCTLPC_POST, NULL);
uint8_t packet[MDCTLPC_MAX_PACKET_BYTES];
int bytes = mdctlpc_encode(e, pcm, packet);   // pcm: 320 floats (480 at 24 kHz)
mdctlpc_decode(d, packet, bytes, out);        // packet NULL: it was lost
```

Files, streaming, any block sizes (the reader's output lines up with the writer's input
and has its length):

```c
mdctlpc_writer *w = mdctlpc_writer_create(24000, 16000, NULL);
mdctlpc_writer_set_threads(w, 8);
uint8_t *buf = malloc(mdctlpc_writer_bound(w, BLOCK));
n = mdctlpc_writer_write(w, pcm, BLOCK, buf);  // header, then packed frames
n = mdctlpc_writer_finish(w, buf);
mdctlpc_writer_header(w, buf);                 // final length: write over the first 32 bytes

mdctlpc_reader *r = mdctlpc_reader_create(first_32_bytes, MDCTLPC_POST, &error);
n = mdctlpc_reader_read(r, bytes, size, pcm);  // after the header, in any pieces
n = mdctlpc_reader_finish(r, pcm);
```

To use it in another project, compile `src/*.c` with the listed files of `../call/codec`
(see `CODEC_SRC` in the [Makefile](Makefile)), or link `build/libmdctlpc.a` with `-lm -pthread`.

## The `.mlpc` file

A 32-byte header, then the frames' bits back to back with no padding between frames
(frame *i* starts at bit *i* · `frame_bits` of the payload), padded with zeros to a whole
byte at the end. 16 kbps at 24 kHz is 315 bits a frame: about 2 kB per second.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | `MLPC` |
| 4 | 1 | format version (1) |
| 5 | 1 | codec (1 = MDCT-LPC companded pulses) |
| 6 | 2 | bits per frame |
| 8 | 4 | sample rate, Hz |
| 12 | 4 | bitrate, bits per second (nominal; the real one is bits per frame × 50) |
| 16 | 8 | length in samples (0 when written to a pipe) |
| 24 | 4 | the original's sample rate before resampling (0 = the same) |
| 28 | 4 | CRC-32 of bytes 0 to 27 |

All little endian. The reader refuses a file whose checksum fails, a newer format, or
a bits-per-frame value its own encoder would not produce at that rate and bitrate. The
encoder codes one frame past the end, so the decoder can rebuild the last samples.

## JavaScript and WebAssembly

[`web/mdctlpc.js`](web/mdctlpc.js) wraps `web/mdctlpc.wasm` (200 kB) for browsers, Web
Workers and Node, with no dependencies:

```js
import { loadMdctlpc } from './mdctlpc.js';
const codec = await loadMdctlpc(new URL('./mdctlpc.wasm', import.meta.url));
const file = codec.encode(pcm, { rate: 24000, bps: 16000 }); // Float32Array at 24 kHz -> .mlpc
const { pcm: out } = codec.decode(file);                     // post-filter and mastering on
```

It also has the streaming writer and reader and the per-packet encoder and decoder.
`web/worker.js` and `web/demo.js` are the [demo page](https://solodskikh.dev/codec/)'s
scripts: the browser decodes the picked file (WAV, MP3, M4A, FLAC...) and resamples it,
the worker codes it, and nothing leaves the page.

```bash
node tests/wasm_check.mjs clip.wav native.mlpc native.wav   # WebAssembly = native
```

## Files

| Path | What it is |
|---|---|
| `include/mdctlpc.h` | the public API |
| `src/mdctlpc.c` | frames, the `.mlpc` container, bit packing, threaded writer |
| `src/family.c` | `codec_create()` with only this codec (the call demo links all of its codecs) |
| `tools/mdctlpc_cli.c`, `tools/wav.c` | the command-line tool and its streaming WAV reader and writer |
| `wasm/exports.c` | what the WebAssembly module exports |
| `web/` | `mdctlpc.js`, `mdctlpc.wasm`, and the demo page's scripts (copied to `/codec/` by `npm run build`) |
| `tests/` | `test_mdctlpc.c`, `cli_test.sh`, `wasm_check.mjs` |
| `python/` | the Python package (ctypes over the compiled library), its tests and examples |
