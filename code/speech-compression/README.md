# Speech compression: code

Everything behind [Speech compression, part 1: from a vocal tract to a codec in the browser](https://solodskikh.dev/writing/speech-compression/):
the codecs in PyTorch, runnable examples, and the C port that runs in the browser.

| Folder | What it is | Try it |
|---|---|---|
| [`codecflow/`](codecflow/) | Python library: a codec is a chain of stages, and its bitrate is counted from what is actually sent. Every codec in the post is built with it. | `pip install -e codecflow` |
| [`examples/`](examples/) | the codec listings of the post, each a runnable file that prints its bitrate and PESQ | `python examples/mulaw.py` |
| [`mdctlpc/`](mdctlpc/) | C library of the post's low-rate codec: headers, `.mlpc` file format, command line, WebAssembly, [Python bindings](mdctlpc/python/) | [solodskikh.dev/codec](https://solodskikh.dev/codec/) |
| [`call/`](call/) | peer-to-peer browser voice call that runs our codecs (C compiled to WebAssembly, Cloudflare signaling) | [solodskikh.dev/call](https://solodskikh.dev/call/) |
| [`codebooks/`](codebooks/), [`filters/`](filters/) | trained LSF codebooks and learned post-filters (small PyTorch tensors) | loaded by the examples and the C tables |
| [`data/clips/`](data/clips/) | the test sentences (LibriTTS-R, CC BY 4.0; sources in `sources.json`) | used by the examples |

## Quick start

```bash
cd code/speech-compression
pip install -r requirements.txt      # PyTorch, codecflow and the audio metrics
cd examples && python mdct_lpc.py    # the post's 12 kbps codec on a test sentence
```

The C library and the call need only a C compiler (and Emscripten for WebAssembly):

```bash
make -C mdctlpc test
mdctlpc/build/mdctlpc encode talk.wav && mdctlpc/build/mdctlpc decode talk.mlpc
```

All Python code is PyTorch and runs on the GPU when there is one, else on the CPU.
