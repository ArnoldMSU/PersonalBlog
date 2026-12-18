# codecflow

A small PyTorch framework for building speech codecs as readable chains of stages. Every
coder in [Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/)
is written with it, from μ-law PCM to the MDCT-domain LPC coder with sparse pulses.

```python
from codecflow import PCM, Frames, MuLaw

codec = Frames(180) >> PCM(MuLaw(8))   # a codec is a chain of stages
res = codec(x, 8000)                   # encode, then decode from the bitstream alone
print(res.kbps, res.table())           # bitrate, and the bits each stream takes
y = res.audio
```

Encoding runs the stages left to right. Each stage reads named streams from a shared
context and writes new ones; whatever goes on the wire is declared as a `Param` with a
quantizer, so the bitrate is counted from what is actually sent. The decoder starts from
the dequantized params only and runs each stage's `synthesize` right to left, which means
no stage can cheat by peeking at the original signal.

Everything is PyTorch in float64 and runs on the GPU when there is one.

## Install

```bash
pip install -e .          # or: pip install -e ".[audio]" to also read WAV files
```

## What is inside

| File | Contents |
|---|---|
| [`codecflow/core.py`](codecflow/core.py) | `Codec`, `Stage`, `Param`, `Quantizer`, `Result`: the chain and its bitstream accounting |
| [`codecflow/stages.py`](codecflow/stages.py) | the codec stages: `Frames`, `PCM`, `ADPCM`, `AdaptiveDelta`, `Wavelet`, `LPC`, `Pitch`, `Gain`, `Excitation`, `MDCTCoder`, `DCTLPC`, `PulseLPC`, `RDLPC`, `BlurDCT`, ... |
| [`codecflow/quant.py`](codecflow/quant.py) | quantizers: `Uniform`, `LogUniform`, `MuLaw`, `LAR`, `SplitVQ`, `LSFSplitVQ` |
| [`codecflow/post.py`](codecflow/post.py) | decoder-side processing that costs no bits: `postprocess` (AMR-style formant and pitch postfilter, gain control, anti-sparseness) and `master` (EQ, compressor, limiter) |
| [`codecflow/dsp.py`](codecflow/dsp.py) | small DSP helpers on tensors: autocorrelation, Levinson-Durbin, LSF conversion, filters, pitch |
| [`codecflow/metrics.py`](codecflow/metrics.py) | objective measures used in the write-up's tables |

## Examples

Runnable codecs built with codecflow are in [`../examples`](../examples); the trained LSF
codebooks they load are in [`../codebooks`](../codebooks). The same coders, ported to C,
run in the browser: [`../call`](../call) and [`../mdctlpc`](../mdctlpc).
