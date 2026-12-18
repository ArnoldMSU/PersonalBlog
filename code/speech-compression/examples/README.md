# Examples

The codec listings shown in [Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/).
Each file is one complete codec in [codecflow](../codecflow): it loads a test sentence,
encodes and decodes it, and prints the bitrate and PESQ.

```bash
pip install -r ../requirements.txt   # once, from this folder
python mulaw.py                      # prints "64.0 kbps, PESQ ..."
```

| File | Codec | Rate |
|---|---|---|
| [`mulaw.py`](mulaw.py) | μ-law PCM, as in G.711 | 64 kbps |
| [`wax.py`](wax.py) | WAX: wavelet bands with an adaptive quantizer | 24.5 kbps |
| [`vocoder.py`](vocoder.py) | the LPC vocoder (pitch pulses or noise through the vocal-tract filter) | 2.4 kbps |
| [`mdct.py`](mdct.py) | MDCT coder with band energies | 16 kbps |
| [`bins.py`](bins.py) | MDCT-domain LPC, every bin coded | 16 kbps |
| [`bins_ear.py`](bins_ear.py) | the same with ear-shaped quantization | 12 kbps |
| [`mdct_lpc.py`](mdct_lpc.py) | MDCT-domain LPC with sparse pulses, post-filter and mastering: the low-rate codec of the post | 12 kbps |

[`common.py`](common.py) loads the clips from [`../data/clips`](../data/clips) and the
codebooks from [`../codebooks`](../codebooks). The files are kept narrow (44 columns) so
they read well on a phone in the post.
