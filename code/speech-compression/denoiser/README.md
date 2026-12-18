# Streaming speech denoiser (8, 16 and 24 kHz, causal, 10 ms frames)

A small recurrent noise suppressor for the browser call demo: mic → echo canceller → **denoiser** → codec.
One model serves 8, 16 and 24 kHz: the 20 ms window keeps 50 Hz bins at every rate, so lower rates
are the first 81 or 161 bins of the 24 kHz grid (plus a rate one-hot).

Per 10 ms frame a causal conv + GRU (size M: 3×512, 5.6M params; S: 3×256, 1.6M) outputs
32 ERB band gains in [0, 1] and a residual complex deep filter (5 taps) for bins below 5 kHz.
The output is bounded by the input, so it removes sound but cannot invent it.

| file | what |
|---|---|
| `dsp.py` | causal STFT/iSTFT at any rate, ERB bands |
| `model.py` | the denoiser; `forward(X, state, rate)` runs whole segments or one frame (same code) |
| `augment.py` | GPU mixing: real noise, SNR −5…30 dB, 10% clean, rooms (target keeps 50 ms early reflections), mic EQ, band limits, clipping, echo residue |
| `losses.py` | compressed multi-resolution spectral loss with a penalty on removed speech, SI-SDR |
| `gan.py` | the codec's discriminators and GAN losses |
| `train.py` | supervised with a segment-length ladder (1 → 8 s), then GAN (D warm-up, accuracy controller) |
| `prep.py` | public data → 24 kHz int16 shards |
| `modal_app.py` | prep, training on Modal, TensorBoard |
| `test_denoiser.py` | reconstruction, causality, streaming = whole segment, all rates |

Data (all public): LibriTTS-R, EARS (speech); DNS Challenge noise and room responses, DEMAND, WHAM!, MUSAN (noise).

```python
import torch, model
net = model.Denoiser("M"); net.load_state_dict(torch.load("runs/M/last.pt")["net"])
y = net.denoise(x16k, rate=16000)                 # whole clip
st = None                                         # streaming, one 10 ms hop at a time
Y, st, _ = net(X_frame, st, rate=16000)
```
