# Neural speech codec on the MDCT-domain LPC coder (2–8 kbps, 16 kHz)

The classical coder from the speech write-up sends an LPC envelope, a gain and a few quantized
MDCT bins per 20 ms frame. A small streaming network (GRU or SDPA transformer, ~15 M params to start, pruned later)
rebuilds the excitation the bits did not carry; learned mastering and a causal post-net finish
the waveform. One model serves every bitrate from 2 to 8 kbps. Latency 40 ms.

```python
from codec import NeuralSpeechCodec
c = NeuralSpeechCodec.load("runs/gru/last.pt", device="cuda")
bits = c.encode(x16k, kbps=4)
y = c.decode(bits)
dec = c.streaming(cuda_graph=True)
pcm = [dec.push(f) for f in c.frames(bits)]
```

| file | what |
|---|---|
| `nn/model.py` | MDCT, GRU / SDPA-transformer backbones, excitation head, mastering, post-net, streaming step |
| `nn/data.py` | on-the-fly coding at a random bitrate (CPU workers, pinned memory) |
| `train.py` | excitation pretraining -> STFT+L1 -> GAN; rollout curriculum; bf16; torch.compile; TensorBoard with audio |
| `codec.py` | encode / decode / StreamingDecoder (CUDA Graphs) |
| `features.py`, `prep_audio.py`, `eval.py` | coder configs, 16 kHz shards, PESQ/STOI per bitrate |
| `modal_app.py` | prep, two-GPU comparison, TensorBoard web page |
| `vendor/codecflow` | copy of `code/codecflow` from the write-up |

CPU check:

```bash
pip install -r requirements.txt
python prep_audio.py --src /path/to/wavs --out data/audio16k --limit 80
python train.py --data data/audio16k --arch transformer --postnet --out runs/t --steps 30 \
  --pretrain-steps 10 --gan-start 24 --batch 4 --workers 2 --seg-schedule 4:10,16:20,32
```
