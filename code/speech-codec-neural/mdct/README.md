# Neural speech codec on the MDCT-domain LPC coder (2–8 kbps, 16 kHz)

The classical coder from the speech write-up (MDCT-domain LPC with pulses) sends an LSF envelope,
a gain and a few pulses (pitch train + single pulses, analysis by synthesis) per 20 ms frame. A
streaming network (GRU or SDPA transformer, ~15 M params to start, pruned later) predicts the
residual excitation in the pulse domain; learned mastering and a causal post-net finish the
waveform. One model serves 3–8 kbps. Latency 40 ms.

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
| `nn/data.py` | random bitrate per segment from pre-coded shards (pinned memory) |
| `train.py` | excitation pretraining -> STFT+L1 -> GAN; rollout curriculum; bf16; torch.compile; TensorBoard with audio |
| `codec.py` | encode / decode / StreamingDecoder (CUDA Graphs) |
| `features.py`, `prep.py`, `eval.py` | pulse coder, coding once per bitrate, PESQ-WB/STOI per bitrate |
| `modal_app.py` | prep, two-GPU comparison, TensorBoard web page |
| `vendor/codecflow` | copy of `code/codecflow` from the write-up |

CPU check:

```bash
pip install -r requirements.txt
python prep.py --src /path/to/wavs --out data/pulses --kbps 3 6 8 --limit 60
python train.py --data data/pulses --arch transformer --postnet --out runs/t --steps 30 \
  --pretrain-steps 10 --gan-start 24 --batch 4 --workers 2 --seg-schedule 4:10,16:20,32
```
