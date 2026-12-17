# Neural excitation + learned mastering on the MDCT-domain LPC coder

The classical coder from the speech write-up (`DCTLPC` in codecflow, MDCT domain, 20 ms
frames at 8 kHz) at 6 kbps and 2 kbps, with a small streaming network on the decoder side:

```
bits -> DSP decoder features (envelope E, gain g, sent bins U, bit mask)
     -> streaming backbone (GRU, or retention = recurrent transformer)
     -> residual excitation: U_hat = U_sent·mask + R      (R fills what the bits did not carry)
     -> mastering: per-frame EQ + soft compressor (MDCT domain), 64-tap FIR (waveform)
     -> inverse MDCT + overlap-add
```

Both backbones are strictly streaming: one frame in, one frame out, fixed-size state, no
look-ahead beyond the MDCT overlap the DSP decoder already has.

| file | what |
|---|---|
| `features.py` | coder configs (6k, 2k) and the decoder-side feature row per frame |
| `prep.py` | encode a speech folder once, store memory-mapped shards |
| `nn/model.py` | backbones, excitation head, mastering, differentiable inverse MDCT |
| `nn/data.py`, `nn/losses.py` | random segments; multi-resolution STFT loss, STFT discriminator |
| `train.py` | regression, then GAN; rollout curriculum `--seg-schedule` (short rollouts first) |
| `eval.py` | original / DSP-only / network audio with PESQ and STOI |
| `modal_app.py` | prep on CPU; both backbones in parallel, one GPU each |
| `vendor/codecflow` | copy of `code/codecflow` from the write-up |

CPU check:

```bash
pip install -r requirements.txt
python prep.py --src /path/to/wavs --out data/6k --rate 6k --limit 200
python train.py --data data/6k --arch retention --out runs/r --steps 40 --batch 4 --workers 0 --seg-schedule 4:10,16:20,64
```
