# speech-codec

DCT-domain LPC speech codec with a recurrent neural decoder, for the speech
compression write-up. It builds on our 2023 DCT-domain LPC codec.

```
codec/dsp.py     classical encoder: frame peak, 20-band DCT envelope + VQ, voicing, ISPP pulses; DSP decoder
codec/model.py   RNNDecoder sizes S/M/L/XL (0.6 / 2.4 / 4.2 / 9.8 M params): frame net + GRU-A + GRU-B over 16-sample blocks
codec/losses.py  multi-resolution STFT loss, multi-scale complex-STFT discriminator (LSGAN), feature matching
codec/data.py    audio cache (one float16 array + index), random segments
prep_data.py     resample a folder tree to one cache file, fit the envelope VQ
train.py         regression phase, then GAN phase; random pulse config per batch (one model, many bitrates)
eval.py          decode test clips at fixed bitrates, write wavs + bitrate / STOI / PESQ
scripts/train.sh GPU training entry point (DATA_ROOT = data/checkpoint folder)
```

## Local (CPU) check

```bash
pip install -r requirements.txt torch
python prep_data.py --src /path/to/wavs --out data/train_8k.npy
python train.py --data data/train_8k.npy --vq data/train_8k_vq.pt --out runs/S --size S --steps 3000 --batch 16 --gan-start 100000
python eval.py --ckpt runs/S/last.pt --vq data/train_8k_vq.pt --clips test/*.wav --out eval/S
```

## On one GPU

```bash
export DATA_ROOT=/path/to/storage
bash scripts/train.sh S 8k
```
