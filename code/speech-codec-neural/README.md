# speech-codec

DCT-domain LPC speech codec with a recurrent neural decoder, for the speech
compression blog series (Part 6). It grew out of `TheStageAI/garch-speech-codec`,
branch `wavelet_dct_codec_dev` (the 2023 "lpcdct" codec). Plan and math:
`neural-codec-plan.md` in the project files.

```
codec/dsp.py     classical encoder: frame peak, 20-band DCT envelope + VQ, voicing, ISPP pulses; DSP decoder
codec/model.py   RNNDecoder sizes S/M/L/XL (0.6 / 2.4 / 4.2 / 9.8 M params): frame net + GRU-A + GRU-B over 16-sample blocks
codec/losses.py  multi-resolution STFT loss, multi-scale complex-STFT discriminator (LSGAN), feature matching
codec/data.py    audio cache (one float16 array + index), random segments
prep_data.py     resample a folder tree to one cache file, fit the envelope VQ
train.py         regression phase, then GAN phase; random pulse config per batch (one model, many bitrates)
eval.py          decode test clips at fixed bitrates, write wavs + bitrate / STOI / PESQ
scripts/train.sh TheStage task entry point
```

## Local (CPU) check

```bash
pip install -r requirements.txt torch
python prep_data.py --src /path/to/wavs --out data/train_8k.npy
python train.py --data data/train_8k.npy --vq data/train_8k_vq.pt --out runs/S --size S --steps 3000 --batch 16 --gan-start 100000
python eval.py --ckpt runs/S/last.pt --vq data/train_8k_vq.pt --clips test/*.wav --out eval/S
```

## On TheStage AI (only after Kirill approves the spend)

Following `TheStageAI/DemoProjects/TheStage_CLI_Skills`: one 1-GPU container per run,
data and checkpoints on the UK file system mounted at `/mount/fs0`.

```bash
thestage container create -cn kirill-codec-g0 -rn <instance> -i <image> -gpun 1 -cpun 24 -shm 16g -v /mnt/fs/shared-fs-uk:/mount/fs0
thestage project run -nl -sa -cn kirill-codec-g0 -t "codec-prep" "bash -c 'cd speech-codec && pip install -r requirements.txt && python3 prep_data.py --src /mount/fs0/<audio dirs> --out /mount/fs0/kirill/speech-codec/data/train_8k.npy'"
thestage project run -nl -sa -cn kirill-codec-g0 -t "codec-S-8k" "bash speech-codec/scripts/train.sh S 8k"
```
