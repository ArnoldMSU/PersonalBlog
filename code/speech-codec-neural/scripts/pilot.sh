#!/usr/bin/env bash
# Pilot on one GPU: fetch data, build the 8 kHz cache, train S for ~2 h, evaluate. Usage: bash speech-codec/scripts/pilot.sh
set -euo pipefail
ROOT=/mount/fs0/kirill/speech-codec
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
pip install -q pesq || echo "pesq not installed, PESQ skipped"
mkdir -p $ROOT/{raw,data,runs,eval}
python3 tools/fetch_libritts_r.py --splits train.clean.100 test.clean --out $ROOT/raw/libritts_r
[ -f $ROOT/data/train_8k.npy ] || python3 prep_data.py --src $ROOT/raw/libritts_r/train.clean.100 --out $ROOT/data/train_8k.npy
python3 train.py --data $ROOT/data/train_8k.npy --vq $ROOT/data/train_8k_vq.pt --out $ROOT/runs/pilot-S-8k \
  --size S --steps 20000 --gan-start 10000 --batch 64 --workers 8 --log-every 200 --ckpt-every 5000
ls $ROOT/raw/libritts_r/test.clean | head -12 | sed "s#^#$ROOT/raw/libritts_r/test.clean/#" > /tmp/clips.txt
python3 eval.py --ckpt $ROOT/runs/pilot-S-8k/last.pt --vq $ROOT/data/train_8k_vq.pt --clips $(cat /tmp/clips.txt) --out $ROOT/eval/pilot-S-8k
python3 eval.py --vq $ROOT/data/train_8k_vq.pt --clips $(cat /tmp/clips.txt) --out $ROOT/eval/dsp-only
