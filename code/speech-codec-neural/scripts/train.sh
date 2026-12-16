#!/usr/bin/env bash
# Usage (as a TheStage task, from the project root):
#   thestage project run -nl -sa -cn <container> -t "codec-M-8k" "bash speech-codec/scripts/train.sh M 8k"
set -euo pipefail
SIZE=${1:-M}; RATE=${2:-8k}
ROOT=/mount/fs0/kirill/speech-codec
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
python3 train.py --data $ROOT/data/train_${RATE}.npy --vq $ROOT/data/train_${RATE}_vq.pt \
  --out $ROOT/runs/${SIZE}-${RATE} --size $SIZE --steps 200000 --gan-start 50000 \
  --batch 64 --workers 8 --resume "$( [ -f $ROOT/runs/${SIZE}-${RATE}/last.pt ] && echo $ROOT/runs/${SIZE}-${RATE}/last.pt || echo '')"
