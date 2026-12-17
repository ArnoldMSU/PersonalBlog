"""Download LibriTTS-R splits (CC BY 4.0) from the Hugging Face hub as parquet and write FLAC files.
Usage: python scripts/fetch_libritts_r.py --splits train.clean.360 dev.clean test.clean --out /mount/fs0/kirill/speech-codec/raw/libritts_r
"""
import argparse, io, os
from pathlib import Path
import soundfile as sf
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument('--splits', nargs='+', default=['train.clean.100'])
ap.add_argument('--out', required=True)
ap.add_argument('--repo', default='mythicinfinity/libritts_r')
a = ap.parse_args()
files = HfApi().list_repo_files(a.repo, repo_type='dataset')
for split in a.splits:
    out = Path(a.out) / split
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(f for f in files if f.startswith(f'data/{split}/') and f.endswith('.parquet'))
    for s in shards:
        p = hf_hub_download(a.repo, s, repo_type='dataset')
        t = pq.read_table(p, columns=['audio', 'id'])
        for audio, rid in zip(t.column('audio').to_pylist(), t.column('id').to_pylist()):
            dst = out / f'{rid}.flac'
            if not dst.exists():
                x, sr = sf.read(io.BytesIO(audio['bytes']))
                sf.write(dst, x, sr)
        os.remove(p)
        print(split, s, 'done', flush=True)
