"""Decode test clips at fixed pulse configs; write wavs + metrics (bitrate, STOI, PESQ if installed)."""
import argparse, json
from pathlib import Path
import numpy as np, soundfile as sf, torch
from codec.data import load
from codec.dsp import DCTLPCEncoder
from codec.model import RNNDecoder
from pystoi import stoi
try:
    from pesq import pesq
except ImportError:
    pesq = None

CONFIGS = {'G4P4b4': (4, 4, 4), 'G4P3b2': (4, 3, 2), 'G4P2b1': (4, 2, 1), 'G2P2b1': (2, 2, 1)}

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='', help='decoder checkpoint; empty = DSP decoder only')
ap.add_argument('--vq', default='')
ap.add_argument('--clips', nargs='+', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--fs', type=int, default=8000)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
enc = DCTLPCEncoder(fs=a.fs)
if a.vq:
    enc.vq.load_state_dict(torch.load(a.vq))
dec = None
if a.ckpt:
    ck = torch.load(a.ckpt, map_location='cpu')
    dec = RNNDecoder(ck['size']); dec.load_state_dict(ck['dec']); dec.eval()
rows = []
for c in a.clips:
    x = load(c, a.fs); x = 0.9 * x / np.abs(x).max()
    xt = torch.tensor(x)[None]
    name = Path(c).stem
    sf.write(out / f'{name}_orig.wav', x, a.fs, subtype='PCM_16')
    for tag, (G, P, b) in CONFIGS.items():
        with torch.no_grad():
            p = enc(xt, G, P, b, seed=0)
            y = (dec(p)[0] if dec else enc.dsp_decode(p))[0, :len(x)].numpy()
        sf.write(out / f'{name}_{tag}.wav', y, a.fs, subtype='PCM_16')
        r = dict(clip=name, cfg=tag, bps=round(p['bits'] / (len(x) / a.fs)), stoi=round(float(stoi(x, y, a.fs)), 3))
        if pesq:
            r['pesq_nb'] = round(float(pesq(a.fs, x, y, 'nb')), 2)
        rows.append(r)
summary = {}
for tag in CONFIGS:
    rs = [r for r in rows if r['cfg'] == tag]
    summary[tag] = {k: round(float(np.mean([r[k] for r in rs])), 3) for k in rs[0] if k not in ('clip', 'cfg')}
json.dump(dict(rows=rows, summary=summary), open(out / 'metrics.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
