"""Build the resampled audio cache and fit the envelope VQ (CPU job)."""
import argparse, torch, numpy as np
from codec.data import build_cache
from codec.dsp import DCTLPCEncoder, band_envelope

ap = argparse.ArgumentParser()
ap.add_argument('--src', nargs='+', required=True)
ap.add_argument('--out', required=True, help='e.g. /mount/fs0/kirill/speech-codec/data/train_8k.npy')
ap.add_argument('--fs', type=int, default=8000)
ap.add_argument('--vq-frames', type=int, default=200000)
a = ap.parse_args()
hours = build_cache(a.src, a.out, a.fs)
print(f'{hours:.1f} h of audio -> {a.out}')
audio = np.load(a.out, mmap_mode='r')
enc = DCTLPCEncoder(fs=a.fs)
n = min(len(audio) // enc.hop - 2, a.vq_frames)
starts = np.random.default_rng(0).choice(len(audio) - enc.n, n, replace=False)
fr = torch.tensor(np.stack([audio[s:s + enc.n] for s in starts]).astype(np.float32))
env = band_envelope(fr @ enc.phi.T)
env = env[fr.abs().amax(-1) > 1e-2]
enc.vq.fit(env)
torch.save(enc.vq.state_dict(), a.out.replace('.npy', '_vq.pt'))
print('envelope VQ fitted on', len(env), 'frames')
