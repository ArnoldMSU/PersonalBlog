"""Time one free-running training step of SampleNet per rollout batch size and length.

    python scripts/bench_sample.py --ckpt runs/samplenet-1m-c/last.pt
"""
import argparse, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nn.samplenet import SampleNet
from nn.losses import multires_stft_loss

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="")
ap.add_argument("--batches", default="64,256,512,1024")
ap.add_argument("--frames", default="2,8")
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()
dev = "cuda"
net = SampleNet().to(dev)
if a.ckpt:
    net.load_state_dict(torch.load(a.ckpt, map_location=dev)["net"])
if a.compile:
    net.compile_core()
N = net.n
for T in (int(t) for t in a.frames.split(",")):
    for B in (int(b) for b in a.batches.split(",")):
        feats = torch.randn(B, T + 1, 3 * N + 2, device=dev) * 0.1
        feats[..., :N] -= 3
        tgt = torch.randn(B, T * N, device=dev) * 0.05
        try:
            for i in range(3):
                torch.cuda.synchronize(); t0 = time.time()
                y = net.generate(feats)
                loss = (y - tgt).abs().mean() + multires_stft_loss(tgt, y)
                loss.backward()
                torch.cuda.synchronize()
                dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"frames {T} batch {B}: {dt:.2f} s/step, {B * T * 0.02 / dt:.1f} s of audio per s, "
                  f"peak {mem:.1f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"frames {T} batch {B}: out of memory", flush=True)
        net.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
