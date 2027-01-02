"""Writes the model file the C decoder loads (codec/neural.c) from a PyTorch checkpoint.

    python tools/export_neural.py step185000.pt 16000 neural-16k.bin
    python tools/export_neural.py step149000.pt 24000 neural-24k.bin lsf2-24k-30.pt lsf2-24k-40.pt

Matrices go as int8 with one scale per row (output), vectors as float32: about 10 MB. The
decoder computes in float32, so the rounding of the weights is the only loss.
"""

import struct
import sys
from pathlib import Path

import numpy as np
import torch


def linear(sd, name):
    w, b = sd[name + ".weight"].double(), sd[name + ".bias"]
    top = w.abs().amax(1).clamp_min(1e-12)
    # the scale with the least squared error for each row, around the one that just fits
    best, scale = torch.full_like(top, torch.inf), top / 127
    for shrink in np.linspace(0.6, 1, 41):
        s = top * shrink / 127
        err = ((w / s[:, None]).round().clamp(-127, 127) * s[:, None] - w).pow(2).sum(1)
        scale, best = torch.where(err < best, s, scale), torch.minimum(err, best)
    q = (w / scale[:, None]).round().clamp(-127, 127)
    return floats(scale) + floats(b) + q.numpy().astype(np.int8).tobytes()


def floats(x):
    return x.detach().cpu().numpy().astype("<f4").tobytes()


def norm(sd, name):
    return floats(sd[name + ".weight"]) + floats(sd[name + ".bias"])


def attention(sd, name):
    return b"".join([norm(sd, name + ".n1"), norm(sd, name + ".n2")]
                    + [linear(sd, f"{name}.{k}") for k in ("qkv", "o", "a", "b")])


def book(path):
    parts = torch.load(path)
    sizes = [p.shape[1] for p in parts]
    return struct.pack("<5i", len(parts), *(sizes + [0] * 4)[:4]) + b"".join(floats(p) for p in parts)


def main(checkpoint, rate, out, *books):
    ck = torch.load(checkpoint, map_location="cpu")
    sd = ck.get("net", ck)
    if "ema" in ck:  # a training checkpoint: the averaged weights, in parameter order
        sd = dict(zip(sd, ck["ema"]))
    data = b"NPC1" + struct.pack("<i", int(rate)) + b"".join(book(b) for b in books)
    data += floats(sd["pos0"]) + floats(sd["pos1"]) + linear(sd, "inp") + linear(sd, "cin1") + linear(sd, "cin2")
    for i in range(4):
        data += norm(sd, f"c.{i}.norm") + linear(sd, f"c.{i}.a") + linear(sd, f"c.{i}.b")
    for name in ("a1.0", "a1.1", "a2.0", "a2.1"):
        data += attention(sd, name)
    for name in ("d1", "d2", "u2", "u1"):
        data += linear(sd, name)
    data += norm(sd, "norm") + linear(sd, "head")
    Path(out).write_bytes(data)
    print(f"{out}: {len(data) / 1e6:.2f} MB, step {ck.get('step')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
