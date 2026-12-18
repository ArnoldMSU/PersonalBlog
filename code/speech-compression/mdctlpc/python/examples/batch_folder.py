"""Encode every WAV file in a folder to .mlpc, on all CPU cores.

    python batch_folder.py recordings/ coded/ --kbps 16

Each file is coded on several threads at once (the result is the same as on one).
"""

import argparse
import os
import time
from pathlib import Path

import mdctlpc

parser = argparse.ArgumentParser()
parser.add_argument("src", type=Path)
parser.add_argument("dst", type=Path)
parser.add_argument("--rate", type=int, default=24000, choices=[16000, 24000])
parser.add_argument("--kbps", type=int, default=16)
args = parser.parse_args()
args.dst.mkdir(parents=True, exist_ok=True)

seconds = coded = 0
start = time.perf_counter()
for wav in sorted(args.src.glob("*.wav")):
    x, rate = mdctlpc.read_wav(wav)
    x = mdctlpc.resample(x, rate, args.rate)
    data = mdctlpc.encode(
        x, args.rate, args.kbps * 1000, threads=os.cpu_count() or 1, source_rate=rate
    )
    (args.dst / wav.with_suffix(".mlpc").name).write_bytes(data)
    seconds += x.size / args.rate
    coded += len(data)
    print(f"{wav.name}: {x.size / args.rate:.1f} s -> {len(data)} bytes")

took = time.perf_counter() - start
print(
    f"{seconds / 60:.1f} min of speech in {coded / 1e6:.2f} MB, "
    f"{seconds / took:.0f}x real time"
)
