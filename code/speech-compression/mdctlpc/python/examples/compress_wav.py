"""Compress a WAV file to .mlpc and decode it back, printing the sizes.

python compress_wav.py talk.wav            # -> talk.mlpc, talk.decoded.wav
python compress_wav.py talk.wav --rate 16000 --kbps 12
"""

import argparse
from pathlib import Path

import mdctlpc

parser = argparse.ArgumentParser()
parser.add_argument("wav", type=Path)
parser.add_argument("--rate", type=int, default=24000, choices=[16000, 24000])
parser.add_argument("--kbps", type=int, default=16)
args = parser.parse_args()

x, source_rate = mdctlpc.read_wav(args.wav)
x = mdctlpc.resample(x, source_rate, args.rate)
data = mdctlpc.encode(x, args.rate, args.kbps * 1000, source_rate=source_rate)
args.wav.with_suffix(".mlpc").write_bytes(data)

y, header = mdctlpc.decode(data)  # post-filter and mastering on
mdctlpc.write_wav(args.wav.with_suffix(".decoded.wav"), y, header.rate)

pcm_bytes = x.size * 2  # 16-bit PCM at the codec's rate
print(
    f"{header.seconds:.1f} s at {header.rate} Hz, {header.kbps:.2f} kbps: "
    f"{len(data)} bytes, {pcm_bytes / len(data):.0f}x smaller than 16-bit PCM"
)
