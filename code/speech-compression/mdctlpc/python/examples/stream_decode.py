"""Decode a large .mlpc file to WAV in constant memory, 64 kB at a time.

python stream_decode.py talk.mlpc talk.wav
"""

import sys
import wave

import numpy as np

import mdctlpc

src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f, wave.open(dst, "wb") as out:
    reader = mdctlpc.Reader(f.read(mdctlpc.HEADER_BYTES))
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(reader.header.rate)

    def put(y: np.ndarray) -> None:
        out.writeframes(np.clip(np.round(y * 32768), -32768, 32767).astype("<i2"))

    while chunk := f.read(1 << 16):
        put(reader.read(chunk))
    put(reader.finish())

print(f"{reader.header.seconds:.1f} s at {reader.header.rate} Hz -> {dst}")
