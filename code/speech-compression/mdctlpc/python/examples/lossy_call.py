"""A call, simulated: 20 ms packets, one at a time, with 5 % of them lost.

    python lossy_call.py talk.wav            # -> talk.call.wav

The decoder fills a lost frame by fading out the last spectrum.
"""

import sys
from pathlib import Path

import numpy as np

import mdctlpc

RATE, BPS, LOSS = 16000, 12000, 0.05

wav = Path(sys.argv[1])
x, rate = mdctlpc.read_wav(wav)
x = mdctlpc.resample(x, rate, RATE)

encoder = mdctlpc.Encoder(RATE, BPS)
decoder = mdctlpc.Decoder(RATE, BPS)  # post-filter and mastering on
n = encoder.frame_samples
length = x.size
pad = decoder.delay + -(x.size + decoder.delay) % n  # flush the delay, whole frames
x = np.concatenate([x, np.zeros(pad, np.float32)])

rng = np.random.default_rng(0)
heard, lost = [], 0
for i in range(0, x.size, n):
    packet = encoder.encode(x[i : i + n])  # what goes on the wire
    if rng.random() < LOSS:
        packet, lost = None, lost + 1
    heard.append(decoder.decode(packet))

y = np.concatenate(heard)[decoder.delay :][:length]  # line up with the input
mdctlpc.write_wav(wav.with_suffix(".call.wav"), y, RATE)
size = (mdctlpc.frame_bits(RATE, BPS) + 7) // 8
print(f"{len(heard)} packets of {size} bytes, {lost} lost")
