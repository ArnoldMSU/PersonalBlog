"""Checks the echo canceller and noise suppression (codec/aec.c) on a simulated call.

    python tools/aec_check.py ../data/clips [24000]   # needs build/aec_cli

The far end talks, then the near end answers, twice. The microphone picks up the near
talker, the far talker's voice from the speakers through a simulated room (60 ms
device delay, 250 ms reverberation) and a little noise. Printed per answer: PESQ of
the near talker against the clean recording, and how much of the far talker's echo is
left, in dB against the microphone, during the turn before it.
"""

import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from pesq import pesq
from scipy.signal import fftconvolve, resample_poly

CLI = pathlib.Path(__file__).resolve().parent.parent / "build" / "aec_cli"
RATE = 16000
FLAGS = {"no processing": None, "noise only": 2, "echo + noise": 3}


def room(rng, delay=0.06, rt60=0.25, length=0.3):
    """A speaker-to-microphone path: direct sound after `delay`, then a decaying tail."""
    t = np.arange(int(length * RATE)) / RATE
    h = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    h[: int(delay * RATE)] = 0
    h[int(delay * RATE)] += 4  # the direct path from speaker to microphone
    return h / np.sqrt(np.sum(h**2)) * 0.5


def main(clips: str, rate: str = "16000") -> None:
    global RATE
    RATE = int(rate)  # the clips are 16 kHz; at 24 kHz they are resampled up
    rng = np.random.default_rng(1)
    up = (lambda v: resample_poly(v, 3, 2)) if RATE == 24000 else (lambda v: v)
    to16 = (lambda v: resample_poly(v, 2, 3)) if RATE == 24000 else (lambda v: v)
    load = lambda name: up(sf.read(pathlib.Path(clips) / f"{name}.wav")[0] * 0.3)
    turns = [
        (load("en-male"), load("en-female")),
        (load("en-male-2"), load("en-female-2")),
    ]
    ref = np.concatenate([v for f, n in turns for v in (f, np.zeros(len(n)))])
    near = np.concatenate([v for f, n in turns for v in (np.zeros(len(f)), n)])
    mic = (
        near
        + fftconvolve(ref, room(rng))[: len(ref)]
        + 0.002 * rng.standard_normal(len(ref))
    )
    spans, at = [], 0
    for f, n in turns:
        spans.append((at, at + len(f), at + len(f) + len(n)))
        at += len(f) + len(n)

    with tempfile.TemporaryDirectory() as tmp:
        m, r, o = (pathlib.Path(tmp, f"{x}.f32") for x in "mro")
        mic.astype(np.float32).tofile(m)
        ref.astype(np.float32).tofile(r)
        for name, flags in FLAGS.items():
            y = mic
            if flags is not None:
                subprocess.run(
                    [CLI, m, r, o, "300", str(flags), str(RATE)],
                    check=True,
                    capture_output=True,
                )
                y = np.fromfile(o, np.float32)[: len(mic)].astype(np.float64)
            cells = []
            for a, b, c in spans:
                left = 10 * np.log10(np.mean(y[a:b] ** 2) / np.mean(mic[a:b] ** 2))
                cells.append(
                    f"PESQ {pesq(16000, to16(near[b:c]), to16(y[b:c]), 'wb'):.2f}, "
                    f"echo {left:6.1f} dB"
                )
            print(f"{name:14}  " + "   |   ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
