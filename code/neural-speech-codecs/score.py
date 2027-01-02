"""Scores decoded 24 kHz clips against their originals.

    python score.py --clips clips --out out      # out/<codec>/<clip>.wav from run_codecs.py

PESQ (wideband) and STOI are computed at 16 kHz. Level and lag catch a codec that is too quiet
or shifted in time, which would make its PESQ meaningless.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from pesq import pesq
from pystoi import stoi
from scipy.signal import correlate, resample_poly


def score(x, y):
    """PESQ-WB, STOI, level difference in dB and lag in samples of y against x."""
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    lag = int(np.abs(correlate(y, x, "full", method="fft")).argmax() - (n - 1))
    level = 20 * np.log10(np.std(y) / np.std(x))
    a, b = resample_poly(x, 2, 3), resample_poly(y, 2, 3)
    return pesq(16000, a, b, "wb"), stoi(a, b, 16000), level, lag


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--clips", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args = args.parse_args()
    clips = sorted(args.clips.glob("*.wav"))
    print(f"{'codec':14s} PESQ   STOI  level, dB  lag")
    for folder in sorted(p for p in args.out.iterdir() if p.is_dir()):
        rows = [score(sf.read(c)[0], sf.read(folder / c.name)[0]) for c in clips]
        q, s, level, lag = np.mean(rows, 0)
        print(f"{folder.name:14s} {q:.2f}  {s:.3f}  {level:+.1f}       {lag:+.1f}")


if __name__ == "__main__":
    main()
