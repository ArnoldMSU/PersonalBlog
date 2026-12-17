"""The listening board at the top of the write-up: one 16 kHz clip through every codec
at its lowest good rate, with Opus and G.722 (through ffmpeg) as references.

    python make_board.py   # after fetch_clips.py; needs ffmpeg with libopus

Quality is the mean over the four test speakers: PESQ-WB (ITU-T P.862.2, 1 to 4.64)
and STOI (0 to 1), both higher is better. Writes audio board-*.wav and data/board.json.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from make_assets import DATA, load, numpy, save
from make_coders import wavelet_codec
from make_wideband import NAMES, WB, dct_lpc_wb, mdct_wb, quality_wb

from codecflow import PCM, Frames, MuLaw

DEMO = "en-female"


def ffmpeg(x, args, ext):
    """Encode and decode one clip with ffmpeg; returns the decoded 16 kHz signal."""
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d, "in.wav"), Path(d, f"enc.{ext}"), Path(d, "out.wav")
        sf.write(src, x, WB, subtype="PCM_16")
        run = ["ffmpeg", "-loglevel", "error", "-y", "-i"]
        subprocess.run([*run, str(src), *args, str(enc)], check=True)
        subprocess.run([*run, str(enc), "-ar", str(WB), "-ac", "1", str(dec)], check=True)
        y, sr = sf.read(dec)
    assert sr == WB
    return y[: len(x)]


def opus(kbps):
    args = ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip"]
    return lambda x: ffmpeg(x, args, "opus")


def g722(x):
    return ffmpeg(x, ["-c:a", "g722", "-ar", str(WB)], "g722")


def ours(codec):
    return lambda x: numpy(codec(x, WB).audio)[: len(x)]


CODECS = [  # (slug, label, note, kbps, coder); sorted by kbps, high to low
    ("mulaw", "μ-law PCM", "waveform, ours", 128, ours(Frames(320) >> PCM(MuLaw(8)))),
    ("g722", "G.722", "ITU-T standard: ADPCM in two bands", 64, g722),
    (
        "wax",
        "WAX",
        "wavelet + adaptive bits, ours",
        48,
        ours(wavelet_codec(kbps=48, levels=4, frame=320)),
    ),
    ("mdct", "MDCT transform coder", "transform, ours", 32, ours(mdct_wb(32))),
    (
        "mdctlpc-32",
        "MDCT-domain LPC",
        "transform + vocal tract, ours",
        32,
        ours(dct_lpc_wb(32)),
    ),
    ("opus-24", "Opus", "libopus, VoIP mode", 24, opus(24)),
    (
        "mdctlpc-24",
        "MDCT-domain LPC",
        "transform + vocal tract, ours",
        24,
        ours(dct_lpc_wb(24)),
    ),
    ("opus-16", "Opus", "libopus, VoIP mode", 16, opus(16)),
    ("opus-12", "Opus", "libopus, VoIP mode", 12, opus(12)),
]


def mean(rows, k):
    return round(float(np.mean([r[k] for r in rows])), 2 if k == "pesq" else 3)


def main():
    clips = {n: load(n, WB) for n in NAMES}
    x = clips[DEMO]
    out = [
        {
            "slug": "orig",
            "label": "Original",
            "note": "16-bit PCM, 16 kHz",
            "kbps": None,
            "src": save("board-orig", x, WB),
        }
    ]
    for slug, label, note, kbps, coder in CODECS:
        q = [quality_wb(c, coder(c)) for c in clips.values()]
        row = {
            "slug": slug,
            "label": label,
            "note": note,
            "kbps": kbps,
            "pesq": mean(q, "pesq"),
            "stoi": mean(q, "stoi"),
            "ref": "ours" not in note,
            "src": save(f"board-{slug}", coder(x), WB),
        }
        out.append(row)
        print(row, flush=True)
    (DATA / "board.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
