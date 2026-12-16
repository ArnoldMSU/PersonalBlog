"""Wideband (16 kHz) versions of the coders, for the wideband section of the write-up.

    python make_wideband.py      # after fetch_clips.py; about three minutes

Each codec is shown at the lowest bitrate where wideband PESQ stays near 3.3 or better.
Writes audio wb-*.wav and data/wideband.json (table rows and clips).
"""

import json

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.signal import resample_poly

from codecflow import (
    ADPCM,
    PCM,
    AdaptiveDelta,
    Codec,
    Frames,
    LogUniform,
    MDCTCoder,
    MuLaw,
    Wavelet,
)
from make_assets import DATA, load, save

WB = 16000
NAMES = ["en-male", "en-female", "en-male-2", "en-female-2"]
DEMO = "en-female"


# --------------------------------------------------------------------------------------
# Codecs at 16 kHz: frames of 20 ms are 320 samples
# --------------------------------------------------------------------------------------
def mdct_wb(kbps: float) -> Codec:
    stage = MDCTCoder(hop=320, kbps=kbps)
    return Codec([stage], "MDCT transform coder")


def wavelet_wb(bits=(6, 5, 4, 4, 2)) -> Codec:
    scale = LogUniform(5, 1e-4, 2.0)  # 5-bit log RMS
    coder = AdaptiveDelta(
        bits, modes=("pcm",) * 5, frame=320, scale_quant=scale
    )
    split = Wavelet("db5", levels=4)  # 0–0.5, 0.5–1, 1–2, 2–4, 4–8 kHz
    return (split >> coder).named("Wavelet + adaptive quantizer")


CODECS = [  # (slug, codec, family)
    ("mulaw", (Frames(320) >> PCM(MuLaw(8))).named("μ-law PCM"), "waveform"),
    ("adpcm", (Frames(320) >> ADPCM(4)).named("ADPCM (IMA)"), "waveform"),
    ("wavelet", wavelet_wb(), "waveform"),
    ("mdct", mdct_wb(32), "transform"),
]


# --------------------------------------------------------------------------------------
# Measure and write
# --------------------------------------------------------------------------------------
def quality_wb(x, y):
    y = y[: len(x)]
    return {
        "stoi": round(float(stoi(x, y, WB)), 3),
        "pesq": round(float(pesq(WB, x, y, "wb")), 2),
    }


def main():
    clips = {n: load(n, WB) for n in NAMES}
    rows, audio = [], []
    x = clips[DEMO]
    audio.append({"label": "Original, 16 kHz", "src": save("wb-orig", x, WB)})
    narrow = resample_poly(resample_poly(x, 1, 2), 2, 1)[: len(x)]
    src = save("wb-nb", narrow, WB)
    audio.append({"label": "Same clip at 8 kHz", "meta": "telephone band", "src": src})
    for slug, codec, family in CODECS:
        q = [quality_wb(c, codec(c, WB).audio) for c in clips.values()]
        kbps = codec(x, WB).kbps
        row = {
            "codec": codec.name,
            "family": family,
            "kbps": round(float(kbps), 1),
            "pesq": round(float(np.mean([v["pesq"] for v in q])), 2),
            "stoi": round(float(np.mean([v["stoi"] for v in q])), 3),
        }
        rows.append(row)
        y = codec(x, WB).audio[: len(x)]
        src = save(f"wb-{slug}", y, WB)
        audio.append({"label": codec.name, "meta": f"{row['kbps']:g} kbps", "src": src})
        print(slug, row, flush=True)
    out = {"rows": rows, "audio": audio}
    (DATA / "wideband.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
