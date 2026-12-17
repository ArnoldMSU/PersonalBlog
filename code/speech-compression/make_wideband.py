"""Wideband (16 kHz) versions of the coders, for the wideband section of the write-up.

    python make_wideband.py      # after fetch_clips.py; about three minutes

Each codec plays on the 16 kHz grid (64, 48, 32 kbps) at its lowest good rate.
Writes audio wb-*.wav and data/wideband.json (table rows and clips).
"""

import json

import numpy as np
from codecflow.stages import DCTLPC
from make_assets import DATA, load, numpy, save
from make_coders import lsf_vq, wavelet_codec
from pesq import pesq
from pystoi import stoi
from scipy.signal import resample_poly

from codecflow import (
    ADPCM,
    PCM,
    Codec,
    Frames,
    LogUniform,
    MDCTCoder,
    MuLaw,
)

WB = 16000
NAMES = ["en-male", "en-female", "en-male-2", "en-female-2"]
DEMO = "en-female"


# --------------------------------------------------------------------------------------
# Codecs at 16 kHz: frames of 20 ms are 320 samples
# --------------------------------------------------------------------------------------
def mdct_wb(kbps: float) -> Codec:
    stage = MDCTCoder(hop=320, kbps=kbps)
    return Codec([stage], "MDCT transform coder")


def dct_lpc_wb(kbps: float, transform: str = "mdct") -> Codec:
    # One gain per frame is not enough at 16 kHz: U/g peaks at 15-18 and the 6-bit
    # quantizer overloads (PESQ-WB 2.7 even at 200 kbps). 16 band gains of 5 bits keep
    # U flat for 80 bits a frame.
    stage = DCTLPC(
        hop=320,
        kbps=kbps,
        lpc_quant=lsf_vq("wb-30"),
        gain_quant=LogUniform(5, 1e-5, 10.0),
        shape=1.6,
        noise_fill=0.5,
        bands=16,
        transform=transform,
    )
    name = "MDCT-domain LPC" if transform == "mdct" else "Block-DCT LPC"
    return Codec([stage], name)


CODECS = [  # (slug, codec, family, kbps), on the 16 kHz grid 64 / 48 / 32 / 24 kbps
    ("mulaw", (Frames(320) >> PCM(MuLaw(8))).named("μ-law PCM"), "waveform", 128),
    ("adpcm", (Frames(320) >> ADPCM(4)).named("ADPCM (IMA)"), "waveform", 64),
    ("wavelet", wavelet_codec(kbps=48, levels=4, frame=320), "waveform", 48),
    ("mdct", mdct_wb(32), "transform", 32),
    ("dctlpc", dct_lpc_wb(32), "transform", 32),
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
    for slug, codec, family, kbps in CODECS:
        q = [quality_wb(c, numpy(codec(c, WB).audio)) for c in clips.values()]
        row = {
            "codec": codec.name,
            "family": family,
            "kbps": kbps,
            "pesq": round(float(np.mean([v["pesq"] for v in q])), 2),
            "stoi": round(float(np.mean([v["stoi"] for v in q])), 3),
        }
        rows.append(row)
        y = numpy(codec(x, WB).audio)[: len(x)]
        src = save(f"wb-{slug}", y, WB)
        audio.append({"label": codec.name, "meta": f"{row['kbps']:g} kbps", "src": src})
        print(slug, row, flush=True)
    out = {"rows": rows, "audio": audio}
    (DATA / "wideband.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
