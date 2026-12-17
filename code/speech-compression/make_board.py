"""The listening boards of the write-up: one clip through every codec, at 16 kHz (top of
the post) and at 8 kHz (experiments), with Opus, G.722 (through ffmpeg) and AMR
(reference encoders, see make_learned_post.py) as references. Our lowest rates are the
MDCT-LPC pulse coder with the AMR-style post-filter and mastering (make_master.py, v4).
Every clip is written at the same loudness, -23 dBFS RMS. Scores: PESQ and STOI
against the original, and DNSMOS OVRL (dnsmos.py), which needs no original and rates
how natural the clip sounds.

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
import torch
from dnsmos import dnsmos
from make_assets import AUDIO, DATA, SR, load, numpy, quality
from make_coders import wavelet_codec
from make_fixed_post import CODERS, FILTERS
from make_learned_post import amr, order
from make_master import VERSIONS
from make_wideband import NAMES, WB, dct_lpc_wb, mdct_wb, quality_wb

from codecflow import PCM, Frames, MuLaw, master, postprocess

DEMO = "en-female"


def ffmpeg(x, args, ext, rate=WB):
    """Encode and decode one clip with ffmpeg; returns the decoded signal."""
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d, "in.wav"), Path(d, f"enc.{ext}"), Path(d, "out.wav")
        sf.write(src, x, rate, subtype="PCM_16")
        run = ["ffmpeg", "-loglevel", "error", "-y", "-i"]
        subprocess.run([*run, str(src), *args, str(enc)], check=True)
        subprocess.run(
            [*run, str(enc), "-ar", str(rate), "-ac", "1", str(dec)], check=True
        )
        y, sr = sf.read(dec)
    assert sr == rate
    return y[: len(x)]


def opus(kbps, rate=WB):
    args = ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip"]
    return lambda x: ffmpeg(x, args, "opus", rate)


def g722(x):
    return ffmpeg(x, ["-c:a", "g722", "-ar", str(WB)], "g722")


def ours(codec, rate=WB):
    return lambda x: numpy(codec(x, rate).audio)[: len(x)]


def pulses(tag, kbps):
    """MDCT-LPC with pulses, then the learned AMR-style post-filter and mastering v3."""
    rate = WB if tag == "wb" else SR
    codec = CODERS["pulses"](tag, kbps)
    learned = torch.load(FILTERS / f"{tag}-pulses-learned-amr.pt")

    def run(x):
        y = numpy(codec(x, rate).audio)[: len(x)]
        y = postprocess(y, rate, order(rate), tilt=0, learned=learned)
        return numpy(master(y, rate, **VERSIONS["master-v4"]))[: len(x)]

    return run


def real_amr(tag, bps):
    return lambda x: amr(x, tag, bps)


def save(name, x, rate):
    """Same loudness for every clip (-23 dBFS RMS); no clip peaks above -1 dBFS."""
    x = numpy(x)
    x = x * 10 ** (-23 / 20) / (np.sqrt(np.mean(x**2)) + 1e-12)
    assert np.abs(x).max() < 0.9, name
    sf.write(AUDIO / f"{name}.wav", x, rate, subtype="PCM_16")
    return f"/audio/speech-compression/{name}.wav"


OURS_LOW = "pulses + post-filter + mastering, ours"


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
    ("amrwb-16", "AMR-WB", "3GPP standard, 15.85 kbps", 15.85, real_amr("wb", 15850)),
    ("pulses-16", "MDCT-LPC", OURS_LOW, 16, pulses("wb", 16)),
    ("amrwb-12", "AMR-WB", "3GPP standard, 12.65 kbps", 12.65, real_amr("wb", 12650)),
    ("opus-12", "Opus", "libopus, VoIP mode", 12, opus(12)),
    ("pulses-12", "MDCT-LPC", OURS_LOW, 12, pulses("wb", 12)),
    ("amrwb-8", "AMR-WB", "3GPP standard, 8.85 kbps", 8.85, real_amr("wb", 8850)),
    ("pulses-8", "MDCT-LPC", OURS_LOW, 8, pulses("wb", 8)),
]

CODECS_NB = [  # the same at 8 kHz, the telephone band
    ("mulaw", "μ-law PCM", "G.711, ours", 64, ours(Frames(160) >> PCM(MuLaw(8)), SR)),
    ("pulses-16", "MDCT-LPC", OURS_LOW, 16, pulses("nb", 16)),
    ("amr-12", "AMR", "3GPP standard, 12.2 kbps", 12.2, real_amr("nb", 12200)),
    ("opus-12", "Opus", "libopus, VoIP mode", 12, opus(12, SR)),
    ("pulses-12", "MDCT-LPC", OURS_LOW, 12, pulses("nb", 12)),
    ("opus-8", "Opus", "libopus, VoIP mode", 8, opus(8, SR)),
    ("amr-8", "AMR", "3GPP standard, 7.95 kbps", 7.95, real_amr("nb", 7950)),
    ("pulses-8", "MDCT-LPC", OURS_LOW, 8, pulses("nb", 8)),
    ("amr-6", "AMR", "3GPP standard, 5.9 kbps", 5.9, real_amr("nb", 5900)),
]


def mean(rows, k):
    return round(float(np.mean([r[k] for r in rows])), 3 if k == "stoi" else 2)


def board(codecs, rate, tag, score):
    clips = {n: load(n, rate) for n in NAMES}
    x = clips[DEMO]
    note = f"16-bit PCM, {rate // 1000} kHz"
    out = [{"slug": "orig", "label": "Original", "note": note, "kbps": None}]
    out[0]["dnsmos"] = mean(
        [{"dnsmos": dnsmos(c, rate)["ovrl"]} for c in clips.values()], "dnsmos"
    )
    out[0]["src"] = save(f"{tag}-orig", x, rate)
    for slug, label, note, kbps, coder in codecs:
        q = []
        for c in clips.values():
            y = coder(c)
            q.append({**score(c, y), "dnsmos": dnsmos(y, rate)["ovrl"]})
        row = {
            "slug": slug,
            "label": label,
            "note": note,
            "kbps": kbps,
            "pesq": mean(q, "pesq"),
            "stoi": mean(q, "stoi"),
            "dnsmos": mean(q, "dnsmos"),
            "ref": "ours" not in note,
            "src": save(f"{tag}-{slug}", coder(x), rate),
        }
        out.append(row)
        print(row, flush=True)
    return out


def main():
    nb = board(CODECS_NB, SR, "board-nb", lambda x, y: quality(x, y, SR))
    (DATA / "board_nb.json").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    wb = board(CODECS, WB, "board", quality_wb)
    (DATA / "board.json").write_text(json.dumps(wb, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
