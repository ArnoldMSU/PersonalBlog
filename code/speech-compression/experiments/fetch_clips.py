"""Downloads the speech clips used in the write-up.

English: LibriTTS-R (studio-restored audiobook speech, CC BY 4.0), dev-clean.
Other languages: Multilingual LibriSpeech (audiobooks, CC BY 4.0), dev, cut at pauses.
Clips were picked by noise floor (loud vs quiet frames) and by looking at spectrograms.

    python fetch_clips.py   # writes data/clips/*.wav (16 kHz) and data/clips/sources.json
"""

import io
import json
import pathlib
import urllib.request

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "clips"
ROWS = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}&offset={i}&length=1"

ENGLISH = [  # (name, LibriTTS-R dev-clean row, speaker label)
    ("en-male", 835, "male"),
    ("en-female", 386, "female"),
    ("en-male-2", 1136, "male"),
    ("en-female-2", 1195, "female"),
]
OTHER = [  # (name, MLS config, dev row, language)
    ("de", "german", 32, "German"),
    ("es", "spanish", 48, "Spanish"),
    ("it", "italian", 28, "Italian"),
]


def row(ds, cfg, split, i):
    with urllib.request.urlopen(
        ROWS.format(ds=ds, cfg=cfg, split=split, i=i), timeout=60
    ) as r:
        return json.load(r)["rows"][0]["row"]


def audio(src):
    with urllib.request.urlopen(src, timeout=60) as r:
        x, sr = sf.read(io.BytesIO(r.read()))
    x = x.mean(1) if x.ndim > 1 else x
    return resample_poly(x, 16000, sr) if sr != 16000 else x


def cut_at_pauses(x, rate=16000, lo=5.0, hi=7.0):
    """Start at the first pause, end at the last pause 5-7 s later; trim silence at both
    ends."""
    hop = rate // 100
    e = 10 * np.log10(
        np.array(
            [np.mean(x[i : i + 2 * hop] ** 2) for i in range(0, len(x) - 2 * hop, hop)]
        )
        + 1e-12
    )
    quiet = np.where(e < np.percentile(e, 10) + 6)[0]
    s = quiet[0]
    ends = [k for k in quiet if lo * 100 <= k - s <= hi * 100]
    y = x[s * hop : ends[-1] * hop]
    loud = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]
    return y[max(0, loud[0] - rate // 10) : loud[-1] + rate // 10]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    for name, i, sex in ENGLISH:
        r = row("mythicinfinity/libritts_r", "clean", "dev.clean", i)
        sf.write(
            OUT / f"{name}.wav", audio(r["audio"][0]["src"]), 16000, subtype="PCM_16"
        )
        sources.append(
            {
                "file": f"{name}.wav",
                "lang": "English",
                "speaker": sex,
                "text": r["text_original"],
                "source": f"LibriTTS-R dev-clean {r['id']}",
                "license": "CC BY 4.0",
            }
        )
    for name, cfg, i, lang in OTHER:
        r = row("facebook/multilingual_librispeech", cfg, "dev", i)
        sf.write(
            OUT / f"{name}.wav",
            cut_at_pauses(audio(r["audio"][0]["src"])),
            16000,
            subtype="PCM_16",
        )
        sources.append(
            {
                "file": f"{name}.wav",
                "lang": lang,
                "speaker": r["speaker_id"],
                "text": None,
                "source": f"Multilingual LibriSpeech {cfg} dev, row {i}",
                "license": "CC BY 4.0",
            }
        )
    (OUT / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=1))
    print(len(sources), "clips")


if __name__ == "__main__":
    main()
