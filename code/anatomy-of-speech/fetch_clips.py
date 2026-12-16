"""Download short, openly licensed speech clips used across the speech-compression series.

Source: Google FLEURS (CC BY 4.0), read Wikipedia sentences in 100+ languages,
fetched one row at a time through the Hugging Face datasets-server API (no full download).
Clips are resampled to 16 kHz mono WAV and written to data/clips/ with a sources.json
holding the transcript, speaker gender and licence for attribution.

    python fetch_clips.py
"""

import io
import json
import pathlib
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

API = "https://datasets-server.huggingface.co/rows?dataset=google/fleurs&config={cfg}&split={split}&offset={off}&length=20"
# language config -> label used on the blog
LANGS = {
    "en_us": "English",
    "ru_ru": "Russian",
    "de_de": "German",
    "fr_fr": "French",
    "es_419": "Spanish",
    "cmn_hans_cn": "Mandarin",
}
OUT = pathlib.Path(__file__).parent / "data" / "clips"
MIN_S, MAX_S = 3.5, 7.0  # short clips: easy to listen to, light to host


def rows(cfg, split, off):
    with urllib.request.urlopen(API.format(cfg=cfg, split=split, off=off), timeout=60) as r:
        return json.load(r)["rows"]


def audio(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        x, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = OUT / "sources.json"
    sources = json.loads(index.read_text()) if index.exists() else []
    have = {s["file"] for s in sources}
    for cfg, lang in LANGS.items():
        tag = cfg.split("_")[0]
        wanted = {k: g for k, g in {0: "male", 1: "female"}.items() if f"{tag}-{g}.wav" not in have}
        if not wanted:
            continue
        for off in range(0, 400, 20):
            try:
                batch = rows(cfg, "validation", off)
            except urllib.error.HTTPError:  # past the end of the split
                break
            for item in batch:
                r = item["row"]
                dur = r["num_samples"] / 16000
                if r["gender"] not in wanted or not MIN_S <= dur <= MAX_S:
                    continue
                gender = wanted.pop(r["gender"])
                x = audio(r["audio"][0]["src"])
                x = 0.9 * x / (np.abs(x).max() + 1e-9)  # peak-normalise
                name = f"{cfg.split('_')[0]}-{gender}"
                sf.write(OUT / f"{name}.wav", x, 16000, subtype="PCM_16")
                sources.append({
                    "file": f"{name}.wav", "language": lang, "gender": gender,
                    "text": r["raw_transcription"], "seconds": round(len(x) / 16000, 2),
                    "source": f"google/fleurs ({cfg}, validation, id {r['id']})",
                    "license": "CC BY 4.0",
                })
                index.write_text(json.dumps(sources, ensure_ascii=False, indent=2))
                print("saved", name, f"{dur:.1f}s")
                if not wanted:
                    break
            if not wanted:
                break
    index.write_text(json.dumps(sources, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
