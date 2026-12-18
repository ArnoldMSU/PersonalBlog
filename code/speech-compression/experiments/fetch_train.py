"""Downloads training speech for the LSF codebooks: utterances of LibriTTS-R
train-clean-100 (CC BY 4.0), spread evenly over the split so that every speaker is in
it. No speaker of the test clips (dev-clean) is in train-clean-100.

    python fetch_train.py   # writes data/train/train.npz (8 and 16 kHz, float32)
"""

import io
import json
import pathlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "train"
ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=mythicinfinity/libritts_r"
    "&config=clean&split=train.clean.100&offset={i}&length=1"
)
TOTAL, COUNT = 33232, 1500


def get(url, tries=6):
    """GET with backoff: the server limits the request rate."""
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2**t)


def fetch(i):
    try:
        row = json.loads(get(ROWS.format(i=i)))["rows"][0]["row"]
        x, sr = sf.read(io.BytesIO(get(row["audio"][0]["src"])))
        x = x.mean(1) if x.ndim > 1 else x
        return row["speaker_id"], resample_poly(x, 16000, sr).astype(np.float32)
    except Exception as e:  # skip a row that fails, keep the rest
        print("skip", i, e)
        return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = np.linspace(0, TOTAL - 1, COUNT).astype(int)
    with ThreadPoolExecutor(3) as pool:
        got = [g for g in pool.map(fetch, rows) if g is not None]
    wb = [x for _, x in got]
    nb = [resample_poly(x, 1, 2).astype(np.float32) for x in wb]
    lens = np.array([len(x) for x in wb])
    np.savez(
        OUT / "train.npz",
        wb=np.concatenate(wb),
        nb=np.concatenate(nb),
        lens=lens,
        speakers=np.array([s for s, _ in got]),
    )
    print(
        len(got),
        "utterances,",
        round(lens.sum() / 16000 / 3600, 2),
        "hours,",
        len(set(s for s, _ in got)),
        "speakers",
    )


if __name__ == "__main__":
    main()
