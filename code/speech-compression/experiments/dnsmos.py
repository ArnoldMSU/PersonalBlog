"""DNSMOS P.835: a no-reference estimate of how natural speech sounds, from Microsoft's
DNS Challenge (Reddy et al., ICASSP 2022). It needs no original: a network trained on
listening tests predicts three 1-to-5 scores for a 16 kHz clip:

    SIG   the speech itself: natural or distorted (buzz, roughness, artifacts)
    BAK   the background: clean or noisy (hiss, noise fill)
    OVRL  the overall impression

The model (sig_bak_ovr.onnx) is downloaded once from the DNS Challenge repository.
Clips are scored on 9.01 s windows, shorter clips are repeated, 8 kHz clips are
upsampled first; scores are the mean over 1 s hops, mapped by the published
polynomials.
"""

import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

URL = (
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/"
    "DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)
MODEL = Path(__file__).resolve().parents[1] / "data" / "train" / "sig_bak_ovr.onnx"
RATE, SECONDS = 16000, 9.01
POLY = {  # raw network output -> MOS, from the reference script (not personalized)
    "sig": (-0.08397278, 1.22083953, 0.0052439),
    "bak": (-0.13166888, 1.60915514, -0.39604546),
    "ovrl": (-0.06766283, 1.11546468, 0.04602535),
}
_session = None


def _model():
    global _session
    if _session is None:
        import onnxruntime as ort

        if not MODEL.exists():
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, MODEL)
        _session = ort.InferenceSession(str(MODEL))
    return _session


def dnsmos(y, rate):
    """{'sig', 'bak', 'ovrl'} for one clip, each from 1 (bad) to 5 (excellent)."""
    y = np.asarray(y, dtype=np.float64)
    if rate != RATE:
        y = resample_poly(y, RATE, rate)
    n = int(SECONDS * RATE)
    while len(y) < n:
        y = np.concatenate([y, y])
    starts = range(0, len(y) - n + 1, RATE)
    batch = np.stack([y[s : s + n] for s in starts]).astype(np.float32)
    raw = _model().run(None, {"input_1": batch})[0].mean(0)
    return {k: round(float(np.polyval(POLY[k], v)), 2) for k, v in zip(POLY, raw)}
