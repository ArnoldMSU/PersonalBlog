"""The AMR-style post chain with a learned part: inside every frame's postfilter, a
correction curve computed from that frame's envelope by one small matrix (32 × 32)
plus a fixed EQ (32 values), learned once for all speech, so it costs no bits.

    H_t = A(z/0.55)/A(z/0.70) · comb_t · exp(M·e_t + q)

e_t is the frame's log envelope at 32 frequencies, M and q are learned. One (M, q) per
sample rate and coder, shared by 16, 12 and 8 kbps, fitted on 40 LibriTTS-R training
utterances (log-spectral distance after the gain control), tested on the four
dev-clean speakers. Also writes A/B clips with real AMR (opencore-amr, vo-amrwbenc,
built from source; set AMR_BIN) and a mastered version.

    python make_learned_post.py               # writes data/learned_post.json
    python make_learned_post.py --clips DIR
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from codecflow.post import BANDS, agc, analysis, learned_curve
from make_assets import DATA, load, numpy
from make_fixed_post import CODERS, FILTERS, decoded, utterances
from make_grid import KBPS, SETUPS, score
from make_wideband import NAMES

from codecflow import master, postprocess

AMR_BIN = Path(os.environ.get("AMR_BIN", "/tmp/amr/prefix/bin"))
AMR_MODES = {"nb": {12: 12200, 8: 7950}, "wb": {16: 15850, 12: 12650, 8: 8850}}


def order(rate):
    return 10 if rate == 8000 else 16


def frames_of(y, x, rate):
    """Training frames of one clip: STFT, postfilter, envelope features, target |X|."""
    s = np.sqrt(np.mean(x**2)) + 1e-9
    S, H, feats, sh = analysis(y / s, rate, order(rate))
    X = torch.stft(
        torch.tensor(x / s),
        sh["n_fft"],
        sh["hop"],
        sh["win"],
        sh["w"],
        return_complex=True,
    ).T
    return S, H, feats, X.abs()


def fit(clips, rate, steps=300):
    S, H, F, X = (torch.cat(v) for v in zip(*[frames_of(y, x, rate) for y, x in clips]))
    learned = {
        "mix": torch.zeros(BANDS, BANDS, dtype=F.dtype, requires_grad=True),
        "eq": torch.zeros(BANDS, dtype=F.dtype, requires_grad=True),
    }
    opt = torch.optim.Adam(learned.values(), 1e-2)
    floor = 1e-2
    for step in range(steps):
        P = agc(S, S * H * torch.exp(learned_curve(F, learned, H.shape[1])))
        loss = (torch.log(P.abs() + floor) - torch.log(X + floor)).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"  step {step} loss {loss.item():.4f}", flush=True)
    return {k: v.detach() for k, v in learned.items()}


def amr(x, tag, bps):
    """Real AMR-NB / AMR-WB through the reference encoder and decoder."""
    env = dict(os.environ, LD_LIBRARY_PATH=str(AMR_BIN.parent / "lib"))
    rate = SETUPS[tag][0]
    with tempfile.TemporaryDirectory() as d:
        src, enc, out = Path(d, "in.wav"), Path(d, "x.amr"), Path(d, "out.wav")
        sf.write(src, 0.7 * x / np.abs(x).max(), rate, subtype="PCM_16")
        kind = "amrwb" if tag == "wb" else "amrnb"
        run = dict(check=True, env=env, capture_output=True)
        subprocess.run([AMR_BIN / f"{kind}-enc", "-r", str(bps), src, enc], **run)
        subprocess.run([AMR_BIN / f"{kind}-dec", enc, out], **run)
        y, _ = sf.read(out)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def main(clips=None):
    rows = []
    for tag, (rate, *_, demo) in SETUPS.items():
        xs_train = utterances(tag)
        xs = {n: load(n, rate) for n in NAMES}
        for coder, make in CODERS.items():
            dec = decoded(tag, coder)
            print(tag, coder, "fitting", flush=True)
            pairs = [(y, x) for kb in KBPS for y, x in zip(dec[kb], xs_train)]
            learned = fit(pairs, rate)
            torch.save(learned, FILTERS / f"{tag}-{coder}-learned-amr.pt")
            for kb in KBPS:
                codec = make(tag, kb)
                ys = {n: numpy(codec(x, rate).audio)[: len(x)] for n, x in xs.items()}
                o = order(rate)
                outs = {
                    "none": ys,
                    "amr": {n: postprocess(y, rate, o, tilt=0) for n, y in ys.items()},
                    "learned": {
                        n: postprocess(y, rate, o, tilt=0, learned=learned)
                        for n, y in ys.items()
                    },
                }
                outs["learned + master"] = {
                    n: master(y, rate) for n, y in outs["learned"].items()
                }
                row = {"rate": tag, "coder": coder, "kbps": kb}
                for k, v in outs.items():
                    q = [score(xs[n], numpy(v[n])[: len(xs[n])], rate) for n in xs]
                    row[k] = round(float(np.mean(q)), 2)
                bps = AMR_MODES[tag].get(kb)
                if bps and coder == "pulses":
                    ref = {n: amr(x, tag, bps) for n, x in xs.items()}
                    row[f"real AMR {bps / 1000:g}k"] = round(
                        float(np.mean([score(xs[n], ref[n], rate) for n in xs])), 2
                    )
                    outs["real-amr"] = ref
                rows.append(row)
                print(row, flush=True)
                if clips and coder == "pulses":
                    for k in ("none", "amr", "learned", "learned + master", "real-amr"):
                        if k not in outs:
                            continue
                        z = numpy(outs[k][demo])
                        name = k.replace(" + ", "-")
                        path = f"{clips}/{tag}-{kb}k-{name}.wav"
                        sf.write(path, 0.9 * z / np.abs(z).max(), rate)
    (DATA / "learned_post.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--clips" else None)
