"""Runs 24 kHz clips through released neural codecs and writes the decoded audio.

    python run_codecs.py encodec mimi --clips clips --out out
    python run_codecs.py qwen --clips clips --out out      # needs: pip install qwen-tts

Every codec goes through its own indices, so the bitrate is counted from what is sent:
frames per second x indices per frame x bits per index.
"""

import argparse
import math
from pathlib import Path

import soundfile as sf
import torch

RATE = 24000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def kbps(codes, entries, samples):
    """Bitrate of integer codes with `entries` values each."""
    return codes.numel() * math.log2(entries) / (samples / RATE) / 1000


def encodec(repo="facebook/encodec_24khz"):
    from transformers import EncodecModel

    model = EncodecModel.from_pretrained(repo).to(DEVICE).eval()

    def run(x, rate):
        enc = model.encode(x[None, None], bandwidth=rate)
        y = model.decode(enc.audio_codes, enc.audio_scales)[0]
        return y[0, 0], kbps(enc.audio_codes, model.config.codebook_size, len(x))

    return {f"encodec-{r:g}": lambda x, r=r: run(x, r) for r in (1.5, 3.0, 6.0)}


def mimi(repo="kyutai/mimi"):
    from transformers import MimiModel

    model = MimiModel.from_pretrained(repo).to(DEVICE).eval()

    def run(x, count):
        codes = model.encode(x[None, None], num_quantizers=count).audio_codes
        y = model.decode(codes).audio_values
        return y[0, 0], kbps(codes, model.config.codebook_size, len(x))

    return {f"mimi-{n}": lambda x, n=n: run(x, n) for n in (8, 16)}


def qwen(repo="Qwen/Qwen3-TTS-Tokenizer-12Hz"):
    from qwen_tts import Qwen3TTSTokenizer

    model = Qwen3TTSTokenizer.from_pretrained(repo, device_map=DEVICE)

    def run(x):
        enc = model.encode(x.cpu().numpy(), sr=RATE)
        y = torch.as_tensor(model.decode(enc)[0][0])
        return y, kbps(enc.audio_codes[0], 2048, len(x))

    return {"qwen-12hz": run}


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("codecs", nargs="+", choices=["encodec", "mimi", "qwen"])
    args.add_argument("--clips", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--weights", type=Path, help="folder with <codec>/ checkpoints")
    args = args.parse_args()
    for name in args.codecs:
        load = globals()[name]
        runs = load(str(args.weights / name)) if args.weights else load()
        for label, run in runs.items():
            for path in sorted(args.clips.glob("*.wav")):
                x, rate = sf.read(path, dtype="float32")
                assert rate == RATE, f"{path} is {rate} Hz"
                y, sent = run(torch.from_numpy(x).to(DEVICE))
                y = y.float().cpu()[: len(x)]
                y = torch.nn.functional.pad(y, (0, len(x) - len(y)))
                target = args.out / label / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                sf.write(target, y.numpy(), RATE, subtype="FLOAT")
                print(f"{label:12s} {path.stem:28s} {sent:5.2f} kbps", flush=True)


if __name__ == "__main__":
    main()
