"""Run on Modal: data prep on CPU, then two architectures in parallel, one GPU each.

    modal run modal_app.py::prep                       # CPU, ~1 h: LibriTTS-R -> 6k and 2k features
    modal run modal_app.py::compare --rate 6k          # GRU and retention side by side, 1 GPU each
    modal volume get speech-codec mdct/eval ./eval     # audio + metrics back

Public data only (LibriTTS-R, CC BY 4.0). Volume "speech-codec": raw/, mdct/data, mdct/runs, mdct/eval.
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
V = "/vol"
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1")
         .pip_install("torch==2.5.1", "numpy<2", "scipy", "soundfile", "pystoi", "tensorboard",
                      "pyarrow<20", "huggingface_hub", "setuptools>=77")
         .run_commands("pip install --no-build-isolation pesq")
         .add_local_dir(HERE, "/app", ignore=["__pycache__", "*.pyc", "runs", "eval", "data"]))
vol = modal.Volume.from_name("speech-codec", create_if_missing=True)
app = modal.App("speech-codec-mdct", image=image)
GPU, HOURS = "RTX-PRO-6000", 6


def sh(cmd):
    import subprocess
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")


@app.function(volumes={V: vol}, cpu=16, memory=32768, timeout=4 * 3600)
def prep():
    raw = f"{V}/raw/libritts_r"
    sh(f"python scripts/fetch_libritts_r.py --splits train.clean.100 test.clean --out {raw}")
    vol.commit()
    for rate in ("6k", "2k"):
        sh(f"python prep.py --src {raw}/train.clean.100 --out {V}/mdct/data/{rate} --rate {rate} --workers 16")
        vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=8, memory=32768, timeout=HOURS * 3600)
def train(arch: str, rate: str = "6k", steps: int = 100000):
    run = f"{arch}-{rate}"
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    ck = f"{V}/mdct/runs/{run}/last.pt"
    sh(f"python train.py --data {V}/mdct/data/{rate} --arch {arch} --out {V}/mdct/runs/{run} "
       f"--steps {steps} --gan-start {int(steps * 0.4)} --batch 32 --workers 6 "
       f"$( [ -f {ck} ] && echo --resume {ck} )")
    vol.commit()
    clips = " ".join(sorted(str(p) for p in Path(f"{V}/raw/libritts_r/test.clean").glob("*.flac"))[:16])
    sh(f"python eval.py --ckpt {ck} --rate {rate} --clips {clips} --out {V}/mdct/eval/{run}")
    vol.commit()


@app.local_entrypoint()
def compare(rate: str = "6k", steps: int = 100000):
    """Both backbones at once, each on its own GPU."""
    calls = [train.spawn(arch, rate, steps) for arch in ("gru", "retention")]
    for c in calls:
        c.get()
