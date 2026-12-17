"""Run on Modal: data prep on CPU, then two architectures in parallel, one GPU each.

    modal run modal_app.py::prep                       # CPU: LibriTTS-R -> features per bitrate
    modal run modal_app.py::compare                    # GRU and retention side by side, 1 GPU each,
                                                       # one model for 16 and 24 kbps (16 kHz)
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
RATES = ("wb16k", "wb24k")   # 6k / 2k narrowband features already exist on the volume


def sh(cmd):
    import subprocess
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")


@app.function(volumes={V: vol}, cpu=16, memory=32768, timeout=4 * 3600)
def prep():
    raw = f"{V}/raw/libritts_r"
    sh(f"python scripts/fetch_libritts_r.py --splits train.clean.100 test.clean --out {raw}")
    vol.commit()
    for rate in RATES:
        sh(f"python prep.py --src {raw}/train.clean.100 --out {V}/mdct/data/{rate} --rate {rate} --workers 16")
        vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=8, memory=32768, timeout=HOURS * 3600)
def train(arch: str, rates: str = "wb16k,wb24k", steps: int = 100000):
    run = f"{arch}-{rates.replace(',', '+')}"
    data = ",".join(f"{V}/mdct/data/{r}" for r in rates.split(","))
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    ck = f"{V}/mdct/runs/{run}/last.pt"
    sh(f"python train.py --data {data} --arch {arch} --out {V}/mdct/runs/{run} "
       f"--steps {steps} --gan-start {int(steps * 0.4)} --batch 32 --workers 6 "
       f"$( [ -f {ck} ] && echo --resume {ck} )")
    vol.commit()
    clips = " ".join(sorted(str(p) for p in Path(f"{V}/raw/libritts_r/test.clean").glob("*.flac"))[:16])
    for r in rates.split(","):
        sh(f"python eval.py --ckpt {ck} --rate {r} --clips {clips} --out {V}/mdct/eval/{run}/{r}")
    vol.commit()


@app.local_entrypoint()
def compare(rates: str = "wb16k,wb24k", steps: int = 100000, size: str = ""):
    """Both backbones at once, each on its own GPU. size "" (S), "-M" or "-L"."""
    calls = [train.spawn(arch + size, rates, steps) for arch in ("gru", "retention")]
    for c in calls:
        c.get()
