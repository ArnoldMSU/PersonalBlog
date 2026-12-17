"""Modal entry points. Public data only (LibriTTS-R, CC BY 4.0). Volume "speech-codec".

    modal run modal_app.py::prep                       # CPU: LibriTTS-R -> 16 kHz audio shards
    modal run modal_app.py::compare                    # GRU and transformer, one GPU each, in parallel
    modal deploy modal_app.py                          # TensorBoard web page (CPU, sleeps when unused)
    modal volume get speech-codec mdct/eval ./eval     # audio + metrics back
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
V = "/vol"
RUNS = f"{V}/mdct/runs"
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1")
         .pip_install("torch==2.5.1", "numpy<2", "scipy", "soundfile", "pystoi", "tensorboard",
                      "pyarrow<20", "huggingface_hub", "setuptools>=77")
         .run_commands("pip install --no-build-isolation pesq")
         .add_local_dir(HERE, "/app", ignore=["__pycache__", "*.pyc", "runs", "eval", "data"]))
vol = modal.Volume.from_name("speech-codec", create_if_missing=True)
app = modal.App("speech-codec-mdct", image=image)
GPU, HOURS = "RTX-PRO-6000", 8


def sh(cmd, background=False):
    import subprocess
    print("+", cmd, flush=True)
    if background:
        return subprocess.Popen(cmd, shell=True, cwd="/app")
    subprocess.run(cmd, shell=True, check=True, cwd="/app")


@app.function(volumes={V: vol}, cpu=16, memory=32768, timeout=4 * 3600)
def prep():
    raw = f"{V}/raw/libritts_r"
    sh(f"python scripts/fetch_libritts_r.py --splits train.clean.100 test.clean --out {raw}")
    sh(f"python prep_audio.py --src {raw}/train.clean.100 --out {V}/mdct/audio16k --fs 16000 --workers 16")
    vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=HOURS * 3600)
def train(arch: str, steps: int = 150000, extra: str = "--compile --postnet"):
    import threading, time
    run = f"{arch}"
    ck = f"{RUNS}/{run}/last.pt"
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    stop = threading.Event()

    def commit_loop():            # TensorBoard sees new logs every 2 minutes
        while not stop.wait(120):
            vol.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    try:
        sh(f"python train.py --data {V}/mdct/audio16k --rate wb8k --kbps 2,8 --arch {arch} "
           f"--out {RUNS}/{run} --steps {steps} --workers 14 {extra} "
           f"$( [ -f {ck} ] && echo --resume {ck} )")
    finally:
        stop.set(); vol.commit()
    clips = " ".join(sorted(str(p) for p in Path(f"{V}/raw/libritts_r/test.clean").glob("*.flac"))[:16])
    for k in (2, 3, 4, 6, 8):
        sh(f"python eval.py --ckpt {ck} --rate wb{k}k --clips {clips} --out {V}/mdct/eval/{run}/{k}kbps")
    vol.commit()


@app.local_entrypoint()
def compare(steps: int = 150000, size: str = ""):
    """Both backbones at once, each on its own GPU. size "" (~15 M), "-S" (~6.6 M) or "-L"."""
    calls = [train.spawn(arch + size, steps) for arch in ("gru", "transformer")]
    for c in calls:
        c.get()


@app.function(volumes={V: vol}, cpu=0.5, memory=2048, scaledown_window=600, timeout=24 * 3600)
@modal.concurrent(max_inputs=50)
@modal.web_server(6006, startup_timeout=60)
def tensorboard():
    """TensorBoard over all runs (scalars, audio examples, config). Reloads the volume every
    60 s; the container stops 10 min after the last page view."""
    import threading

    def reload_loop():
        import time
        while True:
            time.sleep(60)
            vol.reload()

    threading.Thread(target=reload_loop, daemon=True).start()
    sh(f"tensorboard --logdir {RUNS} --bind_all --port 6006 --reload_interval 30", background=True)
