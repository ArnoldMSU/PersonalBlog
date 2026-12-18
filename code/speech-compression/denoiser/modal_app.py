"""Modal entry points for the denoiser. Public data only. Volume "speech-codec" (shared with the
codec: LibriTTS-R FLACs are already in /vol/raw/libritts_r), our files under /vol/denoise.

    modal run --detach modal_app.py::go              # cloud pipeline: all preps, then M and S
    modal run --detach modal_app.py::prep_all        # every source in parallel (CPU)
    modal run --detach modal_app.py::train_both      # sizes M and S, one GPU each
    modal run --detach modal_app.py::gan --size M    # GAN fine-tune from runs/M/last.pt
    modal deploy modal_app.py                        # TensorBoard page
"""
from pathlib import Path

import sys

import modal

HERE = Path(__file__).parent
V = "/vol"
ROOT = f"{V}/denoise"
RUNS = f"{ROOT}/runs"
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1", "git", "gcc")
         .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("numpy<2", "scipy", "soundfile", "tensorboard", "pyarrow<20",
                      "huggingface_hub", "setuptools>=77")
         .run_commands("pip install --no-build-isolation pesq")
         .add_local_dir(HERE.parent / "call" / "codec", "/call/codec")
         .add_local_dir(HERE.parent / "call" / "tools", "/call/tools")
         .add_local_dir(HERE, "/app", ignore=["__pycache__", "*.pyc", "runs"]))
vol = modal.Volume.from_name("speech-codec", create_if_missing=True)
app = modal.App("speech-denoiser", image=image)
GPU = "RTX-PRO-6000"
SOURCES = ("libritts_r", "ears", "dns_noise", "dns_rir", "demand", "wham", "musan")


def sh(cmd):
    import subprocess
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")


@app.function(volumes={V: vol}, cpu=8, memory=32768, timeout=8 * 3600)
def prep(source: str):
    sh(f"python prep.py --source {source} --out {ROOT}")
    vol.commit()


@app.local_entrypoint()
def prep_all():
    for s in SOURCES:
        print(s, prep.spawn(s).object_id)


def _train(run, args, hours):
    import threading
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(120):
            vol.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    try:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
        sh(f"python train.py --data {ROOT} --out {RUNS}/{run} --max-hours {hours} {args}")
    finally:
        stop.set()
        vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=8 * 3600)
def train(run: str, args: str, hours: float = 5.5):
    _train(run, args, hours)


@app.local_entrypoint()
def train_both(steps: int = 60000, hours: float = 5.5, tag: str = ""):
    """Runs go to runs/M<tag>, runs/S<tag>; a new tag starts fresh instead of resuming."""
    calls = [train.spawn(s + tag, f"--size {s} --steps {steps}", hours) for s in ("M", "S")]
    for c in calls:
        print(c.object_id)


@app.local_entrypoint()
def gan(size: str = "M", steps: int = 20000, hours: float = 3.0, tag: str = "", extra: str = "",
        name: str = "gan"):
    """e.g. --tag=-v3 --extra="--cond-d --d-lr 5e-4" --name gan-cond"""
    args = (f"--size {size} --steps {steps} --init {RUNS}/{size}{tag}/last.pt --gan --lr 1e-4 "
            f"--ladder 4 --batch 32 {extra}")
    print(train.spawn(f"{size}{tag}-{name}", args, hours).object_id)


@app.local_entrypoint()
def prep_some(sources: str = "ears,demand,wham"):
    """modal run --detach modal_app.py::prep_some --sources ears,wham"""
    for s in sources.split(","):
        print(s, prep.spawn(s).object_id)


@app.function(volumes={V: vol}, gpu="L4", cpu=4, memory=16384, timeout=1800)
def diag(run: str = "M-v2"):
    """Data + model sanity check on the real shards; wavs to /vol/denoise/diag/<run>."""
    ck = f"{RUNS}/{run}/last.pt"
    sh(f"python diag.py --data {ROOT} --out {ROOT}/diag/{run}" + (f" --ckpt {ck}" if Path(ck).exists() else ""))
    vol.commit()


@app.function(volumes={V: vol}, cpu=8, memory=16384, timeout=1800)
def clips(run: str = "M-v2"):
    """Listening clips -> /vol/denoise/clips/<run>: noisy, ours, speex -12/-25 dB (the call's
    own speexdsp wrapper, built here), clean; 16 and 24 kHz."""
    S = "/tmp/speexdsp"
    sh(f"git clone -q --depth 1 --branch SpeexDSP-1.2.1 https://github.com/xiph/speexdsp.git {S} && "
       f"sed -e 's/@INCLUDE_STDINT@/#include <stdint.h>/' -e 's/@SIZE16@/int16_t/' -e 's/@USIZE16@/uint16_t/' "
       f"-e 's/@SIZE32@/int32_t/' -e 's/@USIZE32@/uint32_t/' {S}/include/speex/speexdsp_config_types.h.in "
       f"> {S}/include/speex/speexdsp_config_types.h")
    src = " ".join(f"{S}/libspeexdsp/{f}.c" for f in ("mdf", "preprocess", "filterbank", "fftwrap", "smallft"))
    for db in (12, 25):
        sh(f"sed 's/int noise_db = -[0-9]*;/int noise_db = -{db};/' /call/codec/aec.c > /tmp/aec_{db}.c && "
           f"cc -O2 -I/call/codec -DFLOATING_POINT -DUSE_SMALLFT -DEXPORT= -I{S}/include "
           f"/call/tools/aec_cli.c /tmp/aec_{db}.c {src} -lm -o /tmp/aec_cli_{db}")
    sh(f"python eval_clips.py --data {ROOT} --ckpt {RUNS}/{run}/last.pt --out {ROOT}/clips/{run} --speex /tmp")
    vol.commit()


@app.function(volumes={V: vol}, cpu=0.25, memory=1024, timeout=24 * 3600)
def pipeline(steps: int = 60000, hours: float = 5.5):
    """Runs in the cloud (survives the laptop sleeping): every prep in parallel, then sizes M
    and S on one GPU each. A failed source is reported and skipped."""
    for s, r in zip(SOURCES, prep.map(SOURCES, return_exceptions=True)):
        print(s, "FAILED" if isinstance(r, Exception) else "ok", r if isinstance(r, Exception) else "", flush=True)
    calls = [train.spawn(z, f"--size {z} --steps {steps}", hours) for z in ("M", "S")]
    for c in calls:
        c.get()


@app.local_entrypoint()
def go(steps: int = 60000, hours: float = 5.5):
    """modal run --detach modal_app.py::go"""
    print("pipeline call:", pipeline.spawn(steps, hours).object_id)


# Keep TensorBoard warm only in the deployed app; `modal run` must not start a copy per training.
_DEPLOY = "deploy" in sys.argv


@app.function(volumes={V: vol}, cpu=1, memory=4096, min_containers=int(_DEPLOY), max_containers=1,
              timeout=24 * 3600)
@modal.concurrent(max_inputs=100)
@modal.web_server(6006, startup_timeout=180)
def tensorboard():
    """One always-warm container (a cold start showed an empty page; several containers each
    had their own copy). TensorBoard reads a local copy of runs/*/tb, refreshed every minute."""
    import shutil, subprocess, threading, time

    def sync():
        vol.reload()
        n = 0
        for src in Path(RUNS).glob("*/tb/*"):
            dst = Path("/tmp/tb") / src.relative_to(RUNS)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                n += 1
        return n

    def loop():
        while True:
            time.sleep(60)
            try:
                sync()
            except Exception as e:
                print("sync:", e, flush=True)

    Path("/tmp/tb").mkdir(exist_ok=True)
    print("initial sync:", sync(), "files", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    subprocess.Popen("tensorboard --logdir /tmp/tb --host 0.0.0.0 --port 6006 --reload_interval 30 "
                     "--samples_per_plugin audio=100", shell=True)
