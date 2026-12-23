"""Modal entry points. Public data only (LibriTTS-R, CC BY 4.0). Volume "speech-codec".

    modal run modal_app.py::prep                       # CPU: LibriTTS-R -> pulse-coded shards, 3..8 kbps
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
         # torch 2.9.1 + CUDA 12.8: older builds have no kernels for Blackwell (RTX PRO 6000)
         .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("numpy<2", "scipy", "soundfile", "pystoi", "tensorboard",
                      "pyarrow<20", "huggingface_hub", "setuptools>=77",
                      "torchmetrics", "librosa", "onnxruntime", "requests")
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


@app.function(volumes={V: vol}, cpu=32, memory=65536, timeout=6 * 3600)
def prep():
    raw = f"{V}/raw/libritts_r"
    sh(f"python scripts/fetch_libritts_r.py --splits train.clean.100 test.clean --out {raw}")
    sh(f"python prep.py --src {raw}/train.clean.100 --out {V}/mdct/pulses --kbps 3 4 5 6 7 8 --workers 32")
    sh(f"touch {V}/mdct/pulses/DONE")
    vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=HOURS * 3600)
def train(arch: str, steps: int = 150000, lr: float = 8e-4, lr_schedule: str = "cyclic",
          extra: str = "--compile --postnet --on-the-fly", run: str = ""):
    """`run` names the run folder (default: the arch), e.g. run="bindec-4m9" with
    extra="... --bd-size 160,320,6"; an existing runs/<run>/last.pt is resumed."""
    import threading, time
    run = run or f"{arch}"
    ck = f"{RUNS}/{run}/last.pt"
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    stop = threading.Event()

    def commit_loop():            # TensorBoard sees new logs every 2 minutes
        while not stop.wait(120):
            vol.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    cmd = (f"python train.py --data {V}/mdct/pulses --arch {arch} --out {RUNS}/{run} "
           f"--steps {steps} --lr {lr} --lr-schedule {lr_schedule} --workers 14 {{extra}} $( [ -f {ck} ] && echo --resume {ck} )")
    try:
        try:
            sh(cmd.format(extra=extra))
        except Exception as e:      # torch.compile trouble -> same run, eager mode, from the checkpoint
            print("compiled run failed, retrying eager:", e, flush=True)
            sh(cmd.format(extra=extra.replace("--compile", "")))
    finally:
        stop.set(); vol.commit()
    clips = " ".join(sorted(str(p) for p in Path(f"{V}/raw/libritts_r/test.clean").glob("*.flac"))[:16])
    sh(f"python eval.py --ckpt {ck} --kbps 3 4 6 8 --clips {clips} --out {V}/mdct/eval/{run}")
    vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=HOURS * 3600)
def train_sample(run: str = "samplenet-1m-c", steps: int = 14000,
                 extra: str = "--on-the-fly --pulses v2 --batch 32 --sn-base exc --tf-steps 0 "
                              "--free-run 1:3000,2:7000,4:11000,8 --fr-batch 64 --fr-lr 3e-4"):
    """The sample-by-sample decoder (train_sample.py); resumes runs/<run>/last.pt."""
    import threading
    ck = f"{RUNS}/{run}/last.pt"
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(120), True)],
                     daemon=True).start()
    try:
        sh(f"python train_sample.py --data {V}/mdct/pulses --out {RUNS}/{run} --steps {steps} "
           f"--workers 14 {extra} $( [ -f {ck} ] && echo --resume {ck} )")
    finally:
        stop.set(); vol.commit()


SWEEP_BASE = ("--on-the-fly --pulses v2 --sn-base exc --tf-steps 0 --seg-schedule 64 --batch 96 "
              "--free-run 4 --fr-batch 1024 --kbps-weights 3:3,4:3,5:2,6:1,7:0.5,8:0.5 "
              "--decode-every 100000 --ckpt-every 100000 --val-every 100000 --log-every 25 "
              "--eval-at 100,200,500,1000")
SWEEP_VARIANTS = {   # one change at a time vs the control, all from samplenet-1m-c step 12k
    "ctrl": "--fr-lr 3e-4",
    "rel": "--res-scale edsp --out-init -16 --fr-lr 3e-4",
    "rel-bandgain": "--res-scale edsp --out-init -16 --fr-lr 3e-4 --band-gain",
    "rel-bandloss": "--res-scale edsp --out-init -16 --fr-lr 3e-4 --band-weight 1 --stft-weight 2",
    "rel-lr1e-3": "--res-scale edsp --out-init -16 --fr-lr 1e-3",
    "rel-lr1e-4": "--res-scale edsp --out-init -16 --fr-lr 1e-4",
    # round 2: combine the winners (start from a round-1 ckpt via init=, no re-init then)
    "bg-bl": "--res-scale edsp --out-init -16 --fr-lr 3e-4 --band-gain --band-weight 1 --stft-weight 2",
    "bg-lr5e-4": "--res-scale edsp --out-init -16 --fr-lr 5e-4 --band-gain",
    "cont-bg-4f": "--res-scale edsp --fr-lr 3e-4 --band-gain",
    "cont-bg-8f": "--res-scale edsp --fr-lr 2e-4 --band-gain --free-run 8",
    # round 3, the long run: 4-frame rollouts, then 8 at a lower LR; decode (+clips, best.pt)
    # every 500 steps; stops after 4 decodes (2,000 steps) without a new best mean PESQ-WB
    "long-4f8f": "--res-scale edsp --band-gain --free-run 4:4000:3e-4,8::1.5e-4 "
                 "--decode-every 500 --stop-patience 4",
    "long-8f": "--res-scale edsp --band-gain --free-run 8::2e-4 --decode-every 500 --stop-patience 4",
    # round 3b, GRU + convs (init from the round-2 best; new layers start small, non-zero):
    # per-hop conv stack over u, d, e_dsp (relative) into GRU A; per-frame conv over the 320
    # bins (envelope + pulse spectrum) into the conditioning; and/or GRU B 32 -> 64
    "conv": "--res-scale edsp --band-gain --free-run 8::2e-4 --sconv 16 --binconv",
    "conv-gruB64": "--res-scale edsp --band-gain --free-run 8::2e-4 --sconv 16 --binconv "
                   "--size 448,64,64,128",
    "gruB64": "--res-scale edsp --band-gain --free-run 8::2e-4 --size 448,64,64,128",
    "ctrl-8f": "--res-scale edsp --band-gain --free-run 8::2e-4",
    # BlockGRU (nn/blockgru.py), from scratch (init=""); starts at the DSP decode. Kirill's rule:
    # excitation-domain loss first with 4- then 8-frame rollouts, then the waveform loss with
    # rollouts growing 8 -> 16 -> 32 and the LR going down; every layer's estimate supervised
    "blockgru": "--arch blockgru --bg-size 256,3 --deep-sup 0.3 --exc-until 600 "
                "--free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 --decode-every 500",
    # the same, but the layers refine our DSP excitation; output = excitation through the
    # envelope synthesis filter (+ de-emphasis), like the DSP decoder; -env adds a bounded
    # log residual on the envelope (20 bands) before the filter and gain are derived
    "blockgru-exc": "--arch blockgru --bg-out exc --bg-size 256,3 --exc-until 600 "
                    "--free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 --decode-every 500",
    # continue blockgru-exc (init = its ckpt-1000, so the step counter restarts at 0): waveform
    # loss only, rollouts 8 -> 16 -> 32 with the LR going down, stop rule on mean PESQ
    "bgexc-cont": "--arch blockgru --bg-out exc --bg-size 256,3 --exc-until 0 "
                  "--free-run 8:1500:5e-4,16:4000:3e-4,32::2e-4 --decode-every 500 --stop-patience 4",
    # GAN stage for BlockGRU-exc (init = the supervised best; adds the noise input, zero-ish):
    # 500 discriminator-only warm-up steps, controller on D accuracy, adversarial ramp 500
    "bgexc-gan": "--arch blockgru --bg-out exc --bg-size 256,3 --bg-noise --exc-until 0 "
                 "--free-run 16::1e-4 --gan-start 0 --d-warmup 500 --gan-controller --adv-ramp 500 "
                 "--adv-weight 0.1 --fm-weight 1.0 --decode-every 500",
    # blockgru-exc with a teacher-forced first stage (Kirill): the fed-back block is the true
    # past (+ noise 0.3) for 400 steps, then the share drops linearly to 0 at 700; then the usual
    # rollouts; judged only by free-running decodes (every 100 steps early on)
    "bgexc-tf": "--arch blockgru --bg-out exc --bg-size 256,3 --exc-until 600 --bg-tf 1.0:400:700 "
                "--bg-tf-noise 0.3 --free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 "
                "--decode-every 500 --eval-at 100,200,300,400,500,700,1000",
    # hidden-state tests (one change each vs blockgru-exc, from scratch): orthogonal recurrent
    # init + update-gate bias +1 + learned initial state; and 2 burn-in frames without loss
    "bgexc-ortho": "--arch blockgru --bg-out exc --bg-size 256,3 --bg-ortho --bg-h0 --exc-until 600 "
                   "--free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 --decode-every 500",
    "bgexc-burn": "--arch blockgru --bg-out exc --bg-size 256,3 --burn-in 2 --exc-until 600 "
                  "--free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 --decode-every 500",
    "blockgru-exc-env": "--arch blockgru --bg-out exc --bg-env-res --bg-size 256,3 --exc-until 600 "
                        "--free-run 4:300:1e-3,8:1200:5e-4,16:2000:3e-4,32::2e-4 --decode-every 500",
}


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=3 * 3600)
def variant_sample(name: str, extra: str, steps: int = 500, minutes: int = 40,
                   init: str = "samplenet-1m-c/ckpt-12000.pt", tag: str = "sv1"):
    """One short SampleNet variant; the time cap is enforced here (timeout), not by the caller."""
    import threading
    out = f"{RUNS}/{tag}-{name}"
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(120), True)],
                     daemon=True).start()
    try:
        sh(f"timeout {minutes * 60} python train_sample.py --data {V}/mdct/pulses --out {out} "
           f"--steps {steps} --workers 14 {f'--init {RUNS}/{init}' if init else ''} {SWEEP_BASE} {extra} || true")
    finally:
        stop.set(); vol.commit()


@app.local_entrypoint()
def sweep(names: str = "", steps: int = 500, minutes: int = 40, tag: str = "sv1",
          init: str = "samplenet-1m-c/ckpt-12000.pt"):
    """All (or the named) variants in parallel, one GPU each; prints the call ids and returns
    at once (detached: modal run --detach modal_app.py::sweep)."""
    for n in (names.split(",") if names else SWEEP_VARIANTS):
        c = variant_sample.spawn(n, SWEEP_VARIANTS[n], steps, minutes, init, tag)
        print(n, c.object_id, flush=True)


@app.function(volumes={V: vol}, cpu=8, memory=16384, timeout=3600)
def diag_sample(ckpts: str, mode: str = "stats", extra: str = "",
                clips: str = "1089_134686_000007_000002", out: str = "diag"):
    """CPU diagnostics of SampleNet checkpoints (scripts/diag_sample.py), paths under runs/."""
    vol.reload()
    ck = " ".join(f"{RUNS}/{c}" for c in ckpts.split(","))
    cl = " ".join(f"{V}/raw/libritts_r/test.clean/{c}.flac" for c in clips.split(","))
    sh(f"python scripts/diag_sample.py --mode {mode} --ckpt {ck} --clips {cl} {extra} "
       f"--out {V}/mdct/eval/{out}.json")
    vol.commit()


@app.function(volumes={V: vol}, cpu=8, memory=16384, timeout=3600)
def diag_bg(ckpt: str, clips: str = "1089_134686_000007_000002,1089_134686_000005_000000",
            kbps: str = "3 4 8", out: str = "diag-bg"):
    """CPU: is BlockGRU changing our excitation? (scripts/diag_blockgru.py), ckpt under runs/."""
    vol.reload()
    cl = " ".join(f"{V}/raw/libritts_r/test.clean/{c}.flac" for c in clips.split(","))
    sh(f"python scripts/diag_blockgru.py --ckpt {RUNS}/{ckpt} --clips {cl} --kbps {kbps} "
       f"--out {V}/mdct/eval/{out}.json")
    vol.commit()


@app.function(volumes={V: vol}, cpu=8, memory=16384, timeout=3600)
def diag_drift(ckpt: str, clips: str = "1089_134686_000007_000002,1089_134686_000005_000000,1089_134686_000007_000004",
               kbps: str = "4 8", out: str = "diag-drift"):
    """CPU: BlockGRU state norms and harmonic noise per second along whole clips, vs a decode
    restarted every 16 frames (scripts/diag_drift.py)."""
    vol.reload()
    cl = " ".join(f"{V}/raw/libritts_r/test.clean/{c}.flac" for c in clips.split(","))
    sh(f"python scripts/diag_drift.py --ckpt {RUNS}/{ckpt} --clips {cl} --kbps {kbps} "
       f"--out {V}/mdct/eval/{out}.json")
    vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=4, memory=32768, timeout=1200)
def bench_sample(run: str = "samplenet-1m-c", batches: str = "64,256,512,1024", frames: str = "2,8",
                 compile: bool = False):
    """Seconds per free-running SampleNet step per rollout batch and length (~5 min)."""
    vol.reload()
    sh(f"python scripts/bench_sample.py --ckpt {RUNS}/{run}/last.pt --batches {batches} --frames {frames}"
       + (" --compile" if compile else ""))


@app.function(volumes={V: vol}, cpu=8, memory=16384, timeout=1800)
def compare(models: str, clips: str = "1089_134686_000007_000002,1089_134686_000005_000000,1089_134686_000007_000004",
            kbps: str = "3 6 8",
            out: str = "compare"):
    """CPU: decode the same test clips with several checkpoints, side by side.
    models = "name=runs/<run>/<ckpt>.pt,..." (paths relative to the runs folder)."""
    vol.reload()
    margs = " ".join(f"--model {m.split('=')[0]}={RUNS}/{m.split('=')[1]}" for m in models.split(","))
    cl = " ".join(f"{V}/raw/libritts_r/test.clean/{c}.flac" for c in clips.split(","))
    sh(f"python scripts/compare.py {margs} --clips {cl} --kbps {kbps} --out {V}/mdct/eval/{out}")
    vol.commit()


# ---------------------------------------------------------------- quick iteration
SMALL = f"{V}/mdct/pulses-small"


@app.function(volumes={V: vol}, cpu=32, memory=65536, timeout=2 * 3600)
def prep_small(files: int = 4000):
    """~6 h of audio at 3..8 kbps in ~20 min, so short runs can start before the full prep."""
    raw = f"{V}/raw/libritts_r/train.clean.100"
    sh(f"python prep.py --src {raw} --out {SMALL} --kbps 3 4 5 6 7 8 --workers 32 --limit {files} --shard 2000")
    vol.commit()


@app.function(volumes={V: vol}, gpu=GPU, cpu=16, memory=65536, timeout=2 * 3600)
def short_run(arch: str, lr: float, steps: int = 3000, tag: str = "sweep-v2",
              extra: str = "--compile --postnet --on-the-fly"):
    """A short run to see the loss dynamics: fast curriculum, no GAN, cosine LR with warmup.
    Validation (loss, PESQ-WB, DNSMOS per bitrate vs the DSP-only decoder) every 250 steps."""
    import threading
    vol.reload()
    run = f"{RUNS}/{tag}/{arch}-lr{lr:g}"
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    try:
        sh(f"python train.py --data {SMALL} --arch {arch} --out {run} --steps {steps} --workers 14 "
           f"--lr {lr} --lr-schedule cosine --pretrain-steps 300 --gan-start {steps + 1} "
           f"--seg-schedule 4:300,8:600,16:1000,32:1500,64:2000,128 --log-every 50 --audio-every 1000 "
           f"--ckpt-every 1000 --val-every 250 {extra}")
    finally:
        stop.set(); vol.commit()


@app.function(volumes={V: vol}, cpu=0.25, memory=512, timeout=4 * 3600)
def quick_sweep(lrs: str = "2e-4,5e-4,1e-3", steps: int = 3000, tag: str = "sweep-v2"):
    """Small prep, then GRU and transformer at each LR, all in parallel (one GPU per run)."""
    import os
    vol.reload()
    if not os.path.exists(f"{SMALL}/8k/shard_001_index.npy"):
        prep_small.remote()
    calls = [short_run.spawn(a, float(lr), steps, tag) for a in ("gru", "transformer") for lr in lrs.split(",")]
    for c in calls:
        c.get()


@app.local_entrypoint()
def quick(lrs: str = "2e-4,5e-4,1e-3", steps: int = 3000, tag: str = "sweep-v2"):
    """modal run --detach modal_app.py::quick"""
    print("quick sweep call:", quick_sweep.spawn(lrs, steps, tag).object_id)


@app.function(volumes={V: vol}, gpu=GPU, cpu=4, memory=32768, timeout=900)
def bench_coder(batch: int = 32, frames: int = 128):
    """GPU pulse-coding time for one training batch (mixed bitrates), ms."""
    sh(f"""python -c "
import sys, time, torch, numpy as np; sys.path.insert(0, '.')
from gpu_coder import OnTheFlyCoder
A = np.load('{SMALL}/3k/shard_000_audio.npy'); N, T, B = 320, {frames}, {batch}
x = torch.from_numpy(np.stack([A[i * 9000 : i * 9000 + (T + 2) * N] for i in range(B)]).astype(np.float32)).cuda()
c = OnTheFlyCoder((3, 4, 5, 6, 7, 8), 'cuda'); c(x[:6], torch.tensor([3, 4, 5, 6, 7, 8], device='cuda'))
for _ in range(5):
    torch.cuda.synchronize(); t = time.time(); c(x); torch.cuda.synchronize()
    print('coding ms per batch', round(1000 * (time.time() - t), 1), flush=True)
" """)


@app.function(volumes={V: vol}, cpu=32, memory=65536, timeout=8 * 3600)
def prep_more(split: str = "train.clean.360"):
    """More LibriTTS-R (CC BY 4.0) as audio-only shards for on-the-fly training:
    train.clean.360 (~190 h), train.other.500 (~310 h). -> /vol/mdct/audio/<split>"""
    raw = f"{V}/raw/libritts_r"
    sh(f"python scripts/fetch_libritts_r.py --splits {split} --out {raw}")
    vol.commit()
    sh(f"python prep.py --audio-only --src {raw}/{split} --out {V}/mdct/audio/{split} --workers 32")
    sh(f"touch {V}/mdct/audio/{split}/DONE")
    vol.commit()


@app.local_entrypoint()
def more_data():
    """modal run --detach modal_app.py::more_data  -> both splits in parallel."""
    for split in ("train.clean.360", "train.other.500"):
        print(split, prep_more.spawn(split).object_id)


@app.local_entrypoint()
def prep_only():
    """modal run --detach modal_app.py::prep_only  -> the full data prep alone (resumes)."""
    print("prep call:", prep.spawn().object_id)


@app.function(volumes={V: vol}, cpu=0.25, memory=512, timeout=24 * 3600)
def pipeline(steps: int = 150000, size: str = ""):
    """Runs in the cloud, so it survives the laptop going to sleep: prep, then both trainings."""
    import os
    vol.reload()
    if not os.path.exists(f"{V}/mdct/pulses/DONE"):
        prep.remote()
    calls = [train.spawn(arch + size, steps) for arch in ("gru", "transformer")]
    for c in calls:
        c.get()


@app.local_entrypoint()
def start(steps: int = 150000, size: str = ""):
    """modal run --detach modal_app.py::start  -> prep + both runs, in the cloud."""
    call = pipeline.spawn(steps, size)
    print("pipeline call:", call.object_id)


@app.local_entrypoint()
def compare(steps: int = 150000, size: str = "", lr: float = 8e-4, lr_schedule: str = "cyclic"):
    """Both backbones at once, each on its own GPU. size "" (~15 M), "-S" (~6.6 M) or "-L"."""
    calls = [train.spawn(arch + size, steps, lr, lr_schedule) for arch in ("gru", "transformer")]
    for c in calls:
        c.get()


@app.function(volumes={V: vol}, cpu=4, memory=16384, min_containers=1, scaledown_window=3600,
              timeout=24 * 3600)
@modal.concurrent(max_inputs=50)
@modal.web_server(6006, startup_timeout=300)
def tensorboard():
    """TensorBoard over all runs (scalars, audio examples, config). Every 30 s: reload the
    volume and copy the event files to local disk; TensorBoard reads the local copy, so it
    never holds files open on the volume (an open file makes vol.reload() fail)."""
    import shutil, threading, time

    def sync_loop():
        while True:
            try:
                vol.reload()
                for src in Path(RUNS).glob("**/events.*"):
                    dst = Path("/tmp/tb") / src.relative_to(RUNS)
                    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, dst)
            except Exception as e:            # keep syncing whatever happens
                print("tensorboard sync:", e, flush=True)
            time.sleep(30)

    threading.Thread(target=sync_loop, daemon=True).start()
    sh("tensorboard --logdir /tmp/tb --bind_all --port 6006 --reload_interval 30 "
       "--samples_per_plugin audio=20,scalars=2000", background=True)
