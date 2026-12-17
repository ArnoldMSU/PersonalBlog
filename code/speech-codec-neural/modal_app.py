"""Run the speech-codec pilot on Modal (used while TheStage is unavailable).

  modal run modal_app.py::prep                 # CPU: fetch LibriTTS-R (CC BY 4.0), build 8 kHz cache  (~1 h, ~$1)
  modal run modal_app.py::pilot                # 1x RTX PRO 6000: S model, rollout curriculum, eval   (<= 3 h, <= $10)
  modal volume get speech-codec eval/ ./eval    # copy audio + metrics back

Only public data goes here (LibriTTS-R). Data, checkpoints and eval live on the Modal volume "speech-codec".
"""
from pathlib import Path
import modal

HERE = Path(__file__).parent
ROOT = '/vol'
image = (modal.Image.debian_slim(python_version='3.11')
         .apt_install('libsndfile1')
         .pip_install('torch==2.5.1', 'numpy<2', 'scipy', 'soundfile', 'pystoi', 'tensorboard',
                      'pyarrow<20', 'huggingface_hub', 'setuptools>=77')
         .run_commands('pip install --no-build-isolation pesq')
         .add_local_dir(HERE, '/app', ignore=['__pycache__', '*.pyc', 'runs', 'eval']))
vol = modal.Volume.from_name('speech-codec', create_if_missing=True)
app = modal.App('kirill-speech-codec', image=image)


def sh(cmd):
    import subprocess
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd='/app')


@app.function(volumes={ROOT: vol}, cpu=16, memory=32768, timeout=4 * 3600)
def prep():
    sh(f'mkdir -p {ROOT}/raw {ROOT}/data')
    sh(f'python tools/fetch_libritts_r.py --splits train.clean.100 test.clean --out {ROOT}/raw/libritts_r')
    sh(f'[ -f {ROOT}/data/train_8k.npy ] || python prep_data.py --src {ROOT}/raw/libritts_r/train.clean.100 '
       f'--out {ROOT}/data/train_8k.npy')
    vol.commit()


@app.function(volumes={ROOT: vol}, gpu='RTX-PRO-6000', cpu=8, memory=32768, timeout=3 * 3600)
def pilot(size: str = 'S', steps: int = 20000, run: str = 'pilot-S-8k-curr'):
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
    # rollout curriculum (Kirill): 2 -> 4 -> 8 -> 16 -> 32 frames, GAN only at full length
    sh(f'python train.py --data {ROOT}/data/train_8k.npy --vq {ROOT}/data/train_8k_vq.pt --out {ROOT}/runs/{run} '
       f'--size {size} --steps {steps} --gan-start {steps // 2} --batch 64 --workers 6 --log-every 200 '
       f'--ckpt-every 2500 --seg-schedule 2:1000,4:2500,8:4000,16:6000,32')
    vol.commit()
    clips = ' '.join(sorted(str(p) for p in Path(f'{ROOT}/raw/libritts_r/test.clean').glob('*.flac'))[:12])
    sh(f'python eval.py --ckpt {ROOT}/runs/{run}/last.pt --vq {ROOT}/data/train_8k_vq.pt --clips {clips} '
       f'--out {ROOT}/eval/{run}')
    sh(f'python eval.py --vq {ROOT}/data/train_8k_vq.pt --clips {clips} --out {ROOT}/eval/dsp-only')
    vol.commit()
