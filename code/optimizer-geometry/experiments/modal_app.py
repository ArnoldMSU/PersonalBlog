"""Run the bench.py grid on Modal GPUs.

    modal run modal_app.py --stage val --tasks mnist,fmnist
    modal run modal_app.py --stage test --tasks mnist,fmnist

`val` runs every method at each of its 4 grid values (seed 0) on the held-out split.
`test` reads the val results, takes each method's best value and runs 3 new seeds on
the test set. Results are appended to results/<stage>.jsonl here and on the volume.
"""

import json
from pathlib import Path

import modal

app = modal.App("optimizer-geometry-bench")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .add_local_file(Path(__file__).with_name("bench.py"), "/root/bench.py")
)
vol = modal.Volume.from_name("optgeo-bench", create_if_missing=True)

# 4 values per method and task: the same tuning budget for everyone
SGD_LR = [0.025, 0.05, 0.1, 0.2]
GRIDS = {
    "mnist": {"sgdm": SGD_LR, "sam": SGD_LR, "adamw": [3e-4, 1e-3, 3e-3, 1e-2],
              "blur": [0.5, 1, 2, 4]},
    "fmnist": {"sgdm": SGD_LR, "sam": SGD_LR, "adamw": [3e-4, 1e-3, 3e-3, 1e-2],
               "blur": [0.5, 1, 2, 4]},
    "cifar_resnet": {"sgdm": SGD_LR, "sam": SGD_LR, "adamw": [3e-4, 1e-3, 3e-3, 1e-2],
                     "blur": [1, 2, 4, 8]},
    "cifar_vit": {"sgdm": SGD_LR, "sam": SGD_LR, "adamw": [1e-4, 3e-4, 1e-3, 3e-3],
                  "blur": [0.5, 1, 2, 4]},
    "chargpt": {"sgdm": [0.1, 0.3, 1, 3], "sam": [0.1, 0.3, 1, 3],
                "adamw": [1e-4, 3e-4, 1e-3, 3e-3], "blur": [0.5, 1, 2, 4]},
}  # fmt: skip
SEEDS = [1, 2, 3]
HIGHER_IS_BETTER = {"chargpt": False}


@app.function(
    image=image, gpu="L40S", timeout=3 * 3600, volumes={"/data": vol}, max_containers=8
)
def run_one(task: str, method: str, value: float, seed: int, split: str) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import bench

    out = bench.run(task, method, value, seed, split)
    with open(f"/data/{split}.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    vol.commit()
    return out


def best_values(rows):
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["method"], r["value"]), []).append(r["score"])
    best = {}
    for (task, method, value), s in by.items():
        m = sum(s) / len(s)
        if m != m:  # nan: diverged
            continue
        key = (task, method)
        up = HIGHER_IS_BETTER.get(task, True)
        if key not in best or (m > best[key][1] if up else m < best[key][1]):
            best[key] = (value, m)
    return {k: v[0] for k, v in best.items()}


@app.local_entrypoint()
def main(stage: str = "val", tasks: str = "mnist,fmnist"):
    res = Path(__file__).with_name("results")
    res.mkdir(exist_ok=True)
    jobs = []
    for task in tasks.split(","):
        if stage == "val":
            for method, values in GRIDS[task].items():
                jobs += [(task, method, v, 0, "val") for v in values]
        else:
            rows = [json.loads(l) for l in (res / "val.jsonl").read_text().splitlines()]
            best = best_values([r for r in rows if r["task"] == task])
            for (t, method), v in best.items():
                jobs += [(t, method, v, s, "test") for s in SEEDS]
    with open(res / f"{stage}.jsonl", "a") as f:
        for out in run_one.starmap(jobs, return_exceptions=True):
            if isinstance(out, dict):
                f.write(json.dumps(out) + "\n")
                print(out)
            else:
                print("failed:", out)
