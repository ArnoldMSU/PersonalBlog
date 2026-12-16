# What surface does your optimizer descend? (code)

Code for the post [What surface does your optimizer descend?](https://solodskikh.dev/writing/optimizer-geometry/).

| File | What it does |
|---|---|
| `geometry.py` | Test losses, heavy ball and Adam, step fields from trajectories, surface solvers (1D ODE, 2D least squares / Poisson), predicted momentum blur. |
| `make_figures.py` | Runs every experiment in the post and writes the figure data to `src/content/writing/optimizer-geometry/data/`. |
| `make_cover.py` | Draws the cover image. |

```bash
pip install -r requirements.txt
python make_figures.py   # about 10 s on a laptop
python make_cover.py
```
