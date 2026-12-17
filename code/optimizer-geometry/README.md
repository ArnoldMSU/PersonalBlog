# What surface does your optimizer descend? (code)

Code for the post [What surface does your optimizer descend?](https://solodskikh.dev/writing/optimizer-geometry/).

| File | What it does |
|---|---|
| `geometry.py` | PyTorch, float64, GPU when available. Test losses, heavy ball and Adam, step fields from trajectories, surface solvers (1D ODE, 2D least squares / Poisson by conjugate gradients), predicted momentum blur. |
| `make_figures.py` | Runs every experiment in the post and writes the figure data to `src/content/writing/optimizer-geometry/data/`. |
| `figdata.py` | Rounding, JSON output and contour tracing (matplotlib) for the figure scripts. |
| `make_adam2d.py` | Data for Fig. 8 (gradient descent vs Adam on a tilted valley). |
| `experiments/` | The blur schedule tests of Fig. 9 (`ball.py`, `mlp.py`) and the Modal benchmark (`bench.py`, `modal_app.py`). |
| `make_cover.py` | Draws the cover image. |

```bash
pip install -r requirements.txt
python make_figures.py   # about 10 s on a laptop CPU
python make_adam2d.py
python make_cover.py
```
