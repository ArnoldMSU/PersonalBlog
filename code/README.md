# Code

Runnable code that goes with the writing on the blog. Each post that has code gets **one folder,
named exactly like the post's slug** (the folder name under `src/content/writing/`).

```
code/
├── README.md                         ← this file
├── _template/                        ← copy this to start a new folder
└── <post-slug>/
    ├── README.md                     ← what each file does, how to run it, link back to the post
    ├── requirements.txt              ← (Python) or package.json / Cargo.toml / … — pinned deps
    ├── <script>.py                   ← small, self-contained, runnable from this folder
    ├── notebooks/                    ← optional: .ipynb with outputs stripped
    └── data/                         ← optional: small inputs only (< 1 MB); download larger data in a script
```

Code that outgrows one post (a library, a benchmark suite) should become its own repository; link to it
from the post and from the folder's README.

## Showing code in a post

Posts can embed any file from here, so the post always shows exactly what is in the repo:

```mdx
<RepoCode path="code/<post-slug>/resample.py" />
<RepoCode path="code/<post-slug>/resample.py" lines="20-35" title="The resampling step" />
```

This renders the file with the site's syntax highlighting and a "View on GitHub ↗" link. The build fails if
the path does not exist, so broken references are caught before deploy.

## Conventions

- Every folder runs on its own: `cd code/<post-slug> && pip install -r requirements.txt && python <script>.py`.
- Keep files short and readable; they are read on the blog, not only executed.
- No secrets, no large binaries, no model weights. Use links or download scripts.
- Python: format with `ruff format`; prefer NumPy / PyTorch with versions pinned in `requirements.txt`.
