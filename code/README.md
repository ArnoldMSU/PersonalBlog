# Code

Runnable code that goes with the writing on the blog. Each post that has code gets **one folder,
named exactly like the post's slug** (the folder name under `src/content/writing/`).

| Folder | Post | Inside |
|---|---|---|
| [`speech-compression/`](speech-compression/) | [Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/) | `codecflow` (Python library), `mdctlpc` (C library), `call` (browser call), examples, experiments |

## Layout of a post folder

```
code/
├── README.md                         ← this file
└── <post-slug>/
    ├── README.md                     ← a map: each folder, what it is, how to run it, link to the post
    ├── requirements.txt              ← (Python) or package.json / Cargo.toml / … — pinned deps
    ├── <library>/                    ← a library the post builds, with its own README
    ├── examples/                     ← the short listings the post shows, each runnable
    ├── experiments/                  ← scripts that produce the post's numbers, figures and audio
    └── data/                         ← optional: small inputs only (< 1 MB); download larger data in a script
```

Only code of published posts lives on `main`; drafts stay on their branch until the post goes out.
A new folder starts from [`.claude/skills/new-write-up/code-template/`](../.claude/skills/new-write-up/code-template/).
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

- Every folder runs on its own: `cd code/<post-slug> && pip install -r requirements.txt`, then the commands in its README.
- Keep files short and readable; they are read on the blog, not only executed.
- No secrets, no large binaries, no model weights. Use links or download scripts.
- Python: format with `ruff format`; prefer NumPy / PyTorch with versions pinned in `requirements.txt`.
