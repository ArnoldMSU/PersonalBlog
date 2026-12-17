# Kirill Solodskikh — writing and code

Source of **[solodskikh.dev](https://solodskikh.dev)**: long-form write-ups on compression, optimization
and fast neural networks, with the code behind every figure and number.

## Write-ups

| Write-up | Code | Start here |
|---|---|---|
| **What surface does your optimizer descend?** Every optimizer walks on its own version of the loss surface; for momentum it is a blurred copy. | `code/optimizer-geometry/` | coming soon |
| **Speech compression: from a vocal tract to a neural codec in the browser.** Classic speech codecs rebuilt one stage at a time in Python, with audio at every step. | `code/speech-compression/` | coming soon |

Each write-up has one folder in [`code/`](code/), named like the post. Every folder runs on its own
(`pip install -r requirements.txt`, then the scripts listed in its README) and the posts embed these
exact files, so what you read is what runs.

## Papers and patents

Papers and patent families, each with a short summary and BibTeX:
[solodskikh.dev/papers](https://solodskikh.dev/papers/) ·
[Google Scholar](https://scholar.google.com/citations?user=Dqtt3_cAAAAJ).

## Repository layout

```
code/<post>/          runnable code for each write-up
src/content/writing/  the write-ups (MDX)
src/data/             papers.yaml, patents.yaml
src/                  the site itself (Astro)
docs/                 how the site works, writing and code style, citing, newsletter
.claude/skills/       step-by-step procedures, e.g. adding a new write-up
```

Running the site locally, deploying and adding papers: [docs/site.md](docs/site.md).
Adding a write-up: [.claude/skills/new-write-up/SKILL.md](.claude/skills/new-write-up/SKILL.md).

## Citing and license

Each post has a "Cite this post" block (APA and BibTeX). To cite the code, use
[CITATION.cff](CITATION.cff). Code is under the [Apache 2.0 license](LICENSE).
