# Kirill Solodskikh — writing and code

Source of **[solodskikh.dev](https://solodskikh.dev)**: long-form write-ups on compression, optimization
and fast neural networks, with the code behind every figure and number.

## Write-ups

| Write-up | Code | Try it |
|---|---|---|
| **[Speech compression, part 1: from a vocal tract to a codec in the browser](https://solodskikh.dev/writing/speech-compression/)**. Classic speech codecs rebuilt one stage at a time in PyTorch, with audio at every step, down to a 12 kbps codec that runs in the browser. | [`code/speech-compression/`](code/speech-compression/) | [voice call](https://solodskikh.dev/call/) · [compress your own recording](https://solodskikh.dev/codec/) |

Each write-up has one folder in [`code/`](code/), named like the post, with a README that maps
every folder to the part of the post it belongs to. Posts embed these exact files, so what you
read is what runs.

### Libraries

| Library | Language | What it does |
|---|---|---|
| [codecflow](code/speech-compression/codecflow/) | Python (PyTorch) | build speech codecs as readable chains of stages; bitrates counted from what is sent |
| [mdctlpc](code/speech-compression/mdctlpc/) | C, WebAssembly | the speech post's low-rate codec as a library: `.mlpc` files, command line, browser build |
| [call](code/speech-compression/call/) | C, JavaScript | peer-to-peer browser voice call with our codecs |

## Papers and patents

Papers and patent families, each with a short summary and BibTeX:
[solodskikh.dev/papers](https://solodskikh.dev/papers/) ·
[Google Scholar](https://scholar.google.com/citations?user=Dqtt3_cAAAAJ).

## Repository layout

```
code/<post>/          the code of each write-up: libraries, examples, experiments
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
