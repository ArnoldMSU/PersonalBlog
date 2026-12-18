---
name: new-write-up
description: Add a new write-up (blog post) to this repo, with its code folder, cover and checks. Use when asked to start, draft, publish or restructure a post.
---

# Adding a write-up

A write-up is three things that share one slug (the URL is `/writing/<slug>/`):

| What | Where |
|---|---|
| The post | `src/content/writing/<slug>/index.mdx`, with its images next to it |
| The code it shows | `code/<slug>/` (copy `.claude/skills/new-write-up/code-template/`, see `code/README.md`) |
| Audio or large static assets | `public/audio/<slug>/`, `public/images/<slug>/` |

## 1. Start on a branch, as a draft

Create the folder and keep `draft: true` until the author approves the text. Drafts show in `npm run dev`
and are hidden on the live site.

~~~mdx
---
title: Why neural networks
titleMuted: should be continuous      # optional, shown in grey after the title
subtitle: A layer is a sampled function…
excerpt: Two lines for the card on the home page.
category: research                    # research | companies | thestage
date: 2026-12-16
featured: true                        # the big card on the home page (newest featured wins)
cover: ./cover.jpg                    # optional image next to the file…
coverVisual: inn                      # …or a live visual: inn | hopf | wind | klein
coverCaption: Fig. 1 — …
tags: [Integral Neural Networks, Pruning]
doi: 10.5281/zenodo.1234567            # optional, after archiving on Zenodo (docs/citing-posts.md)
papers: [integral-neural-networks]    # ids from src/data/papers.yaml — cross-linked both ways
patents: []
draft: false                          # true = only visible in `npm run dev`
---
import plot from './plot.png';

Plain Markdown works: **bold**, [links](/papers/), lists, tables, footnotes[^1], `inline code`.

<p class="lead">A larger opening paragraph.</p>

Inline math $W(x_\text{in}, x_\text{out})$ and display math:

$$
y = \int W(x, t)\, x(t)\, dt
$$

<Formula tex="y(x) = \int W(x, t)\, x(t)\, dt" caption="A layer as an integral operator" />

> A pull quote, with an optional <span class="muted">grey second half.</span>

<KeyIdea>The one sentence the reader should remember.</KeyIdea>

<Figure src={plot} alt="Loss vs. width" caption="Fig. 2 — …" />
<Figure caption="Fig. 3 — live"><Visual kind="hopf" /></Figure>

```python
print("fenced code is highlighted with the site theme")
```

<RepoCode path="code/<slug>/train.py" lines="10-40" />          {/* a file from this repo, with a GitHub link */}

[^1]: Footnotes are collected under "Notes".
~~~


`Formula`, `KeyIdea`, `Figure`, `RepoCode` and `Visual` are available in every post without importing.
For a one-off interactive piece, add an `.astro` component with a `<script>` next to the post and import it.

## 2. Follow the template and the style rules

- Layout and components: `docs/writing-template.md`, skeleton `docs/post-template.mdx` (margin notes,
  notation cards, folded proofs, `Gist` key-message boxes, the `Overview` card under the lead).
- Writing style: `docs/writing-style.md` (no "signs of AI writing"; concise prose paragraphs, bullets only
  where they fit; prove the main propositions in the post).
- Every section opens with a `Gist` box; every proposition gets a small figure.
- Figures are crisp vector SVG drawn in the page (`<Plot>` / `src/lib/plot.ts`), in the site's style,
  with no overlapping labels. No raster plots.
- Posts are public: never mention private repositories or internal class names.

## 3. Code

- One folder per post: `code/<slug>/` with a README (table of files, how to run, link to the post).
- PyTorch, picking GPU or CPU automatically. Style: `docs/code-style.md` (checked by ruff, `code/pyproject.toml`).
- Embed files in the post with `<RepoCode path="code/<slug>/file.py" lines="10-40" />`; the build fails on
  a missing path, so the post always shows what is in the repo.
- No secrets, model weights or build output (`*.egg-info`, `__pycache__`) in git.

## 4. Cover and link preview

Every post needs a cover. It shows on the cards and in the link preview, never as a big image atop the post.

- Image: `cover: ./cover.jpg` (or `.svg`) plus `coverAlt:`; landscape, at least 1600×1000.
- Live figure: `coverVisual: inn | hopf | wind | klein`.
- Nothing set: the category's figure is used.

## 5. Check before asking for review

```bash
npm run build                      # must pass; CI runs the same
npm run preview                    # http://localhost:4321/writing/<slug>/
```

- Look at the page on desktop (1440 px) and on a phone (390 px): nothing cut off, no horizontal scroll,
  every card inside the text column, notes in the right margin.
- Check the link preview at `/og/writing/<slug>.png`.

## 6. Publish

1. Set `draft: false` and the final `date`.
2. If this post is `upcoming` in `src/site.config.ts`, set `upcoming` to the next post or `null`.
3. Add a row for the post to the **Write-ups** table in the root `README.md` (post link, code folder,
   key files).
4. Optional: archive on Zenodo and add `doi:` (`docs/citing-posts.md`); draft the newsletter email
   (`docs/newsletter.md`).
