# Kirill Solodskikh — personal blog

Research, companies and fast AI. Built with [Astro](https://astro.build) + MDX, deployed to Cloudflare.

```bash
npm install
npm run dev       # http://localhost:4321 — drafts are visible here
npm run build     # static site in dist/
npm run preview   # serve dist/ locally
```

Node 22 is required (see `.nvmrc`).

## Where things live

```
src/
├── site.config.ts             ← name, links, X handle, newsletter, categories — edit here, not in layouts
├── content/writing/           ← posts (MDX)
│   └── <slug>/index.mdx       ← one folder per post; images go next to it
├── data/
│   ├── papers.yaml            ← papers → rows on home + a page at /papers/<id>/
│   └── patents.yaml           ← patents → cards on home + a page at /patents/<id>/
├── components/                ← page sections (Hero, PostCard, PaperRow, …)
│   └── mdx/                   ← components usable inside posts (Formula, KeyIdea, Figure, RepoCode)
├── pages/                     ← routes
├── scripts/                   ← client-side visuals and interactions (WebGL portrait, Klein bottle, math canvases, cursor)
└── styles/                    ← global.css (design tokens), prose.css (article text), code-theme.json (syntax colours)
code/                          ← runnable code linked from posts, one folder per post (see code/README.md)
public/images/                 ← portrait and other static files
docs/design/                   ← the original design hand-off notes
```

## Writing a post

Create `src/content/writing/<slug>/index.mdx`. The slug becomes the URL `/writing/<slug>/`.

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
For a one-off interactive piece, add an `.astro` component with a `<script>` next to the post and import it in the MDX.

Every post gets a "Cite this post" block (APA + BibTeX) and Google Scholar meta tags; add `doi:` to the frontmatter once the post is archived on Zenodo. See [docs/citing-posts.md](docs/citing-posts.md).

Reading time, the TOC (from `##` headings), RSS, sitemap, "Keep reading" and the category pages are generated.

## Papers and patents

Add or edit entries in `src/data/papers.yaml` and `src/data/patents.yaml` (the fields are documented at the
top of each file). Each entry gets a detail page with links, BibTeX (generated if not given), and a list of
posts that reference it. Stats on the home page are computed from these files, except the total number of
patent publications, which is `patentPublications` in `src/site.config.ts`.

## Deploying to Cloudflare

The site is fully static. `wrangler.jsonc` deploys `dist/` as a Cloudflare Worker with static assets
(Cloudflare's current recommendation for Astro; free plan is enough).

1. Cloudflare dashboard → **Workers & Pages** → **Create** → **Import a repository** → connect GitHub and pick `ArnoldMSU/PersonalBlog`.
2. Build command `npm run build`, deploy command `npx wrangler deploy`, root directory `/`. Add the variable `NODE_VERSION = 22`.
3. Deploy. Every push to `main` redeploys; pull requests get preview URLs.
4. Domain: buy it in **Domain Registration** (Cloudflare Registrar, at cost) or move its nameservers to Cloudflare, then in the
   Worker → **Settings → Domains & Routes → Add → Custom domain**. DNS and HTTPS are set up automatically.
5. Put the final domain in `site.url` in `src/site.config.ts` (used by RSS, sitemap and share links).

Cloudflare Pages works too: **Create → Pages → Connect to Git**, framework preset *Astro*, build `npm run build`,
output `dist`, variable `NODE_VERSION = 22`.

## SEO and social preview images

- Every page gets a 1200×630 preview card at `/og/<page path>.png` (home: `/og/index.png`), drawn at build time from `src/og/` (wireframe Klein bottle, torus with a winding orbit, Hopf fibration or INN surface, plus the page title). Fonts for the cards are in `src/og/fonts` (OFL). To change which figure a page uses, edit `src/og/routes.ts`; a page can still pass its own `image` to `Base`.
- `Base.astro` writes canonical, Open Graph, Twitter, `article:*` and robots tags, plus BreadcrumbList JSON-LD. The home page adds WebSite + Person, posts BlogPosting, papers ScholarlyArticle, patents CreativeWork (`src/lib/seo.ts`).
- `robots.txt` points to the sitemap. Drafts, the 404 page and placeholder posts (title or excerpt in `[brackets]`) are `noindex` and left out of the sitemap.
- Once the X handle is set in `src/site.config.ts`, it is added to `twitter:creator` and the profile links automatically.

## Cover images

Every post has a cover. It shows on the cards (home page, Writing, topic pages) and in the link preview, never as a big image at the top of the post.

The home page adapts to the number of published posts: none shows a "coming soon" card, one shows a single wide card, two or more show the featured card plus tiles. Topic tabs and topic pages appear only for topics that have posts. Posts with `draft: true` stay off the live site.

- **Photo or illustration:** put the image next to the post (`src/content/writing/<slug>/cover.jpg`) and set `cover: ./cover.jpg` and `coverAlt:` in the frontmatter. Landscape, at least 1600×1000 px. Astro makes the resized versions. The link-preview card crops it to the right-hand panel, keeping the most interesting part.
- **Live figure:** `coverVisual: inn | hopf | wind | klein` instead of an image.
- **Nothing set:** the category's figure is used (Research: torus with a winding orbit, Companies: Hopf fibration, TheStage AI: INN surface), so no post is ever without a picture.
