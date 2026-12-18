# Running and maintaining the site

The site is built with [Astro](https://astro.build) + MDX and deployed to Cloudflare. To add a write-up, follow
[`.claude/skills/new-write-up/SKILL.md`](../.claude/skills/new-write-up/SKILL.md).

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
docs/                          ← how the site works (site.md), code and writing style, citing, newsletter, design notes
.claude/skills/                ← step-by-step procedures, e.g. adding a write-up
```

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
- Titles: a post's `title` and `titleMuted` join with a colon in the page title, feeds, citations and structured data (`fullTitle` in `src/lib/content.ts`). The `<title>` drops the " — Kirill Solodskikh" suffix when the whole line would pass 70 characters; Open Graph and Twitter titles never carry it (`og:site_name` does).
- A post's preview `og:image:alt` is its title plus `coverAlt`. Its BlogPosting carries the versioned card image, `dateModified`, word count, reading time, topics and the series. Set `updated:` in the frontmatter after a real revision; it also becomes the post's `<lastmod>` in the sitemap.
- Demo pages (`/call/`, `/codec/`) are indexed and describe themselves as WebApplication (`demoLd` in `src/lib/seo.ts`). Give a new demo page the same.
- Audio rows (`<Audio>`) read a WAV's length from its header at build time and load nothing until played (`preload="none"`), so a post with many clips stays light.
- `public/_headers` caches hashed `/_astro/` files for a year and `/audio/`, `/og/`, `/images/` for a day.
- The `.in` entrance animation starts at opacity 0.01, not 0: fully transparent headlines would push the measured Largest Contentful Paint to the end of the animation.
- Once the X handle is set in `src/site.config.ts`, it is added to `twitter:creator` and the profile links automatically.

## Cover images

Every post has a cover. It shows on the cards (home page, Writing, topic pages) and in the link preview, never as a big image at the top of the post.

The home page adapts to the number of published posts: none shows a "coming soon" card, one shows a single wide card, two or more show the featured card plus tiles. Topic tabs and topic pages appear only for topics that have posts. Posts with `draft: true` stay off the live site.

- **Photo or illustration:** put the image next to the post (`src/content/writing/<slug>/cover.jpg`) and set `cover: ./cover.jpg` and `coverAlt:` in the frontmatter. Landscape, at least 1600×1000 px. Astro makes the resized versions. The link-preview card crops it to the right-hand panel, keeping the most interesting part.
- **Live figure:** `coverVisual: inn | hopf | wind | klein` instead of an image.
- **Nothing set:** the category's figure is used (Research: torus with a winding orbit, Companies: Hopf fibration, TheStage AI: INN surface), so no post is ever without a picture.
