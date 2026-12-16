# Kirill Solodskikh — personal blog (design handoff)

Approved design for the personal blog of Kirill Solodskikh, CEO of TheStage AI.
Use this folder as the starting point for building and running the real site.

## What's in here

| File | What it is |
|---|---|
| `home-desktop.html` | Home page, desktop layout (designed at 1440 px) |
| `home-mobile.html` | Home page, mobile layout (designed at 390 px) |
| `article-desktop.html` | Article (post) page template, desktop |
| `article-mobile.html` | Article page template, mobile — same markup as desktop, responsive CSS below 900 px |
| `assets/portrait.jpg` | Kirill's portrait (1200×1200) |
| `assets/portrait-depth.png` | Depth map of the portrait (only used by experiments; not needed by these four pages) |
| `source/*.dc.html` | The same four pages in the design tool's original format (for reference only) |

Every HTML file is self-contained: open it in a browser (Chrome/Safari) and everything works —
animations, WebGL, menus. Fonts come from Google Fonts (Inter, JetBrains Mono, Newsreader).

The pages use a small built-in runtime at the bottom of each file: a `Component` class whose
`renderVals()` returns values that fill `data-k` (text), `data-sk` (extra inline style),
`data-ref` (element setup callbacks) and `data-click` (click handlers). When rebuilding in a
framework, move this logic into components; the markup and CSS can be kept as they are.

## Recommended next step

Build a real site from these pages, so Kirill can publish posts without touching layout code:

1. One responsive site, not two: the home page has a desktop and a mobile layout here; merge them
   into one layout with a breakpoint around 900 px (the article page already works this way).
2. Posts as Markdown/MDX files with frontmatter, e.g. in Astro or Next.js:
   ```yaml
   title: Why neural networks should be continuous
   subtitle: A layer is a sampled function...
   category: Research        # Research | Companies | TheStage AI
   date: 2026-12-16
   readingTime: 12
   cover: ./cover.jpg
   featured: true            # the big card on the home page
   tags: [Integral Neural Networks, Pruning, Inference]
   ```
   The home "Writing" grid and the article "Keep reading" block are then generated from posts.
3. Papers and patents as a data file (YAML/JSON), rendered into the existing rows and cards.
4. Newsletter form: connect to a real provider (it is a static form now).

## Page structure

**Home**: sticky pill header with nav (Writing / Papers & Patents / Research / About / Subscribe;
the current section is highlighted while scrolling; on mobile a burger menu) → hero (headline +
quantized portrait card) → marquee of research topics → Writing (featured card + cards; on mobile
compact rows) → Papers & Patents (4 stats, 7 paper rows, 7 patent cards; on mobile patents swipe) →
Research carousel "From pure maths to fast AI" (4 cards with live visuals) → About (photo, text,
links) → Newsletter → footer with the huge "Solodskikh" wordmark.

**Article**: header with reading-progress line → tags, title, subtitle, author row, share buttons →
full-width cover (live INN visual, can be swapped for an image) → sticky table of contents (desktop,
highlights the current section) + text column → author card → "Keep reading" (3 cards) →
newsletter → footer. Supported text elements: lead paragraph, h2, inline code, formula block,
pull quote, full-width figure with caption, dark "Key idea" callout, code block, footnotes, tags.

## Design system

- Background `#f5f5f7`; cards `#ffffff`; ink `#1d1d1f`; secondary text `#6e6e73`;
  muted/second half of headings `#86868b`; chips `#e8e8ed`; dividers `#e3e3e8`; status dot `#34c759`.
- Type: Inter 500 for everything (headlines with tight letter-spacing, −0.035 to −0.055 em);
  JetBrains Mono for small uppercase labels, dates, chips; Newsreader italic only for math.
- Headline trick: the second half of a heading in `#86868b` ("Papers *& Patents*").
- Radii: pills 999 px; big cards 40 px; cards 24–32 px; covers 20–24 px.
- Motion: elements rise and un-blur on scroll (CSS `animation-timeline: view()`), hero items
  stagger in on load, cards lift 6 px on hover, paper rows slide right on hover, marquee loops.
- Footer wordmark is sized so it always reaches the right edge:
  `font-size: min(calc((100vw - 80px) / 4.56), 280px)` (mobile: `calc((100vw - 40px) / 4.56)`).

## Interactive pieces (in the page scripts)

- **Hero portrait** (WebGL): the photo as a 4-level dot matrix ("INT2"); a round lens follows the
  cursor and shows the real photo ("FP16"). On mobile it drifts by itself and follows touch.
- **Klein bottle** (desktop hero, WebGL lines): floats over the portrait card, lines turn white
  inside the card; clicking cycles Klein bottle → torus → trefoil knot → sphere.
- **Research visuals** (canvas): Hopf fibration, winding orbit on an invariant torus, Integral
  Neural Network (permuted weights → smooth surface → resample), Klein bottle. They tilt with the
  cursor.
- **Custom cursor** (article page): white ring + dot with `mix-blend-mode: difference`, grows over
  links and cards. Kirill and Daria liked it, so it can be added to the home page as well
  (the code is the `initCursor` / `drawCursor` methods in the article file).

## Content still to fill in

- Writing: all posts except the featured title are placeholders in `[brackets]`; covers are empty
  slots.
- Article text is a placeholder written to show the typography; the code block is an illustrative
  sketch, not a real library API.
- Paper and patent rows link to `#` — add links (Google Scholar profile:
  https://scholar.google.com/citations?user=Dqtt3_cAAAAJ; patents: Google Patents).
- X (Twitter) link points to `https://x.com/` — add Kirill's handle.
- Email `kirill@thestage.ai`, LinkedIn https://www.linkedin.com/in/kirillsolodskih and
  https://thestage.ai are already set.
