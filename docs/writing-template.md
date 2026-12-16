# Write-up template

Every long post on the site uses one layout and one structure. The live example is
[/writing/write-up-template/](https://solodskikh.dev/writing/write-up-template/) (unlisted: reachable by URL,
kept out of lists, feeds and search). Start a new post by copying [`post-template.mdx`](post-template.mdx)
to `src/content/writing/<slug>/index.mdx`.

## Page layout

Three columns on wide screens, taken from Thinking Machines' Connectionism and Tufte's handouts:

| Column | Width | What goes there |
|---|---|---|
| Contents | 200 px | Sticky list of `##` sections, current one highlighted |
| Text | 680 px max | Prose, formulas, figures, results and proofs |
| Notes | 260 px | Numbered references, notation cards, short asides, small figures |

Below 1320 px the contents column becomes a folding "Contents" bar above the text. Below 1000 px everything
is one column: numbered notes open under the line when you tap their number, and notation cards and asides
show inline as small white cards.

## Structure of a write-up

1. **Cover** (`cover:` or `coverVisual:` in frontmatter) in the site's style. It is also the link preview.
2. **Lead**: `<p class="lead">`, two or three sentences on what the post shows.
3. **Overview** (required): `<Overview learn build fresh />` right under the lead. Three rows: what the reader
   will learn, what we build, and what's new, meaning what the literature doesn't cover and what we prove or
   connect here. One to three short items per row; "What's new" names the proposition or experiment that backs it.
   `<InShort>` (findings) is optional and goes after it only when the findings aren't already clear.
4. **Sections** (`##`, sentence case, a claim when possible: "Momentum is a moving blur"). Use `###` sparingly.
   Every `##` and `###` opens with a `<Gist>` box: the section's key message as a short chain of logical steps,
   each bullet following from the one before, with a small sketch when a picture says it faster. A reader who
   reads only the headings and Gist boxes should get the whole argument. The prose after it explains and proves.
5. **Limitations and next steps**: a paragraph or two on what the result does not cover.
6. **References**: Markdown footnotes. They show in the margin and again at the end as "Notes and references".

The page adds the rest on its own: papers and patents from frontmatter, tags, "Cite this post", author card.

## Writing rules

- Prose paragraphs, one point each. Bullet lists only for real lists (steps, options, findings in `<InShort>`).
  A section made only of bullets reads like notes, not a write-up.
- Inline math (`$…$`) never breaks across lines, so keep it short (under ~30 characters of output). Anything
  longer goes in display math (`$$…$$`); display formulas too wide for a phone are scaled down to fit.
- Every symbol is defined the first time it appears, either in the sentence or in a `<Where>` card.
- Every main proposition or lemma is stated in a `<Theorem>` and proved in a `<Proof>` right under it.
- Every figure is referred to in the text ("Fig. 2 shows…") and its caption says what to look at.
- Numbers come from code in `code/<slug>/`; say where.
- Avoid the patterns in Wikipedia's "Signs of AI writing" (puffery, "it's not X, it's Y", rule-of-three lists,
  em-dash chains, vague attributions).

## Components

All of these work in any post without an import.

| Component | Use it for |
|---|---|
| `[^key]` footnote | References and short side remarks. Numbered note in the margin next to the line. |
| `<Aside label="…">…</Aside>` | Unnumbered margin note: context, a definition, "why this matters". Put it on its own line before the paragraph it belongs to. |
| `<Where items={{ '\\beta': 'momentum, 0.9' }} />` | Notation card for the formula that follows. `$…$` works inside the descriptions. Put it before the paragraph that leads into the formula. |
| `<Formula tex="…" caption="…" where={{…}} />` | The few formulas a reader should remember, on a white card, with an optional notation card. Everything else is plain `$$…$$`. |
| `<Theorem kind="Proposition" title="…">…</Theorem>` | A stated result. Numbered automatically (Proposition 1, Lemma 2, …), or pass `n`. Kinds: Proposition, Lemma, Theorem, Corollary, Definition, Claim. |
| `<Proof>…</Proof>` | Proof of the result above it, folded by default, ends with ∎. `<Proof open>` for short ones. |
| `<Gist>…</Gist>` | The key message under **every section and subsection heading**: 2–4 bullets that form one chain of reasoning ("Voice = excitation + filter" → what the excitation is → what the filter is → what follows). Optional small vector sketch: `<MySketch slot="visual" />` (≤ 220 px wide, no text inside). `label="…"` replaces "Key message". |
| `<Overview learn={[…]} build={[…]} fresh={[…]} />` | The opening card of every post (required). `$…$` works in items. `build` may be left out for a purely theoretical post. |
| `<InShort>` | The findings card under the lead. |
| `<Plot spec caption legend size>` | Every data plot: vector SVG drawn in the page, labels placed without overlaps. See "Figures" below. |
| `<Figure src caption size>` | Photos, screenshots and spectrograms only (things that are raster by nature). `size="body"` (default), `"wide"` (text + notes column), `"margin"` (small picture in the notes column). Captions start with "Fig. N —". |
| `<Audio src label meta note />` | One clip per row; original first, then each codec at its lowest good-sounding bitrate. One clip plays at a time. |
| `<KeyIdea>` | At most one or two per post: the sentence you'd want quoted. |
| `<RepoCode path lines title />` | Code from `code/<slug>/`, always in sync with the repo. |

Post-specific interactive figures live in `src/components/<slug>/` and are imported in the post.

## Figures

**Every plot and diagram is vector, drawn in the page.** No PNG/JPG plots: they blur on retina screens and
their text shrinks with the image on phones. Raster is only for things that are raster by nature (photos,
screenshots, spectrograms).

**No text may overlap other text, a curve or a marker**, on desktop or on a 390 px phone. Check both before
pushing.

Use `<Plot>` for curves, points and annotations. It draws an SVG at the real pixel size of the box (so
text is always 13–14 px, never scaled), in the site style: white card, dot grid, ink curves (solid, dashed,
dotted), Inter labels, JetBrains Mono numbers. It redraws on resize. Labels are placed automatically:
each label tries spots around its point, avoiding other labels, curves and markers, and gets a thin leader
line if it had to move away.

```mdx
import { xs, loss, blurred } from './data';   // plain TS next to the post

<Plot
  caption="Fig. 3 — What to look at."
  legend={[{ label: 'loss' }, { label: 'blurred', style: 'dashed' }, { label: 'minima', style: 'point' }]}
  spec={{
    x: [-5, 3], y: [-1, 2], aspect: 2, aspectPhone: 1.1,
    series: [{ x: xs, y: loss }, { x: xs, y: blurred(0.5), style: 'dashed', opacity: 0.45 }],
    points: [{ x: -2, y: 0 }],
    labels: [{ x: -2, y: 0, text: 'wide well', sub: 'survives every blur', prefer: 'below' },
             { x: 2.4, y: 1.1, text: 'ℓ = 1.2', kind: 'tag', phone: false }],
    xAxis: { label: 'x' }, yAxis: { label: 'L' },
  }}
/>
```

- `kind: 'tag'` is a short mono label (values, parameters); the default is a sentence-case note.
- `prefer` gives the first side to try; the placer moves it if that spot is taken.
- `phone: false` drops a label on narrow screens. Use it when the phone plot is crowded, and make sure the
  caption or text still carries that point.
- Captions start with "Fig. N —", say what to look at, and are the figure's title (no titles inside).

Interactive or unusual figures (3D, sliders, animations) live in `src/components/<slug>/` as Astro
components that build SVG in a script at the real box size, and reuse `src/lib/plot.ts` for labels. Never
put text in an SVG that is scaled with `viewBox` to fit the column: the text shrinks on phones and
hand-placed labels collide.

Palette: white or `#f5f5f7` backgrounds, ink `#1d1d1f`, grey `#6e6e73`. No colours unless the post needs
to tell series apart that dashes can't.

## Audio

Clips are 8 or 16 kHz WAV or Opus next to the post, quality-checked before they go in; no deliberately bad
examples.
