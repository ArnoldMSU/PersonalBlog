# Write-up template

Every long post on the site uses one layout and one structure. The live example is
[/writing/write-up-template/](https://solodskikh.dev/writing/write-up-template/) (unlisted: reachable by URL,
kept out of lists, feeds and search). Start a new post by copying [`post-template.mdx`](post-template.mdx)
to `src/content/writing/<slug>/index.mdx`.

## Page layout and style

The look follows Kirill's approved design (Figma, handoff kit "Article v4", Dec 17): Inter Medium for
everything, JetBrains Mono only for code, chart labels and small uppercase labels; ink `#1d1d1f`, greys
`#86868b` / `#a1a1a6`, page `#f5f5f7`, white cards; one accent, orange `#E8682A`, used only for the point of
each chart, the row "this post" is about, and the current item. No serif text, no full stops at the end
of headlines.

| Column | Width | What goes there |
|---|---|---|
| Contents | 200 px | Series list (if any) and sticky list of `##` sections |
| Text column | 760 px | Text (max 640 px), and every card: figures, plots, formula cards, code, results, key message, overview, audio |
| Notes column | 220 px, 48 px gap | Only numbered references, `<Aside>`, `<Where>` and `size="margin"` figures |

The right column is kept for references. No card, figure, table or code block ever reaches into it, so
never give a figure a fixed width above 760 px. Paragraphs stop at 640 px; cards use the whole 760.
Type: body 18/28, lead 22/32, H2 30, captions 12 mono; on phones body 17/26, lead 20/28, H2 26/32.
Spacing: paragraphs 24 apart, H2 64 above and 20 below, cards 40 above and below (phones: 20, 48/16, 32,
and 16 between two cards).

**Margin notes sit beside what they explain.** On desktop a script places every note: a numbered
note level with the line that cites it, a `<Where>` card level with the nearest display formula within
three blocks (put it right before or right after the formula's paragraph), an `<Aside>` or margin
figure level with the block after it. Notation cards and asides keep their spot first; numbered notes
take the first free space at or below their line, so a run of references never pushes a `<Where>` away
from its formula. A reference cited a second time shows as a one-line note. Avoid more than three or
four references in one paragraph: their notes stack down the margin past the paragraph. Check every
post at 1440 px and 1100 px that each card and note is level with its formula or sentence.

Below 1320 px the contents column becomes a folding "Contents" bar and text + notes are centred. Below
1080 px everything is one column: numbered notes open under the line when you tap their number, notation
cards and asides show inline as small white cards, and cards bleed 12 px past the text on each side.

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

## Principles of a clear write-up

Checklist drawn from Distill's "Research Debt" (Olah and Carter, 2017), Gopen and Swan's "The Science of
Scientific Writing" (1990), Simon Peyton Jones' "How to write a great research paper" and Ben Kuhn's notes
on writing. Go through it before sending a draft.

1. **Main insights first.** The lead and Overview say what we found and why it matters before any setup. A
   reader who stops after the first screen knows the result.
2. **One story, not a list of facts.** Write the questions the post answers near the top, then let each
   section answer one of them. Every section opens by saying why the reader should care, and ends with what
   the result gives: a prediction, a method, a number.
3. **Example before generality.** Show the picture or a small case first, then the general statement.
4. **Statement, then meaning.** A formal statement is followed by a short plain-language card: what it says,
   what it gives, and its glance figure. Proofs may be skipped without losing the thread.
5. **Explain, don't just shorten.** Distillation is work: pick the notation and the picture that make the
   idea obvious, and replace a weak one even if it is standard.
6. **Old to new in every sentence.** Start a sentence with what the reader already has; put the new,
   important part at the end, where the stress falls. Keep subject and verb close.
7. **Say what is new.** Name the prior work in one or two sentences each and state exactly what this post
   adds. Cite recent work, not only classics.
8. **Cut.** Every section, figure and code excerpt must earn its place. Two examples that build intuition are
   enough; a code excerpt only where the code is the clearest explanation. Final numbers only, with the
   details in the repository.
9. **Strict, short definitions.** Name each object by what it is: "a surface is a map $f: \mathbb{R}^d \to
   \mathbb{R}$", "a codec is a pair of maps, encoder $x \mapsto$ bits and decoder bits $\mapsto \hat x$". Say
   what "smooth", "stable" or "optimal" mean here in one line. Remind the main textbook definitions, do not
   copy the book.
10. **Every proposition says why we need it.** Before the statement, one sentence: which question it answers
    and what we use it for later. Keep only propositions the story uses; cut the rest.
11. **Notation in the margin.** Each new symbol gets a reminder in the right column (`<Where>` or a margin
    note) next to the formula that introduces it, so a reader never scrolls back.
12. **Questions, then short answers, then details.** After the intro, a card lists the natural questions;
    the next card answers each in one line and says what is new here. Sections then give the details.
13. **Audio and figures prove the point.** For codecs: a listening board near the top, audio at every stage,
    and only good-sounding examples. A figure shows one idea and is labelled so it reads without the text.
14. **Margin notes sit beside what they explain.** A note floats from where it is in the source, so put
    `<Where>` on the line right before its formula (or code block), never after it or after the next
    paragraph. A reference shows next to its citation: keep each one short (authors, short title, venue,
    year; under about 90 characters) and cite at most two or three works per paragraph, each where its
    idea is used, so the notes do not pile up and slide down the page. Check on desktop that every note
    starts within a line or two of its anchor.
15. **Every codec (or method) part has one short shape.** Main idea in two or three sentences, an
    optional small proposition, the real code that builds it with the post's framework (imports,
    the chain of stages, encode/decode, printed kbps and quality; a runnable file under
    code/<post>/examples/ shown with <RepoCode>, at most 44 columns so it fits a phone), the intuition as a figure, and an audio (or result) example of it working. Nothing
    more: no second example, no history beyond one line.
16. **Side topics: schematic plus a strict statement, proof by citation.** A topic the reader should know
    but that is not the post's contribution (for example line spectral frequencies) gets one figure, a
    precise proposition and a citation for the proof. Show, don't argue: where a claim is about what a
    method does to a signal, a before/after figure replaces the paragraph.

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
| `<Formula tex="…" caption="…" where={{…}} />` | The few formulas a reader should remember: grey panel in a white card, with the notation inside the card to its right, always level with the formula. Everything else is plain `$$…$$`. |
| `<Theorem kind="Proposition" title="…">…</Theorem>` | A stated result. Numbered automatically (Proposition 1, Lemma 2, …), or pass `n`. Kinds: Proposition, Lemma, Theorem, Corollary, Definition, Claim. |
| `<Proof>…</Proof>` | Proof of the result above it, folded by default, ends with ∎. `<Proof open>` for short ones. |
| `<Gist>…</Gist>` | The key message under **every section and subsection heading**: 2–4 bullets that form one chain of reasoning ("Voice = excitation + filter" → what the excitation is → what the filter is → what follows). Optional small vector sketch: `<MySketch slot="visual" />` (≤ 220 px wide, no text inside). `label="…"` replaces "Key message". |
| `<Overview learn={[…]} build={[…]} fresh={[…]} materials={[…]} />` | The opening card of every post (required). `$…$` works in items. `build` may be left out for a purely theoretical post. `materials` is its last row: `{ kind, label, href, note }` with kind `demo` (live demo or playground, shown first in orange), `code`, `data`, `paper` or `video`; an href starting `code/` points into this repo. Every post with code or a demo lists them here. |
| Demo pages | Every demo or playground page starts with `<BackToPost post="/writing/<slug>/" title="…" />` (src/components/BackToPost.astro): a pill that returns to the write-up the reader came from (falls back to `post`, or to /writing/ until that post is published). |
| `<Materials items={[…]} />` | The same list as a card of its own, e.g. again at the end of the post. |
| `<InShort>` | The findings card under the lead. |
| `<Plot spec caption legend size>` | Every data plot: vector SVG drawn in the page, labels placed without overlaps. See "Figures" below. |
| `<Figure src caption size>` | Photos, screenshots and spectrograms only (things that are raster by nature). `size="body"` (default), `"wide"` (text + notes column), `"margin"` (small picture in the notes column). Captions start with "Fig. N —". |
| `<Clips label="…">…</Clips>` | One card holding several `<Audio>` rows. Mark the row the post is about with `<Audio … accent />` (orange). |
| `<Audio src label meta note accent />` | One clip per row; original first, then each codec at its lowest good-sounding bitrate. One clip plays at a time. |
| `<KeyIdea>` | At most one or two per post: the sentence you'd want quoted. |
| `<RepoCode path lines title />` | Code from `code/<slug>/`, always in sync with the repo. |
| `<Scoreboard columns rows short highlight chip caption />` | Results table. `highlight` = index of the row this post is about (orange, with the `chip`, default "this post"); `short` = shorter headers for phones. Each part of a series repeats and extends it. |
| `<Tiles><Tile title badge tone>…</Tile></Tiles>` | 2–4 parallel ideas side by side (stacked on phones). `tone="accent"` gives the orange badge to the one this post is about. |
| `<Tabs tabs={[{label, meta}]}>…</Tabs>` | One figure for several inputs (male / female / fricative). One child per tab; `meta` is the mono line next to the tabs. |
| `<Panel label accent op>` / `<Panels>` | Labelled parts of a figure card. In `<Panels>` they sit in a row with an operator (`op="×"`, `op="="`) between them; stacked on phones. |
| `<Formula bare tex caption />` | Just the grey formula panel, for use inside a figure under its panels. |
| `<Figure audio="…" legend={[{label, style, accent}]}>` | A figure with a play button and a legend in its header (e.g. a spectrogram). Children replace `src`. |
| `<BitBudget title total items={[{label, bits, bps}]} />` | Where the bits go: capsule bars on a grey track, the largest in orange with its number inside. |
| `<NextPart label title description href />` | Card at the end of a post that leads to the next part of a series. |
| `series:` frontmatter | `{ name, part, parts: [{title, href}] }` adds "Name · Part n of N" to the header and the series list above Contents. |

Post-specific interactive figures live in `src/components/<slug>/` and are imported in the post.

## Figures

Chart style (from the design): no grid; only the end values on each axis, Inter 11 px `#a1a1a6`; main
line 2 px ink; reference or "before" lines 1.25 px `#b8b8bd`; the point of the chart 3.5 px orange; key
points orange with a white ring; reference levels dashed `#d2d2d7` 3/4. `<Plot>` spec extras: `bars`
(stem bars, `accent` for orange), `spans` (orange measured bracket like "T₀ = 7.2 ms"), `readout` (hover
line and value pill), `bare` (no card, for use in a `<Panel>`), `height`/`heightPhone`, label `accent`.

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
    x: [-5, 3], y: [-1, 2], aspect: 2, aspectPhone: 1.1, ref: { y: 0 }, xAxis: { ends: ['−5', '3'] },
    series: [{ x: xs, y: loss }, { x: xs, y: blurred(0.5), accent: true }],
    points: [{ x: -2, y: 0 }],
    labels: [{ x: -2, y: 0, text: 'wide well', sub: 'survives every blur', prefer: 'below' },
             { x: 2.4, y: 1.1, text: 'ℓ = 1.2', kind: 'tag', phone: false }],
  }}
/>
```

- Chart style (from the design): no grid; axis labels only at the two ends (`xAxis: { ends: ['0 ms', '32 ms'] }`),
  11 px grey; at most one dashed reference line (`ref: { y: 0 }`); ink 2 px for the main curve, `soft: true`
  for grey context lines (a spectrum), and `accent: true` on the one series that is the point of the chart
  (orange, 3.5 px). Points take `accent: true` too (orange with a white ring). Legend entries take `accent`.
- Never give a figure a minimum width: grids of small panels use `minmax(0, 1fr)` columns, so they shrink
  instead of pushing into the notes column.
- `kind: 'tag'` is a short mono label (values, parameters); the default is a sentence-case note.
- `prefer` gives the first side to try; the placer moves it if that spot is taken.
- `phone: false` drops a label on narrow screens. Use it when the phone plot is crowded, and make sure the
  caption or text still carries that point.
- Captions start with "Fig. N —", say what to look at, and are the figure's title (no titles inside).

Interactive or unusual figures (3D, sliders, animations) live in `src/components/<slug>/` as Astro
components that build SVG in a script at the real box size, and reuse `src/lib/plot.ts` for labels. Never
put text in an SVG that is scaled with `viewBox` to fit the column: the text shrinks on phones and
hand-placed labels collide.

Palette: white or `#f5f5f7` backgrounds, ink `#1d1d1f`, greys `#86868b` / `#a1a1a6` / `#b8b8bd`, and the one
orange accent `#E8682A` for the point of the chart. No other colours.

## Audio

Clips are 8 or 16 kHz WAV or Opus next to the post, quality-checked before they go in; no deliberately bad
examples.
