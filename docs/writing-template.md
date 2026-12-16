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
3. **In short**: `<InShort>` with three or four findings a reader keeps if they stop there.
4. **Sections** (`##`, sentence case, a claim when possible: "Momentum is a moving blur"). Use `###` sparingly.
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
| `<InShort>` | The findings card under the lead. |
| `<Figure src caption size>` | `size="body"` (default), `"wide"` (text + notes column, for plots that need room), `"margin"` (small picture in the notes column). Captions start with "Fig. N —". |
| `<Audio src label meta note />` | One clip per row; original first, then each codec at its lowest good-sounding bitrate. One clip plays at a time. |
| `<KeyIdea>` | At most one or two per post: the sentence you'd want quoted. |
| `<RepoCode path lines title />` | Code from `code/<slug>/`, always in sync with the repo. |

Post-specific interactive figures live in `src/components/<slug>/` and are imported in the post.

## Figures and audio

Figures use the site palette: `#f5f5f7` or white backgrounds, ink `#1d1d1f`, grey `#6e6e73`, Inter for labels
and JetBrains Mono for numbers, no chart titles inside the image (the caption is the title). Export at 2× the
displayed width. Audio clips are 8 or 16 kHz WAV or Opus next to the post, quality-checked before they go in;
no deliberately bad examples.
