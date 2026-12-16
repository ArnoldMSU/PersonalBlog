# Making posts citable

Every post ends with a **Cite this post** card (APA and BibTeX, with copy buttons). The page header has a
**Cite** button that jumps to it. Each post also carries Google Scholar / Zotero metadata (`citation_*` and
Dublin Core meta tags, plus schema.org JSON-LD), so reference managers pick up the title, author and date
when someone saves the page.

That is enough for people to cite a post as a web source. A **DOI** makes the citation permanent: it keeps
working even if the site moves, and many venues and indexers prefer it. DOIs are free on Zenodo (run by CERN).

## Getting a DOI for a post on Zenodo

Do this once a post is final. It takes about ten minutes.

1. **Make a PDF of the post.** Open it in Chrome, Print, Save as PDF. Code blocks and figures are kept.
2. Sign in to [zenodo.org](https://zenodo.org) (GitHub or ORCID login works) and click **New upload**.
3. Upload the PDF and fill in the record:
   - **Do you already have a DOI?** No. Then click **Get a DOI now!** to reserve the DOI before publishing.
   - **Resource type:** Publication. Pick the closest subtype (Preprint, or Other).
   - **Title, creators, publication date, description:** copy them from the post. Add your ORCID to the creator.
   - **Related works:** add the post URL, relation "Is identical to", so the record links back to the blog.
   - **License:** CC BY 4.0 is the usual choice for writing.
4. Copy the reserved DOI (it looks like `10.5281/zenodo.1234567`) into the post's frontmatter:
   ```yaml
   doi: 10.5281/zenodo.1234567
   ```
5. Click **Publish** on Zenodo, then commit the post. The DOI now appears in the header chips, in both
   citation formats, and in the meta tags. A published Zenodo record can't be deleted, so publish the
   final version. Later edits can go out as a **new version** of the same record.

Tip: when the post has code in `code/<post-slug>/`, upload that folder as a ZIP in the same record, so
the DOI covers the text and the code together.

## Other options

- **Rogue Scholar** ([rogue-scholar.org](https://rogue-scholar.org)) archives science blogs from their RSS feed
  (`/rss.xml`) and registers DOIs for every post automatically. It suits a blog that publishes regularly. The
  blog has to be accepted first.
- **ORCID:** set `author.orcid` in `src/site.config.ts` (just the ID, e.g. `0000-0002-1825-0097`). It is then added to
  the metadata of every post. Add the DOI'd posts to your ORCID record as works.
- **The repository itself:** `CITATION.cff` in the repo root makes GitHub show a "Cite this repository" button for
  the code. Zenodo's GitHub integration can also issue a DOI for each release of the repo.
