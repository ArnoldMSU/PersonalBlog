/** Citation formats for posts: BibTeX, APA 7 text, and Google Scholar (Highwire) meta tags. */
import { site } from '../site.config';
import type { Post } from './content';
import { fullTitle, postUrl, categoryLabel, readingTime, wordCount } from './content';

const STOP = new Set(['a', 'an', 'the', 'on', 'of', 'in', 'and', 'to', 'for', 'why', 'how', 'what', 'is', 'are']);
const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];

export const absUrl = (p: Post) => new URL(postUrl(p), site.url).toString();
export const doiUrl = (doi: string) => `https://doi.org/${doi}`;

/** Text without the [placeholder] brackets used in drafts. */
const clean = (s: string) => s.replace(/^\[|\]$/g, '').trim();

export function citeKey(p: Post): string {
  const words = clean(fullTitle(p)).toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const word = words.find((w) => !STOP.has(w)) ?? words[0] ?? 'post';
  return `${site.author.family.toLowerCase()}${p.data.date.getUTCFullYear()}${word}`;
}

const bibEscape = (s: string) => s.replace(/([&%$#_])/g, '\\$1');

export function postBibtex(p: Post): string {
  const d = p.data.date;
  const lines = [
    `@misc{${citeKey(p)},`,
    `  author       = {${site.author.family}, ${site.author.given}},`,
    `  title        = {{${bibEscape(clean(fullTitle(p)))}}},`,
    `  howpublished = {\\url{${absUrl(p)}}},`,
    `  year         = {${d.getUTCFullYear()}},`,
    `  month        = ${MONTHS[d.getUTCMonth()]},`,
    `  note         = {Blog post},`,
    p.data.doi ? `  doi          = {${p.data.doi}},` : '',
    '}',
  ];
  return lines.filter(Boolean).join('\n');
}

/** APA 7 reference for a blog post. Returns parts so the title can be set in italics. */
export function postApa(p: Post) {
  const d = p.data.date;
  const date = `${d.getUTCFullYear()}, ${d.toLocaleDateString('en-US', { month: 'long', day: 'numeric', timeZone: 'UTC' })}`;
  const host = new URL(site.url).host;
  const link = p.data.doi ? doiUrl(p.data.doi) : absUrl(p);
  const before = `${site.author.family}, ${site.author.given[0]}. (${date}). `;
  const title = clean(fullTitle(p));
  const after = `. ${host}. ${link}`;
  return { before, title, after, text: before + title + after, link };
}

/** Highwire Press tags read by Google Scholar, Zotero and Mendeley. */
export function postMeta(p: Post): { name: string; content: string }[] {
  const d = p.data.date;
  const ymd = `${d.getUTCFullYear()}/${String(d.getUTCMonth() + 1).padStart(2, '0')}/${String(d.getUTCDate()).padStart(2, '0')}`;
  const tags = [
    { name: 'citation_title', content: clean(fullTitle(p)) },
    { name: 'citation_author', content: `${site.author.family}, ${site.author.given}` },
    ...(site.author.orcid ? [{ name: 'citation_author_orcid', content: site.author.orcid }] : []),
    { name: 'citation_publication_date', content: ymd },
    { name: 'citation_online_date', content: ymd },
    { name: 'citation_publisher', content: site.name },
    { name: 'citation_abstract_html_url', content: absUrl(p) },
    { name: 'citation_fulltext_html_url', content: absUrl(p) },
    { name: 'citation_language', content: 'en' },
    ...(p.data.doi ? [{ name: 'citation_doi', content: p.data.doi }] : []),
    ...(p.data.tags.length ? [{ name: 'citation_keywords', content: p.data.tags.join('; ') }] : []),
    { name: 'DC.title', content: clean(fullTitle(p)) },
    { name: 'DC.creator', content: `${site.author.family}, ${site.author.given}` },
    { name: 'DC.date', content: d.toISOString().slice(0, 10) },
    { name: 'DC.type', content: 'Text' },
    ...(p.data.doi ? [{ name: 'DC.identifier', content: `doi:${p.data.doi}` }] : []),
  ];
  return tags;
}

/** schema.org JSON-LD (ScholarlyArticle + BlogPosting). */
/**
 * schema.org BlogPosting for a post. `image` is the page's social card URL (with its ?v=
 * version), so search engines and the Open Graph tags point at the same picture.
 */
export function postJsonLd(p: Post, image?: string): string {
  const author: Record<string, unknown> = { '@type': 'Person', '@id': `${site.url}/#person`, name: site.name, givenName: site.author.given, familyName: site.author.family, url: site.url };
  if (site.author.orcid) author.sameAs = `https://orcid.org/${site.author.orcid}`;
  const d = p.data;
  const series = d.series;
  return JSON.stringify({
    '@context': 'https://schema.org',
    '@type': ['BlogPosting', 'ScholarlyArticle'],
    headline: clean(fullTitle(p)),
    name: clean(fullTitle(p)),
    description: d.subtitle ?? d.excerpt,
    ...(d.excerpt && d.subtitle ? { abstract: d.excerpt } : {}),
    datePublished: d.date.toISOString(),
    dateModified: (d.updated ?? d.date).toISOString(),
    author,
    publisher: { '@id': `${site.url}/#person` },
    url: absUrl(p),
    mainEntityOfPage: { '@type': 'WebPage', '@id': absUrl(p) },
    isPartOf: { '@id': `${site.url}/#website` },
    image: {
      '@type': 'ImageObject',
      url: image ?? new URL(`/og/writing/${p.id}.png`, site.url).toString(),
      width: 1200,
      height: 630,
      ...(d.coverAlt ? { caption: d.coverAlt } : {}),
    },
    inLanguage: 'en',
    articleSection: categoryLabel(d.category),
    keywords: d.tags.join(', ') || undefined,
    ...(d.tags.length ? { about: d.tags.map((t) => ({ '@type': 'Thing', name: t })) } : {}),
    wordCount: wordCount(p),
    timeRequired: `PT${readingTime(p)}M`,
    isAccessibleForFree: true,
    ...(series ? { position: series.part, isPartOf: [{ '@id': `${site.url}/#website` }, { '@type': 'CreativeWorkSeries', name: series.name }] } : {}),
    ...(d.doi ? { identifier: { '@type': 'PropertyValue', propertyID: 'DOI', value: d.doi }, sameAs: doiUrl(d.doi) } : {}),
  });
}
