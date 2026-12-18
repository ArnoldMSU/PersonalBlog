/** Structured data (schema.org JSON-LD) and description helpers for search engines. */
import { site } from '../site.config';
import type { Paper, Patent } from './content';

const abs = (path: string) => new URL(path, site.url).toString();

export const ids = {
  person: `${site.url}/#person`,
  website: `${site.url}/#website`,
};

/** Profile links that count as "the same person" (X is left out until a handle is set). */
export const sameAs = [site.links.linkedin, site.links.scholar, /x\.com\/\w/.test(site.links.x) ? site.links.x : '']
  .concat(site.author.orcid ? [`https://orcid.org/${site.author.orcid}`] : [])
  .filter(Boolean);

/** Shorten text to a search-snippet length on a word boundary. */
export function snippet(text: string, max = 160): string {
  const t = text.replace(/\s+/g, ' ').trim();
  if (t.length <= max) return t;
  const cut = t.slice(0, max - 1);
  return `${cut.slice(0, cut.lastIndexOf(' ')).replace(/[,;:.\s]+$/, '')}…`;
}

export const authorRef = { '@type': 'Person', '@id': ids.person, name: site.name, url: site.url };

export function personLd() {
  return {
    '@type': 'Person',
    '@id': ids.person,
    name: site.name,
    givenName: site.author.given,
    familyName: site.author.family,
    url: site.url,
    image: abs(site.portrait),
    jobTitle: 'CEO and co-founder',
    worksFor: { '@type': 'Organization', name: 'TheStage AI', url: site.links.company },
    knowsAbout: ['Neural network compression', 'Quantization', 'Pruning', 'Integral Neural Networks', 'Topology', 'Integrable Hamiltonian systems'],
    sameAs,
  };
}

export function homeLd() {
  return {
    '@context': 'https://schema.org',
    '@graph': [
      { '@type': 'WebSite', '@id': ids.website, url: site.url, name: site.name, description: site.description, inLanguage: 'en', publisher: { '@id': ids.person } },
      { '@type': 'ProfilePage', url: site.url, name: site.title, mainEntity: personLd(), isPartOf: { '@id': ids.website } },
    ],
  };
}

const sections: Record<string, { name: string; url: string }> = {
  writing: { name: 'Writing', url: '/writing/' },
  papers: { name: 'Papers & Patents', url: '/papers/' },
  patents: { name: 'Papers & Patents', url: '/papers/' },
};

/** Home › Section › Page, derived from the URL. */
export function breadcrumbLd(pathname: string, title?: string) {
  const parts = pathname.split('/').filter(Boolean);
  if (!parts.length) return null;
  const items = [{ name: 'Home', url: '/' }];
  const sec = sections[parts[0]];
  if (sec) items.push(sec);
  if (parts.length > 1 && title) items.push({ name: title, url: pathname });
  if (items.length < 2) return null;
  return {
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: items.map((it, i) => ({ '@type': 'ListItem', position: i + 1, name: it.name, item: abs(it.url) })),
  };
}

export function paperLd(paper: Paper, url: string, image: string) {
  const d = paper.data;
  return {
    '@context': 'https://schema.org',
    '@type': 'ScholarlyArticle',
    headline: d.title,
    name: d.title,
    url,
    image,
    datePublished: String(d.year),
    author: d.authors.map((a) => (a.includes(site.author.family) ? authorRef : { '@type': 'Person', name: a })),
    ...(d.venueFull || d.venue ? { isPartOf: { '@type': d.kind === 'journal' ? 'Periodical' : 'PublicationEvent', name: d.venueFull ?? d.venue } } : {}),
    ...(d.summary || d.abstract ? { description: snippet(d.summary ?? d.abstract ?? '', 300) } : {}),
    ...(d.doi ? { identifier: { '@type': 'PropertyValue', propertyID: 'DOI', value: d.doi }, sameAs: `https://doi.org/${d.doi}` } : {}),
    ...(d.topics.length ? { keywords: d.topics.join(', ') } : {}),
    ...(d.award ? { award: d.award } : {}),
  };
}

export function patentLd(patent: Patent, url: string, image: string) {
  const d = patent.data;
  return {
    '@context': 'https://schema.org',
    '@type': 'CreativeWork',
    additionalType: 'Patent',
    name: d.title,
    url,
    image,
    dateCreated: String(d.year),
    creator: d.inventors.length ? d.inventors.map((a) => (a.includes(site.author.family) ? authorRef : { '@type': 'Person', name: a })) : [authorRef],
    copyrightHolder: { '@type': 'Organization', name: d.assignee },
    ...(d.summary || d.abstract ? { description: snippet(d.summary ?? d.abstract ?? '', 300) } : {}),
    ...(d.publications.length ? { identifier: d.publications.map((p) => p.number), sameAs: d.publications.map((p) => p.url).filter(Boolean) } : {}),
    ...(d.topics.length ? { keywords: d.topics.join(', ') } : {}),
  };
}

/** A live demo page of a write-up (runs in the browser, free, linked to its post and code). */
export function demoLd(o: { name: string; description: string; path: string; post: string; code: string }) {
  return {
    '@context': 'https://schema.org',
    '@type': 'WebApplication',
    name: o.name,
    description: o.description,
    url: abs(o.path),
    applicationCategory: 'MultimediaApplication',
    operatingSystem: 'Any (runs in a web browser)',
    browserRequirements: 'Requires WebAssembly and the Web Audio API',
    isAccessibleForFree: true,
    offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
    author: authorRef,
    isPartOf: { '@id': ids.website },
    subjectOf: { '@type': 'BlogPosting', url: abs(o.post) },
    codeRepository: o.code,
  };
}
