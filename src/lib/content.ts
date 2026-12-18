import { getCollection, type CollectionEntry } from 'astro:content';
import { categories, site, type CategoryKey } from '../site.config';

export type Post = CollectionEntry<'writing'>;
export type Paper = CollectionEntry<'papers'>;
export type Patent = CollectionEntry<'patents'>;

/** Drafts are visible in `npm run dev` and hidden in production builds. */
const showDrafts = import.meta.env.DEV;

/** Posts for lists and feeds. Pass { unlisted: true } to also get unlisted posts (their pages still get built). */
export async function getPosts(opts: { unlisted?: boolean } = {}): Promise<Post[]> {
  const posts = await getCollection('writing', (p) => (showDrafts || !p.data.draft) && (opts.unlisted || !p.data.unlisted));
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export async function getPapers(): Promise<Paper[]> {
  const papers = await getCollection('papers');
  return papers.sort((a, b) => b.data.year - a.data.year);
}

/** Patents in display order: oldest family first, as in the design. */
export async function getPatents(): Promise<Patent[]> {
  const patents = await getCollection('patents');
  return patents.sort((a, b) => a.data.year - b.data.year);
}

export const postUrl = (p: Post) => `/writing/${p.id}/`;
export const paperUrl = (p: Paper) => `/papers/${p.id}/`;
export const patentUrl = (p: Patent) => `/patents/${p.id}/`;
export const topicUrl = (k: CategoryKey) => `/writing/topic/${k}/`;
export const categoryLabel = (k: CategoryKey) => categories[k];

/** Geometric figure used when a post has no cover image and no coverVisual (cards and link preview). */
const categoryVisual: Record<CategoryKey, 'inn' | 'hopf' | 'wind' | 'klein'> = { research: 'wind', companies: 'hopf', thestage: 'inn' };
export const postVisual = (p: Post) => p.data.coverVisual ?? categoryVisual[p.data.category];

export function readingTime(p: Post): number {
  if (p.data.readingTime) return p.data.readingTime;
  const text = (p.body ?? '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/^import .*$/gm, ' ')
    .replace(/<[^>]+>/g, ' ');
  const words = text.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / 220));
}

/**
 * The title as one line of plain text (page title, search results, feeds, citations). The
 * grey part follows a colon unless the first part already ends in punctuation, so
 * "Speech compression, part 1" + "from a vocal tract…" reads as one sentence.
 */
export function fullTitle(p: Post): string {
  const { title, titleMuted } = p.data;
  if (!titleMuted) return title;
  return /[.:;,?!—–-]$/.test(title.trim()) ? `${title} ${titleMuted}` : `${title}: ${titleMuted}`;
}

/** Words of prose in a post (MDX imports, code blocks and tags left out). */
export function wordCount(p: Post): number {
  return (p.body ?? '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/^(import|export) .*$/gm, ' ')
    .replace(/<[^>]+>/g, ' ')
    .split(/\s+/)
    .filter((w) => /[A-Za-z]/.test(w)).length;
}

export const fmtMonth = (d: Date) =>
  d.toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' }).toUpperCase();
export const fmtDate = (d: Date) =>
  d.toLocaleDateString('en-US', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

/** Featured post first (or newest), then the rest. */
export function splitFeatured(posts: Post[]): [Post | undefined, Post[]] {
  const featured = posts.find((p) => p.data.featured) ?? posts[0];
  return [featured, posts.filter((p) => p !== featured)];
}

/** Up to `n` posts to read next: same category first, then newest. */
export function related(all: Post[], current: Post, n = 3): Post[] {
  const others = all.filter((p) => p.id !== current.id);
  const same = others.filter((p) => p.data.category === current.data.category);
  const rest = others.filter((p) => p.data.category !== current.data.category);
  return [...same, ...rest].slice(0, n);
}

/** Posts that reference a given paper or patent id in their frontmatter. */
export function postsCiting(all: Post[], kind: 'papers' | 'patents', id: string): Post[] {
  return all.filter((p) => p.data[kind].some((r) => r.id === id));
}

export function stats(papers: Paper[], patents: Patent[]) {
  const venues = [...new Set(papers.map((p) => p.data.venue).filter(Boolean))] as string[];
  const short = venues.map((v) => (v === 'Sbornik: Mathematics' ? 'Sbornik Math.' : v)).filter((v) => v.length < 16);
  const grantedOffices = [...new Set(patents.filter((p) => p.data.granted).map((p) => p.data.granted!.slice(0, 2)))];
  return [
    { n: papers.length, label: `Papers · ${short.slice(0, 3).join(', ')}` },
    { n: patents.length, label: 'Patent families' },
    { n: site.patentPublications, label: `Patent publications · ${site.patentOffices}` },
    { n: patents.filter((p) => p.data.status === 'granted').length, label: `Granted · ${grantedOffices.join(', ')}` },
  ];
}

/** Bold-able author list: returns [name, isMe] pairs. */
/** [name, is Kirill, shares first authorship] for each author. */
export const authorParts = (authors: string[], equal = 0) =>
  authors.map((a, i) => [a, /Solodskikh/.test(a), i < equal] as const);

export function bibtex(p: Paper): string {
  if (p.data.bibtex) return p.data.bibtex.trim();
  const first = p.data.authors[0].split(' ').pop()!.toLowerCase();
  const key = `${first}${p.data.year}${p.data.title.split(/\s+/)[0].toLowerCase().replace(/[^a-z]/g, '')}`;
  const type = p.data.kind === 'journal' ? 'article' : p.data.kind === 'chapter' ? 'incollection' : 'inproceedings';
  const venueField = p.data.kind === 'journal' ? 'journal' : 'booktitle';
  const lines = [
    `@${type}{${key},`,
    `  title     = {${p.data.title}},`,
    `  author    = {${p.data.authors.join(' and ')}},`,
    p.data.venueFull || p.data.venue ? `  ${venueField.padEnd(9)} = {${p.data.venueFull ?? p.data.venue}},` : '',
    `  year      = {${p.data.year}},`,
    p.data.doi ? `  doi       = {${p.data.doi}},` : '',
    '}',
  ];
  return lines.filter(Boolean).join('\n');
}
