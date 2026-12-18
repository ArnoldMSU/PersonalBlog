/** Every page's social preview image: /og/<page path>.png (home is /og/index.png). */
import type { OgInput } from './render';
import type { OgShape } from './geometry';
import { getPosts, getPapers, getPatents, categoryLabel, readingTime, postVisual, type Post } from '../lib/content';
import { categories, type CategoryKey } from '../site.config';

/** Bump when the card design changes, so apps that cached old previews fetch the new ones. */
const OG_DESIGN = 4;
let inputs: Promise<Map<string, string>> | undefined;
/** Short content hash of a page's card, added as ?v= so Telegram, LinkedIn etc. refetch it when it changes. */
export async function ogVersion(pathname: string): Promise<string> {
  inputs ??= ogRoutes().then((rs) => new Map(rs.map((r) => [r.slug, JSON.stringify(r.input)])));
  const slug = ogPathFor(pathname).slice(4, -4);
  const { createHash } = await import('node:crypto');
  return createHash('sha1').update(`${OG_DESIGN}:${(await inputs).get(slug) ?? slug}`).digest('hex').slice(0, 8);
}

export const ogPathFor = (pathname: string) => `/og${pathname === '/' ? '/index' : pathname.replace(/\/$/, '')}.png`;

const visualShape: Record<string, OgShape> = { wind: 'torus', klein: 'klein', hopf: 'hopf', inn: 'inn', speech: 'speech' };

function paperShape(topics: string[]): OgShape {
  const t = topics.join(' ').toLowerCase();
  if (t.includes('integral neural')) return 'inn';
  if (t.includes('hamiltonian')) return 'torus';
  if (t.includes('topology') || t.includes('torsion')) return 'klein';
  return 'torus';
}

/** The post's cover image, cropped to the card's photo panel (2x), as a JPEG data URI. */
async function coverPhoto(p: Post): Promise<string | undefined> {
  const cover = p.data.cover as { fsPath?: string; src?: string } | undefined;
  let fsPath = cover?.fsPath;
  // SVG covers come without fsPath: find the file next to the post by its hashed name
  if (!fsPath && cover?.src && p.filePath) {
    const { dirname, join, basename } = await import('node:path');
    const { existsSync } = await import('node:fs');
    const name = basename(cover.src).replace(/\.[\w-]+(\.\w+)$/, '$1');
    const guess = join(dirname(p.filePath), name);
    if (existsSync(guess)) fsPath = guess;
  }
  if (!fsPath) return undefined;
  const sharp = (await import('sharp')).default;
  const jpg = await sharp(fsPath).rotate().resize(1008, 1100, cover?.src?.endsWith('.svg') ? { fit: 'contain', background: '#ffffff' } : { fit: 'cover', position: 'attention' }).jpeg({ quality: 82, mozjpeg: true }).toBuffer();
  return `data:image/jpeg;base64,${jpg.toString('base64')}`;
}

export async function ogRoutes(): Promise<{ slug: string; input: OgInput }[]> {
  const [posts, papers, patents] = await Promise.all([getPosts({ unlisted: true }), getPapers(), getPatents()]);
  const routes: { slug: string; input: OgInput }[] = [
    { slug: 'index', input: { eyebrow: 'CEO & co-founder — TheStage AI', title: 'Compression', titleMuted: '= Intelligence', shape: 'klein', layout: 'centered' } },
    { slug: 'writing', input: { eyebrow: 'Writing', title: 'Notes on research, companies', titleMuted: 'and fast AI.', shape: 'torus' } },
    { slug: 'papers', input: { eyebrow: 'Peer-reviewed · Patented', title: 'Papers', titleMuted: '& Patents', shape: 'klein' } },
    ...(Object.keys(categories) as CategoryKey[]).filter((k) => posts.some((p) => p.data.category === k)).map((k) => ({
      slug: `writing/topic/${k}`,
      input: { eyebrow: 'Writing', title: categories[k], shape: 'torus' as OgShape },
    })),
    ...(await Promise.all(posts.map(async (p) => ({
      slug: `writing/${p.id}`,
      input: {
        eyebrow: `${categoryLabel(p.data.category)} · ${readingTime(p)} min read`,
        title: p.data.title,
        titleMuted: p.data.titleMuted,
        shape: visualShape[postVisual(p)] ?? 'torus',
        photo: await coverPhoto(p),
      },
    })))),
    ...papers.map((p) => ({
      slug: `papers/${p.id}`,
      input: {
        eyebrow: ['Paper', p.data.venue, String(p.data.year)].filter(Boolean).join(' · '),
        title: p.data.title,
        shape: paperShape(p.data.topics),
        footer: p.data.award ? `${p.data.award} · solodskikh.dev` : undefined,
      },
    })),
    ...patents.map((p) => ({
      slug: `patents/${p.id}`,
      input: { eyebrow: `Patent · ${p.data.year} · ${p.data.offices.join(' ')}`, title: p.data.title, shape: 'torus' as OgShape },
    })),
  ];
  return routes;
}
