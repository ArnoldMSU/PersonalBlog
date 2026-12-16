/** Every page's social preview image: /og/<page path>.png (home is /og/index.png). */
import type { OgInput } from './render';
import type { OgShape } from './geometry';
import { getPosts, getPapers, getPatents, categoryLabel, readingTime } from '../lib/content';
import { categories, type CategoryKey } from '../site.config';

export const ogPathFor = (pathname: string) => `/og${pathname === '/' ? '/index' : pathname.replace(/\/$/, '')}.png`;

const visualShape: Record<string, OgShape> = { wind: 'torus', klein: 'klein', hopf: 'hopf', inn: 'inn' };

function paperShape(topics: string[]): OgShape {
  const t = topics.join(' ').toLowerCase();
  if (t.includes('integral neural')) return 'inn';
  if (t.includes('hamiltonian')) return 'torus';
  if (t.includes('topology') || t.includes('torsion')) return 'klein';
  return 'torus';
}

export async function ogRoutes(): Promise<{ slug: string; input: OgInput }[]> {
  const [posts, papers, patents] = await Promise.all([getPosts(), getPapers(), getPatents()]);
  const routes: { slug: string; input: OgInput }[] = [
    { slug: 'index', input: { eyebrow: 'CEO & co-founder — TheStage AI', title: 'Kirill Solodskikh', titleMuted: 'compresses intelligence.', shape: 'klein' } },
    { slug: 'writing', input: { eyebrow: 'Writing', title: 'Notes on research, companies', titleMuted: 'and fast AI.', shape: 'torus' } },
    { slug: 'papers', input: { eyebrow: 'Peer-reviewed · Patented', title: 'Papers', titleMuted: '& Patents', shape: 'klein' } },
    ...(Object.keys(categories) as CategoryKey[]).map((k) => ({
      slug: `writing/topic/${k}`,
      input: { eyebrow: 'Writing', title: categories[k], shape: 'torus' as OgShape },
    })),
    ...posts.map((p) => ({
      slug: `writing/${p.id}`,
      input: {
        eyebrow: `${categoryLabel(p.data.category)} · ${readingTime(p)} min read`,
        title: p.data.title,
        titleMuted: p.data.titleMuted,
        shape: visualShape[p.data.coverVisual ?? ''] ?? 'torus',
      },
    })),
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
