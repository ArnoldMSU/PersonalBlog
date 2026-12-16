import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { getPosts, postUrl, fullTitle } from '../lib/content';
import { site } from '../site.config';

export async function GET(context: APIContext) {
  const posts = await getPosts();
  return rss({
    title: site.name,
    description: site.description,
    site: context.site ?? site.url,
    items: posts.map((p) => ({
      title: fullTitle(p),
      description: p.data.subtitle ?? p.data.excerpt,
      pubDate: p.data.date,
      link: postUrl(p),
      categories: [p.data.category, ...p.data.tags],
    })),
  });
}
