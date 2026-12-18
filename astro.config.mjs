// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeSidenotes from './src/lib/rehype-sidenotes.mjs';
import codeTheme from './src/styles/code-theme.json' with { type: 'json' };
import { site } from './src/site.config.ts';
import { readdirSync, readFileSync, statSync } from 'node:fs';

// Placeholder posts (title or excerpt in [brackets], from the mockups) stay out of the sitemap and are marked noindex.
const postsDir = new URL('./src/content/writing/', import.meta.url);
// Each post's last change (frontmatter `updated`, else `date`) becomes its <lastmod> in the sitemap.
const lastmod = new Map();
const placeholders = readdirSync(postsDir)
  .map((f) => {
    const file = statSync(new URL(f, postsDir)).isDirectory() ? new URL(`${f}/index.mdx`, postsDir) : new URL(f, postsDir);
    const src = readFileSync(file, 'utf8');
    const when = src.match(/^updated:\s*["']?([\d-]+)/m)?.[1] ?? src.match(/^date:\s*["']?([\d-]+)/m)?.[1];
    if (when) lastmod.set(`/writing/${f.replace(/\.mdx?$/, '')}/`, new Date(when).toISOString());
    return /^title:\s*["']?\[|^excerpt:\s*["']?\[Placeholder|^unlisted:\s*true/m.test(src) ? `/writing/${f.replace(/\.mdx?$/, '')}/` : null;
  })
  .filter(Boolean);

export default defineConfig({
  site: site.url,
  trailingSlash: 'ignore',
  // Never inline scripts into the HTML: the Content-Security-Policy (public/_headers)
  // allows only script files from this site. Other small assets may still be inlined.
  vite: { build: { assetsInlineLimit: (file) => (/\.[cm]?js$/.test(file) ? false : undefined) } },
  integrations: [mdx(), sitemap({
    filter: (page) => !placeholders.some((p) => page.endsWith(/** @type {string} */ (p))),
    serialize: (item) => {
      const when = lastmod.get(new URL(item.url).pathname);
      return when ? { ...item, lastmod: when } : item;
    },
  })],
  markdown: {
    // remark/rehype pipeline: $inline$ and $$display$$ math rendered with KaTeX at build time.
    processor: unified({
      remarkPlugins: [remarkMath],
      // Footnotes become numbered sidenotes in the right margin (src/lib/rehype-sidenotes.mjs).
      rehypePlugins: [[rehypeKatex, { strict: false }], rehypeSidenotes],
    }),
    shikiConfig: {
      // Custom light theme matching the site palette (src/styles/code-theme.json).
      theme: /** @type {any} */ (codeTheme),
      wrap: false,
    },
  },
});
