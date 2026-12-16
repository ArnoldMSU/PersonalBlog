// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import codeTheme from './src/styles/code-theme.json' with { type: 'json' };
import { site } from './src/site.config.ts';

export default defineConfig({
  site: site.url,
  trailingSlash: 'ignore',
  integrations: [mdx(), sitemap()],
  markdown: {
    // remark/rehype pipeline: $inline$ and $$display$$ math rendered with KaTeX at build time.
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [[rehypeKatex, { strict: false }]],
    }),
    shikiConfig: {
      // Custom light theme matching the site palette (src/styles/code-theme.json).
      theme: /** @type {any} */ (codeTheme),
      wrap: false,
    },
  },
});
