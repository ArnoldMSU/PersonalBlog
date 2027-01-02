import { defineCollection, reference } from 'astro:content';
import { glob, file } from 'astro/loaders';
import { z } from 'astro/zod';
import { categories } from './site.config';

const categoryKeys = Object.keys(categories) as [keyof typeof categories, ...(keyof typeof categories)[]];

/**
 * Posts: one folder per post, src/content/writing/<slug>/index.mdx (images live next to it),
 * or a single file src/content/writing/<slug>.mdx. The slug becomes the URL: /writing/<slug>/
 */
const writing = defineCollection({
  loader: glob({
    pattern: ['**/*.{md,mdx}', '!**/_*/**', '!**/_*'],
    base: './src/content/writing',
    generateId: ({ entry }) => entry.replace(/\.(md|mdx)$/, '').replace(/\/index$/, ''),
  }),
  schema: ({ image }) =>
    z.object({
      title: z.string(),
      /** Optional: the part of the title shown in grey, e.g. title "Why neural networks", titleMuted "should be continuous". */
      titleMuted: z.string().optional(),
      /** Optional: the post is part of a series. Shows "Name · Part n of N" in the header and the list of parts above Contents. */
      series: z.object({
        name: z.string(),
        part: z.number().int().positive(),
        parts: z.array(z.object({ title: z.string(), href: z.string().optional() })),
      }).optional(),
      subtitle: z.string().optional(),
      excerpt: z.string().optional(),
      category: z.enum(categoryKeys),
      date: z.coerce.date(),
      updated: z.coerce.date().optional(),
      /** Minutes. Computed from the text when omitted. */
      readingTime: z.number().optional(),
      cover: image().optional(),
      coverAlt: z.string().optional(),
      /** A live visual instead of a cover image: inn | hopf | wind | klein */
      coverVisual: z.enum(['inn', 'hopf', 'wind', 'klein', 'speech']).optional(),
      coverCaption: z.string().optional(),
      /** How the post header shows the cover: crop it to the wide band (cover, default) or show it whole in a shorter box (contain). */
      coverFit: z.enum(['cover', 'contain']).default('cover'),
      featured: z.boolean().default(false),
      draft: z.boolean().default(false),
      /** Built and reachable by URL, but kept out of lists, feeds, the sitemap and search (e.g. the template demo). */
      unlisted: z.boolean().default(false),
      tags: z.array(z.string()).default([]),
      /** DOI of an archived version (e.g. from Zenodo), like 10.5281/zenodo.1234567. Shown in "Cite this post". */
      doi: z.string().regex(/^10\.\d{4,9}\/\S+$/, 'DOI must look like 10.5281/zenodo.1234567').optional(),
      /** Papers and patents this post discusses (ids from src/data/*.yaml); cross-linked both ways. */
      papers: z.array(reference('papers')).default([]),
      patents: z.array(reference('patents')).default([]),
    }),
});

const link = z.object({ label: z.string(), url: z.url() });

const papers = defineCollection({
  loader: file('src/data/papers.yaml'),
  schema: z.object({
    id: z.string(),
    title: z.string(),
    authors: z.array(z.string()),
    /** How many of the first authors share first authorship (equal contribution), as marked in the paper. */
    equalContribution: z.number().int().min(2).optional(),
    year: z.number(),
    venue: z.string().optional(),
    venueFull: z.string().optional(),
    kind: z.enum(['conference', 'journal', 'chapter', 'thesis', 'preprint']).default('conference'),
    award: z.string().optional(),
    abstract: z.string().optional(),
    /** Plain-language description written for the site (paragraphs separated by a blank line). */
    summary: z.string().optional(),
    /** Diagram of the main idea, see src/components/ItemFigure.astro for the kinds. */
    figure: z.enum(['inn', 'hopf', 'wind', 'qsin', 'mixed', 'sr-operator', 'molecule', 'clip', 'transform', 'shift']).optional(),
    figureCaption: z.string().optional(),
    /** Formula shown on the qsin figure, when it should differ from the default. */
    figureFormula: z.string().optional(),
    doi: z.string().optional(),
    links: z.array(link).default([]),
    bibtex: z.string().optional(),
    topics: z.array(z.string()).default([]),
  }),
});

const patents = defineCollection({
  loader: file('src/data/patents.yaml'),
  schema: z.object({
    id: z.string(),
    title: z.string(),
    year: z.number(),
    offices: z.array(z.string()),
    status: z.enum(['published', 'granted', 'pending']).default('published'),
    granted: z.string().optional(),
    assignee: z.string().default('Huawei Technologies'),
    inventors: z.array(z.string()).default([]),
    abstract: z.string().optional(),
    /** Plain-language description written for the site (paragraphs separated by a blank line). */
    summary: z.string().optional(),
    /** Diagram of the main idea, see src/components/ItemFigure.astro for the kinds. */
    figure: z.enum(['inn', 'hopf', 'wind', 'qsin', 'mixed', 'sr-operator', 'molecule', 'clip', 'transform', 'shift']).optional(),
    figureCaption: z.string().optional(),
    /** Formula shown on the qsin figure, when it should differ from the default. */
    figureFormula: z.string().optional(),
    /** Individual publications in the family, e.g. { number: WO2021…A1, url: https://patents.google.com/… } */
    publications: z.array(z.object({ number: z.string(), url: z.url().optional(), status: z.string().optional() })).default([]),
    links: z.array(link).default([]),
    topics: z.array(z.string()).default([]),
  }),
});

export const collections = { writing, papers, patents };
