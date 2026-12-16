#!/usr/bin/env node
/**
 * Creates a Buttondown *draft* email for each published post that doesn't have one yet.
 * Nothing is sent: Kirill opens the draft in Buttondown, checks it and presses Send.
 *
 * Runs from .github/workflows/newsletter.yml after every push to main.
 * Needs the repository secret BUTTONDOWN_API_KEY (buttondown.com/requests → API keys).
 *
 * A post is skipped when it is a draft, a placeholder (title or excerpt in [brackets]),
 * dated before NEWSLETTER_SINCE, or already mentioned in an existing Buttondown email.
 * Usage: node scripts/newsletter-drafts.mjs [--dry-run]
 *        node scripts/newsletter-drafts.mjs --preview <slug>   (writes newsletter-preview.html)
 */
import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { renderEmail } from './newsletter-email.mjs';

const SITE = 'https://solodskikh.dev';
const NEWSLETTER_SINCE = '2026-12-16'; // posts dated earlier never get an email
const DIR = 'src/content/writing';
const API = 'https://api.buttondown.com/v1';
const dry = process.argv.includes('--dry-run');
const key = process.env.BUTTONDOWN_API_KEY;

/** Minimal frontmatter reader: flat `key: value` lines, enough for title/excerpt/date/draft. */
function frontmatter(src) {
  const m = src.match(/^---\n([\s\S]*?)\n---/);
  const out = {};
  if (!m) return out;
  for (const line of m[1].split('\n')) {
    const kv = line.match(/^([A-Za-z][\w-]*):\s*(.*)$/);
    if (!kv) continue;
    let v = kv[2].trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) v = v.slice(1, -1);
    out[kv[1]] = v;
  }
  return out;
}

function posts() {
  const list = [];
  for (const name of readdirSync(DIR)) {
    if (name.startsWith('_')) continue;
    const p = join(DIR, name);
    let file, slug;
    if (statSync(p).isDirectory()) {
      file = ['index.mdx', 'index.md'].map((f) => join(p, f)).find(existsSync);
      slug = name;
    } else if (/\.mdx?$/.test(name)) {
      file = p;
      slug = name.replace(/\.mdx?$/, '');
    }
    if (!file) continue;
    const src = readFileSync(file, 'utf8');
    const words = src.replace(/^---[\s\S]*?---/, '').replace(/<[^>]+>|\{[^}]*\}/g, ' ').split(/\s+/).filter(Boolean).length;
    const fm = frontmatter(src);
    list.push({ slug, minutes: Number(fm.readingTime) || Math.max(1, Math.round(words / 220)), ...fm });
  }
  return list;
}

const isPlaceholder = (s = '') => /^\s*\[.*\]\s*$/.test(s);

async function api(path, init = {}) {
  const res = await fetch(API + path, {
    ...init,
    headers: { Authorization: `Token ${key}`, 'Content-Type': 'application/json', ...(init.headers || {}) },
  });
  if (!res.ok) throw new Error(`${init.method || 'GET'} ${path}: ${res.status} ${await res.text()}`);
  return res.json();
}

/** Bodies of every email already in Buttondown (sent, scheduled or draft). */
async function existingBodies() {
  const bodies = [];
  for (const status of ['draft', 'scheduled', 'about_to_send', 'in_flight', 'sent', 'imported']) {
    let next = `/emails?status=${status}`;
    while (next) {
      const page = await api(next);
      for (const e of page.results || []) bodies.push(`${e.subject}\n${e.body}`);
      next = page.next ? page.next.replace(API, '') : null;
    }
  }
  return bodies;
}

function email(post) {
  const { subject, body } = renderEmail(post, SITE);
  // The editor-mode comment tells Buttondown to send our HTML as is instead of reading it as Markdown.
  return { subject, body: `<!-- buttondown-editor-mode: plaintext -->${body}`, status: 'draft' };
}

const previewAt = process.argv.indexOf('--preview');
if (previewAt > -1) {
  const slug = process.argv[previewAt + 1];
  const post = posts().find((p) => p.slug === slug);
  if (!post) throw new Error(`No post ${slug}`);
  const { writeFileSync } = await import('node:fs');
  writeFileSync('newsletter-preview.html', `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0">${renderEmail(post, SITE).body}`);
  console.log('Wrote newsletter-preview.html');
  process.exit(0);
}

const candidates = posts().filter(
  (p) => p.draft !== 'true' && !isPlaceholder(p.title) && !isPlaceholder(p.excerpt) && (p.date || '') >= NEWSLETTER_SINCE,
);
console.log(`Published posts eligible for the newsletter: ${candidates.map((p) => p.slug).join(', ') || 'none'}`);
if (!key) {
  console.log('BUTTONDOWN_API_KEY is not set; nothing to do.');
  process.exit(0);
}
if (!candidates.length) {
  // Still check that the key works, so a bad secret shows up as a failed run right away.
  const drafts = await api('/emails?status=draft');
  console.log(`Buttondown API key OK (${drafts.count ?? (drafts.results || []).length} drafts). Nothing to create.`);
  process.exit(0);
}

const bodies = await existingBodies();
for (const post of candidates) {
  const url = `${SITE}/writing/${post.slug}/`;
  if (bodies.some((b) => b.includes(url))) {
    console.log(`= ${post.slug}: already has an email`);
    continue;
  }
  const draft = email(post);
  if (dry) {
    console.log(`~ ${post.slug}: would create draft\n${JSON.stringify(draft, null, 2)}`);
    continue;
  }
  const created = await api('/emails', { method: 'POST', body: JSON.stringify(draft) });
  console.log(`+ ${post.slug}: draft created (${created.id})`);
}
