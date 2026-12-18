/**
 * Social preview images (Open Graph / Twitter cards), 1200×630 PNG, rendered at build time:
 * site typography on the left, a wireframe surface on a dotted white panel on the right.
 * Text is converted to outlines with opentype.js, so the PNG looks the same everywhere.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import opentype from 'opentype.js';
import { Resvg } from '@resvg/resvg-js';
import { shape, toSvg, type OgShape } from './geometry';

export const OG_W = 1200;
export const OG_H = 630;

const fontDir = resolve(process.cwd(), 'src/og/fonts');
const load = (f: string) => {
  const b = readFileSync(resolve(fontDir, f));
  return opentype.parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
let fonts: { sans: opentype.Font; mono: opentype.Font } | null = null;
const F = () => (fonts ??= { sans: load('Inter-Medium.ttf'), mono: load('JetBrainsMono-Regular.ttf') });

const INK = '#1d1d1f', INK2 = '#6e6e73', MUTED = '#86868b';

/** Lays out a string glyph by glyph (with kerning and letter-spacing in em) and returns path data + width. */
function textPath(font: opentype.Font, text: string, x: number, y: number, size: number, tracking = 0) {
  const scale = size / font.unitsPerEm;
  const glyphs = font.stringToGlyphs(text);
  let cx = x, d = '';
  glyphs.forEach((g, i) => {
    d += g.getPath(cx, y, size).toPathData(2);
    const kern = i < glyphs.length - 1 ? font.getKerningValue(g, glyphs[i + 1]) : 0;
    cx += ((g.advanceWidth ?? 0) + kern) * scale + tracking * size;
  });
  return { d, w: cx - x };
}
const measure = (font: opentype.Font, text: string, size: number, tracking = 0) => textPath(font, text, 0, 0, size, tracking).w;

interface Word { t: string; muted: boolean }

/** Greedy word wrap of a two-colour title. Returns lines of words. */
function wrap(words: Word[], size: number, maxW: number, tracking: number) {
  const { sans } = F();
  const space = measure(sans, ' ', size, tracking);
  const lines: Word[][] = [[]]; let w = 0;
  for (const word of words) {
    const ww = measure(sans, word.t, size, tracking);
    const line = lines[lines.length - 1];
    if (line.length && w + space + ww > maxW) { lines.push([word]); w = ww; }
    else { line.push(word); w += (line.length > 1 ? space : 0) + ww; }
  }
  return { lines, space };
}

export interface OgInput {
  eyebrow: string;
  title: string;
  titleMuted?: string;
  shape: OgShape;
  footer?: string;
  /** Cover photo as a data: URI. Shown in the right panel instead of the figure. */
  photo?: string;
  /**
   * 'centered' puts the figure and title in a square panel in the middle, for cards that apps
   * often show as a square thumbnail (Slack, iMessage, Linear crop the centre 630×630).
   */
  layout?: 'split' | 'centered';
}

/** Centre-square card: everything that matters sits in the middle 630×630, side columns are extras. */
function centeredSvg(o: OgInput): string {
  const { sans, mono } = F();
  const S = 570, PX = (OG_W - S) / 2, PY = (OG_H - S) / 2, PAD = 64;
  const tracking = -0.045;
  let size = 56;
  const full = [o.title, o.titleMuted].filter(Boolean).join(' ');
  while (size > 30 && measure(sans, full, size, tracking) > S - 96) size -= 2;
  const a = textPath(sans, o.title, 0, 0, size, tracking);
  const space = measure(sans, ' ', size, tracking);
  const mw = o.titleMuted ? measure(sans, o.titleMuted, size, tracking) + space : 0;
  const tx = OG_W / 2 - (a.w + mw) / 2, ty = PY + S - 64;
  const t1 = textPath(sans, o.title, tx, ty, size, tracking);
  const t2 = o.titleMuted ? textPath(sans, o.titleMuted, tx + a.w + space, ty, size, tracking) : null;
  const geo = toSvg(shape(o.shape, OG_W / 2, PY + (S - 110) / 2 + 8, S - 110));

  const eyeLines = o.eyebrow.toUpperCase().split(/\s+[—·]\s+/);
  const eyebrow = eyeLines.map((l, i) => textPath(mono, l, PAD, 92 + i * 26, 15, 0.02).d).join('');
  const name1 = textPath(sans, 'Kirill', PAD + 22, OG_H - 104, 24, -0.02);
  const name2 = textPath(sans, 'Solodskikh', PAD + 22, OG_H - 74, 24, -0.02);
  const footW = measure(mono, o.footer ?? 'solodskikh.dev', 15, 0.02);
  const foot = textPath(mono, o.footer ?? 'solodskikh.dev', OG_W - PAD - footW, OG_H - 78, 15, 0.02);

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${OG_W}" height="${OG_H}" viewBox="0 0 ${OG_W} ${OG_H}">
<defs>
  <pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse" x="${PX}" y="${PY}"><circle cx="12" cy="12" r="1.1" fill="#d2d2d7"/></pattern>
  <clipPath id="panel"><rect x="${PX}" y="${PY}" width="${S}" height="${S}" rx="40"/></clipPath>
</defs>
<rect width="100%" height="100%" fill="#f5f5f7"/>
<rect x="${PX}" y="${PY}" width="${S}" height="${S}" rx="40" fill="#ffffff"/>
<rect x="${PX}" y="${PY}" width="${S}" height="${S}" rx="40" fill="url(#dots)"/>
<g clip-path="url(#panel)">${geo}</g>
<path d="${t1.d}" fill="${INK}"/>${t2 ? `<path d="${t2.d}" fill="${MUTED}"/>` : ''}
<path d="${eyebrow}" fill="${INK2}"/>
<circle cx="${PAD + 6}" cy="${OG_H - 113}" r="6" fill="#34c759"/>
<path d="${name1.d}${name2.d}" fill="${INK}"/>
<path d="${foot.d}" fill="${INK2}"/>
</svg>`;
}

export function ogSvg(o: OgInput): string {
  if (o.layout === 'centered') return centeredSvg(o);
  const { sans, mono } = F();
  const PAD = 64, PANEL_X = 656, PANEL_Y = 40, PANEL_W = OG_W - PANEL_X - 40, PANEL_H = OG_H - 80;
  const maxW = PANEL_X - PAD - 40;
  const words: Word[] = [
    ...o.title.split(/\s+/).filter(Boolean).map((t) => ({ t, muted: false })),
    ...(o.titleMuted ?? '').split(/\s+/).filter(Boolean).map((t) => ({ t, muted: true })),
  ];
  const tracking = -0.045;
  // Largest size that fits in 4 lines (or 5 at the minimum size).
  let size = 72, layout = wrap(words, size, maxW, tracking);
  while (size > 40 && (layout.lines.length > 4 || layout.lines.some((l) => l.length === 1 && measure(sans, l[0].t, size, tracking) > maxW))) {
    size -= 2; layout = wrap(words, size, maxW, tracking);
  }
  const lh = size * 1.0;
  const top = 136;
  let title = '';
  layout.lines.slice(0, 5).forEach((line, li) => {
    let x = PAD; const y = top + size * 0.82 + li * lh;
    for (const w of line) {
      const p = textPath(sans, w.t, x, y, size, tracking);
      title += `<path d="${p.d}" fill="${w.muted ? MUTED : INK}"/>`;
      x += p.w + layout.space;
    }
  });

  const eyebrow = textPath(mono, o.eyebrow.toUpperCase(), PAD, 92, 17, 0.02);
  const name = textPath(sans, 'Kirill Solodskikh', PAD + 22, OG_H - 78, 26, -0.02);
  const foot = textPath(mono, o.footer ?? 'solodskikh.dev', PAD, OG_H - 44, 17, 0.02);

  const cx = PANEL_X + PANEL_W / 2, cy = PANEL_Y + PANEL_H / 2;
  const geo = o.photo ? '' : toSvg(shape(o.shape, cx, cy, Math.min(PANEL_W, PANEL_H)));

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${OG_W}" height="${OG_H}" viewBox="0 0 ${OG_W} ${OG_H}">
<defs>
  <pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse" x="${PANEL_X}" y="${PANEL_Y}"><circle cx="12" cy="12" r="1.1" fill="#d2d2d7"/></pattern>
  <clipPath id="panel"><rect x="${PANEL_X}" y="${PANEL_Y}" width="${PANEL_W}" height="${PANEL_H}" rx="40"/></clipPath>
</defs>
<rect width="100%" height="100%" fill="#f5f5f7"/>
<rect x="${PANEL_X}" y="${PANEL_Y}" width="${PANEL_W}" height="${PANEL_H}" rx="40" fill="#ffffff"/>
${o.photo
  ? `<image href="${o.photo}" x="${PANEL_X}" y="${PANEL_Y}" width="${PANEL_W}" height="${PANEL_H}" preserveAspectRatio="xMidYMid slice" clip-path="url(#panel)"/>`
  : `<rect x="${PANEL_X}" y="${PANEL_Y}" width="${PANEL_W}" height="${PANEL_H}" rx="40" fill="url(#dots)"/><g clip-path="url(#panel)">${geo}</g>`}
<path d="${eyebrow.d}" fill="${INK2}"/>
${title}
<circle cx="${PAD + 6}" cy="${OG_H - 87}" r="6" fill="#34c759"/>
<path d="${name.d}" fill="${INK}"/>
<path d="${foot.d}" fill="${INK2}"/>
</svg>`;
}

export function ogPng(o: OgInput): Uint8Array {
  const r = new Resvg(ogSvg(o), { fitTo: { mode: 'width', value: OG_W }, font: { loadSystemFonts: false } });
  return r.render().asPng();
}

/**
 * Figure banner for newsletter emails: the post's surface on the site's grey dotted panel, no text.
 * Drawn on a 640×400 canvas and exported at 1280 wide, so lines stay visible when a phone shrinks it.
 * Corners are rounded in the PNG itself (transparent), since Outlook ignores border-radius on images.
 */
export const FIG_W = 640;
export const FIG_H = 400;
export function figurePng(s: OgShape): Uint8Array {
  const geo = toSvg(shape(s, FIG_W / 2, FIG_H / 2, FIG_H * 1.15));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${FIG_W}" height="${FIG_H}" viewBox="0 0 ${FIG_W} ${FIG_H}">
<defs>
  <pattern id="dots" width="16" height="16" patternUnits="userSpaceOnUse"><circle cx="8" cy="8" r="0.9" fill="#c7c7cc"/></pattern>
  <clipPath id="r"><rect width="${FIG_W}" height="${FIG_H}" rx="24"/></clipPath>
</defs>
<g clip-path="url(#r)"><rect width="100%" height="100%" fill="#f5f5f7"/><rect width="100%" height="100%" fill="url(#dots)"/>
${geo}</g>
</svg>`;
  return new Resvg(svg, { fitTo: { mode: 'width', value: FIG_W * 2 }, font: { loadSystemFonts: false } }).render().asPng();
}
