import katex from 'katex';

/** Inline KaTeX for one symbol or expression. */
export const tex = (s: string) => katex.renderToString(s, { throwOnError: false, strict: false });

/** Plain text with $…$ pieces rendered as math. Everything else is HTML-escaped. */
export function inlineTex(s: string): string {
  const esc = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return s.split(/(\$[^$]+\$)/g).map((part) => (part.startsWith('$') && part.endsWith('$') && part.length > 2 ? tex(part.slice(1, -1)) : esc(part))).join('');
}
