/**
 * Turns Markdown footnotes ([^key] … [^key]: text) into numbered sidenotes.
 *
 * Each reference keeps its superscript number, and a copy of the note is placed right after it as
 * <span class="sn">. Post CSS floats that span into the right-hand notes column on wide screens and
 * shows it as a tap-to-open inline note on narrow ones. The footnote list at the end of the post
 * stays as the "Notes and references" section, so nothing is lost when printing or in RSS readers.
 */

/** @param {any} node */
const isEl = (node, tag) => node && node.type === 'element' && (!tag || node.tagName === tag);

/** Block elements cannot live inside <p>; turn them into spans that keep their class. */
function inlineify(node) {
  if (!isEl(node)) return node;
  const blocky = ['p', 'div', 'ul', 'ol', 'li', 'blockquote', 'section', 'figure', 'figcaption'];
  const tagName = blocky.includes(node.tagName) ? 'span' : node.tagName;
  const props = { ...node.properties };
  if (tagName !== node.tagName) props.className = [...(props.className ?? []), `sn-${node.tagName}`];
  return { ...node, tagName, properties: props, children: (node.children ?? []).map(inlineify) };
}

function walk(node, fn, parent = null) {
  fn(node, parent);
  if (node.children) for (const c of [...node.children]) walk(c, fn, node);
}

export default function rehypeSidenotes() {
  return (tree) => {
    // 1. Collect footnote bodies from the <section data-footnotes> that remark-gfm produced.
    const notes = new Map();
    walk(tree, (node) => {
      if (!isEl(node, 'li')) return;
      const id = String(node.properties?.id ?? '');
      if (!id.startsWith('user-content-fn-')) return;
      const body = [];
      for (const child of node.children ?? []) {
        if (!isEl(child)) { if (child.type === 'text' && !child.value.trim()) continue; body.push(child); continue; }
        // drop the "↩" back-reference links
        const clean = {
          ...child,
          children: (child.children ?? []).filter((c) => !(isEl(c, 'a') && c.properties?.dataFootnoteBackref !== undefined)),
        };
        body.push(clean);
      }
      notes.set(id, body);
    });
    if (notes.size === 0) return;
    const seen = new Set();

    // 2. After each <sup><a data-footnote-ref href="#user-content-fn-x">n</a></sup>, insert the note.
    walk(tree, (node, parent) => {
      if (!isEl(node, 'sup') || !parent) return;
      const a = (node.children ?? []).find((c) => isEl(c, 'a') && c.properties?.dataFootnoteRef !== undefined);
      if (!a) return;
      const target = String(a.properties.href ?? '').replace(/^#/, '');
      const body = notes.get(target);
      if (!body) return;
      const num = (a.children ?? []).map((c) => c.value ?? '').join('');
      // A reference cited again gets a one-line note (CSS clips it on desktop), so repeats don't
      // fill the margin and push later notes away from their lines.
      const again = seen.has(target);
      seen.add(target);
      const note = {
        type: 'element',
        tagName: 'span',
        properties: { className: again ? ['sn', 'again'] : ['sn'], role: 'note', dataN: num },
        children: [
          { type: 'element', tagName: 'span', properties: { className: ['sn-n'] }, children: [{ type: 'text', value: num }] },
          ...body.map((b) => inlineify(structuredClone(b))),
        ],
      };
      const i = parent.children.indexOf(node);
      parent.children.splice(i + 1, 0, note);
    });
  };
}
