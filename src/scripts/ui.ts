/** Small UI behaviours: mobile menu, scroll spy, reading progress, carousel, copy buttons, custom cursor. */
import { animate } from './loop';

export function initMenu() {
  const btn = document.querySelector<HTMLButtonElement>('[data-menu-toggle]');
  const menu = document.querySelector<HTMLElement>('[data-menu]');
  if (!btn || !menu) return;
  const set = (open: boolean) => {
    btn.setAttribute('aria-expanded', String(open));
    menu.dataset.open = String(open);
  };
  btn.addEventListener('click', () => set(btn.getAttribute('aria-expanded') !== 'true'));
  menu.querySelectorAll('a').forEach((a) => a.addEventListener('click', () => set(false)));
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') set(false); });
}

/**
 * Highlights the link whose target section was scrolled past last.
 * Links: [data-spy-link="<id>"]; the sections are looked up by id.
 */
function spyGroup(selector: string, threshold: number, onActive: (links: HTMLElement[], id: string) => void) {
  const links = [...document.querySelectorAll<HTMLElement>(selector)];
  if (!links.length) return;
  const ids = [...new Set(links.map((l) => l.dataset.spyLink!))];
  const secs = ids.map((id) => document.getElementById(id)).filter(Boolean) as HTMLElement[];
  let last = '';
  const run = () => {
    let act = '';
    for (const s of secs) if (s.getBoundingClientRect().top < window.innerHeight * threshold) act = s.id;
    if (act !== last) { last = act; onActive(links, act); }
  };
  window.addEventListener('scroll', run, { passive: true }); run();
}

export function initSpy() {
  spyGroup('[data-spy-link][data-spy="nav"]', 0.45, (links, id) => {
    links.forEach((l) => l.classList.toggle('active', l.dataset.spyLink === id));
  });
  spyGroup('[data-spy-link][data-spy="toc"]', 0.35, (links, id) => {
    links.forEach((l) => l.classList.toggle('active', l.dataset.spyLink === id));
  });
}

export function initProgress() {
  const bar = document.querySelector<HTMLElement>('[data-progress]');
  if (!bar) return;
  const run = () => {
    const d = document.documentElement, max = Math.max(1, d.scrollHeight - window.innerHeight);
    bar.style.transform = `scaleX(${Math.min(1, Math.max(0, window.scrollY / max)).toFixed(4)})`;
  };
  window.addEventListener('scroll', run, { passive: true }); run();
}

export function initCarousels() {
  document.querySelectorAll<HTMLElement>('[data-carousel]').forEach((root) => {
    const track = root.querySelector<HTMLElement>('[data-track]');
    if (!track) return;
    const step = () => (track.firstElementChild as HTMLElement | null)?.offsetWidth ?? 440;
    root.querySelector('[data-prev]')?.addEventListener('click', () => track.scrollBy({ left: -(step() + 16), behavior: 'smooth' }));
    root.querySelector('[data-next]')?.addEventListener('click', () => track.scrollBy({ left: step() + 16, behavior: 'smooth' }));
  });
}

async function copy(text: string, el: HTMLElement, done = 'Copied') {
  try {
    await navigator.clipboard.writeText(text);
    const old = el.textContent; el.textContent = done;
    setTimeout(() => { el.textContent = old; }, 1400);
  } catch { /* clipboard blocked */ }
}

export function initCopy() {
  // Copy buttons on code blocks inside articles.
  document.querySelectorAll<HTMLPreElement>('.prose pre:not([data-nocopy]), pre[data-copy]').forEach((pre) => {
    if (pre.parentElement?.classList.contains('code-wrap')) return;
    const wrap = document.createElement('div'); wrap.className = 'code-wrap';
    pre.replaceWith(wrap); wrap.appendChild(pre);
    const b = document.createElement('button'); b.type = 'button'; b.className = 'code-copy mono'; b.textContent = 'Copy';
    b.addEventListener('click', () => copy(pre.innerText, b));
    wrap.appendChild(b);
  });
  document.querySelectorAll<HTMLElement>('[data-copy-text]').forEach((el) =>
    el.addEventListener('click', (e) => { e.preventDefault(); copy(el.dataset.copyText || location.href, el); }));
  document.querySelectorAll<HTMLElement>('[data-copy-from]').forEach((el) =>
    el.addEventListener('click', () => { const src = document.getElementById(el.dataset.copyFrom!); if (src) copy(src.innerText, el); }));
}

export function initNewsletter() {
  document.querySelectorAll<HTMLFormElement>('form[data-newsletter]').forEach((f) => {
    const show = () => {
      f.querySelectorAll<HTMLElement>('[data-msg]').forEach((m) => { m.hidden = m.dataset.msg !== 'ok'; });
    };
    if (!f.getAttribute('action')) {
      f.addEventListener('submit', (e) => { e.preventDefault(); show(); });
      return;
    }
    // Subscribe in the background and show the result inline. Buttondown sends a confirmation email.
    // If the request can't be made (blocked, offline), fall back to a normal submit in a new tab.
    f.addEventListener('submit', async (e) => {
      if (f.dataset.sent) return;
      e.preventDefault();
      const btn = f.querySelector<HTMLButtonElement>('button[type=submit]');
      if (btn) btn.disabled = true;
      try {
        await fetch(f.action, { method: 'POST', body: new FormData(f), mode: 'no-cors' });
        f.reset();
        show();
      } catch {
        f.dataset.sent = '1';
        f.submit();
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  });
}

/** White ring + dot with mix-blend-mode: difference; grows over links and cards. Mouse devices only. */
export function initCursor() {
  if (!window.matchMedia('(pointer: fine)').matches) return;
  const ring = document.querySelector<HTMLElement>('.cur-ring'), dot = document.querySelector<HTMLElement>('.cur-dot');
  if (!ring || !dot) return;
  document.documentElement.classList.add('has-cursor');
  const c = { x: -100, y: -100, rx: -100, ry: -100, s: 40, ts: 40, seen: false, hide: false };
  window.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse') return;
    c.x = e.clientX; c.y = e.clientY; c.seen = true;
    const t = e.target instanceof Element ? e.target : null;
    c.hide = !!t?.closest('[data-nocur]');
    c.ts = t?.closest('a,button,.tile,.row,input') ? 76 : t?.closest('[data-big]') ? 120 : 40;
  });
  document.addEventListener('pointerleave', () => { c.seen = false; });
  animate(null, () => {
    c.rx += (c.x - c.rx) * 0.18; c.ry += (c.y - c.ry) * 0.18; c.s += (c.ts - c.s) * 0.16;
    ring.style.opacity = c.seen && !c.hide ? '1' : '0'; dot.style.opacity = c.seen ? '1' : '0';
    ring.style.transform = `translate(${(c.rx - c.s / 2).toFixed(1)}px,${(c.ry - c.s / 2).toFixed(1)}px)`;
    ring.style.width = ring.style.height = c.s.toFixed(1) + 'px';
    dot.style.transform = `translate(${c.x - 3}px,${c.y - 3}px)`;
  }, true);
}
