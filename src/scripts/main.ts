/**
 * Entry point for all client-side behaviour. Everything is opt-in via data attributes,
 * so posts (MDX) can drop in the same live visuals as the home page.
 *
 *   <canvas data-mini="hopf|wind|inn">         2D math visual (label: [data-mini-label] in the same parent)
 *   <canvas data-shape="0..3">                 WebGL wireframe surface
 *   <canvas data-portrait data-src="...">      hero portrait (INT2 / FP16 lens)
 *   <canvas data-hero-shape>                   floating Klein bottle over the hero card
 */
import { mountMini } from './minis';
import { mountShape, mountHeroShape } from './shapes';
import { mountPortrait } from './portrait';
import { initMenu, initSpy, initProgress, initCarousels, initCopy, initNewsletter, initCursor } from './ui';
import { isMobile } from './loop';

const near = (el: Element, sel: string) => el.parentElement?.querySelector<HTMLElement>(sel) ?? null;

/** Build a visual only when it comes near the viewport, so off-screen meshes don't cost load time. */
const lazy = (sel: string, mount: (cv: HTMLCanvasElement) => void) => {
  const els = document.querySelectorAll<HTMLCanvasElement>(sel);
  if (!('IntersectionObserver' in window)) return els.forEach(mount);
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    io.unobserve(e.target);
    mount(e.target as HTMLCanvasElement);
  }), { rootMargin: '300px 0px' });
  els.forEach((cv) => io.observe(cv));
};
lazy('canvas[data-mini]', (cv) => mountMini(cv, cv.dataset.mini!, near(cv, '[data-mini-label]')));
lazy('canvas[data-shape]', (cv) => mountShape(cv, { shape: Number(cv.dataset.shape), scale: 1.3, spin: 0.00022, nu: 200, nv: 34 }));
document.querySelectorAll<HTMLCanvasElement>('canvas[data-portrait]').forEach((cv) => mountPortrait(cv, near(cv, '[data-lens-label]')));

const hero = document.querySelector<HTMLCanvasElement>('canvas[data-hero-shape]');
const card = document.querySelector<HTMLElement>('[data-hero-card]');
if (hero && card && !isMobile()) mountHeroShape(hero, card, document.querySelector('[data-shape-label]'));

initMenu(); initSpy(); initProgress(); initCarousels(); initCopy(); initNewsletter();
if (document.documentElement.dataset.cursor === 'on') initCursor();
