/** One requestAnimationFrame loop for every live visual. Off-screen visuals are paused. */
type Tick = (t: number) => void;
interface Item { tick: Tick; visible: boolean }

const items = new Set<Item>();
let running = false;

function frame(t: number) {
  for (const it of items) if (it.visible) it.tick(t);
  requestAnimationFrame(frame);
}

export function animate(el: Element | null, tick: Tick, alwaysOn = false) {
  const it: Item = { tick, visible: true };
  items.add(it);
  if (el && !alwaysOn && 'IntersectionObserver' in window) {
    new IntersectionObserver((es) => { it.visible = es[es.length - 1].isIntersecting; }, { rootMargin: '120px' }).observe(el);
  }
  if (!running) { running = true; requestAnimationFrame(frame); }
}

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const isMobile = () => window.matchMedia('(max-width: 900px)').matches;
