export interface Ptr { x: number; y: number; on: boolean; down: number }

/** Pointer position relative to an element, tracked while the pointer is over it. */
export function ptr(el: Element): Ptr {
  const m: Ptr = { x: 0.5, y: 0.5, on: false, down: -1 };
  el.addEventListener('pointermove', (e) => {
    const r = el.getBoundingClientRect(), ev = e as PointerEvent;
    m.x = (ev.clientX - r.left) / r.width; m.y = (ev.clientY - r.top) / r.height; m.on = true;
  });
  el.addEventListener('pointerleave', () => { m.on = false; });
  el.addEventListener('pointerdown', () => { m.down = performance.now(); });
  return m;
}

/** Pointer position relative to an element, tracked anywhere in the window (for elements with pointer-events: none). */
export function ptrWin(el: Element): Ptr {
  const m: Ptr = { x: 0.5, y: 0.5, on: false, down: -1 };
  window.addEventListener('pointermove', (e) => {
    const r = el.getBoundingClientRect();
    m.x = (e.clientX - r.left) / r.width; m.y = (e.clientY - r.top) / r.height;
    m.on = m.x >= 0 && m.x <= 1 && m.y >= 0 && m.y <= 1;
  });
  window.addEventListener('pointerdown', (e) => {
    const r = el.getBoundingClientRect();
    if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) m.down = performance.now();
  });
  return m;
}
