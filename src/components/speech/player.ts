/**
 * One shared audio player for every speech figure: any `.ladder .play[data-src]` button.
 * The button's item (closest [data-item] or li) gets `.on` while playing and its `.fill` shows progress.
 * Fires a `speech-audio` event so figures (e.g. the spectrogram playhead) can follow along.
 */
let audio: HTMLAudioElement | null = null, current: HTMLElement | null = null, raf = 0, ready = false;
const stop = () => {
  audio?.pause(); cancelAnimationFrame(raf);
  current?.classList.remove('on'); current?.querySelector<HTMLElement>('.fill')?.style.setProperty('width', '0%');
  current = null;
};
export function initPlayer() {
  if (ready) return; ready = true;
  document.addEventListener('click', (e) => {
    const btn = (e.target as Element).closest?.('.ladder .play') as HTMLButtonElement | null;
    if (!btn || !btn.dataset.src) return;
    const item = (btn.closest('[data-item]') || btn.closest('li')) as HTMLElement;
    if (current === item) return stop();
    stop();
    audio = new Audio(btn.dataset.src); current = item; item.classList.add('on');
    const fill = item.querySelector<HTMLElement>('.fill');
    const tick = () => { if (audio && audio.duration && fill) fill.style.width = `${(100 * audio.currentTime) / audio.duration}%`; raf = requestAnimationFrame(tick); };
    audio.addEventListener('ended', stop);
    audio.play(); tick();
    document.dispatchEvent(new CustomEvent('speech-audio', { detail: { audio, src: btn.dataset.src } }));
  });
}
