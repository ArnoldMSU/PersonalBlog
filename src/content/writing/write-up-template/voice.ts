/**
 * Synthetic speech for the template demo: a glottal pulse train through formant resonators
 * (the source–filter model), and noise for /s/. Real posts feed their own measured data.
 */
export const FS = 16000;
const N = 512; // 32 ms at 16 kHz

// deterministic noise
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;

/** Second-order resonator cascade (a crude vocal tract) applied to x. */
function tract(x: number[], formants: [number, number][]) {
  let y = x.slice();
  for (const [f, bw] of formants) {
    const r = Math.exp((-Math.PI * bw) / FS), th = (2 * Math.PI * f) / FS;
    const a1 = 2 * r * Math.cos(th), a2 = -r * r, g = 1 - r;
    const out: number[] = [];
    let y1 = 0, y2 = 0;
    for (const v of y) { const o = g * v + a1 * y1 + a2 * y2; out.push(o); y2 = y1; y1 = o; }
    y = out;
  }
  return y;
}

/** Magnitude response of the same resonator cascade, in dB, at frequency f. */
export function envelopeDb(f: number, formants: [number, number][]) {
  let m = 1;
  for (const [fc, bw] of formants) {
    const r = Math.exp((-Math.PI * bw) / FS), th = (2 * Math.PI * fc) / FS, w = (2 * Math.PI * f) / FS;
    const re = 1 - 2 * r * Math.cos(th) * Math.cos(w) + r * r * Math.cos(2 * w);
    const im = 2 * r * Math.cos(th) * Math.sin(w) - r * r * Math.sin(2 * w);
    m *= (1 - r) / Math.hypot(re, im);
  }
  return 20 * Math.log10(m + 1e-9);
}

export const VOICES = {
  male: { f0: 138, formants: [[730, 90], [1090, 110], [2440, 160]] as [number, number][] },
  female: { f0: 220, formants: [[850, 100], [1220, 120], [2810, 180]] as [number, number][] },
};

function frame(kind: 'male' | 'female' | 'hiss') {
  const warm = 2048;
  let x: number[];
  if (kind === 'hiss') {
    x = tract(Array.from({ length: warm + N }, rnd), [[5200, 1500], [6400, 1800]]);
  } else {
    const v = VOICES[kind], T = FS / v.f0;
    // glottal pulses: a short decaying bump every period
    x = Array.from({ length: warm + N }, (_, n) => { const ph = n % T; return ph < 1 ? 1 : Math.exp(-ph / 6) * 0.2; });
    x = tract(x, v.formants);
  }
  x = x.slice(warm);
  const m = Math.max(...x.map(Math.abs));
  return x.map((v) => v / m);
}

function spectrumDb(x: number[]) {
  const out: number[] = [];
  const w = x.map((v, n) => v * (0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (N - 1))));
  for (let k = 0; k < N / 2; k++) {
    let re = 0, im = 0;
    for (let n = 0; n < N; n++) { const a = (-2 * Math.PI * k * n) / N; re += w[n] * Math.cos(a); im += w[n] * Math.sin(a); }
    out.push(20 * Math.log10(Math.hypot(re, im) + 1e-6));
  }
  const top = Math.max(...out);
  return out.map((v) => Math.max(-80, v - top));
}

function dct(x: number[], K: number) {
  const out: number[] = [];
  for (let k = 0; k < K; k++) { let s = 0; for (let n = 0; n < N; n++) s += x[n] * Math.cos((Math.PI * (n + 0.5) * k) / N); out.push(s / Math.sqrt(N)); }
  const m = Math.max(...out.map(Math.abs));
  return out.map((v) => v / m);
}

export function voiceFrame(kind: 'male' | 'female' | 'hiss') {
  const x = frame(kind);
  const spec = spectrumDb(x);
  const fHz = spec.map((_, k) => (k * FS) / N);
  const formants = kind === 'hiss' ? [[5200, 1500], [6400, 1800]] as [number, number][] : VOICES[kind].formants;
  let env = fHz.map((f) => envelopeDb(f, formants));
  const top = Math.max(...env);
  env = env.map((v) => Math.max(-80, v - top));
  const c = dct(x, 256);
  const big = [...c.keys()].sort((a, b) => Math.abs(c[b]) - Math.abs(c[a])).slice(0, 6);
  return {
    t: x.map((_, n) => (n / FS) * 1000),
    x,
    fkHz: fHz.map((f) => f / 1000),
    spec,
    env,
    formantPts: kind === 'hiss' ? [] : formants.map(([f]) => ({ x: f / 1000, y: env[Math.round((f * N) / FS)] })),
    dct: c.map((y, k) => ({ x: k, y, accent: big.includes(k) })),
    period: kind === 'hiss' ? null : 1000 / VOICES[kind].f0,
  };
}

/** Line spectra for the source × filter = speech figure (0–4 kHz). */
export function sourceFilter() {
  const f0 = 138, fk: number[] = [];
  for (let f = f0; f < 4000; f += f0) fk.push(f);
  const src = fk.map((f) => ({ x: f / 1000, y: Math.max(0.04, 1 - 0.85 * Math.log2(f / f0) / Math.log2(4000 / f0)) }));
  const grid = Array.from({ length: 161 }, (_, i) => (i / 160) * 4000);
  const fm = VOICES.male.formants;
  const e = grid.map((f) => envelopeDb(Math.max(f, 20), fm));
  const eTop = Math.max(...e);
  const envLin = (f: number) => Math.pow(10, (envelopeDb(Math.max(f, 20), fm) - eTop) / 40);
  return {
    src,
    envX: grid.map((f) => f / 1000),
    envY: grid.map((f) => envLin(f)),
    out: src.map((p) => ({ x: p.x, y: p.y * envLin(p.x * 1000) })),
  };
}
