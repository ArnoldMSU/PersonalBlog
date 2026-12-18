// Copies the codec page's scripts and the WebAssembly module into public/codec/, where
// the site serves them (next to src/pages/codec.astro). Runs before `npm run dev` and
// `npm run build` (package.json).
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';

const from = new URL('../web/', import.meta.url);
const to = new URL('../../../../public/codec/', import.meta.url);
mkdirSync(to, { recursive: true });
for (const name of readdirSync(from)) copyFileSync(new URL(name, from), new URL(name, to));
