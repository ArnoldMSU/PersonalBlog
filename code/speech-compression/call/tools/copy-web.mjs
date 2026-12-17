// Copies the call page's scripts and the WebAssembly codecs into public/call/, where the
// site serves them. Runs before `npm run dev` and `npm run build` (package.json).
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';

const from = new URL('../web/', import.meta.url);
const to = new URL('../../../../public/call/', import.meta.url);
mkdirSync(to, { recursive: true });
for (const name of readdirSync(from)) copyFileSync(new URL(name, from), new URL(name, to));
