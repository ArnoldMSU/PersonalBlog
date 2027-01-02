// preview only, never merged: onnxruntime-web from npm next to the benchmark page
import { execSync as sh } from 'node:child_process'; import { mkdtempSync, copyFileSync } from 'node:fs'; import { tmpdir } from 'node:os';
const d = mkdtempSync(tmpdir() + '/ort-'); sh('npm pack onnxruntime-web@1.31.1', { cwd: d, stdio: 'inherit' }); sh('tar xzf *.tgz', { cwd: d });
for (const f of ['ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) copyFileSync(`${d}/package/dist/${f}`, `public/ort-bench/${f}`);
