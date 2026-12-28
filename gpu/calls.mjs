/**
 * What the big blind's weakest calls of an open really win, dealt out with real cards from a packed solve. The solver's groups flatter
 * those hands by up to 0.13 bb, so it hardly ever folds. limit-pack.mjs reads the file and folds what wins over 0.02 bb less than folding.
 *   node gpu/calls.mjs x-packed badeucey x.bin.calls 300 [threads]; then pack again
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { Solve, start } from '../trainer/engine.js';
import { split, unpack } from '../trainer/pack.js';

const FROM = -0.8; const open = async (dir, game) => (game.startsWith('bad') ? split(dir) : new Solve(...unpack(dir)));
if (isMainThread) {
  const [dir, game, out, sec = 300, threads = 3] = process.argv.slice(2); const v = await open(dir, game); const { NC } = v; const sum = [0, 1, 2, 3].map(() => new Float64Array(NC));
  await Promise.all(Array.from({ length: +threads }, (_, i) => new Promise((ok, no) => { new Worker(fileURLToPath(import.meta.url), { workerData: { dir, game, sec: +sec, i } }).on('message', (m) => m.forEach((x, k) => x.forEach((y, h) => { sum[k][h] += y; }))).on('error', no).on('exit', ok); })));
  const [n, a, met] = sum; const said = (h) => v.worth[7 * NC + h] / 500; let all = 0; let off = 0; for (let h = 0; h < NC; h += 1) if (n[h]) { all += n[h]; off += a[h] - n[h] * said(h); } off /= all;
  // A hand dealt seldom leans on what the others were off by.
  const K = 7000; const est = new Float32Array(NC).fill(NaN); let deals = 0; for (const x of met) deals += x; let low = 0; let gain = 0; let rows = 0;
  for (let h = 0; h < NC; h += 1) if (n[h]) { rows += 1; est[h] = (a[h] + K * (said(h) + off)) / (n[h] + K); if (est[h] < -1.02) { low += met[h]; gain += met[h] * (-1 - est[h]); } }
  writeFileSync(out, est); console.log(`${rows} kinds of hand over ${(all / 1e6).toFixed(1)}M deals; they win ${(-off).toFixed(3)} less than the solve says; ${(100 * low / deals).toFixed(1)}% of all hands should fold, worth ${(100 * gain / deals).toFixed(2)} bb/100 a time the button opens`);
} else {
  const { dir, game, sec, i } = workerData; const v = await open(dir, game); v.seed = 777 + i * 7919; const { NC, w } = v; const n = new Float64Array(NC); const a = new Float64Array(NC); const met = new Float64Array(NC); const s = { ...start(), node: 2 }; const end = Date.now() + sec * 1000;
  for (let k = 0; (k & 4095) || Date.now() < end; k += 1) {
    v.lo = 0; v.hi = 0; for (let j = 0; j < 5; j += 1) w[j] = v.card(); const c0 = v.classify(w, 0); const h = v.rank[c0]; met[h] += 1; if (v.worth[7 * NC + h] / 500 > FROM) continue;
    for (let j = 5; j < 10; j += 1) w[j] = v.card(); const c1 = v.classify(w, 5); v.probs(s, 0, 0, c1); if (v.rnd() >= v.p[2]) continue; n[h] += 1; a[h] += v.playOut(s, 0, 1, 0, [c0, c1]);
  }
  parentPort.postMessage([n, a, met]);
}
