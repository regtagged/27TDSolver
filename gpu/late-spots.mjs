/**
 * Lists the late spots of a heads-up game, commonest first, by dealing out the solve against itself. gpu/keep.mjs solves them.
 *   node gpu/late-spots.mjs solves/ace-five ace-five out.json 60 [at once]     60 seconds
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { open } from './late.mjs';
import { PRE } from './keep.mjs';
import { POST, Solve, start } from '../trainer/engine.js';
import { Kept } from '../trainer/kept.js';

/** Deals one hand and calls back at the start of each late round it comes to. */
export function dealOut(v, at) {
  const s = start(); const h = v.w; const z = v.size; v.lo = 0; v.hi = 0; for (let i = 0; i < 2 * z; i += 1) h[i] = v.card(); const c = [v.classify(h, 0), v.classify(h, z)];
  for (let stage = 0; stage < 7; stage += 1) {
    s.stage = stage; s.node = 0; if (stage > 3) at(stage, Kept.id(s, stage));
    if (stage & 1) { const k = [0, 0]; for (let q = 0; q < 2; q += 1) { v.probs(s, stage, q ? 1 + k[0] : 0, c[q]); k[q] = v.pick(6); if (k[q]) c[q] = v.redraw(h, q * z, v.keepFor(stage, c[q], k[q], h, q * z), c[q]); } Solve.setDraws(s, stage >> 1, k[0], k[1]); continue; }
    const r = stage ? POST : PRE; let nd = 0; for (;;) { v.probs(s, stage, nd, c[r.who[nd]]); const x = r.next[nd][v.pick(3)]; if (x === -1) return; if (x < 0) { Solve.endRound(s, stage, -x - 2); break; } nd = x; }
  }
}

if (!isMainThread && workerData?.lateSpots) {
  const { dir, game, secs, seed } = workerData; const v = await open(dir, game); v.seed = seed; const all = { 4: new Map(), 5: new Map(), 6: new Map() }; let n = 0; const end = Date.now() + secs * 1000;
  while (Date.now() < end) for (let i = 0; i < 1000; i += 1, n += 1) dealOut(v, (st, id) => { const k = id % 2 ** 32; all[st].set(k, (all[st].get(k) ?? 0) + 1); });
  parentPort.postMessage({ n, all });
} else if (isMainThread && process.argv[1] === fileURLToPath(import.meta.url)) {
  const [dir, game, out, secs = '60', many = '6'] = process.argv.slice(2); const all = { 4: new Map(), 5: new Map(), 6: new Map() }; let n = 0;
  await Promise.all(Array.from({ length: Number(many) }, (_, i) => new Promise((ok, no) => { const w = new Worker(fileURLToPath(import.meta.url), { workerData: { lateSpots: true, dir, game, secs: Number(secs), seed: 7919 * (i + 1) } }); w.on('error', no); w.on('message', (x) => { n += x.n; for (const st of [4, 5, 6]) for (const [k, c] of x.all[st]) all[st].set(k, (all[st].get(k) ?? 0) + c); ok(); }); })));
  const o = { hands: n }; for (const st of [4, 5, 6]) { const l = [...all[st]].sort((a, b) => b[1] - a[1]); o[st] = l.map((x) => x[0]); o[`often${st}`] = l.map((x) => x[1]); const z = l.reduce((a, x) => a + x[1], 0); const need = (p) => { let c = 0; let i = 0; while (c < p * z) { c += l[i][1]; i += 1; } return i; }; console.log(`round ${st}: ${(100 * z / n).toFixed(1)}% of ${n} hands, ${l.length} spots; 95, 98, 99, 99.5% of them in ${[0.95, 0.98, 0.99, 0.995].map(need).join(', ')}`); }
  writeFileSync(out, JSON.stringify(o));
}
