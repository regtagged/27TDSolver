/**
 * Big blind facing an open, heads-up games of five cards: what calling really wins with real cards, by how good the solve says the hand is.
 * Folding wins -1, so hands that win less by calling should fold and the rest should not.
 *   node scripts/verify/defence.mjs solves/badeucey badeucey 60 [threads]      game: seven, ace-five, badeucey or badacey
 */
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { Solve, start } from '../../trainer/engine.js';
import { split, unpack } from '../../trainer/pack.js';

const CUT = [0.01, 0.03, 0.06, 0.1, 0.15, 0.25, 0.5, 1.01];
if (isMainThread) {
  const [dir = 'solves/web', game = 'seven', sec = 60, threads = 3] = process.argv.slice(2); const tot = CUT.map(() => [0, 0, 0, 0, 0]);
  await Promise.all(Array.from({ length: +threads }, (_, i) => new Promise((ok, no) => { new Worker(fileURLToPath(import.meta.url), { workerData: { dir, game, sec: +sec, i } }).on('message', (m) => m.forEach((x, b) => x.forEach((y, k) => { tot[b][k] += y; }))).on('error', no).on('exit', ok); })));
  let from = 0; tot.forEach(([n, a, a2, w, f], b) => { const m = a / n; console.log(`worst ${100 * from}-${100 * Math.min(1, CUT[b])}% of hands: calling wins ${m.toFixed(3)} +- ${Math.sqrt((a2 / n - m * m) / n).toFixed(3)}, the solve says ${(w / n).toFixed(3)} and folds ${(100 * f / n).toFixed(1)}%  (${n} hands)`); from = CUT[b]; });
} else {
  const { dir, game, sec, i } = workerData; const v = game.startsWith('bad') ? await split(dir) : new Solve(...unpack(dir)); v.seed = 12345 + i * 7919; const { NC, w } = v;
  const said = (c) => Math.max(v.worth[7 * NC + v.rank[c]], v.worth[8 * NC + v.rank[c]]) / 500;
  const deal = (n) => { v.lo = 0; v.hi = 0; for (let k = 0; k < n; k += 1) w[k] = v.card(); return v.classify(w, 0); };
  const some = Float64Array.from({ length: 200000 }, () => said(deal(5))).sort(); const edge = CUT.map((c) => (c > 1 ? Infinity : some[Math.floor(c * some.length)]));
  const out = CUT.map(() => [0, 0, 0, 0, 0]); const s = { ...start(), node: 2 }; const end = Date.now() + sec * 1000;
  for (let n = 0; (n & 1023) || Date.now() < end; n += 1) {
    const c0 = deal(10); const c1 = v.classify(w, 5); const x = said(c0); const b = edge.findIndex((e) => x < e); if (b > 3 && v.rnd() < 0.9) continue;
    v.probs(s, 0, 0, c1); if (v.rnd() >= v.p[2]) continue; v.probs(s, 0, 2, c0); const f = v.p[0]; const y = v.playOut(s, 0, 1, 0, [c0, c1]); const o = out[b]; o[0] += 1; o[1] += y; o[2] += y * y; o[3] += v.worth[7 * NC + v.rank[c0]] / 500; o[4] += f;
  }
  parentPort.postMessage(out);
}
