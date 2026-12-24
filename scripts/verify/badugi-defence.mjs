// Big blind facing an open in badugi: what calling really wins with real cards, by how good the solve says the hand is. Folding wins -1.
import { readFileSync } from 'node:fs'; import { pathToFileURL } from 'node:url'; import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
const { Badugi } = await import(pathToFileURL(process.cwd() + '/trainer/badugi.js')); const p = 'solves/badugi/'; const NB = 9; const CUT = [.02, .05, .1, .15, .2, .3, .45, .7, 1.01];
if (isMainThread) {
  const sab = Array.from({ length: 27 }, (_, g) => { const b = readFileSync(`${p}g${String(g).padStart(2, '0')}.bin`); const s = new SharedArrayBuffer(b.length); new Uint8Array(s).set(b); return s; });
  const tot = Array.from({ length: NB }, () => [0, 0, 0, 0]); const W = 7; let left = W;
  for (let i = 0; i < W; i++) new Worker(process.argv[1], { workerData: { i, sab, sec: +process.argv[2] || 50 } }).on('message', (m) => { m.forEach((x, b) => x.forEach((y, k) => { tot[b][k] += y; })); if (!--left) { let from = 0; tot.forEach(([n, a, a2, w], b) => { const m = a / n; console.log(`worst ${(100 * from).toFixed(0)}-${(100 * Math.min(1, CUT[b])).toFixed(0)}% of hands: calling wins ${m.toFixed(3)} +- ${Math.sqrt((a2 / n - m * m) / n).toFixed(3)}, the solve says ${(w / n).toFixed(3)}  (${n} hands)`); from = CUT[b]; }); } });
} else {
  const { i, sab, sec } = workerData; const v = new Badugi(new Uint8Array(readFileSync(p + 'early.bin')), (g) => new Uint8Array(sab[g])); v.seed = 12345 + i * 7919; const NC = v.NC;
  const cnt = new Float64Array(NC); for (let k = 0; k < 270725; k++) cnt[v.cid[k]]++; const ev = (h) => Math.max(v.worth[(6 + 1) * NC + h], v.worth[(6 + 2) * NC + h]) / 500; const ord = [...cnt.keys()].sort((a, b) => ev(a) - ev(b)); const bk = new Uint8Array(NC); let z = 0; for (const h of ord) { const q = z / 270725; bk[h] = CUT.findIndex((c) => q < c); z += cnt[h]; }
  const out = Array.from({ length: NB }, () => [0, 0, 0, 0]); const s2 = { stage: 0, node: 2, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0, bb: 0 }; const w = v.w; const t0 = Date.now();
  for (let n = 0; ; n++) { if (!(n & 1023) && Date.now() - t0 > sec * 1000) break; v.lo = 0; v.hi = 0; for (let k = 0; k < 8; k++) w[k] = v.card(); const c0 = v.classify(w, 0), c1 = v.classify(w, 4); const b = bk[c0]; if (b > 5 && v.rnd() < .8) continue; v.probs(s2, 0, 0, c1); if (v.rnd() >= v.p[2]) continue; const x = v.playOut(s2, 0, 1, 0, [c0, c1]); const o = out[b]; o[0]++; o[1] += x; o[2] += x * x; o[3] += v.worth[7 * NC + c0] / 500; }
  parentPort.postMessage(out); }
