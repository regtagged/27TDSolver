// Is standing pat with junk at the first draw really worth what a three-handed solve says? Plays both ways out on real cards.
//   node scripts/verify/pat-check.mjs solves/three-seven seven [seconds] [deals a hand]
import { readFileSync } from 'node:fs'; import { pathToFileURL } from 'node:url';
const { Three, Deal3 } = await import(pathToFileURL(process.cwd() + '/trainer/three.js')); const [,, dir, game = 'seven', secs = 60, deals = 20000] = process.argv; const f = (x) => new Uint8Array(readFileSync(`${dir}/${x}`));
const v = new Three[game](JSON.parse(readFileSync(`${dir}/tree.json`)), f('early.bin'), (g) => f(`g${String(g).padStart(3, '0')}.bin`)); const end = Date.now() + secs * 1000; const all = [];
for (let k = 0; Date.now() < end; k += 1) {
  const d = new Deal3(v, k % 3).advance(); const pick = (o) => { let u = Math.random(), x = o.at(-1); for (const y of o) { u -= y.freq; if (u < 0) { x = y; break; } } return x; };
  while (!d.over && d.s.stage < 1) { const x = pick(d.options()); d.apply(x.a, x.keep); d.advance(); } if (d.over || d.s.stage !== 1) continue;
  const i = d.inner, o = i.options(); const row = v.first(i.s, 1, i.s.node); const told = o.map((x) => v.worth[(row + x.a) * v.NC + v.rank[i.cls[i.me]]] / 500); let b = 0; o.forEach((x, j) => { if (x.freq > o[b].freq) b = j; });
  if (o[0].a !== 0 || o[0].freq > .05 || told[0] - told[b] < .05) continue; // only hands said to be worth more standing pat, that never do
  let z = 0; const cum = Float64Array.from(i.wt, (x) => z += x); const N = +deals; let sum = [0, 0], sq = 0; const zs = v.size; const mine = [...i.hands[i.me]];
  for (let t = 0, j = 0; t < N; t += 1) { const u = (t + .5) / N * z; while (j < i.n - 1 && cum[j] < u) j += 1; const seed = (Math.random() * 2 ** 32) | 0; const got = [0, b].map((c) => { v.seed = seed; for (let q = 0; q < zs; q += 1) { v.w[i.me * zs + q] = mine[q]; v.w[(1 - i.me) * zs + q] = i.h[j * zs + q]; } v.lo = i.lo | i.plo[j]; v.hi = i.hi | i.phi[j]; return v.playOut(i.s, i.me, o[c].a, o[c].keep, i.me ? [i.cl[j], i.cls[1]] : [i.cls[0], i.cl[j]]); }); sum[0] += got[0]; sum[1] += got[1]; sq += (got[0] - got[1]) ** 2; }
  const by = (sum[0] - sum[1]) / N; all.push([told[0] - told[b], by, Math.sqrt((sq / N - by * by) / N), sum[1] / N, told[b]]); if (all.length <= 12) console.log(d.root.name ?? d.root.line ?? v.tree.nodes[d.at].line, 'node', i.s.node, mine.map((c) => '23456789TJQKA'[c >> 2] + 'cdhs'[c & 3]).join(' '), `draws ${o[b].a}; pat better by: said ${(told[0] - told[b]).toFixed(2)}, really ${by.toFixed(2)} +- ${all.at(-1)[2].toFixed(2)}`);
}
const m = (q) => all.reduce((x, y) => x + y[q], 0) / all.length; if (all.length) console.log(`${all.length} hands: pat said to be better by ${m(0).toFixed(3)}, really ${m(1).toFixed(3)} +- ${(Math.sqrt(all.reduce((x, y) => x + (y[1] - m(1)) ** 2, 0) / all.length / Math.max(1, all.length - 1))).toFixed(3)}; drawing said ${m(4).toFixed(3)}, really ${m(3).toFixed(3)}`); else console.log('no such hands met');
