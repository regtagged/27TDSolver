/**
 * Whether the graphics card and the processor solve the same last bets alike: node gpu/card-check.mjs solves/web seven [seed]
 * Needs an NVIDIA card and gpu/card (see gpu/README.md). Fails if they play apart, or if a hand has no play after a choice it never
 * makes: the trainer prices those choices too.
 */
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { riverFrom } from '../trainer/engine.js';
import { solveRiver } from '../trainer/river.js';
import { Turn } from '../trainer/turn.js';
import { card } from './card.mjs';
import { open, spot } from './late.mjs';

const [dir, game, seed = '1'] = process.argv.slice(2); const v = await open(dir, game); v.seed = Number(seed) * 7919; const gpu = await card(fileURLToPath(new URL('card', import.meta.url))); const L = 8000; const passes = 600; /* at 150 the two are sometimes over .04 apart: the gap halves or better by 600 */ let done = 0;
while (done < 6) {
  const { d } = spot(v, 6, game.startsWith('three')); const x = [0, 1].map((q) => d.spread(q, L)); if (!x[0] || !x[1]) continue; done += 1;
  const from = riverFrom(v, d.s, x, L); const t = new Turn(gpu, from); t.every = 0; /* river.js does not count hand against hand */ await t.solve(passes, 2); const a = [await t.lastPlay(0), await t.lastPlay(1)]; t.free();
  const b = solveRiver({ tree: from.tree, c: d.s.c, passes, sides: x.map((h) => ({ n: L, live: L, str: Uint16Array.from(h.cl, (c) => v.strength[c]), ...(v.badugi ? { str2: Uint16Array.from(h.cl, (c) => v.badugi[c]) } : {}), lo: h.lo, hi: h.hi, wt: new Float64Array(L).fill(1 / L) })) });
  from.tree.who.forEach((q, nd) => {
    const can = [0, 1, 2].filter((c) => from.tree.next[nd][c] !== -99); const mean = (p) => can.map((c) => p[q].subarray((nd * 3 + c) * L, (nd * 3 + c + 1) * L).reduce((z, y) => z + y, 0) / L);
    for (let j = 0; j < L; j += 1) { let z = 0; for (const c of can) z += a[q][(nd * 3 + c) * L + j]; assert.ok(Math.abs(z - 1) < 1e-3, `hand ${j} of seat ${q} has no play at ${nd}: ${z}`); }
    // Where the big blind's first choice seldom leads, two good solves can differ: weigh by how often it does.
    const came = nd ? b[0].subarray(from.tree.next[0].indexOf(nd) * L, (from.tree.next[0].indexOf(nd) + 1) * L).reduce((z, y) => z + y, 0) / L : 1;
    if (nd < 3) mean(a).forEach((y, i) => assert.ok(came * Math.abs(y - mean(b)[i]) < 0.04, `seat ${q} at ${nd}: card ${mean(a)}, processor ${mean(b)}, which comes up ${came.toFixed(3)}`));
  });
}
console.log(`${game}: ${done} spots alike`); gpu.close();
