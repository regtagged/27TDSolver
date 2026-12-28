/** Late rounds solved beforehand (gpu/keep.mjs): the file and the look-up. Skipped where the solve is not on disk. */
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Deal, POST, Solve } from '../trainer/engine.js';
import { Kept, slots, writeSpot } from '../trainer/kept.js';
import { unpack } from '../trainer/pack.js';

const web = fileURLToPath(new URL('../solves/web', import.meta.url)); const opt = { skip: !existsSync(`${web}/manifest.json`) };
const some = (v, n) => { const o = { cl: new Uint16Array(n), lo: new Int32Array(n), hi: new Int32Array(n) }; const h = new Uint8Array(5); for (let i = 0; i < n; i += 1) { v.lo = 0; v.hi = 0; for (let j = 0; j < 5; j += 1) h[j] = v.card(); o.cl[i] = v.classify(h, 0); for (let j = 0; j < i % 4; j += 1) v.card(); o.lo[i] = v.lo; o.hi[i] = v.hi; } return o; };

test('a saved spot gives back what was put in it, and the nearest hand is truly the nearest', opt, () => {
  const v = new Solve(...unpack(web)); v.seed = 7; const n = 1500;
  for (const stage of [4, 5, 6]) {
    const sides = [0, 1].map((q) => { const x = some(v, n); const play = new Float32Array(n * 15); const worth = new Float32Array(n * 15); for (let i = 0; i < n; i += 1) { const S = slots(stage, q); for (let r = 0; r < 5; r += 1) { const own = S.filter((k) => Math.floor(k / 3) === r); if (own.length) play[i * 15 + own[(i + r) % own.length]] = 1; own.forEach((k, j) => { worth[i * 15 + k] = j === (i + r) % own.length ? 0.5 : -0.5 - i / 1000; }); } } return { ...x, play, worth }; });
    const s = { stage, pre: 1, d1: 7, r1: 2, d2: 5, r2: 3, d3: 4, c: 3 }; const book = new Kept(v, new Map([[Kept.id(s, stage), writeSpot(stage, sides)]])); const spot = book.at(s); assert.ok(spot); assert.equal(book.at({ ...s, d1: 8 }), null);
    for (const q of [0, 1]) for (let i = 0; i < n; i += 97) {
      const m = spot.sides[q]; book.describe(spot, stage, q, sides[q].cl[i], sides[q].lo[i], sides[q].hi[i]); assert.ok(m.best[0] < 1e-6, 'a hand that was saved finds itself');
      // against going through them all
      let near = Infinity; let next = Infinity; const pop = (x) => { let y = x >>> 0; let z = 0; while (y) { z += y & 1; y >>>= 1; } return z; }; for (let j = 0; j < n; j += 1) { let x = m.gone * (pop(m.a[j] ^ m.key[0]) + pop(m.b[j] ^ m.key[1])); for (let e = 0; e < 7; e += 1) x += Math.abs(m.fs[j * 7 + e] - m.f[e]); if (x < near) { next = near; near = x; } else if (x < next) next = x; } assert.ok(Math.abs(m.best[1] - next) < 1e-6);
      const p = new Float64Array(6); const node = stage === 5 ? q * 2 : POST.who.indexOf(q); book.play(spot, stage, node, p); assert.ok(Math.abs(p.reduce((x, y) => x + y, 0) - 1) < 0.02);
    }
  }
});

test('thinning the hands both sides could hold keeps them a fair sample', opt, () => {
  const v = new Solve(...unpack(web)); v.seed = 11; const d = new Deal(v, 0); d.wt = d.wt.map((_, i) => i); const z = d.wt.reduce((x, y) => x + y, 0); d.wt = d.wt.map((x) => x / z); const mean = (t) => { let y = 0; for (let i = 0; i < t.n; i += 1) y += t.wt[i] * v.strength[t.cl[i]]; return y; }; const was = mean(d); let sd = 0; for (let i = 0; i < d.n; i += 1) sd += d.wt[i] * (v.strength[d.cl[i]] - was) ** 2; sd = Math.sqrt(sd / 3000); d.thin(3000); assert.equal(d.n, 3000); assert.ok(Math.abs(mean(d) - was) < 4 * sd, `${mean(d)} against ${was}`); assert.equal(d.range.cl.length, 3000);
});
