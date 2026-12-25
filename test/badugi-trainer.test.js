/** The badugi side of the trainer, against the packed solve in solves/badugi. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve, selfPlay } from '../trainer/engine.js';
import { Badugi } from '../trainer/badugi.js';
import { catches } from '../trainer/draw.js';

const dir = fileURLToPath(new URL('../solves/badugi/', import.meta.url)); const skip = !existsSync(`${dir}early.bin`) && 'no packed badugi solve';
const open = () => new Badugi(new Uint8Array(readFileSync(`${dir}early.bin`)), (g) => new Uint8Array(readFileSync(`${dir}g${String(g).padStart(2, '0')}.bin`)));
const cards = (t) => Uint8Array.from(t.split(' '), (x) => 'A23456789TJQK'.indexOf(x[0]) * 4 + 'shdc'.indexOf(x[1]));
const v = skip ? null : open();

test('hands are ranked as badugi ranks them', { skip }, () => {
  const value = (t) => v.classify(cards(t), 0); const order = ['As 2h 3d 4c', 'As 2h 3d 5c', 'Ks Qh Jd Tc', 'As 2h 3d 3c', 'As 2h 3d Kd', 'Ks Kh Kd Kc'];
  for (let i = 1; i < order.length; i += 1) assert.ok(value(order[i - 1]) <= value(order[i]), order[i]);
  assert.equal(value('As 2h 3d 4c'), 0); assert.equal(value('Ks Kh Kd Kc'), 1091); assert.equal(value('As 2h 3d 3c'), value('As 2h 3d Ks'));
  assert.ok(value('As 2h 4d 4c') < value('As 2h 5d 5c'));
});

test('it keeps the best cards to draw to', { skip }, () => {
  const kept = (t, k) => { const h = cards(t); const cls = v.classify(h, 0); const m = v.keepFor(1, cls, k, h, 0); return [...h].filter((c, i) => m >> i & 1).map((c) => 'A23456789TJQK'[c >> 2] + 'shdc'[c & 3]).join(' '); };
  assert.equal(kept('Ks 2h 3d Ac', 1), 'Ac 2h 3d'); assert.equal(kept('As 5s 2h 9d', 1), 'As 2h 9d'); assert.equal(kept('As 5s 2h 9d', 2), 'As 2h');
  const h = cards('As Ah 2d 3c'); v.classify(h, 0); assert.ok(v.alike(h, 0b1101, 0b1110)); assert.ok(!v.alike(h, 0b0111, 0b1110));
});

test('a class remembers the low cards thrown away', { skip }, () => {
  const h = cards('As 5s 2h 9d'); const cls = v.classify(h, 0); assert.ok(cls < 1092);
  v.lo = 0; v.hi = 0; for (const c of h) if (c < 26) v.lo |= 1 << c; else v.hi |= 1 << (c - 26);
  const one = v.redraw(h, 0, 0b1011, cls); assert.equal((one / 1092) | 0, 1); // threw the 5
  assert.equal(v.strength[one], one % 1092); assert.equal((v.threw(h, 0, 0, one) / 1092) | 0, Math.min(3, 1 + [...h].filter((c) => c < 28).length));
});

test('chances add up at every decision and hands play out for nothing gained', { skip }, () => {
  v.seed = 11; const s = { stage: 0, node: 0, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0, bb: 0 }; let n = 0; const real = v.probs;
  v.probs = function (t, stage, node, cls) { real.call(this, t, stage, node, cls); let z = 0; for (const x of this.p) { assert.ok(x >= 0); z += x; } assert.ok(Math.abs(z - 1) < 0.02, `stage ${stage}: ${z}`); n += 1; };
  try { const a = selfPlay(v, 0, 4000); v.seed = 11; const b = selfPlay(v, 1, 4000); assert.ok(Math.abs(a.mean + b.mean) < 1e-9); } finally { delete v.probs; } assert.ok(n > 10000); assert.equal(s.stage, 0);
});

test('whole hands are played, priced and finished', { skip }, () => {
  for (let i = 0; i < 25; i += 1) {
    const d = new Deal(v, i & 1).advance();
    while (!d.over) {
      const opts = d.options(); const f = opts.reduce((x, o) => x + o.freq, 0); assert.ok(Math.abs(f - 1) < 0.03); assert.ok(opts.length <= 5);
      let o = opts[0]; for (const x of opts) if (x.freq > o.freq) o = x; if (i % 5 === 0) { const r = d.grade(o.a, o.keep); assert.ok(r.opts.every((x) => Number.isFinite(x.ev))); assert.ok(r.loss >= 0); }
      d.apply(o.a, o.keep); d.advance();
    }
    assert.equal(d.hands[0].length, 4); assert.equal(new Set([...d.hands[0], ...d.hands[1]]).size, 8); if (d.over.how === 'showdown') { const [a, b] = [i & 1, 1 - (i & 1)].map((q) => v.strength[d.cls[q]]); assert.equal(Math.sign(d.over.won), Math.sign(b - a)); }
  }
  assert.ok(v instanceof Solve);
});

test('the last draw is priced from every card to come, not from a lucky few', { skip }, async () => {
  for (let i = 1, n = 0; n < 2; i += 1) {
    v.seed = i * 7919; const d = new Deal(v, i & 1).advance();
    while (!d.over && d.s.stage < 5) { const o = d.options(); let u = v.rnd(); let a = o[0]; for (const x of o) { if (!(x.freq > 0)) continue; a = x; u -= x.freq; if (u < 0) break; } d.apply(a.a, a.keep); d.advance(); }
    if (d.over || d.left) continue; await d.lastDraw(); if (!d.last) continue; n += 1; const o = d.options();
    for (const k of [1, 2]) { v.seed = 5; const a = d.worthOf(k, o[k].keep); v.seed = 99; assert.ok(Math.abs(d.worthOf(k, o[k].keep) - a) < 1e-4); }
    // Every pair of cards still out there, once.
    const kept = [...d.hands[d.me]].filter((c, q) => o[2].keep >> q & 1); const seen = []; for (let c = 0; c < 52; c += 1) if (!(c < 26 ? d.lo >> c & 1 : d.hi >> (c - 26) & 1)) seen.push(c);
    const all = catches(v, { n: 1, live: 0, h: d.hands[d.me], cl: [d.cls[d.me]], lo: [d.lo], hi: [d.hi] }, 2, () => o[2].keep); assert.equal(all.n, seen.length * (seen.length - 1) / 2);
    assert.equal(new Set(Array.from({ length: all.n }, (_, j) => [...all.h.subarray(j * 4, j * 4 + 4)].join())).size, all.n); for (let j = 0; j < all.n; j += 97) assert.ok(kept.every((c) => all.h.subarray(j * 4, j * 4 + 4).includes(c)));
  }
});
