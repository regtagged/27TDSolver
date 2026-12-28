/** The A-5 side of the trainer, against the packed solve in solves/ace-five. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve, drills } from '../trainer/engine.js';
import { unpack } from '../trainer/pack.js';

const dir = fileURLToPath(new URL('../solves/ace-five', import.meta.url)); const skip = !existsSync(`${dir}/manifest.json`) && 'no packed A-5 solve';
const R = 'A23456789TJQK'; const cards = (t) => Uint8Array.from(t.split(' '), (x) => R.indexOf(x[0]) * 4 + 'shdc'.indexOf(x[1])).sort();
const v = skip ? null : new Solve(...unpack(dir)); const held = (h, m) => [...h].filter((c, i) => m >> i & 1).map((c) => R[c >> 2]).join('');

test('the ace is low, and straights and flushes do not count', { skip }, () => {
  const value = (t) => v.strength[v.classify(cards(t), 0)];
  const order = ['As 2h 3d 4c 5s', 'As 2s 3s 4s 6s', '2s 3h 4d 5c 6s', 'As 2h 3d 4c 7s', '9s 8s 7s 6s 5s', '9s Tc Js Qs Ks', 'As Ah 2d 3c 4s', '2s 2h Ad 3c 4s', 'Ks Kh 9d Tc Js', 'As Ah 2d 2c 3s', 'As Ah Ad 2c 3s', 'As Ah Ad 2c 2s', 'As Ah Ad Ac 2s'];
  assert.equal(value(order[0]), 0); for (let i = 1; i < order.length; i += 1) assert.ok(value(order[i - 1]) < value(order[i]), order[i]);
  assert.equal(value('2s 3s 4s 5s 6s'), value('2s 3h 4d 5c 6s'));
});

test('it keeps the lowest cards, and either of a pair will do', { skip }, () => {
  const kept = (t, k) => { const h = cards(t); return held(h, v.keepFor(1, v.classify(h, 0), k, h, 0)); };
  assert.equal(kept('As 2h 3d 4c Ks', 1), 'A234'); assert.equal(kept('As Ah 3d 4c 5s', 1), 'A345'); assert.equal(kept('As 2h Kd Qc Js', 3), 'A2');
  const h = cards('As Ah 2s 3s 4s'); assert.ok(v.alike(h, 0b11101, 0b11110)); assert.ok(!v.alike(h, 0b11101, 0b01111));
});

test('sense before the draw', { skip }, () => {
  const open = (t) => new Deal(v, 1, cards(t)).advance().options().find((o) => o.label === 'Raise').freq;
  for (const t of ['As 2h 3d 4c 5s', '2s 3h 4d 5c 6s', 'As 2h 3d 8c Ks', 'As 2h 3d Kc Kd']) assert.ok(open(t) > 0.95, t);
  for (const t of ['9s Th Jd Qc Ks', 'Js Qh Kd Kc 9s']) assert.ok(open(t) < 0.05, t);
  assert.ok(drills(new Deal(v, 1, cards('As 2h 3d 4c 5s')).advance(), 'vpip')); assert.ok(!drills(new Deal(v, 1, cards('9s Th Jd Qc Ks')).advance(), 'vpip'));
});

test('hands play through, are priced, and use each card once', { skip }, () => {
  let shown = 0;
  for (let i = 0; i < 25; i += 1) {
    const d = new Deal(v, i & 1).advance();
    while (!d.over) { const o = d.options(); assert.ok(Math.abs(o.reduce((s, x) => s + x.freq, 0) - 1) < 0.01); const best = o.reduce((x, y) => (y.freq > x.freq ? y : x)); if (d.s.stage < 4) { const g = d.grade(best.a, best.keep); assert.ok(g.opts.every((x) => Number.isFinite(x.ev))); assert.ok(g.loss >= 0); } d.apply(best.a, best.keep); d.advance(); }
    const all = [...d.hands[0], ...d.hands[1], ...d.log.flatMap((e) => e.thrown ?? [])]; assert.equal(new Set(all).size, all.length);
    if (d.over.how === 'showdown') { shown += 1; const [a, b] = [d.me, 1 - d.me].map((q) => v.strength[d.cls[q]]); assert.equal(Math.sign(d.over.won) + 0, Math.sign(b - a) + 0); }
  }
  assert.ok(shown > 0);
});
