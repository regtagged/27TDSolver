/** Three-handed play, on a made-up strategy that does everything equally often. Wants the badugi files, for their tables of cards. */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal3, Three } from '../trainer/three.js';

const from = fileURLToPath(new URL('../solves/badugi/early.bin', import.meta.url)); const skip = existsSync(from) ? false : 'no badugi files here';
const NC = 1092; const W = 3 * NC; const DA = 5;

/** The tree gpu/limit-tree.h grows: no cold calls, so only the pot everyone raised has three players in it. */
function grow() {
  const nodes = []; const roots = []; let leaves = 0;
  const go = (put, live, level, todo, line) => {
    const at = nodes.length; const x = { seat: -1, live, root: -1, leaf: -1, put, child: [-1, -1, -1], line }; nodes.push(x); const in3 = [0, 1, 2].filter((q) => live >> q & 1);
    if (in3.length === 1) return at;
    if (!todo.length && in3.length === 3) { x.leaf = leaves; leaves += 1; return at; }
    if (!todo.length) { const [p, q] = in3; const f = 3 - p - q; x.root = roots.length; roots.push({ p, q, f, c: level, dead: put[f] }); return at; }
    const [s, ...then] = todo; x.seat = s; const say = (a) => `${line} ${'SB BB BTN'.split(' ')[s]} ${a}`.trim(); const up = (n) => put.map((y, q) => (q === s ? n : y)); const c = [go(put, live & ~(1 << s), level, then, say('f')), -1, -1];
    if (level > 1 && (in3.length < 3 || level === 4)) c[1] = go(up(level), live, level, then, say('c'));
    if (level < 4) c[2] = go(up(level + 1), live, level + 1, [1, 2].map((i) => (s + i) % 3).filter((q) => live >> q & 1), say('r'));
    x.child = c; return at;
  };
  go([0.5, 1, 0], 7, 1, [2, 0, 1], ''); return { nodes, roots };
}
function made() {
  const old = readFileSync(from); const { nodes, roots } = grow(); const key = []; const seen = []; const pay = [0, 1, 2, 3, 4, 1, 2, 3, 4]; const aggr = [0, 1, 2, 1, 2, 2, 1, 2, 1];
  for (let a = 0; a < 81; a += 1) { const c = (pay[(a / 9) | 0] + 2 * pay[a % 9]) * 3 + aggr[a % 9]; if (!seen.includes(c)) seen.push(c); key.push(seen.indexOf(c)); }
  const tree = { values: NC, versions: 3, last: NC, draws: DA, keys: seen.length, cards: 4, key, nodes, roots, group: Array.from({ length: NC }, (_, i) => i) };
  const rows = nodes.length * 3 + roots.length * 6 * DA; const cut = 132 * NC * 2; const cards = old.subarray(cut, cut + 270725 * 5);
  const early = new Uint8Array(cards.length + 1 + 6 * NC + rows * NC * 3 + roots.length * 25 * (26 * W + 45 * DA * W / 2)); early.set(cards); early.fill(1, cards.length + 1 + 6 * NC + rows * NC * 2); early.fill(0x11, early.length - roots.length * 25 * 45 * DA * W / 2);
  const game = new Uint8Array((144 * 26 * W + seen.length * 64 * DA * W + seen.length * 144 * 26 * NC) / 2).fill(0x11);
  const v = new Three.badugi(tree, early, () => game); const real = v.probs; v.probs = function (...x) { real.apply(this, x); const z = this.p.reduce((a, b) => a + b, 0); for (let i = 0; i < 6; i += 1) this.p[i] /= z; }; return v;
}

test('three-handed hands play out, and the money adds up', { skip }, () => {
  const v = made(); const ends = { fold: 0, showdown: 0, three: 0 }; let pairs = 0;
  assert.equal(v.tree.roots.length, 10);
  for (let k = 0; k < 60 || (k < 400 && !(ends.fold && ends.showdown && pairs > 10)); k += 1) { // one run of 60 in eleven has too few of a kind
    const d = new Deal3(v, k % 3).advance(); let n = 0;
    while (!d.over && n < 40) { const o = d.options(); assert.ok(o.length > 1 && Math.abs(o.reduce((z, x) => z + x.freq, 0) - 1) < 1e-6); const f = d.facing(); assert.ok(f.pot > 0); const x = o[(Math.random() * o.length) | 0]; d.apply(x.a, x.keep); d.advance(); n += 1; }
    assert.ok(d.over); ends[d.over.how] += 1;
    // what the player put in, from the actions shown, is what a loss costs
    const put = [0.5, 1, 0]; let level = 1; let stage = 0; for (const e of d.log) { if (e.draw !== undefined) continue; if (e.stage !== stage) { stage = e.stage; level = Math.max(...put); } const size = e.stage < 4 ? 1 : 2; if (/calls/.test(e.label)) put[e.seat] = level; else if (/bets|raises/.test(e.label)) { level += size; put[e.seat] = level; } }
    const all = put[0] + put[1] + put[2]; const { won } = d.over; const mine = put[d.me];
    if (d.versus >= 0) { pairs += 1; assert.ok([all - mine, -mine, all / 2 - mine].some((x) => Math.abs(x - won) < 1e-9), `${won} of ${put}`); assert.equal(d.facing().pot, stage < 7 && d.over.how === 'showdown' ? all : d.facing().pot); } else if (d.over.how === 'three') assert.equal(won, 0); else assert.ok([all - mine, -mine].some((x) => Math.abs(x - won) < 1e-9), `${won} of ${put}`);
    const cards = d.hands.flatMap((h) => [...h]); assert.equal(new Set(cards).size, 12);
  }
  assert.ok(ends.three < 30); assert.ok(pairs > 10); assert.ok(ends.fold && ends.showdown);
});

test('a play is graded before the draw and after it', { skip }, () => {
  const v = made(); let before = 0; let after = 0;
  for (let k = 0; k < 30 && !(before > 3 && after > 3); k += 1) { const d = new Deal3(v, k % 3).advance(); for (let n = 0; !d.over && n < 8; n += 1) { const o = d.options(); const x = o.find((y) => y.a === 1) ?? o.at(-1); const { stage } = d.s; if (stage < 4) { const r = d.grade(x.a, x.keep, 0.25, 10000); assert.ok(r.opts.every((y) => Number.isFinite(y.ev))); if (stage) after += 1; else before += 1; } d.apply(x.a, x.keep); d.advance(); } }
  assert.ok(before > 3 && after > 3);
});

const real = ['three-seven', 'three-badugi', 'three-ace-five', 'three-badeucey', 'three-badacey'].map((x) => [x, fileURLToPath(new URL(`../solves/${x}/`, import.meta.url))]);
for (const [name, dir] of real) test(`standing pat with a hand the solve never pats is priced on real cards: ${name}`, { skip: !existsSync(`${dir}manifest.json`) }, () => {
  const f = (x) => new Uint8Array(readFileSync(dir + x)); const v = new Three[name.slice(6)](JSON.parse(readFileSync(`${dir}tree.json`)), f('early.bin'), (g) => f(`g${String(g).padStart(3, '0')}.bin`));
  let doubted = 0; let pat = 0; const until = Date.now() + 40000;
  for (let k = 0; Date.now() < until && doubted < 12; k += 1) {
    const d = new Deal3(v, k % 3).advance(); const go = () => { let u = Math.random(); const o = d.options(); let x = o.at(-1); for (const y of o) { u -= y.freq; if (u < 0) { x = y; break; } } d.apply(x.a, x.keep); d.advance(); };
    while (!d.over && d.s.stage < 1) go(); if (d.over || d.s.stage !== 1) continue; const { main, odd } = d.inner.doubts(1); if (!odd.includes(0)) continue;
    const m = d.options().find((x) => x.a === main); const r = d.grade(m.a, m.keep, 0.25); doubted += 1; pat += Number(r.opts[r.best].a === 0);
  }
  console.log(`${name}: ${doubted} such hands, standing pat still advised with ${pat}`); assert.ok(pat <= 1 + doubted / 4, `${pat} of ${doubted}`);
});

test('a hand can be handed to another worker and back at any point', { skip }, () => {
  const v = made(); const other = made(); let pairs = 0; const same = (x) => x.options().map(({ a, label, keep }) => [a, label, keep]); // how often each is played is sampled anew at the last bets
 
  for (let k = 0; k < 40; k += 1) {
    let d = new Deal3(v, k % 3).advance();
    while (!d.over) {
      const was = d; d = Deal3.unpack(v, structuredClone(d.pack())); assert.ok(d.me === was.me && d.v === v); assert.deepEqual([d.s, d.log, d.hands, d.versus, same(d)], [was.s, was.log, was.hands, was.versus, same(was)]);
      const o = d.options(); const x = o[(Math.random() * o.length) | 0]; const e = Deal3.unpack(other, structuredClone(d.pack())); e.quit = () => false; e.apply(x.a, x.keep); e.advance(); d = Deal3.unpack(v, structuredClone(e.pack())); pairs += d.versus >= 0; assert.equal(new Set(d.hands.flatMap((h) => [...h])).size, 12);
    }
  }
  assert.ok(pairs > 10);
});
