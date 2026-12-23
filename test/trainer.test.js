/**
 * The trainer must agree with the GPU solve it plays. Skipped where the exported
 * solve is not on disk: td27 --load final.avg --pack solves/heads-up makes it, and
 * node trainer/pack.js shrinks it to what is tested here.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Solve, Deal, selfPlay } from '../trainer/engine.js';
import { unpack } from '../trainer/pack.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const ready = ['solves/web/manifest.json', 'solves/heads-up.csv'].every((f) => existsSync(root + f));
const solve = ready ? new Solve(...unpack(`${root}solves/web`)) : null;
const opt = { skip: !ready };
const cards = (t) => t.split(' ').map((c) => '23456789TJQKA'.indexOf(c[0]) * 4 + 'shdc'.indexOf(c[1])).sort((a, b) => a - b);
const popcount = (x) => { let n = 0; for (let v = x >>> 0; v; v &= v - 1) n += 1; return n; };

test('solve against itself earns the button what the GPU measured', opt, () => {
  const { mean, se } = selfPlay(solve, 1, solve.gto, 2000000);
  console.log(`button ${(mean * 100).toFixed(2)} +- ${(se * 100).toFixed(2)} bb/100`);
  assert.ok(Math.abs(mean * 100 - 13.99) < 4 * se * 100 + 0.5);
});

// The GPU measured this player at -13.71 in the big blind and +15.18 on the button.
test('the player who prices decisions earns what the GPU measured', opt, () => {
  for (const [me, want] of [[0, -13.71], [1, 15.18]]) {
    const { mean, se } = selfPlay(solve, me, solve.hero, 8000000);
    console.log(`seat ${me}: ${(mean * 100).toFixed(2)} +- ${(se * 100).toFixed(2)}, GPU ${want}`);
    assert.ok(Math.abs(mean * 100 - want) < 4 * se * 100);
  }
});

test('grades match the per-action EVs the GPU measured', opt, () => {
  const rows = new Map(readFileSync(`${root}solves/heads-up.csv`, 'utf8').split('\n').map((l) => l.trim().split(',')).map((r, i, all) => (i ? [`${r[all[0].indexOf('node')]}|${r[all[0].indexOf('hand')]}|${r[all[0].indexOf('flush')]}`, Object.fromEntries(all[0].map((k, j) => [k, r[j]]))] : ['', null])));
  const byHand = [...rows.values()].filter((r) => r && r.flush === '0');
  const nodes = [...new Set(byHand.map((r) => r.node))];
  let n = 0;
  for (const t of ['2s 3h 4d 7c 8s', '2s 7h 9d Tc Js', '3s 6h 8d Tc Ks', '2s 3h 4d 5c Ks']) {
    const mine = cards(t); const ranks = [...mine].map((c) => '23456789TJQKA'[c >> 2]);
    const row = byHand.find((r) => r.node === nodes[0] && [...r.hand].sort().join('') === [...ranks].sort().join(''));
    assert.ok(row, `no row for ${t}`);
    const g = new Deal(solve, 1, mine).grade(2, 0, 0.25); const raise = g.opts.find((o) => o.a === 2);
    console.log(`${t}: raise ${raise.ev.toFixed(3)} trainer, ${row.ev_raise} GPU; plays it ${(raise.freq * 100).toFixed(0)}%, ${row.raise} GPU`);
    assert.ok(Math.abs(raise.ev - Number(row.ev_raise)) < 0.15);
    assert.ok(Math.abs(g.opts.find((o) => o.a === 0).ev + 0.5) < 1e-9);
    n += 1;
  }
  assert.equal(n, 4);
});

test('hands play through with 52 distinct cards and zero-sum results', opt, () => {
  let shown = 0; let folded = 0;
  for (let i = 0; i < 60; i += 1) {
    const d = new Deal(solve, i & 1).advance(); let steps = 0;
    while (!d.over) {
      const o = d.options(); const x = o[Math.floor(Math.random() * o.length)];
      const stage = d.s.stage; const before = [...d.hands[d.me]];
      d.apply(x.a, x.keep); d.advance();
      if (stage & 1) assert.equal(before.filter((c) => !d.log.findLast((e) => e.seat === d.me && e.draw !== undefined).thrown.includes(c)).length, 5 - x.a);
      const all = [...d.hands[0], ...d.hands[1]]; assert.equal(new Set(all).size, 10);
      const dealt = 10 + d.log.reduce((s, e) => s + (e.draw || 0), 0);
      assert.equal(popcount(d.goneLo) + popcount(d.goneHi), dealt);
      // Nothing the player has seen may sit in a hand the opponent is credited with.
      for (let j = 0; j < d.n; j += 997) for (let q = 0; q < 5; q += 1) { const c = d.h[j * 5 + q]; assert.ok(!(c < 26 ? d.lo >> c & 1 : d.hi >> (c - 26) & 1)); }
      steps += 1; assert.ok(steps < 40);
    }
    if (d.over.how === 'fold') folded += 1; else { shown += 1; assert.equal(d.s.stage, 7); }
    assert.ok(Math.abs(d.over.won) <= 24);
  }
  assert.ok(shown && folded);
});

test('throwing away a made seven is a blunder, standing pat is not', opt, () => {
  let d; do d = new Deal(solve, 1, cards('2s 3h 4d 5c 7s')).advance(); while (d.over);
  while (d.s.stage === 0 && !d.over) { d.apply(d.options().at(-1).a, 0); d.advance(); }
  if (d.over || d.s.stage !== 1) return;
  const good = d.grade(0, 31, 0.25); const t = Date.now(); const bad = d.grade(5, 0, 0.25);
  console.log(`stand pat loses ${good.loss.toFixed(2)}, draw five loses ${bad.loss.toFixed(2)} (${Date.now() - t} ms, ${bad.n} deals)`);
  assert.ok(good.loss < 0.05); assert.ok(bad.loss > 1);
});

test('only plays of about equal worth are mixed, and the best is played most', opt, () => {
  let d = new Deal(solve, 1, cards('2s 3h 4d 7c 8s'));
  assert.equal(d.grade(2, 0).loss, 0); assert.ok(d.grade(0, 0).loss > 1);
  let mixed = 0; let offs = 0; let seen = 0; let unsure = 0; let rough = 0;
  for (let i = 0; i < 60; i += 1) {
    d = new Deal(solve, i & 1).advance();
    while (!d.over) {
      const o = d.options(); const pick = o[Math.floor(Math.random() * o.length)]; const r = d.grade(pick.a, pick.keep, 0.25, 20000);
      if (!r.thin) {
        const { pot, owe } = d.facing(); const fold = r.opts.find((x) => x.label === 'Fold');
        if (fold) assert.ok(Math.abs(fold.ev + (pot - owe) / 2) < 1e-9, 'folding costs what was already put in');
        const { top } = r; seen += 1;
        assert.ok(Math.abs(r.opts.reduce((s, x) => s + x.play, 0) - 1) < 1e-6);
        assert.equal(r.opts[r.best].play, Math.max(...r.opts.map((x) => x.play))); assert.ok(r.opts[r.best].close);
        for (const x of r.opts) { if (!x.close) { assert.equal(x.play, 0); assert.ok(x.unsure || top - x.ev > 0.05); } }
        assert.equal(r.loss > 0, !r.opts[r.chosen].close && !r.opts[r.chosen].unsure); unsure += r.opts.some((x) => x.unsure); rough += r.rough;
        mixed += r.opts.filter((x) => x.play > 0.05).length > 1; offs += !r.rough && r.opts.some((x) => !x.close && !x.unsure && x.freq >= 0.2);
      }
      const go = r.thin ? pick : r.opts[r.best]; d.apply(go.a, go.keep); d.advance();
    }
  }
  console.log(`${seen} decisions: ${mixed} mixed, ${offs} where the stored strategy favours a worse play, ${unsure} with an untested option on top, ${rough} off the solver's lines`);
});

test('the right number of cards but the wrong ones is noticed', opt, () => {
  let d;
  do { d = new Deal(solve, 1, cards('2s 3h 4d 7c Ks')); d.apply(2, 0); d.advance(); } while (d.over || d.s.stage !== 1);
  const right = d.grade(1, 0b01111); const wrong = d.grade(1, 0b10111);
  console.log(`throwing the seven instead of the king costs ${wrong.loss.toFixed(2)}`);
  assert.equal(right.wrongCards, false); assert.ok(right.loss < 0.05);
  assert.equal(wrong.wrongCards, true); assert.ok(wrong.loss > 0.25);
  assert.equal(wrong.opts[wrong.ref].keep, 0b01111); assert.equal(wrong.opts[wrong.chosen].keep, 0b10111);
  // The wrong number is a different mistake.
  assert.equal(d.grade(3, 0b00011).wrongCards, false);
});

test('the opponent skips lines it hardly takes, and leaving the solve is noticed', opt, () => {
  // The big blind used to call the open and stand pat, one call in 400. Neither seat had
  // learned that line, and the button was told to draw one to 2-4-J-A.
  let pats = 0;
  for (let i = 0; i < 25; i += 1) { const d = new Deal(solve, 1, cards('2d 4h 4d Jh As')); d.apply(2, 0); d.advance(); if (!d.over && d.s.stage === 1 && d.log[1].label === 'calls') pats += d.log[2].draw === 0; }
  assert.equal(pats, 0);
  // Leaving the solve's lines is noticed, and stays noticed.
  const d = new Deal(solve, 1, cards('2s 3h 4d 5c 7s')); assert.equal(d.rough, false);
  do { d.s.stage || d.apply(2, 0); d.advance(); } while (!d.over && d.s.stage === 0);
  if (!d.over) { assert.equal(d.rough, false); d.apply(5, 0); d.advance(); if (!d.over) { assert.equal(d.rough, true); assert.equal(d.grade(1, 31).rough, true); } }
});
