/**
 * The trainer must play and price as the solve it was packed from does. Skipped where
 * the solve is not on disk: gpu/shrink.cpp and node trainer/pack.js make it.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Solve, Deal, drills, selfPlay } from '../trainer/engine.js';
import { unpack } from '../trainer/pack.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const ready = existsSync(`${root}solves/web/manifest.json`);
const solve = ready ? new Solve(...unpack(`${root}solves/web`)) : null;
const opt = { skip: !ready };
const cards = (t) => t.split(' ').map((c) => '23456789TJQKA'.indexOf(c[0]) * 4 + 'shdc'.indexOf(c[1])).sort((a, b) => a - b);
const popcount = (x) => { let n = 0; for (let v = x >>> 0; v; v &= v - 1) n += 1; return n; };

// What the button won in real-card matches of the packed files on the 3090.
test('the solve against itself earns the button what the full solve does', opt, () => {
  const { mean, se } = selfPlay(solve, 1, 3000000);
  console.log(`button ${(mean * 100).toFixed(2)} +- ${(se * 100).toFixed(2)} bb/100`);
  assert.ok(Math.abs(mean * 100 - 13.3) < 4 * se * 100 + 0.3);
});

test('the stored worth of early choices is what playing them out gives', opt, () => {
  const spot = { stage: 0, node: 0, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0, bb: 0 }; const N = 400000;
  for (const [me, at, hand, a] of [
    [1, {}, '2s 3h 4d 7c 8s', 2], [1, {}, '2s 7h 9d Tc Js', 2], [1, {}, '2s 3h 4d 5c Ks', 2], [1, {}, '6s 7h Jd Kc As', 2],
    [0, { node: 2 }, '2s 4h 7d Jc Ks', 1], [0, { node: 2 }, '2s 3h 5d 7c Ks', 2], [1, { stage: 1, node: 4, c: 2, bb: 3 }, '2s 3h 7d Kc Ks', 2], [0, { stage: 1, c: 2 }, '2s 6h 7d Jc Ks', 2]]) {
    const mine = cards(hand); const cls = solve.classify(Uint8Array.from(mine), 0); const s = { ...spot, ...at }; let z = 0; let z2 = 0; let w = 0;
    for (let i = 0; i < N; i += 1) {
      solve.lo = 0; solve.hi = 0; for (const c of mine) if (c < 26) solve.lo |= 1 << c; else solve.hi |= 1 << (c - 26);
      const his = [0, 0, 0, 0, 0].map(() => solve.card()); const o = solve.classify(Uint8Array.from(his), 0); his.sort((x, y) => x - y); let p = 1;
      // How often the other player gets here with that hand.
      if (me === 0) { solve.probs(spot, 0, 0, o); p = solve.p[2]; } else if (s.stage) { solve.probs(spot, 0, 2, o); p = solve.p[1]; solve.probs({ ...s, bb: 0 }, 1, 0, o); p *= solve.p[s.bb]; }
      if (!(p > 0) || solve.rnd() > p) continue;
      const theirs = Uint8Array.from(his); if (me && s.stage) solve.redraw(theirs, 0, solve.keepFor(1, o, s.bb));
      mine.forEach((c, q) => { solve.w[me * 5 + q] = c; }); theirs.forEach((c, q) => { solve.w[(1 - me) * 5 + q] = c; });
      const x = solve.playOut(s, me, a, s.stage ? solve.keepFor(1, cls, a) : 0); w += 1; z += x; z2 += x * x;
    }
    z /= w; const se = Math.sqrt((z2 / w - z * z) / w); const told = solve.worth[(solve.first(s, s.stage, s.node) + a) * solve.NC + solve.rank[cls]] / 500;
    console.log(`${me ? 'button' : 'big blind'} ${hand}, ${s.stage ? 'draws' : 'action'} ${a}: ${told.toFixed(3)} stored, ${z.toFixed(3)} +- ${se.toFixed(3)} played out`);
    assert.ok(Math.abs(told - z) < 0.08 + 3 * se);
  }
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

test('early mistakes are priced whichever option is chosen, and 0.01 is finer than the rest', opt, () => {
  // Folding this on the button gives up about 1.5 bb. It was once called even, being under 2.
  const d = new Deal(solve, 1, cards('2s 2h 3d 4c As')); const fold = d.grade(0, 0, 0.25); assert.ok(fold.loss > 1 && fold.loss < 2, `${fold.loss}`); assert.equal(fold.opts[fold.chosen].close, false);
  let early = 0; let fine = 0; let doubted = 0;
  for (let i = 0; i < 150; i += 1) {
    const e = new Deal(solve, i & 1).advance();
    while (!e.over && e.s.stage < 2) {
      const o = e.options();
      for (const x of o) {
        const r = e.grade(x.a, x.keep, 0.25); const q = e.grade(x.a, x.keep, 0.01); if (r.thin || r.opts[r.chosen].unsure) continue;
        if (e.doubts(x.a).odd.length) { doubted += 1; assert.ok(Math.abs(r.opts[r.chosen].ev - q.opts[q.chosen].ev) < 0.12 + 5 * (r.se + q.se), `${x.label}: ${r.opts[r.chosen].ev} and ${q.opts[q.chosen].ev}, +- ${r.se} ${q.se}`); continue; } // played out only until the loss is clear, so its worth differs a little each time: once by 0.075; se is the error of the loss, 0 for the best play
        const by = Math.max(...r.opts.filter((y) => !y.unsure).map((y) => y.ev)) - r.opts[r.chosen].ev; assert.equal(r.loss > 0, by > 0.05, `${x.label} ${by}`); early += r.loss > 0;
        if (r.loss) assert.ok(Math.abs(q.loss - r.loss) < 1e-9); else if (q.loss) { fine += 1; assert.ok(q.loss > 0.01 && x.freq < 0.1); }
      }
      const p = o.reduce((m, x) => (x.freq > m.freq ? x : m)); e.apply(p.a, p.keep); e.advance();
    }
  }
  console.log(`${early} early mistakes, ${fine} more found at 0.01, ${doubted} played out`); assert.ok(early > 200 && fine > 0);
});

for (const seat of [0, 1]) test(`only plays of about equal worth are mixed, and the best is played most: seat ${seat}`, opt, () => {
  let d = new Deal(solve, 1, cards('2s 3h 4d 7c 8s'));
  assert.equal(d.grade(2, 0).loss, 0); assert.ok(d.grade(0, 0).loss > 1);
  let mixed = 0; let offs = 0; let seen = 0; let unsure = 0; let rough = 0;
  for (let i = 0; i < 30; i += 1) {
    d = new Deal(solve, seat).advance();
    while (!d.over) {
      const o = d.options(); const pick = o[Math.floor(Math.random() * o.length)]; const r = d.grade(pick.a, pick.keep, 0.25, 20000);
      if (!r.thin) {
        const { pot, owe } = d.facing(); const fold = r.opts.find((x) => x.label === 'Fold');
        if (fold) assert.ok(Math.abs(fold.ev + (pot - owe) / 2) < 1e-9, 'folding costs what was already put in');
        const top = Math.max(...r.opts.filter((x) => !x.unsure).map((x) => x.ev)); seen += 1; assert.equal(r.top, d.s.stage < 2 ? top : r.opts[r.best].ev);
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

test('of two equal plays the one the solve makes is recommended, however the opponents are sampled', opt, () => {
  // Button, K-T-8-7-5 after drawing two against a big blind that drew four, then two. Standing pat and
  // drawing one are worth the same and the solve draws one. Standing pat was once named as the best.
  // One set of opponents prices the pat hand anywhere from 0.1 to 0.4 bb worse, so the average is judged.
  let named = 0; const lost = [];
  for (let i = 0; i < 10; i += 1) {
    const d = new Deal(solve, 1, cards('5h 7c 8s Td Ks')); d.s = { ...d.s, stage: 1, node: 0, c: 2 };
    const sees = (a) => {
      const { stage, node } = d.s; const n = stage & 1 ? 6 : 3; const often = new Float64Array(6);
      for (let j = 0; j < d.n; j += 1) { solve.probs(d.s, stage, node, d.cl[j]); for (let x = 0; x < n; x += 1) often[x] += d.wt[j] * solve.p[x]; }
      const step = { s: { ...d.s }, often, usual: often.indexOf(Math.max(...often)), a }; d.reach *= often[a]; d.see(step); d.past.push(step);
    };
    sees(4); d.s = { ...d.s, stage: 2, node: 0, d1: 4 * 5 + 2, bb: 0 }; sees(1); d.s = { ...d.s, node: 6 }; sees(1);
    d.s = { ...d.s, stage: 3, node: 0, r1: 5, c: 3 }; sees(2); d.s = { ...d.s, node: 3, bb: 2 };
    const r = d.grade(2, 0b00111, 0.01); assert.equal(r.opts[r.chosen].own, undefined); named += r.opts[r.best].label === 'Draw 1'; lost.push(r.loss);
  }
  const mean = lost.reduce((x, y) => x + y, 0) / lost.length;
  assert.ok(named >= 5, `${named} of 10`); assert.ok(mean > 0.1 && mean < 0.4, lost.join());
});

test('more opponents can be sampled in the middle of a hand', opt, () => {
  for (let i = 0; i < 30; i += 1) {
    const d = new Deal(solve, i & 1).advance(); while (!d.over && d.s.stage < 2 + i % 5) { const o = d.options(); const p = o.reduce((m, x) => (x.freq > m.freq ? x : m)); d.apply(p.a, p.keep); d.advance(); }
    if (d.over || d.n < 200 || d.river) continue; // a solved last round keeps the opponents it was solved beside
    const mean = () => { let x = 0; for (let j = 0; j < d.n; j += 1) x += d.wt[j] * solve.rank[d.cl[j]]; return x; }; const n = d.n; const was = mean(); d.more(3);
    assert.ok(Math.abs(d.wt.reduce((x, y) => x + y, 0) - 1) < 1e-9); assert.ok(Math.abs(mean() - was) < 7462 * 6 / Math.sqrt(n), `${was} ${mean()} ${n}`); assert.ok(d.n > 2 * n);
    for (let j = 0; j < d.n; j += 101) { assert.equal(solve.classify(d.h.slice(j * 5, j * 5 + 5), 0), d.cl[j]); for (let q = 0; q < 5; q += 1) { const c = d.h[j * 5 + q]; assert.ok(!(c < 26 ? d.lo >> c & 1 : d.hi >> (c - 26) & 1)); } }
  }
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

test('of a pair it keeps the card that leaves no flush draw', opt, () => {
  const S = 'shdc'; const cards = (t) => Uint8Array.from(t.split(' ').map((x) => '23456789TJQKA'.indexOf(x[0]) * 4 + S.indexOf(x[1])).sort((a, b) => a - b)); let swapped = 0;
  for (const t of ['2s 2h 4s 6s 8s', '2h 2s 4s 6s 8s', '3d 4d 6d 8d 8c', '3d 4d 6d 8c 8d']) {
    const h = cards(t); const cls = solve.classify(h, 0); const ranks = (m) => [...h].filter((c, i) => m >> i & 1).map((c) => c >> 2).join();
    for (const stage of [1, 3, 5]) { const m = solve.keepFor(stage, cls, 1, h, 0); const plain = solve.keepFor(stage, cls, 1); assert.equal(ranks(m), ranks(plain)); if (new Set(ranks(m).split(',')).size < 4) continue; assert.ok(!solve.oneSuit(h, m), `${t} at ${stage}`); if (m !== plain) { swapped += 1; assert.ok(!solve.alike(h, m, plain)); } }
  }
  assert.ok(swapped > 0); const free = cards('2s 2h 4d 6s 8s'); assert.equal(solve.keepFor(1, solve.classify(free, 0), 1, free, 0), solve.keepFor(1, solve.classify(free, 0), 1)); // nothing to avoid: the table's own choice
});

test('drills leave out hands that are clear folds, and VPIPs only every hand that ever folds', opt, () => {
  const kept = (hand, want) => drills(new Deal(solve, 1, cards(hand)).advance(), want);
  for (const want of ['vpip', 'close']) { assert.ok(kept('2s 3h 4d 7c 8s', want)); assert.ok(!kept('6s 7h Jd Kc As', want)); }
  assert.ok(kept('6s 7h Jd Kc As', '')); assert.ok(kept('6s 7h Jd Kc As', undefined));
  let some = 0;
  for (let i = 0; i < 300; i += 1) {
    const d = new Deal(solve, i & 1).advance(); if (d.over) continue; const o = d.options(); const fold = o.find((x) => x.label === 'Fold').freq; const w = d.toldWorth(o.map((x) => x.a)); const [vpip, close] = ['vpip', 'close'].map((x) => drills(d, x));
    assert.equal(vpip, fold < 0.02); assert.ok(close || !vpip); if (!close) assert.ok(fold >= 0.98 && Math.max(...w.slice(1)) < w[0] - 0.1); if (close && !vpip) some += 1;
  }
  assert.ok(some > 0);
});
