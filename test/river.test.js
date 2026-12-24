/** The last betting round, solved during the hand from the cards each side has held. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve } from '../trainer/engine.js';
import { solveRiver } from '../trainer/river.js';
import { unpack } from '../trainer/pack.js';

const web = `${fileURLToPath(new URL('..', import.meta.url))}solves/web`; const ready = existsSync(`${web}/manifest.json`);
const solve = ready ? new Solve(...unpack(web)) : null; const opt = { skip: !ready };
const count = (x) => { let n = 0; for (let v = x >>> 0; v; v &= v - 1) n += 1; return n; };

/** Plays the solve on both sides until the last round has been solved. */
function reach(me) {
  for (;;) {
    const d = new Deal(solve, me).advance(); let path = null;
    while (!d.over) {
      const o = d.options(); if (d.river) return d; let u = solve.rnd(); let a = o[0]; for (const x of o) { if (!(x.freq > 0)) continue; a = x; u -= x.freq; if (u < 0) break; }
      d.apply(a.a, a.keep); d.advance();
    }
    path = d; if (path.river && !path.over) return path;
  }
}

test('one bet left and nothing to block: the bluffs make a caller indifferent', () => {
  // The big blind has the best hand or the worst, the button always the middle one, and no card is shared.
  const NO = -99; const tree = { who: [0, 1, 1, 0, 1, 0, 0, 1, 0, 1], next: [[NO, 1, 2], [NO, -2, NO], [-1, -3, NO], [NO, NO, NO], [NO, NO, NO], [NO, NO, NO], [NO, NO, NO], [NO, NO, NO], [NO, NO, NO], [NO, NO, NO]], foldPay: Array(10).fill(0), linePay: [0, 1, 0, 0, 0, 0, 0, 0, 0] };
  const side = (str, lo) => ({ n: str.length, str: Uint16Array.from(str), lo: Int32Array.from(str, () => lo), hi: new Int32Array(str.length), wt: new Float64Array(str.length).fill(1) });
  const [bb, btn] = solveRiver({ tree, c: 2, bet: 2, sides: [side([0, 100], 1), side([50, 50], 2)], passes: 3000 });
  // Betting 2 into a pot of 4: a bluff for every three value bets, and the button calls two times in three.
  assert.ok(bb[2 * 2] > 0.97, `bets the best hand ${bb[2 * 2]}`); assert.ok(Math.abs(bb[2 * 2 + 1] - 1 / 3) < 0.04, `bluffs ${bb[2 * 2 + 1]}`); assert.ok(Math.abs(btn[(2 * 3 + 1) * 2] - 2 / 3) < 0.04, `calls ${btn[(2 * 3 + 1) * 2]}`);
});

test('the hands it is solved from are those the crowd and the player are tracked by', opt, () => {
  for (const me of [0, 1]) {
    let d; do d = reach(me); while (d.s.node > 1);
    const op = 1 - me; const at = [10, 25, 50, 75, 90];
    const fresh = d.spread(op, 20000); assert.ok(fresh); const held = count(fresh.lo[0]) + count(fresh.hi[0]);
    for (let i = 0; i < 20000; i += 97) assert.equal(count(fresh.lo[i]) + count(fresh.hi[i]), held); // how many cards it has seen is public
    // Without the hands that share a card with the player, they are the crowd before the last round.
    const t = Object.create(Deal.prototype); t.v = solve; [t.lo, t.hi] = d.dealt; t.crowd(); for (const step of d.past) t.see(step);
    const cdf = (n, str, w) => { const o = Array.from({ length: n }, (_, i) => i).sort((a, b) => str(a) - str(b)); let z = 0; for (const i of o) z += w(i); return (x) => { let y = 0; for (const i of o) { if (str(i) > x) break; y += w(i); } return y / z; }; };
    const a = cdf(20000, (i) => solve.strength[fresh.cl[i]], (i) => Number(!(fresh.lo[i] & d.lo || fresh.hi[i] & d.hi))); const b = cdf(t.n, (i) => solve.strength[t.cl[i]], (i) => t.wt[i]);
    // The crowd is a sample, and small in rare lines: allow four standard errors of it.
    let sq = 0; for (let i = 0; i < t.n; i += 1) sq += t.wt[i] ** 2; const room = Math.max(0.07, 2 * Math.sqrt(sq));
    for (const q of at) { const x = q / 100 * 7462; assert.ok(Math.abs(a(x) - b(x)) < room, `seat ${op}, strength ${x}: ${a(x).toFixed(3)} against ${b(x).toFixed(3)}`); }
  }
});

test('hands end cleanly in a solved last round, and its own plays are not called mistakes', opt, () => {
  let lost = 0; let n = 0;
  for (let k = 0; k < 24; k += 1) {
    const d = reach(k & 1);
    while (!d.over) {
      const o = d.options(); assert.ok(Math.abs(o.reduce((x, y) => x + y.freq, 0) - 1) < 1e-3); let u = solve.rnd(); let a = null; for (const x of o) { if (!(x.freq > 0)) continue; a = x; u -= x.freq; if (u < 0) break; }
      const r = d.grade(a.a, a.keep, 0.05); assert.ok(Math.abs(r.opts.reduce((x, y) => x + y.play, 0) - 1) < 1e-6); if (!r.rough) { lost += r.loss; n += 1; } d.apply(a.a, a.keep); d.advance();
    }
    assert.ok(Number.isFinite(d.over.won));
  }
  console.log(`own plays give up ${(lost / n).toFixed(3)} bb over ${n} decisions`); assert.ok(lost / n < 0.06);
});
