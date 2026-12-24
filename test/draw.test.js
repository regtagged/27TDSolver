/** The last draw solved during the hand, discards included. Skipped where the solve is not on disk. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve } from '../trainer/engine.js';
import { unpack } from '../trainer/pack.js';

const web = fileURLToPath(new URL('../solves/web', import.meta.url)); const opt = { skip: !existsSync(`${web}/manifest.json`) };

test('hands go through a solved last draw, and its own draws are not called mistakes', opt, async () => {
  const solve = new Solve(...unpack(web)); let seen = 0; let river = 0; let bad = 0;
  for (let k = 0; k < 60 && seen < 6; k += 1) {
    const d = new Deal(solve, k & 1); d.deep = true; const on = async () => { for (d.advance(); d.due; d.advance()) await d.lastDraw(); }; await on();
    while (!d.over) {
      const o = d.options(); let u = solve.rnd(); let p = o[0]; for (const x of o) { if (!(x.freq > 0)) continue; p = x; u -= x.freq; if (u < 0) break; }
      if (d.last && d.s.stage === 5) {
        seen += 1; assert.ok(Math.abs(o.reduce((x, y) => x + y.freq, 0) - 1) < 1e-4); assert.ok(Math.abs(d.shares().reduce((x, y) => x + y, 0) - 1) < 1e-4);
        const g = d.grade(p.a, p.keep); for (const x of g.opts) assert.ok(Number.isFinite(x.ev) && Math.abs(x.ev) < 40); if (g.clear > 0.25) bad += 1;
        // the wrong card of a draw costs something, never pays
        if (p.a === 1) { const worst = [0, 1, 2, 3, 4].map((q) => 31 & ~(1 << q)).map((keep) => d.grade(1, keep)); assert.ok(worst.every((x) => x.opts[x.chosen].ev <= g.opts[1].ev + 0.3)); assert.ok(worst.some((x) => x.loss > 0.1)); }
      }
      if (d.last && d.river) river += 1;
      d.apply(p.a, p.keep); await on();
    }
    assert.ok(Number.isFinite(d.over.won)); const all = [...d.hands[0], ...d.hands[1]]; assert.equal(new Set(all).size, 10);
  }
  assert.ok(seen >= 4 && river > 0, `${seen} ${river}`); assert.ok(bad <= 1, `${bad} of ${seen}`);
});

test('an opponent who always folds is worth the same however many cards are drawn', opt, async () => {
  const solve = new Solve(...unpack(web)); let seen = 0; const CHECKS = [0, 1]; // the nodes where no bet is faced
  for (let k = 0; k < 40 && seen < 4; k += 1) {
    const d = new Deal(solve, k & 1); d.deep = true; const on = async () => { for (d.advance(); d.due; d.advance()) await d.lastDraw(); }; await on();
    while (!d.over) {
      if (d.last && d.s.stage === 5) {
        seen += 1; for (const x of d.last.play) { x.fill(0); const m = x.length / 30; for (let nd = 0; nd < 10; nd += 1) x.fill(1, (nd * 3 + (CHECKS.includes(nd) ? 1 : 0)) * m, (nd * 3 + (CHECKS.includes(nd) ? 1 : 0) + 1) * m); }
        for (const n of [0, 1, 2, 3, 4, 5]) assert.ok(Math.abs(d.worthOf(n, 31 >> n) / d.s.c - 1) < 0.06, `${n} cards: ${d.worthOf(n, 31 >> n)} of ${d.s.c}`); break;
      }
      const o = d.options(); const p = o.reduce((x, y) => (y.freq > x.freq ? y : x)); d.apply(p.a, p.keep); await on();
    }
  }
  assert.ok(seen >= 1);
});
