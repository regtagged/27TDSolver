/** Playing on as stored while a round is solved elsewhere, then going on from what that found (worker.js, `hasty`). */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve } from '../trainer/engine.js';
import { split, unpack } from '../trainer/pack.js';

for (const game of ['ace-five', 'badeucey']) {
  const dir = fileURLToPath(new URL(`../solves/${game}`, import.meta.url)); const skip = !existsSync(`${dir}/manifest.json`) && `no ${game} solve`;
  test(`${game}: a last draw solved elsewhere is taken over in the middle of it`, { skip }, async () => {
    const v = game === 'ace-five' ? new Solve(...unpack(dir)) : await split(dir); let took = 0; let after = 0;
    for (let k = 0; k < 60 && (took < 4 || !after); k += 1) {
      const d = new Deal(v, k & 1); d.deep = true; let seen = null; const on = () => { for (d.advance(); d.due; d.advance()) { assert.equal(d.due, 5); d.hasty = 5; } }; on();
      while (!d.over) {
        if (d.s.stage === 5 && d.mark && d.mark !== seen && !d.left && !d.far) {
          seen = d.mark; assert.equal(d.solved, false); const x = Deal.study(v, structuredClone(d.mark), null); const s = { ...d.s }; const { reach } = d;
          if (await x.work()) {
            // One that has judged a play already is as good as new to go on from.
            const steps = d.path.slice(d.mark.path.length).map((e) => ({ seat: e.seat, a: e.a })); x.catchUp(steps); d.adopt(x.found); took += 1; after += Number(steps.length > 0);
            assert.ok(d.solved); assert.deepEqual(d.s, s); assert.equal(d.reach, reach); assert.equal(d.due, 0);
            const o = d.options(); assert.ok(Math.abs(o.reduce((z, y) => z + y.freq, 0) - 1) < 1e-3); const best = o.reduce((y, z) => (z.freq > y.freq ? z : y)); const g = d.grade(best.a, best.keep); assert.ok(!g.quick && g.opts.every((y) => Number.isFinite(y.ev)));
          }
        }
        const best = d.options().reduce((y, z) => (z.freq > y.freq ? z : y)); d.apply(best.a, best.keep); on();
      }
      assert.ok(Number.isFinite(d.over.won));
    }
    assert.ok(took >= 4 && after > 0, `${took} taken over, ${after} after the other side had drawn`);
  });
}

for (const game of ['ace-five', 'badeucey']) {
  const dir = fileURLToPath(new URL(`../solves/${game}`, import.meta.url)); const skip = !existsSync(`${dir}/manifest.json`) && `no ${game} solve`;
  test(`${game}: last bets solved on the side are taken over, and judge a play already made`, { skip }, async () => {
    const v = game === 'ace-five' ? new Solve(...unpack(dir)) : await split(dir); let took = 0; let later = 0;
    for (let k = 0; k < 80 && (took < 5 || !later); k += 1) {
      const x = new Deal(v, k & 1); x.deep = true; x.gpu = {}; let fork = null; // a card in name only, so that it says when the last bets are due
      const on = () => { for (x.advance(); x.due; x.advance()) { if (x.due === 6) fork = x.fork(); x.hasty = x.due; } }; on();
      while (!x.over && !fork) { const o = x.options().reduce((y, z) => (z.freq > y.freq ? z : y)); x.apply(o.a, o.keep); on(); }
      if (!fork || x.over || x.left || x.far) continue; assert.equal(x.solved, false); fork.gpu = null; x.gpu = null; fork.settle(); if (!fork.river) continue;
      const steps = x.path.slice(fork.path.length).map((e) => ({ seat: e.seat, a: e.a })); const o = x.options()[1]; const judged = fork.after(x, steps); assert.deepEqual(judged.s, x.s);
      const g = judged.grade(o.a, o.keep); assert.ok(g.opts.every((y) => Number.isFinite(y.ev)) && !g.quick); later += Number(steps.length > 0); const mine = [...x.hands[x.me]];
      x.resume(fork); took += 1; assert.ok(x.solved); assert.deepEqual([...x.hands[x.me]], mine); const p = x.options(); assert.ok(Math.abs(p.reduce((z, y) => z + y.freq, 0) - 1) < 1e-3); for (let i = 0; !x.over && i < 9; i += 1) { const b = x.options().reduce((y, z) => (z.freq > y.freq ? z : y)); x.apply(b.a, b.keep); x.advance(); } assert.ok(Number.isFinite(x.over.won));
    }
    assert.ok(took >= 5 && later > 0, `${took} taken over, ${later} after a bet or check`);
  });
}
