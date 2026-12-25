/** The late rounds played from formulas, and solved in full on the side. Skipped where the formulas are not on disk (solves/book, or BOOK). */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve } from '../trainer/engine.js';
import { Book } from '../trainer/book.js';
import { unpack } from '../trainer/pack.js';

const web = fileURLToPath(new URL('../solves/web', import.meta.url)); const dir = process.env.BOOK || fileURLToPath(new URL('../solves/book', import.meta.url));
const opt = { skip: !existsSync(`${web}/manifest.json`) || !existsSync(`${dir}/book.json`) };
const buf = (f) => { const b = readFileSync(`${dir}/${f}`); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const open = () => { const v = new Solve(...unpack(web)); v.book = new Book(v, JSON.parse(readFileSync(`${dir}/book.json`)).rounds.map((x) => [buf(x.play), buf(x.worth)])); return v; };
const on = (d) => { for (d.advance(); d.due; d.advance()) { d.tried = true; d.tried4 = true; } };
const pick = (v, o) => { let u = v.rnd(); let p = o[0]; for (const x of o) { if (!(x.freq > 0)) continue; p = x; u -= x.freq; if (u < 0) break; } return p; };

test('late rounds are played and graded from the formulas, whichever cards are thrown', opt, () => {
  const v = open(); const seen = [0, 0, 0]; let own = 0; let dear = 0; let lost = 0; let made = 0; const until = Date.now() + 25000;
  for (let k = 0; Date.now() < until; k += 1) {
    const d = new Deal(v, k & 1); d.deep = true; on(d);
    while (!d.over) {
      if (d.s.stage > 3 && !d.noted) break; // not among the formulas: nothing to test here
      const o = d.options(); assert.ok(Math.abs(o.reduce((x, y) => x + y.freq, 0) - 1) < 1e-4); const p = pick(v, o);
      if (d.noted) {
        seen[d.s.stage - 4] += 1; const r = d.grade(p.a, p.keep); assert.ok(r.quick); for (const x of r.opts) assert.ok(Number.isFinite(x.ev) && Math.abs(x.ev) < 40); lost += r.loss; made += 1;
        if (d.s.stage === 5 && own < 60) { // every way of drawing one: none much better than the one advised, most much worse
          const one = r.opts.find((x) => x.a === 1); const all = [0, 1, 2, 3, 4].map((q) => 31 & ~(1 << q)).map((keep) => d.grade(1, keep)); own += 1;
          for (const x of all) assert.ok(x.opts[x.chosen].ev <= one.ev + 0.6, `${x.opts[x.chosen].ev} over ${one.ev}`); if (all.some((x) => x.loss > 0.1)) dear += 1;
        }
      }
      d.apply(p.a, p.keep); on(d);
    }
  }
  console.log(`from formulas by round: ${seen}; own cards tried ${own}, a wrong one costs in ${dear}; own plays give up ${(lost / made).toFixed(4)} bb`);
  assert.ok(seen.every((x) => x > 3) && own > 3, `${seen} ${own}`); assert.ok(dear > own * 0.8); assert.ok(lost / made < 0.05);
});

test('a round solved on the side keeps up with the hand and grades the same options', opt, async () => {
  const v = open(); const full = open(); let n = 0; let later = 0; let off = 0; const until = Date.now() + 50000;
  for (let k = 0; Date.now() < until && n < 8; k += 1) {
    const d = new Deal(v, k & 1); d.deep = true; on(d); let mark = null; let study = null;
    while (!d.over) {
      if (d.s.stage > 3 && !d.noted) break;
      if (d.s.stage === 5 && d.mark && d.mark !== mark) { mark = structuredClone(d.mark); study = Deal.study(full, mark, null); assert.ok(await study.work()); }
      const p = pick(v, d.options());
      if (d.s.stage === 5 && study) {
        const steps = d.path.slice(mark.path.length).map((e) => ({ seat: e.seat, a: e.a })); study.catchUp(steps); assert.equal(study.s.node, d.s.node); assert.equal(study.s.bb, d.s.bb); later += Number(steps.length > 0);
        const a = d.grade(p.a, p.keep); const b = study.grade(p.a, p.keep); assert.ok(a.quick && !b.quick); assert.deepEqual(a.opts.map((x) => x.a), b.opts.map((x) => x.a)); assert.equal(a.chosen, b.chosen);
        const w = a.opts.reduce((s, x, i) => s + x.freq * Math.abs(x.ev - b.opts[i].ev), 0); off += w; n += 1;
      }
      d.apply(p.a, p.keep); on(d);
    }
  }
  console.log(`${n} decisions, ${later} after the other side drew: quick and full prices of what is played are ${(off / n).toFixed(3)} bb apart`);
  assert.ok(n >= 3 && later > 0, `${n} ${later}`); assert.ok(off / n < 1, String(off / n));
});
