/** Badeucey and badacey in the trainer, against the solves in solves/badeucey and solves/badacey. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, POST } from '../trainer/engine.js';
import { split } from '../trainer/pack.js';
import { Cell, catches } from '../trainer/draw.js';
import { solveRiver } from '../trainer/river.js';

const only = process.env.GAME; // one game at a time, to run both side by side
for (const [game, R, best, low, junk] of [['badeucey', '23456789TJQKA', '2s 3h 4d 5c 7s', '2s 3s 4s 5h 7s', '9s Th Jd Qc Kc'], ['badacey', 'A23456789TJQK', 'As 2h 3d 4c 5s', 'As 2s 3s 4s 5h', '9s Th Jd Qc Kc']]) {
  if (only && only !== game) continue;
  const dir = fileURLToPath(new URL(`../solves/${game}/`, import.meta.url)); const skip = !existsSync(`${dir}manifest.json`) && `no ${game} solve`;
  const cards = (t) => Uint8Array.from(t.split(' '), (x) => R.indexOf(x[0]) * 4 + 'shdc'.indexOf(x[1])).sort(); const v = skip ? null : await split(dir);
  const cls = (t) => v.classify(cards(t), 0);

  test(`${game}: each half goes to its own best hand`, { skip }, () => {
    assert.equal(v.strength[cls(best)], 0); assert.equal(v.badugi[cls(best)], 0); assert.equal(v.wins(cls(best), cls(junk)), 1); assert.equal(v.wins(cls(best), cls(best)), 0);
    assert.equal(v.wins(cls(best), cls(low)), 0.5); // the same low, a better badugi
    assert.ok(v.badugi[cls(junk)] < v.badugi[cls(low)]); assert.equal(v.wins(cls(low), cls(junk)), 0); // one half each
    const ace = game === 'badeucey' ? '2s 3h 4d Ac 7s' : '2s 3h 4d Kc 7s'; assert.ok(v.badugi[cls(ace)] > v.badugi[cls('2s 3h 4d Qc 7s')]);
  });

  test(`${game}: drawing two, what the slices are cut by is what comes`, { skip }, () => {
    const n = 400; const h = new Uint8Array(n * 5); const cl = []; const lo = []; const hi = [];
    for (let i = 0; i < n; i += 1) { const d = Array.from({ length: 52 }, (_, c) => c); for (let j = 0; j < 5; j += 1) { const k = j + Math.floor(Math.random() * (52 - j)); [d[j], d[k]] = [d[k], d[j]]; } const x = Uint8Array.from(d.slice(0, 5)); cl.push(v.classify(x, 0)); h.set(x, i * 5); let a = 0; let b = 0; for (const c of x) if (c < 26) a |= 1 << c; else b |= 1 << (c - 26); lo.push(a); hi.push(b); }
    const s = catches(v, { n, live: n, h, cl, lo, hi }, 2, (c, k, x) => v.keepFor(5, c, k, x, 0), 40);
    for (const x of [s.slice, s.slice2]) { const mean = x.reduce((z, y) => z + y, 0) / x.length; assert.ok(Math.abs(mean - 99.5) < 6, `the middle of all that comes is slice ${mean}, not 100`); }
  });

  test(`${game}: it keeps the cards that make both hands`, { skip }, () => {
    const kept = (t, k, stage = 1) => { const h = cards(t); const m = v.keepFor(stage, v.classify(h, 0), k, h, 0); return [...h].filter((c, i) => m >> i & 1).map((c) => R[c >> 2] + 'shdc'[c & 3]).join(' '); };
    const four = best.split(' ').slice(0, 4).join(' '); const three = best.split(' ').slice(0, 3).join(' ');
    assert.equal(kept(`${four} Ks`, 1), four); assert.equal(kept(`${three} Ks Kc`, 2), three); assert.equal(kept(`${three} Ks Kc`, 5), ''); assert.equal(kept(best, 0).split(' ').length, 5);
    const h = cards('3s 3h 4s 6c Ks'); assert.ok(!v.alike(h, 0b01101, 0b01110)); // the three of spades clashes with the four
    const e = cards('3s 3h 4d 6c Ks'); assert.ok(v.alike(e, 0b01101, 0b01110));
  });

  test(`${game}: sense before the draw`, { skip }, () => {
    const open = (t) => new Deal(v, 1, cards(t)).advance().options().find((o) => o.label === 'Raise').freq;
    const three = best.split(' ').slice(0, 3).join(' '); assert.ok(open(best) > 0.95); assert.ok(open(`${three} 8c Ks`) > 0.95); assert.ok(open(`${three} Ks Kc`) > 0.95); assert.ok(open('Js Qs Kh Kd 9s') < 0.2, String(open('Js Qs Kh Kd 9s')));
  });

  // Slices and products against counting hand by hand, on few hands, where slices hold one hand each.
  test(`${game}: the late solvers split the pot`, { skip }, () => {
    const n = 40; v.seed = 77; const side = () => { const h = new Uint8Array(n * 5); const o = { n, live: n, h, cl: new Uint16Array(n), lo: new Int32Array(n), hi: new Int32Array(n) }; for (let i = 0; i < n; i += 1) { v.lo = 0; v.hi = 0; for (let j = 0; j < 5; j += 1) h[i * 5 + j] = v.card(); o.cl[i] = v.classify(h, i * 5); } return o; };
    const a = side(); const b = side(); const keepOf = (c, k, h) => v.keepFor(5, c, k, h, 0); const sets = [catches(v, a, 0, keepOf), catches(v, b, 0, keepOf)]; // no cards noted as held, so nothing blocks
    const start = [0, 1].map((q) => { const p = new Float32Array(30 * n); POST.who.forEach((w, nd) => { if (w === q) for (let i = 0; i < n; i += 1) p[(nd * 3 + 1) * n + i] = 1; }); return p; }); // both check
    const cell = new Cell({ tree: POST, c: 5, f: 1, sets, start }); cell.worth(0, new Float32Array(n).fill(1)); const at = (1 * 3 + 1) * n;
    for (let i = 0; i < n; i += 1) { let z = 0; for (let j = 0; j < n; j += 1) z += 5 * v.wins(a.cl[i], b.cl[j]) / n; assert.ok(Math.abs(cell.u[at + i] - z) < 1e-4, `${i}: ${cell.u[at + i]} should be ${z}`); }
    // The best hand never folds the last bets, and an unbeaten one bets.
    const s = [a, b].map((x) => { const cl = x.cl.slice(); cl[0] = v.classify(cards(best), 0); return { n, live: n, str: Uint16Array.from(cl, (c) => v.strength[c]), str2: Uint16Array.from(cl, (c) => v.badugi[c]), lo: x.lo, hi: x.hi, wt: new Float64Array(n).fill(1 / n) }; });
    const p = solveRiver({ tree: POST, c: 5, sides: s, passes: 200 }); assert.ok(p[1][(1 * 3 + 2) * n] > 0.9, `bets the nuts ${p[1][(1 * 3 + 2) * n]}`); assert.ok(p[1][(2 * 3 + 0) * n] < 0.01);
  });

  test(`${game}: hands play through, are priced, and use each card once`, { skip }, async () => {
    let shown = 0; let solved = 0; let asked = 0; let thin = 0;
    for (let i = 0; i < 12; i += 1) {
      const d = new Deal(v, i & 1); d.deep = true; const on = async () => { for (d.advance(); d.due; d.advance()) { await d.lastDraw(); solved += Number(!!d.last); } }; await on();
      while (!d.over) { const o = d.options(); assert.ok(Math.abs(o.reduce((s, x) => s + x.freq, 0) - 1) < 0.01); const b = o.reduce((x, y) => (y.freq > x.freq ? y : x)); const g = d.grade(b.a, b.keep, 0.25, 20000); asked += 1; if (g.thin) { thin += 1; assert.equal(g.loss, 0); } else assert.ok(g.opts.every((x) => Number.isFinite(x.ev)), JSON.stringify(g.opts)); /* too rare a line is not graded */ assert.ok(g.loss >= 0); d.apply(b.a, b.keep); await on(); }
      const all = [...d.hands[0], ...d.hands[1], ...d.log.flatMap((e) => e.thrown ?? [])]; assert.equal(new Set(all).size, all.length);
      if (d.over.how === 'showdown') { shown += 1; const [x, y] = d.over.halves; assert.equal(d.over.won, (x + y) / 2 * d.s.c); }
    }
    assert.ok(thin <= asked * 0.1, `${thin} of ${asked} not graded`);
    assert.ok(shown > 0 && solved > 0, `${shown} showdowns, ${solved} last draws solved`);
  });
}
