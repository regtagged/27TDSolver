/**
 * What the trainer's late rounds give up on real cards, for every game, solved just as the trainer solves them.
 * Runs on a computer with an NVIDIA card (gpu/card.mjs):
 *   node gpu/late.mjs solves/web seven 4 seconds [seed] [setting ...]
 * game: seven, ace-five, badeucey, badacey, badugi, three-seven or three-badugi. stage: 4 the bets after the second draw and all after, 5 the last draw, 6 the last bets.
 * setting: hands x passes, 24000x60 say; 24000x60e5 counts hand against hand every fifth pass (from stage 4 only if asked for), against all of the other side or, 24000x60e15s2048, about 2,048 of its hands in each cell (r20: each sample a fifth of what is kept; k5p2: betting lines under 5 in 1,000 only every second pass). Spots come from self-play. The attacker knows every card it has held: it picks its play by
 * what that wins against one sample of the other side and is paid against another, so the figures are floors.
 */
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Deal, Solve, riverFrom, turnFrom } from '../trainer/engine.js';
import { Badugi } from '../trainer/badugi.js';
import { Deal3, Three } from '../trainer/three.js';
import { split, unpack } from '../trainer/pack.js';
import { Turn } from '../trainer/turn.js';
import { solveRiver } from '../trainer/river.js';
import { card } from './card.mjs';

export async function open(dir, game) {
  const file = (n) => new Uint8Array(readFileSync(`${dir}/${n}`)); let v; const three = game.startsWith('three');
  if (game === 'seven' || game === 'ace-five') return new Solve(...unpack(dir));
  if (game === 'badeucey' || game === 'badacey') return split(dir);
  const load = (g) => { for (const k of v.games.keys()) { if (v.games.size < 4) break; v.games.delete(k); } return file(`g${String(g).padStart(three ? 3 : 2, '0')}.bin`); };
  v = three ? new Three[game.slice(6)](JSON.parse(readFileSync(`${dir}/tree.json`)), file('early.bin'), load) : new Badugi(file('early.bin'), load); return v;
}
/** Deals until a round begins with two in. Returns the hand and how many deals it took. */
export function spot(v, stage, three = false) {
  for (let dealt = 1; ; dealt += 1) {
    const d = three ? new Deal3(v, (Math.random() * 3) | 0) : new Deal(v, (Math.random() * 2) | 0);
    while (!d.over) { d.advance(); if (d.over || d.s.stage >= stage) break; const o = d.options(); let u = Math.random(); let p = o[0]; for (const x of o) { if (!(x.freq > 0)) continue; p = x; u -= x.freq; if (u < 0) break; } d.apply(p.a, p.keep); }
    const x = three ? d.inner : d; if (d.over || !x || x.left || x.s.stage !== stage) continue; x.s = { ...x.s, node: 0, bb: 0 }; x.path = x.path.filter((p) => p.s.stage < stage); return { d: x, dealt }; // with the button the big blind has moved already: that is not yet part of what is solved
  }
}
/** The same hands in another order, so that any part of them is a fair sample. */
export function mixed(x, z) { const n = x.cl.length; const to = Uint32Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i -= 1) { const j = Math.floor(Math.random() * (i + 1)); [to[i], to[j]] = [to[j], to[i]]; } const h = new Uint8Array(n * z); to.forEach((j, i) => { for (let q = 0; q < z; q += 1) h[i * z + q] = x.h[j * z + q]; }); return { h, cl: Uint16Array.from(to, (j) => x.cl[j]), lo: Int32Array.from(to, (j) => x.lo[j]), hi: Int32Array.from(to, (j) => x.hi[j]) }; }
/**
 * The same as beaten() for the last bets, but with every pair of hands dealt out: only opponents who share no card count, and no shortcut
 * of the solver's is used. p: both seats' play as Turn.lastPlay() gives it. Judged on hands L to L + A, paid on the next B, for the hands after those.
 */
export function beatenExact(v, tree, c, hands, p, L, A, B) {
  const { who, next, foldPay, linePay } = tree; const ORD = []; { const go = (nd) => { ORD.push(nd); for (const x of next[nd]) if (x >= 0) go(x); }; go(0); } const ends = []; for (const nd of ORD) for (let a = 0; a < 3; a += 1) if (next[nd][a] < 0 && next[nd][a] !== -99) ends.push([nd, a]); const E = ends.length; const got = [];
  for (let me = 0; me < 2; me += 1) {
    const mine = hands[me]; const his = hands[1 - me]; const n = mine.cl.length; const m = his.cl.length; const reach = new Float32Array((A + B) * E); const r = new Float64Array(10);
    for (let j = 0; j < A + B; j += 1) { r[0] = 1; for (const nd of ORD) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === -99) continue; const y = who[nd] === me ? r[nd] : r[nd] * p[1 - me][(nd * 3 + a) * m + L + j]; if (x >= 0) r[x] = y; else reach[j * E + ends.findIndex((e) => e[0] === nd && e[1] === a)] = y; } }
    const line = ends.map(([nd, a]) => next[nd][a] !== -1); const pay = ends.map(([nd, a]) => (next[nd][a] === -1 ? (who[nd] === me ? -1 : 1) * (c + 2 * foldPay[nd]) : c + 2 * linePay[-next[nd][a] - 2])); const st = Int32Array.from(his.cl, (x) => v.strength[x]); const st2 = v.badugi && Int32Array.from(his.cl, (x) => v.badugi[x]); let z = 0;
    for (let i = L + A + B; i < n; i += 1) {
      const lo = mine.lo[i]; const hi = mine.hi[i]; const s0 = v.strength[mine.cl[i]]; const s2 = v.badugi?.[mine.cl[i]];
      const side = (from, to) => { const all = new Float64Array(E); const net = new Float64Array(E); for (let j = from; j < to; j += 1) { if (his.lo[L + j] & lo || his.hi[L + j] & hi) continue; const g = st[L + j] - s0; const w = st2 ? (Math.sign(g) + Math.sign(st2[L + j] - s2)) / 2 : Math.sign(g); for (let e = 0, q = j * E; e < E; e += 1, q += 1) { all[e] += reach[q]; net[e] += w * reach[q]; } } return ends.map((_, e) => pay[e] * (line[e] ? net[e] : all[e]) / (to - from)); };
      const one = side(0, A); const two = side(A, A + B); const best = new Float64Array(10); const paid = new Float64Array(10); const own = new Float64Array(10);
      for (let k = ORD.length - 1; k >= 0; k -= 1) { const nd = ORD[k]; let top = -1; const x = [0, 0, 0]; const y = [0, 0, 0]; const u = [0, 0, 0]; for (let a = 0; a < 3; a += 1) { const t = next[nd][a]; if (t === -99) continue; const e = t >= 0 ? -1 : ends.findIndex((q) => q[0] === nd && q[1] === a); x[a] = t >= 0 ? best[t] : one[e]; y[a] = t >= 0 ? paid[t] : two[e]; u[a] = t >= 0 ? own[t] : two[e]; if (top < 0 || x[a] > x[top]) top = a; }
        if (who[nd] === me) { best[nd] = x[top]; paid[nd] = y[top]; own[nd] = [0, 1, 2].reduce((q, a) => q + u[a] * (next[nd][a] === -99 ? 0 : p[me][(nd * 3 + a) * n + i]), 0); } else { best[nd] = x[0] + x[1] + x[2]; paid[nd] = y[0] + y[1] + y[2]; own[nd] = u[0] + u[1] + u[2]; } }
      z += (paid[0] - own[0]) / (n - L - A - B);
    }
    got.push(z);
  }
  return got;
}
/** What each hand of `me` wins from here on. */
async function root(t, me) { const n = t.n[me]; if (t.only) { const x = await t.read(t.one.v, n * 4); return Float32Array.from(t.lay[me].maps[0], (j) => x[j]); } if (t.whole) { const x = await t.read(t.one.out, n * 160); return Float32Array.from({ length: n }, (_, i) => x[i * 40 + 3]); } return t.read(t.side[me].lv, n * 4); }
/** What the best reply to the play in `src` (0: where it stands, 1: the average) wins over that play, for each seat, for the last hands. */
export async function beaten(t, src, L, A, B, count) {
  const got = []; const { dev } = t;
  for (let me = 0; me < 2; me += 1) {
    const n = t.n[me]; const hi = L + A + B; const mine = [t.side[me].reg, t.side[me].dreg, ...(t.whole ? [t.side[me].treg] : [])]; const was = src ? null : await Promise.all(mine.map((b) => t.read(b)));
    t.turn({ me, srcMe: src, srcOpp: src, act: 0, lo: L + A, hi, count }); const own = await root(t, me); t.turn({ me, srcMe: src, srcOpp: src, act: 2, lo: L, hi: L + A, count }); t.turn({ me, srcMe: 0, srcOpp: src, act: 0, lo: L + A, hi, count }); const best = await root(t, me);
    let z = 0; for (let i = hi; i < n; i += 1) z += (best[i] - own[i]) / (n - hi); got.push(z); if (was) mine.forEach((b, i) => dev.queue.writeBuffer(b, 0, was[i])); await dev.queue.onSubmittedWorkDone(); t.tidy();
  }
  return got;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === 'sum') { // node gpu/late.mjs sum name file ...: the rows of several runs together
    const all = process.argv.slice(4).flatMap((f) => { const m = /^rows (.*)$/m.exec(readFileSync(f, 'utf8')); return m ? [JSON.parse(m[1])] : []; }); report(process.argv[3], all.flatMap((y) => y.rows), all.reduce((z, y) => z + y.dealt, 0)); process.exit(0);
  }
  const [dir, game, st, secs, seed = '1', ...rest] = process.argv.slice(2); const stage = Number(st); const three = game.startsWith('three'); let x = Number(seed) * 7919 >>> 0;
  Math.random = () => { x = (x + 0x6D2B79F5) >>> 0; let t = x; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const SCORERS = (process.env.SCORERS ?? '12000,6000,3000').split(',').map(Number); // hands to learn to beat it with, to test that against and to test it: fewer where the card is small
  const settings = [...(process.env.REF ? [process.env.REF] : []), ...(rest.length ? rest : ['24000x60'])].map((y) => { const m = /^(js)?(\d+)x(\d+)(?:e(\d+))?(?:s(\d+))?(?:r(\d+))?(?:k(\d+)p(\d+))?$/.exec(y); return { name: y, js: !!m[1], L: Number(m[2]), passes: Number(m[3]), every: m[4] === undefined ? null : Number(m[4]), some: Number(m[5] ?? 0), rate: Number(m[6] ?? 20) / 100, few: Number(m[7] ?? 0) / 1000, wait: Number(m[8] ?? 2) }; }); const L = Math.max(...settings.map((y) => y.L)); const A = SCORERS[0]; const B = SCORERS[1]; const att = SCORERS[2]; const here = fileURLToPath(new URL('.', import.meta.url));
  const v = await open(dir, game); v.seed = x; const gpu = await card(existsSync(`${here}card`) || existsSync(`${here}card.exe`) ? `${here}card` : './card'); const rows = []; let dealt = 0; process.on('SIGTERM', () => { console.log(`rows ${JSON.stringify({ dealt, rows })}`); process.exit(0); }); const end = Date.now() + Number(secs) * 1000;
  while (Date.now() < end) {
    const t0 = Date.now(); const { d, dealt: k } = spot(v, stage, three); dealt += k; const hands = [0, 1].map((q) => { const all = d.spread(q, L + A + B + att); return all && mixed(all, v.size); }); if (!hands[0] || !hands[1]) { rows.push(null); continue; }
    let mass = 0; const p0 = L + A; for (let i = 0; i < att; i += 1) for (let j = 0; j < B; j += 1) mass += !(hands[0].lo[p0 + B + i] & hands[1].lo[p0 + j] || hands[0].hi[p0 + B + i] & hands[1].hi[p0 + j]); mass /= att * B;
    const from = stage === 6 ? riverFrom(v, d.s, hands, L) : turnFrom(v, d.s, hands, L, L + A + B); const row = { mass, c: d.s.c, pre: d.s.pre, prep: Date.now() - t0, of: {}, ms: {} };
    { const t = new Turn(gpu, { ...from, exact: true }); row.of.stored = await beaten(t, 0, L, A, B, true); t.free(); }
    let later = null; // REF=setting, at stage 4: the last draw and last bets of a long solve, to score the bets before them alone, as the trainer solves the rest anew
    for (const y of settings) {
      const t = new Turn(gpu, { ...from, exact: true }); if (stage === 4) t.every = 0; const t1 = Date.now(); t.live = y.L; t.few = y.few; t.wait = y.wait; if (y.every !== null) t.every = y.every; if (y.some) { t.some = y.some; t.rate = y.rate; }
      if (y.js) { const p = solveRiver({ tree: from.tree, c: d.s.c, passes: y.passes, sides: hands.map((h) => ({ n: h.cl.length, live: y.L, str: Uint16Array.from(h.cl, (c) => v.strength[c]), ...(v.badugi ? { str2: Uint16Array.from(h.cl, (c) => v.badugi[c]) } : {}), lo: h.lo, hi: h.hi, wt: new Float64Array(h.cl.length).fill(1 / y.L) })) }); row.ms[y.name] = Date.now() - t1; for (const q of [0, 1]) { const n = hands[q].cl.length; const o = new Float32Array(n * 15); const to = t.lay[q].maps[0]; from.tree.who.forEach((w, nd) => { if (w === q) for (let j = 0; j < n; j += 1) for (let a = 0; a < 3; a += 1) o[(to[j] * 5 + t.sh.row[nd]) * 3 + a] = p[q][(nd * 3 + a) * n + j]; }); gpu.queue.writeBuffer(t.side[q].sum, 0, o); } } else { await t.solve(y.passes, 2); row.ms[y.name] = Date.now() - t1; }
      if (stage !== 4) row.of[y.name] = await beaten(t, 1, L, A, B); else { row.ms[`${y.name} exact`] = row.ms[y.name]; } if (stage === 6) { row.ms[`${y.name} exact`] = 0; row.of[`${y.name} exact`] = await beaten(t, 1, L, A, B, true); row.ms[`${y.name} dealt`] = 0; row.of[`${y.name} dealt`] = beatenExact(v, from.tree, d.s.c, hands, [await t.lastPlay(0), await t.lastPlay(1)], L, A, B); } if (stage === 5 || stage === 4 && !later) { row.ms[`${y.name} exact`] ??= 0; row.of[`${y.name} exact`] = await beaten(t, 1, L, A, B, true); }
      if (stage === 4 && process.env.REF) { const parts = [0, 1].flatMap((q) => [t.side[q].dsum, t.side[q].sum]); if (!later) later = await Promise.all(parts.map((b) => t.read(b))); else { parts.forEach((b, i) => gpu.queue.writeBuffer(b, 0, later[i])); row.ms[`${y.name} bets`] = row.ms[y.name]; row.of[`${y.name} bets`] = await beaten(t, 1, L, A, B, true); } } t.free();
    }
    rows.push(row);
  }
  report(`${game} stage ${stage}`, rows, dealt); console.log(`rows ${JSON.stringify({ dealt, rows })}`); gpu.close();
}
function report(what, rows, dealt) {
  { const ok = rows.filter(Boolean); if (!ok.length) { console.log(`${what}: no spots`); return; } const Z = ok.reduce((z, y) => z + y.mass, 0); const P = Number(process.env.GETS) || 100 * rows.length / dealt; /* a few spots say little about how often a hand gets there */ console.log(`${what}: ${ok.length} spots (${rows.length - ok.length} too rare to solve), ${P.toFixed(1)}% of hands get there; ${(ok.reduce((z, y) => z + y.prep, 0) / ok.length / 1000).toFixed(1)} s to set one up. bb/100 a seat given up:`);
    const line = (name, f) => { let a = 0; let e = 0; for (const y of ok) a += f(y) / Z; for (const y of ok) e += (f(y) - a * y.mass) ** 2; return `${(P * a).toFixed(3)} +- ${(P * Math.sqrt(e) / Z).toFixed(3)}`; };
    for (const name of Object.keys(ok[0].of)) console.log(`  ${name.padEnd(17)} ${line(name, (y) => (y.of[name][0] + y.of[name][1]) / 2)}   big blind ${line(name, (y) => y.of[name][0])}, button ${line(name, (y) => y.of[name][1])}${ok[0].ms[name] ? `   ${Math.round(ok.reduce((z, y) => z + y.ms[name], 0) / ok.length)} ms` : ''}`);
  }
}
