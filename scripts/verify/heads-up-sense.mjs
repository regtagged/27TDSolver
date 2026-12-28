/**
 * Does the heads-up 2-7 solve, or A-5's, make sense, hand by hand?   node scripts/verify/heads-up-sense.mjs [hands in thousands] [solves/web] [ace]
 * 1. What each seat gives up before and at the first draw against the solve's own real-card worths. 2. Strong hands folded
 * and junk raised, over self-play. 3. How the common lines are played, by the kind of hand.
 */
import { POST, Solve } from '../../trainer/engine.js';
import { unpack } from '../../trainer/pack.js';

const ACE = process.argv[4] === 'ace'; const v = new Solve(...unpack(process.argv[3] ?? 'solves/web')); const { NC } = v; const N = 1000 * Number(process.argv[2] ?? 300); const LINES = [];
const RANK = ACE ? 'A23456789TJQK' : '23456789TJQKA'; // rank 0 is the ace in A-5
const say = (h) => [...h].map((c) => RANK[c >> 2]).reverse().join('');
const PRE = { who: [1, 0, 0, 1, 0, 1, 0, 1], next: [[-1, 1, 2], [-99, -2, 5], [-1, -3, 3], [-1, -4, 4], [-1, -5, -99]] };
const name = ['button first in', '', 'big blind facing a raise', 'button facing a 3-bet', 'big blind facing a cap'];
const kind = (h, cls) => { if (ACE) { const a = [...h].map((c) => c >> 2); const u = new Set(a); const top = Math.max(...a); return u.size === 5 ? `${'A23456789TJQK'[top]} low` : 'pair or worse'; } const r = [...h].map((c) => c >> 2); const u = new Set(r); const made = u.size === 5 && !([...h].every((c) => (c & 3) === (h[0] & 3))) && !(r[4] - r[0] === 4); return made && r[4] <= 11 ? `${RANK[r[4]]} low` : made ? 'A low' : 'pair or worse'; };

// 1 and 2, over random deals weighed by the chance of getting to each choice
const lost = {}; const n = {}; const worst = []; const freq = {}; const wrong = {};
const deal = (h) => { v.lo = 0; v.hi = 0; for (let i = 0; i < 5; i += 1) h[i] = v.card(); return v.classify(h, 0); };
const note = (key, p, ev, m, w, h) => { let top = -Infinity; let own = 0; let b = 0; for (let a = 0; a < p.length; a += 1) if (m >> a & 1) { if (ev[a] > top) { top = ev[a]; b = a; } own += p[a] * ev[a]; } const l = top - own; lost[key] = (lost[key] ?? 0) + w * l; n[key] = (n[key] ?? 0) + w; freq[key] ??= [0, 0, 0, 0, 0, 0]; p.forEach((x, a) => { freq[key][a] += w * x; }); if (l > 0.1) worst.push([w * l, key, say(h), p.map((x) => x.toFixed(2)).join(' '), ev.map((x, a) => (m >> a & 1 ? x.toFixed(2) : '-')).join(' '), b]); };
const h = new Uint8Array(5); const at = (s, stage, node, cls, k) => { v.probs(s, stage, node, cls); const p = [...v.p].slice(0, k); const row = v.first(s, stage, node); return [p, p.map((_, a) => v.worth[(row + a) * NC + v.rank[cls]] / 500), v.legal(stage, node)]; };
const s0 = { pre: 0, c: 0 }; const open = [0, 0]; // how often each side arrives, for weighing
const reach = Array.from({ length: 5 }, () => 0);
for (let i = 0; i < N; i += 1) {
  const cls = deal(h); const w = {}; let [p, e, m] = at(s0, 0, 0, cls, 3); note('0', p, e, m, 1, h); reach[0] += p[2]; w.open = p[2];
  [p, e, m] = at(s0, 0, 2, cls, 3); note('2', p, e, m, 1, h); reach[1] += p[1]; reach[2] += p[2]; w.call = p[1]; w.three = p[2];
  [p, e, m] = at(s0, 0, 3, cls, 3); note('3', p, e, m, w.open, h); w.call3 = w.open * p[1]; w.four = w.open * p[2]; reach[3] += w.four; reach[4] += w.call3;
  [p, e, m] = at(s0, 0, 4, cls, 3); note('4', p, e, m, w.three, h); w.call4 = w.three * p[1];
  for (const [pre, bb, btn] of [[0, w.call, w.open], [1, w.three, w.call3], [2, w.call4, w.four]]) { const s = { pre, c: pre + 2 }; [p, e, m] = at(s, 1, 0, cls, 6); note(`big blind draws, ${pre + 2} bets`, p, e, m, bb, h); [p, e, m] = at(s, 1, 3, cls, 6); note(`button draws after 2, ${pre + 2} bets`, p, e, m, btn, h); }
}
const f = reach.map((x) => x / N); const often = { 0: 1, 2: f[0], 3: f[0] * f[2], 4: f[2] * f[3] };
console.log('Before the draw: how often it folds, calls, raises, and what its plays give up by its own real-card worths');
for (const k of ['0', '2', '3', '4']) console.log(`  ${name[k].padEnd(26)} ${freq[k].slice(0, 3).map((x) => `${(100 * x / n[k]).toFixed(1)}%`.padStart(6)).join(' ')}   ${(lost[k] / n[k]).toFixed(5)} bb each, ${(100 * often[k] * lost[k] / n[k]).toFixed(3)} bb/100`);
for (const k of Object.keys(n).filter((x) => x.includes('draws'))) console.log(`  ${k.padEnd(30)} draws 0-5: ${freq[k].map((x) => `${(100 * x / n[k]).toFixed(1)}%`).join(' ')}   ${(lost[k] / n[k]).toFixed(5)} bb each`);
worst.sort((a, b) => b[0] - a[0]); console.log(`  hands giving up over 0.1 bb: ${worst.length} in all; the costliest:`); const shown = new Set(); for (const [x, key, hand, p, e] of worst) { if (shown.has(key + hand)) continue; shown.add(key + hand); if (shown.size > 8) break; console.log(`    ${(name[key] ?? key).padEnd(30)} ${hand}  plays ${p}   worth ${e}   costs ${(100 * x / N).toFixed(4)} bb/100`); }

// 3: self-play from the first betting round after a draw on, in the common games
const table = new Map(); const add = (line, k, a, w = 1) => { const x = table.get(line) ?? new Map(); table.set(line, x); const y = x.get(k) ?? [0, 0, 0]; x.set(k, y); y[a] += w; }; let folds = 0; let strong = 0; const odd = new Map();
const games = new Set(); const t0 = Date.now(); let hands = 0;
while (Date.now() - t0 < 12000) {
  hands += 1; v.lo = 0; v.hi = 0; const H = [new Uint8Array(5), new Uint8Array(5)]; for (const x of H) for (let i = 0; i < 5; i += 1) x[i] = v.card(); const c = H.map((x) => v.classify(x, 0)); const s = { pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0 }; let nd = 0; let over = false; let line = '';
  for (let st = 0; st < 7 && !over; st += 1) {
    if (st & 1) { const d = []; for (let q = 0; q < 2; q += 1) { v.probs(s, st, q ? 1 + d[0] : 0, c[q]); d[q] = v.pick(6); if (d[q]) c[q] = v.redraw(H[q], 0, v.keepFor(st, c[q], d[q], H[q], 0), c[q]); } Solve.setDraws(s, st >> 1, ...d); line = `${st === 1 ? '1st' : st === 3 ? '2nd' : 'last'} draw: big blind ${d[0]}, button ${d[1]}`; if (st === 1 && !games.has(v.game(s))) { if (games.size >= 14) { over = true; break; } games.add(v.game(s)); } continue; }
    nd = 0; for (;;) { const q = st ? POST.who[nd] : PRE.who[nd]; v.probs(s, st, nd, c[q]); const a = v.pick(3);
      if (st) { const facing = nd >= 2; const k = kind(H[q], c[q]); if (nd === 0) add(`${line}. Big blind first to act (check, bet)`, k, a - 1); if (nd === 1) add(`${line}. Button checked to (check, bet)`, k, a - 1); if (nd === 2) add(`${line}. Button facing a bet (fold, call, raise)`, k, a);
        if (facing && v.strength[c[q]] < 18) { strong += 1; if (a === 0) { folds += 1; const id = `${say(H[q])} at stage ${st}, node ${nd}, ${line}`; odd.set(id, (odd.get(id) ?? 0) + 1); } } }
      const x = (st ? POST.next[nd] : PRE.next[nd] ?? [-1, -5, -99])[a]; if (x === -1) { over = true; break; } if (x < 0) { Solve.endRound(s, st, -x - 2); break; } nd = x; }
  }
}
console.log(`\nSelf-play, ${hands} hands. The 18 best hands facing a bet: ${strong}, folded ${folds} times`); for (const [k, x] of [...odd].sort((a, b) => b[1] - a[1]).slice(0, 8)) console.log(`    ${x}x ${k}`);
const size = (x) => [...x.values()].reduce((p, y) => p + y[0] + y[1] + y[2], 0); const order = ['5 low', '6 low', '7 low', '8 low', '9 low', 'T low', 'J low', 'Q low', 'K low', 'A low', 'pair or worse'];
for (const want of ['1st', '2nd', 'last']) for (const [l, x] of [...table].filter(([k]) => k.startsWith(want)).sort((a, b) => size(b[1]) - size(a[1])).slice(0, 5)) { console.log(`  ${l}, ${size(x)} times`); console.log(`    ${order.filter((k) => x.has(k)).map((k) => { const y = x.get(k); const z = y[0] + y[1] + y[2]; return `${k} ${(l.includes('facing') ? y : y.slice(0, 2)).map((q) => (100 * q / z).toFixed(0)).join('/')} (${z})`; }).join('  ')}`); }
