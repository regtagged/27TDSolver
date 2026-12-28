/**
 * Checks the ranked starting hands of gpu/hands.cu against code written apart from it: node scripts/verify/hands.mjs values | replay …
 *   values: which of two finished hands wins, for all of them, by the trainer's tables.
 *   replay <game> <out.raw> <keep> [seconds] [setting] [which of the eight hands, as 37]: hands played to the end here, by the cards KEEP=<keep> ./gpu/hands <game> <out.raw> says to keep, with the
 *           trainer's own cards for the showdown, first and last to draw: against one, and against two of whom one holds one of the best 10 to 40%.
 */
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Badugi } from '../../trainer/badugi.js';
import { Solve } from '../../trainer/engine.js';
import { split, unpack } from '../../trainer/pack.js';

const root = fileURLToPath(new URL('../..', import.meta.url)); const [what] = process.argv.slice(2);
const read = (game, file = `${root}solves/hands/${game}.raw`) => { const b = readFileSync(file); const [N, S, K] = new Int32Array(b.buffer.slice(b.byteOffset, b.byteOffset + 16)); let at = 16; const take = (Kind, n) => { const size = n * Kind.BYTES_PER_ELEMENT; const x = new Kind(b.buffer.slice(b.byteOffset + at, b.byteOffset + at + size)); at += size; return x; }; const d = { N, S, K, h: take(Uint8Array, N * S), n: take(Int32Array, N), v: take(Uint16Array, 2 * N), eq: [], keep: [] }; for (let k = 0; k < K; k += 1) { take(Float32Array, 4); d.eq.push(take(Float32Array, N)); d.keep.push(take(Uint8Array, 4 * N)); } return d; };
const solve = async (game) => (game === 'badugi' ? new Badugi(new Uint8Array(readFileSync(`${root}solves/badugi/early.bin`))) : game.startsWith('bad') ? split(`${root}solves/${game}`) : new Solve(...unpack(`${root}solves/${game === 'seven' || game === 'single' ? 'web' : game}`)));
if (what === 'values') for (const game of ['seven', 'ace-five', 'badugi', 'badeucey', 'badacey']) {
  if (!existsSync(`${root}solves/hands/${game}.raw`)) { console.log(`${game}: not there yet`); continue; }
  const d = read(game); const v = await solve(game);
  const h = new Uint8Array(d.S); const cls = Array.from({ length: d.N }, (_, i) => { h.set(d.h.subarray(i * d.S, i * d.S + d.S)); return v.classify(h, 0); }); let wrong = 0;
  // Each value here must go with one there, in the same order.
  for (const [side, t] of [[0, game === 'badugi' ? null : v.strength], [1, game === 'badugi' ? v.strength : v.badugi]]) { if (!t) continue; const m = new Map(); for (let i = 0; i < d.N; i += 1) { const a = d.v[2 * i + side]; const b = t[cls[i]]; if (!m.has(a)) m.set(a, b); else if (m.get(a) !== b) wrong += 1; } const o = [...m].sort((x, y) => x[0] - y[0]); for (let i = 1; i < o.length; i += 1) if (o[i][1] <= o[i - 1][1]) wrong += 1; }
  console.log(`${game}: ${d.N} hands, ${wrong} out of order`);
}
if (what === 'replay') {
  const [, game, file, keeps, time = '50'] = process.argv.slice(2); const d = read(game, file); const v = await solve(game); const { S, N } = d; const deck52 = Array.from({ length: 52 }, (_, c) => c);
  const T = Array.from({ length: 52 }, (_, n) => { const o = []; let x = 1; for (let k = 1; k <= 5; k += 1) { x = x * (n - k + 1) / k; o.push(x); } return o; }); const key = (h) => { let a = 0; for (let i = 0; i < S; i += 1) a += T[h[i]][i]; return a; };
  const perms = []; for (let a = 0; a < 4; a += 1) for (let b = 0; b < 4; b += 1) for (let c = 0; c < 4; c += 1) if (a !== b && a !== c && b !== c) perms.push([a, b, c, 6 - a - b - c]); const up = (x, y) => x - y;
  const order = [...d.eq[0].keys()].sort((a, b) => d.eq[0][b] + d.eq[1][b] - d.eq[0][a] - d.eq[1][a]); const RAW = d.n.reduce((a, x) => a + x, 0); const spot = new Map(); let z = 0; for (const i of order) { spot.set(key(d.h.subarray(i * S, i * S + S)), z / RAW); z += d.n[i]; }
  const where = (h) => { let least = Infinity; for (const p of perms) { const k = key(h.map((c) => (c & ~3) | p[c & 3]).sort(up)); if (k < least) least = k; } return spot.get(least); }; // the share of all hands that come before it
  // Two hands against each other, as the trainer compares them: 1, 1/2 or 0 for each half of the pot.
  const cls = (h) => v.classify(Uint8Array.from(h), 0); const halves = (h) => { const c = cls(h); return game === 'badugi' ? [v.strength[c]] : v.badugi ? [v.strength[c], v.badugi[c]] : [v.strength[c]]; };
  const pick = [0, .003, .02, .1, .25, .45, .7, .95].map((x) => order[Math.floor(x * (N - 1))]).filter((_, i) => !process.argv[8] || process.argv[8].includes(i)); let chi = 0; const deals = new Int32Array(readFileSync(file).buffer.slice(0, 16))[3];
  // Which setting, how many others, whether last to draw, what the one holds.
  const settings = [[0, 1, 0, 1], [1, 1, 1, 1], [7, 1, 1, .25], [16, 2, 0, .25], [17, 2, 2, .25]].filter((x) => !process.argv[7] || x[0] === Number(process.argv[7])); const each = Number(time) * 1000 / pick.length / settings.length;
  for (const [k, others, me, top] of settings) { const keep = readFileSync(`${keeps}${k >> 1}`); const say = `${me ? 'last' : 'first'}, ${others === 1 ? 'one' : 'two'}, best ${100 * top}%`;
    for (const i of pick) {
      const base = [...d.h.subarray(i * S, i * S + S)]; let sum = 0; let sq = 0; let n = 0; const end = Date.now() + each;
      while (Date.now() < end) for (let g = 0; g < 100; g += 1) {
        const p = perms[Math.floor(Math.random() * 24)]; const hero = base.map((c) => (c & ~3) | p[c & 3]).sort(up); const live = deck52.filter((c) => !hero.includes(c)); let at; const hands = [];
        for (;;) { for (let j = 0; j < live.length - 1; j += 1) { const x = j + Math.floor(Math.random() * (live.length - j)); [live[j], live[x]] = [live[x], live[j]]; } at = 0; let ok = true; for (let q = 0; q <= others && ok; q += 1) { if (q === me) { hands[q] = hero; continue; } hands[q] = live.slice(at, at + S).sort(up); at += S; if (q && q < others) { const x = where(hands[q]); ok = x >= .1 && x < .4; } else ok = top === 1 || where(hands[q]) < top; } if (ok) break; }
        const drew = [];
        for (let r = 0; r < (game === 'single' ? 1 : 3); r += 1) for (let q = 0; q <= others; q += 1) {
          const h = hands[q]; const seen = drew.filter((_, x) => x !== q); const least = seen.length ? Math.min(3, ...seen) : 0; const m = keep[(48 * q + 16 * r + 4 * (r ? Math.min(3, drew[q]) : 0) + least) * RAW + key(h)]; let count = 0;
          for (let j = 0; j < S; j += 1) if (!(m >> j & 1)) { count += 1; if (at === live.length) { const gone = new Set(hands.flat()); live.push(...deck52.filter((c) => !gone.has(c)).sort(() => Math.random() - .5)); } h[j] = live[at]; at += 1; } h.sort(up); drew[q] = count;
        }
        const val = hands.map(halves); let got = 0; for (let s = 0; s < val[0].length; s += 1) { const mine = val[me][s]; let same = 1; let lost = false; for (let q = 0; q <= others; q += 1) if (q !== me) { lost ||= val[q][s] < mine; same += val[q][s] === mine; } if (!lost) got += 1 / same / val[0].length; } sum += got; sq += got * got; n += 1;
      }
      const p = sum / n; const s2 = sq / n - p * p; const se = Math.sqrt(s2 / n + s2 / deals); const e = (p - d.eq[k][i]) / se; chi += e * e; console.log(`${say}: ${base.map((c) => (v.NC && ['seven', 'single', 'badeucey'].includes(game) ? '23456789TJQKA' : 'A23456789TJQK')[c >> 2] + 'shdc'[c & 3]).join(' ')}: ${(100 * d.eq[k][i]).toFixed(2)}% there, ${(100 * p).toFixed(2)}% here (${n} deals), ${e.toFixed(1)} errors apart`);
    } }
  console.log(`${game}: sum of squares ${chi.toFixed(1)} for ${settings.length * pick.length} (about ${settings.length * pick.length} if they agree)`);
}
