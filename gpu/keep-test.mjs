/**
 * Can a solve of a late spot be saved and used for hands dealt later? The solve is made as the trainer makes it; the hands that then
 * attack and are attacked take their play from the saved hands most like them, not from the solve.
 *   node gpu/keep-test.mjs solves/web seven 6 secs seed hands x passes [saved,saved,...]
 * FROM=folder scores files made by gpu/keep.mjs instead, against a new solve of the same spots.
 * DEAL=1 with it: spots come from hands dealt out, so as often as in play; one with no file is counted and left out.
 * SETS=folder,folder,... holds more solves of the same spots: a name sum2 in the list plays from the first two put together, sum2near24 from the 24 hands most alike.
 * SPOTS=id,id,... scores just these spots, in that order. TURNS=20 stops after so many hands dealt.
 * Three-handed games: spots as they are dealt; FROM=an empty folder, FEWS=0,0 and 99999999 for the saved hands score just the live solve, in any game.
 * Prints bb/100 a seat given up in that round alone: stored, live (those hands learned in the solve), and with so many saved hands.
 */
import { mixed, beaten, beatenExact, open, spot } from './late.mjs';
import { riverFrom, turnFrom } from '../trainer/engine.js';
import { Turn } from '../trainer/turn.js';
import { card } from './card.mjs';
import { Kept, Match } from '../trainer/kept.js';
import { arrive, folder, joinSpots } from './keep.mjs';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

const [dir, game, st, secs, seed, size, list = '24000,8000,3000'] = process.argv.slice(2); const stage = Number(st); let x = Number(seed) * 7919 >>> 0;
Math.random = () => { x = (x + 0x6D2B79F5) >>> 0; let t = x; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const [L, passes] = size.split('x').map(Number); const [A, B, att] = (process.env.SCORERS ?? (stage === 6 ? '8000,5000,2500' : '5000,3000,1500')).split(',').map(Number);
const THREE = game.startsWith('three'); const v = await open(dir, game); v.seed = x; const here = new URL('.', import.meta.url).pathname.replace(/^\/(\w:)/, '$1'); const gpu = await card(`${here}card`);
const FROM = process.env.FROM; if (FROM) v.book = folder(v, FROM); const LIST = process.env.SPOTS?.split(',').map(Number); const ids = LIST ?? (FROM ? readdirSync(FROM).map((f) => Number(f.split('.')[0])).filter((id) => Math.floor(id / 2 ** 32) === stage) : []);
const FRESH = THREE || (FROM && !LIST && !readdirSync(FROM).length); // no files to go by: spots as they are dealt
// The hands that score are drawn apart from those solved: one spread() has a limited pool, and by the last bets nine in ten of its hands would be copies of solved ones.
const joined = (a, b) => Object.fromEntries(Object.keys(a).filter((k) => ArrayBuffer.isView(a[k])).map((k) => { const o = new a[k].constructor(a[k].length + b[k].length); o.set(a[k]); o.set(b[k], a[k].length); return [k, o]; }));
// How many times over hands are dealt to find enough that fit the bets: POOLS=6,60 for those solved and for those that score. Rare spots need many, or the few that fit are used again and again;
// those that learn to attack, those that pay and those that attack are each dealt apart for the same reason.
const [SOLVED, SCORED] = (process.env.POOLS ?? '6,60').split(',').map(Number); v.pools = SOLVED; const FEWS = (process.env.FEWS ?? "0,0").split(",").map(Number); v.patience = 1500; if (v.book) v.book.few = FEWS[0];
let dealMs = 0; const DEAL = FROM && !LIST && process.env.DEAL; let bare = 0; let turn = 0; const rows = []; const end = Date.now() + Number(secs) * 1000; let dealt = 0;
const SETS = (process.env.SETS ?? '').split(',').filter(Boolean); const TURNS = Number(process.env.TURNS ?? Infinity); const joint = (s, many, near) => { const k = new Kept(v, (id) => joinSpots(SETS.slice(0, many).map((f) => new Uint8Array(gunzipSync(readFileSync(`${f}/${id}.gz`)))))).at(s, stage); if (near) for (const m of k.sides) Object.assign(m, { near, best: new Float64Array(near), who: new Int32Array(near) }); return k; };
const save = () => process.env.OUT && writeFileSync(process.env.OUT, JSON.stringify({ stage, dealt, rows }));
while (Date.now() < end && turn < TURNS) {
  if (FROM && !DEAL && !FRESH && !ids.length) break; if (DEAL || FRESH) { x = (Number(seed) * 7919 + 104729 * turn) >>> 0; v.seed = x; turn += 1; } // the same spots whatever scores them
   const { d, dealt: k } = FROM && !DEAL && !FRESH ? { d: arrive(v, ids.splice(LIST ? 0 : Math.floor(Math.random() * ids.length), 1)[0]), dealt: 1 } : spot(v, stage, THREE); dealt += k; if (DEAL && !v.book.at(d.s, stage)) { bare += 1; continue; } const hands = [0, 1].map((q) => { const td = performance.now(); const one = d.spread(q, L); dealMs += performance.now() - td; v.pools = SCORED; v.patience = Infinity; v.book.few = FEWS[1]; const two = one && [A, B, att].map((n) => d.spread(q, n)); v.pools = SOLVED; v.patience = 1500; v.book.few = FEWS[0]; return two?.every(Boolean) && two.reduce((x, y) => joined(x, mixed(y, v.size)), mixed(one, v.size)); }); if (!hands[0] || !hands[1]) continue;
  let mass = 0; const p0 = L + A; for (let i = 0; i < att; i += 1) for (let j = 0; j < B; j += 1) mass += !(hands[0].lo[p0 + B + i] & hands[1].lo[p0 + j] || hands[0].hi[p0 + B + i] & hands[1].hi[p0 + j]); mass /= att * B;
  const from = stage === 6 ? riverFrom(v, d.s, hands, L) : turnFrom(v, d.s, hands, L, L + A + B); const row = { mass, of: {}, turn, id: Kept.id(d.s, stage), took: k }; const t = new Turn(gpu, { ...from, exact: true }); if (stage === 4) { t.some = 4096; }
  const score = async (src) => (stage === 6 ? beatenExact(v, from.tree, d.s.c, hands, src, L, A, B) : beaten(t, src, L, A, B, true));
  if (stage < 6) row.of.stored = await score(0); else { const was = [0, 1].map((q) => { const n = hands[q].cl.length; const o = new Float32Array(n * 30); from.tree.who.forEach((w, nd) => { if (w === q) for (let i = 0; i < n; i += 1) { v.probs(d.s, 6, nd, hands[q].cl[i]); for (let a = 0; a < 3; a += 1) o[(nd * 3 + a) * n + i] = v.p[a]; } }); return o; }); row.of.stored = await score(was); }
  const part = (q) => (stage === 4 ? [t.side[q].treg, t.side[q].tsum] : [t.side[q].dreg, t.side[q].dsum]); const was = stage < 6 ? [await t.read(part(0)[0]), await t.read(part(1)[0])] : null;
  const t0 = Date.now(); await t.solve(passes, 2); row.ms = Date.now() - t0; row.deal = dealMs; dealMs = 0;
  const live = stage === 6 ? [await t.lastPlay(0), await t.lastPlay(1)] : null; row.of.live = await score(live ?? 1);
  const own = [0, 1].map((q) => from.tree.who.flatMap((w, nd) => (w === q ? [nd] : []))); const W = stage === 4 ? 15 : stage === 5 ? 9 : 15; // numbers a hand
  const play = stage === 6 ? live.map((p, q) => { const n = hands[q].cl.length; const o = new Float32Array(n * 15); for (let i = 0; i < n; i += 1) own[q].forEach((nd, r) => { for (let a = 0; a < 3; a += 1) o[(i * 5 + r) * 3 + a] = p[q === undefined ? 0 : (nd * 3 + a) * n + i]; }); return o; }) : stage === 4 ? [await t.bets(0), await t.bets(1)] : [await t.draws(0), await t.draws(1)];
  // What each number of cards drawn is worth to each hand after each draw of the big blind, over how often that happens.
  const worths4 = []; const worth = !list.includes('even') ? null : stage === 5 ? [] : worths4; if (stage === 5 && worth) for (let q = 0; q < 2; q += 1) {
    const n = hands[q].cl.length; const o = new Float32Array(n * 9); const p = play[q]; const often = [0, 0, 0]; if (q) { for (let i = 0; i < L; i += 1) for (let k = 0; k < 3; k += 1) often[k] += play[0][i * 9 + k] / L; } else often[0] = 1;
    for (let g = 0; g < (q ? 3 : 1); g += 1) for (let k = 0; k < 3; k += 1) { const w = p.slice(); for (let i = 0; i < n; i += 1) for (let e = 0; e < 3; e += 1) w[i * 9 + g * 3 + e] = Number(e === k); gpu.queue.writeBuffer(t.side[q].dsum, 0, w); t.turn({ me: q, srcMe: 1, srcOpp: 1, act: Number(process.env.ACT ?? 1), iw: 0, ...(process.env.ACT === '0' ? {} : { count: true }) }); const lv = await t.read(t.side[q].lv, n * 4); for (let i = 0; i < n; i += 1) o[i * 9 + g * 3 + k] = lv[i] / Math.max(often[g], 0.02); }
    gpu.queue.writeBuffer(t.side[q].dsum, 0, p); worth.push(o); { let c = [0, 0, 0]; let z = [0, 0, 0]; let far = [0, 0, 0]; for (let i = 0; i < L; i += 1) for (let g = 0; g < (q ? 3 : 1); g += 1) { const e = o.subarray(i * 9 + g * 3, i * 9 + g * 3 + 3); const y = p.subarray(i * 9 + g * 3, i * 9 + g * 3 + 3); const top = Math.max(...e); const x = y[0] * (top - e[0]) + y[1] * (top - e[1]) + y[2] * (top - e[2]); c[g] += x; z[g] += 1; far[g] += x > 0.05; } console.log(`seat ${q}: own play below the best by`, c.map((y, g) => (z[g] ? `${(y / z[g]).toFixed(4)} bb (${(100 * far[g] / z[g]).toFixed(1)}% by over 0.05)` : '')).join(' '), 'often', often.map((y) => y.toFixed(2)).join(' ')); }
  }
  if (stage === 4 && list.includes('even')) {
    const { who, next } = from.tree; const reach = [0, 1].map((q) => { const m = new Float64Array(10); const r = new Float64Array(10); for (let h = 0; h < L; h += 1) { r.fill(0); r[0] = 1 / L; for (let nd = 0; nd < 10; nd += 1) { m[nd] += r[nd]; for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x >= 0) r[x] = who[nd] === q ? r[nd] * play[q][(h * 5 + own[q].indexOf(nd)) * 3 + a] : r[nd]; } } } return m; });
    for (let q = 0; q < 2; q += 1) { const n = hands[q].cl.length; const o = new Float32Array(n * 15); t.turn({ me: q, srcMe: 1, srcOpp: 1, act: 1, iw: 0, count: true }); const y = await t.read(t.one.out, n * 160); let c = 0; let z = 0; for (let i = 0; i < n; i += 1) own[q].forEach((nd, r) => { let top = -Infinity; let x = 0; for (let a = 0; a < 3; a += 1) { const w = o[(i * 5 + r) * 3 + a] = next[nd][a] === -99 ? -1e3 : y[i * 40 + nd * 4 + a] / Math.max(reach[1 - q][nd], 0.01); if (w > top) top = w; } for (let a = 0; a < 3; a += 1) if (next[nd][a] !== -99) x += play[q][(i * 5 + r) * 3 + a] * (top - o[(i * 5 + r) * 3 + a]); if (i < L && !r) { c += x; z += 1; } }); console.log(`seat ${q}: first choice below the best by ${(c / z).toFixed(4)} bb`); worths4.push(o); }
  }
  const t1 = Date.now(); let looks = 0;
  for (const name of list.split(',')) { const opt = Object.fromEntries([...name.matchAll(/([a-z]+)([\d.]+)/g)].map((y) => [y[1], Number(y[2])])); const keep = parseInt(name, 10) || 0;
    if (keep > L) continue; let off = 0; let cnt = 0; const both = opt.sum && joint(d.s, opt.sum, opt.near); const tl = performance.now(); const mine = play.map((p, q) => { const m = both ? both.sides[q] : FROM && name.startsWith('file') ? v.book.at(d.s, stage).sides[q] : new Match(v, stage, hands[q], keep, (i) => p.subarray(i * W, i * W + W), W, { ...opt, worth: opt.even ? (i) => worth[q].subarray(i * W, i * W + W) : null }); const o = p.slice(); for (let i = L; i < L + A + B + att; i += 1) { m.find(hands[q].cl[i], hands[q].lo[i], hands[q].hi[i]); if (opt.self) { for (let g = 0; g < W; g += 3) { let y = 0; for (let e = g; e < g + 3; e += 1) { const z = p[i * W + e] < opt.cut ? 0 : p[i * W + e]; o[i * W + e] = z; y += z; } for (let e = g; e < g + 3; e += 1) o[i * W + e] = y ? o[i * W + e] / y : p[i * W + e]; } } else if (FROM && stage === 5 && !q) o.set(m.out.subarray(0, 3), i * W); else o.set(m.out, i * W); for (let e = 0; e < (stage === 5 && !q ? 3 : W); e += 1) { off += Math.abs(o[i * W + e] - p[i * W + e]) / 2; } cnt += stage === 5 && !q ? 1 : W / 3; looks += 1; } return o; }); (row.diff ??= {})[name] = off / cnt; (row.us ??= {})[name] = 1000 * (performance.now() - tl) / 2 / (A + B + att);
    if (stage === 6) row.of[name] = await score(mine.map((o, q) => { const n = hands[q].cl.length; const p = live[q].slice(); for (let i = L; i < n; i += 1) own[q].forEach((nd, r) => { for (let a = 0; a < 3; a += 1) p[(nd * 3 + a) * n + i] = o[(i * 5 + r) * 3 + a]; }); return p; }));
    else { for (let q = 0; q < 2; q += 1) gpu.queue.writeBuffer(stage === 4 ? t.side[q].tsum : t.side[q].dsum, 0, mine[q]); row.of[name] = await score(1); }
  }
  if (was) { for (let q = 0; q < 2; q += 1) gpu.queue.writeBuffer(part(q)[1], 0, was[q]); row.of.now = await score(1); } else row.of.now = row.of.stored; // the stored play in this round alone, as the rows below it are; `stored` has all the rounds after it too
  row.look = (Date.now() - t1) / looks; t.free(); rows.push(row); save();
}
const P = 100 * rows.length / dealt; const Z = rows.reduce((z, r) => z + r.mass, 0); console.log(`${game} stage ${stage}, ${size}: ${rows.length} spots, ${P.toFixed(1)}% of hands; solve ${Math.round(rows.reduce((z, r) => z + r.ms, 0) / rows.length)} ms; look-up and scoring ${(1000 * rows.reduce((z, r) => z + r.look, 0) / rows.length).toFixed(0)} us a hand${DEAL ? `; ${bare} more had no file` : ''}`);
for (const name of ['stored', 'now', 'live', ...list.split(',').filter((n) => (parseInt(n, 10) || 0) <= L)]) { const f = (r) => 100 * (r.of[name][0] + r.of[name][1]) / 2 / 100; const a = rows.reduce((z, r) => z + f(r), 0) / Z; let e = 0; for (const r of rows) e += (f(r) - a * r.mass) ** 2; console.log(`  ${name.padEnd(18)} ${(P * a).toFixed(3)} +- ${(P * Math.sqrt(e) / Z).toFixed(3)}${rows[0].diff?.[name] === undefined ? '' : `   plays ${(100 * rows.reduce((z, r) => z + r.diff[name], 0) / rows.length).toFixed(1)}% differently`}`); }
save(); gpu.close();
