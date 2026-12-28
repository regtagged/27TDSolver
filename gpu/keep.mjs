/**
 * Solves late spots of heads-up 2-7 or A-5 in full beforehand, and saves them for the trainer (trainer/kept.js).
 *   node gpu/keep.mjs solves/web out 4 solves/late-spots.json 0 12 [hands kept a side]     the first 12 spots of the round in solves/late-spots.json, commonest first (counted over 27 million hands of the solve against itself)
 * POOLS=400: hands are dealt up to so many times over (50,000 each) to find enough different ones that fit the bets. With 6 most rare spots were solved from the same few
 * hands used again and again, and gave up far more. BOOK=folder takes the rounds before from there and not from the folder being made.
 * GAME=ace-five solves that game's; gpu/late-spots.mjs lists its spots.
 * SHARD=1/3 does every third of them, so several can run at once. It can be stopped at any time and started again.
 * Do the rounds in order: who still holds what at the last draw goes by the bets saved before it. Spots that are there already are left alone.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { beatenExact, mixed, open } from './late.mjs';
import { Deal, POST, Solve, riverFrom, start, turnFrom } from '../trainer/engine.js';
import { Kept, slots, writeSpot } from '../trainer/kept.js';
import { Turn } from '../trainer/turn.js';
import { card } from './card.mjs';

const NO = -99; export const PRE = { who: [1, 0, 0, 1, 0], next: [[-1, 1, 2], [NO, -2, 5], [-1, -3, 3], [-1, -4, 4], [-1, -5, NO]] };
// Hands a side, passes. After the second draw 12,000 is what fits a card of 8 GB with every pair of hands counted.
const SIZE = { 4: [Number(process.env.L4 ?? 12000), 120], 5: [24000, 150], 6: [40000, 150] };

/** The choices that lead to each way of ending a betting round: [node, action]. */
const lines = (tree) => { const o = []; const go = (nd, way) => tree.next[nd].forEach((x, a) => { if (x === NO || x === -1) return; const w = [...way, [nd, a]]; if (x < 0) o[-x - 2] = w; else if (tree.next[x]) go(x, w); }); go(0, []); return o; };
const FIRST = lines(PRE); const LATER = lines(POST);

/** A hand that has come to a spot, known only by what both sides did. */
export function arrive(v, id) {
  const stage = Math.floor(id / 2 ** 32); let k = id % 2 ** 32; let d3 = 0; let r2 = 0; if (stage > 5) { d3 = k % 9; k = Math.floor(k / 9); } if (stage > 4) { r2 = k % 9; k = Math.floor(k / 9); } const d2 = k % 16; k = Math.floor(k / 16); const r1 = k % 9; k = Math.floor(k / 9); const d1 = k % 25; const pre = Math.floor(k / 25);
  const d = Object.create(Deal.prototype); const s = start(); d.v = v; d.s = s; d.path = [];
  const bets = (tree, way, st) => { s.stage = st; for (const [nd, a] of way) { d.path.push({ s: { ...s, node: nd }, seat: tree.who[nd], a }); } const [nd, a] = way.at(-1); s.node = 0; Solve.endRound(s, st, -tree.next[nd][a] - 2); s.stage = st + 1; };
  const draw = (n, bb, btn) => { const st = 2 * n + 1; s.stage = st; d.path.push({ s: { ...s, node: 0, bb: 0 }, seat: 0, a: bb }, { s: { ...s, node: 1 + bb, bb }, seat: 1, a: btn }); Solve.setDraws(s, n, bb, btn); s.stage = st + 1; s.node = 0; s.bb = 0; };
  bets(PRE, FIRST[pre + 1], 0); draw(0, Math.floor(d1 / 5), d1 % 5); bets(POST, LATER[r1], 2); draw(1, d2 >> 2, d2 & 3); if (stage > 4) bets(POST, LATER[r2], 4); if (stage > 5) draw(2, Math.floor(d3 / 3), d3 % 3);
  s.stage = stage; if (Kept.id(s, stage) !== id) throw new Error(`the way to ${id} leads to ${Kept.id(s, stage)}`); return d;
}

/** What each choice in the last bets wins every hand of the first `n` against `m` of the other side who share no card with it. */
function lastWorth(v, c, hands, p, n, m) {
  return [0, 1].map((me) => {
    const mine = hands[me]; const his = hands[1 - me]; const N = his.cl.length; const out = new Float32Array(n * 15); const own = POST.who.flatMap((w, nd) => (w === me ? [nd] : [])); const r = new Float64Array(10); const val = new Float64Array(10); const ends = []; const E = [];
    POST.next.forEach((x, nd) => x.forEach((y, a) => { if (y < 0 && y !== NO) { E[nd * 3 + a] = ends.length; ends.push([nd, a, y === -1 ? (POST.who[nd] === me ? -1 : 1) * (c + 2 * POST.foldPay[nd]) : c + 2 * POST.linePay[-y - 2], y === -1]); } })); const K = ends.length;
    const at = new Float32Array(m * K); const came = new Float32Array(m * 10); for (let j = 0; j < m; j += 1) { r.fill(0); r[0] = 1; for (let nd = 0; nd < 10; nd += 1) { came[j * 10 + nd] = r[nd]; for (let a = 0; a < 3; a += 1) { const y = POST.next[nd][a]; if (y === NO) continue; const z = POST.who[nd] === me ? r[nd] : r[nd] * p[1 - me][(nd * 3 + a) * N + j]; if (y >= 0) r[y] = z; else at[j * K + E[nd * 3 + a]] = z; } } }
    const st = Int32Array.from(his.cl.subarray(0, m), (x) => v.strength[x]); const e = new Float64Array(K); const met = new Float64Array(10); const n0 = mine.cl.length;
    for (let i = 0; i < n; i += 1) {
      const lo = mine.lo[i]; const hi = mine.hi[i]; const s = v.strength[mine.cl[i]]; e.fill(0); met.fill(0); for (let j = 0; j < m; j += 1) { if (his.lo[j] & lo || his.hi[j] & hi) continue; const g = st[j] > s ? 1 : st[j] < s ? -1 : 0; for (let x = 0, q = j * K; x < K; x += 1, q += 1) e[x] += ends[x][3] ? at[q] : g * at[q]; for (let nd = 0; nd < 10; nd += 1) met[nd] += came[j * 10 + nd]; }
      for (let nd = 9; nd >= 0; nd -= 1) { let z = 0; for (let a = 0; a < 3; a += 1) { const y = POST.next[nd][a]; if (y === NO) continue; const w = y >= 0 ? val[y] : e[E[nd * 3 + a]] * ends[E[nd * 3 + a]][2]; const k = own.indexOf(nd); if (k >= 0) { out[(i * 5 + k) * 3 + a] = w / Math.max(met[nd], 1e-6); z += w * p[me][(nd * 3 + a) * n0 + i]; } else z += w; } val[nd] = z; }
    } return out;
  });
}

/** How often each card is held by the other side, weighed by w: what a hand's worth is over, as no two hands share a card. */
function meets(his, w, L) { const m = new Float64Array(52); let z = 0; for (let j = 0; j < L; j += 1) { z += w[j]; for (let x = his.lo[j]; x; x &= x - 1) m[31 - Math.clz32(x & -x)] += w[j]; for (let x = his.hi[j]; x; x &= x - 1) m[57 - Math.clz32(x & -x)] += w[j]; } return (lo, hi) => { let y = 1; for (let x = lo; x; x &= x - 1) y *= 1 - m[31 - Math.clz32(x & -x)] / z; for (let x = hi; x; x &= x - 1) y *= 1 - m[57 - Math.clz32(x & -x)] / z; return Math.max(y, 1e-3) * z; }; }

/** Solves one spot, and returns its file. */
export async function solveSpot(v, gpu, id, keep) {
  const d = arrive(v, id); const { s } = d; const { stage } = s; const [L, passes] = SIZE[stage]; const hands = [0, 1].map((q) => { const x = d.spread(q, L); return x && mixed(x, v.size); }); if (!hands[0] || !hands[1]) return null;
  const t = new Turn(gpu, { ...(stage === 6 ? riverFrom : turnFrom)(v, s, hands, L), exact: true }); const own = [0, 1].map((q) => POST.who.flatMap((w, nd) => (w === q ? [nd] : []))); let play; let worth;
  try {
    await t.solve(passes, 2); const part = hands.map((h) => ({ cl: h.cl.subarray(0, keep), lo: h.lo.subarray(0, keep), hi: h.hi.subarray(0, keep) }));
    if (stage === 6) { const p = [await t.lastPlay(0), await t.lastPlay(1)]; worth = lastWorth(v, s.c, hands, p, keep, 4000); play = p.map((x, q) => { const o = new Float32Array(keep * 15); for (let i = 0; i < keep; i += 1) own[q].forEach((nd, r) => { for (let a = 0; a < 3; a += 1) o[(i * 5 + r) * 3 + a] = x[(nd * 3 + a) * L + i]; }); return o; }); }
    else if (stage === 5) {
      const p = [await t.draws(0), await t.draws(1)]; play = []; worth = []; const now = { me: 0, srcMe: 1, srcOpp: 1, act: 1, iw: 0, count: true };
      for (let q = 0; q < 2; q += 1) {
        const o = new Float32Array(keep * 15); const y = new Float32Array(keep * 15); const w = new Float32Array(L); for (let i = 0; i < keep; i += 1) o.set(p[q].subarray(i * 9, i * 9 + (q ? 9 : 3)), i * 15);
        for (let g = 0; g < (q ? 3 : 1); g += 1) { for (let j = 0; j < L; j += 1) w[j] = q ? p[0][j * 9 + g] / L : 1 / L; const met = meets(hands[1 - q], w, L);
          for (let k = 0; k < 3; k += 1) { const f = p[q].slice(); for (let i = 0; i < L; i += 1) for (let h = 0; h < 3; h += 1) for (let e = 0; e < 3; e += 1) f[(i * 3 + h) * 3 + e] = Number(h === g && e === k); gpu.queue.writeBuffer(t.side[q].dsum, 0, f); t.turn({ ...now, me: q }); const lv = await t.read(t.side[q].lv, L * 4); for (let i = 0; i < keep; i += 1) y[i * 15 + g * 3 + k] = lv[i] / met(hands[q].lo[i], hands[q].hi[i]); } }
        gpu.queue.writeBuffer(t.side[q].dsum, 0, p[q]); play.push(o); worth.push(y);
      }
    } else {
      play = [await t.bets(0), await t.bets(1)]; worth = [];
      for (let q = 0; q < 2; q += 1) {
        t.turn({ me: q, srcMe: 1, srcOpp: 1, act: 1, iw: 0, count: true }); const x = await t.read(t.one.out, L * 160); const y = new Float32Array(keep * 15); const op = 1 - q; const came = Array.from({ length: 10 }, () => new Float32Array(L)); const r = new Float64Array(10);
        for (let h = 0; h < L; h += 1) { r.fill(0); r[0] = 1 / L; for (let nd = 0; nd < 10; nd += 1) { came[nd][h] = r[nd]; for (let a = 0; a < 3; a += 1) { const e = POST.next[nd][a]; if (e >= 0) r[e] = POST.who[nd] === op ? r[nd] * play[op][(h * 5 + own[op].indexOf(nd)) * 3 + a] : r[nd]; } } }
        own[q].forEach((nd, k) => { const met = meets(hands[op], came[nd], L); for (let i = 0; i < keep; i += 1) { const z = met(hands[q].lo[i], hands[q].hi[i]); for (let a = 0; a < 3; a += 1) y[(i * 5 + k) * 3 + a] = POST.next[nd][a] === NO ? 0 : x[i * 40 + nd * 4 + a] / z; } }); worth.push(y);
      }
    }
    return writeSpot(stage, part.map((h, q) => ({ ...h, play: play[q], worth: worth[q] })));
  } finally { t.free(); }
}

/** Several solves of one spot, each with hands of its own, as one file: the hands of all of them side by side. */
export function joinSpots(files) {
  const n = files.map((f) => new DataView(f.buffer, f.byteOffset).getUint32(8, true)); const stage = new DataView(files[0].buffer, files[0].byteOffset).getUint32(4, true); const o = new Uint8Array(12 + files.reduce((z, f) => z + f.length - 12, 0)); o.set(files[0].subarray(0, 12)); new DataView(o.buffer).setUint32(8, n.reduce((x, y) => x + y, 0), true);
  let at = 12; const from = files.map(() => 12); for (let q = 0; q < 2; q += 1) { const k = slots(stage, q).length; for (const w of [4, 4, 2, ...Array(k).fill(2), ...Array(k).fill(1)]) files.forEach((f, i) => { o.set(f.subarray(from[i], from[i] + w * n[i]), at); from[i] += w * n[i]; at += w * n[i]; }); } return o;
}

/** Opens a folder of them. */
export const folder = (v, dir) => new Kept(v, (id) => { const f = `${dir}/${id}.gz`; return existsSync(f) ? new Uint8Array(gunzipSync(readFileSync(f))) : null; });

if (process.argv[1]?.endsWith('keep.mjs')) {
  const [dir, out, st, keys, from, to, keep = '8000'] = process.argv.slice(2); const v = await open(dir, process.env.GAME ?? 'seven'); mkdirSync(out, { recursive: true }); v.book = folder(v, process.env.BOOK ?? out); v.pools = Number(process.env.POOLS ?? 400); const gpu = await card(new URL('./card', import.meta.url).pathname.replace(/^\/(\w:)/, '$1'));
  const list = JSON.parse(readFileSync(keys))[st].slice(Number(from), Number(to)); let made = 0; let size = 0; const t0 = Date.now(); let bad = 0; const [mine, of] = (process.env.SHARD ?? '0/1').split('/').map(Number);
  for (const [i, key] of list.entries()) { if (i % of !== mine) continue; const id = Number(st) * 2 ** 32 + key; const f = `${out}/${id}.gz`; if (existsSync(f)) continue; const x = await solveSpot(v, gpu, id, Number(keep)); if (!x) { bad += 1; continue; } const z = gzipSync(x, { level: 6 }); writeFileSync(`${f}.part`, z); for (let n = 0; ; n++) try { renameSync(`${f}.part`, f); break; } catch (e) { if (n > 20) throw e; await new Promise((r) => setTimeout(r, 250)); } /* another program may be looking at the file */ size += z.length; made += 1; }
  console.log(`round ${st}: ${made} spots, ${bad} too rare; ${((Date.now() - t0) / 1000 / Math.max(1, made)).toFixed(1)} s and ${(size / 1e6 / Math.max(1, made)).toFixed(2)} MB each`); gpu.close();
}
