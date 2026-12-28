/**
 * Turns a solve by td27 straight into what the trainer plays from, without full.cu and the 24 GB card it wants. A draft: sampled play,
 * hands grouped after the first draw. The late rounds are still solved during the hand.
 *   gpu/td27 --abs x-abs.bin --steps 100 --br-steps 40 --save x.avg --worth x.worth
 *   node gpu/draft.mjs x-abs.bin x.avg x.worth solves/ace-five
 * The layout read is td27.cu's (slot), the one written shrink.cpp's. Badeucey and badacey (tables from split_tables.py) have too many kinds of
 * hand for that: their late rounds stay by group, and trainer/split.js reads them, unzipped.
 */
import { createHash } from 'node:crypto';
import { closeSync, copyFileSync, fstatSync, mkdirSync, mkdtempSync, openSync, readFileSync, readSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
import { POST } from '../trainer/engine.js';
import { pack } from '../trainer/pack.js';

const [absFile, avgFile, worthFile, out] = process.argv.slice(2); const CORES = 4; if (!out) { console.error('node gpu/draft.mjs abs.bin x.avg x.worth folder'); process.exit(1); }
const abs = readFileSync(absFile); const u16 = (at, n) => new Uint16Array(abs.buffer.slice(abs.byteOffset + at, abs.byteOffset + at + 2 * n)); const heads = new Uint32Array(abs.buffer.slice(abs.byteOffset, abs.byteOffset + 32)); const SPLIT = !heads[0]; const [NC, B3, B4, B6] = SPLIT ? heads.subarray(2) : heads; const RAW = heads[6];
const hands = SPLIT ? 32 + 2 * RAW + 2 * NC : 16 + 24752; const strength = u16(hands, NC); const [bk3, bk4, bk6] = [1, 2, 3].map((k) => u16(hands + 2 * k * NC, NC)); const order = [...strength.keys()]; if (!SPLIT) order.sort((a, b) => strength[a] - strength[b]); // strongest first
const KEYS = 36; const LINES = 3; const { min } = Math; const actionsAt = (st) => (st & 1 ? 6 : 3);
const off = [0]; [8 * NC, 7 * LINES * NC, 250 * LINES * NC, 1575 * LINES * B3, 36000 * LINES * B4, KEYS * 2400 * B4, KEYS * 36000 * B6].forEach((n, st) => off.push(off[st] + n * actionsAt(st)));
const file = openSync(avgFile, 'r'); if (fstatSync(file).size !== off[7] * 4) throw new Error('that solve does not go with these hands');
/** The stored weights of one decision for every hand (or group of them): [hand * actions + action]. */
function table(st, i, wide) { const n = wide * actionsAt(st); const o = new Float32Array(n); const b = Buffer.from(o.buffer); if (readSync(file, b, 0, b.length, (off[st] + i * n) * 4) !== b.length) throw new Error('the solve is cut short'); return o; }
/**
 * One table for all the draws of three or more (four, five) by the big blind that the trainer takes as one. The stored weights of each count
 * how often it was looked at, not how often the big blind draws so many, so they go by the latter: `bb` is the big blind's own table here.
 */
function together(list, bb, from) {
  const often = new Float64Array(6); bb.forEach((x, i) => { often[i % 6] += x; }); const all = often.reduce((x, y) => x + y, 0); const o = new Float32Array(bb.length);
  list.forEach((t, j) => { const w = all > 0 ? often[from + j] / all + 1e-9 : 1; for (let i = 0; i < t.length; i += 6) { let z = 0; for (let a = 0; a < 6; a += 1) z += t[i + a]; if (z > 0) for (let a = 0; a < 6; a += 1) o[i + a] += t[i + a] / z * w; } }); return o;
}
/** Shares of `all` for the choices in `use`, whole numbers that add up. */
function shares(t, at, use, all) { let z = 0; for (const a of use) z += t[at + a]; const p = use.map((a) => (z > 0 ? t[at + a] / z : 1 / use.length) * all); const q = p.map(Math.floor); let left = all - q.reduce((x, y) => x + y, 0); const by = p.map((x, i) => [x - q[i], i]).sort((x, y) => y[0] - x[0]); for (let k = 0; left > 0; k += 1, left -= 1) q[by[k][1]] += 1; return q; }

const NO = -99; const PRE_ACTS = [[0, 2], [1, 2], [0, 1, 2], [0, 1, 2], [0, 1], [0, 1, 2], [0, 1, 2], [0, 1]]; const ACTS = POST.next.map((x) => [0, 1, 2].filter((a) => x[a] !== NO)); const DRAWS = [0, 1, 2, 3, 4, 5];
const { linePay, aggr } = POST; const PAY0 = [2, 3, 4]; // in the pot from each side once a raise line is called
const dir = isMainThread ? mkdtempSync(join(tmpdir(), 'draft-')) : workerData.dir;

function first() {
  // Up to the first draw, and what each choice there is worth.
  const early = Buffer.alloc(8 + 2 * NC + 132 * NC * 3); early.writeUInt32LE(NC, 0); early.writeUInt32LE(B6, 4); bk6.forEach((g, c) => early.writeUInt16LE(g, 8 + 2 * c)); const P = 8 + 2 * NC; const W = P + 132 * NC;
  const raw = readFileSync(worthFile); const ev = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)); if (ev.length !== 8 * NC * 4 + 7 * LINES * NC * 7) throw new Error('the worths do not go with these hands'); let unseen = 0;
  const put = (row, t, use, sums, width) => order.forEach((c, h) => {
    shares(t, c * width, use, 255).forEach((q, j) => { early[P + (row + use[j]) * NC + h] = q; }); const at = c * (width + 1); let n = 0; for (const s of sums) n += ev[s + at + width]; if (!n) unseen += 1;
    for (const a of use) { let x = 0; for (const s of sums) x += ev[s + at + a]; early.writeInt16LE(Math.round(Math.max(-60, min(60, n ? x / n : 0)) * 500), W + 2 * ((row + a) * NC + h)); }
  });
  for (let nd = 0; nd < 8; nd += 1) if (nd !== 1 && nd < 5) put(nd * 3, table(0, nd, NC), PRE_ACTS[nd], [nd * NC * 4], 3);
  for (let pre = 0; pre < 3; pre += 1) for (let nd = 0; nd < 6; nd += 1) { const from = nd < 5 ? [nd] : [5, 6]; const at = from.map((x) => table(1, pre * 7 + x, NC)); put(24 + (pre * 6 + nd) * 6, nd < 5 ? at[0] : together(at, table(1, pre * 7, NC), 4), DRAWS, from.map((x) => 8 * NC * 4 + (pre * 7 + x) * NC * 7), 6); }
  // All of the tables but the last two, then what the choices are worth, then how often they are made.
  if (SPLIT) writeFileSync(`${dir}/early.bin`, Buffer.concat([abs.subarray(0, 32 + 2 * RAW + 10 * NC + 12 * RAW), early.subarray(W), early.subarray(P, W)])); else writeFileSync(`${dir}/early.raw.gz`, gzipSync(early, { level: 9 })); console.log(`up to the first draw: ${unseen} of ${23 * NC} hands never met`);

}

/** Every `step`th game from `from` on. */
function games(from, step) {
  const wide = (NC + 1) >> 1; const thin = (B6 + 1) >> 1; const I4 = 144; const I5 = 1296; const I6 = 11664;
  for (let g = from; g < 75; g += step) {
    const pre = (g / 25) | 0; const d1 = g % 25; const ix = new Uint16Array(I4 + I5 + I6); const parts = [];
    const key = (r1, r2) => { const c = PAY0[pre] + linePay[r1] + 2 * linePay[r2]; return aggr[r2] ? 6 + (c - 3) * 2 + 1 + aggr[r2] : c - 1; }; // as endRound() has it
    const lay = (row, rows, n, at, use, hand) => { const o = new Uint8Array(rows * row); for (const [first, t, acts] of at) for (let h = 0; h < n; h += 1) { const q = shares(t, hand(h) * use, acts, 15); for (let j = 0; j + 1 < acts.length; j += 1) o[(first + j) * row + (h >> 1)] |= q[j] << ((h & 1) << 2); } parts.push(Buffer.from(o.buffer)); };
    let start = 0; const ROW = ACTS.map((x) => { const r = start; start += x.length - 1; return r; });
    const bets = (st, i, W0, row, n, hand) => lay(row, 16, n, ACTS.map((acts, nd) => [ROW[nd], table(st, i * 10 + nd, W0), acts]), 3, hand);
    const draws = (st, i, per, nodes, W0, hand) => lay(SPLIT ? (W0 + 1) >> 1 : wide, nodes * 5, SPLIT ? W0 : NC, Array.from({ length: nodes }, (_, nd) => [nd * 5, nd < nodes - 1 ? table(st, i * per + nd, W0) : together(Array.from({ length: per - nd }, (__, x) => table(st, i * per + nd + x, W0)), table(st, i * per, W0), nd - 1), DRAWS]), 6, hand);
    bets(2, pre * 25 + d1, NC, wide, NC, (h) => order[h]);
    for (let r1 = 0; r1 < 9; r1 += 1) draws(3, (pre * 9 + r1) * 25 + d1, 7, 5, B3, SPLIT ? (h) => h : (h) => bk3[order[h]]);
    for (let i = 0; i < I4; i += 1) { ix[i] = i; bets(4, (pre * 9 + (i >> 4)) * 400 + d1 * 16 + (i & 15), B4, SPLIT ? (B4 + 1) >> 1 : wide, SPLIT ? B4 : NC, SPLIT ? (h) => h : (h) => bk4[order[h]]); }
    // The sampled solve remembers less from here on, so histories share tables.
    const count = [I4, 0, 0]; for (const [st, size, base] of [[5, I5, I4], [6, I6, I4 + I5]]) { const had = new Map(); for (let i = 0; i < size; i += 1) {
      const five = st === 5 ? i : (i / 9) | 0; const four = (five / 9) | 0; let at = key(four >> 4, five % 9) * 400 + d1 * 16 + (four & 15); if (st === 6) at = at * 9 + i % 9;
      if (!had.has(at)) { had.set(at, had.size); if (st === 5) draws(5, at, 6, 4, B4, SPLIT ? (h) => h : (h) => bk4[order[h]]); else bets(6, at, B6, thin, B6, (h) => h); } ix[base + i] = had.get(at); } count[st - 4] = had.size; }
    const all = Buffer.concat([Buffer.from(ix.buffer), Buffer.from(Uint32Array.from(count).buffer), ...parts]); const name = `${dir}/g${String(g).padStart(2, '0')}`; if (SPLIT) writeFileSync(`${name}.bin`, all); else writeFileSync(`${name}.raw.gz`, gzipSync(all, { level: 6 }));
  }
}

if (!isMainThread) { games(workerData.from, CORES); closeSync(file); } else try {
  const rest = Promise.all(Array.from({ length: CORES }, (_, from) => new Promise((ok, no) => { new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { dir, from } }).on('error', no).on('exit', (c) => (c ? no(new Error('a part of the work stopped')) : ok())); })));
  first(); await rest;
  mkdirSync(out, { recursive: true });
  if (SPLIT) {
    const names = ['early.bin', ...Array.from({ length: 75 }, (_, g) => `g${String(g).padStart(2, '0')}.bin`)]; const hash = createHash('sha256'); let size = 0;
    for (const n of names) { const x = readFileSync(`${dir}/${n}`); hash.update(x); size += x.length; copyFileSync(`${dir}/${n}`, `${out}/${n}`); }
    writeFileSync(`${out}/manifest.json`, JSON.stringify({ id: hash.digest('hex').slice(0, 12), size })); console.log(`${(size / 1e6).toFixed(0)} MB in ${out}`);
  } else { const m = pack(dir, resolve(out), absFile); console.log(`${(m.size / 1e6).toFixed(0)} MB in ${out}`); }
} finally { closeSync(file); rmSync(dir, { recursive: true, force: true }); }
