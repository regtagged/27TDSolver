/**
 * Turns a heads-up solve by limit.cu of A-5, badeucey or badacey into what the trainer plays from.
 *   node gpu/limit-pack.mjs gpu/abs-ace.bin x.bin solves/ace-five
 *   node gpu/limit-pack.mjs gpu/abs-badeucey.bin x.bin solves/badeucey gpu/fold-badeucey.bin
 * x.bin.worth is read as well, and x.bin.calls (gpu/calls.mjs) if there is one. Play up to the bets after the second draw is kept for every kind of hand the solve tells apart. The last draw
 * and the bets after it are solved during the hand, from here only for a start, so there hands go by group: a sixth of the size.
 * trainer/split.js reads what badeucey and badacey get, unzipped, and engine.js A-5's.
 */
import { createHash } from 'node:crypto';
import { closeSync, existsSync, mkdirSync, mkdtempSync, openSync, readFileSync, readSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
import { POST } from '../trainer/engine.js';
import { pack } from '../trainer/pack.js';

const [absFile, solveFile, out, foldFile] = process.argv.slice(2); const CORES = 4; if (!out) { console.error('node gpu/limit-pack.mjs abs.bin x.bin folder [fold.bin]'); process.exit(1); }
const abs = readFileSync(absFile); const copy = (b, at, n, Kind) => new Kind(b.buffer.slice(b.byteOffset + at, b.byteOffset + at + n * Kind.BYTES_PER_ELEMENT));
const heads = copy(abs, 0, 8, Uint32Array); const SPLIT = !heads[0]; const NC = SPLIT ? heads[2] : heads[0]; const RAW = heads[6]; const hands = SPLIT ? 32 + 2 * RAW : 16 + 24752;
const [strength, bk4] = [0, SPLIT ? 3 : 2].map((k) => copy(abs, hands + 2 * k * NC, NC, Uint16Array)); const combos = copy(abs, abs.length - 9 * NC, NC, Uint32Array); // the file ends with how many hands each class has, then its ranks or cards
const file = openSync(solveFile, 'r'); const read = (at, n) => { const b = Buffer.alloc(n); if (readSync(file, b, 0, n, at) !== n) throw new Error('the solve is cut short'); return b; };
const head = read(0, 4096); if (head.toString('latin1', 0, 8) !== 'LIMITDR2') throw new Error('not a solve by limit.cu'); const [N1, BINS, N6, DA, P, NODES, ROOTS] = copy(head, 8, 8, Int32Array); const keys = copy(head, 64, ROOTS, Int32Array);
if (P !== 2 || BINS !== 1 || DA !== 6 || ROOTS !== 3) throw new Error('not a heads-up game of five cards');
// fold: a class to its row in the solve, best first; last: a class to its group in the last round.
const f = SPLIT ? readFileSync(foldFile) : null; if (f && (f.readUInt32LE(0) !== NC || f.readUInt32LE(4) !== N1)) throw new Error('that solve does not go with these groups');
const fold = f ? copy(f, 12, NC, Uint16Array) : strength; if (!f && NC !== N1) throw new Error('that solve does not go with these hands'); const byValue = copy(read(4096, 2 * N1), 0, N1, Uint16Array); const last = f ? copy(f, 12 + 2 * NC, NC, Uint16Array) : Uint16Array.from(strength, (h) => byValue[h]);
const { linePay, aggr } = POST; const ACTS = POST.next.map((x) => [0, 1, 2].filter((a) => x[a] !== -99)); const FROW = (() => { let r = 0; return ACTS.map((acts) => { const o = [-1, -1, -1]; for (const a of acts) { o[a] = r; r += 1; } return o; }); })();
const key = []; const seen = []; for (let a = 0; a < 81; a += 1) { const c = (linePay[(a / 9) | 0] + 2 * linePay[a % 9]) * 3 + aggr[a % 9]; let i = seen.indexOf(c); if (i < 0) { i = seen.length; seen.push(c); } key.push(i); } // as limit.cu merges histories
const sizes = (r) => [0, 0, 26 * N1, 270 * N1, 144 * 26 * N1, keys[r] * 64 * 6 * N1, keys[r] * 144 * 26 * N6]; const game = (r) => sizes(r).reduce((x, y) => x + y, 0);
const EARLY = 4096 + 2 * N1; const LATE = EARLY + 2 * (NODES * 3 + ROOTS * 36) * N1;
/** Shares of `all`, whole numbers that add up. */
function shares(p, all) { let z = 0; for (const x of p) z += x; const q = p.map((x) => (z > 0 ? x / z : 1 / p.length) * all); const o = q.map(Math.floor); let left = all; for (const x of o) left -= x; while (left > 0) { let b = 0; for (let i = 1; i < q.length; i += 1) if (q[i] - o[i] > q[b] - o[b]) b = i; o[b] += 1; left -= 1; } return o; }
const dir = isMainThread ? mkdtempSync(join(tmpdir(), 'limit-')) : workerData.dir;

// Groups for the last draw: td27's own for each class, met as often as its hands are dealt. In the solve's rows.
const G5 = Math.max(...bk4) + 1; const row5 = new Float64Array(N1 * G5); for (let c = 0; c < NC; c += 1) row5[fold[c] * G5 + bk4[c]] += combos[c]; const parts5 = Array.from({ length: G5 }, () => []); for (let h = 0; h < N1; h += 1) for (let g = 0; g < G5; g += 1) if (row5[h * G5 + g]) parts5[g].push([h, row5[h * G5 + g]]);

function first() {
  // The betting tree of limit-tree.h, heads-up: its nodes are numbered as they are grown, fold first.
  const at = {}; const roots = []; let n = 0; const grow = (level, todo, line) => { const me = n; n += 1; if (!todo.length) { roots.push(line); return; } at[line] = me; const [s, ...then] = todo; n += 1; if (level > 1) grow(level, then, `${line}c`); if (level < 4) grow(level + 1, [1 - s], `${line}r`); }; grow(1, [1, 0], '');
  if (n !== NODES || roots.join() !== 'rc,rrc,rrrc') throw new Error(`the betting before the draw is not as expected: ${n} ${roots}`);
  const worthRaw = readFileSync(`${solveFile}.worth`); const worth = copy(worthRaw, 0, worthRaw.length / 4, Float32Array); if (worth.length !== (NODES * 3 + ROOTS * 36) * N1) throw new Error('the worths do not go with the solve');
  const play = copy(read(EARLY, 2 * (NODES * 3 + ROOTS * 36) * N1), 0, (NODES * 3 + ROOTS * 36) * N1, Uint16Array); const chance = new Uint8Array(132 * N1); const value = new Int16Array(132 * N1);
  const put = (row, from, step, use) => { for (let h = 0; h < N1; h += 1) { shares(use.map((a) => play[(from + a * step) * N1 + h]), 255).forEach((q, j) => { chance[(row + use[j]) * N1 + h] = q; }); for (const a of use) value[(row + a) * N1 + h] = Math.round(Math.max(-60, Math.min(60, worth[(from + a * step) * N1 + h])) * 500); } };
  // The trainer's nodes before the draw: 0 opens, 2 faces that, 3 a three-bet, 4 the last raise.
  put(0, at[''] * 3, 1, [0, 2]); put(6, at.r * 3, 1, [0, 1, 2]); put(9, at.rr * 3, 1, [0, 1, 2]); put(12, at.rrr * 3, 1, [0, 1]);
  for (let r = 0; r < 3; r += 1) for (let s = 0; s < 6; s += 1) put(24 + (r * 6 + s) * 6, NODES * 3 + (r * 6 + s) * 6, 1, [0, 1, 2, 3, 4, 5]);
  // Weak hands facing an open, by what calling won with real cards (gpu/calls.mjs). A raise is as flattered as a call.
  if (existsSync(`${solveFile}.calls`)) { const real = copy(readFileSync(`${solveFile}.calls`), 0, N1, Float32Array); let n = 0; for (let h = 0; h < N1; h += 1) if (real[h] <= 0) { const by = Math.round(real[h] * 500) - value[7 * N1 + h]; value[7 * N1 + h] += by; value[8 * N1 + h] += by; if (real[h] < -1.02) { n += 1; chance[6 * N1 + h] = 255; chance[7 * N1 + h] = 0; chance[8 * N1 + h] = 0; } } console.log(`${n} kinds of hand fold to an open by what calling really wins`); }
  if (SPLIT) { const h = new Uint32Array([N1, G5, N6, 1]); writeFileSync(`${dir}/early.bin`, Buffer.concat([abs.subarray(0, 32 + 2 * RAW + 10 * NC + 12 * RAW), Buffer.from(h.buffer), Buffer.from(fold.buffer), Buffer.from(last.buffer), Buffer.from(value.buffer), chance])); return; }
  const o = Buffer.concat([Buffer.from(new Uint32Array([NC, N6]).buffer), Buffer.from(last.buffer), chance, Buffer.from(value.buffer), Buffer.from(bk4.buffer)]); writeFileSync(`${dir}/early.raw.gz`, gzipSync(o, { level: 9 }));
}

function games(from, step) {
  const I4 = 144; const I5 = 1296; const I6 = 11664; const half = (n) => (n + 1) >> 1;
  for (let g = from; g < 75; g += step) {
    const r = (g / 25) | 0; let start = LATE; for (let i = 0; i < r; i += 1) start += 25 * game(i); start += (g % 25) * game(r); const x = read(start, game(r)); const size = sizes(r); const off = []; size.reduce((a, n, i) => { off[i] = a; return a + n; }, 0);
    const ix = new Uint16Array(I4 + I5 + I6); const parts = [];
    const lay = (rows, n, list) => { const row = half(n); const o = new Uint8Array(rows * row); for (const [at, get, k] of list) for (let h = 0; h < n; h += 1) { const q = shares(get(h), 15); for (let j = 0; j + 1 < k; j += 1) o[(at + j) * row + (h >> 1)] |= q[j] << ((h & 1) << 2); } parts.push(Buffer.from(o.buffer)); };
    let z = 0; const ROW = ACTS.map((a) => { const at = z; z += a.length - 1; return at; });
    const bets = (at, W) => lay(16, W, ACTS.map((acts, nd) => [ROW[nd], (h) => acts.map((a) => x[at + FROW[nd][a] * W + h]), acts.length]));
    bets(off[2], N1);
    for (let r1 = 0; r1 < 9; r1 += 1) lay(25, N1, Array.from({ length: 5 }, (_, nd) => [nd * 5, (h) => { const o = []; for (let a = 0; a < 6; a += 1) o.push(x[off[3] + ((r1 * 5 + nd) * 6 + a) * N1 + h]); return o; }, 6]));
    for (let i = 0; i < I4; i += 1) { ix[i] = i; bets(off[4] + i * 26 * N1, N1); }
    // Histories the solve took for one share a table.
    const count = [I4, 0, 0]; for (const [st, many, base] of [[5, I5, I4], [6, I6, I4 + I5]]) { const had = new Map(); for (let i = 0; i < many; i += 1) {
      const five = st === 5 ? i : (i / 9) | 0; const four = (five / 9) | 0; const k = keys[r] === 81 ? (four >> 4) * 9 + five % 9 : key[(four >> 4) * 9 + five % 9]; let at = k * 16 + (four & 15); if (st === 6) at = at * 9 + i % 9;
      if (!had.has(at)) { had.set(at, had.size); if (st === 5) lay(20, G5, Array.from({ length: 4 }, (_, nd) => [nd * 5, (g5) => { const o = [0, 0, 0, 0, 0, 0]; const t = off[5] + (at * 4 + nd) * 6 * N1; for (const [h, w] of parts5[g5]) for (let a = 0; a < 6; a += 1) o[a] += w * x[t + a * N1 + h]; return o; }, 6])); else bets(off[6] + at * 26 * N6, N6); }
      ix[base + i] = had.get(at); } count[st - 4] = had.size; }
    const all = Buffer.concat([Buffer.from(ix.buffer), Buffer.from(Uint32Array.from(count).buffer), ...parts]); writeFileSync(`${dir}/g${String(g).padStart(2, '0')}.raw.gz`, gzipSync(all, { level: 6 }));
  }
}

if (!isMainThread) { games(workerData.from, CORES); closeSync(file); } else try {
  const rest = Promise.all(Array.from({ length: CORES }, (_, from) => new Promise((ok, no) => { new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { dir, from } }).on('error', no).on('exit', (c) => (c ? no(new Error('a part of the work stopped')) : ok())); })));
  first(); await rest;
  if (SPLIT) { mkdirSync(out, { recursive: true }); writeFileSync(`${dir}/early.raw.gz`, gzipSync(readFileSync(`${dir}/early.bin`), { level: 9 })); }
  const m = pack(dir, resolve(out), SPLIT ? null : absFile); console.log(`${(m.size / 1e6).toFixed(0)} MB in ${out}`);
} finally { closeSync(file); rmSync(dir, { recursive: true, force: true }); }
