/**
 * Unpacks solves small enough for GitHub into what the trainer plays from.
 *   npm run solves                    every game in solves-packed that is not in solves yet
 *   npm run solves -- three-seven     only that one, even if it is there
 * About a quarter of an hour for all ten, 26 GB when done. A solve already in solves/ is left alone unless it is named.
 *
 * What is packed: gpu/squeeze.cpp says how. This makes the same guesses as it did, in whole numbers only, so the same play comes out; a hash of
 * every file is checked before a game is put in place.
 */
import { createHash } from 'node:crypto';
import { closeSync, copyFileSync, existsSync, ftruncateSync, mkdirSync, openSync, readFileSync, readdirSync, renameSync, rmSync, statfsSync, writeFileSync, writeSync } from 'node:fs';
import { availableParallelism, freemem } from 'node:os';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { brotliDecompressSync, gzipSync } from 'node:zlib';

const CH = [2, 2, 3, 3, 3, 2, 3, 3, 3, 2]; const BLOCK = 32; const { imul, min } = Math; const two = (n) => String(n).padStart(2, '0');

/** Reads the choices of one packed file, sheet by sheet. */
export class Reader {
  constructor(x, tables) {
    this.x = x; this.at = 4; this.lo = 0; this.hi = 0xffffffff; this.v = ((x[0] << 24) | (x[1] << 16) | (x[2] << 8) | x[3]) >>> 0;
    const t = tables.slice(); this.ST = new Int16Array(t.buffer, 0, 4096); this.SQ = Int32Array.from(new Uint16Array(t.buffer, 8192, 4096)); this.REC = Int32Array.from(new Uint16Array(t.buffer, 16384, 256));
    const S = 80; const make = (n, size, sels, lim) => ({ n, lim, shift: 32 - size, size, p: new Uint16Array(n * 2 ** size).fill(32768), c: new Uint8Array(n * 2 ** size), w: new Int32Array(sels * n).fill(Math.trunc(81920 / n)), ix: new Int32Array(n), y: new Int32Array(n), k: new Float64Array(n) });
    this.page = make(2, 16, S, 250); this.block = make(4, 18, S, 250); this.same = make(5, 20, S, 250); this.like = make(4, 18, S, 250); this.last = make(3, 18, S, 250); this.spell = make(6, 22, S * 6 * 16, 120);
  }

  /** One yes or no, given the contexts in m.k. */
  bit(m, sel) {
    const { n, p, c, w, ix, y, k, shift, size, lim } = m; const { ST, REC } = this; const s = sel * n; let z = 0;
    for (let i = 0; i < n; i += 1) { const j = (i << size) + (imul(k[i], 0x9e3779b1) >>> shift); ix[i] = j; const g = ST[p[j] >> 4]; y[i] = g; z += imul(w[s + i], g); }
    z >>= 16; const pr = this.SQ[(z > 2047 ? 2047 : z < -2047 ? -2047 : z) + 2048];
    const mid = this.lo + Math.floor((this.hi - this.lo) * pr / 65536); let bit = 0; if (this.v <= mid) { bit = 1; this.hi = mid; } else this.lo = mid + 1;
    while (((this.lo ^ this.hi) & 0xff000000) === 0) { this.lo = (this.lo << 8) >>> 0; this.hi = ((this.hi << 8) | 255) >>> 0; this.v = ((this.v << 8) | (this.x[this.at] ?? 0)) >>> 0; this.at += 1; }
    const e = ((bit << 16) - pr) >> 4;
    for (let i = 0; i < n; i += 1) {
      const t = w[s + i] + ((y[i] * e * 3 + 0x2000) >> 14); w[s + i] = t > 170000 ? 170000 : t < -170000 ? -170000 : t;
      const j = ix[i]; const q = p[j]; const r = REC[c[j]]; p[j] = bit ? q + ((65535 - q) * r >>> 16) : q - (q * r >>> 16); if (c[j] < lim) c[j] += 1;
    }
    return bit;
  }

  /** Fills s.x, [table][choice][hand]. `was` is the same sheet of the file before, s.like and s.last which tables to look at. */
  sheet(s, was) {
    const { w, stage, x, tables, choices } = s; const drawn = stage & 1; const R = drawn ? choices : 26; const nodes = drawn ? 1 : 10; const st = stage - 2; const none = new Uint8Array(R * w); const { page, block, same, like, last, spell } = this;
    const A = new Uint8Array(6); const B = new Uint8Array(6);
    for (let t = 0; t < tables; t += 1) {
      let ways = 0; let hist = 0;
      for (let nd = 0, r0 = 0; nd < nodes; r0 += drawn ? 0 : CH[nd], nd += 1) {
        const n = drawn ? choices : CH[nd]; const ms = st * 16 + (drawn ? 10 + t % (stage === 3 ? 5 : 4) : nd); const q = (t * R + r0) * w; const hasO = s.like[t] >= 0; const hasX = !!was && s.last[t] >= 0;
        const od = hasO ? x : none; const oq = hasO ? (s.like[t] * R + r0) * w : r0 * w; const ot = hasX ? was.x : none; const xq = hasX ? (s.last[t] * R + r0) * w : r0 * w;
        if (hasO) { page.k[0] = ms * 4 + (ways & 3); page.k[1] = ms * 64 + (ways & 63) + 70001; const y = this.bit(page, ms); ways = ways << 1 | y; if (y) { x.copyWithin(q, oq, oq + n * w); continue; } }
        A.fill(0); A[0] = 15; if (hasO) for (let a = 0; a < n; a += 1) A[a] = od[oq + a * w]; else if (hasX) for (let a = 0; a < n; a += 1) A[a] = ot[xq + a * w]; B.set(A); let blocks = 0;
        for (let from = 0; from < w; from += BLOCK) {
          const to = min(w, from + BLOCK); let fo = 0; let fx = 0; for (let a = 0; a < n; a += 1) { const o1 = oq + a * w; const x1 = xq + a * w; for (let h = from || 1; h < to; h += 1) { if (od[o1 + h] !== od[o1 + h - 1]) fo += 1; if (ot[x1 + h] !== ot[x1 + h - 1]) fx += 1; } }
          const g = (fo > 6 ? 3 : fo > 2 ? 2 : fo > 0 ? 1 : 0) * 4 + (fx > 6 ? 3 : fx > 2 ? 2 : fx > 0 ? 1 : 0); const { k } = block;
          k[0] = (ms * 16 + g) * 8 + (blocks & 7); k[1] = ms * 256 + (blocks & 255) + 100003; k[2] = (ms * 256 + A[0] * 16 + A[n - 1]) * 16 + g + 200003; k[3] = (ms * 1024 + Math.trunc(from * 64 / w)) * 4 + (blocks & 3) + 700001;
          const y = this.bit(block, ms); blocks = blocks << 1 | y; if (y) { for (let a = 0; a < n; a += 1) x.fill(A[a], q + a * w + from, q + a * w + to); B.set(A); hist = 0; continue; }
          for (let h = from; h < to; h += 1) {
            let oa = 1; let xa = 1; let oo = h ? 1 : 0; let xx = oo; let ox = 1; for (let a = 0; a < n; a += 1) { const o = od[oq + a * w + h]; const v = ot[xq + a * w + h]; if (o !== A[a]) oa = 0; if (v !== A[a]) xa = 0; if (o !== v) ox = 0; if (oo && o !== od[oq + a * w + h - 1]) oo = 0; if (xx && v !== ot[xq + a * w + h - 1]) xx = 0; }
            const f = oa | xa << 1 | oo << 2 | xx << 3 | ox << 4; const lev = A[0] * 16 + A[n - 1]; const canO = !oa && hasO; const canX = !xa && hasX && !(hasO && ox); const O2 = od[oq + h] * 16 + od[oq + (n - 1) * w + h]; const X2 = ot[xq + h] * 16 + ot[xq + (n - 1) * w + h]; const far = Math.trunc(h * 64 / w);
            const u = same.k; u[0] = (ms * 32 + f) * 16 + (hist & 15); u[1] = (ms * 256 + lev) * 32 + f + 1000003; u[2] = (ms * 256 + (hist & 255)) * 4 + (f >> 2 & 3) + 2000003; u[3] = (ms * 1024 + far) * 8 + (f & 7) + 3000017; u[4] = ((O2 * 256 + X2) * 128 + ms) * 2 + oo + 4000037;
            const how = this.bit(same, ms) ? 0 : 1; hist = hist << 1 | how; let from2 = A;
            if (how) {
              let done = false;
              if (canO) { const v = like.k; v[0] = ms * 32 + f; v[1] = ms * 256 + (hist & 255) + 100003; v[2] = O2 * 256 + lev + 200003; v[3] = ms * 64 + far + 700001; if (this.bit(like, ms)) { B.set(A); for (let a = 0; a < n; a += 1) A[a] = od[oq + a * w + h]; done = true; } }
              if (!done && canX) { const v = last.k; v[0] = ms * 32 + f; v[1] = ms * 256 + (hist & 255) + 100003; v[2] = X2 * 256 + lev + 200003; if (this.bit(last, ms)) { B.set(A); for (let a = 0; a < n; a += 1) A[a] = ot[xq + a * w + h]; done = true; } }
              if (!done) {
                let left = 15; const is = this.is ??= new Uint8Array(6); is.fill(0); const v = spell.k; let a = 0;
                for (; a + 1 < n && left; a += 1) {
                  const rr = ms * 6 + a; const base = (rr * 16 + left) * 16; const o = od[oq + a * w + h]; const z = ot[xq + a * w + h]; const a1 = A[a]; const a2 = B[a];
                  const k0 = ((base + a1) * 16 + o) * 16; const k1 = ((base + a1) * 16 + a2 + 50000017) * 16; const k2 = ((base + o) * 16 + z + 90000049) * 16; const k3 = ((base + (a1 + a2 + 1 >> 1)) * 16 + (o + z + 1 >> 1) + 130000111) * 16; const k4 = (((base + a1) * 16 + o) * 16 + z + 170000023) * 16; const k5 = (base + 210000017) * 16;
                  let tr = 1; for (let b = 0; b < 4; b += 1) { v[0] = k0 + tr; v[1] = k1 + tr; v[2] = k2 + tr; v[3] = k3 + tr; v[4] = k4 + tr; v[5] = k5 + tr; tr = tr * 2 + this.bit(spell, rr * 16 + tr); } is[a] = tr & 15; left -= is[a];
                }
                if (a + 1 === n) is[a] = left; B.set(A); A.set(is);
              }
            } else B.set(A);
            for (let a = 0; a < n; a += 1) x[q + a * w + h] = from2[a];
          }
        }
      }
    }
  }
}

const sheet = (stage, w, tables, choices) => { const rows = stage & 1 ? choices : 26; const s = { stage, w, tables, choices, x: new Uint8Array(tables * rows * w), like: new Int32Array(tables), last: new Int32Array(tables) }; for (let t = 0; t < tables; t += 1) { const back = [0, 5, t >= 16 ? 16 : 1, 4, t % 9 ? 1 : 9][stage - 2]; s.like[t] = back && t >= back ? t - back : -1; s.last[t] = t; } return s; };
const nibbles = (x, o, at) => { for (let i = 0; i < x.length; i += 2) o[at + (i >> 1)] = x[i] | x[i + 1] << 4; return at + (x.length >> 1); };

/** One packed file, a pot or a part of one. `put(name, bytes, at)` gets what comes out: whole files, or pieces of early.bin. */
export function open(job, put) {
  const { game: g, k, x, tables } = job; const r = new Reader(x, tables); let prev = null; const pass = (p) => { p.forEach((s, i) => r.sheet(s, prev && prev[i])); prev = p; };
  if (!g.fives) {
    for (let d = 0; d < 25; d += 1) {
      const at = k * 25 + d; const p = [sheet(2, g.W, 1, 0), sheet(3, g.W, 45, g.DA)]; pass(p); put('early.bin', p[0].x.map((y) => y * 17), g.second + at * p[0].x.length);
      if (g.wide) put('early.bin', p[1].x.map((y) => y * 17), g.third + at * p[1].x.length); else { const o = new Uint8Array(p[1].x.length / 2); nibbles(p[1].x, o, 0); put('early.bin', o, g.third + at * o.length); }
    }
    prev = null;
    for (let c = 0; c < 9; c += 1) {
      const no = k * 9 + c; const head = g.heads ? Buffer.from(g.heads[no], 'base64') : null; const keys = head ? head[63] : 27; const p = [sheet(4, g.W, 144, 0), sheet(5, g.W, keys * 64, g.DA), sheet(6, g.L, keys * 144, 0)]; pass(p);
      const o = new Uint8Array((head ? 64 : 0) + p.reduce((z, s) => z + s.x.length / 2, 0)); let at = 0; if (head) { o.set(head); at = 64; } for (const s of p) at = nibbles(s.x, o, at); put(`g${String(no).padStart(g.wide ? 2 : 3, '0')}.bin`, o);
    }
    return;
  }
  const NUM = [144, 1296, 11664]; const OFF = [0, 144, 1440]; let was = null;
  for (let d = 0; d < 5; d += 1) {
    const no = k * 5 + d; const head = job.heads[d]; const ix = new Uint16Array(head.slice(0, 26208).buffer); const cnt = new Uint32Array(head.slice(26208).buffer);
    const p = [sheet(2, g.N1, 1, 0), sheet(3, g.N1, 45, 6), sheet(4, g.N1, cnt[0], 0), sheet(5, g.FIVE, cnt[1] * 4, 6), sheet(6, g.L, cnt[2], 0)];
    for (let i = 2; i < 5; i += 1) {
      const st = i - 2; const per = st === 1 ? 4 : 1; const s = p[i]; const first = new Int32Array(cnt[st]).fill(-1); for (let j = 0; j < NUM[st]; j += 1) { const y = ix[OFF[st] + j] & 0x7fff; if (first[y] < 0) first[y] = j; }
      const tab = (j) => (j < 0 ? 2 ** 30 : ix[OFF[st] + j] & 0x7fff); const one = [1, 9, 81][st]; const far = [16, 144, 1296][st];
      for (let t = 0; t < cnt[st]; t += 1) {
        const j = first[t]; let o = -1;
        if (j >= 0) { const tries = [st === 2 && j % 9 ? j - 1 : -1, Math.trunc(j / one) % 16 ? j - one : -1, j - far]; if (st === 0) tries.reverse(); for (const e of tries) if (o < 0 && tab(e) < t) o = tab(e); }
        if (o < 0) o = t - 1; for (let e = 0; e < per; e += 1) { s.like[t * per + e] = o < 0 ? -1 : o * per + e; s.last[t * per + e] = !was || j < 0 ? -1 : (was[OFF[st] + j] & 0x7fff) * per + e; }
      }
    }
    pass(p); was = ix; let size = 26220; for (const s of p) size += s.tables * (s.stage & 1 ? 5 : 16) * (s.w + 1 >> 1); const o = new Uint8Array(size); o.set(head); let at = 26220;
    for (const s of p) { const { w, x: y } = s; const half = w + 1 >> 1; const R = s.stage & 1 ? 6 : 26; const acts = s.stage & 1 ? [6] : CH; for (let t = 0; t < s.tables; t += 1) { let row = t * R; for (const n of acts) { for (let a = 0; a + 1 < n; a += 1) { const f = (row + a) * w; for (let h = 0; h < w; h += 2) o[at + (h >> 1)] = y[f + h] | (h + 1 < w ? y[f + h + 1] << 4 : 0); at += half; } row += n; } } }
    put(no + 1, o);
  }
}

/** The hash a packed file should have, over all that comes out of it. */
export function hashOf(job) { const h = createHash('sha256'); open(job, (name, bytes) => h.update(bytes)); return h.digest('hex').slice(0, 24); }

/** What open() needs for packed file k of the game in `from`. */
export function jobs(from) {
  const g = JSON.parse(readFileSync(`${from}/packed.json`)); const head = brotliDecompressSync(readFileSync(`${from}/head.bin`)); const piece = (name) => { const [at, n] = g.pieces[name]; return new Uint8Array(head.subarray(at, at + n)); };
  const heads = g.fives ? piece('heads') : null; const tables = piece('tables'); const game = { ...g, order: null, files: null };
  return { g, sound: sha(head) === g.head, piece, job: (k) => ({ game, k, tables, x: new Uint8Array(readFileSync(`${from}/${two(k)}.bin`)), heads: heads && [0, 1, 2, 3, 4].map((d) => heads.slice((k * 5 + d) * 26220, (k * 5 + d + 1) * 26220)) }) };
}

const sha = (...parts) => { const h = createHash('sha256'); for (const p of parts) h.update(p); return h.digest('hex').slice(0, 24); };

if (!isMainThread) {
  parentPort.on('message', ({ job, to }) => {
    const early = job.game.fives ? null : openSync(`${to}/early.bin`, 'r+'); const parts = []; const all = createHash('sha256');
    open(job, (name, bytes, at) => {
      all.update(bytes);
      if (at !== undefined) { let n = 0; while (n < bytes.length) n += writeSync(early, bytes, n, bytes.length - n, at + n); } else if (typeof name === 'string') writeFileSync(`${to}/${name}`, bytes); else { const z = gzipSync(bytes, { level: 4 }); const file = `${job.game.id}-${two(name)}.bin`; writeFileSync(`${to}/${file}`, z); parts[name] = { file, size: z.length, raw: bytes.length }; }
    });
    if (early) closeSync(early); parentPort.postMessage({ k: job.k, hash: all.digest('hex').slice(0, 24), parts });
  });
}

/** One game from the folder `from` into the folder `to`. Returns the hash of what each packed file held. */
export async function unpackGame(from, to, { cores = min(availableParallelism(), Math.max(1, Math.floor(freemem() / 9e8)), 16), tell = () => {}, check = true } = {}) {
  const { g, sound, piece, job } = jobs(from); if (check && !sound) throw new Error('head.bin is damaged');
  const tmp = `${to}.part`; rmSync(tmp, { recursive: true, force: true }); mkdirSync(tmp, { recursive: true }); const parts = [];
  if (g.fives) { const z = gzipSync(piece('early'), { level: 9 }); const file = `${g.id}-00.bin`; writeFileSync(`${tmp}/${file}`, z); parts[0] = { file, size: z.length, raw: g.pieces.early[1] }; } else { const f = openSync(`${tmp}/early.bin`, 'w'); ftruncateSync(f, g.early); writeSync(f, piece('early')); closeSync(f); if (g.pieces.tree) writeFileSync(`${tmp}/tree.json`, piece('tree')); writeFileSync(`${tmp}/manifest.json`, JSON.stringify({ ...g.manifest, id: g.id })); }
  const hashes = []; let next = 0; let done = 0;
  await Promise.all(Array.from({ length: min(cores, g.files.length) }, () => new Promise((ok, no) => {
    const w = new Worker(new URL(import.meta.url)); const go = () => { if (next >= g.order.length) { w.terminate(); ok(); return; } const k = g.order[next]; next += 1; w.postMessage({ job: job(k), to: tmp }); };
    w.on('error', no); w.on('message', (m) => { hashes[m.k] = m.hash; if (check && m.hash !== g.files[m.k]) { w.terminate(); no(new Error(`${two(m.k)}.bin is damaged or was not downloaded whole`)); return; } m.parts.forEach((p, i) => { parts[i] = p; }); done += 1; tell(done / g.files.length); go(); }); go();
  })));
  if (g.fives) writeFileSync(`${tmp}/manifest.json`, JSON.stringify({ id: g.id, abs: g.abs, size: parts.reduce((z, p) => z + p.size, 0), parts }));
  return { hashes, place() { const old = `${to}.old`; rmSync(old, { recursive: true, force: true }); if (existsSync(to)) renameSync(to, old); renameSync(tmp, to); rmSync(old, { recursive: true, force: true }); }, tmp };
}

async function main() {
  const root = fileURLToPath(new URL('..', import.meta.url)); const from = `${root}solves-packed`; const named = process.argv.slice(2).map((n) => (n === 'seven' ? 'web' : n)); if (!existsSync(from)) { console.error('There is no solves-packed folder here. Pull the repository again.'); process.exit(1); }
  const here = readdirSync(from).filter((d) => existsSync(`${from}/${d}/packed.json`)); const NAMES = { web: 'heads-up 2-7' }; const say = (n) => NAMES[n] ?? n;
  if (existsSync(`${from}/hands`)) { mkdirSync(`${root}solves/hands`, { recursive: true }); for (const f of readdirSync(`${from}/hands`)) if (!existsSync(`${root}solves/hands/${f}`)) copyFileSync(`${from}/hands/${f}`, `${root}solves/hands/${f}`); } // the hand rankings, small as they are for (const n of named) if (!here.includes(n)) { console.error(`No game called ${n}. There are: ${here.join(', ')}`); process.exit(1); }
  const have = (n) => existsSync(`${root}solves/${n}/manifest.json`) || existsSync(`${root}solves/${n}/early.bin`); const todo = named.length ? named : here.filter((n) => !have(n)); if (!todo.length) { console.log('Every game is already unpacked. Start the trainer with: npm run trainer'); return; }
  mkdirSync(`${root}solves`, { recursive: true }); const need = todo.reduce((z, n) => z + JSON.parse(readFileSync(`${from}/${n}/packed.json`)).unpacked, 0); const s = statfsSync(`${root}solves`); const free = s.bavail * s.bsize;
  if (free < need * 1.05) { console.error(`This needs ${(need / 1e9).toFixed(0)} GB and there are ${(free / 1e9).toFixed(0)} GB free. Name the games you want, for one: npm run solves -- ${todo[0]}`); process.exit(1); }
  for (const n of todo) { const t0 = Date.now(); const line = (t) => process.stdout.write(process.stdout.isTTY ? `\r${t}   ` : ''); line(`${say(n)}: starting`); const { place } = await unpackGame(`${from}/${n}`, `${root}solves/${n}`, { tell: (f) => line(`${say(n)}: ${Math.round(100 * f)}%`) }); place(); line(''); console.log(`${say(n)}: ready, ${Math.round((Date.now() - t0) / 1000)} s`); }
  console.log('Start the trainer with: npm run trainer');
}
if (isMainThread && process.argv[1] && fileURLToPath(import.meta.url) === (await import('node:path')).resolve(process.argv[1])) await main();
