// Reads files from gpu/bake.cpp and checks that they make sense: node gpu/bake-check.mjs x.bake [more]
import { openSync, readSync, closeSync } from 'node:fs';
const WHO = [0, 1, 1, 0, 1, 0, 0, 1, 0, 1];
export const HEAD = 72;
export function* records(file) {
  const fd = openSync(file, 'r'); let at = 0; const h = Buffer.alloc(HEAD);
  for (;;) { if (readSync(fd, h, 0, HEAD, at) < HEAD) break; if (h.readUInt32LE(0) !== 0x454b4142) throw new Error(`bad record at ${at}`); const size = h.readUInt32LE(4); const b = Buffer.alloc(size); if (readSync(fd, b, 0, size, at + HEAD) < size) break; at += HEAD + size;
    yield { stage: h.readInt32LE(8), n: h.readInt32LE(12), live: h.readInt32LE(16), moves: h.readInt32LE(20), c: h.readFloatLE(24), secs: h.readFloatLE(28), pre: h.readInt32LE(32), d1: h.readInt32LE(36), r1: h.readInt32LE(40), d2: h.readInt32LE(44), r2: h.readInt32LE(48), d3: h.readInt32LE(52), seen: h.readDoubleLE(56), key: h.readBigUInt64LE(64), b }; }
  closeSync(fd);
}
// Money has to balance: what the big blind's hands are worth and what the button's are should cancel, but for shared cards.
const TO = [[-99, 1, 2], [-99, -2, 6], [-1, -3, 3], [-1, -4, 4], [-1, -5, 5], [-1, -6, -99], [-1, -7, 7], [-1, -8, 8], [-1, -9, 9], [-1, -10, -99]]; const ORDER = [0, 1, 2, 6, 3, 7, 4, 8, 5, 9];
if (process.argv[1].endsWith('bake-check.mjs')) for (const file of process.argv.slice(2)) { let count = 0; let bad = 0; const sum = [0, 0, 0]; let weight = 0;
  for (const r of records(file)) { const { b, n, stage } = r; let at = r.moves * 4 + (stage < 6 ? 6 * 200 * 2 : 0); const draw = stage === 5; const nodes = draw ? 4 : 10; const who = draw ? [0, 1, 1, 1] : WHO; const acts = draw ? [[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]] : TO.map((x) => [0, 1, 2].filter((a) => x[a] !== -99));
    const P = Array.from({ length: nodes }, (_, nd) => acts[nd].map(() => new Float32Array(n))); const V = Array.from({ length: nodes }, (_, nd) => acts[nd].map(() => new Float32Array(n))); let odd = 0; let unknown = 0;
    for (let q = 0; q < 2; q += 1) for (let i = 0; i < n; i += 1) { let g = b.readBigUInt64LE(at); at += 10; let k = 0; for (; g; g &= g - 1n) k += 1; if (k < 5 || k > 20) odd += 1;
      for (let nd = 0; nd < nodes; nd += 1) if (who[nd] === q) { const M = acts[nd].length; let s = 0; for (let a = 1; a < M; a += 1) { P[nd][a][i] = b[at++] / 255; s += P[nd][a][i]; } P[nd][0][i] = Math.max(0, 1 - s); if (s > 1.01) odd += 1; for (let a = 0; a < M; a += 1, at += 2) { const v = b.readInt16LE(at); if (v === -32768) unknown += 1; else V[nd][a][i] = v / 1000; } } }
    // how much of each side's hands gets to each node, over all its hands
    const R = [0, 1].map((q) => { const x = Array.from({ length: nodes }, () => new Float32Array(n)); x[0].fill(1); if (draw) { for (let a = 0; a < 3; a += 1) for (let i = 0; i < n; i += 1) x[1 + a][i] = q ? 1 : P[0][a][i]; } else for (const nd of ORDER) acts[nd].forEach((a, j) => { const to = TO[nd][a]; if (to >= 0) for (let i = 0; i < n; i += 1) x[to][i] = x[nd][i] * (who[nd] === q ? P[nd][j][i] : 1); }); return x; }); const mean = R.map((x) => x.map((y) => y.reduce((s, z) => s + z, 0) / n));
    const own = (nd) => { let z = 0; for (let i = 0; i < n; i += 1) for (let a = 0; a < acts[nd].length; a += 1) z += P[nd][a][i] * V[nd][a][i]; return z / n; }; const first = draw ? [1, 2, 3] : [1, 2]; const worth = [own(0), first.reduce((s, nd) => s + mean[0][nd] * own(nd), 0)]; let lost = 0;
    for (let nd = 0; nd < nodes; nd += 1) { const q = who[nd]; for (let i = 0; i < n; i += 1) { let top = -99; let o = 0; for (let a = 0; a < acts[nd].length; a += 1) { top = Math.max(top, V[nd][a][i]); o += P[nd][a][i] * V[nd][a][i]; } lost += (top - o) * R[q][nd][i] * mean[1 - q][nd] / n; } }
    const wrong = odd || at !== b.length || Math.abs(worth[0] + worth[1]) > .25 || lost > .5 || unknown > n * .5; if (wrong) bad += 1; count += 1; weight += r.seen; sum[0] += r.seen * Math.abs(worth[0] + worth[1]); sum[1] += r.seen * lost; sum[2] += r.secs;
    if (wrong || count <= 6) console.log(`${wrong ? 'LOOK ' : ''}stage ${stage} pre ${r.pre} d1 ${r.d1} r1 ${r.r1} d2 ${r.d2} r2 ${r.r2} d3 ${r.d3}, pot ${(2 * r.c).toFixed(1)}: worth ${worth.map((x) => x.toFixed(3))}, left on the table ${lost.toFixed(4)} bb, unknown ${unknown}, odd ${odd}, bytes over ${b.length - at}`); }
  console.log(`${file.split(/[\\/]/).pop()}: ${count} spots, ${bad} to look at; money out by ${(sum[0] / weight).toFixed(3)} bb, left on the table ${(sum[1] / weight).toFixed(4)} bb a spot, ${(sum[2] / count).toFixed(1)}s each`); }
