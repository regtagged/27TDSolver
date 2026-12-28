/**
 * Readies what gpu/hands worked out for the page trainer/hands.html:   node gpu/hands-pack.mjs [game ...]
 *
 * solves/hands/<game>.raw becomes <game>.bin, gzipped: a line of JSON, then for all hands in turn their cards, how many
 * deals each stands for, the group it is listed in, the pot share in each of the 20 settings, the cards kept at the first
 * draw (ten settings first to draw; ten last to draw, each by the fewest cards anyone else drew: 0, 1, 2, 3 or more), and
 * what the heads-up solve does with it on the button and in the big blind. Card = rank * 4 + suit; rank 0 is the ace where aces are low.
 * Setting = ((others - 1) * 5 + range) * 2 + (last to draw ? 1 : 0), with `seen` how often the others drew so many.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { Badugi } from '../trainer/badugi.js';
import { Solve } from '../trainer/engine.js';
import { split, unpack } from '../trainer/pack.js';

const root = fileURLToPath(new URL('..', import.meta.url)); const ALL = ['seven', 'single', 'ace-five', 'badugi', 'badeucey', 'badacey'];
const open = { seven: () => new Solve(...unpack(`${root}solves/web`)), 'ace-five': () => new Solve(...unpack(`${root}solves/ace-five`)), badugi: () => new Badugi(new Uint8Array(readFileSync(`${root}solves/badugi/early.bin`))), badeucey: () => split(`${root}solves/badeucey`), badacey: () => split(`${root}solves/badacey`) };

/** The best badugi in a hand, as the places of its cards. */
export function badugi(h) {
  let best = 0; let top = null;
  for (let m = 1; m < 1 << h.length; m += 1) {
    const x = [...h].filter((_, i) => m >> i & 1); if (x.length > 4 || new Set(x.map((c) => c >> 2)).size < x.length || new Set(x.map((c) => c & 3)).size < x.length) continue;
    const key = [-x.length, ...x.map((c) => c >> 2).sort((a, b) => b - a)]; let d = 0; if (top) for (let i = 0; i < key.length && !d; i += 1) d = key[i] - top[i];
    if (!top || d < 0) { best = m; top = key; }
  }
  return best;
}

/** Hands with one key play the same but for a hair: suits that no longer matter are left out. `keep`: the cards kept at the first draw. */
export function group(game, h, keep) {
  const ranks = [...h].map((c) => c >> 2).join(); if (game === 'ace-five') return ranks;
  const held = [...h].filter((_, i) => keep >> i & 1); const flush = h.length === 5 && new Set([...h].map((c) => c & 3)).size === 1;
  if (game === 'seven' || game === 'single') return `${ranks}|${flush}|${held.length === 4 && new Set(held.map((c) => c & 3)).size === 1}`;
  const all = held.length === h.length; const names = []; const shape = held.map((c) => { if (!names.includes(c & 3)) names.push(c & 3); return `${c >> 2}.${all ? '' : names.indexOf(c & 3)}`; }).join();
  const m = badugi(h); return `${ranks}|${game === 'badeucey' && flush}|${shape}|${all ? [...h].filter((_, i) => m >> i & 1).map((c) => c >> 2).join() : ''}`;
}

export async function pack(game, from = `${root}solves/hands/${game}.raw`, out = `${root}solves/hands/${game}.bin`) {
  const b = readFileSync(from); const [N, S, K, deals] = new Int32Array(b.buffer.slice(b.byteOffset, b.byteOffset + 16)); let at = 16;
  if (b.length !== 16 + N * (S + 4 + 4 + K * 8) + 16 * K) throw new Error(`${from} is not whole`);
  const take = (Kind, n) => { const size = n * Kind.BYTES_PER_ELEMENT; const x = new Kind(b.buffer.slice(b.byteOffset + at, b.byteOffset + at + size)); at += size; return x; };
  const cards = take(Uint8Array, N * S); const combos = Uint8Array.from(take(Int32Array, N)); take(Uint16Array, 2 * N);
  const eq = new Uint16Array(N * K); const kept = new Uint8Array(N * K * 5 / 2); const mean = []; const seen = [];
  for (let k = 0; k < K; k += 1) { seen.push([...take(Float32Array, 4)].map((x) => +x.toFixed(4))); const e = take(Float32Array, N); let z = 0; let n = 0; for (let i = 0; i < N; i += 1) { eq[k * N + i] = Math.round(e[i] * 65535); z += e[i] * combos[i]; n += combos[i]; } mean.push(z / n); const m = take(Uint8Array, 4 * N); if (k & 1) kept.set(m, N * (K / 2 + 4 * (k >> 1))); else kept.set(m.subarray(0, N), N * (k >> 1)); }
  const ids = new Map(); const grp = new Uint32Array(N); for (let i = 0; i < N; i += 1) { const key = group(game, cards.subarray(i * S, i * S + S), kept[i]); if (!ids.has(key)) ids.set(key, ids.size); grp[i] = ids.get(key); }
  const parts = [cards, combos, grp, eq, kept]; const v = await open[game]?.();
  if (v) {
    // In percent, then in hundredths of a big blind from the start of the hand: folding is -50 on the button, -100 in the big blind.
    const plays = new Uint8Array(3 * N); const worth = new Int16Array(3 * N); const h = new Uint8Array(S);
    for (let i = 0; i < N; i += 1) {
      h.set(cards.subarray(i * S, i * S + S)); const c = v.classify(h, 0);
      [[0, 2], [2, 1], [2, 2]].forEach(([node, a], j) => { v.probs({ stage: 0, node }, 0, node, c); plays[j * N + i] = Math.round(100 * v.p[a]); worth[j * N + i] = Math.round(v.worth[(v.first({ stage: 0, node }, 0, node) + a) * v.NC + v.rank[c]] / 5); });
    }
    parts.push(plays, worth);
  }
  let head = JSON.stringify({ game, N, S, K, deals, groups: ids.size, solved: !!v, seen, mean: mean.map((x) => +x.toFixed(5)) }); head = head.padEnd(Math.ceil((head.length + 1) / 4) * 4 - 1) + '\n';
  // Everything starts on a multiple of 4.
  const bytes = [Buffer.from(head)]; for (const p of parts) { bytes.push(Buffer.from(p.buffer, p.byteOffset, p.byteLength), Buffer.alloc(-p.byteLength & 3)); }
  const z = gzipSync(Buffer.concat(bytes), { level: 9 }); writeFileSync(out, z);
  return `${game}: ${N} hands in ${ids.size} groups, ${(z.length / 1e6).toFixed(1)} MB, average share ${mean.map((x) => (100 * x).toFixed(2)).join(' ')}`;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const games = process.argv.slice(2); for (const g of games.length ? games : ALL) if (existsSync(`${root}solves/hands/${g}.raw`)) console.log(await pack(g)); else console.log(`${g}: not worked out yet`);
}
