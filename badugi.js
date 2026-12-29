/**
 * Heads-up limit badugi for the trainer: the cards, and play from a solve by gpu/badugi.cu.
 *
 * The betting and the drawing rounds are those of 2-7, so engine.js does the rest. Cards are
 * rank * 4 + suit with the ace low. A hand's class is its value, best first, plus 1,092 for each
 * card of 7 or lower its owner has thrown away, up to three: the solve plays by both.
 * gpu/badugi-pack.cpp writes what this reads.
 */
import { Folded, Solve } from './engine.js';

const NC = 1092; const HANDS = 270725; const LOW = 28; // cards below this are a 7 or lower
const { min } = Math;
const C = Array.from({ length: 53 }, () => new Int32Array(5));
for (let n = 0; n < 53; n += 1) for (let k = 0; k < 5; k += 1) C[n][k] = k === 0 ? 1 : n === 0 ? 0 : C[n - 1][k - 1] + C[n - 1][k];
const ROW = [[-1, 0, 1], [-1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, -1], [15, 16, 17], [18, 19, 20], [21, 22, 23], [24, 25, -1]];
const cat = (k) => (k < 2 ? 0 : k === 2 ? 1 : 2);
// The solve knows how many low cards were thrown as none, one, more; from the second draw on as up to one, two, more.
export const version = (low, draws) => (draws < 2 ? min(low, 2) : min(Math.max(low - 1, 0), 2));

export class Badugi extends Solve {
  /** `early` is early.bin. `fetch` may load a game on the spot. */
  constructor(early, fetch = null) {
    super(null, null, fetch); if (!early) return; // three.js
    const e = early.byteOffset & 1 ? early.slice() : early; let at = 0;
    const take = (n, Kind = Uint8Array) => { const t = new Kind(e.buffer, e.byteOffset + at, n); at += n * Kind.BYTES_PER_ELEMENT; return t; };
    this.NC = NC; this.size = 4; this.worth = take(132 * NC, Int16Array); this.cid = take(HANDS, Uint16Array); this.kept = take(3 * HANDS); this.early = take(132 * NC); this.second = take(75 * 26 * 3 * NC); this.third = take(675 * 25 * 3 * NC);
    if (at !== e.length) throw new Error('part of the solve is damaged');
    this.strength = Uint16Array.from({ length: 4 * NC }, (_, c) => c % NC); this.rank = this.strength; this.group = this.strength;
  }

  /** Sorts four cards in place and returns their class; `base` is what threw() gave. */
  classify(h, o, base = 0) {
    for (let i = 1; i < 4; i += 1) { const x = h[o + i]; let j = i; for (; j && h[o + j - 1] > x; j -= 1) h[o + j] = h[o + j - 1]; h[o + j] = x; }
    return base + this.cid[h[o] + C[h[o + 1]][2] + C[h[o + 2]][3] + C[h[o + 3]][4]];
  }

  threw(h, o, keep, was) { let low = (was / NC) | 0; for (let i = 0; i < 4; i += 1) if (!(keep >> i & 1) && h[o + i] < LOW) low += 1; return min(low, 3) * NC; }

  /** The hand must be sorted, as classify() leaves it. */
  keepFor(stage, cls, k, h, o) { return k === 0 ? 15 : k > 3 ? 0 : this.kept[(h[o] + C[h[o + 1]][2] + C[h[o + 2]][3] + C[h[o + 3]][4]) * 3 + k - 1]; }

  /** Two sets of cards kept come to the same if they are the same ranks with suits that differ in the same places. */
  alike(h, a, b) {
    const kind = (m) => { const s = []; return [...h].filter((c, i) => m >> i & 1).map((c) => { if (!s.includes(c & 3)) s.push(c & 3); return `${c >> 2}.${s.indexOf(c & 3)}`; }).join(); };
    return a === b || kind(a) === kind(b);
  }

  legal(stage, node) { return stage & 1 ? 31 : super.legal(stage, node); }

  game(s) { return s.pre * 9 + cat((s.d1 / 5) | 0) * 3 + cat(s.d1 % 5); }

  missing() { return false; }

  /** x: the file, or folded, as a site's visitors have it: 13 MB in memory, not 75. */
  addGame(g, f) {
    const folded = f instanceof Folded; const x = folded ? f.x : f; const to = folded ? f.at : null; const size = folded ? f.size : f.length; const head = folded ? f.slice(0, 64) : f.subarray(0, 64); const keys = head[63]; const half = 3 * NC / 2; const at = [64]; at.push(at[0] + 144 * 26 * half); at.push(at[1] + keys * 16 * 4 * 5 * half);
    if (at[2] + keys * 16 * 9 * 26 * NC / 2 !== size) throw new Error('part of the solve is damaged');
    const t = { x, to, at, head }; this.games.set(g, t); return t;
  }

  probs(s, stage, node, cls) {
    if (stage < 2) { super.probs(s, stage, node, cls); return; }
    const { p } = this; const c = cls % NC; const draws = stage >> 1; const w = stage === 6 ? c : version((cls / NC) | 0, draws) * NC + c; const W = stage === 6 ? NC : 3 * NC; p.fill(0);
    const acts = stage & 1 ? null : ROW[node]; const n = acts ? 3 : 5; let x; let at; let each = 0;
    if (stage < 4) {
      if (stage === 2) { x = this.second; at = (s.pre * 25 + s.d1) * 26 * W; } else { x = this.third; at = (((s.pre * 25 + s.d1) * 9 + s.r1) * 5 + (node ? 1 + min(node - 1, 3) : 0)) * 5 * W; }
      for (let a = 0; a < n; a += 1) { const r = acts ? acts[a] : a; if (r >= 0) p[a] = x[at + r * W + w] / 255; } return;
    }
    const g = this.game(s); let t = this.games.get(g); if (!t) { if (!this.fetch) throw new Error('this part of the solve is not loaded'); t = this.addGame(g, this.fetch(g)); }
    x = t.x; each = W / 2; const { to, head } = t;
    if (stage === 4) at = t.at[0] + (s.r1 * 16 + s.d2) * 26 * each;
    else {
      const aggr = [0, 1, 2, 1, 2, 2, 1, 2, 1][s.r2]; const k = head[aggr ? 6 + (s.c - 3) * 2 + 1 + aggr : s.c - 1];
      at = stage === 5 ? t.at[1] + ((k * 16 + s.d2) * 4 + (node ? 1 + min(node - 1, 2) : 0)) * 5 * each : t.at[2] + ((k * 16 + s.d2) * 9 + s.d3) * 26 * each;
    }
    const shift = (w & 1) << 2; at += w >> 1;
    for (let a = 0; a < n; a += 1) { const r = acts ? acts[a] : a; if (r >= 0) { const i = at + r * each; p[a] = (x[to ? to[i >> 6] * 64 + (i & 63) : i] >> shift & 15) / 15; } }
  }
}
