/**
 * Badeucey and badacey for the trainer: half the pot to the best low hand, half to the best badugi.
 *
 * The betting and the drawing rounds are those of 2-7, so engine.js does the rest. Suits are part of every hand, so
 * hands are looked up by the cards they hold: gpu/split_tables.py makes the tables, and gpu/limit-pack.mjs what this reads. Those files are
 * laid out as 2-7's, hands of a kind (gpu/fold-badeucey.bin) sharing a row. gpu/draft.mjs's older ones have groups after the first draw.
 */
import { ACTS, HEAD, ROW, Solve } from './engine.js';

const C = Array.from({ length: 53 }, () => new Int32Array(6)); for (let n = 0; n < 53; n += 1) for (let k = 0; k < 6; k += 1) C[n][k] = k === 0 ? 1 : n === 0 ? 0 : C[n - 1][k - 1] + C[n - 1][k];
const { min } = Math; const half = (n) => (n + 1) >> 1;

export class Split extends Solve {
  /** `early` is early.bin. `fetch` may load a game on the spot. */
  constructor(early, fetch = null) {
    super(null, null, fetch); this.size = 5; if (!early) return; // three.js reads its own files
    let at = 32; const [, , NC, B3, B4, B6, RAW] = new Uint32Array(early.buffer, early.byteOffset, 8);
    const take = (n, Kind = Uint16Array) => { const size = n * Kind.BYTES_PER_ELEMENT; const t = new Kind(early.buffer.slice(early.byteOffset + at, early.byteOffset + at + size)); at += size; return t; };
    Object.assign(this, { NC, B3, B4, B6, size: 5, cid: take(RAW), strength: take(NC), badugi: take(NC), bk3: take(NC), bk4: take(NC), group: take(NC), kept: take(RAW * 12, Uint8Array) });
    this.whole = early.length !== at + 396 * NC; const rows = this.whole ? take(4, Uint32Array) : [NC];
    if (this.whole) { this.rank = take(NC); this.group = take(NC); [this.NC] = rows; } else this.rank = Uint16Array.from({ length: NC }, (_, c) => c);
    Object.assign(this, { worth: take(132 * rows[0], Int16Array), early: take(132 * rows[0], Uint8Array) });
    if (at !== early.length) throw new Error('part of the solve is damaged');
    if (this.whole) { this.widths(this.NC, rows[2], this.bk4); return; }
    this.col = [this.rank, this.rank, this.rank, this.bk3, this.bk4, this.bk4, this.group]; this.across = [0, 0, NC, B3, B4, B4, B6].map(half);
  }

  static at(h, o) { return h[o] + C[h[o + 1]][2] + C[h[o + 2]][3] + C[h[o + 3]][4] + C[h[o + 4]][5]; }

  /** Sorts five cards in place and returns their class. */
  classify(h, o) {
    for (let i = 1; i < 5; i += 1) { const x = h[o + i]; let j = i; for (; j && h[o + j - 1] > x; j -= 1) h[o + j] = h[o + j - 1]; h[o + j] = x; }
    return this.cid[Split.at(h, o)];
  }

  /** The hand must be sorted, as classify() leaves it. */
  keepFor(stage, cls, k, h, o = 0) { return k === 0 ? 31 : k > 4 ? 0 : this.kept[(Split.at(h, o) * 3 + (stage >> 1)) * 4 + k - 1]; }

  /** Two sets of cards kept come to the same if they are the same ranks with suits that differ in the same places. */
  alike(h, a, b) {
    const kind = (m) => { const s = []; return [...h].filter((c, i) => m >> i & 1).map((c) => { if (!s.includes(c & 3)) s.push(c & 3); return `${c >> 2}.${s.indexOf(c & 3)}`; }).join(); };
    return a === b || kind(a) === kind(b);
  }

  /** Each half on its own: the low hand, then the badugi. */
  halves(a, b) { return [Math.sign(this.strength[b] - this.strength[a]), Math.sign(this.badugi[b] - this.badugi[a])]; }

  wins(a, b) { const [x, y] = this.halves(a, b); return (x + y) / 2; }

  addGame(g, x) {
    if (this.whole) return super.addGame(g, x);
    const ix = new Uint16Array(x.buffer.slice(x.byteOffset, x.byteOffset + HEAD)); const n = new Uint32Array(ix.buffer, HEAD - 12, 3); const w = this.across; const at = [0, 0, HEAD];
    at[3] = at[2] + 16 * w[2]; at[4] = at[3] + 225 * w[3]; at[5] = at[4] + n[0] * 16 * w[4]; at[6] = at[5] + n[1] * 20 * w[5];
    if (at[6] + n[2] * 16 * w[6] !== x.length) throw new Error('part of the solve is damaged');
    const t = { x, at, ix }; this.games.set(g, t); return t;
  }

  probs(s, stage, node, cls) {
    if (stage < 2 || this.whole) { super.probs(s, stage, node, cls); return; }
    const { p } = this; const g = this.game(s); let t = this.games.get(g); if (!t) { if (!this.fetch) throw new Error('this part of the solve is not loaded'); t = this.addGame(g, this.fetch(g)); }
    const h = this.col[stage][cls]; const w = this.across[stage]; const i = Solve.place(t, s, stage); const shift = (h & 1) << 2; let left = 15;
    if (stage & 1) {
      const nd = node ? 1 + min(node - 1, stage === 3 ? 3 : 2) : 0; let at = t.at[stage] + (i * (stage === 3 ? 25 : 20) + nd * 5) * w + (h >> 1);
      for (let a = 0; a < 5; a += 1) { const q = t.x[at] >> shift & 15; p[a] = q / 15; left -= q; at += w; } p[5] = left / 15; return;
    }
    const acts = ACTS[node]; const last = acts.length - 1; let at = t.at[stage] + (i * 16 + ROW[node]) * w + (h >> 1); p[0] = 0; p[2] = 0;
    for (let j = 0; j < last; j += 1) { const q = t.x[at] >> shift & 15; p[acts[j]] = q / 15; left -= q; at += w; } p[acts[last]] = left / 15;
  }
}
