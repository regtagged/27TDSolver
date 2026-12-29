/**
 * Plays heads-up limit 2-7 triple draw against the GPU solve, and prices decisions.
 *
 * It runs in a browser or in node. gpu/shrink.cpp makes its data from a solve by
 * gpu/full.cu, and trainer/pack.js zips it: play up to the first draw with what every
 * choice there is worth on real cards, then 75 games, one for each raise line and pair
 * of first draws. Only the game being played has to be loaded.
 *
 * A price is what an action wins on average against the hands the opponent would
 * really hold here. Those are tracked as a weighted crowd of sampled hands,
 * reweighted by every action and draw the opponent makes.
 *
 * Seat 0 is the big blind, seat 1 the button. The layout is shrink.cpp's.
 */
import { solveRiver } from './river.js';
import { catches, Cell, DRAWS, fair, learn, meets } from './draw.js';

const NO = -99;
const PRE = {
  who: [1, 0, 0, 1, 0, 1, 0, 1],
  next: [[-1, 1, 2], [NO, -2, 5], [-1, -3, 3], [-1, -4, 4], [-1, -5, NO], [-1, -6, 6], [-1, -7, 7], [-1, -8, NO]],
  foldPay: [0.5, 1, 1, 2, 3, 1, 2, 3],
  linePay: [1, 2, 3, 4, 2, 3, 4],
  level: [1, 1, 2, 3, 4, 2, 3, 4],
};
export const POST = {
  who: [0, 1, 1, 0, 1, 0, 0, 1, 0, 1],
  next: [[NO, 1, 2], [NO, -2, 6], [-1, -3, 3], [-1, -4, 4], [-1, -5, 5], [-1, -6, NO], [-1, -7, 7], [-1, -8, 8], [-1, -9, 9], [-1, -10, NO]],
  foldPay: [0, 0, 0, 1, 2, 3, 0, 1, 2, 3],
  linePay: [0, 1, 2, 3, 4, 1, 2, 3, 4],
  level: [0, 0, 1, 2, 3, 4, 1, 2, 3, 4],
  aggr: [0, 1, 2, 1, 2, 2, 1, 2, 1],
};
// Where each betting decision's rows start in a table, and its choices. The last is not stored.
export const ROW = [0, 1, 2, 4, 6, 8, 9, 11, 13, 15];
export const ACTS = POST.next.map((x) => [0, 1, 2].filter((a) => x[a] !== NO));
const I4 = 144; const I5 = 1296; const I6 = 11664; export const HEAD = 2 * (I4 + I5 + I6) + 12;

const CHOOSE = Array.from({ length: 20 }, () => new Int32Array(6));
for (let n = 0; n < 20; n += 1) {
  for (let k = 0; k < 6; k += 1) CHOOSE[n][k] = k === 0 ? 1 : n === 0 ? 0 : CHOOSE[n - 1][k - 1] + CHOOSE[n - 1][k];
}
const IDX = new Int32Array(65);
for (let r = 0; r < 13; r += 1) for (let i = 0; i < 5; i += 1) IDX[r * 5 + i] = CHOOSE[r + i][i + 1];

export const actionsAt = (stage) => (stage & 1 ? 6 : 3);
const roundAt = (stage) => (stage ? POST : PRE);
const min = (a, b) => (a < b ? a : b);
const max = Math.max;

/**
 * A game as it is kept in memory. Unzipped it is some 120 MB, mostly rows that repeat, so it
 * is cut into 64-byte blocks and each different one is kept once. Takes the bytes in pieces.
 */
export class Folded {
  constructor(size) {
    this.size = size; this.at = new Uint32Array(Math.ceil(size / 64)); this.n = 0; this.kept = 0; this.fill = 0;
    this.words = new Uint32Array(16 << 14); this.table = new Int32Array(1 << 16).fill(-1);
    this.wait = new Uint8Array(1 << 16); this.wait32 = new Uint32Array(this.wait.buffer);
  }

  add(bytes) {
    if (this.n * 64 + this.fill + bytes.length > this.size) throw new Error('part of the solve is damaged');
    for (let i = 0; i < bytes.length;) {
      const k = min(bytes.length - i, this.wait.length - this.fill); this.wait.set(bytes.subarray(i, i + k), this.fill); this.fill += k; i += k;
      if (this.fill === this.wait.length) this.flush();
    }
  }

  static hash(x, i) { let h = 0; for (let j = i; j < i + 16; j += 1) { h = Math.imul(h ^ x[j], 0x9e3779b1); h ^= h >>> 15; } return h; }

  flush() {
    const x = this.wait32; const blocks = Math.ceil(this.fill / 64); this.wait.fill(0, this.fill, blocks * 64); this.fill = 0;
    for (let b = 0; b < blocks; b += 1) {
      if (this.kept * 2 >= this.table.length) {
        this.table = new Int32Array(this.table.length * 2).fill(-1); const mask = this.table.length - 1;
        for (let k = 0; k < this.kept; k += 1) { let s = Folded.hash(this.words, k * 16) & mask; while (this.table[s] >= 0) s = (s + 1) & mask; this.table[s] = k; }
      }
      const mask = this.table.length - 1; let s = Folded.hash(x, b * 16) & mask; let k;
      for (; (k = this.table[s]) >= 0; s = (s + 1) & mask) { let j = 0; while (j < 16 && this.words[k * 16 + j] === x[b * 16 + j]) j += 1; if (j === 16) break; }
      if (k < 0) {
        k = this.kept; this.kept += 1; this.table[s] = k;
        if (this.kept * 16 > this.words.length) { const more = new Uint32Array(this.words.length * 2); more.set(this.words); this.words = more; }
        this.words.set(x.subarray(b * 16, b * 16 + 16), k * 16);
      }
      this.at[this.n] = k; this.n += 1;
    }
  }

  done() {
    const short = this.n * 64 + this.fill !== this.size; this.flush(); if (short) throw new Error('part of the solve is damaged');
    this.x = new Uint8Array(this.words.buffer.slice(0, this.kept * 64)); this.words = null; this.table = null; this.wait = null; this.wait32 = null; return this;
  }

  slice(from, to) { const o = new Uint8Array(to - from); for (let i = from; i < to; i += 1) o[i - from] = this.x[this.at[i >> 6] * 64 + (i & 63)]; return o; }
}

export class Solve {
  /** `abs` is gpu/abs.bin, `early` play up to the first draw. `fetch` may load a game on the spot. */
  constructor(abs, early, fetch = null) {
    this.fetch = fetch; this.games = new Map();
    this.p = new Float64Array(6);
    this.w = new Uint8Array(10);
    this.seed = (Math.random() * 2 ** 31) | 0;
    this.lo = 0; // cards gone, 26 to a word
    this.hi = 0;
    if (!abs) return; // another game: badugi.js
    const u16 = (from, n) => new Uint16Array(abs.buffer.slice(abs.byteOffset + from, abs.byteOffset + from + 2 * n));
    const [NC, B3, B4, B6] = new Uint32Array(abs.buffer.slice(abs.byteOffset, abs.byteOffset + 16));
    Object.assign(this, { NC, B3, B4, B6, size: 5, plain: NC === 6175 }); // plain: A-5, where a hand is its ranks alone, the ace lowest
    let at = 16;
    const take = (n) => { const t = u16(at, n); at += 2 * n; return t; };
    this.cid = take(12376);
    this.strength = take(NC);
    at += 6 * NC;
    this.keep = abs.slice(at, at + 18 * NC);
    // Tables run from the strongest hand to the weakest.
    this.rank = new Uint16Array(NC); [...this.strength.keys()].sort((a, b) => this.strength[a] - this.strength[b]).forEach((c, i) => { this.rank[c] = i; });
    const e = early.slice(); const [nc, fb] = new Uint32Array(e.buffer, 0, 2);
    const most = 8 + 134 * NC + 264 * NC; const five = e.length === most + 2 * NC; // five: hands go by group in the last draw as well (gpu/limit-pack.mjs)
    if (nc !== NC || (e.length !== most && !five)) throw new Error('the solve does not match abs.bin');
    this.group = new Uint16Array(e.buffer, 8, NC); this.early = e.subarray(8 + 2 * NC, 8 + 134 * NC); this.worth = new Int16Array(e.buffer, 8 + 134 * NC, 132 * NC);
    this.widths(NC, fb, five ? new Uint16Array(e.buffer.slice(most)) : null);
  }

  /** Bytes in a row of each round's tables: hands before the last draw, groups after it, and in it if `five` has each class's. */
  widths(n, groups, five) { this.wide = (n + 1) >> 1; this.thin = (groups + 1) >> 1; this.five = five; this.wide5 = five ? (five.reduce((a, b) => max(a, b), 0) + 2) >> 1 : this.wide; }

  /** xorshift, kept here so the same seed replays the same cards. */
  rnd() {
    let x = this.seed | 0 || 1;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this.seed = x;
    return (x >>> 0) / 4294967296;
  }

  /** Sorts five cards in place and returns their class. */
  classify(h, o) {
    for (let i = 1; i < 5; i += 1) {
      const x = h[o + i]; let j = i;
      for (; j && h[o + j - 1] > x; j -= 1) h[o + j] = h[o + j - 1];
      h[o + j] = x;
    }
    let at = 0; let flush = true; const suit = h[o] & 3;
    for (let i = 0; i < 5; i += 1) { const c = h[o + i]; at += IDX[(c >> 2) * 5 + i]; if ((c & 3) !== suit) flush = false; }
    return this.cid[flush ? at + 6188 : at];
  }

  /** Which game play is in once the first draw is made. */
  game(s) { return s.pre * 25 + s.d1; }

  addGame(g, raw) {
    let f = raw; if (!(raw instanceof Folded)) { f = new Folded(raw.length); f.add(raw); f.done(); }
    const head = f.slice(0, HEAD); const n = new Uint32Array(head.buffer, HEAD - 12, 3); const { wide, wide5, thin } = this;
    const at = [0, 0, HEAD]; at[3] = at[2] + 16 * wide; at[4] = at[3] + 9 * 25 * wide; at[5] = at[4] + n[0] * 16 * wide; at[6] = at[5] + n[1] * 20 * wide5;
    if (at[6] + n[2] * 16 * thin !== f.size) throw new Error('part of the solve is damaged');
    const t = { x: f.x, to: f.at, at, ix: new Uint16Array(head.buffer, 0, I4 + I5 + I6) }; this.games.set(g, t); return t;
  }

  /** The table for a history, or the most alike one kept: then the top bit is set. */
  static place(t, s, stage) {
    if (stage < 4) return stage === 3 ? s.r1 : 0;
    let i = s.r1 * 16 + s.d2; if (stage > 4) i = i * 9 + s.r2; if (stage > 5) i = i * 9 + s.d3;
    return t.ix[i + (stage > 4 ? I4 : 0) + (stage > 5 ? I5 : 0)];
  }

  /** True where this history was left out of the download. */
  missing(s) { const t = s.stage > 3 && s.stage < 7 && this.games.get(this.game(s)); return !!t && Solve.place(t, s, s.stage) > 0x7fff; }

  /** Row of `early` and `worth` for the first choice of a decision up to the first draw. */
  first(s, stage, node) { return stage ? 24 + (s.pre * 6 + (node ? 1 + min(node - 1, 4) : 0)) * 6 : node * 3; }

  legal(stage, node) {
    if (stage & 1) return 63;
    if (stage === 0 && node === 0) return 5;
    const x = roundAt(stage).next[node];
    return (x[0] !== NO ? 1 : 0) | 2 | (x[2] !== NO ? 4 : 0);
  }

  /** Fills this.p with how often this hand takes each action. */
  probs(s, stage, node, cls) {
    const { p } = this; const n = actionsAt(stage);
    if (stage < 2) {
      const at = this.first(s, stage, node) * this.NC + this.rank[cls]; const m = this.legal(stage, node); let z = 0; let k = 0;
      for (let a = 0; a < n; a += 1) { p[a] = m >> a & 1 ? this.early[at + a * this.NC] : 0; z += p[a]; k += m >> a & 1; }
      for (let a = 0; a < n; a += 1) p[a] = z ? p[a] / z : m >> a & 1 ? 1 / k : 0;
      return;
    }
    const g = s.pre * 25 + s.d1; let t = this.games.get(g);
    if (!t) { if (!this.fetch) throw new Error('this part of the solve is not loaded'); t = this.addGame(g, this.fetch(g)); }
    const h = stage === 6 ? this.group[cls] : stage === 5 && this.five ? this.five[cls] : this.rank[cls]; const row = stage === 6 ? this.thin : stage === 5 ? this.wide5 : this.wide; const i = Solve.place(t, s, stage) & 0x7fff; const shift = (h & 1) << 2; let left = 15;
    if (stage & 1) {
      const nd = node ? 1 + min(node - 1, stage === 3 ? 3 : 2) : 0; let at = t.at[stage] + (i * (stage === 3 ? 25 : 20) + nd * 5) * row + (h >> 1);
      for (let a = 0; a < 5; a += 1) { const q = t.x[t.to[at >> 6] * 64 + (at & 63)] >> shift & 15; p[a] = q / 15; left -= q; at += row; }
      p[5] = left / 15; return;
    }
    const acts = ACTS[node]; const last = acts.length - 1; let at = t.at[stage] + (i * 16 + ROW[node]) * row + (h >> 1); p[0] = 0; p[2] = 0;
    for (let j = 0; j < last; j += 1) { const q = t.x[t.to[at >> 6] * 64 + (at & 63)] >> shift & 15; p[acts[j]] = q / 15; left -= q; at += row; }
    p[acts[last]] = left / 15;
  }

  /** probs() for a hand that has held the cards lo and hi: from the book of late rounds, where the spot is in it. */
  chances(s, stage, node, cls, lo, hi) {
    const spot = stage > 3 && this.book ? this.book.at(s, stage) : null; if (!spot) { this.probs(s, stage, node, cls); return; }
    this.book.describe(spot, stage, stage & 1 ? Number(node > 0) : POST.who[node], cls, lo, hi); this.book.play(spot, stage, node, this.p);
  }

  pick(n) {
    let u = this.rnd(); let last = 0;
    for (let a = 0; a < n; a += 1) if (this.p[a] > 0) { last = a; u -= this.p[a]; if (u < 0) return a; }
    return last;
  }

  card() {
    for (;;) {
      const c = (this.rnd() * 52) | 0;
      if (c < 26) { if (!(this.lo >> c & 1)) { this.lo |= 1 << c; return c; } } else if (!(this.hi >> (c - 26) & 1)) { this.hi |= 1 << (c - 26); return c; }
    }
  }

  /** Replaces what `keep` does not hold on to; returns the new class. */
  redraw(h, o, keep, was) {
    const base = this.threw(h, o, keep, was); for (let i = 0; i < this.size; i += 1) if (!(keep >> i & 1)) h[o + i] = this.card();
    return this.classify(h, o, base);
  }

  /** What a hand's class has to remember of what is thrown here, for classify(). Nothing in 2-7. */
  threw() { return 0; }

  /** Which cards to hold on to when drawing `k`, as bits. In 2-7 the class says it all. */
  /**
   * Which cards to hold on to when drawing k, a bit each. The table knows ranks only. Of a pair it keeps one, and with the hand in h
   * from o on, that is never the one that leaves three or four of a single suit: that alone can cost a big blind.
   */
  keepFor(stage, cls, k, h = null, o = 0) {
    const m = this.keep[((stage >> 1) * this.NC + cls) * 6 + k]; if (!h || k < 1 || k > 2 || !this.oneSuit(h, m, o)) return m;
    for (let i = 0; i < 5; i += 1) if (m >> i & 1) for (let j = 0; j < 5; j += 1) if (!(m >> j & 1) && h[o + j] >> 2 === h[o + i] >> 2) return m ^ (1 << i | 1 << j);
    return m;
  }

  /** Whether the three or more cards kept are all of one suit, where that matters. */
  oneSuit(h, m, o = 0) { if (this.plain) return false; let n = 0; let suit = -1; for (let i = 0; i < 5; i += 1) if (m >> i & 1) { const s = h[o + i] & 3; if (n && s !== suit) return false; suit = s; n += 1; } return n > 2; }

  /** Whether holding on to `a` or `b` of a hand comes to the same thing. */
  alike(h, a, b) { const ranks = (m) => [...h].filter((c, i) => m >> i & 1).map((c) => c >> 2).join(); return ranks(a) === ranks(b) && this.oneSuit(h, a) === this.oneSuit(h, b); }

  static endRound(s, stage, line) {
    const r = roundAt(stage);
    s.c += r.linePay[line] * (stage >= 4 ? 2 : 1);
    if (stage === 0) s.pre = line - 1;
    else if (stage === 2) s.r1 = line;
    else if (stage === 4) s.r2 = line;
  }

  static setDraws(s, d, bb, btn) {
    if (d === 0) s.d1 = min(bb, 4) * 5 + min(btn, 4);
    else if (d === 1) s.d2 = min(bb, 3) * 4 + min(btn, 3);
    else s.d3 = min(bb, 2) * 3 + min(btn, 2);
  }

  static paid(s, stage, node) { return s.c + roundAt(stage).foldPay[node] * (stage >= 4 ? 2 : 1); }

  /**
   * Plays on from a decision, with this.w holding both hands (big blind first) and
   * lo/hi the cards gone. `first` is the action taken now, or -1 for none, and
   * `keep` what it holds on to if it is a draw. `was` is both hands' classes. Returns what seat `me` wins over
   * the whole hand.
   */
  playOut(from, me, first, keep, was = [this.classify(this.w, 0), this.classify(this.w, this.size)]) {
    const s = { ...from }; const h = this.w;
    const z = this.size; let c0 = was[0]; let c1 = was[1];
    let { stage, node, bb } = s; let forced = first;
    for (; stage < 7; stage += 1) {
      if (stage & 1) {
        for (let seat = node ? 1 : 0; seat < 2; seat += 1) {
          const cls = seat ? c1 : c0; let k; let m;
          if (forced >= 0) { k = forced; m = keep; forced = -1; } else {
            this.probs(s, stage, seat ? 1 + bb : 0, cls);
            k = this.pick(6); m = this.keepFor(stage, cls, k, h, seat * z);
          }
          const now = k ? this.redraw(h, seat * z, m, cls) : cls;
          if (seat) { c1 = now; Solve.setDraws(s, stage >> 1, bb, k); } else { c0 = now; bb = k; }
        }
      } else {
        const r = roundAt(stage);
        for (;;) {
          const seat = r.who[node]; let a;
          if (forced >= 0) { a = forced; forced = -1; } else {
            this.probs(s, stage, node, seat ? c1 : c0); a = this.pick(3);
          }
          const nx = r.next[node][a];
          if (nx === -1) { const x = Solve.paid(s, stage, node); return seat === me ? -x : x; }
          if (nx < 0) { Solve.endRound(s, stage, -nx - 2); break; }
          node = nx;
        }
      }
      node = 0;
    }
    return this.wins(me ? c1 : c0, me ? c0 : c1) * s.c;
  }

  /** Who has the better of two hands, by class: 1 the first, -1 the second, 0 neither. In between where the pot is split (split.js). */
  wins(a, b) { const x = this.strength[a]; const y = this.strength[b]; return x < y ? 1 : x > y ? -1 : 0; }
}

export const start = () => ({ stage: 0, node: 0, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0, bb: 0 });
const CROWD = 150000;
// Options this close in EV (big blinds), or closer than the estimate can tell apart, count as
// equal. Only those are ever mixed; the stored strategy says how much.
const CLOSE = 0.05;
// A play made with less than this share of a player's whole range is one the solve has
// hardly met. Its answers to it are untrained, so the play looks far better than it is.
const RARE = 0.01;
// Lines met less often than this are thinly trained too. Over 2,030 decisions the solve's own
// plays gave up 0.01 bb each in lines above one hand in 1,000, and 0.1 to 0.3 below this.
const THIN_LINE = 1e-4;
const CROWD_MINE = 30000;
// The last betting round is solved during the hand: hands a side, and how many more of the
// opponent's learn beside them, to price the player's options against.
// Hands a side the last draw is solved from, and passes: gpu/lastdraw.cpp has what these cost and lose.
const LAST = 4000; const LAST_PASSES = 20; const LAST_NOISE = 0.03; const CARD_NOISE = 0.015;
// The same on a graphics card, which does more hands in less time, and the bets before that draw.
// Fewer hands do not just make those bets noisier: each side then learns the other's few hands.
// Passes come in twos: while the player waits, and when solving ahead of them (worker.js). gpu/late.mjs has what each gives up.
const LAST_GPU = 24000; const LAST_GPU_PASSES = [90, 150]; const TURN = 24000; const TURN_PASSES = [60, 120]; const TURN_NOISE = 0.02; const BUDGET = [9000, 40000];
// On a slow card (device() in turn.js) the work goes in slices that nobody waits for, so it may take longer.
const SLOW_BUDGET = 90000;
// When a solve is worth playing from while it goes on, by round. From stored play that gives up 12 bb/100, 45 passes of the last draw got to 1.9 and 150 to 0.7.
const EARLY = { 6: 48 };
// Before the last draw is over a full solve takes long to set up as well, so a small one of its own comes first: hands, passes.
const SUITS = [0, 1, 2, 3].flatMap((a) => [0, 1, 2, 3].flatMap((b) => [0, 1, 2, 3].flatMap((c) => (a === b || a === c || b === c ? [] : [[a, b, c, 6 - a - b - c]]))));
const QUICK = { 4: [6000, 24], 5: [8000, 40] };
const RIVER = 4000; const RIVER_CROWD = 8000;
// And on a graphics card.
const RIVER_GPU = 40000; const RIVER_GPU_PASSES = [150, 150]; const RIVER_GPU_CROWD = 16000; const RIVER_GPU_NOISE = 0.02;
// The hands are sampled, so solving the same spot again moves the gap between two plays: by about
// this share of what each side has in. A play is solved up to RETRIES times before it is called a mistake.
const RIVER_NOISE = 0.05; const RETRIES = 4;
// Separate groups of sampled opponents, compared to see how sure a price is.
const GROUPS = 40;
const popcount = (x) => { let n = 0; for (let y = x; y; y &= y - 1) n += 1; return n; };
// turn.js keeps draws by hand, then by what the big blind drew; the last draw is kept here the other way round, and the big blind's just by hand.
const bigBlinds = (x) => { const o = new Float32Array(x.length / DRAWS); for (let i = 0; i < o.length; i += DRAWS) for (let k = 0; k < DRAWS; k += 1) o[i + k] = x[i * DRAWS + k]; return o; };
const byDraw = (x, n) => { const o = new Float32Array(x.length); for (let i = 0; i < n; i += 1) for (let b = 0; b < DRAWS; b += 1) for (let k = 0; k < DRAWS; k += 1) o[(b * n + i) * DRAWS + k] = x[(i * DRAWS + b) * DRAWS + k]; return o; };
const bits = (cards) => { let lo = 0; let hi = 0; for (const c of cards) if (c < 26) lo |= 1 << c; else hi |= 1 << (c - 26); return [lo, hi]; };

// The play to make is the one made most among equals, so it can be a little below the top. A play worth no less than it is as good.
const evenWith = (opts, ref, tested) => { for (const o of opts) if (!o.close && !o.unsure && o.ev >= opts[ref].ev) { o.close = tested(o); o.unsure = !o.close; } };

const v0 = (solve) => { solve.lo = 0; solve.hi = 0; };

/**
 * Whether the player's first choice before the draw is one to drill. want: 'vpip' for hands the solve never folds there, 'close' for those
 * and the ones it only sometimes folds or that lose at most NEAR big blinds by playing, anything else for every hand.
 */
const NEVER = 0.02; const NEAR = 0.1;
export function drills(deal, want) {
  if (want !== 'vpip' && want !== 'close') return true; const opts = deal.options(); const fold = opts.findIndex((o) => o.label === 'Fold');
  if (fold < 0 || opts[fold].freq < NEVER) return true; if (want === 'vpip') return false; if (opts[fold].freq < 1 - NEVER) return true;
  const told = (deal.now ?? deal).toldWorth(opts.map((o) => o.a)); return told.some((x, i) => i !== fold && x >= told[fold] - NEAR);
}

export class Deal {
  /** `cards` fixes the player's hand, for tests and for replaying a spot. */
  constructor(solve, me, cards = null) {
    this.v = solve; this.me = me; this.s = start(); this.log = []; this.over = null;
    solve.lo = 0; solve.hi = 0;
    if (cards) [solve.lo, solve.hi] = bits(cards);
    const deal = () => { const h = new Uint8Array(solve.size); for (let i = 0; i < h.length; i += 1) h[i] = solve.card(); return h; };
    const mine = cards ? Uint8Array.from(cards) : deal();
    [this.lo, this.hi] = bits(mine); // cards the player has seen
    this.hands = [];
    this.hands[me] = mine; this.hands[1 - me] = deal();
    this.goneLo = solve.lo; this.goneHi = solve.hi; // cards really gone
    this.cls = [0, 1].map((p) => solve.classify(this.hands[p], 0));
    this.dealt = [this.lo, this.hi]; this.past = []; this.path = []; this.river = null; this.last = null; this.turn = null; this.deep = false; this.gpu = null; this.tried = false; this.tried4 = false; this.tried6 = false; this.hasty = 0; this.decks = 1; // to sample more opponents later
    this.crowd();
    // What the player could hold as far as the opponent knows, playing the solve.
    const n = CROWD_MINE; const z = solve.size; this.range = { h: new Uint8Array(n * z), cl: new Uint16Array(n), lo: new Int32Array(n), hi: new Int32Array(n), wt: new Float64Array(n).fill(1 / n) };
    for (let i = 0; i < n; i += 1) {
      v0(solve); for (let j = 0; j < z; j += 1) this.range.h[i * z + j] = solve.card();
      this.range.cl[i] = solve.classify(this.range.h, i * z); this.range.lo[i] = solve.lo; this.range.hi[i] = solve.hi;
    }
    this.left = false; // true once the player has made a play the solve hardly ever makes
    this.far = false; // true where the solve was trimmed and a similar history stands in
    this.reach = 1; // how often both sides' choices so far lead here
  }

  /** The hand as plain data, so that another worker can carry on with it: all but the solve and the graphics card. */
  pack() { const { v, gpu, quit, clear, tell, hold, have, ...x } = this; return x; }
  static unpack(solve, x) { return Object.assign(Object.create(Deal.prototype), x, { v: solve, gpu: null }); }

  /** What the book has for this spot. One that is not of every spot gives way to a full solve made during the hand. */
  get noted() { const { stage } = this.s; return this.quick && stage > 3 && stage < 7 && (this.v.book.whole || !this.solved) ? this.v.book.at(this.s) : null; }

  /** Playing from the book: nothing is solved while the player waits. */
  get quick() { return !!this.v.book && !this.exact; }

  /** Whether the last bets are solved in full by another worker though the book has them. */
  get behind() { return !!this.aside && !!this.v.book && !this.v.book.whole; }

  /** Notes whether the solve was trimmed here, with nothing better to go by. */
  astray() { if (!this.far && !this.study && this.v.missing(this.s) && !this.noted) this.far = true; return this.far; }

  /** Whether the round the hand is in was solved during it. */
  get solved() { const { stage } = this.s; return !!(stage === 4 ? this.turn : stage === 5 ? this.last : this.river); }

  /** Keeps the hand as it is when a round starts that is worth solving in full while the player thinks. */
  note() {
    const { s } = this; this.mark = null; if (this.v.book?.crowd && this.noted) this.thin(this.v.book.crowd); if (!this.noted && !(this.deep && s.stage > 3) || s.stage > 5 || this.left || this.far) return; const { me, lo, hi, goneLo, goneHi, dealt, reach } = this;
    this.mark = { me, lo, hi, goneLo, goneHi, dealt, reach, s: { ...s }, hands: this.hands.map((h) => h.slice()), cls: [...this.cls], path: this.path.slice() };
  }

  /** Leaves a fair sample of `n` hands on each side: looking a hand up among saved ones takes some 20 us, and every choice looks them all up. */
  thin(n) {
    const pick = (wt, have) => { const o = new Uint32Array(n); const u = Math.random(); let i = 0; let at = wt[0]; for (let j = 0; j < n; j += 1) { while (i < have - 1 && at < (j + u) / n) { i += 1; at += wt[i]; } o[j] = i; } return o; }; const z = this.v.size; const cut = (h, by) => { const o = new Uint8Array(n * z); by.forEach((i, j) => o.set(h.subarray(i * z, i * z + z), j * z)); return o; };
    if (this.n > n) { const by = pick(this.wt, this.n); Object.assign(this, { h: cut(this.h, by), cl: Uint16Array.from(by, (i) => this.cl[i]), plo: Int32Array.from(by, (i) => this.plo[i]), phi: Int32Array.from(by, (i) => this.phi[i]), wt: new Float64Array(n).fill(1 / n), n }); }
    const r = this.range; if (r && r.wt.length > n) { const by = pick(r.wt, r.wt.length); this.range = { h: cut(r.h, by), cl: Uint16Array.from(by, (i) => r.cl[i]), lo: Int32Array.from(by, (i) => r.lo[i]), hi: Int32Array.from(by, (i) => r.hi[i]), wt: new Float64Array(n).fill(1 / n) }; }
  }

  /** The hand again from such a mark, to be solved in full: another worker can hold it. */
  static study(solve, mark, gpu) {
    const none = { over: null, river: null, last: null, turn: null, left: false, far: false, deep: true, tried: false, tried4: false, tried6: false, hasty: 0, decks: 1 };
    return Object.assign(Object.create(Deal.prototype), none, mark, { v: solve, gpu, s: { ...mark.s }, log: [], past: [], exact: true, study: true, done: 0, n: 200, wt: new Float64Array(0) });
  }

  /** Solves it. True if that worked. */
  async work(pool) { const { stage } = this.s; if (stage === 4) { if (this.gpu) await this.lastBets(); return !!this.turn; } await this.lastDraw(pool); return !!this.last; }

  /** Whether the round the hand is in is played from a solve that was cut short: how many passes it had, or 0. */
  get early() { const { stage } = this.s; return (stage === 4 ? this.turn : stage === 5 ? this.last : this.river)?.early || 0; }

  /** What such a solve found, for the hand it came from. */
  get found() { return this.handed(this); }
  handed({ turn = null, last = null }) { return { turn: turn && { ...turn, came: 1, wt: turn.wt.map((w) => w.map(() => 1 / w.length)) }, last }; }

  /** Goes on from a full solve of the round the hand is in, made while the player thought. */
  adopt(x) {
    const { s, reach, left, mark } = this; const steps = this.path.slice(mark.path.length); this.s = { ...mark.s }; this.done = 0; Object.assign(this, x);
    this.catchUp(steps); Object.assign(this, { s, reach, left, tried4: true, tried: this.tried || !!x.last });
  }

  /** Goes on to where the hand is now. steps: what has been done since the mark. */
  catchUp(steps) {
    for (const { seat, a } of steps.slice(this.done)) {
      const { s } = this; const four = s.stage === 4; const x = (four ? this.oftenBets(seat) : this.oftenDraws(seat))[a]; this.reach *= x; if (seat === this.me && x < RARE) this.left = true;
      if (four) { if (seat !== this.me) this.turn.came *= max(x, 1e-12); this.took4(seat, a); s.node = POST.next[s.node][a]; } else { s.bb = a; s.node = 1 + a; }
      this.done += 1;
    }
  }

  /** Prices here come from play that is too little trained to grade against. */
  get rough() { return this.left || this.far || this.reach < THIN_LINE; }

  /** The game that has to be loaded before play can go on, or null. */
  get wants() { const { s, v } = this; const g = v.game(s); return !this.over && s.stage > 1 && s.stage < 7 && !v.fetch && !v.games.has(g) ? g : null; }

  /** Every game needed to price a play before play is in one: only for odd discards at the first draw. */
  needs(a, keep) {
    const { s, v } = this; if (s.stage !== 1 || v.fetch) return [];
    const { main, odd } = this.doubts(a); const draws = new Set(odd.length ? [main, ...odd] : []); if (this.odd(a, keep)) draws.add(a);
    return [...new Set([...draws].flatMap((x) => { const k = min(x, 4); return this.me ? [min(s.bb, 4) * 5 + k] : [0, 1, 2, 3, 4].map((y) => k * 5 + y); }).map((d1) => v.game({ ...s, d1 })))];
  }

  /** What the solve says each number of cards is worth at the first draw. */
  toldWorth(as) { const { v } = this; const row = v.first(this.s, this.s.stage, this.s.node); return as.map((a) => v.worth[(row + a) * v.NC + v.rank[this.cls[this.me]]] / 500); }

  /**
   * First draws whose stored worth is not to be trusted. A hand the solve never plays so is grouped later with
   * better ones, so standing pat with junk can look better than drawing when on real cards it is far worse
   * (scripts/verify/pat-check.mjs). These are played out beside the solve's main play. a: what the player chose.
   */
  doubts(a) {
    if (this.s.stage !== 1) return { main: -1, odd: [] }; const { v, me } = this; v.probs(this.s, 1, this.s.node, this.cls[me]); const p = Array.from(v.p); const m = v.legal(1, this.s.node); const as = [0, 1, 2, 3, 4, 5].filter((x) => m >> x & 1); const told = this.toldWorth(as);
    let b = 0; as.forEach((x, j) => { if (p[x] > p[as[b]]) b = j; }); return { main: as[b], odd: as.filter((x, j) => p[x] < 0.02 && (told[j] > told[b] || x === 0 && a === 0 && told[j] > told[b] - 0.5)) };
  }

  /** Whether the player throws other cards than the solve would when drawing `a`. */
  odd(a, keep) {
    const { stage } = this.s; if (!(stage & 1)) return false;
    const mine = this.hands[this.me]; return !this.v.alike(mine, this.v.keepFor(stage, this.cls[this.me], a, mine, 0), keep);
  }

  /** How often the player's seat takes each action here, over every hand it could hold. */
  shares() {
    if (this.river) return this.often(this.me, this.s.node);
    if (this.turn && this.s.stage === 4) return this.oftenBets(this.me);
    if (this.last && this.s.stage === 5) return this.oftenDraws(this.me);
    const { v, range } = this; const { stage, node } = this.s; const n = actionsAt(stage); const out = new Float64Array(6);
    for (let i = 0; i < range.cl.length; i += 1) if (range.wt[i] > 0) { v.chances(this.s, stage, node, range.cl[i], range.lo[i], range.hi[i]); for (let a = 0; a < n; a += 1) out[a] += range.wt[i] * v.p[a]; }
    return out;
  }

  /** Narrows that range by the action just chosen. */
  follow(a) {
    const { v, range } = this; const { stage, node } = this.s; let z = 0;
    if (this.left) return;
    if (this.river) { const x = this.often(this.me, node)[a]; this.reach *= x; if (x < RARE) this.left = true; return; }
    if (this.turn && stage === 4) { const x = this.oftenBets(this.me)[a]; this.reach *= x; if (x < RARE) this.left = true; return; }
    if (this.last && this.s.stage === 5) { const x = this.oftenDraws(this.me)[a]; this.reach *= x; if (x < RARE || a > 2) this.left = true; return; }
    const w = range.wt.map((x, i) => { if (!(x > 0)) return 0; v.chances(this.s, stage, node, range.cl[i], range.lo[i], range.hi[i]); const y = x * v.p[a]; z += y; return y; });
    this.reach *= z;
    if (z < RARE) { this.left = true; return; }
    for (let i = 0; i < w.length; i += 1) {
      range.wt[i] = w[i] / z;
      if (stage & 1 && a && w[i] > 0) {
        v.lo = range.lo[i]; v.hi = range.hi[i];
        range.cl[i] = v.redraw(range.h, i * v.size, v.keepFor(stage, range.cl[i], a, range.h, i * v.size), range.cl[i]); range.lo[i] = v.lo; range.hi[i] = v.hi;
      }
    }
  }

  /**
   * `want` hands `seat` could hold going by what both players have seen, with every card held: what
   * the other side is up against. Null where the hand was not played from the start, or is too rare.
   */
  spread(seat, want) {
    const { v } = this; const got = []; let mass = 0; let held = 0; const all = new Float64Array(6).fill(1); const mine = this.path.filter((e) => e.seat === seat); const tell = (e) => ({ s: e.s, a: e.a, often: e.often ?? all, usual: e.usual ?? 0 });
    // Looking a hand up in a saved spot takes some 50 us and dealing one next to nothing: so hands are dealt until enough fit the bets before that, however rare those are, and only so many are looked up.
    const few = v.book?.few || 0; const cut = few ? mine.findIndex((e) => e.s.stage > 3) : -1; const early = cut < 0 ? mine : mine.slice(0, cut); const enough = cut < 0 ? want * 2 : few; const pools = v.pools ?? 6; const from = performance.now(); const patience = (v.patience ?? Infinity) * (cut < 0 ? Math.min(1, want / 24000) : 1); // a small solve is wanted soon
    for (let k = 0; k < pools && held < enough && (k < 6 || performance.now() - from < patience); k += 1) {
      const t = Object.create(Deal.prototype); t.v = v; t.lo = 0; t.hi = 0; t.crowd(50000);
      for (const e of early) if (t.n) t.see(tell(e));
      if (!t.n) continue;
      let q = 0; for (let i = 0; i < t.n; i += 1) q += t.wt[i] ** 2; held += 1 / q; mass += t.mass; got.push(t);
    }
    if (held < 400) return null;
    /** `n` of them in fair shares. */
    const pick = (from, z, n) => {
      const size = v.size; const o = Object.create(Deal.prototype); Object.assign(o, { v, lo: 0, hi: 0, mass: 1, n, h: new Uint8Array(n * size), cl: new Uint16Array(n), plo: new Int32Array(n), phi: new Int32Array(n), wt: new Float64Array(n).fill(1 / n) }); let j = 0; let at = 0; const step = z / n; let u = Math.random() * step;
      for (const t of from) for (let i = 0; i < t.n; i += 1) { at += t.wt[i] * t.mass; for (; j < n && u < at; j += 1, u += step) { o.h.set(t.h.subarray(i * size, i * size + size), j * size); o.cl[j] = t.cl[i]; o.plo[j] = t.plo[i]; o.phi[j] = t.phi[i]; } }
      for (; j < n; j += 1) { o.h.copyWithin(j * size, j * size - size, j * size); o.cl[j] = o.cl[j - 1]; o.plo[j] = o.plo[j - 1]; o.phi[j] = o.phi[j - 1]; } return o;
    };
    let o = pick(got, mass, cut < 0 ? want : Math.min(few, Math.max(400, Math.floor(held))));
    if (cut >= 0) {
      for (const e of mine.slice(cut)) {
        if (!o.n) return null; const step = tell(e); o.sift((i) => { o.choose(step, o.cl[i], o.plo[i], o.phi[i]); return v.p[e.a]; }); if (!o.n) return null; let q = 0; for (let i = 0; i < o.n; i += 1) q += o.wt[i] ** 2; if (1 / q < 400) return null;
        if (!(e.s.stage & 1) || !e.a) continue; o.mass = 1; o = pick([o], 1, want); // each hand catches as many different cards as it is wanted times
        for (let i = 0; i < o.n; i += 1) { v.lo = o.plo[i]; v.hi = o.phi[i]; o.cl[i] = v.redraw(o.h, i * v.size, v.keepFor(e.s.stage, o.cl[i], e.a, o.h, i * v.size), o.cl[i]); o.plo[i] = v.lo; o.phi[i] = v.hi; }
      }
      o.mass = 1; o = pick([o], 1, want);
      // Suits are all alike, and play never goes by which one it is: so a hand taken several times is as likely with its suits changed about, and stands for other cards each time.
      for (let i = 0; i < want; i += 1) {
        const by = SUITS[Math.floor(Math.random() * 24)]; const swap = (x) => { let y = 0; for (let k = 0; k < 4; k += 1) y |= (x >> k & 1) << by[k]; return y; }; let lo = 0; let hi = 0;
        for (let r = 0; r < 13; r += 1) { const x = swap(r < 6 ? o.plo[i] >> 4 * r & 15 : r === 6 ? o.plo[i] >> 24 & 3 | (o.phi[i] & 3) << 2 : o.phi[i] >> 4 * r - 26 & 15); if (r < 6) lo |= x << 4 * r; else if (r === 6) { lo |= (x & 3) << 24; hi |= x >> 2; } else hi |= x << 4 * r - 26; }
        o.plo[i] = lo; o.phi[i] = hi; for (let k = i * v.size; k < i * v.size + v.size; k += 1) o.h[k] = o.h[k] & ~3 | by[o.h[k] & 3];
      }
    }
    return { h: o.h, cl: o.cl, lo: o.plo, hi: o.phi };
  }

  /** What is about to start and could be solved (not if `hasty` says to play that round as stored): 4 for the bets before the last draw, 5 for that draw, 6 for the bets after it, or 0. Only where `deep` asks for it, and 4 and 6 only with a graphics card: without one settle() does the last bets, unless `aside` says that someone else can. */
  get due() { const { stage, node } = this.s; if (!this.deep || this.over || node || this.wants !== null || this.noted && !(stage === 6 && this.behind) || this.hasty === stage) return 0; return stage === 4 && this.gpu && !this.tried4 ? 4 : stage === 5 && !this.tried ? 5 : stage === 6 && (this.gpu || this.aside) && !this.tried6 && this.last6 ? 6 : 0; }

  /** Whether the last bets are about to start and can be solved. */
  get last6() { return !(this.river || this.s.stage !== 6 || this.noted && !this.behind || this.s.node || this.over || this.left || this.far || this.path.at(-1)?.s.stage !== 5); }

  /** Both sides' hands to solve from, the two real ones after them. pick(q) gives seat q's as spread() does. */
  field(live, pick) {
    const { v, me } = this; const real = v.seed; const a = [pick(0), pick(1)]; v.seed = real; if (!a[0] || !a[1]) return null; const n = live + 1;
    const cards = [[this.lo, this.hi], [this.goneLo & ~this.lo, this.goneHi & ~this.hi]];
    return a.map((x, q) => { const [lo, hi] = cards[q === me ? 0 : 1]; const h = new Uint8Array(n * v.size); h.set(x.h); h.set(this.hands[q], live * v.size); return { n, live, h, cl: Uint16Array.from([...x.cl, this.cls[q]]), lo: Int32Array.from([...x.lo, lo]), hi: Int32Array.from([...x.hi, hi]) }; });
  }

  // hold(): waits while something more urgent is on the card. have: the small solve of this round was made already.
  /** Solves on the graphics card, once `clear` says there is room, and hands the result to take() before letting go of it. */
  async onCard(from, passes, take, { quit = this.quit, alone = false, hold = null } = {}) {
    const { gpu } = this; const ahead = this.quit && !this.tell ? 1 : 0; const { Turn, prepare } = await import('./turn.js'); gpu.pushErrorScope('validation'); gpu.pushErrorScope('out-of-memory'); let t = null; let out = null; let fail = null;
    // tell: somebody is waiting for this one, and is given the play so far as soon as it is worth having.
    const { stage } = this.s; const first = !alone && this.tell && [EARLY[stage], async (n) => { const y = await take(t, n).catch(() => null); if (y) this.tell(y); }]; const long = this.tell ? 1 : ahead;
    try { const x = from(); await this.clear; if (gpu.slow) await prepare(gpu, { tree: x.tree, split: !!x.sides[0].sets[0].cut2, groups: x.groups, which: [x.lineC.length] }); t = new Turn(gpu, x); if (ahead && t.some) t.some = 8192; const n = await t.solve(passes[long], 2, gpu.slow ? SLOW_BUDGET : BUDGET[long], quit, alone ? passes[long] : EARLY[stage], first, hold); if (n >= 16 && quit?.() !== true) out = await take(t, n >= passes[0] ? 0 : n); } catch (e) { fail = e; }
    t?.free(); const bad = [await gpu.popErrorScope(), await gpu.popErrorScope()].find(Boolean); if (fail || bad) throw fail ?? new Error(bad.message); return out;
  }

  /** Solves the bets after the second draw, with the last draw and bets to come, from the hands both sides could hold. */
  async lastBets() {
    this.tried4 = true; const { v, me, s } = this; this.astray();
    if (this.left || this.far || this.n < 200 || this.path.at(-1)?.s.stage !== 3) return;
    const solve = async (live, passes, early, o) => {
      const hands = this.field(live, (q) => this.spread(q, live)); if (!hands) return null;
      return this.onCard(() => turnFrom(v, s, hands, live), passes, async (t) => { const p = [await t.bets(0), await t.bets(1)]; const vals = await t.worth(me, live); return vals.every(Number.isFinite) ? { live, early, hands, p, vals, row: t.sh.row, came: 1, wt: [0, 1].map(() => new Float64Array(live).fill(1 / live)) } : null; }, { alone: true, ...o });
    };
    // A slow card would take minutes over the long one, so there the small one is all, and only on the side.
    const { quit } = this; const { slow } = this.gpu; if (slow && !this.study) return;
    if (!this.have && (quit || this.tell)) { this.turn = await solve(QUICK[4][0], [QUICK[4][1], QUICK[4][1]], QUICK[4][1]); if (quit?.()) return; if (this.turn) this.tell?.(this.turn); }
    // With that there, the long one makes way for others, and is dropped as soon as somebody waits for an answer.
    if (slow) return; await this.hold?.(); if (quit?.()) return;
    this.turn = await solve(TURN, TURN_PASSES, 0, { hold: this.hold, quit: quit && (() => !!quit()) }).catch((e) => { if (this.turn) return null; throw e; }) ?? this.turn;
  }

  /** How often hand i of seat q takes action a here in those solved bets. */
  bet(q, i, a) { const { p, row } = this.turn; return p[q][(i * 5 + row[this.s.node]) * 3 + a]; }

  /** The same over all seat q could hold. */
  oftenBets(q) { const { live } = this.turn; const o = new Float64Array(6); const w = this.turn.wt[q]; for (let i = 0; i < live; i += 1) if (w[i] > 0) for (let a = 0; a < 3; a += 1) o[a] += w[i] * this.bet(q, i, a); return o; }

  /** Notes one action in them, and what it says of the hands that take it. */
  took4(q, a) { const { live } = this.turn; const w = this.turn.wt[q]; let z = 0; for (let i = 0; i < live; i += 1) { w[i] *= this.bet(q, i, a); z += w[i]; } if (z > 0) for (let i = 0; i < live; i += 1) w[i] /= z; if (q !== this.me) this.crowdOf(this.turn.hands[q], w, live); }

  /** `want` hands seat q could hold after those bets, as spread() gives them. Null if too few kinds are left. */
  held(q, want) {
    const { live } = this.turn; const w = this.turn.wt[q]; const t = this.turn.hands[q]; if (!(1 / w.reduce((x, y) => x + y * y, 0) >= 400)) return null;
    const z = this.v.size; const o = { h: new Uint8Array(want * z), cl: new Uint16Array(want), lo: new Int32Array(want), hi: new Int32Array(want) }; let j = 0; let at = 0; const u = Math.random();
    for (let i = 0; i < live; i += 1) { at += w[i]; for (; j < want && ((j + u) / want < at || i === live - 1); j += 1) { o.h.set(t.h.subarray(i * z, i * z + z), j * z); o.cl[j] = t.cl[i]; o.lo[j] = t.lo[i]; o.hi[j] = t.hi[i]; } } return o;
  }

  /** Makes the crowd those of hands t, weighted by w, who share no card with the player. */
  crowdOf(t, w, n) {
    const pick = []; let z = 0; for (let j = 0; j < n; j += 1) if (w[j] > 0 && !(t.lo[j] & this.lo || t.hi[j] & this.hi)) { pick.push(j); z += w[j]; } if (pick.length < 200) return false;
    const each = this.v.size; const h = new Uint8Array(pick.length * each); pick.forEach((j, k) => h.set(t.h.subarray(j * each, j * each + each), k * each));
    Object.assign(this, { h, cl: Uint16Array.from(pick, (j) => t.cl[j]), plo: Int32Array.from(pick, (j) => t.lo[j]), phi: Int32Array.from(pick, (j) => t.hi[j]), wt: Float64Array.from(pick, (j) => w[j] / z), n: pick.length }); return true;
  }

  /** What each choice in the solved bets is worth to the player, for each time the two hands meet here. */
  betWorth(a) {
    const { hands, wt, vals, live } = this.turn; const op = 1 - this.me; const o = hands[op]; const w = wt[op]; let met = 1; const mass = (lo, hi) => { let z = 0; for (let i = 0; i < live; i += 1) if (o.lo[i] & lo || o.hi[i] & hi) z += w[i]; return z; };
    for (let x = this.lo; x; x &= x - 1) met *= Math.max(0, 1 - mass(x & -x, 0)); for (let x = this.hi; x; x &= x - 1) met *= Math.max(0, 1 - mass(0, x & -x));
    return met > 0 ? vals[this.s.node * 4 + a] / met / this.turn.came : 0;
  }

  /**
   * Solves the last draw and the bets after it from the hands both sides could hold, discards
   * included. The two real hands learn beside those. pool(cells) takes the nine rounds and gives an
   * ask() for learn(), so that they can run on several cores; without it they run here.
   */
  async lastDraw(pool = null) {
    this.tried = true; const { v, me, s } = this; const op = 1 - me; this.astray();
    if (this.left || this.far || this.n < 200 || this.path.at(-1)?.s.stage !== 4) return;
    const pick = (want) => (q) => (this.turn && this.held(q, want)) || this.spread(q, want); const real = v.seed; const slow = !!this.gpu?.slow;
    // On a slow card the processor is there first by far. The card then does better, on the side.
    if (slow && !this.have) { const x = await this.cores(pool, pick, real); if (this.quit?.() === true) return; if (x) { this.last = { ...x, early: LAST_PASSES }; this.tell?.(this.last); } }
    if (slow && !this.study) return;
    if (this.gpu) {
      const solve = async (live, passes, early, o) => {
        const hands = this.field(live, pick(live)); if (!hands) return null;
        const got = await this.onCard(() => turnFrom(v, s, hands, live), passes, async (t) => ({ early, n: live + 1, live, sets: t.sets, draws: [bigBlinds(await t.draws(0)), byDraw(await t.draws(1), live + 1)], play: await t.plays(op), f: t.f, opp: hands[op], put: null }), { alone: true, ...o }).catch(() => null);
        return got && got.play[0].every(Number.isFinite) ? got : null;
      };
      const { quit } = this; const [few, short] = QUICK[5];
      if (!slow && !this.have && (quit || this.tell)) { this.last = await solve(few, [short, short], short) ?? this.last; if (quit?.() === true) return; if (this.last) this.tell?.(this.last); }
      await this.hold?.(); if (quit?.()) return; this.last = await solve(LAST_GPU, LAST_GPU_PASSES, 0, { hold: this.hold, quit: quit && (() => !!quit()) }) ?? this.last; if (this.last || slow) return;
    }
    this.last = await this.cores(pool, pick, real) ?? this.last;
  }

  /** The last draw solved on the processor. */
  async cores(pool, pick, real) {
    const { v, me, s } = this; const op = 1 - me; const hands = this.field(LAST, pick(LAST)); if (!hands) return null; const n = LAST + 1;
    const keepOf = (cl, k, h) => v.keepFor(5, cl, k, h, 0); const sets = hands.map((h) => [0, 1, 2].map((k) => catches(v, h, k, keepOf))); v.seed = real; const f = fair(sets);
    const draws = [0, 1].map((q) => { const m = q ? DRAWS : 1; const o = new Float32Array(m * n * DRAWS); for (let nd = 0; nd < m; nd += 1) for (let i = 0; i < n; i += 1) { v.probs(s, 5, q ? 1 + nd : 0, hands[q].cl[i]); for (let k = 0; k < 6; k += 1) o[(nd * n + i) * DRAWS + min(k, 2)] += v.p[k]; } return o; });
    const cells = []; for (let x = 0; x < DRAWS; x += 1) for (let y = 0; y < DRAWS; y += 1) {
      const e = { ...s }; Solve.setDraws(e, 2, x, y); e.stage = 6; const two = [sets[0][x], sets[1][y]];
      const start = two.map((t, q) => { const p = new Float32Array(POST.who.length * 3 * t.n); POST.who.forEach((w, nd) => { if (w === q) for (let i = 0; i < t.n; i += 1) { v.probs(e, 6, nd, t.cl[i]); for (let k = 0; k < 3; k += 1) p[(nd * 3 + k) * t.n + i] = v.p[k]; } }); return p; });
      cells.push({ tree: POST, c: s.c, f: f[x * DRAWS + y], sets: two, start });
    }
    let ask = pool?.(cells); if (!ask) { const own = cells.map((x) => new Cell(x)); ask = async (jobs) => jobs.map(({ cell, call, args }) => own[cell][call](...args)); }
    const r = await learn({ n: [n, n], draws, passes: LAST_PASSES, ask }); const play = await ask(cells.map((x, cell) => ({ cell, call: 'play', args: [op] })));
    return { n, live: LAST, sets, draws: r.draws, play, f: cells.map((x) => x.f), opp: hands[op], put: null };
  }

  /** How often hand i of seat q draws 0, 1 or 2 here in the solved last draw. */
  draws(q, i, k) { const { draws, n } = this.last; return k < DRAWS ? draws[q][((q ? this.s.node - 1 : 0) * n + i) * DRAWS + k] : 0; }

  /** The same over all seat q could hold. */
  oftenDraws(q) { const o = new Float64Array(6); const { n } = this.last; if (q && this.s.node > DRAWS) return o; for (let i = 0; i < n - 1; i += 1) for (let k = 0; k < DRAWS; k += 1) o[k] += this.draws(q, i, k) / (n - 1); return o; }

  /**
   * What the player wins on average by throwing all but `keep`, drawing `k`: over every card to come,
   * betting as well as can be against the opponent's average play.
   */
  worthOf(k, keep) {
    const { v, me } = this; const { last } = this; const { opp } = last; const kk = min(k, 2); const real = v.seed;
    const mine = catches(v, { n: 1, live: 0, h: this.hands[me], cl: [this.cls[me]], lo: [this.lo], hi: [this.hi] }, k ? (k === 1 ? 1 : 2) : 0, () => keep); v.seed = real;
    // How often each opponent is still there and shares no card is known exactly before the draw, and stays so after it.
    let all = 0; let met = 0; const against = me ? [this.s.node - 1] : [0, 1, 2]; const mean = (x) => x.reduce((y, z) => y + z, 0) / x.length;
    for (const b of against) {
      const at = me ? b * DRAWS + kk : kk * DRAWS + b; const theirs = last.sets[1 - me][b]; const sets = me ? [theirs, mine] : [mine, theirs]; const w = new Float32Array(last.n); let here = 0;
      for (let i = 0; i < last.n; i += 1) { w[i] = me ? last.draws[0][i * DRAWS + b] : last.draws[1][(kk * last.n + i) * DRAWS + b]; if (i < last.live && !(opp.lo[i] & this.lo || opp.hi[i] & this.hi)) here += w[i] / last.live; }
      const met1 = mean(meets(mine, theirs, w)); if (!(here > 0 && met1 > 0)) continue; met += here;
      const start = [null, null]; start[1 - me] = last.play[at]; start[me] = new Float32Array(0); all += here * mean(new Cell({ tree: POST, c: this.s.c, f: 1, sets, start }).best(me, w)) / met1;
    }
    return met > 0 ? all / met : 0;
  }

  /** The hands seat q could hold after the solved last draw, as spread() gives them. */
  caught(q, want) {
    const [a, b] = this.last.put; const t = this.last.sets[q][q ? b : a]; const { n } = this.last; const m = t.off[this.last.live]; const w = new Float64Array(m); let z = 0;
    for (let j = 0; j < m; j += 1) { const i = t.own[j]; w[j] = (q ? this.last.draws[1][(a * n + i) * DRAWS + b] : this.last.draws[0][i * DRAWS + a]) / (t.off[i + 1] - t.off[i]); z += w[j]; }
    const o = { cl: new Uint16Array(want), lo: new Int32Array(want), hi: new Int32Array(want) }; let j = 0; let at = 0; const u = Math.random();
    for (let i = 0; i < m; i += 1) { at += w[i]; for (; j < want && (j + u) * z / want < at; j += 1) { o.cl[j] = t.cl[i]; o.lo[j] = t.lo[i]; o.hi[j] = t.hi[i]; } } return z > 0 && j === want ? o : null;
  }

  /** Makes the crowd the opponents of the solved last draw who share no card with the player. */
  meet() {
    const { me, last } = this; const op = 1 - me; const [a, b] = last.put; const t = last.sets[op][op ? b : a]; const { n } = last; const m = t.off[last.live]; const w = new Float64Array(m);
    for (let j = 0; j < m; j += 1) { const i = t.own[j]; w[j] = (op ? last.draws[1][(a * n + i) * DRAWS + b] : last.draws[0][i * DRAWS + a]) / (t.off[i + 1] - t.off[i]); } return this.crowdOf(t, w, m);
  }

  /**
   * Solves the last betting round from the hands both sides could hold, discards included, once it
   * is reached. The two real hands learn beside those, and so do opponents who share no card with
   * the player, which grade() then prices the options against. The opponent's play never draws on
   * the player's cards: the hands it learns against are what it could know of.
   */
  settle() {
    if (!this.last6 || this.hasty === 6) return; const x = this.sit(RIVER, RIVER_CROWD); if (!x) return;
    const sides = x.sides.map((h) => ({ n: h.cl.length, live: RIVER, str: Uint16Array.from(h.cl, (c) => this.v.strength[c]), ...(this.v.badugi ? { str2: Uint16Array.from(h.cl, (c) => this.v.badugi[c]) } : {}), lo: h.lo, hi: h.hi, wt: new Float64Array(h.cl.length).fill(1 / RIVER) }));
    this.settled(x, RIVER, solveRiver({ tree: POST, c: this.s.c, sides }), false);
  }

  /** The same on the graphics card, from more hands. If that fails settle() still can. */
  async lastRound() {
    if (this.gpu?.slow && !this.quit && !this.tell) { this.settleFirst(); return; } // the player is waiting, and a slow card takes minutes
    this.tried6 = true; this.astray(); if (!this.last6) return; const x = this.sit(RIVER_GPU, RIVER_GPU_CROWD); if (!x) return;
    const { tell } = this; if (tell) this.tell = (y) => { if (y.p.every((z) => z.every(Number.isFinite))) { this.settled(x, RIVER_GPU, y.p, true, y.early); tell(); } };
    const p = await this.onCard(() => riverFrom(this.v, this.s, x.sides, RIVER_GPU), RIVER_GPU_PASSES, async (t, early) => ({ early, p: [await t.lastPlay(0), await t.lastPlay(1)] }), this.gpu.slow ? { hold: this.hold } : {}).catch(() => null);
    if (p?.p.every((y) => y.every(Number.isFinite))) this.settled(x, RIVER_GPU, p.p, true, p.early); else if (!this.river) Object.assign(this, x.before);
  }

  /** The last bets from the processor, to go on from until a slow card has done better. */
  settleFirst() { this.tried6 = true; this.settle(); if (this.river) this.river.early = 1; }

  /** The hand as it is now, to solve the last bets of while play goes on. */
  fork() { return Object.assign(Object.create(Deal.prototype), this, { s: { ...this.s }, path: this.path.slice(), past: this.past.slice(), h: this.h.slice(), cl: this.cl.slice(), plo: this.plo.slice(), phi: this.phi.slice(), wt: this.wt.slice(), hasty: 0 }); }

  /** Such a fork, solved, brought to where hand d is after `steps`, itself left as it was. */
  after(d, steps) {
    const { river } = this; const t = Object.assign(Object.create(Deal.prototype), this, { s: { ...this.s }, wt: this.wt.slice(), river: { ...river, wt: river.wt.map((w) => w.slice()), acts: [] }, left: d.left, reach: d.reach, clear: null });
    for (const { seat, a } of steps) { t.took(seat, t.s.node, a); t.s.node = POST.next[t.s.node][a]; } return t;
  }

  /** Goes on from the last bets as solved by that fork. */
  resume(fork) { const { h, cl, plo, phi, wt, n, river, past, path } = fork.after(this, this.path.slice(fork.path.length)); if (n) Object.assign(this, { h, cl, plo, phi, wt, n, river, past, path }); }

  settled({ sides, before }, live, p, card, early = 0) { this.river = { early, p, live, card, n: sides.map((h) => h.cl.length), at: sides.map((h) => h.cl.length - 1), wt: sides.map(() => new Float64Array(live).fill(1 / live)), before, acts: [] }; }

  /** Both sides' hands to solve the last bets from: `live` that are learned against, then the crowd, thinned to `n` of equal weight, on the opponent's side, then the two real ones. */
  sit(live, n) {
    const drawn = this.last?.put && this.meet(); if (this.n < 200) return null;
    const { v, me } = this; const op = 1 - me; const before = { h: this.h, cl: this.cl, plo: this.plo, phi: this.phi, wt: this.wt, n: this.n, s: { ...this.s }, reach: this.reach, river: null };
    const real = v.seed; const a = [0, 1].map((q) => (drawn ? this.caught(q, live) : this.spread(q, live))); v.seed = real;
    if (!a[0] || !a[1]) return null;
    const pick = new Uint32Array(n); { let i = 0; let at = this.wt[0]; const u = Math.random(); for (let j = 0; j < n; j += 1) { while (i < this.n - 1 && at < (j + u) / n) { i += 1; at += this.wt[i]; } pick[j] = i; } }
    const each = v.size; const h = new Uint8Array(n * each); pick.forEach((i, j) => h.set(this.h.subarray(i * each, i * each + each), j * each));
    Object.assign(this, { h, cl: this.cl.constructor.from(pick, (i) => this.cl[i]), plo: Int32Array.from(pick, (i) => this.plo[i]), phi: Int32Array.from(pick, (i) => this.phi[i]), wt: new Float64Array(n).fill(1 / n), n });
    const mine = [this.lo, this.hi]; const his = [this.goneLo & ~this.lo, this.goneHi & ~this.hi];
    const side = (q) => {
      const more = q === me ? { cl: [this.cls[me]], lo: [mine[0]], hi: [mine[1]] } : { cl: [...this.cl, this.cls[op]], lo: [...this.plo, his[0]], hi: [...this.phi, his[1]] };
      return { cl: Uint16Array.from([...a[q].cl, ...more.cl]), lo: Int32Array.from([...a[q].lo, ...more.lo]), hi: Int32Array.from([...a[q].hi, ...more.hi]) };
    };
    return { sides: [side(0), side(1)], before };
  }

  /** The same last round solved again from other sampled hands, and played to the same point. */
  again() {
    const t = Object.assign(Object.create(Deal.prototype), this, this.river.before); t.s = { ...t.s };
    // other opponents too, or every solve would be wrong the same way
    const u = Object.create(Deal.prototype); u.v = this.v; [u.lo, u.hi] = this.dealt; const real = this.v.seed; this.v.seed = (Math.random() * 2 ** 32) | 0; u.crowd(); for (const step of this.past) if (u.n) u.see(step);
    this.v.seed = real; if (u.n >= 200 && !this.last?.put) Object.assign(t, { h: u.h, cl: u.cl, plo: u.plo, phi: u.phi, wt: u.wt, n: u.n });
    t.settle(); if (!t.river) return null;
    for (const [q, node, a] of this.river.acts) t.took(q, node, a);
    t.s = { ...this.s }; return t.n ? t : null;
  }

  /** What each option wins against each of the crowd, in the solved last round. */
  priced(opts) { return opts.map((o) => { const e = new Float64Array(this.n); for (let i = 0; i < this.n; i += 1) if (this.wt[i] > 0) this.ends(i, o.a, (w, x) => { e[i] += w * x; }); return e; }); }

  /** What seat `q`'s real hand does in the solved last round, into v.p. */
  plan(q, node) { const { p, n, at } = this.river; this.v.p.fill(0); for (let a = 0; a < 3; a += 1) this.v.p[a] = p[q][(node * 3 + a) * n[q] + at[q]]; }

  /** How often seat `q` takes each action here in the solved last round, over all it could hold. */
  often(q, node) { const { p, n, wt, live } = this.river; const o = new Float64Array(6); let z = 0; for (let i = 0; i < live; i += 1) z += wt[q][i]; if (z > 0) for (let a = 0; a < 3; a += 1) { const f = (node * 3 + a) * n[q]; for (let i = 0; i < live; i += 1) o[a] += wt[q][i] * p[q][f + i]; o[a] /= z; } return o; }

  /** Notes one action in the solved last round. */
  took(q, node, a) {
    this.river.acts.push([q, node, a]);
    const { p, n, wt, live } = this.river; const f = (node * 3 + a) * n[q]; for (let i = 0; i < live; i += 1) wt[q][i] *= p[q][f + i];
    if (q === this.me) return;
    let z = 0; for (let i = 0; i < this.n; i += 1) { this.wt[i] *= p[q][f + live + i]; z += this.wt[i]; }
    if (z > 0) for (let i = 0; i < this.n; i += 1) this.wt[i] /= z; else this.n = 0;
  }

  /**
   * How the last round ends if the player takes `first` now and then plays the solved round, against
   * hand i of the crowd. Calls end(chance, what the player wins, who folded or -1).
   */
  ends(i, first, end) {
    const { v, me, river } = this; const { p, n, at } = river; const sign = v.wins(this.cls[me], this.cl[i]);
    const walk = (node, r, forced) => {
      const q = POST.who[node]; const j = q === me ? at[me] : river.live + i;
      for (let a = 0; a < 3; a += 1) {
        const x = POST.next[node][a]; if (x === NO) continue; const w = forced >= 0 ? Number(a === forced) * r : r * p[q][(node * 3 + a) * n[q] + j]; if (!(w > 0)) continue;
        if (x >= 0) walk(x, w, -1); else if (x === -1) { const c = Solve.paid(this.s, 6, node); end(w, q === me ? -c : c, q); } else end(w, sign * (this.s.c + 2 * POST.linePay[-x - 2]), -1);
      }
    };
    walk(this.s.node, 1, first);
  }

  /** Hands the opponent could have been dealt, sampled. */
  crowd(size = CROWD) {
    const { v } = this;
    this.mass = 1; // what share of the hands sampled would have come this far
    const z = v.size; this.n = size; this.h = new Uint8Array(size * z); this.cl = new Uint16Array(size);
    this.plo = new Int32Array(size); this.phi = new Int32Array(size); this.wt = new Float64Array(size).fill(1 / size);
    for (let i = 0; i < size; i += 1) {
      v.lo = this.lo; v.hi = this.hi;
      for (let j = 0; j < z; j += 1) this.h[i * z + j] = v.card();
      this.cl[i] = v.classify(this.h, i * z);
      this.plo[i] = v.lo & ~this.lo; this.phi[i] = v.hi & ~this.hi;
    }
  }

  /** Reweights the crowd and drops the hands that are now impossible. */
  sift(weigh) {
    let k = 0; let z = 0; const each = this.v.size;
    for (let i = 0; i < this.n; i += 1) {
      const w = this.wt[i] * weigh(i);
      if (!(w > 0)) continue;
      if (k !== i) {
        this.h.copyWithin(k * each, i * each, i * each + each);
        this.cl[k] = this.cl[i]; this.plo[k] = this.plo[i]; this.phi[k] = this.phi[i];
      }
      this.wt[k] = w; z += w; k += 1;
    }
    this.n = k; this.mass *= z;
    for (let i = 0; i < k; i += 1) this.wt[i] /= z;
  }

  /** Fills v.p with what the opponent does at `step` with this hand, leaving out what it hardly ever does. */
  choose(step, cls, lo, hi) {
    const { v } = this; const { s, often, usual } = step; const n = actionsAt(s.stage);
    if (this.river) this.plan(1 - this.me, s.node); else v.chances(s, s.stage, s.node, cls, lo, hi);
    let z = 0;
    for (let x = 0; x < n; x += 1) { if (often[x] < RARE) v.p[x] = 0; z += v.p[x]; }
    for (let x = 0; x < n; x += 1) v.p[x] = z > 0 ? v.p[x] / z : Number(x === usual);
  }

  /** Narrows the crowd by one thing seen: a choice of the opponent's, or cards the player drew. */
  see(step) {
    const { v } = this;
    if (!step.s) { this.lo |= step.lo; this.hi |= step.hi; this.sift((i) => (this.plo[i] & step.lo || this.phi[i] & step.hi ? 0 : 1)); return; }
    const { a } = step; const { stage } = step.s;
    this.sift((i) => { this.choose(step, this.cl[i], this.plo[i], this.phi[i]); return v.p[a]; });
    if (!(stage & 1) || !a) return;
    for (let i = 0; i < this.n; i += 1) {
      v.lo = this.lo | this.plo[i]; v.hi = this.hi | this.phi[i];
      this.cl[i] = v.redraw(this.h, i * v.size, v.keepFor(stage, this.cl[i], a, this.h, i * v.size), this.cl[i]);
      this.plo[i] = v.lo & ~this.lo; this.phi[i] = v.hi & ~this.hi;
    }
  }

  /** Samples `k` more crowds, takes them through the hand so far, and adds them to this one. */
  more(k) {
    const all = [{ ...this }];
    for (let j = 0; j < k; j += 1) {
      const t = Object.create(Deal.prototype); t.v = this.v; [t.lo, t.hi] = this.dealt; t.crowd();
      for (const step of this.past) if (t.n) t.see(step);
      if (t.n) all.push(t);
    }
    this.decks += k; this.mass = all.reduce((x, t) => x + t.mass, 0); this.n = all.reduce((x, t) => x + t.n, 0);
    for (const [name, each] of [['h', this.v.size], ['cl', 1], ['plo', 1], ['phi', 1], ['wt', 1]]) {
      const to = new this[name].constructor(this.n * each); let at = 0;
      for (const t of all) { const from = t[name].subarray(0, t.n * each); to.set(name === 'wt' ? from.map((x) => x * t.mass / this.mass) : from, at); at += from.length; }
      this[name] = to;
    }
  }

  get seat() { const { stage, node } = this.s; return stage & 1 ? (node ? 1 : 0) : roundAt(stage).who[node]; }

  /** The opponent acts until it is the player's turn, the hand is over, or `wants` is not null. */
  advance() {
    const { v } = this; const op = 1 - this.me;
    while (!this.over && this.wants === null && !this.due && this.seat === op) {
      this.settle(); const { stage, node } = this.s;
      // Lines it hardly ever takes are poorly learned, and no use to practise against, so
      // it leaves them out and the hand plays its next choice.
      const four = this.turn && stage === 4; const n = actionsAt(stage); const often = this.river ? this.often(op, node) : four ? this.oftenBets(op) : new Float64Array(6);
      if (!this.river && !four) for (let i = 0; i < this.n; i += 1) { v.chances(this.s, stage, node, this.cl[i], this.plo[i], this.phi[i]); for (let x = 0; x < n; x += 1) often[x] += this.wt[i] * v.p[x]; }
      let usual = 0; for (let x = 1; x < n; x += 1) if (often[x] > often[usual]) usual = x;
      const step = { s: { ...this.s }, often, usual }; this.choose(step, this.cls[op], this.goneLo & ~this.lo, this.goneHi & ~this.hi);
      const solved = this.last && stage === 5 && !(op && node > DRAWS);
      if (solved) { const all = this.oftenDraws(op); v.p.fill(0); let z = 0; for (let k = 0; k < DRAWS; k += 1) { v.p[k] = all[k] < RARE ? 0 : this.draws(op, this.last.live, k); z += v.p[k]; } for (let k = 0; k < DRAWS; k += 1) v.p[k] = z > 0 ? v.p[k] / z : Number(k === all.indexOf(max(...all))); }
      if (four) { let z = 0; for (let k = 0; k < 6; k += 1) { v.p[k] = k > 2 || often[k] < RARE ? 0 : this.bet(op, this.turn.live, k); z += v.p[k]; } for (let k = 0; k < 6; k += 1) v.p[k] = z > 0 ? v.p[k] / z : Number(k === usual); }
      step.a = v.pick(n); const { a } = step; this.reach *= solved ? this.oftenDraws(op)[a] : often[a];
      if (!this.river) { if (!four) this.see(step); this.past.push(step); }
      this.apply(a, stage & 1 ? v.keepFor(stage, this.cls[op], a, this.hands[op], 0) : 0);
    }
    return this;
  }

  /** Moves the hand on by one action, whoever's it is. */
  apply(a, keep) {
    this.astray();
    const { v, s, seat } = this;
    if (seat === this.me) this.follow(a);
    if (this.river) this.took(seat, s.node, a);
    else if (this.turn && s.stage === 4) { if (seat !== this.me) this.turn.came *= max(this.oftenBets(seat)[a], 1e-12); this.took4(seat, a); }
    if (!this.river) { const e = seat === this.me ? null : this.past.at(-1); this.path.push({ s: { ...s }, seat, a, ...(e?.often ? { often: e.often, usual: e.usual } : {}) }); }
    if (s.stage & 1) {
      const before = [...this.hands[seat]];
      if (a) {
        v.lo = this.goneLo; v.hi = this.goneHi;
        this.cls[seat] = v.redraw(this.hands[seat], 0, keep, this.cls[seat]);
        this.goneLo = v.lo; this.goneHi = v.hi;
      }
      const got = [...this.hands[seat]].filter((c) => !before.includes(c));
      if (seat === this.me && a) {
        const [lo, hi] = bits(got); const step = { lo, hi };
        this.see(step); this.past.push(step);
      }
      this.log.push({ stage: s.stage, seat, draw: a, thrown: before.filter((c, i) => !(keep >> i & 1)), got });
      if (seat === 0) { s.bb = a; s.node = 1 + a; } else { if (this.last && s.stage === 5) this.last.put = [min(s.bb, 2), min(a, 2)]; Solve.setDraws(s, s.stage >> 1, s.bb, a); s.stage += 1; s.node = 0; s.bb = 0; this.note(); }
      return;
    }
    const { owe, level } = this.facing();
    this.log.push({ stage: s.stage, seat, label: a === 0 ? 'folds' : a === 1 ? (owe ? 'calls' : 'checks') : level ? 'raises' : 'bets' });
    const nx = roundAt(s.stage).next[s.node][a];
    if (nx === -1) { const x = Solve.paid(s, s.stage, s.node); this.over = { how: 'fold', by: seat, won: seat === this.me ? -x : x }; return; }
    if (nx >= 0) { s.node = nx; return; }
    Solve.endRound(s, s.stage, -nx - 2);
    s.stage += 1; s.node = 0; this.note();
    if (s.stage === 7) {
      const [m, o] = [this.cls[this.me], this.cls[1 - this.me]];
      this.over = { how: 'showdown', won: v.wins(m, o) * s.c + 0, ...(v.badugi ? { halves: v.halves(m, o) } : {}) };
    }
  }

  /** The bet level, what the seat to act owes, and what is in the middle. */
  facing() {
    const { stage, node, c } = this.s;
    if (stage === 0 && this.v.front) return this.v.front(this.s);
    if (stage & 1 || stage > 6) return { level: 0, owe: 0, pot: 2 * c };
    const level = roundAt(stage).level[node]; const put = level * (stage >= 4 ? 2 : 1); const paid = Solve.paid(this.s, stage, node) - c;
    return { level, owe: put - paid, pot: 2 * c + put + paid };
  }

  /** What the player may do now, with how often the solve does it. */
  options() {
    const { v } = this; const { stage, node } = this.s; const cls = this.cls[this.me];
    this.settle(); if (this.river) this.plan(this.me, node); else if (this.turn && stage === 4) for (let k = 0; k < 6; k += 1) v.p[k] = k > 2 ? 0 : this.bet(this.me, this.turn.live, k); else if (this.last && stage === 5) for (let k = 0; k < 6; k += 1) v.p[k] = this.draws(this.me, this.last.live, k); else v.chances(this.s, stage, node, cls, this.lo, this.hi);
    const f = [...v.p];
    const m = v.legal(stage, node); const { owe, level } = this.facing(); const out = [];
    for (let a = 0; a < actionsAt(stage); a += 1) {
      if (!(m >> a & 1)) continue;
      const label = stage & 1 ? (a ? `Draw ${a}` : 'Stand pat') : a === 0 ? 'Fold' : a === 1 ? (owe ? 'Call' : 'Check') : level ? 'Raise' : 'Bet';
      out.push({ a, label, freq: f[a], keep: stage & 1 ? v.keepFor(stage, cls, a, this.hands[this.me], 0) : 0 });
    }
    return out;
  }

  /** What each option wins the player by the book, and how far off that tends to be. */
  noteWorth(opts) {
    const { v, me } = this; const { book } = v; const { stage, node } = this.s; const spot = this.noted; const e = new Float64Array(3); const real = v.seed; const cls = this.cls[me];
    for (const o of opts) {
      // Other cards kept than the solve would, or more thrown than it ever does: what they can become is worked out for them.
      const own = stage === 5 && o.a && (o.a > 2 || !v.alike(this.hands[me], v.keepFor(5, cls, o.a, this.hands[me], 0), o.keep)) ? this.becomes(o.a, o.keep) : null;
      book.describe(spot, stage, me, cls, this.lo, this.hi, own); book.price(spot, stage, node, e); o.ev = e[stage === 5 ? min(o.a, 2) : o.a];
    }
    v.seed = real; return { by: stage === 6 ? 0.025 : 0.05, n: 0 };
  }

  /** The hands that throwing all but `keep` can make: { k, made }, each as likely. */
  becomes(k, keep) {
    const { v, me } = this; const made = []; const h = new Uint8Array(5); const src = this.hands[me]; const many = k === 1 ? 52 : 4000;
    if (k === 1) { const at = [0, 1, 2, 3, 4].find((i) => !(keep >> i & 1)); for (let c = 0; c < many; c += 1) if (!(c < 26 ? this.lo >> c & 1 : this.hi >> (c - 26) & 1)) { h.set(src); h[at] = c; made.push(v.classify(h, 0)); } } else for (let i = 0; i < many; i += 1) { h.set(src); v.lo = this.lo; v.hi = this.hi; made.push(v.redraw(h, 0, keep, this.cls[me])); }
    return { k: min(k, 2), made };
  }

  /** grade() where the bets before the last draw, or that draw, were solved during the hand, or are in the book. */
  gradeSolved(opts, chosen, same, line, tested) {
    const book = this.noted; const four = this.s.stage === 4; const noise = book ? this.noteWorth(opts) : { by: (four ? TURN_NOISE : this.last.live > LAST ? CARD_NOISE : LAST_NOISE) * (this.early ? 2 : 1), n: four ? this.turn.live : this.last.live }; const se = noise.by * this.s.c; const even = max(min(CLOSE, line), 2 * se); let top = -1; let mix = 0;
    if (!book) for (const o of opts) o.ev = four ? this.betWorth(o.a) : this.worthOf(o.a, o.keep);
    opts.forEach((o, j) => { if (tested(o) && (top < 0 || o.ev > opts[top].ev)) top = j; }); if (top < 0) top = chosen;
    opts.forEach((o, j) => { const level = j === top || opts[top].ev - o.ev <= (o.freq >= 0.5 ? 1.5 : 1) * even; o.close = level && tested(o); o.unsure = level && !tested(o); if (o.close) mix += o.freq ?? 0; });
    let best = top; opts.forEach((o, j) => { o.play = mix < 0.05 ? Number(j === top) : o.close ? (o.freq ?? 0) / mix : 0; }); opts.forEach((o, j) => { if (o.play > opts[best].play) best = j; });
    const ref = opts[chosen].own && opts[same].close ? same : top === best || mix < 0.05 ? top : best; evenWith(opts, ref, tested);
    let loss = Math.max(0, opts[ref].ev - opts[chosen].ev); if (opts[chosen].close || opts[chosen].unsure) loss = 0;
    const wrongCards = !!opts[chosen].own && opts[ref].a === opts[chosen].a && loss >= min(0.02, line);
    return { opts, chosen, best, ref, loss, clear: Math.max(0, loss - se), se, n: noise.n, wrongCards, top: opts[top].ev, rough: this.rough, ...(book ? { quick: true } : {}) };
  }

  /**
   * Prices every option, and the player's own discards if they differ from the
   * solver's. Each option meets the same opponents and the same luck, so the
   * differences are far steadier than the values. Stops once `loss` is clear of
   * `line`, or as steady as it needs to be. The opponents are a sample too, so the error
   * is taken from how much the answer differs between separate groups of them, and more
   * are sampled when that is what leaves it open.
   *
   * `ref` is the option the loss is measured from. That is the one to play, unless the
   * player drew a number the solve often draws but threw other cards: then it is the
   * solve's own version of that draw, so only the choice of cards is judged.
   */
  grade(a, keep, line = 0.25, most = line < CLOSE ? 640000 : 80000) {
    // Asked about smaller losses than CLOSE, this plays out more deals and calls fewer plays even.
    // Then a play the solve itself mixes in still counts as even: what is left between them is its own error.
    const even = min(CLOSE, line); const sure = min(0.01, line / 3);
    const { v, me } = this; const mine = [...this.hands[me]]; const opts = this.options(); this.astray();
    const share = this.left ? null : this.shares(); const tested = (o) => !share || share[o.a] >= RARE;
    let chosen = opts.findIndex((o) => o.a === a); const same = chosen;
    if (this.odd(a, keep)) { opts.push({ ...opts[chosen], keep, freq: null, label: `${opts[chosen].label}, your cards`, own: true }); chosen = opts.length - 1; }
    if (this.noted || (this.s.stage === 4 ? this.turn : this.s.stage === 5 && this.last)) return this.gradeSolved(opts, chosen, same, line, tested);
    if (this.n < 200) return { opts, chosen, best: chosen, ref: chosen, loss: 0, se: 0, wrongCards: false, thin: true };

    let cum; let z; const tally = () => { cum = new Float64Array(this.n); z = 0; for (let i = 0; i < this.n; i += 1) { z += this.wt[i]; cum[i] = z; } };
    tally();
    // Up to the first draw the solve comes with the worth of every choice. Only odd discards are
    // played out there, side by side with the solve's own.
    const { stage } = this.s; const known = stage < 2; const told = known ? this.toldWorth(opts.map((o) => o.a)) : null;
    const err = opts.map(() => 0); const beside = []; // which options are played out, each beside which
    if (known) { const { main, odd } = this.doubts(a); const at = opts.findIndex((o) => o.a === main); for (const x of odd) beside.push([opts.findIndex((o) => o.a === x), at]); if (chosen !== same) beside.push([chosen, same]); }
    const run = known ? [...new Set(beside.flat())] : opts.map((o, j) => j);
    const k = opts.length; const sum = new Float64Array(k); const part = new Float64Array(GROUPS * k); const met = new Float64Array(GROUPS);
    const z5 = v.size; const batch = 10000; let n = 0; let spent = 0; const decks = line < CLOSE ? 8 : 2; let best = 0; let loss = 0; let se = known ? 0 : 1; const real = v.seed;
    const spread = (i, j) => {
      const by = (sum[i] - sum[j]) / n; let e = 0;
      for (let g = 0; g < GROUPS; g += 1) e += (part[g * k + i] - part[g * k + j] - met[g] * by) ** 2;
      return [by, Math.sqrt(e * GROUPS / (GROUPS - 1)) / n];
    };
    let gap = (i, j) => (known ? [told[i] - told[j], i === j ? 0 : Math.max(0.01, err[i], err[j])] : spread(i, j));
    if (known && !run.length) { n = 1; for (let j = 0; j < k; j += 1) if (tested(opts[j]) && (best < 0 || !tested(opts[best]) || told[j] > told[best])) best = j; sum.set(told); }
    if (this.river) {
      // Solved during the hand: every ending against every opponent sampled, so no cards are dealt out.
      n = 1; const now = this.priced(opts);
      for (let i = 0; i < this.n; i += 1) { const g = i % GROUPS; met[g] += this.wt[i]; for (let j = 0; j < k; j += 1) { const x = this.wt[i] * now[j][i]; sum[j] += x; part[g * k + j] += x; } }
      best = -1; for (let j = 0; j < k; j += 1) if (tested(opts[j]) && (best < 0 || sum[j] > sum[best])) best = j;
      if (best < 0) best = chosen;
      [loss, se] = gap(best, chosen); spent = most;
      // One small solve cannot tell a close play from a small mistake: solve again and average.
      const worths = [Float64Array.from(sum)]; const guess = (this.river.card ? RIVER_GPU_NOISE : RIVER_NOISE) * this.s.c;
      gap = (i, j) => { if (i === j) return [0, 0]; const m = worths.length; const x = worths.map((w) => w[i] - w[j]); const by = x.reduce((p, q) => p + q, 0) / m; return [by, Math.sqrt((guess ** 2 + x.reduce((p, q) => p + (q - by) ** 2, 0)) / m / m)]; };
      while (!this.river.card && worths.length < RETRIES) {
        [loss, se] = gap(best, chosen); if (loss < even || loss + 3 * se < line || worths.length > 2 && loss > line + 3 * se) break;
        const t = this.again(); if (!t) break;
        worths.push(Float64Array.from(t.priced(opts), (e) => { let x = 0; for (let i = 0; i < t.n; i += 1) x += t.wt[i] * e[i]; return x; }));
        for (let j = 0; j < k; j += 1) { sum[j] = worths.reduce((p, w) => p + w[j], 0) / worths.length; if (tested(opts[j]) && sum[j] > sum[best]) best = j; }
      }
      [loss, se] = gap(best, chosen);
    }
    while (run.length && spent < most) {
      const shift = Math.random(); let i = 0;
      for (let b = 0; b < batch; b += 1) {
        const u = (b + shift) / batch * z;
        while (i < this.n - 1 && cum[i] < u) i += 1;
        const seed = (Math.random() * 2 ** 32) | 0; const g = i % GROUPS; met[g] += 1;
        for (const j of run) {
          v.seed = seed;
          for (let q = 0; q < z5; q += 1) { v.w[me * z5 + q] = mine[q]; v.w[(1 - me) * z5 + q] = this.h[i * z5 + q]; }
          v.lo = this.lo | this.plo[i]; v.hi = this.hi | this.phi[i];
          const x = v.playOut(this.s, me, opts[j].a, opts[j].keep, me ? [this.cl[i], this.cls[1]] : [this.cls[0], this.cl[i]]);
          sum[j] += x; part[g * k + j] += x;
        }
      }
      n += batch; spent += batch;
      if (known) {
        for (const [j, at] of beside) { const [by, e] = spread(at, j); told[j] = told[at] - by; err[j] = Math.max(e, err[at]); }
      }
      best = -1; const by = known ? told : sum;
      for (let j = 0; j < k; j += 1) if (tested(opts[j]) && (best < 0 || by[j] > by[best])) best = j;
      [loss, se] = gap(best, chosen);
      const settled = !known || beside.every(([j, at]) => j === chosen || Math.abs(told[j] - told[at]) > 3 * err[j] || err[j] < 0.03);
      if (n >= 20000 && settled && (Math.abs(loss - line) > 3 * se || se < sure)) break;
      if (n >= 40000 * this.decks && this.decks < decks) { this.more(this.decks); tally(); n = 0; sum.fill(0); part.fill(0); met.fill(0); }
    }
    v.seed = real;
    // The solve's own main play is only called worse on stronger evidence than the rest.
    let mix = 0;
    opts.forEach((o, j) => {
      const [by, e] = gap(best, j); o.ev = known ? told[j] : sum[j] / n; const level = j === best || by <= Math.max(even, (o.freq >= 0.5 ? 3 : 2) * e) || by <= CLOSE && o.freq >= 0.1;
      o.close = level && tested(o); o.unsure = level && !tested(o);
      if (o.close) mix += o.freq ?? 0;
    });
    // What to do here. The stored strategy can favour a clearly worse play, because it
    // answers several situations at once, so only its mix among equals is used.
    const top = best;
    opts.forEach((o, j) => { o.play = mix < 0.05 ? Number(j === top) : o.close ? (o.freq ?? 0) / mix : 0; });
    opts.forEach((o, j) => { if (o.play > opts[best].play) best = j; });
    // The same number of cards is as good as anything, so the question is only which cards.
    // A sampled price is measured from the play to make, not from whichever came out highest by luck.
    const from = known ? top : best;
    const ref = opts[chosen].own && opts[same].close ? same : from; evenWith(opts, ref, tested);
    [loss, se] = gap(ref, chosen); loss = Math.max(0, loss);
    if (opts[chosen].close || opts[chosen].unsure) loss = 0;
    const wrongCards = !!opts[chosen].own && opts[ref].a === a && loss >= min(0.02, line);
    // `clear` is the loss it is sure of: what decides whether to stop the player
    return { opts, chosen, best, ref, loss, clear: this.river ? Math.max(0, loss - se) : loss, se, n, wrongCards, top: opts[from].ev, rough: this.rough };
  }
}

/**
 * What turn.js needs to solve the hand from here on. s: the public state as the bets after the second
 * draw start, or the last draw. hands: both sides as spread() gives them, n each, the first `live` of them the range.
 */
export function turnFrom(v, s, hands, live, rich = live) {
  const real = v.seed; const n = hands.map((h) => h.cl.length);
  const keepOf = (cl, k, h) => v.keepFor(5, cl, k, h, 0); const sides = hands.map((h, q) => ({ n: n[q], lo: h.lo, hi: h.hi, sets: [0, 1, 2].map((k) => catches(v, { n: n[q], live, rich, h: h.h, cl: h.cl, lo: h.lo, hi: h.hi }, k, keepOf)) })); v.seed = real;
  const own = [0, 1].map((q) => POST.who.flatMap((w, nd) => (w === q ? [nd] : []))); const whole = s.stage === 4;
  const lines = whole ? Array.from({ length: 9 }, (_, l) => { const e = { ...s }; Solve.endRound(e, 4, l); e.stage = 5; e.node = 0; return e; }) : [s]; const L = lines.length;
  const top = whole && [0, 1].map((q) => { const o = new Float32Array(n[q] * 15); for (let i = 0; i < n[q]; i += 1) own[q].forEach((nd, r) => { v.probs(s, 4, nd, hands[q].cl[i]); for (let a = 0; a < 3; a += 1) o[(i * 5 + r) * 3 + a] = v.p[a]; }); return o; });
  const draws = [0, 1].map((q) => { const o = new Float32Array(L * n[q] * 9); lines.forEach((e, l) => { for (let i = 0; i < n[q]; i += 1) for (let nd = 0; nd < 3; nd += 1) { v.probs(e, 5, q ? 1 + nd : 0, hands[q].cl[i]); for (let k = 0; k < 6; k += 1) o[((l * n[q] + i) * 3 + nd) * 3 + min(k, 2)] += v.p[k]; } }); return o; });
  let groups = 0; const some = []; for (let c = 0; c < v.group.length; c += 1) { groups = max(groups, v.group[c] + 1); some[v.group[c]] = c; }
  const stored = [0, 1].map((q) => { const o = new Float32Array(L * 9 * 5 * groups * 3); lines.forEach((e, l) => { for (let c = 0; c < 9; c += 1) { const f = { ...e }; Solve.setDraws(f, 2, (c / 3) | 0, c % 3); f.stage = 6; own[q].forEach((nd, r) => { for (let g = 0; g < groups; g += 1) { if (some[g] === undefined) continue; v.probs(f, 6, nd, some[g]); for (let a = 0; a < 3; a += 1) o[(((l * 9 + c) * 5 + r) * groups + g) * 3 + a] = v.p[a]; } }); } }); return o; });
  const f = fair(sides.map((x) => x.sets));
  return { tree: POST, c: s.c, lineC: lines.map((e) => e.c), sides, f, live, groupOf: v.group, groups, stored, top, draws };
}

/** The same for the last bets alone. hands need no cards of their own here, only { cl, lo, hi }. */
export function riverFrom(v, s, hands, live) {
  const none = (x) => ({ ...x, n: 0, off: new Uint32Array(x.hands + 1), own: [], cl: [], lo: [], hi: [], str: [], slice: [], ...(x.cut2 ? { str2: [], slice2: [], mix: [] } : {}), doff: new Uint32Array(x.hands + 1), ds: [], dp: [] });
  const sides = hands.map((h) => { const n = h.cl.length; const at = catches(v, { n, live, h: h.h ?? new Uint8Array(n * v.size), cl: h.cl, lo: h.lo, hi: h.hi }, 0); return { n, lo: h.lo, hi: h.hi, sets: [at, none(at), none(at)] }; });
  let groups = 0; const some = []; for (let c = 0; c < v.group.length; c += 1) { groups = max(groups, v.group[c] + 1); some[v.group[c]] = c; }
  const stored = [0, 1].map((q) => { const o = new Float32Array(9 * 5 * groups * 3); let r = 0; POST.who.forEach((w, nd) => { if (w !== q) return; for (let g = 0; g < groups; g += 1) { if (some[g] === undefined) continue; v.probs(s, 6, nd, some[g]); for (let a = 0; a < 3; a += 1) o[(r * groups + g) * 3 + a] = v.p[a]; } r += 1; }); return o; });
  const draws = hands.map((h) => { const o = new Float32Array(h.cl.length * 9); for (let i = 0; i < o.length; i += 3) o[i] = 1; return o; });
  return { tree: POST, c: s.c, lineC: [s.c], sides, f: new Array(9).fill(1), live, groupOf: v.group, groups, stored, top: null, draws, bets: true };
}

/** Average win for `me` when the solve plays both sides. For checking. */
export function selfPlay(solve, me, hands) {
  let a = 0; let b = 0; const s = start();
  for (let i = 0; i < hands; i += 1) {
    solve.lo = 0; solve.hi = 0;
    for (let j = 0; j < 2 * solve.size; j += 1) solve.w[j] = solve.card();
    const x = solve.playOut(s, me, -1, 0, [solve.classify(solve.w, 0), solve.classify(solve.w, solve.size)]);
    a += x; b += x * x;
  }
  a /= hands;
  return { mean: a, se: Math.sqrt((b / hands - a * a) / hands) };
}
