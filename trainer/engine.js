/**
 * Plays heads-up limit 2-7 triple draw against the GPU solve, and prices decisions.
 *
 * It runs in a browser or in node; trainer/pack.js makes its data from the tables
 * gpu/td27.cu exports with --pack:
 *   gto    the average strategy, which the opponent plays;
 *   hero   a player trained against it on every line, which plays out the rest of
 *          the hand when a decision is priced. The average strategy cannot do that
 *          job: it has never practised what follows an action it does not take.
 *
 * A price is what an action wins on average against the hands the opponent would
 * really hold here. Those are tracked as a weighted crowd of sampled hands,
 * reweighted by every action and draw the opponent makes.
 *
 * Seat 0 is the big blind, seat 1 the button. The indexing mirrors slot() there.
 */
const NO = -99;
const PRE = {
  who: [1, 0, 0, 1, 0, 1, 0, 1],
  next: [[-1, 1, 2], [NO, -2, 5], [-1, -3, 3], [-1, -4, 4], [-1, -5, NO], [-1, -6, 6], [-1, -7, 7], [-1, -8, NO]],
  foldPay: [0.5, 1, 1, 2, 3, 1, 2, 3],
  linePay: [1, 2, 3, 4, 2, 3, 4],
  level: [1, 1, 2, 3, 4, 2, 3, 4],
};
const POST = {
  who: [0, 1, 1, 0, 1, 0, 0, 1, 0, 1],
  next: [[NO, 1, 2], [NO, -2, 6], [-1, -3, 3], [-1, -4, 4], [-1, -5, 5], [-1, -6, NO], [-1, -7, 7], [-1, -8, 8], [-1, -9, 9], [-1, -10, NO]],
  foldPay: [0, 0, 0, 1, 2, 3, 0, 1, 2, 3],
  linePay: [0, 1, 2, 3, 4, 1, 2, 3, 4],
  level: [0, 0, 1, 2, 3, 4, 1, 2, 3, 4],
  aggr: [0, 1, 2, 1, 2, 2, 1, 2, 1],
};
const LINES = 3; // raise-or-fold: the ways to reach the first draw

const CHOOSE = Array.from({ length: 20 }, () => new Int32Array(6));
for (let n = 0; n < 20; n += 1) {
  for (let k = 0; k < 6; k += 1) CHOOSE[n][k] = k === 0 ? 1 : n === 0 ? 0 : CHOOSE[n - 1][k - 1] + CHOOSE[n - 1][k];
}
const IDX = new Int32Array(65);
for (let r = 0; r < 13; r += 1) for (let i = 0; i < 5; i += 1) IDX[r * 5 + i] = CHOOSE[r + i][i + 1];

export const actionsAt = (stage) => (stage & 1 ? 6 : 3);
const roundAt = (stage) => (stage ? POST : PRE);
const min = (a, b) => (a < b ? a : b);

/** Decisions at each stage, and where each stage's packed tables sit. */
export function layout({ NC, B3, B4, B6 }) {
  const count = [8 * NC, 7 * LINES * NC, 250 * LINES * NC, 1575 * LINES * B3, 36000 * LINES * B4, 86400 * B4, 1296000 * B6];
  // gto: a byte an action early on, where it is shown; later 4 bits an action, with
  // the third betting action implied. hero: the action, in 4 bits or 2.
  let at = 0; const put = (n) => { const x = [at, at + n]; at += n; return x; };
  const gto = count.map((n, i) => put(i < 3 ? n * actionsAt(i) : i & 1 ? n * 3 : n));
  const hero = count.map((n, i) => put(Math.ceil(n / (i & 1 ? 2 : 4))));
  return { count, gto, hero, total: at };
}

export class Solve {
  /** `abs` is gpu/abs.bin, `data` the packed solve. */
  constructor(abs, data) {
    const u16 = (from, n) => new Uint16Array(abs.buffer.slice(abs.byteOffset + from, abs.byteOffset + from + 2 * n));
    const [NC, B3, B4, B6] = new Uint32Array(abs.buffer.slice(abs.byteOffset, abs.byteOffset + 16));
    Object.assign(this, { NC, B3, B4, B6 });
    let at = 16;
    const take = (n) => { const t = u16(at, n); at += 2 * n; return t; };
    this.cid = take(12376);
    this.strength = take(NC);
    this.b3 = take(NC);
    this.b4 = take(NC);
    this.b6 = take(NC);
    this.keep = abs.slice(at, at + 18 * NC);

    const where = layout(this);
    if (data.length !== where.total) throw new Error(`the solve does not match abs.bin: ${data.length} bytes, wanted ${where.total}`);
    this.gto = where.gto.map(([x, y]) => data.subarray(x, y));
    this.hero = where.hero.map(([x, y]) => data.subarray(x, y));
    this.p = new Float64Array(6);
    this.w = new Uint8Array(10);
    this.seed = (Math.random() * 2 ** 31) | 0;
    this.lo = 0; // cards gone, 26 to a word
    this.hi = 0;
    this.folded = -1;
  }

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

  slot(s, stage, node, cls) {
    let i;
    switch (stage) {
      case 0: i = node * this.NC + cls; break;
      case 1: i = (s.pre * 7 + node) * this.NC + cls; break;
      case 2: i = ((s.pre * 25 + s.d1) * 10 + node) * this.NC + cls; break;
      case 3: i = (((s.pre * 9 + s.r1) * 25 + s.d1) * 7 + node) * this.B3 + this.b3[cls]; break;
      case 4: i = (((s.pre * 9 + s.r1) * 400 + s.d1 * 16 + s.d2) * 10 + node) * this.B4 + this.b4[cls]; break;
      case 5: i = ((s.key * 400 + s.d1 * 16 + s.d2) * 6 + min(node, 5)) * this.B4 + this.b4[cls]; break;
      default: i = (((s.key * 400 + s.d1 * 16 + s.d2) * 9 + s.d3) * 10 + node) * this.B6 + this.b6[cls];
    }
    return i;
  }

  legal(stage, node) {
    if (stage & 1) return 63;
    if (stage === 0 && node === 0) return 5;
    const x = roundAt(stage).next[node];
    return (x[0] !== NO ? 1 : 0) | 2 | (x[2] !== NO ? 4 : 0);
  }

  /** Fills this.p. False where the table was never visited, and play is uniform. */
  probs(t, s, stage, node, cls) {
    const at = this.slot(s, stage, node, cls); const n = actionsAt(stage); const m = this.legal(stage, node); const u = t[stage];
    const { p } = this; let z = 0; let k = 0;
    if (t === this.hero) {
      const c = stage & 1 ? u[at >> 1] >> ((at & 1) << 2) & 15 : u[at >> 2] >> ((at & 3) << 1) & 3;
      for (let a = 0; a < n; a += 1) p[a] = 0;
      if (c) { p[c - 1] = 1; z = 1; }
    } else if (stage < 3) for (let a = 0; a < n; a += 1) p[a] = u[at * n + a];
    else if (stage & 1) for (let a = 0; a < 3; a += 1) { const b = u[at * 3 + a]; p[2 * a] = b >> 4; p[2 * a + 1] = b & 15; } else {
      const b = u[at]; const seen = b !== 255; p[0] = seen ? b >> 4 : 0; p[1] = seen ? b & 15 : 0; p[2] = seen ? 15 - p[0] - p[1] : 0;
    }
    z = 0;
    for (let a = 0; a < n; a += 1) { if (!(m >> a & 1)) p[a] = 0; else k += 1; z += p[a]; }
    for (let a = 0; a < n; a += 1) p[a] = z ? p[a] / z : m >> a & 1 ? 1 / k : 0;
    return z > 0;
  }

  /** Where a trained player was never tested, it falls back on the solve. */
  play(t, s, stage, node, cls) { if (!this.probs(t, s, stage, node, cls) && t !== this.gto) this.probs(this.gto, s, stage, node, cls); }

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
  redraw(h, o, keep) {
    for (let i = 0; i < 5; i += 1) if (!(keep >> i & 1)) h[o + i] = this.card();
    return this.classify(h, o);
  }

  keepFor(stage, cls, k) { return this.keep[((stage >> 1) * this.NC + cls) * 6 + k]; }

  static endRound(s, stage, line) {
    const r = roundAt(stage);
    s.c += r.linePay[line] * (stage >= 4 ? 2 : 1);
    if (stage === 0) s.pre = line - 1;
    else if (stage === 2) s.r1 = line;
    else if (stage === 4) s.key = r.aggr[line] ? 7 + (s.c - 3) * 2 + r.aggr[line] : s.c - 1;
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
   * `keep` what it holds on to if it is a draw. Returns what seat `me` wins over
   * the whole hand.
   */
  playOut(from, me, first, keep, mine = this.hero) {
    const s = { ...from }; const h = this.w;
    let c0 = this.classify(h, 0); let c1 = this.classify(h, 5);
    let { stage, node, bb } = s; let forced = first; this.folded = -1; // who gave up, for explain.js
    for (; stage < 7; stage += 1) {
      if (stage & 1) {
        for (let seat = node ? 1 : 0; seat < 2; seat += 1) {
          const cls = seat ? c1 : c0; let k; let m;
          if (forced >= 0) { k = forced; m = keep; forced = -1; } else {
            this.play(seat === me ? mine : this.gto, s, stage, seat ? 1 + bb : 0, cls);
            k = this.pick(6); m = this.keepFor(stage, cls, k);
          }
          const now = k ? this.redraw(h, seat * 5, m) : cls;
          if (seat) { c1 = now; Solve.setDraws(s, stage >> 1, bb, k); } else { c0 = now; bb = k; }
        }
      } else {
        const r = roundAt(stage);
        for (;;) {
          const seat = r.who[node]; let a;
          if (forced >= 0) { a = forced; forced = -1; } else {
            this.play(seat === me ? mine : this.gto, s, stage, node, seat ? c1 : c0); a = this.pick(3);
          }
          const nx = r.next[node][a];
          if (nx === -1) { this.folded = seat; const x = Solve.paid(s, stage, node); return seat === me ? -x : x; }
          if (nx < 0) { Solve.endRound(s, stage, -nx - 2); break; }
          node = nx;
        }
      }
      node = 0;
    }
    const a = this.strength[me ? c1 : c0]; const b = this.strength[me ? c0 : c1];
    return a < b ? s.c : a > b ? -s.c : 0;
  }
}

const start = () => ({ stage: 0, node: 0, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, key: 0, c: 0, bb: 0 });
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
const bits = (cards) => { let lo = 0; let hi = 0; for (const c of cards) if (c < 26) lo |= 1 << c; else hi |= 1 << (c - 26); return [lo, hi]; };

const v0 = (solve) => { solve.lo = 0; solve.hi = 0; };

export class Deal {
  /** `cards` fixes the player's hand, for tests and for replaying a spot. */
  constructor(solve, me, cards = null) {
    this.v = solve; this.me = me; this.s = start(); this.log = []; this.over = null;
    solve.lo = 0; solve.hi = 0;
    if (cards) [solve.lo, solve.hi] = bits(cards);
    const deal = () => { const h = new Uint8Array(5); for (let i = 0; i < 5; i += 1) h[i] = solve.card(); return h; };
    const mine = cards ? Uint8Array.from(cards) : deal();
    [this.lo, this.hi] = bits(mine); // cards the player has seen
    this.hands = [];
    this.hands[me] = mine; this.hands[1 - me] = deal();
    this.goneLo = solve.lo; this.goneHi = solve.hi; // cards really gone
    this.cls = [0, 1].map((p) => solve.classify(this.hands[p], 0));
    this.crowd();
    // What the player could hold as far as the opponent knows, playing the solve.
    const n = CROWD_MINE; this.range = { h: new Uint8Array(n * 5), cl: new Uint16Array(n), lo: new Int32Array(n), hi: new Int32Array(n), wt: new Float64Array(n).fill(1 / n) };
    for (let i = 0; i < n; i += 1) {
      v0(solve); for (let j = 0; j < 5; j += 1) this.range.h[i * 5 + j] = solve.card();
      this.range.cl[i] = solve.classify(this.range.h, i * 5); this.range.lo[i] = solve.lo; this.range.hi[i] = solve.hi;
    }
    this.left = false; // true once the player has made a play the solve hardly ever makes
    this.reach = 1; // how often both sides' choices so far lead here
  }

  /** Prices here come from play that is too little trained to grade against. */
  get rough() { return this.left || this.reach < THIN_LINE; }

  /** How often the player's seat takes each action here, over every hand it could hold. */
  shares() {
    const { v, range } = this; const { stage, node } = this.s; const n = actionsAt(stage); const out = new Float64Array(6);
    for (let i = 0; i < range.cl.length; i += 1) if (range.wt[i] > 0) { v.probs(v.gto, this.s, stage, node, range.cl[i]); for (let a = 0; a < n; a += 1) out[a] += range.wt[i] * v.p[a]; }
    return out;
  }

  /** Narrows that range by the action just chosen. */
  follow(a) {
    const { v, range } = this; const { stage, node } = this.s; let z = 0;
    if (this.left) return;
    const w = range.wt.map((x, i) => { if (!(x > 0)) return 0; v.probs(v.gto, this.s, stage, node, range.cl[i]); const y = x * v.p[a]; z += y; return y; });
    this.reach *= z;
    if (z < RARE) { this.left = true; return; }
    for (let i = 0; i < w.length; i += 1) {
      range.wt[i] = w[i] / z;
      if (stage & 1 && a && w[i] > 0) {
        v.lo = range.lo[i]; v.hi = range.hi[i];
        range.cl[i] = v.redraw(range.h, i * 5, v.keepFor(stage, range.cl[i], a)); range.lo[i] = v.lo; range.hi[i] = v.hi;
      }
    }
  }

  /** Hands the opponent could have been dealt, sampled. */
  crowd() {
    const { v } = this;
    this.n = CROWD; this.h = new Uint8Array(CROWD * 5); this.cl = new Uint16Array(CROWD);
    this.plo = new Int32Array(CROWD); this.phi = new Int32Array(CROWD); this.wt = new Float64Array(CROWD).fill(1 / CROWD);
    for (let i = 0; i < CROWD; i += 1) {
      v.lo = this.lo; v.hi = this.hi;
      for (let j = 0; j < 5; j += 1) this.h[i * 5 + j] = v.card();
      this.cl[i] = v.classify(this.h, i * 5);
      this.plo[i] = v.lo & ~this.lo; this.phi[i] = v.hi & ~this.hi;
    }
  }

  /** Reweights the crowd and drops the hands that are now impossible. */
  sift(weigh) {
    let k = 0; let z = 0;
    for (let i = 0; i < this.n; i += 1) {
      const w = this.wt[i] * weigh(i);
      if (!(w > 0)) continue;
      if (k !== i) {
        this.h.copyWithin(k * 5, i * 5, i * 5 + 5);
        this.cl[k] = this.cl[i]; this.plo[k] = this.plo[i]; this.phi[k] = this.phi[i];
      }
      this.wt[k] = w; z += w; k += 1;
    }
    this.n = k;
    for (let i = 0; i < k; i += 1) this.wt[i] /= z;
  }

  get seat() { const { stage, node } = this.s; return stage & 1 ? (node ? 1 : 0) : roundAt(stage).who[node]; }

  /** The opponent acts until it is the player's turn or the hand is over. */
  advance() {
    const { v } = this; const op = 1 - this.me;
    while (!this.over && this.seat === op) {
      const { stage, node } = this.s;
      // Lines it hardly ever takes are poorly learned, and no use to practise against, so
      // it leaves them out and the hand plays its next choice.
      const n = actionsAt(stage); const often = new Float64Array(6);
      for (let i = 0; i < this.n; i += 1) { v.probs(v.gto, this.s, stage, node, this.cl[i]); for (let x = 0; x < n; x += 1) often[x] += this.wt[i] * v.p[x]; }
      let usual = 0; for (let x = 1; x < n; x += 1) if (often[x] > often[usual]) usual = x;
      const choose = (cls) => {
        v.probs(v.gto, this.s, stage, node, cls); let z = 0;
        for (let x = 0; x < n; x += 1) { if (often[x] < RARE) v.p[x] = 0; z += v.p[x]; }
        for (let x = 0; x < n; x += 1) v.p[x] = z > 0 ? v.p[x] / z : Number(x === usual);
      };
      choose(this.cls[op]);
      const a = v.pick(n); this.reach *= often[a];
      this.sift((i) => { choose(this.cl[i]); return v.p[a]; });
      if (stage & 1 && a) {
        for (let i = 0; i < this.n; i += 1) {
          v.lo = this.lo | this.plo[i]; v.hi = this.hi | this.phi[i];
          this.cl[i] = v.redraw(this.h, i * 5, v.keepFor(stage, this.cl[i], a));
          this.plo[i] = v.lo & ~this.lo; this.phi[i] = v.hi & ~this.hi;
        }
      }
      this.apply(a, stage & 1 ? v.keepFor(stage, this.cls[op], a) : 0);
    }
    return this;
  }

  /** Moves the hand on by one action, whoever's it is. */
  apply(a, keep) {
    const { v, s, seat } = this;
    if (seat === this.me) this.follow(a);
    if (s.stage & 1) {
      const before = [...this.hands[seat]];
      if (a) {
        v.lo = this.goneLo; v.hi = this.goneHi;
        this.cls[seat] = v.redraw(this.hands[seat], 0, keep);
        this.goneLo = v.lo; this.goneHi = v.hi;
      }
      const got = [...this.hands[seat]].filter((c) => !before.includes(c));
      if (seat === this.me && a) {
        const [lo, hi] = bits(got);
        this.lo |= lo; this.hi |= hi;
        this.sift((i) => (this.plo[i] & lo || this.phi[i] & hi ? 0 : 1));
      }
      this.log.push({ stage: s.stage, seat, draw: a, thrown: before.filter((c, i) => !(keep >> i & 1)), got });
      if (seat === 0) { s.bb = a; s.node = 1 + a; } else { Solve.setDraws(s, s.stage >> 1, s.bb, a); s.stage += 1; s.node = 0; s.bb = 0; }
      return;
    }
    const { owe, level } = this.facing();
    this.log.push({ stage: s.stage, seat, label: a === 0 ? 'folds' : a === 1 ? (owe ? 'calls' : 'checks') : level ? 'raises' : 'bets' });
    const nx = roundAt(s.stage).next[s.node][a];
    if (nx === -1) { const x = Solve.paid(s, s.stage, s.node); this.over = { how: 'fold', by: seat, won: seat === this.me ? -x : x }; return; }
    if (nx >= 0) { s.node = nx; return; }
    Solve.endRound(s, s.stage, -nx - 2);
    s.stage += 1; s.node = 0;
    if (s.stage === 7) {
      const [m, o] = [this.me, 1 - this.me].map((q) => v.strength[this.cls[q]]);
      this.over = { how: 'showdown', won: m < o ? s.c : m > o ? -s.c : 0 };
    }
  }

  /** The bet level, what the seat to act owes, and what is in the middle. */
  facing() {
    const { stage, node, c } = this.s;
    if (stage & 1 || stage > 6) return { level: 0, owe: 0, pot: 2 * c };
    const level = roundAt(stage).level[node]; const put = level * (stage >= 4 ? 2 : 1); const paid = Solve.paid(this.s, stage, node) - c;
    return { level, owe: put - paid, pot: 2 * c + put + paid };
  }

  /** What the player may do now, with how often the solve does it. */
  options() {
    const { v } = this; const { stage, node } = this.s; const cls = this.cls[this.me];
    const known = v.probs(v.gto, this.s, stage, node, cls); const f = [...v.p];
    const m = v.legal(stage, node); const { owe, level } = this.facing(); const out = [];
    for (let a = 0; a < actionsAt(stage); a += 1) {
      if (!(m >> a & 1)) continue;
      const label = stage & 1 ? (a ? `Draw ${a}` : 'Stand pat') : a === 0 ? 'Fold' : a === 1 ? (owe ? 'Call' : 'Check') : level ? 'Raise' : 'Bet';
      out.push({ a, label, freq: known ? f[a] : null, keep: stage & 1 ? v.keepFor(stage, cls, a) : 0 });
    }
    return out;
  }

  /**
   * Prices every option, and the player's own discards if they differ from the
   * solver's. Each option meets the same opponents and the same luck, so the
   * differences are far steadier than the values. Stops once `loss` is clear of
   * `line`, or as steady as it needs to be.
   *
   * `ref` is the option the loss is measured from. That is the best one, unless the
   * player drew a number the solve often draws but threw other cards: then it is the
   * solve's own version of that draw, so only the choice of cards is judged.
   */
  grade(a, keep, line = 0.25, most = 80000) {
    const { v, me } = this; const mine = [...this.hands[me]]; const opts = this.options();
    const share = this.left ? null : this.shares(); const tested = (o) => !share || share[o.a] >= RARE;
    let chosen = opts.findIndex((o) => o.a === a); const same = chosen;
    if (this.s.stage & 1) {
      const ranks = (m) => mine.filter((c, i) => m >> i & 1).map((c) => c >> 2).join();
      if (ranks(opts[chosen].keep) !== ranks(keep)) {
        opts.push({ ...opts[chosen], keep, freq: null, label: `${opts[chosen].label}, your cards`, own: true });
        chosen = opts.length - 1;
      }
    }
    if (this.n < 200) return { opts, chosen, best: chosen, ref: chosen, loss: 0, se: 0, wrongCards: false, thin: true };

    const cum = new Float64Array(this.n); let z = 0;
    for (let i = 0; i < this.n; i += 1) { z += this.wt[i]; cum[i] = z; }
    const k = opts.length; const sum = new Float64Array(k); const cross = new Float64Array(k * k); const x = new Float64Array(k);
    const batch = 10000; let n = 0; let best = 0; let loss = 0; let se = 1; const real = v.seed;
    const gap = (i, j) => {
      const p = min(i, j); const q = i + j - p; const by = (sum[i] - sum[j]) / n;
      return [by, Math.sqrt(Math.max(0, (cross[p * k + p] + cross[q * k + q] - 2 * cross[p * k + q]) / n - by * by) / n)];
    };
    while (n < most) {
      const shift = Math.random(); let i = 0;
      for (let b = 0; b < batch; b += 1) {
        const u = (b + shift) / batch * z;
        while (i < this.n - 1 && cum[i] < u) i += 1;
        const seed = (Math.random() * 2 ** 32) | 0;
        for (let j = 0; j < k; j += 1) {
          v.seed = seed;
          for (let q = 0; q < 5; q += 1) { v.w[me * 5 + q] = mine[q]; v.w[(1 - me) * 5 + q] = this.h[i * 5 + q]; }
          v.lo = this.lo | this.plo[i]; v.hi = this.hi | this.phi[i];
          x[j] = v.playOut(this.s, me, opts[j].a, opts[j].keep);
          sum[j] += x[j];
        }
        for (let p = 0; p < k; p += 1) for (let q = p; q < k; q += 1) cross[p * k + q] += x[p] * x[q];
      }
      n += batch;
      best = -1;
      for (let j = 0; j < k; j += 1) if (tested(opts[j]) && (best < 0 || sum[j] > sum[best])) best = j;
      [loss, se] = gap(best, chosen);
      if (n >= 20000 && (Math.abs(loss - line) > 3 * se || se < 0.01)) break;
    }
    v.seed = real;
    let mix = 0;
    opts.forEach((o, j) => {
      const [by, e] = gap(best, j); o.ev = sum[j] / n; const level = j === best || by <= Math.max(CLOSE, 2 * e);
      o.close = level && tested(o); o.unsure = level && !tested(o);
      if (o.close) mix += o.freq ?? 0;
    });
    // What to do here. The stored strategy can favour a clearly worse play, because it
    // answers several situations at once, so only its mix among equals is used.
    const top = best;
    opts.forEach((o, j) => { o.play = mix < 0.05 ? Number(j === top) : o.close ? (o.freq ?? 0) / mix : 0; });
    opts.forEach((o, j) => { if (o.play > opts[best].play) best = j; });
    // The same number of cards is as good as anything, so the question is only which cards.
    const ref = opts[chosen].own && opts[same].close ? same : top;
    [loss, se] = gap(ref, chosen);
    if (opts[chosen].close || opts[chosen].unsure) loss = 0;
    const wrongCards = !!opts[chosen].own && opts[ref].a === a && loss >= 0.02;
    return { opts, chosen, best, ref, loss, se, n, wrongCards, top: opts[top].ev, rough: this.rough };
  }
}

/** Average win for `me` against the solve, playing `table`. For checking. */
export function selfPlay(solve, me, table, hands) {
  let a = 0; let b = 0; const s = start();
  for (let i = 0; i < hands; i += 1) {
    solve.lo = 0; solve.hi = 0;
    for (let j = 0; j < 10; j += 1) solve.w[j] = solve.card();
    const x = solve.playOut(s, me, -1, 0, table);
    a += x; b += x * x;
  }
  a /= hands;
  return { mean: a, se: Math.sqrt((b / hands - a * a) / hands) };
}
