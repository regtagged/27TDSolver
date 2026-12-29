/**
 * Three-handed play for the trainer: small blind, big blind and button until two are left, and then
 * the heads-up engine with whatever the third player put in lying in the pot.
 *
 * Money left by a player who folded adds the same to whoever wins, so a pot with `dead` in it plays
 * like one where both had put in half of that. That is how the engine sees it: half of the dead money is
 * added to what each side has in, and taken off what the player wins when it is over.
 *
 * Two reads the same kind of file for heads-up play, which engine.js then does by itself.
 * One pot has all three in it: every seat raised and the last raise was called twice. The solve does not play that one
 * out; each hand has a worth there (`capped`), its chances if nobody bet again, and the hand ends with it.
 * gpu/three-pack.cpp writes the files from a solve by gpu/limit.cu. Seats here are 0, 1 and 2 in the
 * order they act after the draw: small blind, big blind, button.
 */
import { Deal, Solve, start } from './engine.js';
import { Badugi, version } from './badugi.js';
import { Split } from './split.js';

const { min } = Math;
const ROW = [[-1, 0, 1], [-1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, -1], [15, 16, 17], [18, 19, 20], [21, 22, 23], [24, 25, -1]];
const cat = (k) => (k < 2 ? 0 : k === 2 ? 1 : 2);
const SAMPLE = 20000; const RARE = 0.01;

/** The engine for one game, reading a 3-handed solve: `tree` is tree.json, `early` early.bin. */
const over = (Base) => class extends Base {
  constructor(tree, early, fetch = null) {
    super(null, null); this.fetch = fetch; const e = early.byteOffset & 1 ? early.slice() : early; let at = 0;
    const take = (n, Kind = Uint8Array) => { const t = new Kind(e.buffer, e.byteOffset + at, n); at += n * Kind.BYTES_PER_ELEMENT; return t; };
    const { values: NC, versions, draws, cards, nodes, roots, group } = tree; const rows = nodes.length * 3 + roots.length * 6 * draws; const W = NC * versions;
    Object.assign(this, { tree, NC, size: cards, W, DA: draws, last: tree.last });
    if (cards === 4) { this.cid = take(270725, Uint16Array); this.kept = take(3 * 270725); at += at & 1; } else if (tree.split) {
      // Badeucey and badacey: suits count, so there are more classes of hands than rows, and rank says which row a class is in.
      const [, , n, , , , raw] = new Uint32Array(e.slice(0, 32).buffer); at = 32; Object.assign(this, { cid: take(raw, Uint16Array), strength: take(n, Uint16Array), badugi: take(n, Uint16Array) }); at += 6 * n; this.kept = take(raw * 12); this.rank = take(n, Uint16Array); this.group = take(n, Uint16Array);
    } else { this.cid = take(12376, Uint16Array); this.keep = take(18 * NC); }
    this.worth = take(rows * NC, Int16Array); this.capped = take(nodes.some((x) => x.leaf >= 0) ? 3 * NC : 0, Int16Array); this.early = take(rows * NC); this.second = take(roots.length * 25 * 26 * W); this.third = take(roots.length * 25 * 45 * draws * W / 2);
    if (at !== e.length) throw new Error('part of the solve is damaged');
    if (tree.split) return; this.plain = NC === 6175; // A-5: suits say nothing
    const kinds = cards === 4 ? 4 : versions; this.strength = Uint16Array.from({ length: kinds * NC }, (_, c) => c % NC); this.rank = this.strength; this.group = Uint16Array.from({ length: kinds * NC }, (_, c) => group[c % NC]);
  }

  // In 2-7 a class is the hand's strength, plus NC once its owner has thrown away a card of 7 or lower, where the solve tells those apart.
  classify(h, o, base = 0) { return this.size === 4 ? super.classify(h, o, base) : base + super.classify(h, o); }

  threw(h, o, keep, was) {
    if (this.size === 4) return super.threw(h, o, keep, was); if (this.W === this.NC) return 0; let low = (was / this.NC) | 0;
    for (let i = 0; i < 5; i += 1) if (!(keep >> i & 1) && h[o + i] < 24) low += 1; return min(low, this.tree.versions - 1) * this.NC;
  }

  keepFor(stage, cls, k, h, o) { return this.size === 4 ? super.keepFor(stage, cls, k, h, o) : super.keepFor(stage, this.tree.split ? cls : cls % this.NC, k, h, o); }

  legal(stage, node) { return stage === 0 ? this.tree.nodes[node].child.reduce((m, c, a) => m | (c >= 0 ? 1 << a : 0), 0) : stage & 1 ? (1 << this.DA) - 1 : super.legal(stage, node); }

  first(s, stage, node) { return stage ? this.tree.nodes.length * 3 + (s.pre * 6 + (node ? 1 + min(node - 1, 4) : 0)) * this.DA : node * 3; }

  /** What facing() says before the first draw. */
  front(s) { const x = this.tree.nodes[s.node]; const level = Math.max(...x.put); return { level, owe: x.seat < 0 ? 0 : level - x.put[x.seat], pot: x.put.reduce((a, b) => a + b, 0), paid: x.seat < 0 ? 0 : x.put[x.seat] }; }

  game(s) { return s.pre * 9 + cat((s.d1 / 5) | 0) * 3 + cat(s.d1 % 5); }

  missing() { return false; }

  addGame(g, x) {
    const { W, DA, last, tree } = this; const at = [0, 144 * 26 * W / 2]; at.push(at[1] + tree.keys * 64 * DA * W / 2);
    if (at[2] + tree.keys * 144 * 26 * last / 2 !== x.length) throw new Error('part of the solve is damaged');
    const t = { x, at }; this.games.set(g, t); return t;
  }

  probs(s, stage, node, cls) {
    const { p, NC, DA } = this; const c = this.rank[cls]; p.fill(0);
    if (stage < 2) {
      const at = this.first(s, stage, node) * NC + c; const m = this.legal(stage, node); const n = stage ? DA : 3; let z = 0; let k = 0;
      for (let a = 0; a < n; a += 1) { p[a] = m >> a & 1 ? this.early[at + a * NC] : 0; z += p[a]; k += m >> a & 1; }
      for (let a = 0; a < n; a += 1) p[a] = z ? p[a] / z : m >> a & 1 ? 1 / k : 0; return;
    }
    const W = stage === 6 ? this.last : this.W; const w = stage === 6 ? this.group[cls] : this.size === 4 ? version((cls / NC) | 0, stage >> 1) * NC + c : this.W === NC ? c : cls; const acts = stage & 1 ? null : ROW[node]; const n = acts ? 3 : DA;
    if (stage === 2) { const at = (s.pre * 25 + s.d1) * 26 * W + w; for (let a = 0; a < 3; a += 1) if (acts[a] >= 0) p[a] = this.second[at + acts[a] * W] / 255; return; }
    let x = this.third; let from = 0; let i;
    if (stage === 3) i = ((s.pre * 25 + s.d1) * 9 + s.r1) * 5 + (node ? 1 + min(node - 1, 3) : 0);
    else {
      const g = this.game(s); let t = this.games.get(g); if (!t) { if (!this.fetch) throw new Error('this part of the solve is not loaded'); t = this.addGame(g, this.fetch(g)); }
      x = t.x; from = t.at[(stage - 4)]; const k = stage === 4 ? s.r1 : this.tree.key[s.r1 * 9 + s.r2]; i = k * 16 + s.d2; if (stage === 5) i = i * 4 + (node ? 1 + min(node - 1, 2) : 0); else if (stage === 6) i = i * 9 + s.d3;
    }
    from = from * 2 + i * (acts ? 26 : DA) * W + w;
    for (let a = 0; a < n; a += 1) { const r = acts ? acts[a] : a; if (r >= 0) { const y = from + r * W; p[a] = (x[Math.floor(y / 2)] >> (y % 2 ? 4 : 0) & 15) / 15; } }
  }

  /** Classes of hands dealt at random, to see how often a seat does something. */
  get sample() {
    if (!this.dealt) { const h = new Uint8Array(this.size); const [lo, hi] = [this.lo, this.hi]; this.dealt = Uint16Array.from({ length: SAMPLE }, () => { this.lo = 0; this.hi = 0; for (let i = 0; i < h.length; i += 1) h[i] = this.card(); return this.classify(h, 0); }); this.lo = lo; this.hi = hi; }
    return this.dealt;
  }
};
export const Three = { seven: over(Solve), badugi: over(Badugi), 'ace-five': over(Solve), badeucey: over(Split), badacey: over(Split) };

/** Heads-up play from the same kind of file. engine.js numbers the decisions before the draw its own way. */
const NODE = [0, -1, 2, 5, 8];
export class Two extends over(Solve) {
  legal(stage, node) { return stage ? super.legal(stage, node) : super.legal(0, NODE[node]); }

  first(s, stage, node) { return stage ? super.first(s, stage, node) : NODE[node] * 3; }
}
Two.prototype.front = null; // the engine knows heads-up pots

/** One hand for three. It has what worker.js asks of a Deal; `inner` is that Deal once two are left. */
export class Deal3 {
  constructor(solve, me, cards = null) {
    this.v = solve; this.me = me; this.at = 0; this.inner = null; this.ended = null; this.told = []; this.steps = []; this.deep = false; this.card = null; this.reach = 1;
    this.front = new Deal(solve, 0, cards); solve.lo = this.front.lo; solve.hi = this.front.hi; this.front.s = start();
    const deal = () => { const h = new Uint8Array(solve.size); for (let i = 0; i < h.length; i += 1) h[i] = solve.card(); solve.classify(h, 0); return h; };
    this.hands = [0, 1, 2].map((q) => (q === me ? this.front.hands[0] : deal())); this.gone = [solve.lo, solve.hi];
    this.w = [0, 1, 2].map(() => new Float64Array(SAMPLE).fill(1 / SAMPLE));
  }

  /** The hand as plain data, and back, as Deal does it. */
  pack() { const { v, card, front, inner, ...x } = this; return { ...x, front: front.pack(), inner: inner?.pack() ?? null }; }
  static unpack(solve, { front, inner, ...x }) { return Object.assign(Object.create(Deal3.prototype), x, { v: solve, card: null, front: Deal.unpack(solve, front), inner: inner && Deal.unpack(solve, inner) }); }
  get mark() { return this.inner?.mark; }
  get solved() { return !!this.inner?.solved; }
  get early() { return this.inner?.early || 0; }
  get path() { return this.inner.path; }
  get left() { return this.now.left; }
  adopt(x) { this.inner.adopt(x); }
  set hasty(x) { if (this.inner) this.inner.hasty = x; }
  set aside(x) { if (this.inner) this.inner.aside = x; }
  set tell(x) { if (this.inner) this.inner.tell = x; }
  set hold(x) { if (this.inner) this.inner.hold = x; }
  set quit(x) { if (this.inner) this.inner.quit = x; }
  set clear(x) { if (this.inner) this.inner.clear = x; }

  get node() { return this.v.tree.nodes[this.at]; }
  get root() { return this.v.tree.roots[this.node.root]; }
  get s() { return this.inner ? this.inner.s : this.front.s; }
  get now() { return this.inner ?? this.front; }
  /** The seat still in against the player once two are left, or -1. */
  get versus() { return this.inner ? this.me === this.root.p ? this.root.q : this.root.p : -1; }
  get wants() { return this.inner ? this.inner.wants : null; }
  get due() { return this.inner ? this.inner.due : 0; }
  get gpu() { return this.card; }
  set gpu(x) { this.card = x; if (this.inner) this.inner.gpu = x; }
  set turn(x) { if (this.inner) this.inner.turn = x; }
  set last(x) { if (this.inner) this.inner.last = x; }
  lastBets() { return this.inner.lastBets(); }
  lastDraw(pool) { return this.inner.lastDraw(pool); }
  lastRound() { return this.inner.lastRound(); }
  needs(a, keep) { return this.inner ? this.inner.needs(a, keep) : []; }
  options() { return this.now.options(); }
  facing() { return this.now.facing(); }
  grade(a, keep, line, most) { return this.now.grade(a, keep, line, most); }

  get log() { const { inner, root } = this; return inner ? [...this.told, ...inner.log.map((e) => ({ ...e, seat: e.seat ? root.q : root.p }))] : this.told; }

  get over() {
    if (!this.inner) return this.ended; const x = this.inner.over; if (!x) return null; const { p, q, dead } = this.root;
    return { ...x, won: x.won + dead / 2, ...(x.by === undefined ? {} : { by: x.by ? q : p }) };
  }

  /** Moves on by one choice before the draw. */
  move(a, step) {
    const { seat } = this.node; this.told.push({ stage: 0, seat, label: ['folds', 'calls', 'raises'][a] }); this.steps.push({ ...step, seat, a });
    this.at = this.node.child[a]; this.front.s = { ...start(), node: this.at }; if (this.node.seat >= 0) return;
    const { put, live, root, leaf } = this.node; const { me } = this;
    if (leaf >= 0) { this.ended = { how: 'three', won: this.v.capped[me * this.v.NC + this.v.rank[this.front.cls[0]]] / 500 }; return; }
    if (root < 0 || !(live >> me & 1)) { this.ended = { how: 'fold', by: seat, won: live === 1 << me ? put.reduce((x, y) => x + y, 0) - put[me] : -put[me] }; return; }
    this.pair();
  }

  /** Two are left: hands over to the heads-up engine, with what is known of both. */
  pair() {
    const { v, me, front, root } = this; const seat = me === root.p ? 0 : 1; const other = seat ? root.p : root.q; const mine = this.hands[me];
    const d = new Deal(v, seat, [...mine]); d.hands[seat] = mine; d.hands[1 - seat] = this.hands[other]; d.cls = [0, 1].map((q) => v.classify(d.hands[q], 0)); [d.goneLo, d.goneHi] = this.gone;
    d.s = { ...start(), stage: 1, pre: this.node.root, c: root.c + root.dead / 2 }; d.range = front.range; d.left = front.left; d.reach = front.reach * this.reach; d.deep = this.deep; d.gpu = this.card;
    for (const e of this.steps) { if (e.seat !== me && e.seat !== other) continue; const step = { s: e.s, a: e.a, ...(e.often ? { often: e.often, usual: e.usual } : {}) }; if (e.seat === other) { if (d.n) d.see(step); d.past.push(step); } d.path.push({ ...step, seat: e.seat === me ? seat : 1 - seat }); }
    this.inner = d;
  }

  /** The others act until it is the player's turn, the hand is over, or something has to be loaded or solved. */
  advance() {
    const { v } = this;
    while (!this.inner && !this.ended) {
      const { seat } = this.node;
      if (seat === this.me) break;
      const s = { ...this.front.s }; const w = this.w[seat]; const often = new Float64Array(6); const all = v.sample;
      for (let i = 0; i < SAMPLE; i += 1) if (w[i] > 0) { v.probs(s, 0, s.node, all[i]); for (let a = 0; a < 3; a += 1) often[a] += w[i] * v.p[a]; }
      let usual = 0; for (let a = 1; a < 3; a += 1) if (often[a] > often[usual]) usual = a; const step = { s, often, usual };
      this.front.choose(step, v.classify(this.hands[seat], 0)); const a = v.pick(3);
      if (often[a] > 0) for (let i = 0; i < SAMPLE; i += 1) if (w[i] > 0) { v.probs(s, 0, s.node, all[i]); w[i] *= (often[a] < RARE ? 0 : v.p[a]) / often[a]; }
      this.reach *= often[a]; this.move(a, step);
    }
    this.inner?.advance(); return this;
  }

  apply(a, keep) { if (this.inner) { this.inner.apply(a, keep); return; } const s = { ...this.front.s }; this.front.follow(a); this.move(a, { s }); }
}
