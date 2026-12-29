/**
 * The late rounds as small formulas that know every card a hand has held, so nothing has to be
 * solved while the player waits. gpu/bake.cpp solved the spots, gpu/fitted.cpp fitted the formulas
 * and says how the files are laid out; describe() must match it.
 */
import { POST } from './engine.js';
import { Shapes } from './ranks.js';

const NO = -99; const SL = 40; const HAT = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40]; const HB = HAT.length; const NONE = 65535;
const { min, max } = Math;

/** One round's formulas. play and worth are the files gpu/fitted.cpp writes; worth can be left out. */
class Round {
  constructor(play, worth) {
    const open = (buf) => { const [magic, stage, spots, D, outs, cut, ...many] = new Uint32Array(buf, 0, 9); if (magic !== 0x4b4f4f42) throw new Error('not a book'); let at = 36; const knots = many.map((n) => { const k = new Uint16Array(buf, at, n); at += 2 * n; return k; }); at = at + 3 & ~3; const keys = new Uint32Array(buf, at, spots); at += 4 * spots; return { buf, stage, spots, D, outs, cut, knots, keys, at, each: spots ? (buf.byteLength - at) / spots : 0 }; };
    const p = open(play); this.play = p; this.worth = worth ? open(worth) : null; if (this.worth && (this.worth.D !== p.D || this.worth.spots !== p.spots)) throw new Error('the two halves of the book differ'); if (!Number.isInteger(p.each)) throw new Error('part of the book is missing');
    this.stage = p.stage; const nodes = p.stage === 5 ? 4 : 10; this.ways = []; let a = 0; let b = 0; for (let nd = 0; nd < nodes; nd += 1) { const acts = [0, 1, 2].filter((x) => p.stage === 5 || POST.next[nd][x] !== NO); this.ways.push({ acts, play: a, worth: b }); a += acts.length - 1; b += acts.length; } this.open = new Map();
  }

  find(key) { const { keys } = this.play; let lo = 0; let hi = keys.length; while (lo < hi) { const m = lo + hi >> 1; if (keys[m] < key) lo = m + 1; else hi = m; } return keys[lo] === key ? lo : -1; }

  /** A spot's numbers, kept for the few used last. */
  spot(i, NC) {
    let s = this.open.get(i); if (s) return s; const { play: p, worth: w } = this; let at = p.at + i * p.each; s = { pos: [], th: [], lim: [], val: [], by: [] };
    if (this.stage < 6) { const b = new Uint16Array(p.buf, at, 156); at += 312; for (let q = 0; q < 4; q += 1) { const e = [0, ...b.subarray(q * 39, q * 39 + 39), NC]; const t = new Float32Array(NC); let z = 0; for (let j = 0; j < NC; j += 1) { while (z < SL - 1 && j >= e[z + 1]) z += 1; t[j] = z + (j - e[z]) / max(1, e[z + 1] - e[z]); } s.pos.push(t); } }
    const view = new DataView(p.buf); for (let o = 0; o < p.outs; o += 1) { const l0 = view.getFloat32(at, true); const l1 = view.getFloat32(at + 4, true); const raw = new Int8Array(p.buf, at + 8, p.D); const t = new Float32Array(p.D); for (let j = 0; j < p.D; j += 1) t[j] = raw[j] * (j < p.cut ? l0 : l1); s.th.push(t); at += 8 + p.D; }
    if (w) { const v = new DataView(w.buf); at = w.at + i * w.each; for (let o = 0; o < w.outs; o += 1) { const l = v.getFloat32(at, true); const t = new Float32Array(w.D); for (let j = 0; j < w.D; j += 1) t[j] = v.getInt16(at + 4 + 2 * j, true) * l; s.val.push(t); at += 4 + 2 * w.D; } }
    this.open.set(i, s); if (this.open.size > 24) this.open.delete(this.open.keys().next().value); return s;
  }
}

export class Book {
  /** It has every spot there is, so nothing else is solved to play from. */
  get whole() { return true; }

  /** files: [play, worth] for each round there is, as ArrayBuffers. */
  constructor(v, files) { this.v = v; this.shapes = v.shapes ??= new Shapes(v); this.rounds = []; for (const [play, worth] of files) { const r = new Round(play, worth); this.rounds[r.stage] = r; } this.ix = new Int32Array(128); this.vx = new Float64Array(128); this.m = 0; this.left = new Int32Array(13); this.h = new Float64Array(HB); }

  static key(s, stage) { let k = ((s.pre * 25 + s.d1) * 9 + s.r1) * 16 + s.d2; if (stage > 4) k = k * 9 + s.r2; if (stage > 5) k = k * 9 + s.d3; return k; }

  /** The formulas for where the hand is, or null where it was never solved. */
  at(s, stage = s.stage) { const r = this.rounds[stage]; if (!r) return null; const i = r.find(Book.key(s, stage)); return i < 0 ? null : r.spot(i, this.v.NC); }

  add(i, x) { this.ix[this.m] = i; this.vx[this.m] = x; this.m += 1; }

  curve(base, q, at) { const n = q.length; let c = 0; let f = 0; if (at >= q[n - 1]) c = n - 1; else if (at > q[0]) { while (q[c + 1] <= at) c += 1; f = (at - q[c]) / (q[c + 1] - q[c]); } this.add(base + c, 1 - f); if (f > 0) this.add(base + c + 1, f); }

  hats(pos, w) { let c = 0; while (c < HB - 2 && pos >= HAT[c + 1]) c += 1; const f = (pos - HAT[c]) / (HAT[c + 1] - HAT[c]); this.h[c] += w * (1 - f); this.h[c + 1] += w * f; }

  /** Turns a hand of seat q, with every card it has held, into the numbers the formulas weigh. own: the hands it can make another way, { k, made }. */
  describe(spot, stage, q, cls, lo, hi, own = null) {
    const z = this.shapes; const { left } = this; const [k0, k1, k2] = this.rounds[stage].play.knots; this.m = 0; const seen = Shapes.left(lo, hi, left); const st = z.st[cls];
    if (stage === 6) {
      this.curve(0, k0, st); const K = k0.length; const bk = (b) => k0[Math.floor(b * (K - 1) / 3)]; let at = 0; let f = 0; if (st >= bk(3)) { at = 2; f = 1; } else if (st > bk(0)) { while (st >= bk(at + 1)) at += 1; f = (st - bk(at)) / (bk(at + 1) - bk(at)); }
      for (let c = 0; c < 13; c += 1) if (left[c] < 4) { const w = (4 - left[c]) * 0.5; if (f < 1) this.add(K + at * 13 + c, w * (1 - f)); if (f > 0) this.add(K + (at + 1) * 13 + c, w * f); } return;
    }
    const kind = z.kind[cls]; const fine = z.fine[cls]; const a0 = k0.length; const a1 = k1.length; const a2 = k2.length; let at;
    if (stage === 4) { if (kind === 0) { this.curve(0, k0, st); this.curve(a0, k1, z.d4[cls]); } else if (kind === 1) this.curve(a0 + a1, k1, z.d4[cls]); else this.curve(a0 + 2 * a1, k2, z.d3[cls]); at = a0 + 2 * a1 + a2; } else { this.curve(0, k0, st); this.curve(a0, k1, z.d4[cls]); this.curve(a0 + a1, k2, z.d3[cls]); at = a0 + a1 + a2; }
    this.add(at + fine, 1); at += 7; for (let c = 0; c < 13; c += 1) if (left[c] < 4) this.add(at + fine * 13 + c, 0.5 * (4 - left[c])); at += 91; for (let k = 0; k < 5; k += 1) this.add(at + kind * 13 + z.r[5 * cls + k], 0.5); at += 39;
    for (let k = 0; k < 2; k += 1) {
      if (stage === 4 && k && kind === 0) continue; const pos = spot.pos[q * 2 + k]; this.h.fill(0);
      if (own?.k === k + 1) for (const c of own.made) this.hats(pos[z.st[c]], 2 / own.made.length); else if (!k) { const w = 2 / seen; for (let a = 0; a < 13; a += 1) { const x = z.one[13 * cls + a]; if (left[a] && x !== NONE) this.hats(pos[x], w * left[a]); } } else { const w = 4 / (seen * (seen - 1)); for (let a = 0, i = 91 * cls; a < 13; a += 1) for (let b = a; b < 13; b += 1, i += 1) { const m = a === b ? left[a] * (left[a] - 1) / 2 : left[a] * left[b]; if (m && z.two[i] !== NONE) this.hats(pos[z.two[i]], w * m); } }
      const base = at + (stage === 4 ? (k ? 3 : kind) : kind * 2 + k) * HB; for (let c = 0; c < HB; c += 1) if (this.h[c] > 0) this.add(base + c, this.h[c]);
    }
  }

  dot(t) { let x = 0; const { ix, vx, m } = this; for (let j = 0; j < m; j += 1) x += t[ix[j]] * vx[j]; return x; }

  /** Fills p with how often the hand last described takes each action at a node. */
  play(spot, stage, node, p) {
    const w = this.rounds[stage].ways[stage === 5 ? min(node, 3) : node]; const n = w.acts.length; const u = [0, 0, 0]; let top = 0; for (let a = 1; a < n; a += 1) { u[a] = this.dot(spot.th[w.play + a - 1]); top = max(top, u[a]); }
    let z = 0; for (let a = 0; a < n; a += 1) z += u[a] = Math.exp(u[a] - top); let y = 0; for (let a = 0; a < n; a += 1) { u[a] = u[a] / z < 0.02 ? 0 : u[a] / z; y += u[a]; } p.fill(0); w.acts.forEach((x, a) => { p[x] = u[a] / y; });
  }

  /** Fills out with what each action wins that hand over the whole deal, in big blinds. NaN where it cannot be taken. */
  price(spot, stage, node, out) { const w = this.rounds[stage].ways[stage === 5 ? min(node, 3) : node]; out.fill(NaN); w.acts.forEach((x, a) => { out[x] = this.dot(spot.val[w.worth + a]); }); }
}
