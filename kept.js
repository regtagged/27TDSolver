import { POST } from './engine.js';
import { Shapes } from './ranks.js';

/**
 * Plays a late round from hands that were solved earlier and saved with what they do. A hand takes its play from those most like it:
 * what it is and what one or two new cards would make of it, given all it has seen, and then which cards it keeps from the other side.
 */
const pop = (x) => { x -= x >>> 1 & 0x55555555; x = (x & 0x33333333) + (x >>> 2 & 0x33333333); x = x + (x >>> 4) & 0x0f0f0f0f; return Math.imul(x, 0x01010101) >>> 24; };

const F = 7;
export class Match {
  /** hands: { cl, lo, hi, h }, the first n of which are saved; play(i) gives the W numbers of hand i, and worth(i) what each of those choices wins it. One hand's worth is
   * partly luck, as the solve gave it only a few of the cards it could draw, so the play goes by that of the hands alike together: a choice worth `even` less than the best is not made. gone: how much one card of difference in all a hand has held counts, soft: how alike is alike. */
  constructor(v, stage, hands, n, play, W, { near = 12, gone = 0.01, soft = 0.01, pat = 1, one = 1, two = 0.5, cut = 0, even = 0.03, worth = null, follow = true } = {}) {
    this.shapes = v.shapes ??= new Shapes(v); this.w = [pat, one, two]; Object.assign(this, { v, stage, n, W, cut, even, follow, told: worth && new Float32Array(n * W), val: new Float32Array(W), near, gone, soft, out: new Float32Array(W), key: new Uint32Array(2), f: new Float32Array(F), left: new Int32Array(13), a: new Uint32Array(n), b: new Uint32Array(n), fs: new Float32Array(n * F), play: new Float32Array(n * W), best: new Float64Array(near), who: new Int32Array(near) });
    // Where each strength stands among the hands there will be in the end.
    const most = v.strength.reduce((x, y) => Math.max(x, y), 0) + 1; const many = new Float64Array(most); const { one: up } = this.shapes;
    for (let i = 0; i < n; i += 1) { const c = hands.cl[i]; if (stage === 6 || v.strength[c] < most / 3 && this.shapes.kind?.[c] === 0) many[v.strength[c]] += 13; else for (let a = 0; a < 13; a += 1) { const x = up[13 * c + a]; if (x < most) many[x] += 1; } }
    const all = many.reduce((x, y) => x + y, 0); let z = 0; this.at = Float32Array.from(many, (x) => { const y = z + x / 2; z += x; return y / all; });
    const fs = new Float32Array(n * F); const ks = new Uint32Array(n * 2); const sums = new Float64Array(n); for (let i = 0; i < n; i += 1) { this.look(hands.cl[i], hands.lo[i], hands.hi[i]); fs.set(this.f, i * F); ks.set(this.key, i * 2); sums[i] = this.f.reduce((x, y) => x + y, 0); }
    const by = Uint32Array.from({ length: n }, (_, i) => i).sort((x, y) => sums[x] - sums[y]); this.sum = Float64Array.from(by, (i) => sums[i]); by.forEach((i, j) => { this.a[j] = ks[i * 2]; this.b[j] = ks[i * 2 + 1]; this.fs.set(fs.subarray(i * F, i * F + F), j * F); this.play.set(play(i), j * W); this.told?.set(worth(i), j * W); });
  }

  /** What tells such a hand from another. own: where other cards are kept than the solve would keep, the hands that can come of it. */
  look(cl, lo, hi, own = null) {
    const { f, at, left, key, stage, shapes: z, w } = this; const seen = Shapes.left(lo, hi, left); f.fill(0); f[0] = w[0] * at[z.st[cl]]; key.fill(0); for (let r = 0; r < 13; r += 1) key[r < 7 ? 0 : 1] |= (15 >> left[r]) << (r < 7 ? r : r - 7) * 4;
    if (stage === 6) return; const add = (o, st, p) => { const x = st < at.length ? at[st] : 1; f[o] += p * x; f[o + 1] += p * Math.min(1, x / 0.15); f[o + 2] += p * Math.min(1, x / 0.4); };
    const skip = own?.k ?? 0; if (skip) { const o = skip === 1 ? 1 : 4; for (const c of own.made) add(o, z.st[c], w[skip] / own.made.length); }
    if (skip !== 1) for (let a = 0; a < 13; a += 1) if (left[a]) add(1, z.one[13 * cl + a], w[1] * left[a] / seen); const u = w[2] * 2 / (seen * (seen - 1));
    if (skip !== 2) for (let a = 0, i = 91 * cl; a < 13; a += 1) for (let b = a; b < 13; b += 1, i += 1) { const m = a === b ? left[a] * (left[a] - 1) / 2 : left[a] * left[b]; if (m) add(4, z.two[i], u * m); }
  }

  /** Puts in `out` what such a hand does, and in `val` what each choice wins it. Goes outwards from where the sum of what tells hands apart is the same: that sum is never further off than the hands are. */
  find(cl, lo, hi, own = null) {
    this.look(cl, lo, hi, own); const { a, b, fs, f, sum, best, who, near, out, W, gone, soft, n, stage } = this; const [k0, k1] = this.key; best.fill(Infinity); let worst = Infinity; const [f0, f1, f2, f3, f4, f5, f6] = f; const s = f0 + f1 + f2 + f3 + f4 + f5 + f6;
    let up = 0; { let h = n; while (up < h) { const m = up + h >> 1; if (sum[m] < s) up = m + 1; else h = m; } } let down = up - 1;
    while (up < n || down >= 0) {
      const du = up < n ? sum[up] - s : Infinity; const dd = down >= 0 ? s - sum[down] : Infinity; let i; if (du < dd) { if (du >= worst) break; i = up; up += 1; } else { if (dd >= worst) break; i = down; down -= 1; } const q = i * F;
      let x = Math.abs(fs[q] - f0); if (stage < 6) x += Math.abs(fs[q + 1] - f1) + Math.abs(fs[q + 2] - f2) + Math.abs(fs[q + 3] - f3) + Math.abs(fs[q + 4] - f4) + Math.abs(fs[q + 5] - f5) + Math.abs(fs[q + 6] - f6); if (x >= worst) continue; x += gone * (pop(a[i] ^ k0) + pop(b[i] ^ k1)); if (x >= worst) continue;
      let j = near - 1; for (; j > 0 && best[j - 1] > x; j -= 1) { best[j] = best[j - 1]; who[j] = who[j - 1]; } best[j] = x; who[j] = i; worst = best[near - 1];
    }
    const { told, val, even } = this; out.fill(0); val.fill(0); let z = 0; for (let j = 0; j < near && best[j] < Infinity; j += 1) { const w = 1 / (soft + best[j] - best[0]) ** 2; z += w; const at = who[j] * W; for (let k = 0; k < W; k += 1) { out[k] += w * this.play[at + k]; if (told) val[k] += w * told[at + k]; } } for (let k = 0; k < W; k += 1) out[k] /= z; const { cut } = this; if (told) for (let k = 0; k < W; k += 1) val[k] /= z; if (told && this.follow) for (let k = 0; k < W; k += 3) { let top = k; for (let j = k; j < k + 3; j += 1) { if (val[j] > val[top]) top = j; } let y = 0; for (let j = k; j < k + 3; j += 1) { if (val[top] - val[j] > even) out[j] = 0; y += out[j]; } if (y < 0.05) for (let j = k; j < k + 3; j += 1) out[j] = Number(j === top); else for (let j = k; j < k + 3; j += 1) out[j] /= y; }
    if (cut) for (let k = 0; k < W; k += 3) { let y = 0; for (let j = k; j < k + 3; j += 1) { if (out[j] < cut) out[j] = 0; y += out[j]; } if (y) for (let j = k; j < k + 3; j += 1) out[j] /= y; } return out;
  }
}

const NO = -99; const { min, max } = Math; const MAGIC = 0x5450454b; const KNOWN = 20000;
// How each round is best matched, by gpu/keep-test.mjs: at the last draw the play goes by the averaged worth.
const HOW = { 4: { gone: 0.03, cut: 0.1, follow: false }, 5: { gone: 0.03, cut: 0.1, even: 0.05 }, 6: { gone: 0.03, follow: false } };
/** The choices of seat q in a round: [place among its numbers, own node * 3 + action]. At the last draw the big blind has one node, the button one for each draw of the big blind. */
export const slots = (stage, q) => (stage === 5 ? Array.from({ length: q ? 9 : 3 }, (_, i) => i) : POST.who.flatMap((w, nd) => (w === q ? [nd] : [])).flatMap((nd, r) => [0, 1, 2].filter((a) => POST.next[nd][a] !== NO).map((a) => r * 3 + a)));
const OWN = [0, 1].map((q) => { const o = new Int32Array(10).fill(-1); let r = 0; POST.who.forEach((w, nd) => { if (w === q) { o[nd] = r; r += 1; } }); return o; });

/** A spot's file: 'KEPT', stage, hands a side, then for each side the hands (class, cards held) and for each choice how often it is made (0 to 255) and what it wins (in 800ths of a big blind). */
export function writeSpot(stage, sides) {
  const n = sides[0].cl.length; const size = 12 + sides.reduce((z, _, q) => z + n * (10 + 3 * slots(stage, q).length), 0); const o = new Uint8Array(size); const d = new DataView(o.buffer); d.setUint32(0, MAGIC, true); d.setUint32(4, stage, true); d.setUint32(8, n, true); let at = 12;
  const put = (t) => { o.set(new Uint8Array(t.buffer, t.byteOffset, t.byteLength), at); at += t.byteLength; };
  sides.forEach((x, q) => { put(Int32Array.from(x.lo)); put(Int32Array.from(x.hi)); put(Uint16Array.from(x.cl)); for (const k of slots(stage, q)) { const w = new Int16Array(n); for (let i = 0; i < n; i += 1) w[i] = max(-32767, min(32767, Math.round(x.worth[i * 15 + k] * 800))); put(w); } for (const k of slots(stage, q)) { const p = new Uint8Array(n); for (let i = 0; i < n; i += 1) p[i] = Math.round(x.play[i * 15 + k] * 255); put(p); } });
  return o;
}

/** Late rounds solved in full beforehand. Stands where the book of formulas does: a spot is looked up by the bets and draws so far, and a hand plays as those most like it did there. */
export class Kept {
  /** files: Map of a spot's key (round * 2^32 + Book.key) to its file, or a function that gives one or null. */
  constructor(v, files) { this.v = v; this.few = 0; this.file = typeof files === 'function' ? files : (k) => files.get(k) ?? null; this.open = new Map(); this.crowd = 3000; }

  static id(s, stage) { let k = ((s.pre * 25 + s.d1) * 9 + s.r1) * 16 + s.d2; if (stage > 4) k = k * 9 + s.r2; if (stage > 5) k = k * 9 + s.d3; return stage * 2 ** 32 + k; }

  at(s, stage = s.stage) {
    const id = Kept.id(s, stage); let x = this.open.get(id); if (x !== undefined) return x; const f = this.file(id); if (!f) { this.open.set(id, null); return null; }
    const d = new DataView(f.buffer, f.byteOffset); if (d.getUint32(0, true) !== MAGIC || d.getUint32(4, true) !== stage) throw new Error('not a saved spot'); const n = d.getUint32(8, true); let at = 12; const take = (T, m) => { const t = new T(f.buffer.slice(f.byteOffset + at, f.byteOffset + at + m * T.BYTES_PER_ELEMENT)); at += t.byteLength; return t; };
    x = { sides: [0, 1].map((q) => { const lo = take(Int32Array, n); const hi = take(Int32Array, n); const cl = take(Uint16Array, n); const S = slots(stage, q); const worth = new Float32Array(n * 15).fill(-1e3); const play = new Float32Array(n * 15); for (const k of S) { const t = take(Int16Array, n); for (let i = 0; i < n; i += 1) worth[i * 15 + k] = t[i] / 800; } for (const k of S) { const t = take(Uint8Array, n); for (let i = 0; i < n; i += 1) play[i * 15 + k] = t[i] / 255; } const W = stage === 5 && !q ? 3 : stage === 5 ? 9 : 15; return new Match(this.v, stage, { cl, lo, hi }, n, (i) => play.subarray(i * 15, i * 15 + W), W, { ...HOW[stage], worth: (i) => worth.subarray(i * 15, i * 15 + W) }); }) };
    this.open.set(id, x); if (this.open.size > 16) this.open.delete(this.open.keys().next().value); return x;
  }

  describe(spot, stage, q, cls, lo, hi, own = null) {
    const m = spot.sides[q]; this.q = q; const W = m.W; const c = spot.known?.[q] ?? ((spot.known ??= [])[q] = { at: new Map(), n: 0, cl: new Uint16Array(KNOWN), out: new Float32Array(KNOWN * W), val: new Float32Array(KNOWN * W) }); this.now = c;
    // One look at a hand tells what it does all through the round, and every choice asks again of the same hands.
    const key = lo * 2 ** 26 + hi; let i = own ? undefined : c.at.get(key); if (i !== undefined && c.cl[i] === cls) { this.of = i * W; return; }
    m.find(cls, lo, hi, own); if (own) { this.now = m; this.of = 0; return; } if (c.n === KNOWN) { c.n = 0; c.at.clear(); } i = c.n; c.n += 1; c.at.set(key, i); c.cl[i] = cls; c.out.set(m.out, i * W); c.val.set(m.val, i * W); this.of = i * W;
  }

  place(stage, node) { return 3 * (stage === 5 ? (this.q ? min(node - 1, 2) : 0) : OWN[this.q][node]); }

  play(spot, stage, node, p) { const at = this.of + this.place(stage, node); p.fill(0); for (let a = 0; a < 3; a += 1) p[a] = this.now.out[at + a]; }

  price(spot, stage, node, out) { const at = this.of + this.place(stage, node); for (let a = 0; a < 3; a += 1) { const x = this.now.val[at + a]; out[a] = x < -900 ? NaN : x; } }
}
