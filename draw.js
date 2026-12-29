/**
 * Solves the last draw and the bets after it on the spot, with every card each side has held.
 *
 * Each side is a sample of actual hands with their discards. Each hand may stand pat or draw one or
 * two, and catches a few sampled hands for each. What a draw is worth counts every card it can
 * catch: the worth of a hand by its strength, over all it can become, put right by how the sampled
 * ones differ from that. Each of the nine pairs of draws has a betting round of its own, valued as
 * in river.js, so the nine can run on different cores: all that passes between them each turn is how
 * often each hand draws, and what that was worth. It starts from the stored strategy, which knows
 * all but the discards, and so needs few passes. gpu/lastdraw.cpp scores this method on real cards.
 */
import { Shapes } from './ranks.js';
const NO = -99; const ORDER = [0, 1, 2, 6, 3, 7, 4, 8, 5, 9]; const G = 200;
export const DRAWS = 3;
const popcount = (x) => { let n = 0; for (; x; x &= x - 1) n += 1; return n; };

/** Strength of each hand that keeping two cards of four can make, by the two new cards [c * 52 + d, c < d]. Worked out once for each pair kept. */
function pairs(v, a, b) {
  const made = v.pairs ??= new Map(); const key = a < b ? a * 52 + b : b * 52 + a; let t = made.get(key); if (t) return t;
  t = new Uint16Array(2704); const h = new Uint8Array(4); for (let c = 0; c < 52; c += 1) for (let d = c + 1; d < 52; d += 1) if (c !== a && c !== b && d !== a && d !== b) { h[0] = a; h[1] = b; h[2] = c; h[3] = d; t[c * 52 + d] = v.strength[v.classify(h, 0)]; }
  made.set(key, t); return t;
}

/** The same for keeping three cards of five where the pot is split: the class of each hand, by the new cards [d * (d - 1) / 2 + c, c < d].
 * All five are set each time, as classify() sorts them where they are. */
function triples(v, a, b, c) {
  const made = v.triples ??= new Map(); const key = 1 << 18 | a << 12 | b << 6 | c; let t = made.get(key); if (t) return t;
  t = new Uint16Array(1326); const h = new Uint8Array(5); for (let e = 1, q = 0; e < 52; e += 1) for (let d = 0; d < e; d += 1, q += 1) if (d !== a && d !== b && d !== c && e !== a && e !== b && e !== c) { h[0] = a; h[1] = b; h[2] = c; h[3] = d; h[4] = e; t[q] = v.classify(h, 0); }
  made.set(key, t); return t;
}

/**
 * What one side's hands become after throwing `k` cards. hands: { n, live, h, cl, lo, hi }, h the
 * cards of each. The first `live` are the range; the rest learn beside it, and from `rich` on (or from `live`) catch every card there is.
 * Where the pot is split (v.badugi) hands are sliced twice, by the low hand and by the badugi, and what a draw is worth goes by both.
 * A hand on its own is there to be priced: it catches every pair of cards as well, and 3,000 draws if it throws more.
 */
export function catches(v, hands, k, keepOf, each = 3) {
  const two2 = v.badugi; const val = two2 ? (x) => x : (x) => v.strength[x]; // split pots: what a hand becomes is kept as its class
  const { n, live } = hands; const off = [0]; const own = []; const cl = []; const h = []; const lo = []; const hi = []; const seen = []; const odds = []; const z = v.size; const byRank = k === 2 && z === 5 && v.keep && n > 1 ? v.shapes ??= new Shapes(v) : null; const byCard = k === 2 && z === 4 && n > 1; const left = new Int32Array(13); const one = new Uint8Array(z); const free = new Uint8Array(52);
  const add = (i, c, a, b, from) => { for (let q = 0; q < z; q += 1) h.push(from[q]); own.push(i); cl.push(c); lo.push(a); hi.push(b); };
  for (let i = 0; i < n; i += 1) {
    const a = hands.lo[i]; const b = hands.hi[i];
    if (!k) { add(i, hands.cl[i], a, b, hands.h.subarray(i * z, i * z + z)); seen.push([val(hands.cl[i])]); off.push(own.length); continue; }
    const src = hands.h.subarray(i * z, i * z + z); const was = hands.cl[i]; const keep = keepOf(was, k, src); const got = []; const many = i < (hands.rich ?? live) ? each : k === 1 ? 52 : 80;
    if (k === 1) {
      const held = [...src].filter((c, q) => keep >> q & 1); const can = []; const base = v.threw(src, 0, keep, was);
      for (let c = 0; c < 52; c += 1) if (!(c < 26 ? a >> c & 1 : b >> (c - 26) & 1)) { for (let q = 0; q < z - 1; q += 1) one[q] = held[q]; one[z - 1] = c; const x = v.classify(one, 0, base); got.push(val(x)); can.push([c, x]); }
      const got5 = (c) => [...held, c];
      for (let e = 0; e < Math.min(many, can.length); e += 1) { const j = e + Math.floor(Math.random() * (can.length - e)); [can[e], can[j]] = [can[j], can[e]]; const [c, x] = can[e]; add(i, x, c < 26 ? a | 1 << c : a, c < 26 ? b : b | 1 << (c - 26), got5(c)); }
    } else {
      // Every pair of new cards counts: from 100 of them a hand's worth was out by most of a big blind.
      const two = popcount(keep) === z - 2; let m = 0; for (let c = 0; c < 52; c += 1) if (!(c < 26 ? a >> c & 1 : b >> (c - 26) & 1)) { free[m] = c; m += 1; }
      if (n === 1 && two) {
        const held = [...src].filter((c, q) => keep >> q & 1); const base = v.threw(src, 0, keep, was);
        for (let c = 0; c < m; c += 1) for (let d = c + 1; d < m; d += 1) { const x = free[c]; const y = free[d]; one.set(held); one[z - 2] = x; one[z - 1] = y; const q = v.classify(one, 0, base); got.push(val(q)); add(i, q, (x < 26 ? a | 1 << x : a) | (y < 26 ? 1 << y : 0), (x < 26 ? b : b | 1 << (x - 26)) | (y < 26 ? 0 : 1 << (y - 26)), one); }
        seen.push(got); off.push(own.length); continue;
      }
      if (two2 && two) { // a few are sampled here, and all() goes through every pair
        for (let e = 0; e < many; e += 1) { one.set(src); v.lo = a; v.hi = b; add(i, v.redraw(one, 0, keep, was), v.lo, v.hi, one); } seen.push([]); off.push(own.length); continue;
      }
      const exact = byCard && two; const draws = n === 1 ? 3000 : byRank || exact ? many : 100;
      for (let e = 0; e < draws; e += 1) { one.set(src); v.lo = a; v.hi = b; const x = v.redraw(one, 0, keep, was); if (!byRank && !exact) got.push(val(x)); if (e < many || n === 1) add(i, x, v.lo, v.hi, one); }
      const kept = byRank ? [...src].filter((c, q) => keep >> q & 1) : [];
      if (byRank && !v.plain && kept.length === 3 && kept.every((c) => (c & 3) === (kept[0] & 3))) { // a flush can come: card by card
        const can = []; for (let c = 0; c < 52; c += 1) if (!(c < 26 ? a >> c & 1 : b >> (c - 26) & 1)) can.push(c); for (let c = 0; c < can.length; c += 1) for (let d = c + 1; d < can.length; d += 1) { one.set(kept); one[3] = can[c]; one[4] = can[d]; got.push(v.strength[v.classify(one, 0)]); }
      } else if (byRank) { const all = Shapes.left(a, b, left); const p = []; for (let c = 0, q = 91 * was; c < 13; c += 1) for (let d = c; d < 13; d += 1, q += 1) { const m = c === d ? left[c] * (left[c] - 1) / 2 : left[c] * left[d]; if (m && byRank.two[q] !== 65535) { got.push(byRank.two[q]); p.push(m); } } const y = p.reduce((s, x) => s + x, 0) || all; odds[i] = p.map((x) => x / y); }
    }
    seen.push(got); off.push(own.length);
  }
  // Calls each(strength, chance) for all hand i can become. Keeping all but two cards that is some 900 hands, so they are gone through again and not kept.
  const all = (i, each) => {
    const got = seen[i]; if (got.length) { for (let e = 0; e < got.length; e += 1) each(got[e], odds[i] ? odds[i][e] : 1 / got.length); return; }
    const src = hands.h.subarray(i * z, i * z + z); const mask = keepOf(hands.cl[i], k, src); const [x, y, w] = src.filter((c, q) => mask >> q & 1); const t = two2 ? triples(v, x, y, w) : pairs(v, x, y); const a = hands.lo[i]; const b = hands.hi[i];
    let m = 0; for (let c = 0; c < 52; c += 1) if (!(c < 26 ? a >> c & 1 : b >> (c - 26) & 1)) { free[m] = c; m += 1; } const p = 2 / (m * (m - 1)); if (two2) { for (let d = 1; d < m; d += 1) { const row = free[d] * (free[d] - 1) / 2; for (let c = 0; c < d; c += 1) each(t[row + free[c]], p); } return; } for (let c = 0; c < m; c += 1) { const row = free[c] * 52; for (let d = c + 1; d < m; d += 1) each(t[row + free[d]], p); }
  };
  const m = own.length; const from = new Uint32Array(m + 1); for (let j = 0; j < m; j += 1) from[j + 1] = from[j] + popcount(lo[j]) + popcount(hi[j]);
  const cards = new Uint8Array(from[m]); let at = 0; for (let j = 0; j < m; j += 1) { for (let x = lo[j]; x; x &= x - 1) { cards[at] = 31 - Math.clz32(x & -x); at += 1; } for (let x = hi[j]; x; x &= x - 1) { cards[at] = 57 - Math.clz32(x & -x); at += 1; } }
  // Slices of equal weight by strength, over all the range can become. Equal hands share one.
  if (two2) return sliced(v, { n, live, own, off, cl, h, lo, hi, from, cards, all });
  const top = v.strength.reduce((x, y) => Math.max(x, y), 0) + 1; const w = new Float64Array(top); for (let i = 0; i < live; i += 1) all(i, (x, p) => { w[x] += p; });
  const cut = new Uint8Array(top); let sum = 0; for (let x = 0; x < top; x += 1) { cut[x] = Math.min(G - 1, Math.floor((sum + w[x] / 2) * G / live)); sum += w[x]; }
  const doff = [0]; const ds = []; const dp = []; const t = new Float64Array(G); for (let i = 0; i < n; i += 1) { all(i, (x, p) => { t[cut[x]] += p; }); for (let s = 0; s < G; s += 1) if (t[s]) { ds.push(s); dp.push(t[s]); t[s] = 0; } doff.push(ds.length); }
  return { hands: n, live, n: m, off: Uint32Array.from(off), own: Uint32Array.from(own), cl: Uint16Array.from(cl), h: Uint8Array.from(h), lo: Int32Array.from(lo), hi: Int32Array.from(hi), str: Uint16Array.from(cl, (x) => v.strength[x]), cut, slice: Uint8Array.from(cl, (x) => cut[v.strength[x]]), from, cards, doff: Uint32Array.from(doff), ds: Uint8Array.from(ds), dp: Float32Array.from(dp) };
}

/** The end of catches() for split pots. mix: which of 14 x 14 parts by both halves each catch is in, for what a draw is worth. */
function sliced(v, { n, live, own, off, cl, h, lo, hi, from, cards, all }) {
  const N = v.strength.length; const w = new Float64Array(N); const m = own.length; const size = live || n; for (let i = 0; i < size; i += 1) all(i, (x, p) => { w[x] += p; }); const E = 14;
  const by = (str) => { const top = str.reduce((x, y) => Math.max(x, y), 0) + 1; const t = new Float64Array(top); for (let c = 0; c < N; c += 1) t[str[c]] += w[c]; const cut = new Uint8Array(top); const part = new Uint8Array(top); let sum = 0; for (let x = 0; x < top; x += 1) { const q = (sum + t[x] / 2) / size; cut[x] = Math.min(G - 1, Math.floor(q * G)); part[x] = Math.min(E - 1, Math.floor(q * E)); sum += t[x]; } return { cut, part }; };
  const a = by(v.strength); const b = by(v.badugi); const mixOf = Uint8Array.from({ length: N }, (_, c) => a.part[v.strength[c]] * E + b.part[v.badugi[c]]);
  const doff = [0]; const ds = []; const dp = []; const t = new Float64Array(G); for (let i = 0; i < n; i += 1) { all(i, (x, p) => { t[mixOf[x]] += p; }); for (let s = 0; s < G; s += 1) if (t[s]) { ds.push(s); dp.push(t[s]); t[s] = 0; } doff.push(ds.length); }
  return { hands: n, live, n: m, off: Uint32Array.from(off), own: Uint32Array.from(own), cl: Uint16Array.from(cl), h: Uint8Array.from(h), lo: Int32Array.from(lo), hi: Int32Array.from(hi), str: Uint16Array.from(cl, (x) => v.strength[x]), str2: Uint16Array.from(cl, (x) => v.badugi[x]), cut: a.cut, cut2: b.cut, slice: Uint8Array.from(cl, (x) => a.cut[v.strength[x]]), slice2: Uint8Array.from(cl, (x) => b.cut[v.badugi[x]]), mix: Uint8Array.from(cl, (x) => mixOf[x]), from, cards, doff: Uint32Array.from(doff), ds: Uint8Array.from(ds), dp: Float32Array.from(dp) };
}

/** The bets after one pair of draws. sets: both sides after those draws; start: the stored play, [(node * 3 + action) * n + catch] a side. */
export class Cell {
  constructor({ tree, c, bet = 2, f, sets, start }) {
    Object.assign(this, { tree, f, sets }); const { who, next } = tree; const N = who.length; this.ends = [];
    for (let nd = 0; nd < N; nd += 1) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x < 0 && x !== NO) this.ends.push({ nd, a, fold: x === -1, pay: c + bet * (x === -1 ? tree.foldPay[nd] : tree.linePay[-x - 2]) }); }
    // where each side's hands fall among the slices of the other
    this.among = [0, 1].map((q) => Uint8Array.from(sets[q].str, (x) => sets[1 - q].cut[x]));
    if (sets[0].cut2) this.among2 = [0, 1].map((q) => Uint8Array.from(sets[q].str2, (x) => sets[1 - q].cut2[x]));
    this.p = start; this.reg = sets.map((s) => new Float32Array(N * 3 * s.n)); this.sum = sets.map((s) => new Float32Array(N * 3 * s.n)); const big = Math.max(sets[0].n, sets[1].n);
    this.r = new Float32Array(N * big); this.v = new Float32Array(N * big); this.u = new Float32Array(N * 3 * big); this.T = new Float64Array((G + 1) * 53);
  }

  /** How much of the other side comes to each point of the round, into r. */
  reach(me, w) {
    const { who, next } = this.tree; const B = this.sets[1 - me]; const p = this.p[1 - me]; const { r } = this; const { n } = B; const L = B.off[B.live];
    for (let i = 0; i < B.live; i += 1) { const x = this.f * w[i] / B.live / (B.off[i + 1] - B.off[i]); for (let j = B.off[i]; j < B.off[i + 1]; j += 1) r[j] = x; }
    for (const nd of ORDER) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x < 0) continue; const o = x * n; const f = nd * n; const q = (nd * 3 + a) * n; if (who[nd] === me) r.copyWithin(o, f, f + L); else for (let j = 0; j < L; j += 1) r[o + j] = r[f + j] * p[q + j]; }
    return L;
  }

  /** Begins as if the play it starts from had been learned: `warm` bb of regret for each time the other side gets there. */
  warm(me, w, warm) {
    const { who } = this.tree; const L = this.reach(me, w); const B = this.sets[1 - me]; const { n } = this.sets[me];
    who.forEach((q, nd) => { if (q !== me) return; let m = 0; for (let j = 0; j < L; j += 1) m += this.r[nd * B.n + j]; for (let i = nd * 3 * n; i < (nd + 1) * 3 * n; i += 1) this.reg[me][i] = warm * m / this.f * this.p[me][i]; });
  }

  /** What each way the round can end is worth to each of my catches, into u. */
  worth(me, w) {
    const { who } = this.tree; const A = this.sets[me]; const B = this.sets[1 - me]; const L = this.reach(me, w); const p = this.p[1 - me]; const { r, u, T } = this; const an = A.n; const bn = B.n; const { from: bf, cards: bc } = B; const { from: af, cards: ac } = A; const all = G * 53;
    for (const e of this.ends) for (let part = 0, parts = e.fold || !this.among2 ? 1 : 2; part < parts; part += 1) {
      const bs = part ? B.slice2 : B.slice; const as = (part ? this.among2 : this.among)[me];
      const mine = who[e.nd] === me; const f = e.nd * bn; const q = (e.nd * 3 + e.a) * bn; const o = (e.nd * 3 + e.a) * an; T.fill(0);
      for (let j = 0; j < L; j += 1) { const y = mine ? r[f + j] : r[f + j] * p[q + j]; if (!(y > 0)) continue; const t = e.fold ? 53 : (bs[j] + 1) * 53; T[t + 52] += y; for (let k = bf[j]; k < bf[j + 1]; k += 1) T[t + bc[k]] += y; }
      if (e.fold) {
        const z = T[105]; const pay = mine ? -e.pay : e.pay; if (!(z > 0)) { u.fill(0, o, o + an); continue; }
        for (let c = 53; c < 105; c += 1) T[c] = Math.max(0, 1 - T[c] / z);
        for (let i = 0; i < an; i += 1) { let x = z; for (let k = af[i]; k < af[i + 1]; k += 1) x *= T[53 + ac[k]]; u[o + i] = pay * x; }
        continue;
      }
      for (let t = 53; t < T.length; t += 1) T[t] += T[t - 53];
      for (let i = 0; i < an; i += 1) {
        const g = as[i] * 53; const h = g + 53; let lose = T[g + 52]; let win = T[all + 52] - T[h + 52]; const l = lose > 1e-9 ? 1 / lose : 0; const y = win > 1e-9 ? 1 / win : 0; if (!l) lose = 0; if (!y) win = 0;
        for (let k = af[i]; k < af[i + 1]; k += 1) { const c = ac[k]; const a = 1 - T[g + c] * l; const b = 1 - (T[all + c] - T[h + c]) * y; lose *= a > 0 ? a : 0; win *= b > 0 ? b : 0; }
        u[o + i] = (part ? u[o + i] : 0) + e.pay / parts * (win - lose);
      }
    }
  }

  /** One turn of learning for `me`. w: how often each of the other side's hands draws this way; mine: how often each of mine does. Returns what drawing this way is worth to each of my hands. */
  step(me, t, w, mine) {
    this.worth(me, w); const { who, next } = this.tree; const A = this.sets[me]; const { n } = A; const p = this.p[me]; const reg = this.reg[me]; const sum = this.sum[me]; const { r, u, v } = this; const iw = t * t;
    for (let i = 0; i < n; i += 1) { const x = mine[A.own[i]]; r[i] = x > 1e-4 ? x : 1e-4; }
    for (const nd of ORDER) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === NO) continue; const f = nd * n; const q = (nd * 3 + a) * n; if (who[nd] === me) { for (let i = 0; i < n; i += 1) sum[q + i] += iw * r[f + i] * p[q + i]; if (x >= 0) for (let i = 0; i < n; i += 1) r[x * n + i] = r[f + i] * p[q + i]; } else if (x >= 0) r.copyWithin(x * n, f, f + n); }
    for (let k = ORDER.length - 1; k >= 0; k -= 1) {
      const nd = ORDER[k]; const o = nd * n; const my = who[nd] === me; v.fill(0, o, o + n);
      for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === NO) continue; const q = (nd * 3 + a) * n; if (x >= 0) u.set(v.subarray(x * n, x * n + n), q); if (my) for (let i = 0; i < n; i += 1) v[o + i] += p[q + i] * u[q + i]; else for (let i = 0; i < n; i += 1) v[o + i] += u[q + i]; }
      if (!my) continue;
      for (let i = 0; i < n; i += 1) { let z = 0; let m = 0; for (let a = 0; a < 3; a += 1) if (next[nd][a] !== NO) { const q = (nd * 3 + a) * n + i; const x = reg[q] + u[q] - v[o + i]; reg[q] = x > 0 ? x : 0; z += reg[q]; m += 1; } for (let a = 0; a < 3; a += 1) { const q = (nd * 3 + a) * n + i; p[q] = next[nd][a] === NO ? 0 : z > 0 ? reg[q] / z : 1 / m; } }
    }
    // The worth of each hand's draw: by strength over all it can catch, put right by the sampled ones.
    const c = new Float64Array(G); const m = new Float64Array(G); const mix = A.mix ?? A.slice; for (let j = 0; j < n; j += 1) { c[mix[j]] += v[j]; m[mix[j]] += 1; }
    let last = -1; for (let s = 0; s < G; s += 1) if (m[s]) { c[s] /= m[s]; for (let q = last + 1; q < s; q += 1) c[q] = last < 0 ? c[s] : c[last] + (c[s] - c[last]) * (q - last) / (s - last); last = s; } for (let q = last + 1; q < G; q += 1) c[q] = c[last];
    const out = new Float32Array(A.hands); for (let i = 0; i < A.hands; i += 1) { let z = 0; for (let j = A.off[i]; j < A.off[i + 1]; j += 1) z += v[j] - c[mix[j]]; z /= A.off[i + 1] - A.off[i]; for (let d = A.doff[i]; d < A.doff[i + 1]; d += 1) z += A.dp[d] * c[A.ds[d]]; out[i] = z; } return out;
  }

  /** What each of my catches wins if I bet as well as I can against the other side's average play. */
  best(me, w) {
    this.worth(me, w); const { who, next } = this.tree; const { n } = this.sets[me]; const { u } = this; const o = new Float32Array(n);
    for (let i = 0; i < n; i += 1) { const v = new Float64Array(who.length); for (let k = ORDER.length - 1; k >= 0; k -= 1) { const nd = ORDER[k]; let x = who[nd] === me ? -Infinity : 0; for (let a = 0; a < 3; a += 1) { const y = next[nd][a]; if (y === NO) continue; const z = y >= 0 ? v[y] : u[(nd * 3 + a) * n + i]; if (who[nd] === me) x = Math.max(x, z); else x += z; } v[nd] = x; } o[i] = v[0]; }
    return o;
  }

  /** The average play of one side. */
  play(me) { const { who } = this.tree; const { n } = this.sets[me]; const o = Float32Array.from(this.p[me]); const sum = this.sum[me]; who.forEach((q, nd) => { if (q !== me) return; for (let i = 0; i < n; i += 1) { let z = 0; for (let a = 0; a < 3; a += 1) z += sum[(nd * 3 + a) * n + i]; if (z > 0) for (let a = 0; a < 3; a += 1) o[(nd * 3 + a) * n + i] = sum[(nd * 3 + a) * n + i] / z; } }); return o; }
}

/**
 * Learns both draws and all nine rounds together. n: hands a side. draws: the stored draws to start
 * from, [hand * 3 + draw] for the big blind and [(his draw * n + hand) * 3 + draw] for the button.
 * ask(jobs) runs { cell, call, args } on whoever holds each cell and gives the answers in order.
 */
export async function learn({ n, draws, passes = 30, warm = 2, ask }) {
  const K = DRAWS; const d = draws.map((x) => Float32Array.from(x)); const reg = d.map((x) => x.map((y) => y * warm)); const sum = d.map((x) => new Float32Array(x.length)); const cells = []; for (let a = 0; a < K; a += 1) for (let b = 0; b < K; b += 1) cells.push([a, b]);
  const col = (q, a, b) => { const o = new Float32Array(n[q]); const at = q ? a * n[1] : 0; for (let i = 0; i < n[q]; i += 1) o[i] = d[q][(at + i) * K + (q ? b : a)]; return o; };
  await ask(cells.flatMap(([a, b], cell) => [0, 1].map((me) => ({ cell, call: 'warm', args: [me, col(1 - me, a, b), warm] }))));
  let worth = null;
  for (let t = 1; t <= passes; t += 1) for (let me = 0; me < 2; me += 1) {
    const D = await ask(cells.map(([a, b], cell) => ({ cell, call: 'step', args: [me, t, col(1 - me, a, b), col(me, a, b)] }))); const N = n[me]; if (!me) worth = D;
    for (let nd = 0; nd < (me ? K : 1); nd += 1) for (let i = 0; i < N; i += 1) {
      const at = (nd * N + i) * K; const V = [0, 0, 0]; let x = 0; for (let k = 0; k < K; k += 1) { if (me) V[k] = D[nd * K + k][i]; else for (let b = 0; b < K; b += 1) V[k] += D[k * K + b][i]; x += V[k] * d[me][at + k]; }
      let z = 0; for (let k = 0; k < K; k += 1) { sum[me][at + k] += t * t * d[me][at + k]; reg[me][at + k] = Math.max(0, reg[me][at + k] + V[k] - x); z += reg[me][at + k]; } for (let k = 0; k < K; k += 1) d[me][at + k] = z > 0 ? reg[me][at + k] / z : 1 / K;
    }
  }
  sum.forEach((s) => { for (let i = 0; i < s.length; i += K) { const z = s[i] + s[i + 1] + s[i + 2]; for (let k = 0; k < K; k += 1) s[i + k] /= z; } });
  return { draws: sum, worth };
}

/** How much of B, weighted by w for each of its hands, shares no card with each catch of A: a product over the catch's cards, as worth() has it. */
export function meets(A, B, w, step = 1) {
  const T = new Float64Array(53); for (let i = 0; i < B.live; i += 1) { const x = w ? w[i] : 1; if (!(x > 0)) continue; const y = x / B.live / (B.off[i + 1] - B.off[i]); for (let j = B.off[i]; j < B.off[i + 1]; j += 1) { T[52] += y; for (let k = B.from[j]; k < B.from[j + 1]; k += 1) T[B.cards[k]] += y; } }
  const o = new Float64Array(Math.ceil(A.n / step)); if (!(T[52] > 0)) return o; for (let j = 0, at = 0; j < A.n; j += step, at += 1) { let x = T[52]; for (let k = A.from[j]; k < A.from[j + 1]; k += 1) x *= Math.max(0, 1 - T[A.cards[k]] / T[52]); o[at] = x; } return o;
}

/**
 * What to multiply each pair of draws by, [big blind's * 3 + button's], so that drawing does not
 * change how often two hands meet. They hold more cards after it, and so share one more often, but
 * a deal where they do cannot happen. Taken from the hands themselves, as meets() sees them: the
 * exact odds would not undo what its product gets wrong, which grows with the cards held.
 */
export function fair(sets) {
  const mean = (a, b) => { let z = 0; for (const [A, B] of [[sets[0][a], sets[1][b]], [sets[1][b], sets[0][a]]]) { const x = meets(A, B, null, Math.max(1, Math.floor(A.off[A.live] / 4000))); let y = 0; const n = Math.floor(A.off[A.live] / Math.max(1, Math.floor(A.off[A.live] / 4000))); for (let i = 0; i < n; i += 1) y += x[i]; z += y / n / 2; } return z; };
  const before = mean(0, 0); return Array.from({ length: DRAWS * DRAWS }, (_, i) => before / Math.max(mean((i / DRAWS) | 0, i % DRAWS), 1e-9));
}
