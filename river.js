/**
 * Solves the last betting round on the spot, with every card each side has held.
 *
 * The solve the trainer loads knows a hand only by its five cards. Here each side is a sample of
 * actual hands with their discards, and each hand has a strategy of its own. Comparing them one by
 * one would be far too slow, so the other side is kept as slices by strength, each with how much of
 * it has held each of the 52 cards; the chance of sharing none is a product over the cards held.
 * gpu/exact.cu scores this method on real cards.
 */
const NO = -99;
const ORDER = [0, 1, 2, 6, 3, 7, 4, 8, 5, 9];

/**
 * tree: the betting round (who, next, foldPay, linePay). c: what each side has in. bet: the bet size.
 * sides: for the big blind then the button { n, str, lo, hi, wt, live }: strength (0 the best; str2 too where that decides half the pot), cards
 * held 26 to a word, weight, and how many of the first hands count as the range. Hands after those
 * learn beside it but nobody learns against them, which is where the player's real hand goes.
 * Returns the average play of each side: [(node * 3 + action) * n + hand].
 */
export function solveRiver({ tree, c, bet = 2, sides, passes = 60, slices = 200 }) {
  const G = slices; const { who, next } = tree;
  const ends = []; for (let nd = 0; nd < who.length; nd += 1) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x < 0 && x !== NO) ends.push({ nd, a, fold: x === -1, pay: c + bet * (x === -1 ? tree.foldPay[nd] : tree.linePay[-x - 2]) }); }
  const S = sides.map((s) => {
    const { n } = s; const live = s.live ?? n; const by = Array.from({ length: live }, (_, i) => i).sort((a, b) => s.str[a] - s.str[b]);
    const top = Math.max(sides[0].str.reduce((x, y) => Math.max(x, y), 0), sides[1].str.reduce((x, y) => Math.max(x, y), 0)) + 1;
    let all = 0; for (let i = 0; i < live; i += 1) all += s.wt[i];
    // Equal hands always fall in one slice.
    const slice = (str, order, size) => { const cut = new Uint16Array(size); let at = 0; let k = 0; for (let x = 0; x < size; x += 1) { let w = 0; while (k < live && str[order[k]] === x) { w += s.wt[order[k]]; k += 1; } cut[x] = Math.min(G - 1, Math.floor((at + w / 2) * G / all)); at += w; } return cut; };
    const halves = [[s.str, slice(s.str, by, top)]]; if (s.str2) halves.push([s.str2, slice(s.str2, by.slice().sort((a, b) => s.str2[a] - s.str2[b]), 1092)]);
    const from = new Uint32Array(n + 1); const cards = []; for (let i = 0; i < n; i += 1) { for (let q = 0; q < 26; q += 1) if (s.lo[i] >> q & 1) cards.push(q); for (let q = 0; q < 26; q += 1) if (s.hi[i] >> q & 1) cards.push(26 + q); from[i + 1] = cards.length; }
    const size = who.length * 3 * n; return { n, live, all, wt: s.wt, halves, from, cards: Uint8Array.from(cards), p: new Float32Array(size), reg: new Float32Array(size), sum: new Float32Array(size), r: new Float32Array(who.length * n), v: new Float32Array(who.length * n), u: new Float32Array(size) };
  });
  const T = new Float32Array((G + 1) * 53);
  const match = (me) => {
    const { n, p, reg } = S[me];
    for (let nd = 0; nd < who.length; nd += 1) if (who[nd] === me) {
      const ok = [0, 1, 2].map((a) => next[nd][a] !== NO); const k = ok.filter(Boolean).length; const o = nd * 3 * n;
      for (let i = 0; i < n; i += 1) { let z = 0; for (let a = 0; a < 3; a += 1) z += reg[o + a * n + i]; for (let a = 0; a < 3; a += 1) p[o + a * n + i] = !ok[a] ? 0 : z > 0 ? reg[o + a * n + i] / z : 1 / k; }
    }
  };
  // What each way the round can end is worth to each of my hands, into u.
  const worth = (me) => {
    const A = S[me]; const B = S[1 - me]; const N = B.live; for (let j = 0; j < N; j += 1) B.r[j] = B.wt[j] / B.all;
    for (const nd of ORDER) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x < 0) continue; const o = x * B.n; const f = nd * B.n; const q = (nd * 3 + a) * B.n; if (who[nd] === me) for (let j = 0; j < N; j += 1) B.r[o + j] = B.r[f + j]; else for (let j = 0; j < N; j += 1) B.r[o + j] = B.r[f + j] * B.p[q + j]; }
    for (const e of ends) {
      const mine = who[e.nd] === me; const f = e.nd * B.n; const q = (e.nd * 3 + e.a) * B.n; const o = (e.nd * 3 + e.a) * A.n; const parts = e.fold ? 1 : A.halves.length;
      for (let part = 0; part < parts; part += 1) {
      const [str, cut] = B.halves[part]; const [own] = A.halves[part]; T.fill(0);
      for (let j = 0; j < N; j += 1) { const y = mine ? B.r[f + j] : B.r[f + j] * B.p[q + j]; if (!(y > 0)) continue; const t = e.fold ? 53 : (cut[str[j]] + 1) * 53; T[t + 52] += y; for (let k = B.from[j]; k < B.from[j + 1]; k += 1) T[t + B.cards[k]] += y; }
      if (e.fold) {
        const z = T[105]; const pay = mine ? -e.pay : e.pay; if (!(z > 0)) { A.u.fill(0, o, o + A.n); continue; } const d = 1 / z;
        for (let i = 0; i < A.n; i += 1) { let x = z; for (let k = A.from[i]; k < A.from[i + 1]; k += 1) { const y = 1 - T[53 + A.cards[k]] * d; x *= y > 0 ? y : 0; } A.u[o + i] = pay * x; }
        continue;
      }
      for (let t = 53; t < T.length; t += 1) T[t] += T[t - 53];
      const all = G * 53;
      for (let i = 0; i < A.n; i += 1) {
        const g = cut[own[i]] * 53; const h = g + 53; let lose = T[g + 52]; let win = T[all + 52] - T[h + 52]; const l = lose > 1e-7 ? 1 / lose : 0; const w = win > 1e-7 ? 1 / win : 0; if (!l) lose = 0; if (!w) win = 0;
        for (let k = A.from[i]; k < A.from[i + 1]; k += 1) { const q1 = A.cards[k]; const x = 1 - T[g + q1] * l; const y = 1 - (T[all + q1] - T[h + q1]) * w; lose *= x > 0 ? x : 0; win *= y > 0 ? y : 0; }
        A.u[o + i] = (part ? A.u[o + i] : 0) + e.pay / parts * (win - lose);
      }
      }
    }
  };
  match(0); match(1);
  for (let t = 1; t <= passes; t += 1) for (let me = 0; me < 2; me += 1) {
    worth(me); const { n, p, reg, sum, r, v, u } = S[me]; r.fill(1, 0, n);
    for (const nd of ORDER) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === NO) continue; const f = nd * n; const q = (nd * 3 + a) * n; const mine = who[nd] === me; if (mine) for (let i = 0; i < n; i += 1) sum[q + i] += t * r[f + i] * p[q + i]; if (x >= 0) for (let i = 0; i < n; i += 1) r[x * n + i] = mine ? r[f + i] * p[q + i] : r[f + i]; }
    for (let k = ORDER.length - 1; k >= 0; k -= 1) {
      const nd = ORDER[k]; const o = nd * n; const mine = who[nd] === me; v.fill(0, o, o + n);
      for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === NO) continue; const q = (nd * 3 + a) * n; if (x >= 0) u.set(v.subarray(x * n, x * n + n), q); if (mine) for (let i = 0; i < n; i += 1) v[o + i] += p[q + i] * u[q + i]; else for (let i = 0; i < n; i += 1) v[o + i] += u[q + i]; }
      if (mine) for (let a = 0; a < 3; a += 1) { if (next[nd][a] === NO) continue; const q = (nd * 3 + a) * n; for (let i = 0; i < n; i += 1) { const x = reg[q + i] + u[q + i] - v[o + i]; reg[q + i] = x > 0 ? x : 0; } }
    }
    match(me);
  }
  return S.map(({ n, sum, p }, me) => { const o = Float32Array.from(p); for (let nd = 0; nd < who.length; nd += 1) if (who[nd] === me) for (let i = 0; i < n; i += 1) { let z = 0; for (let a = 0; a < 3; a += 1) z += sum[(nd * 3 + a) * n + i]; if (z > 0) for (let a = 0; a < 3; a += 1) o[(nd * 3 + a) * n + i] = sum[(nd * 3 + a) * n + i] / z; } return o; });
}
