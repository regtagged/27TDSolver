/**
 * What the solver knows about a decision, in words and numbers, for the AI to explain.
 * Everything here is measured; the AI is told not to supply figures of its own.
 */
const R = '23456789TJQKA'; const S = 'shdc';
const card = (c) => R[c >> 2] + S[c & 3];
const STAGE = ['before the first draw', 'first draw', 'betting after the first draw', 'second draw', 'betting after the second draw', 'third and last draw', 'final betting'];
const pct = (x) => `${(100 * x).toFixed(x < 0.1 && x > 0 ? 1 : 0)}%`;

/** A hand in a player's words. `more` is whether cards are still to come. */
export function describe(h, more) {
  const r = [...h].map((c) => c >> 2).sort((a, b) => a - b); const set = new Set(r);
  const straight = set.size === 5 && r[4] - r[0] === 4; const flush = [...h].every((c) => (c & 3) === (h[0] & 3));
  const made = set.size === 5 && !straight && !flush;
  if (made && r[4] <= 8) return `made ${['seven', 'eight', 'nine', 'ten'][r[4] - 5]}-low`;
  if (more) { const low = [...set].filter((x) => x <= 6).length; return low >= 4 ? 'four different cards eight or lower' : low === 3 ? 'three different cards eight or lower' : 'two or fewer cards eight or lower'; }
  if (made) return r[4] === 9 ? 'jack-low' : 'queen-, king- or ace-low';
  return straight || flush ? 'straight or flush' : 'pair or worse';
}
function shares(add) {
  const t = new Map(); let z = 0; add((k, w) => { t.set(k, (t.get(k) || 0) + w); z += w; });
  return Object.fromEntries([...t].sort((a, b) => b[1] - a[1]).map(([k, w]) => [k, pct(w / z)]));
}

/** Call before the action is applied. `r` is what grade() returned for it. */
export function facts(d, r, hands = 12000) {
  if (r.thin) return null;
  const { v, me, s } = d; const { pot, owe } = d.facing(); const paid = (pot - owe) / 2; const mine = [...d.hands[me]]; const more = s.stage < 6;
  const cum = new Float64Array(d.n); let z = 0; for (let i = 0; i < d.n; i += 1) { z += d.wt[i]; cum[i] = z; }
  const st = v.strength[d.cls[me]]; let ahead = 0; let tied = 0;
  for (let i = 0; i < d.n; i += 1) { const o = v.strength[d.cl[i]]; if (st < o) ahead += d.wt[i]; else if (st === o) tied += d.wt[i]; }
  const real = v.seed; const seeds = Uint32Array.from({ length: hands }, () => Math.random() * 2 ** 32);
  const played = s.stage > 1; // before that the rest of the solve is not loaded
  const options = r.opts.map((o, j) => {
    const n = { foldWin: 0, foldLose: 0, win: 0, lose: 0, tie: 0 }; const ends = []; let i = 0;
    // The last round is solved during the hand, so its endings are added up rather than played out.
    if (d.river) { for (let k = 0; k < d.n; k += 1) if (d.wt[k] > 0) d.ends(k, o.a, (w, x, folded) => { n[folded >= 0 ? (folded === me ? 'foldLose' : 'foldWin') : x > 0 ? 'win' : x < 0 ? 'lose' : 'tie'] += w * d.wt[k] * hands / z; }); }
    for (let b = 0; played && !d.river && b < hands; b += 1) {
      const u = (b + 0.5) / hands * z; while (i < d.n - 1 && cum[i] < u) i += 1;
      v.seed = seeds[b] | 0;
      for (let q = 0; q < 5; q += 1) { v.w[me * 5 + q] = mine[q]; v.w[(1 - me) * 5 + q] = d.h[i * 5 + q]; }
      v.lo = d.lo | d.plo[i]; v.hi = d.hi | d.phi[i];
      const x = v.playOut(s, me, o.a, o.keep);
      if (v.folded >= 0) n[v.folded === me ? 'foldLose' : 'foldWin'] += 1; else { n[x > 0 ? 'win' : x < 0 ? 'lose' : 'tie'] += 1; ends.push(describe(v.w.subarray(me * 5, me * 5 + 5), false)); }
    }
    const seen = n.win + n.lose + n.tie;
    const out = { option: o.label, evFromHereBb: +(o.ev + paid).toFixed(2), verdict: j === r.best ? 'best' : o.close ? 'about as good as the best' : o.unsure ? 'cannot be judged: the solver never learned to defend against it, so its figures are inflated' : `worse by ${(r.top - o.ev).toFixed(2)} bb`, recommended: pct(o.play) };
    if (s.stage & 1) out.keeps = mine.filter((c, k) => o.keep >> k & 1).map(card).join(' ') || 'nothing';
    if (o.label === 'Fold' || !played) return out;
    return { ...out, solverFoldsAtSomePointAfter: pct(n.foldWin / hands), youFoldLater: pct(n.foldLose / hands), reachesShowdown: pct(seen / hands),
      ...(seen > hands / 100 ? { youWinAtShowdown: pct((n.win + n.tie / 2) / seen) } : {}), ...(more && seen > hands / 100 ? { yourHandAtShowdown: shares((put) => ends.forEach((k) => put(k, 1))) } : {}) };
  });
  v.seed = real;
  return {
    you: me ? 'button (small blind, acts last after the first draw)' : 'big blind (acts and draws first after the first draw)',
    now: STAGE[s.stage], yourCards: mine.map(card).join(' '), potBb: pot, ...(owe ? { toCallBb: owe, winShareNeededToCallIfNoMoreBetting: pct(owe / (pot + owe)) } : {}), betSizeBb: s.stage >= 4 ? 2 : 1,
    soFar: d.log.map((e) => `${STAGE[e.stage]}: ${e.seat === me ? 'you' : 'solver'} ${e.draw === undefined ? e.label : e.draw ? `drew ${e.draw}${e.seat === me ? ` (threw ${e.thrown.map(card).join(' ')}, got ${e.got.map(card).join(' ')})` : ''}` : 'stood pat'}`),
    solverHandsHere: shares((put) => { const step = z / 20000; let i = 0; for (let u = step / 2; u < z; u += step) { while (i < d.n - 1 && cum[i] < u) i += 1; put(describe(d.h.subarray(i * 5, i * 5 + 5), more), 1); } }),
    yourCurrentHandBeatsSolversCurrentHand: pct((ahead + tied / 2) / z), options,
  };
}
