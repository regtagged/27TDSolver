/**
 * The rules of heads-up fixed-limit 2-7 triple draw, or A-5, badeucey or badacey, written again from the rules alone and held
 * against the trainer's engine and the solver's card tables. Shares no code with either.
 *   node scripts/verify/rules.mjs [hands] [ace-five|badeucey|badacey]
 * 1. Every one of the 2,598,960 hands ranks as the rules say. 2. Every way a betting round can go, and what
 * each side has paid. 3. Hands played by the engine, re-run by a referee: no card twice, right turn, right winner, right money.
 */
import { readFileSync } from 'node:fs';
import { Deal, POST, Solve } from '../../trainer/engine.js';
import { split, unpack } from '../../trainer/pack.js';

let bad = 0; const check = (ok, what) => { if (!ok) { bad += 1; if (bad < 20) console.log('WRONG:', what); } };
const GAME = process.argv[3] ?? ''; const SPLIT = /^bad(eu|a)cey$/.test(GAME); const ACE = GAME === 'ace-five' || GAME === 'badacey';
// Cards are rank * 4 + suit, rank 0 a deuce, or in A-5 an ace, where straights and flushes are nothing. A lower worth wins.
function worthLow(cards) {
  const r = cards.map((c) => c >> 2).sort((a, b) => b - a); const n = new Map(); for (const x of r) n.set(x, (n.get(x) ?? 0) + 1);
  const by = [...n].sort((a, b) => b[1] - a[1] || b[0] - a[0]); const shape = by.map((x) => x[1]).join('');
  const flush = !ACE && cards.every((c) => (c & 3) === (cards[0] & 3)); const run = !ACE && n.size === 5 && r[0] - r[4] === 4; // the ace is high only
  const kind = shape === '41' ? 7 : shape === '32' ? 6 : run && flush ? 8 : flush ? 5 : run ? 4 : shape === '311' ? 3 : shape === '221' ? 2 : shape === '2111' ? 1 : 0;
  return by.reduce((s, x) => s * 13 + x[0], kind) * 13 ** (5 - by.length);
}

// The best badugi in five cards: the most of them with no rank and no suit twice, then the lowest from the top down. Lower is better.
function badugi(cards) {
  let best = Infinity;
  for (let m = 1; m < 32; m += 1) { const x = cards.filter((c, i) => m >> i & 1); if (new Set(x.map((c) => c >> 2)).size < x.length || new Set(x.map((c) => c & 3)).size < x.length) continue; const y = x.map((c) => c >> 2).sort((a, b) => b - a).reduce((s, r) => s * 13 + r, 0) + (4 - x.length) * 1e6; if (y < best) best = y; }
  return best;
}
const abs = readFileSync(new URL(`../../gpu/abs${SPLIT ? `-${GAME}` : ACE ? '-ace' : ''}.bin`, import.meta.url)); const v = SPLIT ? await split(`solves/${GAME}`) : new Solve(...unpack(ACE ? 'solves/ace-five' : 'solves/web'));
for (const [table, worth] of SPLIT ? [[v.strength, worthLow], [v.badugi, badugi]] : [[v.strength, worthLow]]) { // 1
  const of = new Map(); let hands = 0; const h = new Uint8Array(5);
  for (let a = 0; a < 48; a += 1) for (let b = a + 1; b < 49; b += 1) for (let c = b + 1; c < 50; c += 1) for (let d = c + 1; d < 51; d += 1) for (let e = d + 1; e < 52; e += 1) {
    h[0] = e; h[1] = c; h[2] = a; h[3] = d; h[4] = b; const st = table[v.classify(h, 0)]; const w = worth([a, b, c, d, e]); hands += 1;
    if (!of.has(st)) of.set(st, w); else if (of.get(st) !== w) check(false, `hand ${[a, b, c, d, e]} ties with one it should not`);
  }
  const order = [...of].sort((x, y) => x[0] - y[0]); for (let i = 1; i < order.length; i += 1) check(order[i][1] > order[i - 1][1], `order of strengths ${order[i - 1][0]} and ${order[i][0]}`);
  console.log(`hands: ${hands} checked against ${order.length} strengths, ${abs.length} bytes of tables`);
}

// A betting round by the rules: `first` acts, four bets at most, and the round ends on a fold or once both have matched.
function* rounds(first, put, bets, bet, toAct = 2, seq = []) {
  const seat = seq.length % 2 ? 1 - first : first; const owe = put[1 - seat] - put[seat];
  if (owe > 0) yield { seq: [...seq, 0], fold: seat, put };
  { const p = [...put]; p[seat] = p[1 - seat]; if (toAct === 1) yield { seq: [...seq, 1], fold: -1, put: p }; else yield* rounds(first, p, bets, bet, 1, [...seq, 1]); }
  if (bets < 4) { const p = [...put]; p[seat] = p[1 - seat] + bet; yield* rounds(first, p, bets + 1, bet, 1, [...seq, 2]); }
}
{ // 2
  for (const stage of [0, 2, 4, 6]) {
    const pre = stage === 0; const bet = stage < 4 ? 1 : 2; let ways = 0;
    // before the draw the big blind is the first of the four bets, and the button may not just call
    for (const w of rounds(pre ? 1 : 0, pre ? [1, 0.5] : [0, 0], pre ? 1 : 0, bet)) {
      if (pre && w.seq[0] === 1) continue; ways += 1; const s = { stage, node: 0, c: 0, pre: 0, r1: 0, r2: 0, d1: 0, d2: 0, d3: 0, bb: 0 }; const d = Object.assign(Object.create(Deal.prototype), { v, me: 0, s, over: null, log: [], path: [], past: [], hands: [new Uint8Array([0, 5, 10, 15, 24]), new Uint8Array([1, 6, 11, 16, 25])], cls: [0, 0], river: null, turn: null, last: null, left: true, far: false, exact: true, reach: 1, range: { wt: [] }, deep: false });
      let seat = pre ? 1 : 0; for (const [i, a] of w.seq.entries()) { check(d.seat === seat, `turn at ${stage} ${w.seq}`); const legal = v.legal(stage, s.node); check(legal >> a & 1, `${a} not allowed at ${stage} ${w.seq} ${i}`); d.apply(a, 0); seat = 1 - seat; }
      if (w.fold >= 0) check(d.over?.how === 'fold' && d.over.won === (w.fold === 0 ? -w.put[0] : w.put[1]), `money for ${stage} ${w.seq}: ${d.over?.won}, should be ${w.put}`);
      else check((stage === 6 ? d.over : !d.over) && s.c === w.put[0] && w.put[0] === w.put[1] && s.stage === stage + 1, `money for ${stage} ${w.seq}: ${s.c}, should be ${w.put}`);
    }
    // and nothing is allowed beyond those: count the engine's own ways
    const { next } = pre ? { next: null } : POST; let mine = 0; const walk = (s) => { const m = v.legal(stage, s); for (let a = 0; a < 3; a += 1) if (m >> a & 1) { const x = next[s][a]; if (x >= 0) walk(x); else mine += 1; } }; if (next) { walk(0); check(mine === ways, `ways at ${stage}: ${mine}, should be ${ways}`); }
    console.log(`round ${stage}: ${ways} ways to bet, turns and money as the rules say`);
  }
}
{ // 3
  const N = Number(process.argv[2] ?? 4000); let shown = 0; let folded = 0; let drawn = 0; let thrown = 0; let sum = 0; const t0 = Date.now();
  for (let g = 0; g < N && Date.now() - t0 < 60000; g += 1) {
    const d = Object.create(Deal.prototype); const none = { over: null, river: null, last: null, turn: null, left: true, far: false, exact: true, deep: false, reach: 1, log: [], path: [], past: [], n: 0, wt: new Float64Array(0), h: new Uint8Array(0), cl: new Uint16Array(0), plo: new Int32Array(0), phi: new Int32Array(0), range: { cl: [], wt: [], lo: [], hi: [] } };
    v.seed = g * 7919 + 1; v.lo = 0; v.hi = 0; const deal = () => Uint8Array.from({ length: 5 }, () => v.card()); const hands = [deal(), deal()]; const start = hands.map((x) => [...x]);
    Object.assign(d, none, { v, me: 0, s: { stage: 0, node: 0, pre: 0, r1: 0, d1: 0, d2: 0, d3: 0, r2: 0, c: 0, bb: 0 }, hands, cls: hands.map((x) => v.classify(x, 0)), lo: 0, hi: 0, goneLo: v.lo, goneHi: v.hi });
    d.see = () => {}; const acts = [];
    while (!d.over) { const { stage, node } = d.s; const seat = d.seat; const cls = d.cls[seat]; const r = v.rnd(); const m = v.legal(stage, node); let a; if (r < 0.5) { v.probs(d.s, stage, node, cls); a = v.pick(stage & 1 ? 6 : 3); } else { do a = (v.rnd() * (stage & 1 ? 6 : 3)) | 0; while (!(m >> a & 1) || (a === 0 && !(stage & 1) && v.rnd() < 0.7)); } acts.push([stage, seat, a]); d.apply(a, stage & 1 ? v.keepFor(stage, cls, a, d.hands[seat], 0) : 0); }
    // the referee: from the deal, what was done and the cards that came
    const put = [1, 0.5]; const held = start.map((x) => [...x]); const gone = new Set(start.flat()); check(gone.size === 10, `dealt twice in ${g}`); let i = 0; let over = null; let k = 0; const draws = d.log.filter((e) => e.draw !== undefined);
    for (let round = 0; round < 4 && !over; round += 1) {
      const bet = round < 2 ? 1 : 2; let bets = round ? 0 : 1; let seat = round ? 0 : 1; let left = 2;
      while (left) { const [st, q, a] = acts[i]; i += 1; check(st === round * 2 && q === seat, `turn in ${g}`); const owe = put[1 - q] - put[q]; if (a === 0) { check(owe > 0, `fold for nothing in ${g}`); over = { won: q === 0 ? -put[0] : put[1] }; folded += 1; break; } put[q] += owe; left -= 1; if (a === 2) { check(bets < 4, `fifth bet in ${g}`); bets += 1; put[q] += bet; left = 1; } seat = 1 - seat; }
      if (over || round === 3) break;
      for (let q = 0; q < 2; q += 1) { const [st, who, a] = acts[i]; i += 1; check(st === round * 2 + 1 && who === q, `turn to draw in ${g}`); const e = draws[k]; k += 1; check(e.seat === q && e.thrown.length === a && e.got.length === a && e.thrown.every((c) => held[q].includes(c)), `draw in ${g}`); held[q] = held[q].filter((c) => !e.thrown.includes(c)); for (const c of e.got) { check(!gone.has(c), `card ${c} came twice in ${g}`); gone.add(c); held[q].push(c); } drawn += 1; thrown += a; }
    }
    if (!over) { shown += 1; check(put[0] === put[1], `uneven pot in ${g}`); const won = (worth) => { const [x, y] = held.map(worth); return x < y ? put[1] : x > y ? -put[0] : 0; }; over = { won: SPLIT ? won(worthLow) / 2 + won(badugi) / 2 : won(worthLow) }; }
    check(over.won === d.over.won, `result of ${g}: engine ${d.over.won}, referee ${over.won}`); check(i === acts.length, `length of ${g}`); sum += over.won;
  }
  console.log(`played out: ${shown} showdowns, ${folded} folds, ${drawn} draws of ${thrown} cards, all as the referee has them`);
}
console.log(bad ? `${bad} THINGS WRONG` : 'nothing wrong'); process.exitCode = bad ? 1 : 0;
