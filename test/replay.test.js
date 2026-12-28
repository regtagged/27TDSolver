/** Winding a hand back: the chips, the cards and the decisions, against the engine at every step of the way. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import '../trainer/replay.js';

const { table, cards, decisions, cost, run } = globalThis.REPLAY;
const d = (seat, stage, thrown, got) => ({ seat, stage, draw: thrown.length, thrown, got }); const b = (seat, stage, label) => ({ seat, stage, label });
const hand = {
  seat: 1, stage: 7, cards: [1, 2, 3, 40, 41], theirs: [5, 6, 7, 8, 9], pot: 0, over: { how: 'showdown', won: 1 },
  log: [b(1, 0, 'raises'), b(0, 0, 'raises'), b(1, 0, 'calls'), d(0, 1, [20], [9]), d(1, 1, [30, 31], [32, 33]), b(0, 2, 'bets'), b(1, 2, 'raises'), b(0, 2, 'calls'), d(0, 3, [], []), d(1, 3, [32], [41]), b(0, 4, 'checks'), b(1, 4, 'bets'), b(0, 4, 'calls'), d(0, 5, [], []), d(1, 5, [33], [40]), b(0, 6, 'bets'), b(1, 6, 'calls')],
};

test('chips are where the bets put them', () => {
  assert.deepEqual(table(hand, 0).street, [1, 0.5]); assert.equal(table(hand, 0).pot, 1.5);
  assert.deepEqual(table(hand, 2).street, [3, 2]); const drawing = table(hand, 3); assert.deepEqual([drawing.stage, drawing.pot, ...drawing.street], [1, 6, 0, 0]);
  assert.deepEqual(table(hand, 7).street, [1, 2]); assert.deepEqual(table(hand, 12).street, [0, 2]); assert.equal(table(hand, 17).pot, 2 * (3 + 2 + 2 + 2)); assert.deepEqual(table(hand, 17).drew, [[1, 0, 0], [2, 1, 1]]);
});

test('cards go back to what they were, in their places', () => {
  assert.deepEqual(cards(hand, 1, hand.cards, 17), [1, 2, 3, 40, 41]); assert.deepEqual(cards(hand, 1, hand.cards, 14), [1, 2, 3, 33, 41]); assert.deepEqual(cards(hand, 1, hand.cards, 9), [1, 2, 3, 33, 32]);
  assert.deepEqual(cards(hand, 1, hand.cards, 0), [1, 2, 3, 31, 30]); assert.deepEqual(cards(hand, 0, hand.theirs, 3), [5, 6, 7, 8, 20]); assert.deepEqual(hand.cards, [1, 2, 3, 40, 41]);
});

test('losses are added up from graded decisions only', () => {
  const r = (at, loss, more) => ({ at, loss, ...more }); const s = decisions(hand, [r(0, 0), r(2, 0.2), r(4, 9, { rough: true }), r(6, 0.5), r(9, 9, { thin: true })]);
  assert.deepEqual(s.map((x) => x.n), [0, 2, 4, 6, 9, 11, 14, 16]); assert.equal(s[7].r, null); const c = cost(s); assert.ok(Math.abs(c.lost - 0.7) < 1e-9); assert.deepEqual([c.spots, c.worst], [2, 3]); assert.equal(cost(s.slice(0, 1)).worst, -1);
});

test('the streak ends at a mistake, and a grade put right moves it', () => {
  const s = { seen: 0, missed: [] }; for (const x of [false, true, false, false]) run.add(s, x); assert.equal(run.length(s), 2); const k = run.add(s, true); assert.equal(run.length(s), 0);
  run.fix(s, k, false); assert.equal(run.length(s), 3); run.fix(s, 2, false); assert.equal(run.length(s), 5); run.fix(s, 4, true); run.fix(s, 1, true); assert.equal(run.length(s), 1);
});

// Real hands, both kinds of game, where their files are.
const at = (f) => new URL(`../solves/${f}`, import.meta.url);
const follow = (deal, three) => {
  const had = []; const look = () => { if (!deal.over) had.push({ n: deal.log.length, mine: [...deal.hands[deal.me]], theirs: deal.hands.map((h) => [...h]), pot: deal.facing().pot, stage: deal.s.stage, seat: three ? deal.me : deal.seat }); };
  for (look(); !deal.over; look()) { const o = deal.options(); const x = o[(Math.random() * o.length) | 0]; deal.apply(x.a, x.keep); deal.advance(); }
  const g = { seat: deal.me, stage: 7, cards: [...deal.hands[deal.me]], log: deal.log, over: deal.over };
  for (const x of had) {
    const t = table(g, x.n, three); assert.equal(t.stage, x.stage); assert.ok(Math.abs(t.pot - x.pot) < 1e-9, `pot ${t.pot}, not ${x.pot}, at ${x.n} of ${JSON.stringify(g.log)}`);
    const sort = (h) => [...h].sort((p, q) => p - q); assert.deepEqual(sort(cards(g, g.seat, g.cards, x.n)), sort(x.mine)); deal.hands.forEach((h, q) => assert.deepEqual(sort(cards(g, q, h, x.n)), sort(x.theirs[q])));
  }
  return had.length;
};

test('three-handed hands wind back to what the engine had', { skip: existsSync(at('three-badugi/early.bin')) ? false : 'no files here' }, async () => {
  const { Deal3, Three } = await import('../trainer/three.js'); const f = (x) => new Uint8Array(readFileSync(at(`three-badugi/${x}`)));
  const v = new Three.badugi(JSON.parse(readFileSync(at('three-badugi/tree.json'))), f('early.bin'), (g) => f(`g${String(g).padStart(3, '0')}.bin`));
  let steps = 0; const until = Date.now() + 20000; for (let k = 0; k < 90 && Date.now() < until; k += 1) steps += follow(new Deal3(v, k % 3).advance(), true); console.log(`${steps} three-handed steps`); assert.ok(steps > 40);
});

test('heads-up hands wind back to what the engine had', { skip: existsSync(at('web/manifest.json')) ? false : 'no files here' }, async () => {
  const { Deal, Solve } = await import('../trainer/engine.js'); const { unpack } = await import('../trainer/pack.js'); const v = new Solve(...unpack(fileURLToPath(at('web'))));
  let steps = 0; const until = Date.now() + 20000; for (let k = 0; k < 60 && Date.now() < until; k += 1) steps += follow(new Deal(v, k % 2).advance(), false); console.log(`${steps} heads-up steps`); assert.ok(steps > 40);
});
