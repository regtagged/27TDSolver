/** The training plan's goals: what counts, how grades are put right, and when a goal is met. */
import test from 'node:test';
import assert from 'node:assert/strict';
import '../trainer/plan.js';

const { GOALS, read, run, fits, add, fix, progress, next } = globalThis.PLAN; const goal = { ...GOALS[0], need: 4, target: 0.05 };
const review = (loss, more = {}) => ({ loss, stage: 0, cards: [1, 2, 3, 4, 5], opts: [{ ev: 1.23456789 }], late: 7, ...more });

test('goals are named once each and can be met with the settings the page has', () => {
  assert.equal(new Set(GOALS.map((q) => q.id)).size, GOALS.length);
  for (const q of GOALS) { assert.ok(['', 'ace-five', 'badugi', 'badeucey', 'badacey', 'three-seven', 'three-badugi'].includes(q.game)); assert.ok(['', '0', '1'].includes(q.seat)); assert.ok(['', 'vpip', 'close'].includes(q.hands)); assert.ok(['0.01', '0.1', '0.25', '0.5', '1'].includes(q.line)); assert.ok(q.need > 0 && q.target > 0); }
});

test('only decisions made with the goal\'s settings, in its rounds, count', () => {
  const now = { game: '', seat: '1', hands: 'close', line: '0.1', stop: true, shown: false }; assert.ok(fits(GOALS[0], now, 0)); assert.ok(!fits(GOALS[0], now, 1));
  for (const x of [{ game: 'badugi' }, { seat: '' }, { hands: '' }, { line: '1' }, { stop: false }]) assert.ok(!fits(GOALS[0], { ...now, ...x }, 0));
  const q = GOALS.find((x) => x.hidden); const at = { game: q.game, seat: q.seat, hands: q.hands, line: q.line, stop: true, shown: false }; assert.ok(fits(q, at, 3)); assert.ok(!fits(q, { ...at, shown: true }, 3));
});

test('a goal goes by the latest decisions and needs a note on the costliest three', () => {
  const s = read(null); const r = run(s, 'open'); for (const x of [1, 0.5, 0, 0]) add(r, goal, review(x)); let p = progress(goal, r); assert.equal(p.n, 4); assert.ok(!p.numbers); assert.ok(Math.abs(p.lost - 0.375) < 1e-9);
  for (const x of [0, 0.01, 0.03, 0.04]) add(r, goal, review(x)); p = progress(goal, r); assert.equal(p.n, 4); assert.ok(p.numbers && !p.met); assert.deepEqual(r.worst.map((w) => w.loss), [1, 0.5, 0.04]);
  for (const w of r.worst) w.note = 'missed the pat'; assert.ok(progress(goal, r).met); assert.equal(r.worst[0].review.late, undefined); assert.equal(r.worst[0].review.opts[0].ev, 1.2346);
  assert.equal(next(s).id, 'open'); r.done = { t: 1, n: 4, lost: 0.02 }; assert.equal(next(s).id, 'defend');
  const back = read(JSON.parse(JSON.stringify(s))); assert.deepEqual(back.runs.open.log, r.log); assert.equal(back.runs.open.count, 8); assert.equal(back.runs.open.worst[1].note, 'missed the pat');
  for (const bad of [undefined, 3, { at: 'nothing', runs: { open: { log: 'x' } } }, { runs: null }]) { const x = read(bad); assert.equal(x.at, null); assert.deepEqual(x.runs, {}); }
});

test('a quick grade put right changes its own decision and no other', () => {
  const r = run(read(null), 'open'); const k = [0.3, 0.2, 0.1].map((x) => add(r, goal, review(x))); r.worst[1].note = 'why';
  fix(r, k[1], review(0.25)); assert.deepEqual(r.log.map((x) => x[1]), [0.3, 0.25, 0.1]); assert.equal(r.worst[1].note, 'why');
  fix(r, k[1], review(0, { rough: true })); assert.deepEqual(r.log.map((x) => x[1]), [0.3, 0.1]); fix(r, k[0], review(0)); assert.deepEqual(r.log.map((x) => x[1]), [0, 0.1]); assert.deepEqual(r.worst.map((w) => w.loss), [0.1]);
  add(r, goal, review(0)); add(r, goal, review(0)); add(r, goal, review(0)); fix(r, k[0], review(0.9)); assert.equal(r.log.length, 4); assert.ok(!r.log.some((x) => x[1] === 0.9));
});
