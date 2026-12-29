/** On a slow graphics chip the late solves go in slices (trainer/turn.js). Each must be done once, and nothing left out. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { Deal } from '../trainer/engine.js';
import { Deal3 } from '../trainer/three.js';
import { Turn } from '../trainer/turn.js';

/** What a card would be told to do for one step, with every slice said to take `ms`. */
async function told(step, { lines = 1, ms = 1, pace = {}, quit = null } = {}) {
  const done = []; let now = 0; const real = performance.now; performance.now = () => now;
  const dev = { pace, createCommandEncoder: () => ({ beginComputePass: () => ({ end() {} }), finish: () => null }), queue: { submit() {}, async onSubmittedWorkDone() { now += ms; } } };
  const t = Object.assign(Object.create(Turn.prototype), { dev, lines, live: 100, pace, busy: [], uni: [], quit, param: (o) => o, step: (_, name, o, me, x, y, z) => { done.push({ name, skip: o.skip ?? 0, at: (o.x1 ?? 0) & 0xffff, part: (o.x1 ?? 0) >>> 16 & 255, parts: Math.max(1, (o.x1 ?? 0) >>> 24), x, y, z }); } });
  try { await t.slices([step]); await Promise.all(t.busy); } finally { performance.now = real; } return done;
}

test('every group of hands is done once, however large the slices', async () => {
  for (const x of [1, 7, 8, 9, 625, 5000]) for (const pace of [{}, { 'value 0 1 100': 1 }, { 'value 0 1 100': 9999 }]) {
    const seen = new Uint8Array(x); for (const s of await told(['value', {}, 0, x, 1, 1], { pace: { ...pace } })) for (let i = 0; i < s.x; i += 1) seen[s.at + i] += 1;
    assert.ok(seen.every((n) => n === 1), `${x} groups`);
  }
});

test('counting meets every part of the other side once', async () => {
  for (const x of [1, 64, 65, 625]) for (const p of [undefined, 1, 255]) {
    const all = await told(['exact', {}, 0, x, 1, 1], { pace: p ? { 'exact 0 1 100': p } : {} }); const seen = Array.from({ length: x }, () => new Set());
    for (const s of all) for (let i = 0; i < s.x; i += 1) { assert.ok(!seen[s.at + i].has(s.part)); seen[s.at + i].add(s.part); assert.equal(s.parts, p ?? 32); }
    assert.ok(seen.every((y) => y.size === (p ?? 32)));
  }
});

test('tables are made a line at a time, but not for lines left out', async () => {
  const done = await told(['tab', { skip: 0b101 }, 0, 57, 9, 9], { lines: 9 }); assert.deepEqual(done.map((s) => 511 & ~s.skip), [1, 3, 4, 5, 6, 7, 8].map((l) => 1 << l));
});

test('slices grow and shrink with the time they take, and stop once nobody wants them', async () => {
  const pace = {}; await told(['value', {}, 0, 800, 1, 1], { pace, ms: 1 }); const quick = pace['value 0 1 100']; await told(['value', {}, 0, 800, 1, 1], { pace, ms: 40 }); assert.ok(quick > 8 && pace['value 0 1 100'] < quick);
  assert.ok((await told(['value', {}, 0, 5000, 1, 1], { quit: () => true })).length <= 1);
});

test('nobody waits for a slow card to solve the last bets, three-handed or not', async () => {
  const hand = (x) => Object.assign(Object.create(Deal.prototype), { settleFirst() { this.quickly = true; }, astray() { this.fully = true; }, v: {}, river: {}, path: [], s: { stage: 6 } }, x);
  const alone = hand({ gpu: { slow: true } }); await alone.lastRound(); assert.ok(alone.quickly && !alone.fully);
  const aside = hand({ gpu: { slow: true }, quit: () => false }); await aside.lastRound(); assert.ok(aside.fully && !aside.quickly);
  const fast = hand({ gpu: { slow: false } }); await fast.lastRound(); assert.ok(fast.fully && !fast.quickly);
  const three = Object.assign(Object.create(Deal3.prototype), { inner: hand({}) }); three.gpu = { slow: true }; assert.equal(three.gpu.slow, true); await three.lastRound(); assert.ok(three.inner.quickly && !three.inner.fully);
});
