import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { score } from '../lib/eval27.js';

// gpu/abs.bin is written by Python and read by CUDA. This holds it to the
// evaluator the rest of the repo already trusts.
const file = readFileSync(new URL('../gpu/abs.bin', import.meta.url));
const NC = file.readUInt32LE(0);
const u16 = (at) => file.readUInt16LE(at);
const STRENGTH = 16 + 2 * 12376;
const KEEP = STRENGTH + 2 * NC * 4;
const COMBOS = KEEP + 3 * NC * 6;
const RANKS = COMBOS + 4 * NC;
const isFlush = (i) => i >= 6175;

const cards = (i) => Array.from({ length: 5 }, (_, j) => {
  const rank = file[RANKS + i * 5 + j];
  if (isFlush(i)) return rank;
  let copy = 0;
  for (let k = 0; k < j; k += 1) if (file[RANKS + i * 5 + k] === rank) copy += 1;
  const paired = new Set(file.subarray(RANKS + i * 5, RANKS + i * 5 + 5)).size < 5;
  return rank + 13 * (paired ? copy : j % 2);
});

test('the classes cover the deck and rank exactly as eval27 ranks them', () => {
  assert.equal(NC, 7462);
  let combos = 0;
  const all = [];
  for (let i = 0; i < NC; i += 1) {
    combos += file.readUInt32LE(COMBOS + 4 * i);
    all.push([score(cards(i)), u16(STRENGTH + 2 * i)]);
  }
  assert.equal(combos, 2598960);
  all.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < NC; i += 1) {
    assert.equal(Math.sign(all[i][0] - all[i - 1][0]), Math.sign(all[i][1] - all[i - 1][1]));
  }
});

test('drawing k keeps 5 - k cards, and the known plays come out', () => {
  const keepOf = (hand, draw, k) => {
    const want = [...hand].map((c) => '23456789TJQKA'.indexOf(c)).sort((a, b) => a - b);
    for (let i = 0; i < 6175; i += 1) {
      if (!want.every((r, j) => r === file[RANKS + i * 5 + j])) continue;
      const mask = file[KEEP + (draw * NC + i) * 6 + k];
      return want.filter((_, j) => (mask >> j) & 1).map((r) => '23456789TJQKA'[r]).join('');
    }
    return null;
  };
  for (let at = 0; at < 3 * NC; at += 1) {
    for (let k = 0; k < 6; k += 1) {
      let bits = 0;
      for (let j = 0; j < 5; j += 1) bits += (file[KEEP + at * 6 + k] >> j) & 1;
      assert.equal(bits, 5 - k);
    }
  }
  assert.equal(keepOf('2347K', 0, 1), '2347');
  assert.equal(keepOf('2278K', 0, 2), '278');
  assert.equal(keepOf('23KKQ', 0, 3), '23');
  assert.equal(keepOf('2JQKK', 0, 4), '2');
});
